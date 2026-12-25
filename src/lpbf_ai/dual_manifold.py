"""Breakthrough 2: Sparse Surface–Volume Dual-Manifold Transolver (`DualManifoldTransolver3D`).

Combines Breakthrough 1 (Physics-First Symmetric Strang Splitting: Exact GPU Thermal-Optics-Evap)
with Breakthrough 2 (Sparse Dual-Manifold Representation eliminating 90% dead-air/cold-rock compute
and eliminating stride-2 downsampling blur on the 1-cell boiling free surface):

  - Stream S (2D Free-Surface Manifold Gamma(t), ~1.5k-4k FULL-RES points, ZERO downsampling):
      Carries all 17 Strang Stage-A fields PLUS 5 exact surface differential-geometry invariants:
      outward unit normal (n_x, n_y, n_z), mean curvature kappa = div(n), and tangential
      Marangoni temperature gradient |grad_Gamma T|.
      Dedicated surface slices (Boiling Front/Bottom Wall vs Melt Rim/Rear Wall) predict
      surface normal displacement correction & boiling-skin thermal adjustment without voxel blur.

  - Stream V (3D Sparse Active Volume Omega_act(t), ~6k-18k FULL-RES active voxels, ZERO air/rock):
      Covers strictly the mobile melt pool, keyhole cavity, heated powder, and 4-cell drilling halo.
      Dedicated volume slices (Bulk Incompressible Liquid, Mushy/HAZ/Powder, Keyhole Cavity/Pores)
      predict smooth semi-Lagrangian transport velocity u_adv, bulk convective enthalpy residual,
      and exact divergence-free Curl-Helmholtz vector potential psi.

  - Cross-Manifold Physics Attention (S <-> V):
      Joint global attention across [M_S surface slices; M_V volume slices] directly mirrors the
      exact PDE structure of Single-Phase Void GFM-VOF: singular free-surface forces (recoil,
      Marangoni, curvature) broadcast instantaneous elliptic pressure response into the bulk
      liquid, while melt-pool recirculation waves feed back onto the deforming keyhole walls.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import sdf_to_phi_torch, volume_conserving_shift_sdf
from .transolver3d import ResBlock3D
from .optikin import (
    _central_diff_x,
    _central_diff_y,
    _central_diff_z,
    helmholtz_velocity_3d,
    semi_lagrangian_advect_3d,
)


def compute_surface_geometry_torch(
    sdf_cells: torch.Tensor,
    T_norm: torch.Tensor,
    half_y: bool = True,
) -> torch.Tensor:
    """Compute 5 exact dimensionless differential-geometry invariants on the 3D grid:
      0..2: outward unit surface normal n = -grad(sdf) / |grad(sdf)|  (metal -> gas)
      3:    mean curvature kappa_cell = clamp(div(n), -2, 2)          [1/cell]
      4:    tangential Marangoni gradient |grad_Gamma(T_norm)|        [1/cell]
    """
    gx = _central_diff_x(sdf_cells)
    gy = _central_diff_y(sdf_cells, half_y=half_y, odd_at_y0=False)
    gz = _central_diff_z(sdf_cells)
    gnorm = torch.sqrt(gx * gx + gy * gy + gz * gz + 1.0e-8)

    # Outward normal points from metal (sdf > 0) into void (sdf < 0), i.e., along -grad(sdf)
    nx = -gx / gnorm
    ny = -gy / gnorm
    nz = -gz / gnorm

    # Curvature kappa = div(n) (clamped to physical grid resolution [-2, 2] cells^-1)
    # Note: n_y is ODD across y=0 mirror symmetry plane while n_x, n_z are EVEN
    kappa = (
        _central_diff_x(nx)
        + _central_diff_y(ny, half_y=half_y, odd_at_y0=True)
        + _central_diff_z(nz)
    ).clamp(-2.0, 2.0)

    # Tangential temperature gradient |grad_Gamma(T)| = |grad(T) - (grad(T) . n) n|
    tx = _central_diff_x(T_norm)
    ty = _central_diff_y(T_norm, half_y=half_y, odd_at_y0=False)
    tz = _central_diff_z(T_norm)
    tn = tx * nx + ty * ny + tz * nz
    grad_t_tan = torch.sqrt(
        (tx - tn * nx) ** 2 + (ty - tn * ny) ** 2 + (tz - tn * nz) ** 2 + 1.0e-8
    ).clamp(0.0, 8.0)

    return torch.cat([nx, ny, nz, kappa, grad_t_tan], dim=1)


def compute_surface_geometry_and_forces_torch(
    x: torch.Tensor,
    sdf_cells: torch.Tensor,
    half_y: bool = True,
) -> torch.Tensor:
    """Compute 14 exact dimensionless 2D surface-manifold geometry & directional force channels:
      0..2:   outward unit surface normal n (metal -> gas)
      3:      mean curvature kappa_cell = div(n)
      4:      tangential temperature gradient magnitude |grad_Gamma(T_norm)|
      5..7:   recoil normal impulse vector     f_rec = -p_rec_ch * n         (pushes INTO metal)
      8..10:  capillary restoring force vector f_cap = -fl * kappa * n       (opposes indentation)
      11..13: Marangoni tangential sweep vec   f_mar = -fl * tanh(grad_Gamma T / 2) (hot -> cold)
    """
    fl = x[:, 2:3]
    p_rec_ch = x[:, 6:7]
    T_norm = x[:, 8:9]

    gx = _central_diff_x(sdf_cells)
    gy = _central_diff_y(sdf_cells, half_y=half_y, odd_at_y0=False)
    gz = _central_diff_z(sdf_cells)
    gnorm = torch.sqrt(gx * gx + gy * gy + gz * gz + 1.0e-8)
    nx, ny, nz = -gx / gnorm, -gy / gnorm, -gz / gnorm
    n_vec = torch.cat([nx, ny, nz], dim=1)

    kappa = (
        _central_diff_x(nx)
        + _central_diff_y(ny, half_y=half_y, odd_at_y0=True)
        + _central_diff_z(nz)
    ).clamp(-2.0, 2.0)

    tx = _central_diff_x(T_norm)
    ty = _central_diff_y(T_norm, half_y=half_y, odd_at_y0=False)
    tz = _central_diff_z(T_norm)
    tn = tx * nx + ty * ny + tz * nz
    g_tan_vec = torch.cat([tx - tn * nx, ty - tn * ny, tz - tn * nz], dim=1)
    grad_t_tan = torch.sqrt((g_tan_vec ** 2).sum(dim=1, keepdim=True) + 1.0e-8).clamp(0.0, 8.0)

    # Exact 3D directional surface-force drivers (all dimensionless O(1), exact physical sign)
    f_rec_vec = -p_rec_ch * n_vec                         # pushes inward into metal (-n)
    f_cap_vec = -(fl * kappa) * n_vec                     # restores concave cavity (+z when kappa<0)
    f_mar_vec = -fl * torch.tanh(0.5 * g_tan_vec)         # sweeps hot -> cold (dgamma/dT < 0 for TC4)

    return torch.cat([n_vec, kappa, grad_t_tan, f_rec_vec, f_cap_vec, f_mar_vec], dim=1)


def _build_dual_regime_priors_torch(x: torch.Tensor, sdf_band_cells: float = 4.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build smooth physical-regime log-priors separately for:
      - Surface Manifold S (2 regimes): [Boiling Laser Wall, Free-Surface Melt Rim / Rear Wall]
      - Volume Manifold V (3 regimes):  [Bulk Liquid Melt Pool, Mushy/HAZ/Powder, Sub-Surface Cavity/Pores]
    """
    phi = x[:, 0:1]
    sdf = x[:, 1:2] * float(sdf_band_cells)
    fl = x[:, 2:3]
    q_ch = x[:, 5:6]
    z_rel = x[:, 15:16]

    has_laser = torch.sigmoid(6.0 * (q_ch - 0.08))
    is_liq = torch.sigmoid(8.0 * (fl - 0.15))
    is_bulk_metal = torch.sigmoid(3.0 * (sdf - 0.5))
    is_metal_any = torch.sigmoid(8.0 * (phi - 0.05))
    is_sub_void = torch.sigmoid(3.0 * (-sdf)) * torch.sigmoid(4.0 * (0.25 - z_rel))

    # Surface 2 regimes
    s0 = has_laser + 1.0e-2
    s1 = (1.0 - has_laser) * (0.25 + 0.75 * is_liq) + 1.0e-2
    p_s = torch.cat([s0, s1], dim=1)
    p_s = (p_s / p_s.sum(dim=1, keepdim=True).clamp_min(1e-3)).clamp(min=1e-3, max=1.0)

    # Volume 3 regimes
    v0 = is_bulk_metal * is_liq + 1.0e-2
    v1 = is_metal_any * (1.0 - is_liq) + 1.0e-2
    v2 = is_sub_void + 1.0e-2
    p_v = torch.cat([v0, v1, v2], dim=1)
    p_v = (p_v / p_v.sum(dim=1, keepdim=True).clamp_min(1e-3)).clamp(min=1e-3, max=1.0)

    return torch.log(p_s), torch.log(p_v)


def _gather_sparse_padded(
    feat_grid: torch.Tensor,
    logp_grid: torch.Tensor,
    mask_3d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Gather active full-resolution points from `(B, C, X, Y, Z)` into padded sparse tensors
    `(B, N_max, C)`, `(B, N_max, R)`, valid mask `(B, N_max)`, and per-sample flat indices.

    Guarantees exact batch invariance: padded positions have `valid == 0` and contribute 0.0.
    """
    B, C, wx, wy, wz = feat_grid.shape
    R = logp_grid.shape[1]
    feat_flat = feat_grid.flatten(2).transpose(1, 2)  # (B, N_tot, C)
    logp_flat = logp_grid.flatten(2).transpose(1, 2)  # (B, N_tot, R)
    mask_flat = mask_3d.flatten(1)                    # (B, N_tot)

    idx_list: list[torch.Tensor] = []
    counts: list[int] = []
    for b in range(B):
        idx = torch.nonzero(mask_flat[b], as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            # Safety fallback: include at least 1 dummy center voxel if empty
            idx = torch.zeros(1, dtype=torch.long, device=feat_grid.device)
        idx_list.append(idx)
        counts.append(int(idx.numel()))

    n_max = max(counts)
    feats_pad = torch.zeros((B, n_max, C), dtype=feat_grid.dtype, device=feat_grid.device)
    logp_pad = torch.zeros((B, n_max, R), dtype=logp_grid.dtype, device=logp_grid.device)
    valid = torch.zeros((B, n_max), dtype=feat_grid.dtype, device=feat_grid.device)

    for b, (idx, n_b) in enumerate(zip(idx_list, counts)):
        feats_pad[b, :n_b] = feat_flat[b, idx]
        logp_pad[b, :n_b] = logp_flat[b, idx]
        valid[b, :n_b] = 1.0

    return feats_pad, logp_pad, valid, idx_list


def _scatter_sparse_to_grid(
    sparse_vals: torch.Tensor,
    idx_list: list[torch.Tensor],
    shape_xyz: tuple[int, int, int],
) -> torch.Tensor:
    """Scatter sparse predictions `(B, N_max, C_out)` back onto zero-initialized 3D grid `(B, C_out, X, Y, Z)`."""
    B, _, C_out = sparse_vals.shape
    wx, wy, wz = shape_xyz
    n_tot = wx * wy * wz
    out_flat = torch.zeros((B, C_out, n_tot), dtype=sparse_vals.dtype, device=sparse_vals.device)
    for b, idx in enumerate(idx_list):
        n_b = int(idx.numel())
        out_flat[b, :, idx] = sparse_vals[b, :n_b].transpose(0, 1)
    return out_flat.view(B, C_out, wx, wy, wz)


class CrossManifoldPhysicsAttention(nn.Module):
    """Joint Surface-Volume Physics-Slice Attention (S <-> V) with O((N_S*M_S + N_V*M_V)*d) cost.

    Projects N_S surface tokens onto M_S surface physical-state slices and N_V active volume
    tokens onto M_V volume physical-state slices, computes full global multi-head interaction
    across all (M_S + M_V) physical states (Surface <-> Volume coupling!), and deslices back
    separately onto S and V while strictly masking padded slots.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        n_slices_s: int = 24,
        n_slices_v: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.dim_head = dim // heads
        self.n_slices_s = n_slices_s
        self.n_slices_v = n_slices_v
        self.scale = self.dim_head ** -0.5

        # Partition surface slices across 2 surface regimes [boiling wall, melt rim/rear]
        ms0 = max(1, n_slices_s // 2)
        self.register_buffer("s_slice_to_reg", torch.tensor([0] * ms0 + [1] * (n_slices_s - ms0), dtype=torch.long))
        # Partition volume slices across 3 volume regimes [bulk liquid, mushy/HAZ/powder, cavity/pores]
        mv0 = max(1, int(round(0.40 * n_slices_v)))
        mv1 = max(1, int(round(0.35 * n_slices_v)))
        mv2 = max(1, n_slices_v - mv0 - mv1)
        self.register_buffer("v_slice_to_reg", torch.tensor([0] * mv0 + [1] * mv1 + [2] * mv2, dtype=torch.long))

        # Stream S projections
        self.in_s_x = nn.Linear(dim, dim)
        self.in_s_fx = nn.Linear(dim, dim)
        self.slice_s = nn.Linear(self.dim_head, n_slices_s)
        self.log_temp_s = nn.Parameter(torch.zeros(1, heads, 1, 1))
        self.prior_gate_s = nn.Parameter(torch.ones(1, heads, 1, 1))
        nn.init.orthogonal_(self.slice_s.weight)

        # Stream V projections
        self.in_v_x = nn.Linear(dim, dim)
        self.in_v_fx = nn.Linear(dim, dim)
        self.slice_v = nn.Linear(self.dim_head, n_slices_v)
        self.log_temp_v = nn.Parameter(torch.zeros(1, heads, 1, 1))
        self.prior_gate_v = nn.Parameter(torch.ones(1, heads, 1, 1))
        nn.init.orthogonal_(self.slice_v.weight)

        # Shared Cross-Manifold Global Physics Attention over M_S + M_V physical states
        self.to_q = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_k = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_v = nn.Linear(self.dim_head, self.dim_head, bias=False)
        # Learnable manifold type embedding distinguishing Surface vs Volume slice tokens
        self.manifold_emb = nn.Parameter(torch.zeros(1, heads, 2, self.dim_head))
        nn.init.normal_(self.manifold_emb, std=0.02)

        self.out_s = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout) if dropout > 0.0 else nn.Identity())
        self.out_v = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout) if dropout > 0.0 else nn.Identity())

    def forward(
        self,
        xs: torch.Tensor,
        xv: torch.Tensor,
        logp_s: torch.Tensor,
        logp_v: torch.Tensor,
        valid_s: torch.Tensor,
        valid_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, Ns, C = xs.shape
        Nv = xv.shape[1]
        H, Dh = self.heads, self.dim_head

        # 1. Slice Surface Manifold S -> M_S surface physics states
        xs_m = self.in_s_x(xs).view(B, Ns, H, Dh).transpose(1, 2)
        fxs_m = self.in_s_fx(xs).view(B, Ns, H, Dh).transpose(1, 2)
        ps_prior = logp_s[:, :, self.s_slice_to_reg].unsqueeze(1)
        ws = F.softmax(
            (self.slice_s(xs_m) + F.softplus(self.prior_gate_s) * ps_prior)
            / torch.exp(self.log_temp_s).clamp(0.25, 4.0),
            dim=-1,
        )
        ws = ws * valid_s[:, None, :, None]
        ws_norm = ws.sum(dim=2, keepdim=True).clamp_min(1e-5)
        zs = torch.matmul(ws.transpose(-1, -2), fxs_m) / ws_norm.transpose(-1, -2)  # (B, H, M_S, Dh)
        zs = zs + self.manifold_emb[:, :, 0:1, :]

        # 2. Slice Active Volume V -> M_V volume physics states
        xv_m = self.in_v_x(xv).view(B, Nv, H, Dh).transpose(1, 2)
        fxv_m = self.in_v_fx(xv).view(B, Nv, H, Dh).transpose(1, 2)
        pv_prior = logp_v[:, :, self.v_slice_to_reg].unsqueeze(1)
        wv = F.softmax(
            (self.slice_v(xv_m) + F.softplus(self.prior_gate_v) * pv_prior)
            / torch.exp(self.log_temp_v).clamp(0.25, 4.0),
            dim=-1,
        )
        wv = wv * valid_v[:, None, :, None]
        wv_norm = wv.sum(dim=2, keepdim=True).clamp_min(1e-5)
        zv = torch.matmul(wv.transpose(-1, -2), fxv_m) / wv_norm.transpose(-1, -2)  # (B, H, M_V, Dh)
        zv = zv + self.manifold_emb[:, :, 1:2, :]

        # 3. Joint Cross-Manifold Global Physics Attention: Surface <-> Volume!
        z_all = torch.cat([zs, zv], dim=2)  # (B, H, M_S + M_V, Dh)
        q = self.to_q(z_all)
        k = self.to_k(z_all)
        v = self.to_v(z_all)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        z_out = torch.matmul(attn, v)

        zs_out = z_out[:, :, : self.n_slices_s, :]
        zv_out = z_out[:, :, self.n_slices_s :, :]

        # 4. Deslice back separately to Surface S and Active Volume V
        os_tok = torch.matmul(ws, zs_out).transpose(1, 2).contiguous().view(B, Ns, C)
        ov_tok = torch.matmul(wv, zv_out).transpose(1, 2).contiguous().view(B, Nv, C)
        os_tok = self.out_s(os_tok) * valid_s.unsqueeze(-1)
        ov_tok = self.out_v(ov_tok) * valid_v.unsqueeze(-1)
        return os_tok, ov_tok


class DualManifoldBlock(nn.Module):
    """Coupled Surface-Volume Transolver++ block with independent S/V MLPs and adaLN-Zero FiLM."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        heads: int = 4,
        n_slices_s: int = 24,
        n_slices_v: int = 32,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.norm1_s = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm1_v = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = CrossManifoldPhysicsAttention(dim, heads=heads, n_slices_s=n_slices_s, n_slices_v=n_slices_v)

        self.norm2_s = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2_v = nn.LayerNorm(dim, elementwise_affine=False)
        hid = int(dim * mlp_ratio)
        self.mlp_s = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
        self.mlp_v = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

        self.ada_s = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        self.ada_v = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        nn.init.zeros_(self.ada_s[-1].weight)
        nn.init.zeros_(self.ada_s[-1].bias)
        nn.init.zeros_(self.ada_v[-1].weight)
        nn.init.zeros_(self.ada_v[-1].bias)

    def forward(
        self,
        xs: torch.Tensor,
        xv: torch.Tensor,
        cond_emb: torch.Tensor,
        logp_s: torch.Tensor,
        logp_v: torch.Tensor,
        valid_s: torch.Tensor,
        valid_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s1_s, g1_s, a1_s, s2_s, g2_s, a2_s = self.ada_s(cond_emb).unsqueeze(1).chunk(6, dim=-1)
        s1_v, g1_v, a1_v, s2_v, g2_v, a2_v = self.ada_v(cond_emb).unsqueeze(1).chunk(6, dim=-1)

        hs = self.norm1_s(xs) * (1.0 + g1_s) + s1_s
        hv = self.norm1_v(xv) * (1.0 + g1_v) + s1_v
        ds, dv = self.attn(hs, hv, logp_s, logp_v, valid_s, valid_v)
        xs = (xs + a1_s * ds) * valid_s.unsqueeze(-1)
        xv = (xv + a1_v * dv) * valid_v.unsqueeze(-1)

        xs = (xs + a2_s * self.mlp_s(self.norm2_s(xs) * (1.0 + g2_s) + s2_s)) * valid_s.unsqueeze(-1)
        xv = (xv + a2_v * self.mlp_v(self.norm2_v(xv) * (1.0 + g2_v) + s2_v)) * valid_v.unsqueeze(-1)
        return xs, xv


class DualManifoldTransolver3D(nn.Module):
    """Breakthrough 2 + 1: Physics-First Strang-Split Sparse Surface–Volume Dual-Manifold Transolver.

    - ZERO stride-2 downsampling / ZERO upsampling blur on the boiling free surface!
    - ZERO transformer/decoder compute wasted on 90% dead air and cold substrate!
    - Full-res Stream S (2D surface manifold + exact normal/curvature/Marangoni gradient)
      coupled via Cross-Manifold Physics Attention to full-res Stream V (sparse active volume).
    - Outputs: Manifold Kin-SDF (volume adv + surface normal corr), Strang-split co-advected
      Enthalpy + exact Stage-C GPU Backward-Euler thermal/evap half-step, and exact bulk
      divergence-free Curl-Helmholtz velocity.
    """

    def __init__(
        self,
        in_ch: int = 17,
        cond_in: int = 6,
        local_ch: int = 24,
        dim: int = 96,
        depth: int = 4,
        heads: int = 4,
        n_slices_s: int = 24,
        n_slices_v: int = 32,
        sdf_band_cells: float = 4.0,
        sdf_sharpness: float = 3.0,
        surface_band_cells: float = 2.2,
        max_adv_cells: float = 4.5,
        half_y: bool = True,
    ):
        super().__init__()
        self.sdf_band_cells = float(sdf_band_cells)
        self.sdf_sharpness = float(sdf_sharpness)
        self.surface_band_cells = float(surface_band_cells)
        self.max_adv_cells = float(max_adv_cells)
        self.half_y = bool(half_y)

        # Lightweight 2-layer full-resolution residual 3x3x3 stencil extractor (receptive field = 5 cells,
        # ZERO downsampling!) so Stream S & Stream V resolve the steep 4-5 cell keyhole-tip gradient.
        self.local_stencil = ResBlock3D(in_ch, local_ch, stride=1)

        # Pointwise Manifold Token Encoders (Full Resolution!)
        # Stream S input: in_ch (17) + 14 exact surface geometry & 3D directional force vectors + local_ch
        self.enc_s = nn.Sequential(
            nn.Linear(in_ch + 14 + local_ch, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # Stream V input: in_ch (17) + local_ch
        self.enc_v = nn.Sequential(
            nn.Linear(in_ch + local_ch, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.cond_mlp = nn.Sequential(nn.Linear(cond_in, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.blocks = nn.ModuleList([
            DualManifoldBlock(dim=dim, cond_dim=dim, heads=heads, n_slices_s=n_slices_s, n_slices_v=n_slices_v)
            for _ in range(depth)
        ])
        self.final_norm_s = nn.LayerNorm(dim)
        self.final_norm_v = nn.LayerNorm(dim)

        # Stream S (2D Free-Surface Manifold) heads — zero-initialized for exact Epoch-0 Strang PDE!
        # Predicts: [dsdf_surface_corr (1), dH_surface_corr (1), chi_iface_potential (1)]
        self.head_s = nn.Linear(dim, 3)
        # Stream V (3D Active Volume) heads — zero-initialized for exact Epoch-0 Strang PDE!
        # Predicts: [u_adv_cells (3), dsdf_vol_corr (1), dH_vol_corr (1), psi_curl_potential (3)]
        self.head_v = nn.Linear(dim, 8)
        for h in (self.head_s, self.head_v):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        enforce_volume: bool = False,
        target_vol: torch.Tensor | None = None,
        freeze_cold_mask: torch.Tensor | None = None,
        vol_shift_mask: torch.Tensor | None = None,
        strang_thermal: nn.Module | None = None,
        q_next_vol: torch.Tensor | None = None,
        dt_half_s: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        B, _, wx, wy, wz = x.shape

        sdf_in = x[:, 1:2] * self.sdf_band_cells
        T_norm = x[:, 8:9]
        H_in = x[:, 9:10]
        u_in = x[:, 10:13]

        mobile = (1.0 - freeze_cold_mask) if freeze_cold_mask is not None else torch.ones_like(sdf_in)
        mobile_bool = mobile[:, 0] > 0.5  # (B, X, Y, Z)

        # 1. Local 2-layer ResBlock3D stencil + 14 exact surface geometry & 3D force vector channels
        loc_feat = self.local_stencil(x)  # (B, local_ch, X, Y, Z)
        surf_geo = compute_surface_geometry_and_forces_torch(x, sdf_in, half_y=self.half_y)  # (B, 14, X, Y, Z)
        logp_s_grid, logp_v_grid = _build_dual_regime_priors_torch(x, sdf_band_cells=self.sdf_band_cells)

        # 2. True Sparse Active Manifold Extraction (excludes BOTH cold substrate/powder AND dead open sky!):
        #    Stream S: free-surface narrow band (|sdf| <= surface_band_cells) inside active region
        #    Stream V: active melt pool, keyhole cavity (sdf > -3.5), heated powder, and 4-cell drilling halo
        phi_in = x[:, 0]
        q_ch = x[:, 5]
        active_phys = (phi_in > 0.02) | (sdf_in[:, 0] > -3.5) | (T_norm[:, 0] > 0.05) | (q_ch > 0.01)
        vol_bool = mobile_bool & active_phys
        surf_bool = vol_bool & (sdf_in[:, 0].abs() <= self.surface_band_cells)
        s_grid_in = torch.cat([x, surf_geo, loc_feat], dim=1)
        v_grid_in = torch.cat([x, loc_feat], dim=1)

        fs_pad, logp_s, valid_s, idx_s = _gather_sparse_padded(s_grid_in, logp_s_grid, surf_bool)
        fv_pad, logp_v, valid_v, idx_v = _gather_sparse_padded(v_grid_in, logp_v_grid, vol_bool)

        # 3. Dual-Manifold Full-Resolution Cross-Attention Backbone (S <-> V)
        xs = self.enc_s(fs_pad) * valid_s.unsqueeze(-1)
        xv = self.enc_v(fv_pad) * valid_v.unsqueeze(-1)
        cond_emb = self.cond_mlp(cond)

        for blk in self.blocks:
            xs, xv = blk(xs, xv, cond_emb, logp_s, logp_v, valid_s, valid_v)

        xs = self.final_norm_s(xs) * valid_s.unsqueeze(-1)
        xv = self.final_norm_v(xv) * valid_v.unsqueeze(-1)

        # 4. Sparse predictions -> vectorized scatter back to active 3D grid coordinates
        out_s_tok = self.head_s(xs) * valid_s.unsqueeze(-1)  # (B, Ns, 3)
        out_v_tok = self.head_v(xv) * valid_v.unsqueeze(-1)  # (B, Nv, 8)

        s_grid = _scatter_sparse_to_grid(out_s_tok, idx_s, (wx, wy, wz))  # (B, 3, X, Y, Z)
        v_grid = _scatter_sparse_to_grid(out_v_tok, idx_v, (wx, wy, wz))  # (B, 8, X, Y, Z)

        dsdf_s_raw = s_grid[:, 0:1]
        dH_s_corr = s_grid[:, 1:2]
        chi_s = s_grid[:, 2:3]

        u_adv_raw = v_grid[:, 0:3]
        dsdf_v_raw = v_grid[:, 3:4]
        dH_v_corr = v_grid[:, 4:5]
        psi_v = v_grid[:, 5:8]

        # 5. Exact Bulk Divergence-Free Curl-Helmholtz Velocity FIRST (psi from Stream V, chi from Stream S!)
        delta_u_helm, u_sol_delta = helmholtz_velocity_3d(psi_v, chi_s, sdf_in, half_y=self.half_y)
        u_norm_next = (u_in + delta_u_helm) * mobile

        # 6. Lever 1B Kinematic Velocity-Interface Hard Coupling:
        #    Anchor semi-Lagrangian displacement to exact 2nd-order trapezoidal physical advection
        #    u_kin = 0.5 * (u_in + u_norm_next) * (v_ref * dt / dx) + learned sub-step correction!
        #    `cond[:, 2]` stores exact dimensionless `step_adv = v_ref * dt_macro / dx`.
        kin_scale = torch.clamp(cond[:, 2:3], min=0.0, max=4.0).view(B, 1, 1, 1, 1)
        u_kin_cells = 0.5 * (u_in + u_norm_next) * kin_scale
        u_adv_cells = self.max_adv_cells * torch.tanh((u_kin_cells + u_adv_raw) / self.max_adv_cells) * mobile

        sdf_adv = semi_lagrangian_advect_3d(sdf_in, u_adv_cells, half_y=self.half_y)
        dsdf_corr = self.sdf_band_cells * torch.tanh((dsdf_s_raw + dsdf_v_raw) / self.sdf_band_cells) * mobile
        sdf_next = torch.clamp(sdf_adv + dsdf_corr, -self.sdf_band_cells, self.sdf_band_cells)
        if freeze_cold_mask is not None:
            sdf_next = torch.where(freeze_cold_mask > 0.5, sdf_in, sdf_next)
        delta_sdf = sdf_next - sdf_in

        if enforce_volume and target_vol is not None:
            v_mask = vol_shift_mask if vol_shift_mask is not None else mobile
            sdf_next = volume_conserving_shift_sdf(
                sdf_next, target_vol, v_mask,
                sharpness=self.sdf_sharpness, band_cells=self.sdf_band_cells,
            )

        phi_next = sdf_to_phi_torch(sdf_next, sharpness=self.sdf_sharpness)
        if freeze_cold_mask is not None:
            phi_next = torch.where(freeze_cold_mask > 0.5, x[:, 0:1], phi_next)

        # 7. Strang-Split Co-Advected Enthalpy + Bulk & Surface Thermal Residual + Exact Stage C!
        H_adv = semi_lagrangian_advect_3d(H_in, u_adv_cells, half_y=self.half_y)
        H_mid = torch.clamp(H_adv + (dH_v_corr + dH_s_corr) * mobile, min=-0.2)
        if freeze_cold_mask is not None:
            H_mid = torch.where(freeze_cold_mask > 0.5, H_in, H_mid)

        if strang_thermal is not None and q_next_vol is not None and float(dt_half_s) > 0.0:
            H_norm_next, _, _ = strang_thermal(phi_next.detach(), H_mid, q_next_vol, dt_s=float(dt_half_s))
        else:
            H_norm_next = H_mid
        delta_H = H_norm_next - (H_in - x[:, 16:17])

        return {
            "sdf_next": sdf_next,
            "phi_next": phi_next,
            "delta_sdf": delta_sdf,
            "H_norm_next": H_norm_next,
            "H_mid": H_mid,
            "delta_H": delta_H,
            "u_norm_next": u_norm_next,
            "u_adv_cells": u_adv_cells,
            "u_kin_cells": u_kin_cells,
            "u_sol_delta": u_sol_delta,
            "n_surface_tokens": int(valid_s.sum(dim=1).float().mean().item()),
            "n_volume_tokens": int(valid_v.sum(dim=1).float().mean().item()),
        }
