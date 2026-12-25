"""OptiKin-Transolver (v1.0): 4-Pillar Physics-AI Architecture for LPBF Keyhole Dynamics.

Turns the 4 core bottlenecks of free-surface LPBF VOF-CFD into explicit architectural priors:
  Pillar 1A — Physics-Partitioned Eidetic Slicing (`PhysicsPartitionedAttention`):
      Allocates dedicated physical-state slice groups across 5 LPBF regimes
      (laser-irradiated boiling front wall, free-surface melt rim / rear wall,
       bulk incompressible liquid, mushy/HAZ/powder, sub-surface keyhole cavity / pores)
      so nascent pores and thin boiling films are never drowned out by cold solid.
  Pillar 1B — Differentiable Semi-Lagrangian Kinematic-Residual SDF (`Kin-SDF`):
      Splits interface evolution into exact upwind-stable semi-Lagrangian backtrace
      advection A_SL(sdf; u_adv * dT) (handling high-CFL 3-5 cell/step drilling cleanly)
      plus a neural curvature/pinch-off residual + exact narrow-band volume shift.
  Pillar 2  — Predictor-Corrector Optics-Split Midpoint Integrator (`PC-OS` in hybrid_rollout.py):
      Re-evaluates exact GPU Warp PLIC 16-bounce ray tracing + HK evaporative thermostat
      at the predicted half-step geometry.
  Pillar 3  — Discrete Curl-Helmholtz Velocity Head (`helmholtz_velocity_3d`):
      Parameterizes velocity as u = curl_h(psi) + w_iface * grad_h(chi), guaranteeing
      machine-precision discrete incompressibility div_h(curl_h(psi)) == 0 inside the
      bulk melt pool (including half-Y centerline j=0) by construction.
  Pillar 4  — Zero-GT Online Physics Residual Gate (`PR-AHS` in hybrid_rollout.py):
      Monitors energy balance residual, optical absorptivity jump, and keyhole throat width
      to flag/escalate high-risk collapse events to exact GPU Warp CFD.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import sdf_to_phi_torch, volume_conserving_shift_sdf
from .transolver3d import ResBlock3D


def compute_dilated_cold_mask_np(
    sub_mask_w: np.ndarray,
    pw_w: np.ndarray,
    T_w: np.ndarray,
    q_w: np.ndarray,
    T_sol: float,
    dilate_cells: int = 4,
) -> np.ndarray:
    """Compute cold static mask with an active-zone safety halo of `dilate_cells` cells.

    Prevents freezing solid substrate immediately ahead of a fast-drilling keyhole tip
    (which can advance 2-4 cells in one macro-step), while keeping far-field substrate
    and undisturbed cold powder particles strictly bit-exact stationary.
    """
    active_seed = (T_w >= 0.45 * float(T_sol)) | (q_w > 1.0e-6)
    if active_seed.any() and int(dilate_cells) > 0:
        active_halo = binary_dilation(active_seed, iterations=int(dilate_cells))
    else:
        active_halo = active_seed
    cold = (sub_mask_w | (pw_w > 0.5)) & (~active_halo)
    return cold.astype(np.float32)


def compute_regime_priors_torch(x: torch.Tensor, sdf_band_cells: float = 4.0) -> torch.Tensor:
    """Derive 5 smooth physical-regime prior channels `(B, 5, X, Y, Z)` from the 16 canonical
    dimensionless input channels (strictly zero global coordinates):
      0: Laser-irradiated boiling keyhole front/bottom wall
      1: Non-irradiated free-surface melt rim & rear keyhole wall
      2: Bulk liquid melt pool (incompressible recirculation)
      3: Mushy zone, solidifying HAZ & undisturbed powder
      4: Sub-surface keyhole cavity / nascent enclosed pores
    """
    phi = x[:, 0:1]
    sdf = x[:, 1:2] * float(sdf_band_cells)
    fl = x[:, 2:3]
    q_ch = x[:, 5:6]
    z_rel = x[:, 15:16]

    near_iface = torch.sigmoid(2.5 * (2.5 - sdf.abs()))
    has_laser = torch.sigmoid(6.0 * (q_ch - 0.08))
    is_liq = torch.sigmoid(8.0 * (fl - 0.15))
    is_bulk_metal = torch.sigmoid(3.0 * (sdf - 0.5))
    is_metal_any = torch.sigmoid(8.0 * (phi - 0.05))
    is_sub_void = torch.sigmoid(3.0 * (-sdf)) * torch.sigmoid(4.0 * (0.25 - z_rel))

    r0 = near_iface * has_laser                                 # boiling front/bottom wall
    r1 = near_iface * (1.0 - has_laser) * is_liq                # free-surface melt rim / rear wall
    r2 = is_bulk_metal * is_liq                                 # bulk liquid melt pool
    r3 = is_metal_any * (1.0 - is_liq)                          # solid / mushy HAZ / cold powder
    r4 = is_sub_void                                            # sub-surface keyhole cavity / pores

    priors = torch.cat([r0, r1, r2, r3, r4], dim=1)
    # Normalize softly while retaining small floor so gradients flow cleanly everywhere
    priors = priors / priors.sum(dim=1, keepdim=True).clamp_min(1e-3)
    return priors.clamp(min=1e-3, max=1.0)


def semi_lagrangian_advect_3d(
    field: torch.Tensor,
    u_disp_cells: torch.Tensor,
    half_y: bool = True,
) -> torch.Tensor:
    """Differentiable 3D semi-Lagrangian backtrace advection: field_new(p) = field(p - u_disp).

    Args:
      field:        (B, C, X, Y, Z) scalar/vector field to advect
      u_disp_cells: (B, 3, X, Y, Z) displacement (dx, dy, dz) in grid-cell units
      half_y:       if True, reflects negative y backtrace coordinates across y=0 symmetry plane
    """
    B, _, wx, wy, wz = field.shape
    device = field.device
    dtype = field.dtype

    ix = torch.arange(wx, device=device, dtype=dtype).view(1, wx, 1, 1).expand(B, wx, wy, wz)
    iy = torch.arange(wy, device=device, dtype=dtype).view(1, 1, wy, 1).expand(B, wx, wy, wz)
    iz = torch.arange(wz, device=device, dtype=dtype).view(1, 1, 1, wz).expand(B, wx, wy, wz)

    px = ix - u_disp_cells[:, 0]
    py = iy - u_disp_cells[:, 1]
    pz = iz - u_disp_cells[:, 2]

    if half_y:
        # Mirror across y = 0 (first cell center at j = 0 -> reflection keeps y >= 0)
        py = py.abs()

    # PyTorch 5D grid_sample expects grid[..., 0]=Z(W), grid[..., 1]=Y(H), grid[..., 2]=X(D) in [-1, 1]
    gx = 2.0 * px / max(wx - 1, 1) - 1.0
    gy = 2.0 * py / max(wy - 1, 1) - 1.0
    gz = 2.0 * pz / max(wz - 1, 1) - 1.0
    grid = torch.stack([gz, gy, gx], dim=-1)
    return F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _central_diff_x(f: torch.Tensor) -> torch.Tensor:
    fp = F.pad(f, (0, 0, 0, 0, 1, 1), mode="replicate")
    return 0.5 * (fp[:, :, 2:, :, :] - fp[:, :, :-2, :, :])


def _central_diff_z(f: torch.Tensor) -> torch.Tensor:
    fp = F.pad(f, (1, 1, 0, 0, 0, 0), mode="replicate")
    return 0.5 * (fp[:, :, :, :, 2:] - fp[:, :, :, :, :-2])


def _central_diff_y(f: torch.Tensor, half_y: bool = True, odd_at_y0: bool = False) -> torch.Tensor:
    """Central difference along Y with exact half-Y mirror symmetry at j = 0."""
    if half_y:
        # Left ghost cell j=-1 is -f[:,:,:,0:1,:] if odd, +f[:,:,:,0:1,:] if even
        left = -f[:, :, :, 0:1, :] if odd_at_y0 else f[:, :, :, 0:1, :]
        right = f[:, :, :, -1:, :]
        fp = torch.cat([left, f, right], dim=3)
    else:
        fp = F.pad(f, (0, 0, 1, 1, 0, 0), mode="replicate")
    return 0.5 * (fp[:, :, :, 2:, :] - fp[:, :, :, :-2, :])


def helmholtz_velocity_3d(
    psi: torch.Tensor,
    chi: torch.Tensor,
    sdf_in: torch.Tensor,
    half_y: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Discrete Curl-Helmholtz velocity parameterization guaranteeing exact bulk
    incompressibility `discrete_divergence_3d(u_sol, half_y=half_y) == 0` to FP32
    machine precision (including centerline j = 0!).

    Symmetry parity for half-Y mirror plane y = 0:
      u_x, u_z are EVEN; u_y is ODD
      => psi_x, psi_z are ODD; psi_y is EVEN; chi is EVEN.
    """
    px = psi[:, 0:1]
    py = psi[:, 1:2]
    pz = psi[:, 2:3]

    # Exact discrete curl: u_sol = (D_y pz - D_z py, D_z px - D_x pz, D_x py - D_y px)
    ux_sol = _central_diff_y(pz, half_y=half_y, odd_at_y0=True) - _central_diff_z(py)
    uy_sol = _central_diff_z(px) - _central_diff_x(pz)
    uz_sol = _central_diff_x(py) - _central_diff_y(px, half_y=half_y, odd_at_y0=True)
    u_sol = torch.cat([ux_sol, uy_sol, uz_sol], dim=1)

    # Interface-localized irrotational expansion/depression component (vanishes in bulk liquid)
    w_iface = torch.sigmoid(2.0 * (2.2 - sdf_in.abs()))
    ux_pot = _central_diff_x(chi)
    uy_pot = _central_diff_y(chi, half_y=half_y, odd_at_y0=False)
    uz_pot = _central_diff_z(chi)
    u_pot = w_iface * torch.cat([ux_pot, uy_pot, uz_pot], dim=1)

    return u_sol + u_pot, u_sol


class PhysicsPartitionedAttention(nn.Module):
    """Pillar 1A: Transolver++ Eidetic Physics-Attention with 5 Physics-Partitioned Slice Groups.

    Allocates explicit slice budgets across the 5 LPBF physical regimes (boiling keyhole wall,
    melt rim/rear wall, bulk liquid, solid/powder HAZ, sub-surface pores) via a learnable
    soft log-prior routing gate, then computes global cross-regime physics attention.
    """

    def __init__(self, dim: int, heads: int = 4, n_slices: int = 64, n_regimes: int = 5, dropout: float = 0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        if n_slices < n_regimes:
            raise ValueError(f"n_slices={n_slices} must be >= n_regimes={n_regimes}")
        self.dim = dim
        self.heads = heads
        self.dim_head = dim // heads
        self.n_slices = n_slices
        self.n_regimes = n_regimes
        self.scale = self.dim_head ** -0.5

        # Allocate slice indices across the 5 physical regimes (heavier budget on boiling wall & interface)
        weights = [0.25, 0.22, 0.22, 0.16, 0.15]
        counts = [max(1, int(round(w * n_slices))) for w in weights]
        diff = n_slices - sum(counts)
        counts[0] += diff
        regime_of_slice = []
        for r_idx, c in enumerate(counts):
            regime_of_slice.extend([r_idx] * c)
        self.register_buffer("slice_to_regime", torch.tensor(regime_of_slice, dtype=torch.long))

        self.in_proj_x = nn.Linear(dim, dim)
        self.in_proj_fx = nn.Linear(dim, dim)
        self.slice_proj = nn.Linear(self.dim_head, n_slices)
        self.log_temp = nn.Parameter(torch.zeros(1, heads, 1, 1))
        # Learnable positive prior strength per head (initialized to 1.0 -> crisp physical routing)
        self.prior_gate = nn.Parameter(torch.ones(1, heads, 1, 1))
        nn.init.orthogonal_(self.slice_proj.weight)

        self.to_q = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_k = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_v = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor, regime_log_prior: torch.Tensor) -> torch.Tensor:
        """
        Args:
          x:                (B, N, C) spatial tokens
          regime_log_prior: (B, N, 5) log probability of each token belonging to the 5 regimes
        """
        B, N, C = x.shape
        H, Dh, M = self.heads, self.dim_head, self.n_slices

        x_mid = self.in_proj_x(x).view(B, N, H, Dh).transpose(1, 2)    # (B, H, N, Dh)
        fx_mid = self.in_proj_fx(x).view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)

        # Broadcast 5-regime log-prior onto the M partitioned slices: (B, 1, N, M)
        slice_prior = regime_log_prior[:, :, self.slice_to_regime].unsqueeze(1)
        gate = F.softplus(self.prior_gate)
        temp = torch.exp(self.log_temp).clamp(min=0.25, max=4.0)

        logits = (self.slice_proj(x_mid) + gate * slice_prior) / temp
        slice_weights = F.softmax(logits, dim=-1)                      # (B, H, N, M)
        slice_norm = slice_weights.sum(dim=2, keepdim=True).clamp_min(1e-5)
        slice_tokens = torch.matmul(slice_weights.transpose(-1, -2), fx_mid) / slice_norm.transpose(-1, -2)

        q = self.to_q(slice_tokens)
        k = self.to_k(slice_tokens)
        v = self.to_v(slice_tokens)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        out_slices = torch.matmul(attn, v)

        out = torch.matmul(slice_weights, out_slices)                  # (B, H, N, Dh)
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        return self.to_out(out)


class PartitionedTransolverBlock(nn.Module):
    """Physics-Partitioned Transolver++ block with adaLN-Zero dimensionless FiLM modulation."""

    def __init__(self, dim: int, cond_dim: int, heads: int = 4, n_slices: int = 64, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = PhysicsPartitionedAttention(dim, heads=heads, n_slices=n_slices)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor, regime_log_prior: torch.Tensor) -> torch.Tensor:
        s1, g1, a1, s2, g2, a2 = self.ada(cond_emb).unsqueeze(1).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + g1) + s1
        x = x + a1 * self.attn(h1, regime_log_prior)
        h2 = self.norm2(x) * (1.0 + g2) + s2
        x = x + a2 * self.mlp(h2)
        return x


class OptiKinTransolver3D(nn.Module):
    """OptiKin-Transolver 3D (v1.0):
      - Pillar 1A: 5-Regime Physics-Partitioned Eidetic Slicing
      - Pillar 1B: Semi-Lagrangian Kinematic-Residual SDF Head (`Kin-SDF`) + Volume Shift
      - Pillar 3A: Discrete Curl-Helmholtz Divergence-Free Velocity Head (`Curl-Helmholtz`)
    """

    def __init__(
        self,
        in_ch: int = 16,
        cond_in: int = 6,
        stem_ch: int = 32,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        n_slices: int = 64,
        sdf_band_cells: float = 4.0,
        sdf_sharpness: float = 3.0,
        max_adv_cells: float = 4.5,
        half_y: bool = True,
    ):
        super().__init__()
        self.sdf_band_cells = float(sdf_band_cells)
        self.sdf_sharpness = float(sdf_sharpness)
        self.max_adv_cells = float(max_adv_cells)
        self.half_y = bool(half_y)

        # Geometry-aware stem (full-res sharp skip + stride-2 token grid)
        self.stem_full = ResBlock3D(in_ch, stem_ch, stride=1)
        self.stem_down = ResBlock3D(stem_ch, dim, stride=2)
        self.token_geo_conv = ResBlock3D(dim, dim, stride=1)

        self.cond_mlp = nn.Sequential(nn.Linear(cond_in, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.blocks = nn.ModuleList([
            PartitionedTransolverBlock(dim=dim, cond_dim=dim, heads=heads, n_slices=n_slices)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim)

        self.dec_fuse = ResBlock3D(dim + stem_ch, stem_ch * 2, stride=1)
        self.dec_refine = ResBlock3D(stem_ch * 2, stem_ch, stride=1)

        # Pillar 1B Kin-SDF heads: semi-Lagrangian displacement + residual SDF correction
        self.head_u_adv = nn.Conv3d(stem_ch, 3, kernel_size=1)
        self.head_dsdf_corr = nn.Conv3d(stem_ch, 1, kernel_size=1)
        # Thermal enthalpy residual head
        self.head_dH = nn.Conv3d(stem_ch, 1, kernel_size=1)
        # Pillar 3A Curl-Helmholtz heads: 3D vector potential psi + interface scalar potential chi
        self.head_psi = nn.Conv3d(stem_ch, 3, kernel_size=1)
        self.head_chi = nn.Conv3d(stem_ch, 1, kernel_size=1)

        for head in (self.head_u_adv, self.head_dsdf_corr, self.head_dH, self.head_psi, self.head_chi):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        enforce_volume: bool = False,
        target_vol: torch.Tensor | None = None,
        freeze_cold_mask: torch.Tensor | None = None,
        vol_shift_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, _, wx, wy, wz = x.shape

        sdf_in = x[:, 1:2] * self.sdf_band_cells
        H_in = x[:, 9:10]
        u_in = x[:, 10:13]

        # Compute 5-regime physical prior and downsample cleanly to token resolution
        regimes_full = compute_regime_priors_torch(x, sdf_band_cells=self.sdf_band_cells)

        f_full = self.stem_full(x)
        f_tok = self.token_geo_conv(self.stem_down(f_full))
        tx, ty, tz = f_tok.shape[2:]

        regimes_tok = F.adaptive_avg_pool3d(regimes_full, output_size=(tx, ty, tz)).clamp(min=1e-3)
        regime_log_prior = torch.log(regimes_tok).flatten(2).transpose(1, 2)  # (B, N, 5)

        tokens = f_tok.flatten(2).transpose(1, 2)
        cond_emb = self.cond_mlp(cond)
        for blk in self.blocks:
            tokens = blk(tokens, cond_emb, regime_log_prior)
        tokens = self.final_norm(tokens)
        f_global = tokens.transpose(1, 2).view(B, -1, tx, ty, tz)

        f_up = F.interpolate(f_global, size=(wx, wy, wz), mode="trilinear", align_corners=False)
        h_dec = self.dec_refine(self.dec_fuse(torch.cat([f_up, f_full], dim=1)))

        mobile = (1.0 - freeze_cold_mask) if freeze_cold_mask is not None else torch.ones_like(sdf_in)

        # Pillar 1B: Semi-Lagrangian Kinematic Advection + Neural Residual Correction
        u_adv_cells = self.max_adv_cells * torch.tanh(self.head_u_adv(h_dec) / self.max_adv_cells) * mobile
        sdf_adv = semi_lagrangian_advect_3d(sdf_in, u_adv_cells, half_y=self.half_y)
        dsdf_corr = self.sdf_band_cells * torch.tanh(self.head_dsdf_corr(h_dec) / self.sdf_band_cells) * mobile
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

        # Thermal enthalpy update (also semi-Lagrangian advected + source/diffusion residual!)
        H_adv = semi_lagrangian_advect_3d(H_in, u_adv_cells, half_y=self.half_y)
        delta_H_res = self.head_dH(h_dec)
        H_norm_next = torch.clamp(H_adv + delta_H_res, min=-0.2)
        delta_H = H_norm_next - H_in

        # Pillar 3A: Discrete Curl-Helmholtz velocity update (exact bulk div(u) == 0!)
        psi = self.head_psi(h_dec)
        chi = self.head_chi(h_dec)
        delta_u_helm, u_sol_delta = helmholtz_velocity_3d(psi, chi, sdf_in, half_y=self.half_y)
        u_norm_next = (u_in + delta_u_helm) * mobile

        return {
            "sdf_next": sdf_next,
            "phi_next": phi_next,
            "delta_sdf": delta_sdf,
            "H_norm_next": H_norm_next,
            "delta_H": delta_H,
            "u_norm_next": u_norm_next,
            "u_adv_cells": u_adv_cells,
            "u_sol_delta": u_sol_delta,
        }


class StrangOptiKinTransolver3D(OptiKinTransolver3D):
    """Breakthrough 1: Physics-First Symmetric Strang-Split OptiKin-Transolver (v1.5).

    Architecture dataflow per macro-step dT:
      - Stage A (Exact GPU Thermal-Optics-Evap, dT/2): computed before `forward()` (or via
        `strang_thermal`) yielding sharp physical (H_half, T_half, fl_half) and exact
        Anisimov/HK forcing at T_half. Input `x` has 17 channels: 16 canonical channels
        evaluated at (phi^n, T_half, H_half) + channel 16 = (H_half - H^n).
      - Stage B (OptiKin Neural Hydrodynamics & Interface Advection, dT):
        5-Regime Physics-Partitioned Slicing + Semi-Lagrangian Kin-SDF (`sdf_next`) +
        co-advected enthalpy `H_mid = A_SL(H_half; u_adv) + dH_corr` + exact Curl-Helmholtz `u_next`.
      - Stage C (Exact GPU Thermal-Optics-Evap, dT/2 on NEW geometry `phi_next` & `q_next`):
        re-sharpens the 1-cell boiling thermal skin onto the newly advected keyhole wall
        and conducts exact heat into the substrate below.
    """

    def __init__(
        self,
        in_ch: int = 17,
        cond_in: int = 6,
        stem_ch: int = 32,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        n_slices: int = 64,
        sdf_band_cells: float = 4.0,
        sdf_sharpness: float = 3.0,
        max_adv_cells: float = 4.5,
        half_y: bool = True,
    ):
        super().__init__(
            in_ch=in_ch, cond_in=cond_in, stem_ch=stem_ch, dim=dim,
            depth=depth, heads=heads, n_slices=n_slices,
            sdf_band_cells=sdf_band_cells, sdf_sharpness=sdf_sharpness,
            max_adv_cells=max_adv_cells, half_y=half_y,
        )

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
        out = super().forward(
            x, cond,
            enforce_volume=enforce_volume,
            target_vol=target_vol,
            freeze_cold_mask=freeze_cold_mask,
            vol_shift_mask=vol_shift_mask,
        )
        # Stage C: Exact GPU Thermal-Optics-Evap half-step on the NEW predicted geometry!
        if strang_thermal is not None and q_next_vol is not None and float(dt_half_s) > 0.0:
            H_mid = out["H_norm_next"]
            phi_for_c = out["phi_next"].detach()
            H_final, _, _ = strang_thermal(phi_for_c, H_mid, q_next_vol, dt_s=float(dt_half_s))
            out["H_mid"] = H_mid
            out["H_norm_next"] = H_final
            out["delta_H"] = H_final - (x[:, 9:10] - x[:, 16:17])
        return out
