# -*- coding: utf-8 -*-
"""Neural-NS v3.0: First-Principles Laser-Blind, Coordinate-Free Mimetic Navier-Stokes Operator.

Core scientific philosophy ("AI learns ONLY the most fundamental physical operator"):
  1. Multi-reflection laser optics     -> 100% Exact GPU Warp PLIC Ray-Tracing
  2. Conduction + phase change + evap  -> 100% Exact GPU Warp Two-Fluid Thermal (with ledger)
  3. Interface & enthalpy transport    -> 100% Exact GPU Warp Weymouth-Yue PLIC VOF (ZERO delta_sdf / ZERO delta_H!)
  4. Incompressible Free-Surface Momentum & Pressure Coupling:
       (phi, fl, u^n, f_rec, f_cap, f_Mar, T_superheat, dt_dimless) -> u_MAC^{n+1}
     learned by `MimeticDualManifoldNS` with:
       - ZERO absolute coordinates (x_rel, y_rel, z_rel) -> exact translation invariance!
       - ZERO laser parameters (P, v, r0, beam_x) -> exact laser blindness!
       - Mimetic staggered-MAC edge vector potential `u_MAC = curl_edge(A_edge)` with
         `A_edge = 0` on solid-incident edges & outer window walls ->
           * `div_MAC(u) == 0` identically to machine precision in EVERY cell!
           * `u_face == 0` identically on EVERY solid-liquid face!
           * `uy[:, 0, :] == 0` identically on y=0 mirror symmetry plane!
           * 1-cell-thick keyhole-bottom liquid film remains free to squeeze tangentially!
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.raytrace_laser import RayTraceLaserParameters

from .dual_manifold import DualManifoldBlock
from .features import (
    WindowSpec,
    extract_moving_window_np,
    phi_to_narrow_sdf,
    window_bounds,
)
from .hybrid_rollout import (
    WarpCFDEscalator,
    _cell_vel_to_mac_faces,
    _mac_faces_to_cell_vel,
    compute_melt_and_keyhole_metrics,
    estimate_keyhole_throat_cells,
)

# Universal liquid-metal physical reference scales (independent of laser power / scan speed!)
P_ATM_PA = 101325.0
R_GAS = 8.314462618


def universal_velocity_scale(rho_l: float) -> float:
    """Characteristic Bernoulli recoil velocity U_0 = sqrt(P_atm / rho_l) [m/s] (~4.79 m/s for Ti-6Al-4V)."""
    return math.sqrt(P_ATM_PA / max(float(rho_l), 1.0))


def build_universal_ns_cond(
    dt_s: float,
    dx: float,
    rho_l: float,
    mu_l: float = 0.005,
    sigma_0: float = 1.5,
) -> np.ndarray:
    """3 purely dimensionless Navier-Stokes timescale numbers (ZERO P, v, r0, or coordinates!)."""
    t_cap = math.sqrt(max(rho_l, 1.0) * (dx ** 3) / max(sigma_0, 1e-6))
    t_visc = (dx * dx) / max(mu_l / max(rho_l, 1.0), 1e-12)
    u0 = universal_velocity_scale(rho_l)
    return np.asarray(
        [
            math.log1p(dt_s / max(t_cap, 1e-12)),
            math.log1p(dt_s / max(t_visc, 1e-12)),
            min(dt_s * u0 / max(dx, 1e-12), 10.0),
        ],
        dtype=np.float32,
    )


def compute_edge_free_masks(
    solid_cell: torch.Tensor,
    half_y: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact mimetic edge masks (1=free, 0=blocked) on a staggered 3D MAC grid.

    solid_cell: (B, 1, Nx, Ny, Nz) float/bool where 1 indicates an immobile solid metal cell
                (phi >= 0.05 and fl < fl_block_thr).
    Returns:
      mx: (B, 1, Nx,   Ny+1, Nz+1) mask for x-edges Ax
      my: (B, 1, Nx+1, Ny,   Nz+1) mask for y-edges Ay
      mz: (B, 1, Nx+1, Ny+1, Nz  ) mask for z-edges Az

    Theorem:
      If an edge is zeroed whenever ANY of its 4 incident cells is solid (or lies on an outer
      non-symmetry window wall), then:
        1. Every solid-liquid face has ALL 4 bounding edges zero -> u_solid_face == 0 identically.
        2. Every liquid cell (including 1-cell-thick films resting on solid with void above) has
           exact discrete divergence div_MAC(curl(A)) == 0 to machine precision.
        3. On y=0 mirror symmetry (`half_y=True`), Ax[:, 0, :] = 0 and Az[:, 0, :] = 0 enforces
           uy[:, 0, :] == 0 identically while leaving ux[:, 0, :] and uz[:, 0, :] free via Ay.
    """
    s = (solid_cell > 0.5)
    B, _, Nx, Ny, Nz = s.shape

    # Helper: pad solid indicator by 1 on each axis with True (= blocked outer domain wall),
    # EXCEPT at y=0 when half_y=True where the ghost cell j=-1 mirrors j=0!
    # Pad format in PyTorch F.pad for 5D (N, C, D, H, W) is (z_l, z_r, y_l, y_r, x_l, x_r).
    s_f = s.to(dtype=torch.float32)

    # --- x-edges Ax: shape (B, 1, Nx, Ny+1, Nz+1), incident cells: (i, j-1..j, k-1..k) ---
    sy_pad_l = s_f[:, :, :, 0:1, :] if half_y else torch.ones((B, 1, Nx, 1, Nz), device=s.device, dtype=torch.float32)
    sy_pad_r = torch.ones((B, 1, Nx, 1, Nz), device=s.device, dtype=torch.float32)
    s_y = torch.cat([sy_pad_l, s_f, sy_pad_r], dim=3)  # (B, 1, Nx, Ny+2, Nz)
    s_yz = F.pad(s_y, (1, 1, 0, 0, 0, 0), mode="constant", value=1.0)  # (B, 1, Nx, Ny+2, Nz+2)
    ax_solid = (
        (s_yz[:, :, :, :-1, :-1] > 0.5)
        | (s_yz[:, :, :, 1:, :-1] > 0.5)
        | (s_yz[:, :, :, :-1, 1:] > 0.5)
        | (s_yz[:, :, :, 1:, 1:] > 0.5)
    )
    mx = (~ax_solid).to(dtype=torch.float32)
    if half_y:
        mx[:, :, :, 0, :] = 0.0  # enforces uy[:, 0, :] == 0

    # --- y-edges Ay: shape (B, 1, Nx+1, Ny, Nz+1), incident cells: (i-1..i, j, k-1..k) ---
    s_xz = F.pad(s_f, (1, 1, 0, 0, 1, 1), mode="constant", value=1.0)  # (B, 1, Nx+2, Ny, Nz+2)
    ay_solid = (
        (s_xz[:, :, :-1, :, :-1] > 0.5)
        | (s_xz[:, :, 1:, :, :-1] > 0.5)
        | (s_xz[:, :, :-1, :, 1:] > 0.5)
        | (s_xz[:, :, 1:, :, 1:] > 0.5)
    )
    my = (~ay_solid).to(dtype=torch.float32)
    # Note: Ay is FREE at j=0 for half_y=True so ux[:, 0, :] and uz[:, 0, :] remain free!

    # --- z-edges Az: shape (B, 1, Nx+1, Ny+1, Nz), incident cells: (i-1..i, j-1..j, k) ---
    s_yx = F.pad(s_y, (0, 0, 0, 0, 1, 1), mode="constant", value=1.0)  # (B, 1, Nx+2, Ny+2, Nz)
    az_solid = (
        (s_yx[:, :, :-1, :-1, :] > 0.5)
        | (s_yx[:, :, 1:, :-1, :] > 0.5)
        | (s_yx[:, :, :-1, 1:, :] > 0.5)
        | (s_yx[:, :, 1:, 1:, :] > 0.5)
    )
    mz = (~az_solid).to(dtype=torch.float32)
    if half_y:
        mz[:, :, :, 0, :] = 0.0  # enforces uy[:, 0, :] == 0

    return mx, my, mz


def mimetic_curl_mac_3d(
    Ax: torch.Tensor,
    Ay: torch.Tensor,
    Az: torch.Tensor,
    solid_cell: torch.Tensor,
    half_y: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact discrete mimetic edge-curl on a staggered 3D MAC grid.

    Returns:
      ux:     (B, 1, Nx+1, Ny,   Nz  )
      uy:     (B, 1, Nx,   Ny+1, Nz  )
      uz:     (B, 1, Nx,   Ny,   Nz+1)
      u_cell: (B, 3, Nx,   Ny,   Nz  ) cell-centered average
    All computed in fp32 (or input dtype) with exact discrete div_MAC(ux, uy, uz) == 0.
    """
    mx, my, mz = compute_edge_free_masks(solid_cell, half_y=half_y)
    Ax_m = Ax * mx.to(Ax.dtype)
    Ay_m = Ay * my.to(Ay.dtype)
    Az_m = Az * mz.to(Az.dtype)

    # Exact discrete curl (dimensionless grid spacing = 1; velocity units carried by A)
    ux = (Az_m[:, :, :, 1:, :] - Az_m[:, :, :, :-1, :]) - (Ay_m[:, :, :, :, 1:] - Ay_m[:, :, :, :, :-1])
    uy = (Ax_m[:, :, :, :, 1:] - Ax_m[:, :, :, :, :-1]) - (Az_m[:, :, 1:, :, :] - Az_m[:, :, :-1, :, :])
    uz = (Ay_m[:, :, 1:, :, :] - Ay_m[:, :, :-1, :, :]) - (Ax_m[:, :, :, 1:, :] - Ax_m[:, :, :, :-1, :])

    u_cell = torch.cat(
        [
            0.5 * (ux[:, :, :-1, :, :] + ux[:, :, 1:, :, :]),
            0.5 * (uy[:, :, :, :-1, :] + uy[:, :, :, 1:, :]),
            0.5 * (uz[:, :, :, :, :-1] + uz[:, :, :, :, 1:]),
        ],
        dim=1,
    )
    return ux, uy, uz, u_cell


def mac_divergence_3d(ux: torch.Tensor, uy: torch.Tensor, uz: torch.Tensor) -> torch.Tensor:
    """Exact discrete MAC divergence per cell: (B, 1, Nx, Ny, Nz)."""
    return (
        (ux[:, :, 1:, :, :] - ux[:, :, :-1, :, :])
        + (uy[:, :, :, 1:, :] - uy[:, :, :, :-1, :])
        + (uz[:, :, :, :, 1:] - uz[:, :, :, :, :-1])
    )


def build_local_ns_features_torch(
    phi: torch.Tensor,
    sdf: torch.Tensor,
    T: torch.Tensor,
    u_in: torch.Tensor,
    dx: float,
    T_sol: float,
    T_liq: float,
    T_boil: float,
    L_vap: float,
    M_mol: float,
    rho_l: float,
    sigma_0: float = 1.5,
    dgamma_dT: float = -0.00026,
    recoil_factor: float = 0.54,
    sdf_band_cells: float = 6.0,
    fl_block_thr: float = 0.25,
    half_y: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 100% coordinate-free, laser-blind universal Navier-Stokes local features.

    Inputs (all on device, arbitrary batch B):
      phi:  (B, 1, Nx, Ny, Nz) in [0, 1]
      sdf:  (B, 1, Nx, Ny, Nz) narrow-band signed distance [cells]
      T:    (B, 1, Nx, Ny, Nz) temperature [K]
      u_in: (B, 3, Nx, Ny, Nz) current cell velocity [m/s]

    Returns:
      feats:      (B, 21, Nx, Ny, Nz) universal dimensionless local physical state & forces
      solid_cell: (B, 1,  Nx, Ny, Nz) immobile solid metal indicator `(phi >= 0.05) & (fl < fl_block_thr)`
      fl:         (B, 1,  Nx, Ny, Nz) liquid fraction
    """
    fl = torch.clamp((T - float(T_sol)) / max(float(T_liq - T_sol), 1.0), 0.0, 1.0)
    solid_cell = ((phi >= 0.05) & (fl < float(fl_block_thr))).to(phi.dtype)
    mobile_liq = ((phi >= 0.05) & (fl >= float(fl_block_thr))).to(phi.dtype)

    # Central finite differences with mirror symmetry at y=0 (zero coordinate leakage!)
    def _grad_3d(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fx = F.pad(f, (0, 0, 0, 0, 1, 1), mode="replicate")
        gx = 0.5 * (fx[:, :, 2:, :, :] - fx[:, :, :-2, :, :])
        if half_y and f.shape[3] >= 2:
            fy_l = f[:, :, :, 0:1, :]  # mirror j=-1 = j=0
            fy_r = f[:, :, :, -1:, :]
            fy = torch.cat([fy_l, f, fy_r], dim=3)
        else:
            fy = F.pad(f, (0, 0, 1, 1, 0, 0), mode="replicate")
        gy = 0.5 * (fy[:, :, :, 2:, :] - fy[:, :, :, :-2, :])
        fz = F.pad(f, (1, 1, 0, 0, 0, 0), mode="replicate")
        gz = 0.5 * (fz[:, :, :, :, 2:] - fz[:, :, :, :, :-2])
        return gx, gy, gz

    gpx, gpy, gpz = _grad_3d(phi)
    grad_mag = torch.sqrt(gpx * gpx + gpy * gpy + gpz * gpz + 1e-10)
    # Outward unit normal n = -grad(phi) / |grad(phi)| pointing from metal -> gas
    nx_u = -gpx / grad_mag
    ny_u = -gpy / grad_mag
    nz_u = -gpz / grad_mag
    # Gate normal by interface presence so bulk interior has clean 0 normal
    surf_w = torch.clamp(grad_mag * 2.0, 0.0, 1.0)
    nx_u = nx_u * surf_w
    ny_u = ny_u * surf_w
    nz_u = nz_u * surf_w

    # Curvature kappa * dx = div(n)
    dnx, _, _ = _grad_3d(nx_u)
    _, dny, _ = _grad_3d(ny_u)
    _, _, dnz = _grad_3d(nz_u)
    kappa_dx = torch.clamp(dnx + dny + dnz, -2.5, 2.5) * surf_w

    # Exact Clausius-Clapeyron recoil pressure (universal P_atm normalization)
    T_safe = torch.clamp(T, min=300.0, max=7500.0)
    expo = torch.clamp((float(M_mol * L_vap) / R_GAS) * (1.0 / float(T_boil) - 1.0 / T_safe), -40.0, 8.0)
    p_rec_ratio = float(recoil_factor) * torch.exp(expo) * torch.where(
        T_safe >= 0.85 * float(T_boil), torch.ones_like(T_safe), torch.zeros_like(T_safe)
    )
    p_rec_log = torch.log1p(torch.clamp(p_rec_ratio, min=0.0)) * surf_w * fl
    f_rec_x = -p_rec_log * nx_u
    f_rec_y = -p_rec_log * ny_u
    f_rec_z = -p_rec_log * nz_u

    # Exact temperature-dependent capillary pressure force -fl * (sigma(T)/sigma_0) * kappa*dx * n
    sig_ratio = torch.clamp(1.0 + (float(dgamma_dT) / max(float(sigma_0), 1e-6)) * (T_safe - float(T_liq)), 0.15, 1.5)
    cap_mag = fl * sig_ratio * kappa_dx
    f_cap_x = -cap_mag * nx_u
    f_cap_y = -cap_mag * ny_u
    f_cap_z = -cap_mag * nz_u

    # Exact Marangoni tangential force: (dgamma/dT) * grad_Gamma(T) normalized by sigma_0 / dx
    gTx, gTy, gTz = _grad_3d(T_safe)
    gT_n = gTx * nx_u + gTy * ny_u + gTz * nz_u
    gTx_t = gTx - gT_n * nx_u
    gTy_t = gTy - gT_n * ny_u
    gTz_t = gTz - gT_n * nz_u
    mar_scale = (float(dgamma_dT) / max(float(sigma_0), 1e-6)) * 2.0  # (grad_T is per-cell = dx * dT/dx)
    f_mar_x = torch.tanh(mar_scale * gTx_t) * fl * surf_w
    f_mar_y = torch.tanh(mar_scale * gTy_t) * fl * surf_w
    f_mar_z = torch.tanh(mar_scale * gTz_t) * fl * surf_w

    # Universal normalized velocity & dimensionless superheat
    u0 = universal_velocity_scale(rho_l)
    u_norm = torch.clamp(u_in / max(u0, 1e-6), -8.0, 8.0) * (1.0 - solid_cell)
    superheat = torch.clamp((T_safe - float(T_liq)) / max(float(T_boil - T_liq), 1.0), -1.0, 2.5) * (phi >= 0.05).to(phi.dtype)
    sdf_norm = torch.clamp(sdf / max(float(sdf_band_cells), 1.0), -1.0, 1.0)

    feats = torch.cat(
        [
            phi, sdf_norm, fl, mobile_liq,      # 0..3:  phase & fluid state (4)
            u_norm,                              # 4..6:  universal u / U_0 (3)
            superheat,                           # 7:     dimensionless superheat (1)
            nx_u, ny_u, nz_u,                    # 8..10: unit outward normal (3)
            p_rec_log,                           # 11:    recoil magnitude (1)
            f_rec_x, f_rec_y, f_rec_z,           # 12..14: 3D recoil force vector (3)
            f_cap_x, f_cap_y, f_cap_z,           # 15..17: 3D capillary force vector (3)
            f_mar_x, f_mar_y, f_mar_z,           # 18..20: 3D Marangoni tangential vector (3)
        ],
        dim=1,
    )
    return feats, solid_cell, fl


class ChannelNorm3d(nn.Module):
    """Per-voxel channel LayerNorm (ZERO spatial pooling -> exact translation equivariance!)."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class EquivResBlock3D(nn.Module):
    """Strictly translation-equivariant 3D residual stencil (ChannelNorm3d + replicate padding)."""

    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c, c, kernel_size=3, padding=1, padding_mode="replicate"),
            ChannelNorm3d(c),
            nn.GELU(),
            nn.Conv3d(c, c, kernel_size=3, padding=1, padding_mode="replicate"),
            ChannelNorm3d(c),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class MimeticDualManifoldNS(nn.Module):
    """Neural-NS v3.0: Laser-Blind, Coordinate-Free Mimetic Staggered-MAC Navier-Stokes Operator.

    Architecture:
      1. Full-resolution 2-layer local 3D stencil (`ResBlock3D`, receptive field = 5 cells)
         capturing viscous shear & local pressure gradients WITHOUT stride-2 blurring.
      2. Sparse Surface Manifold Stream S (free-surface liquid/interface tokens carrying exact
         3D recoil, capillary, and Marangoni vectors) coupled bi-directionally with Sparse Active
         Fluid/Cavity Volume Stream V (incompressible liquid + immediate cavity void) via
         `CrossManifoldPhysicsAttention` (global elliptic pressure transmission in O(N_active)).
      3. Dedicated Staggered-Edge Vector Potential Head -> `mimetic_curl_mac_3d`:
         predicts `(Ax, Ay, Az)` on grid edges, strictly masks solid-incident & outer edges,
         and takes exact discrete curl -> `(ux, uy, uz)` with `div_MAC(u) == 0` identically!
    """

    def __init__(
        self,
        in_ch: int = 21,
        cond_in: int = 3,
        local_ch: int = 24,
        dim: int = 96,
        depth: int = 4,
        heads: int = 4,
        n_slices_s: int = 24,
        n_slices_v: int = 32,
        rho_l: float = 4420.0,
        a_scale: float = 3.0,
        half_y: bool = True,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.cond_in = int(cond_in)
        self.dim = int(dim)
        self.rho_l = float(rho_l)
        self.u0 = universal_velocity_scale(rho_l)
        self.a_scale = float(a_scale)
        self.half_y = bool(half_y)

        # Full-resolution local stencil (zero downsampling, zero spatial GroupNorm!)
        self.local_in = nn.Sequential(
            nn.Conv3d(in_ch, local_ch, kernel_size=3, padding=1, padding_mode="replicate"),
            ChannelNorm3d(local_ch),
            nn.GELU(),
        )
        self.local_res = EquivResBlock3D(local_ch)

        # Manifold token encoders (surface S & active fluid/cavity volume V)
        tok_in = in_ch + local_ch
        self.enc_s = nn.Sequential(nn.Linear(tok_in, dim), nn.LayerNorm(dim), nn.GELU())
        self.enc_v = nn.Sequential(nn.Linear(tok_in, dim), nn.LayerNorm(dim), nn.GELU())
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.blocks = nn.ModuleList([
            DualManifoldBlock(
                dim=dim, cond_dim=dim, heads=heads, n_slices_s=n_slices_s, n_slices_v=n_slices_v,
            )
            for _ in range(depth)
        ])
        self.norm_s = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)

        # Full-resolution decoder fusing local stencil + dual-manifold global pressure context
        dec_ch = local_ch + 2 * dim
        self.fuse = nn.Sequential(
            nn.Conv3d(dec_ch, 48, kernel_size=3, padding=1, padding_mode="replicate"),
            ChannelNorm3d(48),
            nn.GELU(),
            EquivResBlock3D(48),
        )
        # Edge potential predictor (cell features -> 3 vector potential components interpolated to edges)
        self.head_Ax = nn.Conv3d(48, 1, kernel_size=3, padding=1, padding_mode="replicate")
        self.head_Ay = nn.Conv3d(48, 1, kernel_size=3, padding=1, padding_mode="replicate")
        self.head_Az = nn.Conv3d(48, 1, kernel_size=3, padding=1, padding_mode="replicate")
        # Small non-zero init so gradients flow cleanly through mimetic curl from step 0
        for h in (self.head_Ax, self.head_Ay, self.head_Az):
            nn.init.normal_(h.weight, mean=0.0, std=0.01)
            nn.init.zeros_(h.bias)

    @staticmethod
    def _gather_padded(
        feat_flat: torch.Tensor,
        mask_bool: torch.Tensor,
        max_cap: int = 8192,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, C = feat_flat.shape
        device = feat_flat.device
        idx_list = []
        max_len = 1
        for b in range(B):
            idx = torch.nonzero(mask_bool[b], as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                idx = torch.zeros(1, dtype=torch.long, device=device)
            elif idx.numel() > max_cap:
                step = max(1, idx.numel() // max_cap)
                idx = idx[::step][:max_cap]
            idx_list.append(idx)
            max_len = max(max_len, int(idx.numel()))

        gathered = feat_flat.new_zeros((B, max_len, C))
        valid = torch.zeros((B, max_len), dtype=torch.bool, device=device)
        indices = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for b, idx in enumerate(idx_list):
            L = int(idx.numel())
            gathered[b, :L] = feat_flat[b, idx]
            valid[b, :L] = True
            indices[b, :L] = idx
        return gathered, valid, indices

    @staticmethod
    def _cell_to_edges(
        ax_c: torch.Tensor,
        ay_c: torch.Tensor,
        az_c: torch.Tensor,
        half_y: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Average cell-centered potential components onto exact staggered MAC edges."""
        # Ax lives on (Nx, Ny+1, Nz+1) -> average over 2x2 y-z cells
        if half_y:
            ay_p = torch.cat([ax_c[:, :, :, 0:1, :], ax_c, ax_c[:, :, :, -1:, :]], dim=3)
        else:
            ay_p = F.pad(ax_c, (0, 0, 1, 1, 0, 0), mode="replicate")
        ax_p = F.pad(ay_p, (1, 1, 0, 0, 0, 0), mode="replicate")
        Ax = 0.25 * (
            ax_p[:, :, :, :-1, :-1] + ax_p[:, :, :, 1:, :-1]
            + ax_p[:, :, :, :-1, 1:] + ax_p[:, :, :, 1:, 1:]
        )

        # Ay lives on (Nx+1, Ny, Nz+1) -> average over 2x2 x-z cells
        ay_xz = F.pad(ay_c, (1, 1, 0, 0, 1, 1), mode="replicate")
        Ay = 0.25 * (
            ay_xz[:, :, :-1, :, :-1] + ay_xz[:, :, 1:, :, :-1]
            + ay_xz[:, :, :-1, :, 1:] + ay_xz[:, :, 1:, :, 1:]
        )

        # Az lives on (Nx+1, Ny+1, Nz) -> average over 2x2 x-y cells
        if half_y:
            az_y = torch.cat([az_c[:, :, :, 0:1, :], az_c, az_c[:, :, :, -1:, :]], dim=3)
        else:
            az_y = F.pad(az_c, (0, 0, 1, 1, 0, 0), mode="replicate")
        az_xy = F.pad(az_y, (0, 0, 0, 0, 1, 1), mode="replicate")
        Az = 0.25 * (
            az_xy[:, :, :-1, :-1, :] + az_xy[:, :, 1:, :-1, :]
            + az_xy[:, :, :-1, 1:, :] + az_xy[:, :, 1:, 1:, :]
        )
        return Ax, Ay, Az

    def forward(
        self,
        feats: torch.Tensor,
        cond: torch.Tensor,
        solid_cell: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward pass: universal local physical state -> exact divergence-free MAC velocity [m/s]."""
        B, _, Nx, Ny, Nz = feats.shape
        N = Nx * Ny * Nz

        phi = feats[:, 0:1]
        sdf_norm = feats[:, 1:2]
        fl = feats[:, 2:3]
        mobile_liq = feats[:, 3:4]
        p_rec_log = feats[:, 11:12]

        # 1. Full-res local stencil
        h_loc = self.local_res(self.local_in(feats))

        # 2. Sparse dual-manifold masks (STRICTLY active melt/keyhole fluid & free surface only!)
        not_solid = (solid_cell < 0.5)
        near_liq = (F.max_pool3d(mobile_liq, kernel_size=5, stride=1, padding=2) > 0.5)
        # Surface manifold S: active free-surface band within melt/keyhole neighborhood
        surf_bool = (
            not_solid
            & near_liq
            & ((sdf_norm.abs() <= 0.42) | ((phi > 0.02) & (phi < 0.98)) | (p_rec_log > 0.01))
        ).reshape(B, N)
        # Volume manifold V: all mobile liquid + narrow cavity/HAZ buffer around melt pool
        vol_bool = (
            not_solid
            & ((mobile_liq > 0.5) | (near_liq & (sdf_norm > -0.6)) | (fl > 0.05))
        ).reshape(B, N)

        feat_flat = torch.cat([feats, h_loc], dim=1).flatten(2).transpose(1, 2)  # (B, N, in_ch+local_ch)
        s_raw, s_valid, s_idx = self._gather_padded(feat_flat, surf_bool, max_cap=6144)
        v_raw, v_valid, v_idx = self._gather_padded(feat_flat, vol_bool, max_cap=10240)

        # Pure local physical regime priors (0=boiling recoil wall vs 1=capillary/Marangoni rim for S;
        # 0=bulk liquid, 1=mushy/transition, 2=cavity void for V) — 100% coordinate-free!
        p_rec_s = s_raw[:, :, 11:12]
        w_boil = torch.sigmoid(4.0 * (p_rec_s - 0.15))
        logp_s = torch.log(torch.cat([w_boil, 1.0 - w_boil], dim=-1).clamp_min(1e-4))

        phi_v = v_raw[:, :, 0:1]
        fl_v = v_raw[:, :, 2:3]
        w_liq = torch.clamp(phi_v * fl_v, 0.0, 1.0)
        w_mush = torch.clamp(phi_v * (1.0 - fl_v), 0.0, 1.0)
        w_cav = torch.clamp(1.0 - phi_v, 0.0, 1.0)
        w_v = torch.cat([w_liq, w_mush, w_cav], dim=-1).clamp_min(1e-4)
        logp_v = torch.log(w_v / w_v.sum(dim=-1, keepdim=True))

        h_s = self.enc_s(s_raw)
        h_v = self.enc_v(v_raw)
        c_emb = self.cond_mlp(cond)
        s_vf = s_valid.to(h_s.dtype)
        v_vf = v_valid.to(h_v.dtype)

        for blk in self.blocks:
            h_s, h_v = blk(h_s, h_v, c_emb, logp_s, logp_v, s_vf, v_vf)
        h_s = self.norm_s(h_s) * s_vf.unsqueeze(-1)
        h_v = self.norm_v(h_v) * v_vf.unsqueeze(-1)

        # Scatter back onto full-resolution 3D grid
        s_grid = h_loc.new_zeros((B, N, self.dim))
        v_grid = h_loc.new_zeros((B, N, self.dim))
        s_grid.scatter_(1, s_idx.unsqueeze(-1).expand(-1, -1, self.dim), h_s.to(s_grid.dtype))
        v_grid.scatter_(1, v_idx.unsqueeze(-1).expand(-1, -1, self.dim), h_v.to(v_grid.dtype))
        s_3d = s_grid.transpose(1, 2).reshape(B, self.dim, Nx, Ny, Nz)
        v_3d = v_grid.transpose(1, 2).reshape(B, self.dim, Nx, Ny, Nz)

        # 3. Decode edge vector potentials & apply exact mimetic MAC curl in fp32!
        h_dec = self.fuse(torch.cat([h_loc, s_3d, v_3d], dim=1))
        scale = self.u0 * self.a_scale
        ax_c = self.head_Ax(h_dec).float() * scale
        ay_c = self.head_Ay(h_dec).float() * scale
        az_c = self.head_Az(h_dec).float() * scale
        Ax, Ay, Az = self._cell_to_edges(ax_c, ay_c, az_c, half_y=self.half_y)

        ux, uy, uz, u_cell = mimetic_curl_mac_3d(Ax, Ay, Az, solid_cell.float(), half_y=self.half_y)
        return {
            "ux_mac": ux,         # [m/s] exact div_MAC == 0
            "uy_mac": uy,         # [m/s]
            "uz_mac": uz,         # [m/s]
            "u_cell": u_cell,     # [m/s] (B, 3, Nx, Ny, Nz)
            "u_norm": u_cell / max(self.u0, 1e-6),
        }


class ExactWarpTransportEngine:
    """100% Exact GPU Warp Optics + Weymouth-Yue PLIC VOF + Two-Fluid Thermal Engine.

    Takes ONLY a divergence-free MAC face velocity field `(ux, uy, uz)` and advances `(phi, T, fl)`
    with zero momentum/pressure solve, exact machine-precision volume conservation, and exact
    First-Law thermal ledger.
    """

    def __init__(
        self,
        shape: tuple[int, int, int],
        dx: float,
        n_metal: int,
        material: TC4MaterialCard,
        laser_params: RayTraceLaserParameters,
        half_y: bool = True,
        T_boil: float = 3560.0,
        L_vap: float = 1.05e7,
        M_mol: float = 0.047867,
        evap_factor: float = 0.82,
        T_amb: float = 300.0,
        cfd_escalator: WarpCFDEscalator | None = None,
    ):
        self.shape = tuple(int(v) for v in shape)
        self.dx = float(dx)
        self.n_metal = int(n_metal)
        self.material = material
        self.laser_params = laser_params
        self.half_y = bool(half_y)
        self.T_amb = float(T_amb)
        self.escalator = cfd_escalator or WarpCFDEscalator(
            shape=self.shape, dx=self.dx, n_metal=self.n_metal, material=material,
            laser_params=laser_params, half_y=half_y, T_boil=T_boil, L_vap=L_vap,
            M_mol=M_mol, evap_factor=evap_factor, T_amb=T_amb,
        )
        self._state = None

    def sync_from_numpy(
        self,
        phi: np.ndarray,
        T: np.ndarray,
        u_cell: np.ndarray,
        unmelted_powder: np.ndarray,
    ):
        self._state = self.escalator._sync_state(phi, T, u_cell, unmelted_powder)
        return self._state

    def advance_with_mac_velocity(
        self,
        u_faces: tuple[np.ndarray, np.ndarray, np.ndarray],
        dt_s: float,
        beam_xy: tuple[float, float],
        power_w: float,
        project_vel: bool = False,
    ) -> dict:
        """Advance resident GPU state `(phi, T, fl)` by `dt_s` driven strictly by `u_faces`."""
        import warp as wp
        from lpbf_ops.gpu_resident import (
            _DEV,
            _WY_AXIS_ORDERS,
            _block_solid_faces,
            _pack_axis_from_3d_kernel,
            _post_thermal_update_kernel,
            _unpack_axis_to_3d_kernel,
            _void_cell_velocity,
            _void_transport_faces,
        )
        from lpbf_ops.two_fluid_thermal import two_fluid_thermal_step_device
        from lpbf_ops.vof_warp import (
            _plic_wy_cref_kernel,
            plic_flux_step_device,
            void_plic_planes,
            void_surface_density,
        )
        from lpbf_ops.void_transport import volume_budget
        from lpbf_ops.warp_kernels import trace_keyhole_rays_device

        st = self._state
        assert st is not None, "Call sync_from_numpy() before advance_with_mac_velocity()."
        cfg = st.flow_cfg
        mat = st.material
        nx, ny, nz = st.shape
        nc = st.nc
        dx, dy, dz = float(st.dx), float(st.dy), float(st.dz)
        n_metal = int(cfg.n_metal_layers or 0)
        n_top_exit = int(os.environ.get("LPBF_TOP_SPATTER_OUTFLOW", "0").strip())
        if not (0 < n_top_exit and 0 < n_metal < nz - n_top_exit - 2):
            n_top_exit = 0
        powder_freeze = os.getenv("LPBF_POWDER_FREEZE_MODE", "0").strip() == "1"
        fl_block_thr = float(os.getenv("LPBF_SOLID_BLOCK_FL", "0.25"))
        pin_layers = min(2, n_metal)
        void_thr = float(st.void_thr)
        mirror_y = bool(cfg.symmetry == (1, -1))

        # 1. Exact PLIC planes + surface area density + multi-bounce PLIC RayTrace
        planes = void_plic_planes(st.phi, nx, ny, nz, dx, dy, dz, mirror_y)
        if not hasattr(st, "_void_area"):
            st._void_area = wp.zeros_like(st.phi)
        area = void_surface_density(st.phi, planes, st._void_area, nx, ny, nz, dx, dy, dz)

        if float(power_w) > 1e-6:
            step_lp = replace(self.laser_params, power_w=float(power_w), y_symmetry=mirror_y)
            laser_info = trace_keyhole_rays_device(
                st.phi, st.fl, st.q_laser_vol,
                nx, ny, nz, dx, dy, dz,
                float(beam_xy[0]), float(beam_xy[1]), step_lp,
                device=_DEV, precision=cfg.warp_precision,
                temp_1d_w=st.T, plume_scale=0.0, void_planes=planes,
            )
        else:
            st.q_laser_vol.zero_()
            laser_info = {"effective_absorptivity": 0.0, "max_bounces_observed": 0}

        # 2. Upload MAC face velocities + anchored solid blocking (optional remap projection)
        wp.copy(st.ux, wp.from_numpy(np.ascontiguousarray(u_faces[0], dtype=np.float64).ravel(), device="cpu"))
        wp.copy(st.uy, wp.from_numpy(np.ascontiguousarray(u_faces[1], dtype=np.float64).ravel(), device="cpu"))
        wp.copy(st.uz, wp.from_numpy(np.ascontiguousarray(u_faces[2], dtype=np.float64).ravel(), device="cpu"))

        st._update_anchored_solid(n_metal, powder_freeze, fl_block_thr)
        if project_vel:
            if not hasattr(st.proj, "viscous_residual"):
                st.proj.viscous_residual = 0.0
            st._project_remap(dt_s, pin_layers, fl_block_thr)
        else:
            mc = st.mc
            components = (st.ux, st.uy, st.uz)
            indices = (mc["idx_x"], mc["idx_y"], mc["idx_z"])
            wp.copy(mc["phi_c"], st.phi)
            for d, (u, idx) in enumerate(zip(components, indices)):
                wp.launch(_pack_axis_from_3d_kernel, dim=idx.size, inputs=[
                    u, idx, mc["u_f"], wp.float64(0.0), d, nx, ny, nz, idx.size], device=_DEV)
            wp.launch(_block_solid_faces, dim=st.nf, inputs=[
                st.phi, st.fl, st._anchored, mc["left"], mc["right"], mc["blocked"], mc["u_f"],
                nz, pin_layers, wp.float64(void_thr), wp.float64(fl_block_thr)], device=_DEV)
            for d, (u, idx) in enumerate(zip(components, indices)):
                wp.launch(_unpack_axis_to_3d_kernel, dim=idx.size, inputs=[
                    mc["u_f"], idx, u, d, nx, ny, nz, idx.size], device=_DEV)

        # 3. Exact single-phase void transport faces + sub-cycled Weymouth-Yue PLIC VOF
        wp.launch(_void_cell_velocity, dim=nc, inputs=[
            st.phi, st.ux, st.uy, st.uz, st._carry, ny, nz, wp.float64(void_thr)], device=_DEV)
        for target, source in zip(st._transport, (st.ux, st.uy, st.uz)):
            wp.copy(target, source)
        transport = st._transport
        wp.launch(_void_transport_faces, dim=nc, inputs=[
            st.phi, st._carry, *transport, nx, ny, nz, wp.float64(void_thr)], device=_DEV)

        umax_x, umax_y, umax_z = st._gpu_max_abs_3(
            transport[0], (nx + 1) * ny * nz,
            transport[1], nx * (ny + 1) * nz,
            transport[2], nx * ny * (nz + 1),
        )
        co_max = max(umax_x * dt_s / dx, umax_y * dt_s / dy, umax_z * dt_s / dz)
        n_vof_sub = max(1, int(math.ceil(co_max / max(cfg.max_vof_cfl, 1e-3))))
        sum_co = dt_s * (umax_x / dx + umax_y / dy + umax_z / dz)
        if 4.0 * sum_co > n_vof_sub:
            wp.launch(volume_budget, dim=nc, inputs=[
                *transport, st.scale_c, wp.vec3d(dt_s / dx, dt_s / dy, dt_s / dz), ny, nz, 0], device=_DEV)
            max_swept = st._gpu_max_abs_1(st.scale_c, nc)
            n_vof_sub = max(n_vof_sub, int(math.ceil(2.0 * max_swept)))
        n_vof_sub = min(n_vof_sub, 32)
        dt_vof = dt_s / n_vof_sub

        wp.copy(st.phi_prev, st.phi, count=nc)
        st._ensure_vof_slots(n_vof_sub)
        if not hasattr(st, "_wy_cref"):
            st._wy_cref = wp.zeros(nc, dtype=wp.float64, device=_DEV)
        wp.launch(_plic_wy_cref_kernel, dim=nc, inputs=[st.phi_prev, st._wy_cref, nc], device=_DEV)
        wy_cref_w = st._wy_cref

        gpu_vof_records = []
        phi_cur_in = st.phi_prev
        for sub_i in range(n_vof_sub):
            slot = st._vof_slots[sub_i]
            axis_order = _WY_AXIS_ORDERS[st._wy_counter % 3]
            st._wy_counter += 1
            plic_flux_step_device(
                phi_cur_in, slot["phi"],
                transport,
                (slot["fx"], slot["fy"], slot["fz"]),
                dt_vof, dx, dy, dz, nx, ny, nz,
                reuse_normals=False, axis_order=axis_order,
                weymouth_yue=True, clip_output=True,
                void_threshold=void_thr, mirror_y=mirror_y,
                initial_planes=planes if sub_i == 0 else None,
                budget_checked=True, c_ref_override=wy_cref_w,
            )
            gpu_vof_records.append((slot["phi"], (slot["fx"], slot["fy"], slot["fz"]), axis_order, wy_cref_w))
            phi_cur_in = slot["phi"]
        wp.copy(st.phi, phi_cur_in, count=nc)

        # 4. Exact GPU Two-Fluid Thermal + implicit HK evap + WY flux-consistent enthalpy advection
        cp_gas = float(os.environ.get("LPBF_CP_GAS", "520.0"))
        k_gas = float(os.environ.get("LPBF_K_GAS", "0.02"))
        Cg = float(cfg.rho_gas) * cp_gas
        cp_min = float(np.min(mat.cp_nodes))
        k_max_metal = float(os.environ.get("LPBF_K_LIQUID_CLAMP", str(float(np.max(mat.k_nodes)))))
        alpha_max = max(k_max_metal / max(mat.rho_s * cp_min, 1.0), k_gas / max(Cg, 1.0))
        fo_sum = alpha_max * dt_s * (3.0 / (dx * dx))
        safe_max_fo = min(max(cfg.max_cond_fo, 1e-3), 0.24)
        n_cond_sub = max(1, int(math.ceil(fo_sum / safe_max_fo)))

        ledger = {}
        two_fluid_thermal_step_device(
            st.T, st.phi_prev, st.fl, st.q_laser_vol,
            gpu_vof_records, transport,
            nx, ny, nz, dx, dy, dz, dt_s, dt_vof, n_cond_sub,
            mat, Cg, k_gas,
            enable_evaporation=cfg.enable_evaporation,
            evap_factor=cfg.evap_factor,
            bottom_temperature_K=cfg.bottom_temperature_K,
            T_ambient=self.T_amb,
            open_top=st.open_top_p,
            evap_T_boil_K=cfg.T_boil_K,
            evap_L_vap=getattr(cfg, "L_vap_J_per_kg", 1.05e7),
            evap_M_mol=getattr(cfg, "M_mol_kg_per_mol", 0.047867),
            compute_evap_power=True, void_ledger=ledger,
            exit_start=nz - n_top_exit, void_mirror_y=mirror_y, void_area=area,
        )
        wp.launch(
            _post_thermal_update_kernel, dim=nc,
            inputs=[
                st.T, st.fl, st.T_peak, st.phi,
                wp.float64(mat.T_sol), wp.float64(1.0 / max(mat.T_liq - mat.T_sol, 1e-12)),
                wp.float64(self.T_amb), n_metal, int(n_top_exit), nx, ny, nz,
            ],
            device=_DEV,
        )
        return {
            "n_vof_sub": n_vof_sub,
            "n_cond_sub": n_cond_sub,
            "eta_eff": float(laser_info.get("effective_absorptivity", 0.0)),
            "max_bounces": int(laser_info.get("max_bounces_observed", 0)),
            "heat_residual_J": float(ledger.get("heat_residual_J", 0.0)),
            "laser_J": float(ledger.get("laser_J", 0.0)),
        }

    def read_state_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        st = self._state
        phi = st.phi.numpy().reshape(self.shape).astype(np.float32)
        T = st.T.numpy().reshape(self.shape).astype(np.float32)
        u_f = (
            st.ux.numpy().reshape(self.shape[0] + 1, self.shape[1], self.shape[2]),
            st.uy.numpy().reshape(self.shape[0], self.shape[1] + 1, self.shape[2]),
            st.uz.numpy().reshape(self.shape[0], self.shape[1], self.shape[2] + 1),
        )
        u_c = _mac_faces_to_cell_vel(u_f)
        unmelted = st._unmelted_powder.numpy().reshape(self.shape) > 0
        return phi, T, u_c, unmelted


def embed_window_mac_velocity(
    ux_w: np.ndarray,
    uy_w: np.ndarray,
    uz_w: np.ndarray,
    full_shape: tuple[int, int, int],
    n_metal: int,
    beam_x_m: float,
    dx: float,
    spec: WindowSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embed active-window MAC face velocities into full 3D MAC arrays (exact zero outside window)."""
    nx, ny, nz = full_shape
    ux_full = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy_full = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz_full = np.zeros((nx, ny, nz + 1), dtype=np.float64)

    wx, wy, wz = spec.shape
    x0, y0, z0 = window_bounds(full_shape, n_metal, beam_x_m, dx, spec)
    x1, y1, z1 = x0 + wx, y0 + wy, z0 + wz
    ix0 = max(x0, 0); ix1 = min(x1, nx)
    iy0 = max(y0, 0); iy1 = min(y1, ny)
    iz0 = max(z0, 0); iz1 = min(z1, nz)
    wx0 = ix0 - x0; wx1 = wx0 + (ix1 - ix0)
    wy0 = iy0 - y0; wy1 = wy0 + (iy1 - iy0)
    wz0 = iz0 - z0; wz1 = wz0 + (iz1 - iz0)

    ux_full[ix0 : ix1 + 1, iy0:iy1, iz0:iz1] = ux_w[wx0 : wx1 + 1, wy0:wy1, wz0:wz1]
    uy_full[ix0:ix1, iy0 : iy1 + 1, iz0:iz1] = uy_w[wx0:wx1, wy0 : wy1 + 1, wz0:wz1]
    uz_full[ix0:ix1, iy0:iy1, iz0 : iz1 + 1] = uz_w[wx0:wx1, wy0:wy1, wz0 : wz1 + 1]
    return ux_full, uy_full, uz_full


class NeuralNSSolver:
    """First-Principles 2-Substage Symplectic Physics-AI Rollout Engine (Neural-NS v3.0).

    Per macro-step `dt_macro_s`:
      Stage 1 (dt/2): Exact Warp Optics + PLIC VOF + Two-Fluid Thermal using current `u_mac^n`.
      Stage 2 (AI):   1× laser-blind, coordinate-free `MimeticDualManifoldNS` predicts exact
                      `div_MAC == 0` velocity `u_mac^{n+1}` from refreshed `(phi^{1/2}, T^{1/2}, u^n)`.
      Stage 3 (dt/2): Exact Warp Optics + PLIC VOF + Two-Fluid Thermal using predicted `u_mac^{n+1}`.
    """

    def __init__(
        self,
        model: MimeticDualManifoldNS,
        material: TC4MaterialCard,
        window_spec: WindowSpec,
        laser_params: RayTraceLaserParameters,
        shape: tuple[int, int, int],
        dx: float,
        n_metal: int,
        half_y: bool = True,
        T_boil: float = 3560.0,
        L_vap: float = 1.05e7,
        M_mol: float = 0.047867,
        evap_factor: float = 0.82,
        T_amb: float = 300.0,
        device: str | torch.device = "cuda",
        use_amp: bool = True,
        project_vel: bool = False,
        fast_fp32: bool = False,
        enable_cfd_escalation: bool = False,
        esc_throat_cells: float = 2.0,
        esc_t_max_K: float = 5800.0,
        esc_u_max_m_s: float = 35.0,
        cfd_escalator: WarpCFDEscalator | None = None,
    ):
        self.device = torch.device(device if (torch.cuda.is_available() or str(device) == "cpu") else "cpu")
        self.model = model.to(self.device).eval()
        self.material = material
        self.spec = window_spec
        self.laser_params = laser_params
        self.shape = tuple(int(v) for v in shape)
        self.dx = float(dx)
        self.n_metal = int(n_metal)
        self.half_y = bool(half_y)
        self.T_boil = float(T_boil)
        self.L_vap = float(L_vap)
        self.M_mol = float(M_mol)
        self.evap_factor = float(evap_factor)
        self.T_amb = float(T_amb)
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.project_vel = bool(project_vel)
        self.fast_fp32 = bool(fast_fp32)
        self.enable_cfd_escalation = bool(enable_cfd_escalation)
        self.esc_throat_cells = float(esc_throat_cells)
        self.esc_t_max_K = float(esc_t_max_K)
        self.esc_u_max_m_s = float(esc_u_max_m_s)

        if self.fast_fp32:
            from .fast_warp_transport import FastWarpTransportEngine
            self.engine = FastWarpTransportEngine(
                shape=self.shape, dx=self.dx, n_metal=self.n_metal, material=material,
                laser_params=laser_params, half_y=half_y, T_boil=T_boil, L_vap=L_vap,
                M_mol=M_mol, evap_factor=evap_factor, T_amb=T_amb, cfd_escalator=cfd_escalator,
            )
        else:
            self.engine = ExactWarpTransportEngine(
                shape=self.shape, dx=self.dx, n_metal=self.n_metal, material=material,
                laser_params=laser_params, half_y=half_y, T_boil=T_boil, L_vap=L_vap,
                M_mol=M_mol, evap_factor=evap_factor, T_amb=T_amb, cfd_escalator=cfd_escalator,
            )

    def _extract_window_torch(
        self,
        arr_t: torch.Tensor,
        beam_x_m: float,
        pad_below: float = 0.0,
        pad_above: float = 0.0,
        pad_side: float = 0.0,
    ) -> torch.Tensor:
        """Zero-copy GPU window extraction matching extract_moving_window_np."""
        has_ch = (arr_t.ndim == 4)
        data = arr_t if has_ch else arr_t.unsqueeze(0)
        C, nx, ny, nz = data.shape
        wx, wy, wz = self.spec.shape
        ix0, iy0, iz0 = window_bounds((nx, ny, nz), self.n_metal, beam_x_m, self.dx, self.spec)

        out = torch.full((C, wx, wy, wz), float(pad_side), dtype=torch.float32, device=data.device)
        if pad_below != pad_side or pad_above != pad_side:
            k_sub_w = int(self.n_metal) - iz0
            if k_sub_w > 0:
                out[:, :, :, : min(wz, k_sub_w)] = float(pad_below)
            if k_sub_w < wz:
                out[:, :, :, max(0, k_sub_w) :] = float(pad_above)

        gx0, gx1 = max(0, ix0), min(nx, ix0 + wx)
        gy0, gy1 = max(0, iy0), min(ny, iy0 + wy)
        gz0, gz1 = max(0, iz0), min(nz, iz0 + wz)
        if gx1 > gx0 and gy1 > gy0 and gz1 > gz0:
            out[:, gx0 - ix0 : gx1 - ix0, gy0 - iy0 : gy1 - iy0, gz0 - iz0 : gz1 - iz0] = (
                data[:, gx0:gx1, gy0:gy1, gz0:gz1]
            )
        return out if has_ch else out[0]

    @torch.no_grad()
    def predict_mac_velocity_gpu_resident(self, beam_x_m: float, dt_macro_s: float) -> tuple[float, float]:
        """Zero-copy GPU inference reading FastWarpTransportEngine VRAM tensors & writing MAC faces in-place."""
        from .fast_warp_transport import gpu_narrow_sdf_torch

        eng = self.engine
        phi_w = self._extract_window_torch(eng.phi_t, beam_x_m, pad_below=1.0, pad_above=0.0)
        T_w = self._extract_window_torch(eng.T_t, beam_x_m, pad_below=self.T_amb, pad_above=self.T_amb, pad_side=self.T_amb)
        u_w = self._extract_window_torch(eng.read_cell_velocity_torch(), beam_x_m, pad_below=0.0, pad_above=0.0, pad_side=0.0)

        phi_t = phi_w[None, None]
        sdf_t = gpu_narrow_sdf_torch(phi_t, band=self.spec.sdf_band_cells)
        T_t = T_w[None, None]
        u_t = u_w[None]

        feats, solid_cell, _ = build_local_ns_features_torch(
            phi_t, sdf_t, T_t, u_t, dx=self.dx,
            T_sol=float(self.material.T_sol), T_liq=float(self.material.T_liq),
            T_boil=self.T_boil, L_vap=self.L_vap, M_mol=self.M_mol,
            rho_l=float(self.material.rho_s), sdf_band_cells=self.spec.sdf_band_cells,
            half_y=self.half_y,
        )
        cond_np = build_universal_ns_cond(dt_macro_s, self.dx, float(self.material.rho_s))
        cond_t = torch.from_numpy(cond_np[None]).to(self.device)

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            out = self.model(feats, cond_t, solid_cell)

        ux_w = out["ux_mac"][0, 0].float()
        uy_w = out["uy_mac"][0, 0].float()
        uz_w = out["uz_mac"][0, 0].float()
        div_max = float(mac_divergence_3d(out["ux_mac"], out["uy_mac"], out["uz_mac"]).abs().max().item())
        u_max = float(max(float(ux_w.abs().max().item()), float(uy_w.abs().max().item()), float(uz_w.abs().max().item())))

        # Embed directly into engine GPU MAC tensors (zero host copy!)
        nx, ny, nz = self.shape
        wx, wy, wz = self.spec.shape
        x0, y0, z0 = window_bounds(self.shape, self.n_metal, beam_x_m, self.dx, self.spec)
        x1, y1, z1 = x0 + wx, y0 + wy, z0 + wz
        ix0 = max(x0, 0); ix1 = min(x1, nx)
        iy0 = max(y0, 0); iy1 = min(y1, ny)
        iz0 = max(z0, 0); iz1 = min(z1, nz)
        wx0 = ix0 - x0; wx1 = wx0 + (ix1 - ix0)
        wy0 = iy0 - y0; wy1 = wy0 + (iy1 - iy0)
        wz0 = iz0 - z0; wz1 = wz0 + (iz1 - iz0)

        eng.ux_t.zero_()
        eng.uy_t.zero_()
        eng.uz_t.zero_()
        eng.ux_t[ix0 : ix1 + 1, iy0:iy1, iz0:iz1].copy_(ux_w[wx0 : wx1 + 1, wy0:wy1, wz0:wz1])
        eng.uy_t[ix0:ix1, iy0 : iy1 + 1, iz0:iz1].copy_(uy_w[wx0:wx1, wy0 : wy1 + 1, wz0:wz1])
        eng.uz_t[ix0:ix1, iy0:iy1, iz0 : iz1 + 1].copy_(uz_w[wx0:wx1, wy0:wy1, wz0 : wz1 + 1])
        return div_max, u_max

    @torch.no_grad()
    def predict_mac_velocity(
        self,
        phi: np.ndarray,
        T: np.ndarray,
        u_cell: np.ndarray,
        beam_x_m: float,
        dt_macro_s: float,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray, float]:
        """Run laser-blind, coordinate-free MimeticDualManifoldNS on active window -> full MAC velocity."""
        phi_w = extract_moving_window_np(phi, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=1.0, pad_above=0.0)
        T_w = extract_moving_window_np(T, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=self.T_amb, pad_above=self.T_amb, pad_side=self.T_amb)
        u_w = extract_moving_window_np(u_cell, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        sdf_w = phi_to_narrow_sdf(phi_w, band_cells=self.spec.sdf_band_cells)

        phi_t = torch.from_numpy(phi_w[None, None]).to(self.device)
        sdf_t = torch.from_numpy(sdf_w[None, None]).to(self.device)
        T_t = torch.from_numpy(T_w[None, None]).to(self.device)
        u_t = torch.from_numpy(u_w[None]).to(self.device)

        feats, solid_cell, _ = build_local_ns_features_torch(
            phi_t, sdf_t, T_t, u_t, dx=self.dx,
            T_sol=float(self.material.T_sol), T_liq=float(self.material.T_liq),
            T_boil=self.T_boil, L_vap=self.L_vap, M_mol=self.M_mol,
            rho_l=float(self.material.rho_s), sdf_band_cells=self.spec.sdf_band_cells,
            half_y=self.half_y,
        )
        cond_np = build_universal_ns_cond(dt_macro_s, self.dx, float(self.material.rho_s))
        cond_t = torch.from_numpy(cond_np[None]).to(self.device)

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            out = self.model(feats, cond_t, solid_cell)

        ux_w = out["ux_mac"][0, 0].float().cpu().numpy()
        uy_w = out["uy_mac"][0, 0].float().cpu().numpy()
        uz_w = out["uz_mac"][0, 0].float().cpu().numpy()
        div_max = float(mac_divergence_3d(out["ux_mac"], out["uy_mac"], out["uz_mac"]).abs().max().item())

        u_faces_full = embed_window_mac_velocity(
            ux_w, uy_w, uz_w, self.shape, self.n_metal, beam_x_m, self.dx, self.spec,
        )
        u_cell_full = _mac_faces_to_cell_vel(u_faces_full)
        return u_faces_full, u_cell_full, div_max

    @torch.no_grad()
    def rollout_trajectory(
        self,
        phi0: np.ndarray,
        T0: np.ndarray,
        u0: np.ndarray,
        schedule: list[dict],
        dt_macro_s: float,
        speed_m_s: float,
        unmelted_powder0: np.ndarray,
    ) -> dict:
        """Autoregressive blind rollout using 2-substage exact Warp PLIC+Thermal + Mimetic Neural-NS."""
        phi = np.asarray(phi0, dtype=np.float32).copy()
        T = np.asarray(T0, dtype=np.float32).copy()
        u_cell = np.asarray(u0, dtype=np.float32).copy()
        u_faces = _cell_vel_to_mac_faces(u_cell, half_y=self.half_y)
        pw = np.asarray(unmelted_powder0, dtype=bool).copy()
        vol0 = float(phi.sum())

        self.engine.sync_from_numpy(phi, T, u_cell, pw)
        history = []

        for step_idx, item in enumerate(schedule):
            t0 = time.perf_counter()
            bx = float(item["beam_x_m"])
            by = float(item.get("beam_y_m", 0.0))
            pw_w = float(item["power_w"])
            bx_mid = bx + 0.5 * float(speed_m_s) * float(dt_macro_s)

            if self.fast_fp32:
                # Zero-copy FP32 GPU-native 2-substage symplectic step!
                info1 = self.engine.advance_substage(0.5 * float(dt_macro_s), (bx, by), pw_w)
                t_ai0 = time.perf_counter()
                div_mac_max, u_max = self.predict_mac_velocity_gpu_resident(bx_mid, float(dt_macro_s))
                t_ai_ms = (time.perf_counter() - t_ai0) * 1e3
                info2 = self.engine.advance_substage(0.5 * float(dt_macro_s), (bx_mid, by), pw_w)
                phi_new, T_new, u_cell_next, pw_new = self.engine.read_state_numpy()
                q_res_rel = 0.0
            else:
                # Substage 1 (dt/2): Exact Warp Optics + PLIC VOF + Thermal with current u_faces^n
                info1 = self.engine.advance_with_mac_velocity(
                    u_faces, 0.5 * float(dt_macro_s), (bx, by), pw_w, project_vel=self.project_vel,
                )
                phi_mid, T_mid, u_mid_cell, pw_mid = self.engine.read_state_numpy()

                # Stage 2: 1× Laser-Blind MimeticDualManifoldNS predicts exact div_MAC==0 u^{n+1}
                t_ai0 = time.perf_counter()
                u_faces_next, u_cell_next, div_mac_max = self.predict_mac_velocity(
                    phi_mid, T_mid, u_mid_cell, bx_mid, float(dt_macro_s),
                )
                t_ai_ms = (time.perf_counter() - t_ai0) * 1e3

                # Substage 3 (dt/2): Exact Warp Optics + PLIC VOF + Thermal with predicted u_faces^{n+1}
                info2 = self.engine.advance_with_mac_velocity(
                    u_faces_next, 0.5 * float(dt_macro_s), (bx_mid, by), pw_w, project_vel=self.project_vel,
                )
                phi_new, T_new, _, pw_new = self.engine.read_state_numpy()
                u_max = float(max(np.abs(u_faces_next[0]).max(), np.abs(u_faces_next[1]).max(), np.abs(u_faces_next[2]).max()))
                q_res_rel = abs(info1["heat_residual_J"] + info2["heat_residual_J"]) / max(abs(info1["laser_J"] + info2["laser_J"]), 1e-12)

            throat = estimate_keyhole_throat_cells(phi_new, self.n_metal, self.half_y)
            mode = "AI_NEURAL_NS"
            n_cfd_sub = 0
            esc_flag = (
                (float(T_new.max()) > self.esc_t_max_K)
                or (u_max > self.esc_u_max_m_s)
                or (throat > 0.0 and throat <= self.esc_throat_cells)
            )

            if self.enable_cfd_escalation and esc_flag and self.engine.escalator is not None:
                phi_new, T_new, u_cell_next, pw_new, _, cfd_info = self.engine.escalator.advance_macro_step(
                    phi=phi, T=T, u_cell=u_cell, unmelted_powder=pw,
                    beam_x_m=bx, beam_y_m=by, power_w=pw_w,
                    speed_m_s=speed_m_s, dt_macro_s=dt_macro_s,
                )
                u_faces_next = _cell_vel_to_mac_faces(u_cell_next, half_y=self.half_y)
                self.engine.sync_from_numpy(phi_new, T_new, u_cell_next, pw_new)
                mode = "CFD_ESCALATED"
                n_cfd_sub = int(cfd_info["n_cfd_substeps"])

            phi, T, u_cell, pw = phi_new, T_new, u_cell_next, pw_new
            if not self.fast_fp32:
                u_faces = u_faces_next
            total_ms = (time.perf_counter() - t0) * 1e3
            m = compute_melt_and_keyhole_metrics(
                phi, T, self.dx * 1e6, self.n_metal, float(self.material.T_liq), self.half_y,
            )
            m.update(
                {
                    "step": step_idx + 1,
                    "t_us": float(item["t_us"]),
                    "mode": mode,
                    "n_cfd_substeps": n_cfd_sub,
                    "dV_V": (m["metal_vol_cells"] - vol0) / max(vol0, 1.0),
                    "div_mac_max": div_mac_max,
                    "u_max_m_s": u_max,
                    "eta_eff": float(info2["eta_eff"]),
                    "q_res_rel": q_res_rel,
                    "t_ai_ms": t_ai_ms,
                    "t_total_ms": total_ms,
                }
            )
            history.append(m)

        return {
            "phi_final": phi,
            "T_final": T,
            "u_final": u_cell,
            "unmelted_powder_final": pw,
            "history": history,
        }
