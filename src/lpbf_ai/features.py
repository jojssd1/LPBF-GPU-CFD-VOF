"""Dimensionless moving-window features, narrow-band SDF (Scheme A), and exact
material-card enthalpy-temperature inversion for OS-GeoTransolver.

Design invariants (learned from lpbf-anyfield zero-shot generalization):
  1. ZERO global (x, y) coordinates: all spatial coordinates are strictly relative
     to the instantaneous laser spot (xi/r0, y/r0, (z - z_sub)/r0).
  2. Sharp Scheme-A interface representation: narrow-band signed distance field
     (in cell units, positive in metal, negative in void) mapped smoothly and
     differentiably via sigma(sharpness * s), plus exact narrow-band volume shift.
  3. Exact latent-heat fidelity: predict enthalpy increments and invert via the
     piecewise-linear TC4MaterialCard enthalpy-temperature lookup in PyTorch.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn

from lpbf_ops.recoil import recoil_pressure, evaporative_heat_flux


@dataclass(frozen=True)
class WindowSpec:
    """Laser-centered local 3D active window in grid-cell offsets.

    Default (64 x 32 x 112) at dx=4 um covers:
      xi in [-192, +64] um, y in [0, 128] um (half-y), z - z_sub in [-352, +96] um.
    Dimensions are multiples of 4 for clean stride-2 stem & skip alignment.
    """
    nx_back: int = 48
    nx_front: int = 16
    ny: int = 32
    nz_below: int = 88
    nz_above: int = 24
    sdf_band_cells: float = 4.0
    sdf_sharpness: float = 3.0

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.nx_back + self.nx_front, self.ny, self.nz_below + self.nz_above)


def phi_to_narrow_sdf(phi: np.ndarray, band_cells: float = 4.0) -> np.ndarray:
    """Convert VOF fraction phi in [0, 1] to a sub-cell narrow-band signed distance
    field in cell units: positive inside metal (phi > 0.5), negative in void (phi < 0.5),
    clipped to [-band_cells, +band_cells].
    """
    p = np.asarray(phi, dtype=np.float64)
    inside = p >= 0.5
    if not inside.any():
        return np.full(p.shape, -float(band_cells), dtype=np.float32)
    if inside.all():
        return np.full(p.shape, float(band_cells), dtype=np.float32)

    d_in = distance_transform_edt(inside)       # >= 1 inside metal, 0 outside
    d_out = distance_transform_edt(~inside)     # >= 1 in void, 0 inside
    # Shift by 0.5 so zero contour lies between cell centers; refine interface band with (p - 0.5)
    sdf = np.where(inside, d_in - 0.5, -(d_out - 0.5))
    iface = (p > 1e-4) & (p < 1.0 - 1e-4) & (np.abs(sdf) <= 1.0)
    sdf = np.where(iface, np.clip(p - 0.5, -0.5, 0.5), sdf)
    return np.clip(sdf, -float(band_cells), float(band_cells)).astype(np.float32)


def sdf_to_phi_torch(sdf_cells: torch.Tensor, sharpness: float = 3.0) -> torch.Tensor:
    """Differentiable sharp Heaviside mapping narrow-band SDF [cells] -> phi in (0, 1)."""
    return torch.sigmoid(float(sharpness) * sdf_cells)


def volume_conserving_shift_sdf(
    sdf_pred: torch.Tensor,
    target_vol: torch.Tensor,
    active_mask: torch.Tensor,
    sharpness: float = 3.0,
    band_cells: float = 4.0,
    n_iters: int = 14,
) -> torch.Tensor:
    """Find a scalar level-set shift delta_s via differentiable bisection so that
    sum(active_mask * sigmoid(sharpness * (sdf_pred + delta_s))) == target_vol.

    Preserves exact metal volume in the mobile region while keeping frozen substrate
    and undisturbed cold powder untouched.
    sdf_pred, active_mask: (B, 1, X, Y, Z); target_vol: (B, 1, 1, 1, 1)
    """
    B = sdf_pred.shape[0]
    lo = torch.full((B, 1, 1, 1, 1), -2.5, dtype=sdf_pred.dtype, device=sdf_pred.device)
    hi = torch.full((B, 1, 1, 1, 1), +2.5, dtype=sdf_pred.dtype, device=sdf_pred.device)
    s_base = sdf_pred.detach()
    m = active_mask.detach()
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        v_mid = (torch.sigmoid(float(sharpness) * (s_base + mid)) * m).sum(dim=(1, 2, 3, 4), keepdim=True)
        too_low = v_mid < target_vol
        lo = torch.where(too_low, mid, lo)
        hi = torch.where(too_low, hi, mid)
    delta = 0.5 * (lo + hi)
    return torch.clamp(sdf_pred + delta * active_mask, -float(band_cells), float(band_cells))


def window_bounds(
    full_shape: tuple[int, int, int],
    n_metal: int,
    beam_x_m: float,
    dx: float,
    spec: WindowSpec,
) -> tuple[int, int, int]:
    """Return global start indices (ix0, iy0, iz0) of the moving window."""
    ix_b = int(round(float(beam_x_m) / float(dx)))
    ix0 = ix_b - spec.nx_back
    iy0 = 0
    iz0 = int(n_metal) - spec.nz_below
    return ix0, iy0, iz0


def extract_moving_window_np(
    arr: np.ndarray,
    n_metal: int,
    beam_x_m: float,
    dx: float,
    spec: WindowSpec,
    pad_below: float = 0.0,
    pad_above: float = 0.0,
    pad_side: float = 0.0,
) -> np.ndarray:
    """Extract a (wx, wy, wz) or (C, wx, wy, wz) sub-array centered on beam_x_m.

    Out-of-bounds indices are cleanly filled using physical padding values:
    `pad_below` for k < n_metal (substrate), `pad_above` for k >= n_metal (gas),
    and `pad_side` if specified for non-z fields.
    """
    has_ch = arr.ndim == 4
    data = arr if has_ch else arr[None]
    C, nx, ny, nz = data.shape
    wx, wy, wz = spec.shape
    ix0, iy0, iz0 = window_bounds((nx, ny, nz), n_metal, beam_x_m, dx, spec)

    out = np.full((C, wx, wy, wz), float(pad_side), dtype=np.float32)
    if pad_below != pad_side or pad_above != pad_side:
        k_sub_w = int(n_metal) - iz0
        if k_sub_w > 0:
            out[:, :, :, : min(wz, k_sub_w)] = float(pad_below)
        if k_sub_w < wz:
            out[:, :, :, max(0, k_sub_w) :] = float(pad_above)

    # Overlap region between global [0..nx) and window [ix0..ix0+wx)
    gx0, gx1 = max(0, ix0), min(nx, ix0 + wx)
    gy0, gy1 = max(0, iy0), min(ny, iy0 + wy)
    gz0, gz1 = max(0, iz0), min(nz, iz0 + wz)
    if gx1 > gx0 and gy1 > gy0 and gz1 > gz0:
        out[:, gx0 - ix0 : gx1 - ix0, gy0 - iy0 : gy1 - iy0, gz0 - iz0 : gz1 - iz0] = (
            data[:, gx0:gx1, gy0:gy1, gz0:gz1]
        )
    return out if has_ch else out[0]


def scatter_moving_window_np(
    full_arr: np.ndarray,
    win_arr: np.ndarray,
    n_metal: int,
    beam_x_m: float,
    dx: float,
    spec: WindowSpec,
    margin_x_back: int = 2,
) -> np.ndarray:
    """Write updated window values back into a copy of `full_arr`, optionally leaving
    a small trailing buffer `margin_x_back` to avoid boundary seams."""
    has_ch = full_arr.ndim == 4
    dst = full_arr.copy() if has_ch else full_arr[None].copy()
    src = win_arr if has_ch else win_arr[None]
    _, nx, ny, nz = dst.shape
    wx, wy, wz = spec.shape
    ix0, iy0, iz0 = window_bounds((nx, ny, nz), n_metal, beam_x_m, dx, spec)

    wx_lo = max(0, int(margin_x_back)) if ix0 > 0 else 0
    gx0, gx1 = max(0, ix0 + wx_lo), min(nx, ix0 + wx)
    gy0, gy1 = max(0, iy0), min(ny, iy0 + wy)
    gz0, gz1 = max(0, iz0), min(nz, iz0 + wz)
    if gx1 > gx0 and gy1 > gy0 and gz1 > gz0:
        dst[:, gx0:gx1, gy0:gy1, gz0:gz1] = src[
            :, gx0 - ix0 : gx1 - ix0, gy0 - iy0 : gy1 - iy0, gz0 - iz0 : gz1 - iz0
        ]
    return dst if has_ch else dst[0]


def material_enthalpy_unclamped(material, temperature: np.ndarray) -> np.ndarray:
    """Exact TC4MaterialCard volumetric enthalpy H(T) [J/m^3] without 4500 K clamping.

    Matches `material.enthalpy_from_temperature(T)` on the card's tabulated range
    and smoothly continues cp(T_max) * (T - T_max) up to arbitrary keyhole peak
    temperatures (e.g. 5000-8000 K) so H(T) stays strictly monotone everywhere.
    """
    T = np.asarray(temperature, dtype=np.float64)
    T_nodes = np.asarray(material.T_nodes, dtype=np.float64)
    cp_nodes = np.asarray(material.cp_nodes, dtype=np.float64)
    T_lo = 250.0
    T_hi = max(8000.0, float(T_nodes[-1]), float(np.max(T)) + 10.0) if T.size else 8000.0
    # Dense 1 K reference grid matching TC4MaterialCard._T_grid integration starting at 293.15 K
    t0 = 293.15
    grid = np.linspace(T_lo, T_hi, int(round(T_hi - T_lo)) + 1, dtype=np.float64)
    cp_g = np.interp(grid, T_nodes, cp_nodes, left=float(cp_nodes[0]), right=float(cp_nodes[-1]))
    dT = np.diff(grid)
    sens = np.concatenate([[0.0], np.cumsum(0.5 * (cp_g[:-1] + cp_g[1:]) * dT)])
    # Anchor H(293.15 K) = 0 to match TC4MaterialCard._H_grid exactly
    sens_ref = float(np.interp(t0, grid, sens))
    fl_g = np.clip((grid - float(material.T_sol)) / max(float(material.T_liq) - float(material.T_sol), 1.0), 0.0, 1.0)
    H_grid = float(material.rho_s) * ((sens - sens_ref) + float(material.L_fusion) * fl_g)
    return np.interp(T, grid, H_grid)


class EnthalpyConverterTorch(nn.Module):
    """Exact differentiable piecewise-linear metal enthalpy <-> temperature converter
    matching `TC4MaterialCard` (zero latent-heat approximation error, monotone to 8000 K)."""

    def __init__(self, material, T_amb: float = 300.0, device: str = "cpu"):
        super().__init__()
        self.rho_s = float(material.rho_s)
        self.T_sol = float(material.T_sol)
        self.T_liq = float(material.T_liq)
        self.L_fusion = float(material.L_fusion)
        self.T_amb = float(T_amb)

        # Build strictly monotone dense 1 K table from 250 K to 8000 K
        T_grid = np.linspace(250.0, 8000.0, 7751, dtype=np.float64)
        H_grid = material_enthalpy_unclamped(material, T_grid)  # J/m^3
        H_amb = float(material_enthalpy_unclamped(material, np.array([T_amb]))[0])
        H_liq = float(material_enthalpy_unclamped(material, np.array([self.T_liq]))[0])
        self.H_scale = float(max(H_liq - H_amb, 1.0e6))  # ~5.36e9 J/m^3 for TC4
        self.H_amb = H_amb

        # Store relative enthalpy (H - H_amb) / H_scale for clean O(1) conditioning
        H_rel = (H_grid - H_amb) / self.H_scale
        self.register_buffer("T_grid", torch.tensor(T_grid, dtype=torch.float32, device=device))
        self.register_buffer("H_rel_grid", torch.tensor(H_rel, dtype=torch.float32, device=device))
        self.dT_inv = 1.0  # 1 K spacing
        self.T_min = 250.0
        self.T_max = 8000.0
        # Strictly positive high-T slope d(H_rel)/dT for linear continuation above 8000 K
        self.high_slope = float(max(H_rel[-1] - H_rel[-2], 1e-7))

    def temp_to_H_norm(self, T: torch.Tensor) -> torch.Tensor:
        """Convert T [K] -> dimensionless metal enthalpy (H(T) - H(T_amb)) / H_melt."""
        x = torch.clamp(T - self.T_min, 0.0, self.T_max - self.T_min - 1e-4)
        idx = x.long()
        frac = x - idx.to(x.dtype)
        h0 = self.H_rel_grid[idx]
        h1 = self.H_rel_grid[idx + 1]
        h_interp = h0 + frac * (h1 - h0)
        extra = torch.clamp(T - self.T_max, min=0.0) * self.high_slope
        return h_interp + extra

    def H_norm_to_temp(self, H_norm: torch.Tensor) -> torch.Tensor:
        """Exact piecewise-linear inverse: dimensionless H_norm -> T [K]."""
        h_clamped = torch.clamp(H_norm, float(self.H_rel_grid[0].item()), float(self.H_rel_grid[-1].item()) - 1e-6)
        idx = torch.searchsorted(self.H_rel_grid, h_clamped.contiguous(), right=True) - 1
        idx = torch.clamp(idx, 0, self.H_rel_grid.numel() - 2)
        h0 = self.H_rel_grid[idx]
        h1 = self.H_rel_grid[idx + 1]
        frac = (h_clamped - h0) / torch.clamp(h1 - h0, min=1e-8)
        T_base = self.T_grid[idx] + frac * (self.T_grid[idx + 1] - self.T_grid[idx])
        # Linear continuation above table max
        over = torch.clamp(H_norm - float(self.H_rel_grid[-1].item()), min=0.0)
        return T_base + over / max(self.high_slope, 1e-8)

    def temp_to_fl(self, T: torch.Tensor) -> torch.Tensor:
        return torch.clamp((T - self.T_sol) / max(self.T_liq - self.T_sol, 1.0), 0.0, 1.0)


def build_window_features_np(
    phi_w: np.ndarray,
    sdf_w: np.ndarray,
    T_w: np.ndarray,
    u_w: np.ndarray,
    q_laser_w: np.ndarray,
    powder_mask_w: np.ndarray,
    n_metal: int,
    beam_x_m: float,
    dx: float,
    r0_m: float,
    speed_m_s: float,
    dt_macro_s: float,
    material,
    spec: WindowSpec,
    T_boil: float = 3315.0,
    L_vap: float = 9.7e6,
    M_mol: float = 0.042638,
    evap_factor: float = 0.82,
    T_amb: float = 300.0,
) -> np.ndarray:
    """Assemble 16 strictly dimensionless, zero-global-coordinate input channels
    `(16, wx, wy, wz)` in float32 for `OSGeoTransolver3D`.

    Channels:
      0: phi                          [0, 1]
      1: sdf / band_cells             [-1, 1]
      2: liquid fraction fl           [0, 1]
      3: undisturbed powder mask      {0, 1}
      4: substrate mask (z < z_sub)   {0, 1}
      5: dimensionless q_laser * dT / H_melt (log1p-compressed for stability)
      6: dimensionless P_recoil(T) / (sigma / r0) (log1p-compressed)
      7: dimensionless q_evap(T) * dT / (dx * H_melt) (log1p-compressed)
      8: normalized T = (T - T_amb) / (T_liq - T_amb)
      9: normalized metal enthalpy H_norm
     10: u_x / v_ref
     11: u_y / v_ref
     12: u_z / v_ref
     13: relative xi / r0  = (x - beam_x) / r0
     14: relative y / r0
     15: relative (z - z_sub) / r0
    """
    wx, wy, wz = spec.shape
    ix0, iy0, iz0 = window_bounds((10**6, 10**6, 10**6), n_metal, beam_x_m, dx, spec)

    T_liq = float(material.T_liq)
    T_sol = float(material.T_sol)
    dT_m = max(T_liq - T_amb, 1.0)
    H_amb = float(material_enthalpy_unclamped(material, np.array([T_amb]))[0])
    H_liq = float(material_enthalpy_unclamped(material, np.array([T_liq]))[0])
    H_melt = max(H_liq - H_amb, 1.0e6)

    fl_w = np.clip((T_w - T_sol) / max(T_liq - T_sol, 1.0), 0.0, 1.0).astype(np.float32)
    H_w = (material_enthalpy_unclamped(material, T_w.astype(np.float64)) - H_amb) / H_melt

    # Stage 1 exact physical source features (compressed with log1p so 1e-3..1e2 stays well-scaled)
    q_dim = np.maximum(q_laser_w.astype(np.float64), 0.0) * float(dt_macro_s) / H_melt
    q_ch = np.log1p(q_dim).astype(np.float32)

    # Exact Anisimov recoil & HK evap on metal surface band
    surf_mask = (phi_w >= 0.05) & (T_w >= T_liq)
    p_rec = np.zeros_like(T_w, dtype=np.float64)
    q_ev = np.zeros_like(T_w, dtype=np.float64)
    if surf_mask.any():
        T_s = T_w[surf_mask].astype(np.float64)
        p_rec[surf_mask] = recoil_pressure(T_s, T_boil=T_boil, L_vap=L_vap, M=M_mol)
        q_ev[surf_mask] = evaporative_heat_flux(T_s, beta=evap_factor, T_boil=T_boil, L_vap=L_vap, M=M_mol)
    p_cap_ref = 1.5 / max(float(r0_m), 1e-6)  # ~6e4 Pa
    prec_ch = np.log1p(np.maximum(p_rec, 0.0) / p_cap_ref).astype(np.float32)
    qev_ch = np.log1p(np.maximum(q_ev, 0.0) * float(dt_macro_s) / (float(dx) * H_melt)).astype(np.float32)

    T_norm = ((T_w - T_amb) / dT_m).astype(np.float32)
    v_ref = max(abs(float(speed_m_s)), 0.5)
    u_norm = np.clip(u_w / v_ref, -40.0, 40.0).astype(np.float32)

    # Strictly relative beam-centered coordinates (ZERO global x!)
    xi_1d = ((np.arange(wx, dtype=np.float32) + float(ix0) + 0.5) * float(dx) - float(beam_x_m)) / max(float(r0_m), 1e-6)
    y_1d = ((np.arange(wy, dtype=np.float32) + float(iy0) + 0.5) * float(dx)) / max(float(r0_m), 1e-6)
    z_1d = ((np.arange(wz, dtype=np.float32) + float(iz0) - float(n_metal) + 0.5) * float(dx)) / max(float(r0_m), 1e-6)
    xi_3d = np.broadcast_to(xi_1d[:, None, None], (wx, wy, wz))
    y_3d = np.broadcast_to(y_1d[None, :, None], (wx, wy, wz))
    z_3d = np.broadcast_to(z_1d[None, None, :], (wx, wy, wz))
    sub_3d = (z_3d < 0.0).astype(np.float32)

    feats = np.stack([
        phi_w.astype(np.float32),
        (sdf_w / float(spec.sdf_band_cells)).astype(np.float32),
        fl_w,
        powder_mask_w.astype(np.float32),
        sub_3d,
        q_ch,
        prec_ch,
        qev_ch,
        T_norm,
        H_w.astype(np.float32),
        u_norm[0],
        u_norm[1],
        u_norm[2],
        xi_3d,
        y_3d,
        z_3d,
    ], axis=0)
    return feats


def build_condition_vector_np(
    power_w: float,
    speed_m_s: float,
    r0_m: float,
    dt_macro_s: float,
    dx: float,
    evap_factor: float = 0.82,
    material=None,
) -> np.ndarray:
    """Build 6 dimensionless process condition scalars for FiLM modulation."""
    rho = float(getattr(material, "rho_s", 4400.0))
    k_l = float(np.max(getattr(material, "k_nodes", [33.0])))
    cp_l = float(np.max(getattr(material, "cp_nodes", [750.0])))
    alpha_th = k_l / max(rho * cp_l, 1.0)
    H_m = 5.363e9  # J/m^3 characteristic melting enthalpy

    # Normalized enthalpy number (Hann / King dimensionless keyhole parameter):
    # Delta_H / h_s = P / (pi * H_m * sqrt(alpha_th * v * r0^3))
    denom = math.pi * H_m * math.sqrt(max(alpha_th * max(speed_m_s, 1e-3) * (r0_m ** 3), 1e-30))
    delta_H = float(power_w) / denom
    pe = float(speed_m_s) * float(r0_m) / max(alpha_th, 1e-12)
    v_ref = max(abs(float(speed_m_s)), 0.5)
    step_adv = v_ref * float(dt_macro_s) / max(float(dx), 1e-9)
    step_diff = alpha_th * float(dt_macro_s) / max(float(dx) ** 2, 1e-18)
    laser_on = 1.0 if float(power_w) > 1e-3 else 0.0
    evap_log = math.log1p(max(float(evap_factor), 0.0))
    return np.array([
        math.log1p(max(delta_H, 0.0)),
        math.log1p(max(pe, 0.0)),
        step_adv,
        step_diff,
        laser_on,
        evap_log,
    ], dtype=np.float32)
