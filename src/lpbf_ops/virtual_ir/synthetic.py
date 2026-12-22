"""Analytical & synthetic test scenes for Virtual IR verification (Section 4 & 7)."""
from __future__ import annotations

import math
import numpy as np

from .interface import InterfaceGeometry, build_interface_geometry


def make_flat_plate(
    nx: int = 24,
    ny: int = 24,
    nz: int = 16,
    dx: float = 6.0e-6,
    T_metal: float = 2200.0,
    T_gas: float = 300.0,
    fl: float = 1.0,
    sub_frac: float = 10.4,
) -> InterfaceGeometry:
    """Flat horizontal plate (supports partial top cell to test PLIC sub-cell accuracy)."""
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    k_full = int(math.floor(sub_frac))
    frac = sub_frac - k_full
    phi[:, :, :k_full] = 1.0
    if frac > 0.0 and k_full < nz:
        phi[:, :, k_full] = frac
    T = np.where(phi > 0.0, T_metal, T_gas)
    fl_a = np.where(phi > 0.0, fl, 0.0)
    return build_interface_geometry(phi, fl_a, T, dx, dx, dx, z_ref_override_m=sub_frac * dx)


def make_tilted_plane(
    nx: int = 32,
    ny: int = 24,
    nz: int = 28,
    dx: float = 6.0e-6,
    tilt_deg: float = 30.0,
    T_metal: float = 2200.0,
    T_gas: float = 300.0,
) -> tuple[InterfaceGeometry, float]:
    """Analytic tilted plane z(x) = z0 + tan(tilt) * (x - x0) with sub-cell VOF fractions."""
    rad = math.radians(tilt_deg)
    x0 = 0.5 * nx * dx
    z0 = 0.5 * nz * dx
    # 4x4x4 supersampling inside each voxel for accurate analytical volume fraction
    off = (np.arange(4) + 0.5) / 4.0
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    for i in range(nx):
        xs = (i + off) * dx
        zs_surf = z0 + math.tan(rad) * (xs - x0)
        for k in range(nz):
            zs = (k + off) * dx
            frac = float(np.mean(zs[None, :] <= zs_surf[:, None]))
            if frac > 0.0:
                phi[i, :, k] = frac
    T = np.where(phi > 0.0, T_metal, T_gas)
    fl = np.where(phi > 0.0, 1.0, 0.0)
    geom = build_interface_geometry(phi, fl, T, dx, dx, dx, z_ref_override_m=z0)
    return geom, z0


def make_cylindrical_cavity(
    nx: int = 36,
    ny: int = 36,
    nz: int = 30,
    dx: float = 6.0e-6,
    radius_m: float = 42.0e-6,
    depth_m: float = 96.0e-6,
    T_wall: float = 2400.0,
    T_bottom: float = 3200.0,
    isothermal: bool = False,
) -> InterfaceGeometry:
    """Finite-depth cylindrical cavity (optionally non-isothermal)."""
    z_top = (nz - 5) * dx
    cx, cy = 0.5 * nx * dx, 0.5 * ny * dx
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    zs = (np.arange(nz) + 0.5) * dx
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    rr = np.hypot(xx - cx, yy - cy)
    in_cavity = (rr < radius_m) & (zz > z_top - depth_m)
    phi = np.where((zz <= z_top) & ~in_cavity, 1.0, 0.0)
    if isothermal:
        T = np.where(phi > 0.0, T_wall, 300.0)
    else:
        rel_d = np.clip((z_top - zz) / max(depth_m, 1e-12), 0.0, 1.0)
        T_m = T_wall + rel_d * (T_bottom - T_wall)
        T = np.where(phi > 0.0, T_m, 300.0)
    fl = np.where(phi > 0.0, 1.0, 0.0)
    return build_interface_geometry(phi, fl, T, dx, dx, dx, z_ref_override_m=z_top)


def make_conical_cavity(
    nx: int = 36,
    ny: int = 36,
    nz: int = 32,
    dx: float = 6.0e-6,
    top_radius_m: float = 48.0e-6,
    depth_m: float = 120.0e-6,
    T_wall: float = 2400.0,
    T_bottom: float = 3400.0,
) -> InterfaceGeometry:
    """Finite-depth conical keyhole cavity with hot bottom (non-isothermal)."""
    z_top = (nz - 5) * dx
    cx, cy = 0.5 * nx * dx, 0.5 * ny * dx
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    zs = (np.arange(nz) + 0.5) * dx
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    rr = np.hypot(xx - cx, yy - cy)
    rel_d = np.clip((z_top - zz) / max(depth_m, 1e-12), 0.0, 1.0)
    r_cone = top_radius_m * (1.0 - rel_d)
    in_cavity = (zz <= z_top) & (zz > z_top - depth_m) & (rr < r_cone)
    phi = np.where((zz <= z_top) & ~in_cavity, 1.0, 0.0)
    T = np.where(phi > 0.0, T_wall + rel_d * (T_bottom - T_wall), 300.0)
    fl = np.where(phi > 0.0, 1.0, 0.0)
    return build_interface_geometry(phi, fl, T, dx, dx, dx, z_ref_override_m=z_top)


def make_two_wall_vgroove(
    nx: int = 32,
    ny: int = 16,
    nz: int = 24,
    dx: float = 6.0e-6,
    T_metal: float = 2500.0,
) -> InterfaceGeometry:
    """Symmetric 90-deg V-groove (exact 2-wall specular reflection: direct + 1-bounce)."""
    cx = 0.5 * nx * dx
    z_apex = 6.0 * dx
    xs = (np.arange(nx) + 0.5) * dx
    zs = (np.arange(nz) + 0.5) * dx
    xx, zz = np.meshgrid(xs, zs, indexing="ij")
    # 45 deg slopes meeting at (cx, z_apex)
    z_wall = z_apex + np.abs(xx - cx)
    phi_2d = (zz <= z_wall).astype(np.float64)
    # Build smooth sub-cell VOF with 4x4 supersampling along X and Z
    off = (np.arange(4) + 0.5) / 4.0
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    for i in range(nx):
        x_s = (i + off) * dx
        zw = z_apex + np.abs(x_s - cx)
        for k in range(nz):
            z_s = (k + off) * dx
            phi[i, :, k] = float(np.mean(z_s[None, :] <= zw[:, None]))
    T = np.where(phi > 0.0, T_metal, 300.0)
    fl = np.where(phi > 0.0, 1.0, 0.0)
    return build_interface_geometry(phi, fl, T, dx, dx, dx, z_ref_override_m=(nz - 3) * dx)


def make_moving_hotspot_radiance(
    nx: int = 128,
    ny: int = 40,
    dx_m: float = 6.0e-6,
    v_m_s: float = 1.23,
    t_s: float = 0.0,
    x0_m: float = 150.0e-6,
    r0_m: float = 40.0e-6,
    T_bg_K: float = 300.0,
    T_peak_K: float = 2800.0,
) -> np.ndarray:
    """Analytical moving Gaussian surface temperature field for exposure & TAM tests."""
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx_m
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dx_m
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    cx = x0_m + v_m_s * t_s
    cy = 0.5 * ny * dx_m
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return T_bg_K + (T_peak_K - T_bg_K) * np.exp(-2.0 * r2 / (r0_m * r0_m))


def analytic_hotspot_tam_s(r0_m: float, v_m_s: float, T_bg_K: float, T_peak_K: float, T_thr_K: float) -> float:
    """Exact closed-form TAM along centerline for the moving Gaussian hot-spot."""
    if T_thr_K <= T_bg_K or T_thr_K >= T_peak_K:
        return 0.0
    dx_half = r0_m * math.sqrt(-0.5 * math.log((T_thr_K - T_bg_K) / (T_peak_K - T_bg_K)))
    return 2.0 * dx_half / v_m_s
