# -*- coding: utf-8 -*-
"""Multi-reflection geometric ray-tracing laser heat source for LPBF keyholes.

Closes the gap explicitly documented in ``src/lpbf_ops/keyhole.py``:
  "Nothing here deforms the surface or adds multiple reflections - those are
   named explicitly as missing."

Physics & numerical design:
1. Angle-dependent Fresnel absorption A(theta) on Ti-6Al-4V (1064 nm, n=3.5, k=4.4)
   is computed at every ray-interface hit via ``lpbf_ops.optical.fresnel_absorptivity``.
2. Rays are sampled deterministically across the Gaussian (or elliptical Gaussian)
   beam profile in (x, y) and marched through the 3-D VOF grid using a fast
   3-D Amanatides-Woo DDA voxel traversal with sub-cell linear/PLIC iso-surface
   (phi = iso_phi) intersection.
3. At each hit cell (i, j, k):
   - The local outward surface normal ``n`` (pointing from liquid into gas, i.e.,
     along -grad(phi)) is evaluated from a smoothed VOF gradient or PLIC normal.
   - The local incidence angle cos(theta) = max(-d . n, 0) determines A(theta).
   - Power dP = A(theta) * P_ray is deposited into the interface cell (with
     optional Beer-Lambert sub-layer attenuation along -n).
   - The reflected ray direction d_refl = d - 2 (d . n) n and remaining power
     P_ray <- (1 - A(theta)) * P_ray continue marching through the gas cavity
     until the ray escapes the domain or reaches ``max_bounces`` / ``min_power_fraction``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .optical import N_TI64, K_TI64, fresnel_absorptivity, fresnel_normal, read_temp_optics_config
from .vof import interface_normal
from .drude import Drude


@dataclass(frozen=True)
class RayTraceLaserParameters:
    """Parameters for multi-reflection keyhole laser ray-tracing."""

    power_w: float
    r0_m: float
    ry_m: float | None = None
    wavelength_nm: float = 1064.0
    n_refract: float = N_TI64
    k_extinct: float = K_TI64
    k_extinct_solid: float | None = None   # solid/liquid phase-dependent Fresnel k
    max_bounces: int = 8
    min_power_fraction: float = 1.0e-3
    iso_phi: float = 0.5
    rays_per_axis: int = 24
    cutoff_radius_factor: float = 2.0
    beam_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    beer_lambert_ell_m: float = 0.0   # 0 deposits entirely in hit cell
    y_symmetry: bool = False          # mirror rays at y=0 for --half-y runs

    drude: Drude | None = None  # resident single-phase ray tracer only

    def __post_init__(self):
        if self.power_w <= 0.0:
            raise ValueError("power_w must be positive")
        if self.r0_m <= 0.0:
            raise ValueError("r0_m must be positive")
        if self.max_bounces < 1:
            raise ValueError("max_bounces must be >= 1")
        if not (0.0 < self.iso_phi < 1.0):
            raise ValueError("iso_phi must lie in (0, 1)")


def build_gaussian_rays(params: RayTraceLaserParameters, bx: float, by: float,
                        z_start: float, lx: float, ly: float,
                        dx: float | None = None, dy: float | None = None,
                        sub_per_cell: int | None = None, *, group_cells: bool = False):
    """Build deterministic 2-D quadrature rays over the Gaussian laser spot.

    Intensity profile:
        I(x, y) = (2 P / (pi rx ry)) * exp( -2 ((x-bx)^2/rx^2 + (y-by)^2/ry^2) )

    Each ray carries exact cell-integrated Gaussian power via erf differences
    over its sub-patch, clipped to the domain [0, lx] x [0, ly].
    """
    from scipy.special import erf

    rx = float(params.r0_m)
    ry = float(params.ry_m if params.ry_m is not None else params.r0_m)
    nr = max(2, int(params.rays_per_axis))
    span_x = params.cutoff_radius_factor * rx
    span_y = params.cutoff_radius_factor * ry

    x_lo = max(0.0, bx - span_x)
    x_hi = min(float(lx), bx + span_x)
    y_lo = max(0.0, by - span_y)
    y_hi = min(float(ly), by + span_y)

    if x_hi <= x_lo or y_hi <= y_lo:
        return (np.zeros((0, 3), dtype=float),
                np.zeros((0, 3), dtype=float),
                np.zeros((0,), dtype=float),
                0.0)

    # [spot-ray-fix] cell-aligned sub-cell quadrature
    import os as _os
    use_cell_aligned = (
        dx is not None and dy is not None and dx > 0.0 and dy > 0.0
        and _os.environ.get("LPBF_CELL_ALIGNED_RAYS", "1") != "0"
    )
    if use_cell_aligned:
        m = max(1, int(sub_per_cell if sub_per_cell is not None
                       else _os.environ.get("LPBF_RAY_SUBCELL", "2")))
        nx_g = max(1, int(round(lx / dx)))
        ny_g = max(1, int(round(ly / dy)))
        ix_lo = max(0, int(math.floor(x_lo / dx)))
        ix_hi = min(nx_g, int(math.ceil(x_hi / dx)))
        iy_lo = max(0, int(math.floor(y_lo / dy)))
        iy_hi = min(ny_g, int(math.ceil(y_hi / dy)))
        if ix_hi <= ix_lo or iy_hi <= iy_lo:
            return (np.zeros((0, 3), dtype=float),
                    np.zeros((0, 3), dtype=float),
                    np.zeros((0,), dtype=float), 0.0)
        ex = np.linspace(ix_lo * dx, ix_hi * dx, (ix_hi - ix_lo) * m + 1)
        ey = np.linspace(iy_lo * dy, iy_hi * dy, (iy_hi - iy_lo) * m + 1)
    else:
        ex = np.linspace(x_lo, x_hi, nr + 1)
        ey = np.linspace(y_lo, y_hi, nr + 1)
    cx = 0.5 * (ex[:-1] + ex[1:])
    cy = 0.5 * (ey[:-1] + ey[1:])

    sx = rx / math.sqrt(2.0)
    sy = ry / math.sqrt(2.0)
    fx = 0.5 * (erf((ex[1:] - bx) / sx) - erf((ex[:-1] - bx) / sx))
    fy = 0.5 * (erf((ey[1:] - by) / sy) - erf((ey[:-1] - by) / sy))

    patch_power = params.power_w * (fx[:, None] * fy[None, :])
    keep = patch_power > (params.power_w * 1e-12)
    bd = np.asarray(params.beam_dir, dtype=float)
    bd = bd / max(float(np.linalg.norm(bd)), 1e-30)
    if use_cell_aligned and group_cells and m > 1:
        # Order by (cell x, cell y, sub x, sub y). Keep the original
        # reduction order for the fixed-point deposition scale.
        nx, ny = ix_hi-ix_lo, iy_hi-iy_lo
        shape = (nx, ny, m, m)
        x = cx.reshape(nx, 1, m, 1)
        y = cy.reshape(1, ny, 1, m)
        pp = patch_power.reshape(nx, m, ny, m).transpose(0, 2, 1, 3)
        if keep.all():
            p_in = float(patch_power.sum())
            origins = np.empty(shape + (3,), dtype=float)
            origins[..., 0], origins[..., 1], origins[..., 2] = x, y, z_start
            origins = origins.reshape(-1, 3)
            powers = pp.ravel()
        else:
            p_in = float(patch_power[keep].sum())
            mask = keep.reshape(nx, m, ny, m).transpose(0, 2, 1, 3)
            powers = pp[mask]
            origins = np.column_stack((np.broadcast_to(x, shape)[mask],
                                       np.broadcast_to(y, shape)[mask],
                                       np.full(powers.size, float(z_start))))
        return origins, np.broadcast_to(bd, origins.shape), powers, p_in

    X, Y = np.meshgrid(cx, cy, indexing="ij")
    origins = np.column_stack([
        X[keep].ravel(),
        Y[keep].ravel(),
        np.full(int(keep.sum()), float(z_start), dtype=float),
    ])
    dirs = np.broadcast_to(bd[None, :], origins.shape).copy()
    powers = patch_power[keep].ravel().copy()
    return origins, dirs, powers, float(powers.sum())


def compute_outward_normals(phi: np.ndarray, dx: float, dy: float, dz: float,
                            smooth_passes: int = 1,
                            y_symmetry: bool = False) -> np.ndarray:
    """Compute outward unit normals n = -grad(phi)/|grad(phi)| pointing from liquid to gas.

    Applies optional [1,2,1]/4 smoothing to phi before taking central differences
    so that staircase VOF interfaces on keyhole walls yield smooth reflection angles.
    When ``y_symmetry=True``, enforces exact even mirror symmetry phi[:, -1, :] == phi[:, 0, :]
    at the j=0 centerline cell (y = 0.5*dy).
    Returns array of shape (nx, ny, nz, 3).
    """
    p = np.asarray(phi, dtype=float)
    for _ in range(max(0, int(smooth_passes))):
        for ax in range(3):
            pad = np.pad(p, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode="edge")
            p = 0.25 * (np.take(pad, range(0, pad.shape[ax] - 2), axis=ax)
                        + 2.0 * np.take(pad, range(1, pad.shape[ax] - 1), axis=ax)
                        + np.take(pad, range(2, pad.shape[ax]), axis=ax))

    if y_symmetry and p.shape[1] > 1:
        gx = np.zeros_like(p, dtype=float)
        gy = np.zeros_like(p, dtype=float)
        gz = np.zeros_like(p, dtype=float)
        gx[1:-1] = (p[2:] - p[:-2]) / (2.0 * dx)
        gy[:, 1:-1] = (p[:, 2:] - p[:, :-2]) / (2.0 * dy)
        gy[:, 0] = (p[:, 1] - p[:, 0]) / (2.0 * dy)
        gz[:, :, 1:-1] = (p[:, :, 2:] - p[:, :, :-2]) / (2.0 * dz)
        mag = np.sqrt(gx * gx + gy * gy + gz * gz)
        safe = np.where(mag > 1e-14, mag, 1.0)
        outward = np.stack([-gx / safe, -gy / safe, -gz / safe], axis=-1)
    else:
        n_inward, mag = interface_normal(p, dx, dy, dz)  # (3, nx, ny, nz), points into liquid
        outward = -np.moveaxis(n_inward, 0, -1)          # (nx, ny, nz, 3), points into gas
    # Default fallback normal is +z where |grad(phi)| == 0
    zero_mask = mag <= 1e-14
    outward[zero_mask, 0] = 0.0
    outward[zero_mask, 1] = 0.0
    outward[zero_mask, 2] = 1.0
    return outward


def _trilinear_outward_normal(normals: np.ndarray, pos: np.ndarray,
                              dx: float, dy: float, dz: float,
                              fallback_ijk: tuple[int, int, int],
                              y_symmetry: bool = False) -> np.ndarray:
    """Interpolate outward unit normal at world position ``pos`` from cell-centred normals."""
    nx, ny, nz, _ = normals.shape
    fx = np.clip(pos[0] / dx - 0.5, 0.0, nx - 1.000001)
    fz = np.clip(pos[2] / dz - 0.5, 0.0, nz - 1.000001)

    i0, k0 = int(fx), int(fz)
    i1, k1 = min(i0 + 1, nx - 1), min(k0 + 1, nz - 1)
    tx, tz = fx - i0, fz - k0

    if y_symmetry and pos[1] < 0.5 * dy:
        # Mirror across y=0: j=-1 has normal (nx, -ny, nz) matching j=0 (nx, +ny, nz)
        s_sym = float(np.clip(pos[1] / (0.5 * dy), 0.0, 1.0))
        c0 = normals[i0, 0, k0] * (1.0 - tx) + normals[i1, 0, k0] * tx
        c1 = normals[i0, 0, k1] * (1.0 - tx) + normals[i1, 0, k1] * tx
        c = c0 * (1.0 - tz) + c1 * tz
        n = np.array([c[0], c[1] * s_sym, c[2]], dtype=float)
    else:
        fy = np.clip(pos[1] / dy - 0.5, 0.0, ny - 1.000001)
        j0 = int(fy)
        j1 = min(j0 + 1, ny - 1)
        ty = fy - j0
        c00 = normals[i0, j0, k0] * (1.0 - tx) + normals[i1, j0, k0] * tx
        c01 = normals[i0, j0, k1] * (1.0 - tx) + normals[i1, j0, k1] * tx
        c10 = normals[i0, j1, k0] * (1.0 - tx) + normals[i1, j1, k0] * tx
        c11 = normals[i0, j1, k1] * (1.0 - tx) + normals[i1, j1, k1] * tx
        c0 = c00 * (1.0 - ty) + c10 * ty
        c1 = c01 * (1.0 - ty) + c11 * ty
        n = c0 * (1.0 - tz) + c1 * tz
    nrm = float(np.linalg.norm(n))
    if nrm < 1e-12:
        n = normals[fallback_ijk]
        nrm = float(np.linalg.norm(n))
    return n / max(nrm, 1e-30)


def trace_keyhole_rays(phi: np.ndarray, dx: float, dy: float, dz: float,
                       bx: float, by: float, params: RayTraceLaserParameters,
                       normals: np.ndarray | None = None,
                       use_warp: bool = False,
                       warp_precision: str = "fp64",
                       liquid_fraction: np.ndarray | None = None,
                       temp: np.ndarray | None = None,
                       plume_scale: float = 1.0) -> tuple[np.ndarray, dict]:
    """Trace multi-reflection laser rays into a 3-D VOF free surface ``phi``.

    Parameters
    ----------
    phi : (nx, ny, nz) array of liquid volume fraction in [0, 1]
    dx, dy, dz : cell spacings [m]
    bx, by : laser spot centre coordinates [m]
    params : RayTraceLaserParameters
    normals : optional precomputed (nx, ny, nz, 3) outward unit normals

    Returns
    -------
    power_cell : (nx, ny, nz) absorbed laser power per cell [W]
    info : dict of conservation and multi-reflection diagnostics
        - incident_power_W : total ray power entering the domain
        - absorbed_power_W : total power absorbed across all bounces
        - first_bounce_power_W : power absorbed on the first hit (bounce 0)
        - multi_bounce_power_W : extra power absorbed on bounces >= 1
        - escaped_power_W : power carried out of the domain by reflected rays
        - effective_absorptivity : absorbed_power_W / incident_power_W
        - first_bounce_absorptivity : first_bounce_power_W / incident_power_W
        - mean_bounces : power-weighted average number of hits per ray
        - max_bounces_observed : maximum bounce count reached by any ray
    """
    if use_warp:
        from .warp_kernels import WARP_AVAILABLE, trace_keyhole_rays_warp_or_cpu
        if WARP_AVAILABLE:
            return trace_keyhole_rays_warp_or_cpu(
                phi, dx, dy, dz, bx, by, params, normals=normals,
                precision=warp_precision, liquid_fraction=liquid_fraction,
                temp=temp, plume_scale=plume_scale,
            )
    p = np.asarray(phi, dtype=float)
    if p.ndim != 3:
        raise ValueError("phi must be a 3-D array")
    nx, ny, nz = p.shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    h_min = min(dx, dy, dz)

    if normals is None:
        import os as _os
        _ray_smooth = max(0, int(_os.environ.get("LPBF_RAY_SMOOTH_PASSES", "2")))
        normals = compute_outward_normals(
            p, dx, dy, dz, smooth_passes=_ray_smooth, y_symmetry=bool(params.y_symmetry)
        )

    z_start = lz - 1e-9 * dz
    origins, dirs, powers, incident_power = build_gaussian_rays(
        params, bx, by, z_start, lx, ly, dx=dx, dy=dy
    )

    t_opt = read_temp_optics_config()
    use_temp_opt = bool(t_opt["enabled"] and temp is not None)
    temp_arr = np.asarray(temp, dtype=float) if temp is not None else None
    plume_atten = float(t_opt["plume_atten"]) * max(0.0, float(plume_scale)) if temp_arr is not None else 0.0
    plume_t_min = float(t_opt["plume_t_min"])

    power_cell = np.zeros((nx, ny, nz), dtype=float)
    if origins.shape[0] == 0 or incident_power <= 0.0:
        return power_cell, {
            "incident_power_W": 0.0,
            "absorbed_power_W": 0.0,
            "first_bounce_power_W": 0.0,
            "multi_bounce_power_W": 0.0,
            "escaped_power_W": 0.0,
            "plume_escape_power_W": 0.0,
            "effective_absorptivity": 0.0,
            "first_bounce_absorptivity": 0.0,
            "multi_bounce_absorptivity": 0.0,
            "apparent_absorptivity": 0.0,
            "mean_bounces": 0.0,
            "max_bounces_observed": 0,
        }

    first_bounce_W = 0.0
    multi_bounce_W = 0.0
    escaped_W = 0.0
    plume_escape_W = 0.0
    weighted_bounces = 0.0
    max_bounces_obs = 0

    iso = params.iso_phi
    step_ds = 0.45 * h_min
    max_steps = int(2.5 * (nx + ny + nz) / 0.45) + 16

    for r_idx in range(origins.shape[0]):
        pos = origins[r_idx].copy()
        d = dirs[r_idx].copy()
        p_init = float(powers[r_idx])
        p_rem = p_init
        p_cutoff = p_init * params.min_power_fraction

        bounce = 0
        prev_phi = 0.0
        p_plume_carry = 0.0
        last_plume_ijk = None
        last_hit_ijk = None

        while bounce < params.max_bounces and p_rem > p_cutoff:
            hit = False
            hit_ijk = (0, 0, 0)
            hit_pos = pos.copy()

            # March ray through gas region until it crosses phi >= iso
            for _ in range(max_steps):
                if params.y_symmetry and pos[1] < 0.0:
                    pos[1] = -pos[1]
                    d[1] = -d[1]
                if (pos[0] <= 0.0 or pos[0] >= lx or
                        (not params.y_symmetry and pos[1] <= 0.0) or pos[1] >= ly or
                        pos[2] <= 0.0 or pos[2] >= lz):
                    break

                ix = min(max(int(pos[0] / dx), 0), nx - 1)
                iy = min(max(int(pos[1] / dy), 0), ny - 1)
                iz = min(max(int(pos[2] / dz), 0), nz - 1)
                cell_phi = float(p[ix, iy, iz])

                if cell_phi >= iso:
                    # Refine hit position along the segment by linear interpolation on phi
                    denom = max(cell_phi - prev_phi, 1e-12)
                    frac = np.clip((iso - prev_phi) / denom, 0.0, 1.0)
                    hit_pos = pos - (1.0 - frac) * step_ds * d
                    hit_ijk = (ix, iy, iz)
                    hit = True
                    break

                if plume_atten > 0.0 and temp_arr is not None and p_rem > p_cutoff:
                    t_gas = float(temp_arr[ix, iy, iz])
                    if t_gas > plume_t_min:
                        dp_plume = p_rem * (1.0 - math.exp(-plume_atten * step_ds))
                        p_plume_carry += dp_plume
                        last_plume_ijk = (ix, iy, iz)
                        p_rem -= dp_plume

                prev_phi = cell_phi
                pos = pos + step_ds * d

            if not hit:
                plume_escape_W += p_plume_carry
                escaped_W += p_rem + p_plume_carry
                p_plume_carry = 0.0
                break

            p_plume_hit = 0.0
            if p_plume_carry > 0.0:
                p_plume_hit = p_plume_carry
                p_plume_carry = 0.0

            # Outward unit normal (pointing from liquid to gas)
            last_hit_ijk = hit_ijk
            n_out = _trilinear_outward_normal(
                normals, hit_pos, dx, dy, dz, hit_ijk, y_symmetry=bool(params.y_symmetry)
            )
            # Ensure normal opposes incoming ray; if grazing/inverted due to coarse grid,
            # project or flip so the reflection stays on the gas side
            cos_theta = float(-np.dot(d, n_out))
            if cos_theta <= 0.0:
                # Fallback to cell normal; if still <= 0, treat as grazing incidence
                n_cell = normals[hit_ijk]
                if float(-np.dot(d, n_cell)) > 0.0:
                    n_out = n_cell
                    cos_theta = float(-np.dot(d, n_out))
                else:
                    cos_theta = 1e-4

            theta = math.acos(min(max(cos_theta, 0.0), 1.0))
            if use_temp_opt:
                t_cell = float(temp_arr[hit_ijk])
                s_t = min(max((t_cell - t_opt["t_solid"]) / max(t_opt["t_hot"] - t_opt["t_solid"], 1.0), 0.0), 1.0)
                n_eff = t_opt["n_solid"] + s_t * (t_opt["n_hot"] - t_opt["n_solid"])
                k_eff = t_opt["k_solid"] + s_t * (t_opt["k_hot"] - t_opt["k_solid"])
            else:
                n_eff = params.n_refract
                if params.k_extinct_solid is not None and liquid_fraction is not None:
                    fl_h = float(np.clip(liquid_fraction[hit_ijk], 0.0, 1.0))
                    k_eff = params.k_extinct_solid + fl_h * (params.k_extinct - params.k_extinct_solid)
                else:
                    k_eff = params.k_extinct
            alpha_abs = float(fresnel_absorptivity(
                theta, n=n_eff, k=k_eff
            ))
            p_abs = p_rem * alpha_abs
            p_dep = p_abs + p_plume_hit

            # Deposit absorbed energy (sub-surface Beer-Lambert along -n_out if ell > 0)
            ell = float(params.beer_lambert_ell_m)
            if ell > 0.0:
                ds_dep = 0.5 * ell
                w_sum = 0.0
                dep_cells = []
                for m in range(8):
                    s_m = (m + 0.5) * ds_dep
                    px = hit_pos[0] - s_m * n_out[0]
                    py = hit_pos[1] - s_m * n_out[1]
                    pz = hit_pos[2] - s_m * n_out[2]
                    if 0.0 <= px < lx and 0.0 <= py < ly and 0.0 <= pz < lz:
                        sx = min(max(int(px / dx), 0), nx - 1)
                        sy = min(max(int(py / dy), 0), ny - 1)
                        sz = min(max(int(pz / dz), 0), nz - 1)
                        ph_s = float(p[sx, sy, sz])
                        if ph_s >= 0.5:
                            w_m = math.exp(-s_m / ell) * ph_s
                            w_sum += w_m
                            dep_cells.append((sx, sy, sz, w_m))
                if w_sum > 1e-12:
                    inv_w = p_dep / w_sum
                    for sx, sy, sz, w_m in dep_cells:
                        power_cell[sx, sy, sz] += w_m * inv_w
                else:
                    power_cell[hit_ijk] += p_dep
            else:
                power_cell[hit_ijk] += p_dep
            if bounce == 0:
                first_bounce_W += p_dep
            else:
                multi_bounce_W += p_dep

            p_rem -= p_abs
            bounce += 1
            weighted_bounces += p_init * 1.0
            if bounce > max_bounces_obs:
                max_bounces_obs = bounce

            # Specular reflection: d_refl = d - 2 (d . n_out) n_out
            d = d + 2.0 * cos_theta * n_out
            d_nrm = float(np.linalg.norm(d))
            if d_nrm > 1e-30:
                d /= d_nrm

            # Offset ray start into the gas cavity so it does not re-hit the same cell
            pos = hit_pos + 0.85 * h_min * n_out + 0.35 * h_min * d
            if params.y_symmetry and pos[1] < 0.0:
                pos[1] = -pos[1]
                d[1] = -d[1]
            prev_phi = 0.0
        else:
            # Reached max_bounces or min_power_fraction: deposit residual into last metal hit cell
            if p_rem > 0.0:
                if last_hit_ijk is not None:
                    power_cell[last_hit_ijk] += p_rem
                else:
                    ix = min(max(int(pos[0] / dx), 0), nx - 1)
                    iy = min(max(int(pos[1] / dy), 0), ny - 1)
                    iz = min(max(int(pos[2] / dz), 0), nz - 1)
                    power_cell[ix, iy, iz] += p_rem
                multi_bounce_W += p_rem
                p_rem = 0.0

    absorbed_total = first_bounce_W + multi_bounce_W
    return power_cell, {
        "incident_power_W": float(incident_power),
        "absorbed_power_W": float(absorbed_total),
        "first_bounce_power_W": float(first_bounce_W),
        "multi_bounce_power_W": float(multi_bounce_W),
        "escaped_power_W": float(escaped_W),
        "plume_escape_power_W": float(plume_escape_W),
        "energy_balance_error_W": float(abs(incident_power - (absorbed_total + escaped_W))),
        "effective_absorptivity": float(absorbed_total / max(incident_power, 1e-30)),
        "first_bounce_absorptivity": float(first_bounce_W / max(incident_power, 1e-30)),
        "multi_bounce_absorptivity": float(multi_bounce_W / max(incident_power, 1e-30)),
        "apparent_absorptivity": float((absorbed_total + plume_escape_W) / max(incident_power, 1e-30)),
        "fresnel_normal_reference": float(fresnel_normal(params.n_refract, params.k_extinct)),
        "mean_bounces": float(weighted_bounces / max(incident_power, 1e-30)),
        "max_bounces_observed": int(max_bounces_obs),
    }
