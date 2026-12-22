"""Backward thermal-radiation path tracer (CPU reference + Warp CUDA batch).

Supports:
- PLIC cut-plane exact intersection (`geometry="plic"`) and iso-phi (`iso_phi`)
- Arbitrary camera view tilt & azimuth (orthographic projection onto camera plane)
- Specular multi-bounce (`0, 1, 2, 4, 8, 16, ...`) with exact energy bookkeeping
- Cosine-weighted Lambertian diffuse reference (exact cancellation of cos/PDF)
- Explicit decomposition: direct_L, reflected_L, env_L, total_L, remaining_weight
- Zero truncation cheating: truncated energy stays in remaining_weight, never folded
  into the last hit surface.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np

from .config import EmissivityConfig, RayTraceConfig, SpectralConfig
from .interface import InterfaceGeometry
from .radiometry import (
    C1_RAD,
    C2_RAD,
    band_integrated_radiance,
    emissivity_value,
    spectral_quadrature,
)

try:
    import warp as wp
    WARP_AVAILABLE = True
except Exception:
    wp = None
    WARP_AVAILABLE = False


@dataclass
class TraceResult:
    """Per-pixel outputs on the camera ray grid (ny_px, nx_px) or (nx_ray, ny_ray)."""
    shape_xy: tuple[int, int]         # (nx_r, ny_r) aligned to world (X, Y)
    origin_xy_m: tuple[float, float]
    spacing_xy_m: tuple[float, float]
    direct_L: np.ndarray              # W/(m^2*sr*m) or W/(m^2*sr)
    reflected_L: np.ndarray
    env_L: np.ndarray
    total_L: np.ndarray
    remaining_weight: np.ndarray
    hit_mask: np.ndarray              # bool
    hit_pos_m: np.ndarray             # (nx_r, ny_r, 3)
    hit_normal: np.ndarray            # (nx_r, ny_r, 3)
    hit_T_K: np.ndarray
    hit_fl: np.ndarray
    hit_eps: np.ndarray
    hit_cos_theta: np.ndarray
    fallback_mask: np.ndarray         # bool
    mean_order: np.ndarray            # float: weighted mean bounce count (0=direct only)
    max_order: np.ndarray             # int32: deepest hit bounce index
    n_bounces: np.ndarray             # int32: total hits along ray
    backend: str
    elapsed_s: float
    peak_vram_mb: float
    samples_per_pixel: int


def _camera_rays(geom: InterfaceGeometry, cfg: RayTraceConfig) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[float, float]]:
    """Build deterministic orthographic camera rays aimed at the domain centerplane."""
    lx = geom.shape[0] * geom.dx
    ly = geom.shape[1] * geom.dy
    lz = geom.shape[2] * geom.dz
    ss = max(1, int(cfg.rays_per_voxel_xy))
    nx_r = geom.shape[0] * ss
    ny_r = geom.shape[1] * ss
    sx = geom.dx / ss
    sy = geom.dy / ss

    xs = (np.arange(nx_r, dtype=np.float64) + 0.5) * sx
    ys = (np.arange(ny_r, dtype=np.float64) + 0.5) * sy
    xx, yy = np.meshgrid(xs, ys, indexing="ij")

    tilt = math.radians(float(cfg.view_tilt_deg))
    azim = math.radians(float(cfg.view_azim_deg))
    # Direction FROM camera INTO scene (downward at tilt=0 -> (0,0,-1))
    d = np.array(
        [math.sin(tilt) * math.cos(azim), math.sin(tilt) * math.sin(azim), -math.cos(tilt)],
        dtype=np.float64,
    )
    d /= np.linalg.norm(d)

    # Shift ray start on top plane z = lz - eps so target point on z_ref maps to (xx, yy)
    z_top = lz - 1.0e-9 * geom.dz
    z_target = min(geom.z_ref_m, z_top - 1.0e-6)
    t_back = (z_top - z_target) / max(-d[2], 1.0e-6)
    origins = np.empty((nx_r, ny_r, 3), dtype=np.float64)
    origins[..., 0] = xx - d[0] * t_back
    origins[..., 1] = yy - d[1] * t_back
    origins[..., 2] = z_top

    dirs = np.broadcast_to(d, origins.shape).copy()
    return origins, dirs, (nx_r, ny_r), (sx, sy)


def _walk_plic_cpu(
    pos0: np.ndarray,
    dir0: np.ndarray,
    phi: np.ndarray,
    n_out: np.ndarray,
    alpha: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    geometry: str,
    iso_phi: float,
    phi_hit_min: float,
    skip_cell: tuple[int, int, int],
) -> tuple[bool, int, int, int, np.ndarray, np.ndarray]:
    """Exact 3D Amanatides-Woo DDA walk with PLIC cut-plane intersection (CPU reference)."""
    nx, ny, nz = phi.shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    px, py, pz = float(pos0[0]), float(pos0[1]), float(pos0[2])
    ux, uy, uz = float(dir0[0]), float(dir0[1]), float(dir0[2])
    # If camera origin lies outside x/y box due to tilt, advance to top entry inside box
    if px < 0.0 or px >= lx or py < 0.0 or py >= ly:
        t_enter = 0.0
        for lo, hi, p0, d0 in ((0.0, lx, px, ux), (0.0, ly, py, uy)):
            if abs(d0) < 1e-30:
                if p0 < lo or p0 >= hi:
                    return False, -1, -1, -1, pos0, -dir0
            else:
                t0 = (lo - p0) / d0
                t1 = (hi - p0) / d0
                t_enter = max(t_enter, min(t0, t1))
        px += ux * (t_enter + 1e-12)
        py += uy * (t_enter + 1e-12)
        pz += uz * (t_enter + 1e-12)
        if pz <= 0.0 or pz >= lz:
            return False, -1, -1, -1, np.array([px, py, pz]), -dir0

    i = int(math.floor(px / dx))
    j = int(math.floor(py / dy))
    k = int(math.floor(pz / dz))
    if k == nz and pz <= lz and uz < 0.0:
        k = nz - 1
    entry = np.array([-ux, -uy, -uz], dtype=np.float64)
    max_steps = nx + ny + nz + 16
    for _ in range(max_steps):
        if i < 0 or i >= nx or j < 0 or j >= ny or k < 0 or k >= nz:
            return False, -1, -1, -1, np.array([px, py, pz]), entry
        tx = ((i + 1) * dx - px) / ux if ux > 0.0 else ((i * dx - px) / ux if ux < 0.0 else 1e30)
        ty = ((j + 1) * dy - py) / uy if uy > 0.0 else ((j * dy - py) / uy if uy < 0.0 else 1e30)
        tz = ((k + 1) * dz - pz) / uz if uz > 0.0 else ((k * dz - pz) / uz if uz < 0.0 else 1e30)
        tx = max(0.0, tx)
        ty = max(0.0, ty)
        tz = max(0.0, tz)
        length = min(tx, ty, tz)

        ph = phi[i, j, k]
        is_skip = (i == skip_cell[0] and j == skip_cell[1] and k == skip_cell[2])
        if not is_skip and length > 0.0:
            if geometry == "iso_phi":
                if ph >= iso_phi:
                    n = n_out[i, j, k]
                    nlen = float(np.linalg.norm(n))
                    n_use = n / nlen if nlen > 1e-12 else entry
                    return True, i, j, k, np.array([px, py, pz]), n_use
            else:
                if ph >= 1.0 - 1e-9:
                    return True, i, j, k, np.array([px, py, pz]), entry
                if ph > phi_hit_min:
                    nx_c, ny_c, nz_c = n_out[i, j, k]
                    gx, gy, gz = nx_c / dx, ny_c / dy, nz_c / dz
                    # Signed distance f = n . u - alpha in unit cell coords; metal is f <= 0
                    u0 = (px - i * dx) / dx
                    v0 = (py - j * dy) / dy
                    w0 = (pz - k * dz) / dz
                    f = nx_c * u0 + ny_c * v0 + nz_c * w0 - alpha[i, j, k]
                    slope = gx * ux + gy * uy + gz * uz
                    if f <= 0.0:
                        gn = math.sqrt(gx * gx + gy * gy + gz * gz)
                        n_use = np.array([gx / gn, gy / gn, gz / gn]) if gn > 1e-12 else entry
                        return True, i, j, k, np.array([px, py, pz]), n_use
                    if slope < 0.0 and f < -slope * length:
                        t_hit = -f / slope
                        hx = px + ux * t_hit
                        hy = py + uy * t_hit
                        hz = pz + uz * t_hit
                        gn = math.sqrt(gx * gx + gy * gy + gz * gz)
                        n_use = np.array([gx / gn, gy / gn, gz / gn]) if gn > 1e-12 else entry
                        return True, i, j, k, np.array([hx, hy, hz]), n_use

        px += ux * length
        py += uy * length
        pz += uz * length
        if tx <= ty and tx <= tz:
            sx = 1 if ux > 0.0 else -1
            i += sx
            entry = np.array([-float(sx), 0.0, 0.0])
        elif ty <= tx and ty <= tz:
            sy = 1 if uy > 0.0 else -1
            j += sy
            entry = np.array([0.0, -float(sy), 0.0])
        else:
            sz = 1 if uz > 0.0 else -1
            k += sz
            entry = np.array([0.0, 0.0, -float(sz)])
    return False, -1, -1, -1, np.array([px, py, pz]), entry


def _sample_cosine_hemisphere(n: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cosine-weighted hemisphere direction around unit normal n."""
    u1 = float(rng.random())
    u2 = float(rng.random())
    r = math.sqrt(u1)
    phi = 2.0 * math.pi * u2
    lx = r * math.cos(phi)
    ly = r * math.sin(phi)
    lz = math.sqrt(max(0.0, 1.0 - u1))
    # Build orthonormal basis (t1, t2, n)
    if abs(n[2]) < 0.9:
        t1 = np.cross(np.array([0.0, 0.0, 1.0]), n)
    else:
        t1 = np.cross(np.array([1.0, 0.0, 0.0]), n)
    t1 /= max(np.linalg.norm(t1), 1e-30)
    t2 = np.cross(n, t1)
    d = lx * t1 + ly * t2 + lz * n
    return d / max(np.linalg.norm(d), 1e-30)


def trace_cpu(
    geom: InterfaceGeometry,
    spec_cfg: SpectralConfig,
    eps_cfg: EmissivityConfig,
    ray_cfg: RayTraceConfig,
    *,
    pixel_subset: np.ndarray | None = None,
) -> TraceResult:
    """Exact CPU reference backward path tracer (FP64)."""
    t0 = time.perf_counter()
    origins, dirs, (nx_r, ny_r), (sx, sy) = _camera_rays(geom, ray_cfg)
    l_env = float(band_integrated_radiance(ray_cfg.env_temperature_K, spec_cfg))
    h_min = min(geom.dx, geom.dy, geom.dz)
    eps_off = max(1e-6, float(ray_cfg.self_hit_eps_cells)) * h_min

    # Precompute cell radiance table B(T_metal)
    b_table = np.where(
        geom.valid_metal_mask & np.isfinite(geom.T_metal),
        band_integrated_radiance(np.where(np.isfinite(geom.T_metal), geom.T_metal, 0.0), spec_cfg),
        0.0,
    )

    direct = np.zeros((nx_r, ny_r), dtype=np.float64)
    refl = np.zeros((nx_r, ny_r), dtype=np.float64)
    env = np.zeros((nx_r, ny_r), dtype=np.float64)
    rem_w = np.zeros((nx_r, ny_r), dtype=np.float64)
    hit_mask = np.zeros((nx_r, ny_r), dtype=bool)
    hit_pos = np.full((nx_r, ny_r, 3), np.nan, dtype=np.float64)
    hit_nrm = np.full((nx_r, ny_r, 3), np.nan, dtype=np.float64)
    hit_T = np.full((nx_r, ny_r), np.nan, dtype=np.float64)
    hit_fl = np.full((nx_r, ny_r), np.nan, dtype=np.float64)
    hit_eps = np.full((nx_r, ny_r), np.nan, dtype=np.float64)
    hit_cos = np.full((nx_r, ny_r), np.nan, dtype=np.float64)
    fb_mask = np.zeros((nx_r, ny_r), dtype=bool)
    w_ord = np.zeros((nx_r, ny_r), dtype=np.float64)
    w_sum = np.zeros((nx_r, ny_r), dtype=np.float64)
    max_ord = np.zeros((nx_r, ny_r), dtype=np.int32)
    n_bnc = np.zeros((nx_r, ny_r), dtype=np.int32)

    is_diff = ray_cfg.reflection_model == "diffuse"
    n_spp = int(ray_cfg.diffuse_samples) if is_diff else 1
    rng = np.random.default_rng(int(ray_cfg.seed))

    if pixel_subset is not None:
        coords = pixel_subset
    else:
        ii, jj = np.meshgrid(np.arange(nx_r), np.arange(ny_r), indexing="ij")
        coords = np.stack([ii.ravel(), jj.ravel()], axis=1)

    for ix, iy in coords:
        o0 = origins[ix, iy]
        d0 = dirs[ix, iy]
        acc_d = 0.0
        acc_r = 0.0
        acc_e = 0.0
        acc_rem = 0.0
        acc_wo = 0.0
        acc_ws = 0.0
        mx_o = 0
        nb_max = 0

        for s in range(n_spp):
            pos = o0.copy()
            d = d0.copy()
            w = 1.0
            skip = (-1, -1, -1)
            for b in range(int(ray_cfg.max_bounces) + 1):
                hit, hi, hj, hk, hpos, n_hit = _walk_plic_cpu(
                    pos, d, geom.phi, geom.normal_out, geom.alpha,
                    geom.dx, geom.dy, geom.dz, ray_cfg.geometry, ray_cfg.iso_phi,
                    float(ray_cfg.phi_hit_min), skip,
                )
                if not hit:
                    contrib_e = w * l_env
                    acc_e += contrib_e
                    w = 0.0
                    break
                cos_th = max(0.0, float(-np.dot(d, n_hit)))
                if float(np.dot(d, n_hit)) > 0.0:
                    # Flip if hitting back face of an exposed cell
                    n_hit = -n_hit
                    cos_th = max(0.0, float(-np.dot(d, n_hit)))
                fl_h = float(geom.fl[hi, hj, hk])
                eps_h = float(emissivity_value(fl_h, cos_th, eps_cfg))
                b_val = float(b_table[hi, hj, hk])
                emit = w * eps_h * b_val
                if b == 0:
                    acc_d += emit
                    if s == 0:
                        hit_mask[ix, iy] = True
                        hit_pos[ix, iy] = hpos
                        hit_nrm[ix, iy] = n_hit
                        hit_T[ix, iy] = float(geom.T_metal[hi, hj, hk])
                        hit_fl[ix, iy] = fl_h
                        hit_eps[ix, iy] = eps_h
                        hit_cos[ix, iy] = cos_th
                        fb_mask[ix, iy] = bool(geom.fallback_mask[hi, hj, hk])
                else:
                    acc_r += emit
                acc_wo += emit * b
                acc_ws += emit
                mx_o = max(mx_o, b)
                nb_max = max(nb_max, b + 1)

                w_next = w * (1.0 - eps_h)
                if b >= int(ray_cfg.max_bounces) or w_next <= float(ray_cfg.min_weight):
                    acc_rem += w_next
                    w = 0.0
                    break
                w = w_next
                if is_diff:
                    d_new = _sample_cosine_hemisphere(n_hit, rng)
                else:
                    d_new = d + 2.0 * cos_th * n_hit
                    dn = float(np.linalg.norm(d_new))
                    d_new = d_new / dn if dn > 1e-15 else n_hit
                d = d_new
                pos = hpos + eps_off * n_hit
                skip = (hi, hj, hk)

        inv_s = 1.0 / n_spp
        direct[ix, iy] = acc_d * inv_s
        refl[ix, iy] = acc_r * inv_s
        env[ix, iy] = acc_e * inv_s
        rem_w[ix, iy] = acc_rem * inv_s
        w_ord[ix, iy] = acc_wo
        w_sum[ix, iy] = acc_ws
        max_ord[ix, iy] = mx_o
        n_bnc[ix, iy] = nb_max

    total = direct + refl + env
    mean_ord = np.where(w_sum > 0.0, w_ord / np.maximum(w_sum, 1e-300), 0.0)
    return TraceResult(
        shape_xy=(nx_r, ny_r),
        origin_xy_m=(0.0, 0.0),
        spacing_xy_m=(sx, sy),
        direct_L=direct,
        reflected_L=refl,
        env_L=env,
        total_L=total,
        remaining_weight=rem_w,
        hit_mask=hit_mask,
        hit_pos_m=hit_pos,
        hit_normal=hit_nrm,
        hit_T_K=hit_T,
        hit_fl=hit_fl,
        hit_eps=hit_eps,
        hit_cos_theta=hit_cos,
        fallback_mask=fb_mask,
        mean_order=mean_ord,
        max_order=max_ord,
        n_bounces=n_bnc,
        backend="cpu",
        elapsed_s=time.perf_counter() - t0,
        peak_vram_mb=0.0,
        samples_per_pixel=n_spp,
    )


if WARP_AVAILABLE:
    @wp.func
    def _wp_rand01(state: wp.uint32) -> wp.uint32:
        # PCG-like fast deterministic hash step
        s = state * wp.uint32(747796405) + wp.uint32(2891336453)
        word = ((s >> ((s >> wp.uint32(28)) + wp.uint32(4))) ^ s) * wp.uint32(277803737)
        return (word >> wp.uint32(22)) ^ word

    @wp.func
    def _wp_u01(x: wp.uint32) -> wp.float64:
        return wp.float64(x) / wp.float64(4294967296.0)

    @wp.func
    def _wp_conductor_eps(c: wp.float64, n: wp.float64, k: wp.float64) -> wp.float64:
        if c <= wp.float64(1.0e-10):
            return wp.float64(0.0)
        s2 = wp.float64(1.0) - c * c
        er = n * n - k * k - s2
        ei = wp.float64(2.0) * n * k
        mag = wp.sqrt(er * er + ei * ei)
        a = wp.sqrt(wp.float64(0.5) * (mag + er))
        b = wp.sqrt(wp.max(wp.float64(0.5) * (mag - er), wp.float64(0.0)))
        rs = ((a - c) * (a - c) + b * b) / wp.max((a + c) * (a + c) + b * b, wp.float64(1.0e-30))
        q = s2 / wp.max(c, wp.float64(1.0e-12))
        rp = rs * (((a - q) * (a - q) + b * b) / wp.max((a + q) * (a + q) + b * b, wp.float64(1.0e-30)))
        return wp.clamp(wp.float64(1.0) - wp.float64(0.5) * (rs + rp), wp.float64(0.0), wp.float64(1.0))

    @wp.func
    def _wp_eval_eps(
        fl_h: wp.float64,
        cos_th: wp.float64,
        eps_mode: int,
        eps_fixed: wp.float64,
        eps_solid: wp.float64,
        eps_liquid: wp.float64,
        ang_mode: int,
        ang_n: wp.float64,
        ang_k: wp.float64,
        eps_norm_ref: wp.float64,
    ) -> wp.float64:
        base = eps_fixed
        if eps_mode == 1:
            fc = wp.clamp(fl_h, wp.float64(0.0), wp.float64(1.0))
            base = (wp.float64(1.0) - fc) * eps_solid + fc * eps_liquid
        if ang_mode == 0:
            return wp.clamp(base, wp.float64(0.0), wp.float64(1.0))
        if ang_mode == 1:
            r0 = wp.float64(1.0) - base
            omc = wp.float64(1.0) - wp.clamp(cos_th, wp.float64(0.0), wp.float64(1.0))
            omc2 = omc * omc
            r = r0 + (wp.float64(1.0) - r0) * (omc2 * omc2 * omc)
            return wp.clamp(wp.float64(1.0) - r, wp.float64(0.0), wp.float64(1.0))
        ed = _wp_conductor_eps(cos_th, ang_n, ang_k)
        return wp.clamp(base * ed / wp.max(eps_norm_ref, wp.float64(1.0e-12)), wp.float64(0.0), wp.float64(1.0))

    @wp.kernel
    def _vir_trace_kernel(
        origins: wp.array(dtype=wp.vec3d),
        dirs: wp.array(dtype=wp.vec3d),
        phi: wp.array3d(dtype=wp.float64),
        fl_arr: wp.array3d(dtype=wp.float64),
        T_arr: wp.array3d(dtype=wp.float64),
        b_arr: wp.array3d(dtype=wp.float64),
        n_arr: wp.array3d(dtype=wp.vec3d),
        alpha_arr: wp.array3d(dtype=wp.float64),
        fb_arr: wp.array3d(dtype=wp.int32),
        dx: wp.float64, dy: wp.float64, dz: wp.float64,
        nx: int, ny: int, nz: int,
        geom_mode: int,          # 0=plic, 1=iso_phi
        iso_phi: wp.float64,
        phi_hit_min: wp.float64,
        refl_mode: int,          # 0=specular, 1=diffuse
        max_bounces: int,
        min_weight: wp.float64,
        n_spp: int,
        seed_base: wp.uint32,
        l_env: wp.float64,
        eps_off: wp.float64,
        eps_mode: int,
        eps_fixed: wp.float64,
        eps_solid: wp.float64,
        eps_liquid: wp.float64,
        ang_mode: int,
        ang_n: wp.float64,
        ang_k: wp.float64,
        eps_norm_ref: wp.float64,
        out_direct: wp.array(dtype=wp.float64),
        out_refl: wp.array(dtype=wp.float64),
        out_env: wp.array(dtype=wp.float64),
        out_rem: wp.array(dtype=wp.float64),
        out_hit: wp.array(dtype=wp.int32),
        out_pos: wp.array(dtype=wp.vec3d),
        out_nrm: wp.array(dtype=wp.vec3d),
        out_T: wp.array(dtype=wp.float64),
        out_fl: wp.array(dtype=wp.float64),
        out_eps: wp.array(dtype=wp.float64),
        out_cos: wp.array(dtype=wp.float64),
        out_fb: wp.array(dtype=wp.int32),
        out_mean_ord: wp.array(dtype=wp.float64),
        out_max_ord: wp.array(dtype=wp.int32),
        out_nbnc: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        lx = wp.float64(nx) * dx
        ly = wp.float64(ny) * dy
        lz = wp.float64(nz) * dz
        o0 = origins[tid]
        d0 = dirs[tid]

        acc_d = zero
        acc_r = zero
        acc_e = zero
        acc_rem = zero
        acc_wo = zero
        acc_ws = zero
        mx_o = int(0)
        nb_max = int(0)
        hit0 = int(0)
        pos0_hit = wp.vec3d(zero, zero, zero)
        nrm0_hit = wp.vec3d(zero, zero, zero)
        T0_hit = zero
        fl0_hit = zero
        eps0_hit = zero
        cos0_hit = zero
        fb0_hit = int(0)
        max_steps = nx + ny + nz + 16
        rng_s = seed_base ^ (wp.uint32(tid) * wp.uint32(1664525) + wp.uint32(1013904223))

        for s in range(n_spp):
            pos = o0
            d = d0
            w = one
            skip_i = int(-1)
            skip_j = int(-1)
            skip_k = int(-1)

            for b in range(max_bounces + 1):
                px = pos[0]
                py = pos[1]
                pz = pos[2]
                ux = d[0]
                uy = d[1]
                uz = d[2]

                # Advance onto x/y domain entry if tilted origin starts outside box
                outside_bad = int(0)
                if px < zero or px >= lx or py < zero or py >= ly:
                    t_ent = zero
                    if wp.abs(ux) < wp.float64(1.0e-30):
                        if px < zero or px >= lx:
                            outside_bad = int(1)
                    else:
                        tx0 = (zero - px) / ux
                        tx1 = (lx - px) / ux
                        t_ent = wp.max(t_ent, wp.min(tx0, tx1))
                    if wp.abs(uy) < wp.float64(1.0e-30):
                        if py < zero or py >= ly:
                            outside_bad = int(1)
                    else:
                        ty0 = (zero - py) / uy
                        ty1 = (ly - py) / uy
                        t_ent = wp.max(t_ent, wp.min(ty0, ty1))
                    px += ux * (t_ent + wp.float64(1.0e-12))
                    py += uy * (t_ent + wp.float64(1.0e-12))
                    pz += uz * (t_ent + wp.float64(1.0e-12))
                    if pz <= zero or pz >= lz:
                        outside_bad = int(1)

                hit = int(0)
                hi = int(-1)
                hj = int(-1)
                hk = int(-1)
                hpos = pos
                n_hit = -d

                if outside_bad == 0:
                    i = int(wp.floor(px / dx))
                    j = int(wp.floor(py / dy))
                    k = int(wp.floor(pz / dz))
                    if k == nz and pz <= lz and uz < zero:
                        k = nz - 1
                    entry = wp.vec3d(-ux, -uy, -uz)

                    for _ in range(max_steps):
                        if i < 0 or i >= nx or j < 0 or j >= ny or k < 0 or k >= nz:
                            break
                        tx = wp.float64(1.0e30)
                        if ux > zero:
                            tx = wp.max(zero, (wp.float64(i + 1) * dx - px) / ux)
                        elif ux < zero:
                            tx = wp.max(zero, (wp.float64(i) * dx - px) / ux)
                        ty = wp.float64(1.0e30)
                        if uy > zero:
                            ty = wp.max(zero, (wp.float64(j + 1) * dy - py) / uy)
                        elif uy < zero:
                            ty = wp.max(zero, (wp.float64(j) * dy - py) / uy)
                        tz = wp.float64(1.0e30)
                        if uz > zero:
                            tz = wp.max(zero, (wp.float64(k + 1) * dz - pz) / uz)
                        elif uz < zero:
                            tz = wp.max(zero, (wp.float64(k) * dz - pz) / uz)
                        length = wp.min(tx, wp.min(ty, tz))
                        ph = phi[i, j, k]
                        is_skip = int(0)
                        if i == skip_i and j == skip_j and k == skip_k:
                            is_skip = int(1)

                        if is_skip == 0 and length > zero:
                            if geom_mode == 1:
                                if ph >= iso_phi:
                                    nv = n_arr[i, j, k]
                                    nl = wp.length(nv)
                                    n_hit = entry
                                    if nl > wp.float64(1.0e-12):
                                        n_hit = nv / nl
                                    hit = int(1)
                                    hi = i
                                    hj = j
                                    hk = k
                                    hpos = wp.vec3d(px, py, pz)
                                    break
                            else:
                                if ph >= one - wp.float64(1.0e-9):
                                    hit = int(1)
                                    hi = i
                                    hj = j
                                    hk = k
                                    hpos = wp.vec3d(px, py, pz)
                                    n_hit = entry
                                    break
                                if ph > phi_hit_min:
                                    nv = n_arr[i, j, k]
                                    gx = nv[0] / dx
                                    gy = nv[1] / dy
                                    gz = nv[2] / dz
                                    u0 = (px - wp.float64(i) * dx) / dx
                                    v0 = (py - wp.float64(j) * dy) / dy
                                    w0 = (pz - wp.float64(k) * dz) / dz
                                    f = nv[0] * u0 + nv[1] * v0 + nv[2] * w0 - alpha_arr[i, j, k]
                                    slope = gx * ux + gy * uy + gz * uz
                                    if f <= zero:
                                        gn = wp.sqrt(gx * gx + gy * gy + gz * gz)
                                        n_hit = entry
                                        if gn > wp.float64(1.0e-12):
                                            n_hit = wp.vec3d(gx / gn, gy / gn, gz / gn)
                                        hit = int(1)
                                        hi = i
                                        hj = j
                                        hk = k
                                        hpos = wp.vec3d(px, py, pz)
                                        break
                                    if slope < zero and f < -slope * length:
                                        th = -f / slope
                                        gn = wp.sqrt(gx * gx + gy * gy + gz * gz)
                                        n_hit = entry
                                        if gn > wp.float64(1.0e-12):
                                            n_hit = wp.vec3d(gx / gn, gy / gn, gz / gn)
                                        hit = int(1)
                                        hi = i
                                        hj = j
                                        hk = k
                                        hpos = wp.vec3d(px + ux * th, py + uy * th, pz + uz * th)
                                        break

                        px += ux * length
                        py += uy * length
                        pz += uz * length
                        if tx <= ty and tx <= tz:
                            sx_i = int(1)
                            if ux < zero:
                                sx_i = int(-1)
                            i += sx_i
                            entry = wp.vec3d(-wp.float64(sx_i), zero, zero)
                        elif ty <= tx and ty <= tz:
                            sy_i = int(1)
                            if uy < zero:
                                sy_i = int(-1)
                            j += sy_i
                            entry = wp.vec3d(zero, -wp.float64(sy_i), zero)
                        else:
                            sz_i = int(1)
                            if uz < zero:
                                sz_i = int(-1)
                            k += sz_i
                            entry = wp.vec3d(zero, zero, -wp.float64(sz_i))

                if hit == 0:
                    acc_e += w * l_env
                    w = zero
                    break

                if wp.dot(d, n_hit) > zero:
                    n_hit = -n_hit
                cos_th = wp.max(zero, -wp.dot(d, n_hit))
                fl_h = fl_arr[hi, hj, hk]
                eps_h = _wp_eval_eps(
                    fl_h, cos_th, eps_mode, eps_fixed, eps_solid, eps_liquid,
                    ang_mode, ang_n, ang_k, eps_norm_ref,
                )
                emit = w * eps_h * b_arr[hi, hj, hk]
                if b == 0:
                    acc_d += emit
                    if s == 0:
                        hit0 = int(1)
                        pos0_hit = hpos
                        nrm0_hit = n_hit
                        T0_hit = T_arr[hi, hj, hk]
                        fl0_hit = fl_h
                        eps0_hit = eps_h
                        cos0_hit = cos_th
                        fb0_hit = fb_arr[hi, hj, hk]
                else:
                    acc_r += emit
                acc_wo += emit * wp.float64(b)
                acc_ws += emit
                if b > mx_o:
                    mx_o = b
                if b + 1 > nb_max:
                    nb_max = b + 1

                w_next = w * (one - eps_h)
                if b >= max_bounces or w_next <= min_weight:
                    acc_rem += w_next
                    w = zero
                    break
                w = w_next
                if refl_mode == 1:
                    rng_s = _wp_rand01(rng_s)
                    u1 = _wp_u01(rng_s)
                    rng_s = _wp_rand01(rng_s)
                    u2 = _wp_u01(rng_s)
                    rr = wp.sqrt(u1)
                    ph_a = wp.float64(6.283185307179586) * u2
                    lx_d = rr * wp.cos(ph_a)
                    ly_d = rr * wp.sin(ph_a)
                    lz_d = wp.sqrt(wp.max(zero, one - u1))
                    ref_v = wp.vec3d(zero, zero, one)
                    if wp.abs(n_hit[2]) >= wp.float64(0.9):
                        ref_v = wp.vec3d(one, zero, zero)
                    t1 = wp.normalize(wp.cross(ref_v, n_hit))
                    t2 = wp.cross(n_hit, t1)
                    d = wp.normalize(lx_d * t1 + ly_d * t2 + lz_d * n_hit)
                else:
                    d_ref = d + wp.float64(2.0) * cos_th * n_hit
                    dl = wp.length(d_ref)
                    if dl > wp.float64(1.0e-15):
                        d = d_ref / dl
                    else:
                        d = n_hit
                pos = hpos + eps_off * n_hit
                skip_i = hi
                skip_j = hj
                skip_k = hk

        inv_s = one / wp.float64(n_spp)
        out_direct[tid] = acc_d * inv_s
        out_refl[tid] = acc_r * inv_s
        out_env[tid] = acc_e * inv_s
        out_rem[tid] = acc_rem * inv_s
        out_hit[tid] = hit0
        out_pos[tid] = pos0_hit
        out_nrm[tid] = nrm0_hit
        out_T[tid] = T0_hit
        out_fl[tid] = fl0_hit
        out_eps[tid] = eps0_hit
        out_cos[tid] = cos0_hit
        out_fb[tid] = fb0_hit
        if acc_ws > zero:
            out_mean_ord[tid] = acc_wo / acc_ws
        else:
            out_mean_ord[tid] = zero
        out_max_ord[tid] = mx_o
        out_nbnc[tid] = nb_max


def trace_cuda(
    geom: InterfaceGeometry,
    spec_cfg: SpectralConfig,
    eps_cfg: EmissivityConfig,
    ray_cfg: RayTraceConfig,
    *,
    device: str = "cuda:0",
) -> TraceResult:
    """Warp/CUDA batch backward thermal-radiation path tracer (FP64)."""
    if not WARP_AVAILABLE:
        raise RuntimeError("Warp is not available; refusing silent fallback to CPU.")
    wp.init()
    if device.startswith("cuda") and not wp.is_cuda_available():
        raise RuntimeError(f"Requested CUDA device '{device}' is unavailable; refusing silent fallback.")

    t0 = time.perf_counter()
    origins, dirs, (nx_r, ny_r), (sx, sy) = _camera_rays(geom, ray_cfg)
    n_rays = nx_r * ny_r
    l_env = float(band_integrated_radiance(ray_cfg.env_temperature_K, spec_cfg))
    h_min = min(geom.dx, geom.dy, geom.dz)
    eps_off = max(1e-6, float(ray_cfg.self_hit_eps_cells)) * h_min

    b_table = np.where(
        geom.valid_metal_mask & np.isfinite(geom.T_metal),
        band_integrated_radiance(np.where(np.isfinite(geom.T_metal), geom.T_metal, 0.0), spec_cfg),
        0.0,
    ).astype(np.float64)
    T_clean = np.where(np.isfinite(geom.T_metal), geom.T_metal, 0.0).astype(np.float64)

    from .radiometry import conductor_fresnel_emissivity
    eps_mode = 0 if eps_cfg.mode == "fixed" else 1
    ang_map = {"isotropic": 0, "schlick": 1, "conductor_fresnel": 2}
    ang_mode = ang_map[eps_cfg.angular_law]
    eps_norm_ref = float(conductor_fresnel_emissivity(1.0, eps_cfg.angular_n, eps_cfg.angular_k))

    # Upload scene arrays
    o_w = wp.from_numpy(np.ascontiguousarray(origins.reshape(n_rays, 3)), dtype=wp.vec3d, device=device)
    d_w = wp.from_numpy(np.ascontiguousarray(dirs.reshape(n_rays, 3)), dtype=wp.vec3d, device=device)
    phi_w = wp.from_numpy(np.ascontiguousarray(geom.phi), dtype=wp.float64, device=device)
    fl_w = wp.from_numpy(np.ascontiguousarray(geom.fl), dtype=wp.float64, device=device)
    T_w = wp.from_numpy(np.ascontiguousarray(T_clean), dtype=wp.float64, device=device)
    b_w = wp.from_numpy(np.ascontiguousarray(b_table), dtype=wp.float64, device=device)
    n_w = wp.from_numpy(np.ascontiguousarray(geom.normal_out), dtype=wp.vec3d, device=device)
    a_w = wp.from_numpy(np.ascontiguousarray(geom.alpha), dtype=wp.float64, device=device)
    fb_w = wp.from_numpy(np.ascontiguousarray(geom.fallback_mask.astype(np.int32)), dtype=wp.int32, device=device)

    out_direct = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_refl = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_env = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_rem = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_hit = wp.zeros(n_rays, dtype=wp.int32, device=device)
    out_pos = wp.zeros(n_rays, dtype=wp.vec3d, device=device)
    out_nrm = wp.zeros(n_rays, dtype=wp.vec3d, device=device)
    out_T = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_fl = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_eps = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_cos = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_fb = wp.zeros(n_rays, dtype=wp.int32, device=device)
    out_mean_ord = wp.zeros(n_rays, dtype=wp.float64, device=device)
    out_max_ord = wp.zeros(n_rays, dtype=wp.int32, device=device)
    out_nbnc = wp.zeros(n_rays, dtype=wp.int32, device=device)

    is_diff = 1 if ray_cfg.reflection_model == "diffuse" else 0
    n_spp = int(ray_cfg.diffuse_samples) if is_diff else 1

    wp.launch(
        _vir_trace_kernel,
        dim=n_rays,
        inputs=[
            o_w, d_w, phi_w, fl_w, T_w, b_w, n_w, a_w, fb_w,
            wp.float64(geom.dx), wp.float64(geom.dy), wp.float64(geom.dz),
            int(geom.shape[0]), int(geom.shape[1]), int(geom.shape[2]),
            0 if ray_cfg.geometry == "plic" else 1,
            wp.float64(ray_cfg.iso_phi),
            wp.float64(ray_cfg.phi_hit_min),
            is_diff,
            int(ray_cfg.max_bounces),
            wp.float64(ray_cfg.min_weight),
            n_spp,
            wp.uint32(int(ray_cfg.seed) & 0xFFFFFFFF),
            wp.float64(l_env),
            wp.float64(eps_off),
            eps_mode,
            wp.float64(eps_cfg.eps_fixed),
            wp.float64(eps_cfg.eps_solid),
            wp.float64(eps_cfg.eps_liquid),
            ang_mode,
            wp.float64(eps_cfg.angular_n),
            wp.float64(eps_cfg.angular_k),
            wp.float64(eps_norm_ref),
            out_direct, out_refl, out_env, out_rem,
            out_hit, out_pos, out_nrm, out_T, out_fl, out_eps, out_cos, out_fb,
            out_mean_ord, out_max_ord, out_nbnc,
        ],
        device=device,
    )
    wp.synchronize_device(device)

    hit_m = out_hit.numpy().reshape(nx_r, ny_r).astype(bool)
    direct = out_direct.numpy().reshape(nx_r, ny_r)
    refl = out_refl.numpy().reshape(nx_r, ny_r)
    env = out_env.numpy().reshape(nx_r, ny_r)
    rem = out_rem.numpy().reshape(nx_r, ny_r)
    hpos = np.where(hit_m[..., None], out_pos.numpy().reshape(nx_r, ny_r, 3), np.nan)
    hnrm = np.where(hit_m[..., None], out_nrm.numpy().reshape(nx_r, ny_r, 3), np.nan)
    hT = np.where(hit_m, out_T.numpy().reshape(nx_r, ny_r), np.nan)
    hfl = np.where(hit_m, out_fl.numpy().reshape(nx_r, ny_r), np.nan)
    heps = np.where(hit_m, out_eps.numpy().reshape(nx_r, ny_r), np.nan)
    hcos = np.where(hit_m, out_cos.numpy().reshape(nx_r, ny_r), np.nan)
    hfb = out_fb.numpy().reshape(nx_r, ny_r).astype(bool)
    mord = out_mean_ord.numpy().reshape(nx_r, ny_r)
    mxord = out_max_ord.numpy().reshape(nx_r, ny_r)
    nbnc = out_nbnc.numpy().reshape(nx_r, ny_r)

    try:
        peak_mb = float(wp.get_mempool_used_mem_high(device)) / (1024.0 * 1024.0)
    except Exception:
        peak_mb = 0.0

    return TraceResult(
        shape_xy=(nx_r, ny_r),
        origin_xy_m=(0.0, 0.0),
        spacing_xy_m=(sx, sy),
        direct_L=direct,
        reflected_L=refl,
        env_L=env,
        total_L=direct + refl + env,
        remaining_weight=rem,
        hit_mask=hit_m,
        hit_pos_m=hpos,
        hit_normal=hnrm,
        hit_T_K=hT,
        hit_fl=hfl,
        hit_eps=heps,
        hit_cos_theta=hcos,
        fallback_mask=hfb,
        mean_order=mord,
        max_order=mxord,
        n_bounces=nbnc,
        backend=device,
        elapsed_s=time.perf_counter() - t0,
        peak_vram_mb=peak_mb,
        samples_per_pixel=n_spp,
    )


def trace_scene(
    geom: InterfaceGeometry,
    spec_cfg: SpectralConfig,
    eps_cfg: EmissivityConfig,
    ray_cfg: RayTraceConfig,
    *,
    device: str = "cuda:0",
) -> TraceResult:
    """Explicit backend dispatcher (never silently switches CPU <-> CUDA)."""
    if device == "cpu":
        return trace_cpu(geom, spec_cfg, eps_cfg, ray_cfg)
    if device.startswith("cuda"):
        return trace_cuda(geom, spec_cfg, eps_cfg, ray_cfg, device=device)
    raise ValueError(f"Unsupported device '{device}' (expected 'cpu' or 'cuda:N')")
