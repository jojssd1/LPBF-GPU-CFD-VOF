# -*- coding: utf-8 -*-
"""NVIDIA Warp (@wp.func / @wp.kernel) GPU acceleration layer for LPBF VOF-CFD.

Key capabilities
----------------
1. **FP32 / FP64 precision switching** (``precision="fp64"`` or ``"fp32"``):
   - Use ``"fp32"`` on consumer RTX GPUs (where FP64 throughput is 1/64 of FP32)
     for ray-tracing, PLIC, stencil sweeps, and smoothers.
   - Use ``"fp64"`` on A100/H100 or for reference verification.
2. **Register-fused Warp kernels** (both FP64 and FP32 variants):
   - ``wp_plic_alpha_kernel_{f64,f32}``: 5-branch piecewise-cubic 3-D PLIC
     inverse ``alpha(n, phi)`` with zero global temporaries.
   - ``wp_trace_keyhole_rays_kernel_{f64,f32}``: per-ray multi-bounce Fresnel
     keyhole ray-tracing with ``wp.atomic_add`` deposition.
   - ``wp_mg_apply7_kernel_{f64,f32}``: 7-point variable-coefficient stencil
     ``(A p)_c = diag_c p_c - sum_f w_f p_N`` (using integer ``//`` indexing).
   - ``wp_mg_rb_smooth7_kernel_{f64,f32}``: Red-Black Gauss-Seidel / SOR
     7-point multigrid smoother (``(i + j + k) % 2 == color``) replacing raw
     CUDA C string kernels.
3. **Zero-copy CuPy <-> Warp bridge & resident GPU state**:
   - ``as_warp_array`` / ``from_warp_array`` use ``wp.from_cupy`` /
     ``wp.to_cupy`` when CuPy arrays are passed, avoiding host-device copies.
   - ``WarpFieldState`` holds resident GPU arrays across timesteps.
4. **Transparent NumPy/SciPy fallback**:
   - Every public wrapper works identically when Warp or CUDA is unavailable.
"""
# NOTE: do NOT use ``from __future__ import annotations`` here.
# Warp 1.19 resolves kernel annotations with ``inspect.get_annotations(eval_str=True,
# locals=closure_vars)``. With postponed annotations, local aliases such as ``vt``
# that appear only in annotations are not captured as closure variables, causing
# ``NameError: name 'vt' is not defined`` while building the FP64/FP32 kernels.
from dataclasses import dataclass
from typing import Any
import os
import numpy as np

try:
    import warp as wp
    wp.init()
    WARP_AVAILABLE = True
except Exception:
    wp = None
    WARP_AVAILABLE = False


# Scheduling thresholds only. After the last compaction, a single pass
# drains every remaining branch up to the user's original bounce limit.
_COMPACT_MIN_RAYS = 16384
_COMPACT_MIN_LIVE = 8192
_COMPACT_PASSES = 16
_RAY_CAPACITY_BLOCK = 16384


def _normalize_precision(precision: str) -> str:
    p = str(precision).strip().lower()
    if p in ("fp64", "float64", "double", "64"):
        return "fp64"
    if p in ("fp32", "float32", "single", "32"):
        return "fp32"
    raise ValueError(f"Unsupported precision '{precision}'; use 'fp64' or 'fp32'.")


def _is_cupy_array(arr: Any) -> bool:
    return type(arr).__module__.startswith("cupy")


def _resolve_device(device: str) -> str:
    if not WARP_AVAILABLE:
        return "cpu"
    if device == "cpu":
        return "cpu"
    return device if wp.is_cuda_available() else "cpu"


def as_warp_array(arr: Any, dtype=None, device: str = "cuda"):
    """Convert NumPy, CuPy, or existing Warp array to a Warp array.

    - Existing ``wp.array``: returned directly (zero-copy).
    - ``cupy.ndarray``: wrapped via ``wp.from_cupy`` (zero-copy shared VRAM).
    - ``numpy.ndarray``: uploaded via ``wp.from_numpy``.
    """
    if not WARP_AVAILABLE:
        return arr
    if isinstance(arr, wp.array):
        return arr
    dev = _resolve_device(device)
    if _is_cupy_array(arr):
        return wp.from_cupy(arr, dtype=dtype)
    np_dtype = np.float32 if (dtype in (wp.float32, wp.vec3f)) else np.float64
    a = np.ascontiguousarray(arr, dtype=np_dtype)
    return wp.from_numpy(a, dtype=dtype, device=dev)


def from_warp_array(wp_arr: Any, like: Any = None, shape: tuple[int, ...] | None = None):
    """Return a CuPy view (zero-copy) if ``like`` is CuPy, else a NumPy array."""
    if not WARP_AVAILABLE or not isinstance(wp_arr, wp.array):
        out = np.asarray(wp_arr)
        return out.reshape(shape) if shape is not None else out
    if like is not None and isinstance(like, wp.array):
        return wp_arr
    if like is not None and _is_cupy_array(like):
        out = wp.to_cupy(wp_arr)
        return out.reshape(shape) if shape is not None else out
    out = wp_arr.numpy()
    return out.reshape(shape) if shape is not None else out


# ============================================================================ #
#  Warp kernel factory for FP64 and FP32
# ============================================================================ #
_KERNELS: dict[str, dict[str, Any]] = {}


def _build_warp_kernels_for_precision(prec: str) -> dict[str, Any]:
    """Instantiate FP64 or FP32 Warp @wp.func and @wp.kernel sets."""
    if not WARP_AVAILABLE:
        return {}
    if prec in _KERNELS:
        return _KERNELS[prec]

    ft = wp.float64 if prec == "fp64" else wp.float32
    vt = wp.vec3d if prec == "fp64" else wp.vec3f
    eps_deg = ft(1.0e-15) if prec == "fp64" else ft(1.0e-7)
    eps_nrm = ft(1.0e-30) if prec == "fp64" else ft(1.0e-12)
    eps_dv = ft(1.0e-14) if prec == "fp64" else ft(1.0e-7)
    tol_vol = ft(5.0e-15) if prec == "fp64" else ft(1.0e-6)
    four_pi = ft(4.0*np.pi)
    ray_eps = ft(1.0e-10) if prec == "fp64" else ft(5.0e-5)
    n_bisect = 52 if prec == "fp64" else 24

    @wp.func
    def wp_area2d(a_in: ft, b_in: ft, c: ft) -> ft:
        a = wp.abs(a_in)
        b = wp.abs(b_in)
        if c <= ft(0.0):
            return ft(0.0)
        if c >= a + b:
            return ft(1.0)
        if a < eps_deg and b < eps_deg:
            if c > ft(0.0):
                return ft(1.0)
            return ft(0.0)
        if a < eps_deg or b < eps_deg:
            den = wp.max(a, b)
            return wp.clamp(c / den, ft(0.0), ft(1.0))
        m = wp.min(a, b)
        M = wp.max(a, b)
        ab = a * b
        if c <= m:
            return (c * c) / (ft(2.0) * ab)
        if c >= M:
            d = a + b - c
            return ft(1.0) - (d * d) / (ft(2.0) * ab)
        return (c - ft(0.5) * m) / M

    @wp.func
    def wp_antideriv2d(a_in: ft, b_in: ft, c: ft) -> ft:
        if c <= ft(0.0):
            return ft(0.0)
        a = wp.abs(a_in)
        b = wp.abs(b_in)
        if a < eps_deg and b < eps_deg:
            return wp.max(c, ft(0.0))
        if a < eps_deg or b < eps_deg:
            M1 = wp.max(a, b)
            if c <= M1:
                return (c * c) / (ft(2.0) * M1)
            return ft(0.5) * M1 + (c - M1)
        m = wp.min(a, b)
        M = wp.max(a, b)
        ab = a * b
        F_m = (m * m * m) / (ft(6.0) * ab)
        if c <= m:
            return (c * c * c) / (ft(6.0) * ab)
        if c <= M:
            return F_m + ((c - ft(0.5) * m) * (c - ft(0.5) * m)
                          - (ft(0.5) * m) * (ft(0.5) * m)) / (ft(2.0) * M)
        F_M = F_m + ((M - ft(0.5) * m) * (M - ft(0.5) * m)
                     - (ft(0.5) * m) * (ft(0.5) * m)) / (ft(2.0) * M)
        if c <= a + b:
            d = a + b - c
            return F_M + (c - M) - (m * m * m - d * d * d) / (ft(6.0) * ab)
        F_tot = F_M + m - F_m
        return F_tot + (c - (a + b))

    @wp.func
    def wp_fresnel_absorptivity(cos_theta: ft, n_ref: ft, k_ext: ft) -> ft:
        ct = wp.clamp(cos_theta, ft(0.0), ft(1.0))
        if ct <= ft(1.0e-6):
            return ft(0.0)
        st2 = wp.max(ft(0.0), ft(1.0) - ct * ct)
        n2_minus_k2 = n_ref * n_ref - k_ext * k_ext - st2
        four_n2_k2 = ft(4.0) * n_ref * n_ref * k_ext * k_ext
        mag = wp.sqrt(n2_minus_k2 * n2_minus_k2 + four_n2_k2)
        u = wp.sqrt(ft(0.5) * (mag + n2_minus_k2))
        v = wp.sqrt(ft(0.5) * (mag - n2_minus_k2))

        rs_num = (ct - u) * (ct - u) + v * v
        rs_den = (ct + u) * (ct + u) + v * v
        Rs = rs_num / wp.max(rs_den, eps_nrm)

        nt_re = n_ref * n_ref - k_ext * k_ext
        nt_im = ft(2.0) * n_ref * k_ext
        rp_num = (nt_re * ct - u) * (nt_re * ct - u) + (nt_im * ct - v) * (nt_im * ct - v)
        rp_den = (nt_re * ct + u) * (nt_re * ct + u) + (nt_im * ct + v) * (nt_im * ct + v)
        Rp = rp_num / wp.max(rp_den, eps_nrm)
        return wp.clamp(ft(1.0) - ft(0.5) * (Rs + Rp), ft(0.0), ft(1.0))

    @wp.kernel
    def wp_plic_alpha_kernel(
        normals: wp.array(dtype=vt),
        phi: wp.array(dtype=ft),
        alpha_out: wp.array(dtype=ft),
    ):
        tid = wp.tid()
        n = normals[tid]
        ph = wp.clamp(phi[tid], ft(0.0), ft(1.0))
        nrm = wp.length(n)
        if nrm < eps_nrm:
            alpha_out[tid] = ft(0.0)
            return

        ux = n[0] / nrm
        uy = n[1] / nrm
        uz = n[2] / nrm
        wx = wp.abs(ux)
        wy = wp.abs(uy)
        wz = wp.abs(uz)

        nx_dom = wp.max(wx, wp.max(wy, wz))
        nz_min = wp.min(wx, wp.min(wy, wz))
        ny_mid = (wx + wy + wz) - nx_dom - nz_min

        a_off = ft(0.0)
        if ux < ft(0.0):
            a_off += wx
        if uy < ft(0.0):
            a_off += wy
        if uz < ft(0.0):
            a_off += wz
        amax = wx + wy + wz

        if ny_mid < eps_deg and nz_min < eps_deg:
            alpha_out[tid] = (ph - a_off) * nrm
            return

        lo = ft(0.0)
        hi = amax
        k_tail = ft(6.0) * nx_dom * ny_mid * nz_min
        if ph < ft(0.5):
            a = wp.pow(k_tail * ph, ft(1.0 / 3.0))
        else:
            a = amax - wp.pow(k_tail * (ft(1.0) - ph), ft(1.0 / 3.0))
        a = wp.clamp(a, ft(0.0), amax)

        for _ in range(9):
            vol = (wp_antideriv2d(ny_mid, nz_min, a)
                   - wp_antideriv2d(ny_mid, nz_min, a - nx_dom)) / nx_dom
            r = vol - ph
            if r < ft(0.0):
                lo = a
            else:
                hi = a
            dvol = (wp_area2d(ny_mid, nz_min, a)
                    - wp_area2d(ny_mid, nz_min, a - nx_dom)) / nx_dom
            if dvol > eps_dv:
                nxt = a - r / dvol
                if nxt > lo and nxt < hi:
                    a = nxt
                else:
                    a = ft(0.5) * (lo + hi)
            else:
                a = ft(0.5) * (lo + hi)

        vol_chk = (wp_antideriv2d(ny_mid, nz_min, a)
                   - wp_antideriv2d(ny_mid, nz_min, a - nx_dom)) / nx_dom
        if wp.abs(vol_chk - ph) > tol_vol:
            for _ in range(n_bisect):
                mid = ft(0.5) * (lo + hi)
                vm = (wp_antideriv2d(ny_mid, nz_min, mid)
                      - wp_antideriv2d(ny_mid, nz_min, mid - nx_dom)) / nx_dom
                if vm < ph:
                    lo = mid
                else:
                    hi = mid
            a = ft(0.5) * (lo + hi)

        alpha_out[tid] = (a - a_off) * nrm

    @wp.func
    def wp_trilinear_outward_normal(
        normals: wp.array3d(dtype=vt),
        pos: vt,
        dx: ft,
        dy: ft,
        dz: ft,
        nx: int,
        ny: int,
        nz: int,
        fb_i: int,
        fb_j: int,
        fb_k: int,
        y_symmetry: int,
    ) -> vt:
        eps_edge = ft(1.0) + ft(1.0) / ft(1000000.0)
        fx = wp.clamp(pos[0] / dx - ft(0.5), ft(0.0), ft(nx) - eps_edge)
        fz = wp.clamp(pos[2] / dz - ft(0.5), ft(0.0), ft(nz) - eps_edge)
        i0 = int(fx)
        k0 = int(fz)
        i1 = wp.min(i0 + 1, nx - 1)
        k1 = wp.min(k0 + 1, nz - 1)
        tx = fx - ft(i0)
        tz = fz - ft(k0)
        omx = ft(1.0) - tx
        omz = ft(1.0) - tz

        n = vt(ft(0.0), ft(0.0), ft(0.0))
        if y_symmetry == 1 and pos[1] < ft(0.5) * dy:
            s_sym = wp.clamp(pos[1] / (ft(0.5) * dy), ft(0.0), ft(1.0))
            c0 = normals[i0, 0, k0] * omx + normals[i1, 0, k0] * tx
            c1 = normals[i0, 0, k1] * omx + normals[i1, 0, k1] * tx
            c = c0 * omz + c1 * tz
            n = vt(c[0], c[1] * s_sym, c[2])
        else:
            fy = wp.clamp(pos[1] / dy - ft(0.5), ft(0.0), ft(ny) - eps_edge)
            j0 = int(fy)
            j1 = wp.min(j0 + 1, ny - 1)
            ty = fy - ft(j0)
            omy = ft(1.0) - ty
            c00 = normals[i0, j0, k0] * omx + normals[i1, j0, k0] * tx
            c01 = normals[i0, j0, k1] * omx + normals[i1, j0, k1] * tx
            c10 = normals[i0, j1, k0] * omx + normals[i1, j1, k0] * tx
            c11 = normals[i0, j1, k1] * omx + normals[i1, j1, k1] * tx
            c0 = c00 * omy + c10 * ty
            c1 = c01 * omy + c11 * ty
            n = c0 * omz + c1 * tz

        nrm = wp.length(n)
        if nrm < ft(1.0e-12):
            n = normals[fb_i, fb_j, fb_k]
            nrm = wp.length(n)
        return n / wp.max(nrm, eps_nrm)

    # PLIC planes live in cell coordinates. The gradient below is in
    # physical coordinates, so dot(gradient, direction) has units 1/m.
    @wp.func
    def wp_plane_at(pos: vt, i: int, j: int, k: int, ny: int, nz: int,
                    dx: ft, dy: ft, dz: ft, ph: ft,
                    normal: wp.array(dtype=wp.float64), alpha: wp.array(dtype=wp.float64)):
        q = (i * ny + j) * nz + k
        m = vt(ft(normal[3*q]), ft(normal[3*q+1]), ft(normal[3*q+2]))
        a = ft(alpha[q])
        if wp.dot(m, m) < eps_nrm:
            # No gradient: volume-matched horizontal slab (z is up).
            m = vt(ft(0.0), ft(0.0), ft(1.0))
            a = ph
        r = vt(pos[0]/dx - ft(i), pos[1]/dy - ft(j), pos[2]/dz - ft(k))
        return wp.dot(m, r) - a, vt(m[0]/dx, m[1]/dy, m[2]/dz)

    @wp.func
    def wp_sample_weight(mode: int, pos: vt, i: int, j: int, k: int, ny: int, nz: int,
                         dx: ft, dy: ft, dz: ft, ph: ft,
                         normal: wp.array(dtype=wp.float64), alpha: wp.array(dtype=wp.float64)) -> ft:
        if mode == 0:
            if ph >= ft(0.5):
                return ph
            return ft(0.0)
        if ph <= ft(0.0):
            return ft(0.0)
        if ph < ft(1.0):
            f, grad = wp_plane_at(pos, i, j, k, ny, nz, dx, dy, dz, ph, normal, alpha)
            if f > ft(0.0):
                return ft(0.0)
        # Volume-weighted deposition within the metal part of a cut cell.
        return ph

    @wp.func
    def wp_face_distance(x: ft, u: ft, i: int, h: ft) -> ft:
        if u > ft(0.0):
            return wp.max(ft(0.0), (ft(i+1)*h - x)/u)
        if u < ft(0.0):
            return wp.max(ft(0.0), (ft(i)*h - x)/u)
        return ft(1.0e30)

    from .vof_warp import _void_box_edge

    @wp.func
    def wp_box_interval(pos: vt, d: vt, i: int, j: int, k: int, dx: ft, dy: ft, dz: ft,
                        edge: ft, length: ft):
        # Intersect the same centred box used by the thermal surface integral.
        centre = vt((ft(i)+ft(0.5))*dx, (ft(j)+ft(0.5))*dy, (ft(k)+ft(0.5))*dz)
        delta = pos-centre
        radius = vt(dx, dy, dz)*(ft(0.5)*edge)
        lo = ft(0.)
        hi = length
        face = -d
        for axis in range(3):
            if d[axis] == ft(0.):
                if wp.abs(delta[axis]) > radius[axis]:
                    hi = ft(-1.)
            else:
                u = (-radius[axis]-delta[axis])/d[axis]
                v = (radius[axis]-delta[axis])/d[axis]
                near = wp.min(u,v)
                hi = wp.min(hi,wp.max(u,v))
                if near >= lo:
                    lo = near
                    face = vt(ft(0.),ft(0.),ft(0.))
                    face[axis] = -wp.sign(d[axis])
        return lo, hi, face

    @wp.func
    def wp_walk_plic(pos0: vt, dir0: vt, phi: wp.array3d(dtype=ft),
                     normal: wp.array(dtype=wp.float64), alpha: wp.array(dtype=wp.float64),
                     dx: ft, dy: ft, dz: ft, nx: int, ny: int, nz: int, mirror: int):
        # Single-phase void has no vapor field. Traverse geometry only.
        # Traverse every intersected cell once per straight segment. Track
        # integer indices explicitly, including ties at edges and corners.
        pos = pos0
        d = dir0
        hit = int(0)
        i = int(wp.floor(pos[0]/dx))
        j = int(wp.floor(pos[1]/dy))
        k = int(wp.floor(pos[2]/dz))
        if k == nz and pos[2] <= ft(nz)*dz and d[2] < ft(0.0):
            k = nz-1
        entry = -d
        for it in range(nx + 2*ny + nz + 8):
            if i < 0 or i >= nx or j < 0 or j >= ny or k < 0 or k >= nz:
                break
            tx = wp_face_distance(pos[0], d[0], i, dx)
            ty = wp_face_distance(pos[1], d[1], j, dy)
            tz = wp_face_distance(pos[2], d[2], k, dz)
            length = wp.min(tx, wp.min(ty, tz))
            ph = phi[i, j, k]
            if length > ft(0.0) and ph > ft(0.0):
                # A full cell or an exposed face between discontinuous
                # reconstructions has its first metal point at the entry.
                if ph >= ft(1.0):
                    hit = int(1)
                    length = ft(0.0)
                elif _void_box_edge((i*ny+j)*nz+k, normal, alpha) > wp.float64(0.):
                    edge = ft(alpha[(i*ny+j)*nz+k])
                    lo, hi, face = wp_box_interval(pos, d, i, j, k, dx, dy, dz, edge, length)
                    if hi > lo:
                        hit = int(1)
                        entry = face
                        length = lo
                else:
                    f, grad = wp_plane_at(pos, i, j, k, ny, nz, dx, dy, dz, ph, normal, alpha)
                    slope = wp.dot(grad, d)
                    if f < ft(0.0):
                        hit = int(1)
                        length = ft(0.0)
                        # Use the cell's physical PLIC surface normal on exposed-face
                        # staircase ledges instead of the grid-face normal, preventing
                        # artificial 180-deg retro-reflection out of steep keyholes.
                        g_len = wp.length(grad)
                        if g_len > eps_nrm:
                            if slope < ft(0.0):
                                entry = grad / g_len
                            else:
                                # Steep slightly-overhanging wall clipped on a horizontal
                                # PLIC discontinuity step: project onto the grazing wall normal.
                                n_raw = grad / g_len
                                g_perp = n_raw - wp.dot(n_raw, d) * d
                                gp_len = wp.length(g_perp)
                                if gp_len >= ft(0.2):
                                    entry = wp.normalize(g_perp - ft(1.0e-3) * d)
                    elif slope < ft(0.0) and f < -slope * length:
                        hit = int(1)
                        length = -f / slope
                        entry = wp.normalize(grad)
            pos = pos + d * length
            if hit == 1:
                break
            if tx == length:
                sx = int(1)
                if d[0] < ft(0.0):
                    sx = -1
                i += sx
                entry = vt(-ft(sx), ft(0.0), ft(0.0))
            if ty == length:
                sy = int(1)
                if d[1] < ft(0.0):
                    sy = -1
                j += sy
                entry = vt(ft(0.0), -ft(sy), ft(0.0))
                if j < 0 and mirror == 1:
                    j = 0
                    pos = vt(pos[0], ft(0.0), pos[2])
                    d = vt(d[0], -d[1], d[2])
                    entry = vt(ft(0.0), -ft(1.0), ft(0.0))
            if tz == length:
                sz = int(1)
                if d[2] < ft(0.0):
                    sz = -1
                k += sz
                entry = vt(ft(0.0), ft(0.0), -ft(sz))
        return hit, i, j, k, pos, d, entry

    @wp.func
    def wp_deposit(power: wp.array3d(dtype=ft), units: wp.array3d(dtype=wp.uint64),
                   scale: wp.float64, i: int, j: int, k: int, value: ft):
        if scale > wp.float64(0.0):
            # Exact integer addition is independent of GPU scheduling.
            count = wp.uint64(wp.float64(value) * scale + wp.float64(0.5))
            wp.atomic_add(units, i, j, k, count)
        else:
            wp.atomic_add(power, i, j, k, value)

    from .vof_warp import _void_aperture

    @wp.func
    def wp_shadow(q: int, d: vt, dx: ft, dy: ft, dz: ft,
                  m: wp.array(dtype=wp.float64), a: wp.array(dtype=wp.float64),
                  apertures: wp.array(dtype=vt)):
        # Orthographic shadow of the convex cut-cell polyhedron:
        # half the absolute projected areas of the six faces and the cut.
        edge = ft(_void_box_edge(q, m, a))
        if edge > ft(0.):
            return edge*edge*(wp.abs(d[0])*dy*dz + wp.abs(d[1])*dx*dz + wp.abs(d[2])*dx*dy)
        faces = ft(0.0)
        cut = ft(0.0)
        for axis in range(3):
            lo = apertures[2*q][axis]
            hi = apertures[2*q+1][axis]
            da = dx*dy
            if axis == 0:
                da = dy*dz
            elif axis == 1:
                da = dx*dz
            faces += wp.abs(d[axis])*(lo+hi)*da
            cut += d[axis]*(lo-hi)*da
        return ft(0.5)*(faces+wp.abs(cut))

    @wp.kernel
    def wp_cache_apertures(p: wp.array(dtype=wp.float64), m: wp.array(dtype=wp.float64),
                           a: wp.array(dtype=wp.float64), apertures: wp.array(dtype=vt)):
        # Geometry changes every step, but is common to all rays and bounces.
        q = wp.tid()
        if ft(p[q]) > ft(0.) and ft(p[q]) < ft(1.):
            for side in range(2):
                apertures[2*q+side] = vt(ft(_void_aperture(q, 0, side, p, m, a)),
                                          ft(_void_aperture(q, 1, side, p, m, a)),
                                          ft(_void_aperture(q, 2, side, p, m, a)))

    @wp.func
    def wp_metal_segment(pos0: vt, d0: vt, i0: int, j0: int, k0: int,
                         phi: wp.array3d(dtype=ft), m: wp.array(dtype=wp.float64),
                         a: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int,
                         dx: ft, dy: ft, dz: ft, mirror: int, ell: ft, watts: ft,
                         power: wp.array3d(dtype=ft), units: wp.array3d(dtype=wp.uint64),
                         scale: wp.float64, stop_depth: ft):
        # First pass measures contiguous metal. Second integrates exp(-s/ell)
        # exactly over each interval. No sampling across a gas gap.
        i = i0
        j = j0
        k = k0
        pos = pos0
        d = d0
        depth = ft(0.0)
        attenuation = ft(1.0)
        for it in range(nx + 2*ny + nz + 8):
            if i < 0 or i >= nx or j < 0 or j >= ny or k < 0 or k >= nz:
                break
            ph = phi[i,j,k]
            if ph <= ft(0.0):
                break
            tx = wp_face_distance(pos[0], d[0], i, dx)
            ty = wp_face_distance(pos[1], d[1], j, dy)
            tz = wp_face_distance(pos[2], d[2], k, dz)
            step = wp.min(tx, wp.min(ty, tz))
            length = step
            edge = ft(0.)
            if ph < ft(1.):
                edge = ft(_void_box_edge((i*ny+j)*nz+k, m, a))
            if ph < ft(1.) and edge > ft(0.):
                lo, hi, face = wp_box_interval(pos, d, i, j, k, dx, dy, dz, edge, step)
                if lo > ray_eps*wp.min(dx, wp.min(dy,dz)) or hi <= lo:
                    break
                length = hi
            elif ph < ft(1.0):
                f, grad = wp_plane_at(pos, i, j, k, ny, nz, dx, dy, dz, ph, m, a)
                if f > ray_eps:
                    break
                slope = wp.dot(grad, d)
                if slope > ft(0.0):
                    length = wp.min(step, wp.max(ft(0.0), -f / slope))
            if watts > ft(0.0) and length > ft(0.0):
                remaining = wp.exp(-(depth+length)/ell)
                frac = attenuation - remaining
                attenuation = remaining
                wp_deposit(power, units, scale, i, j, k, watts * frac)
                # No following cell can round to a nonzero integer deposit.
                if wp.float64(remaining)*wp.float64(watts)*scale < wp.float64(0.25):
                    break
            depth += length
            if stop_depth > ft(0.) and depth >= stop_depth:
                break
            pos = pos + d*length
            if length < step:
                break
            if tx == step:
                if d[0] > ft(0.0):
                    i += 1
                else:
                    i -= 1
            if ty == step:
                if d[1] > ft(0.0):
                    j += 1
                else:
                    j -= 1
                if j < 0 and mirror == 1:
                    j = 0
                    pos = vt(pos[0], ft(0.0), pos[2])
                    d = vt(d[0], -d[1], d[2])
            if tz == step:
                if d[2] > ft(0.0):
                    k += 1
                else:
                    k -= 1
        return depth, pos, d

    @wp.func
    def wp_film_pol(x: ft, y: ft, u: ft, v: ft, er: ft, ei: ft, decay: ft):
        # r = ((x+iy)-(u+iv))/((x+iy)+(u+iv)), e = exp(2i delta).
        den = (x+u)*(x+u)+(y+v)*(y+v)
        rr = (x*x+y*y-u*u-v*v)/den
        ri = ft(2.0)*(y*u-x*v)/den
        ar = rr*rr-ri*ri
        ai = ft(2.0)*rr*ri
        dr = ft(1.0)-ar*er+ai*ei
        di = ar*ei+ai*er
        norm = wp.max(eps_nrm, dr*dr+di*di)
        refl = (rr*rr+ri*ri)*((ft(1.0)-er)*(ft(1.0)-er)+ei*ei)/norm
        trans = ((ft(1.0)-ar)*(ft(1.0)-ar)+ai*ai)*decay/norm
        return refl, trans

    @wp.func
    def wp_film_rt(ct: ft, n: ft, k: ft, depth: ft, wavelength: ft):
        # Locally parallel slab of complex index n+ik in gas on both sides.
        # For optically thick metal this reduces to semi-infinite Fresnel.
        if depth <= ft(0.0):
            return ft(0.0), ft(1.0)
        if ct <= ft(1.e-6):
            return ft(1.0), ft(0.0)
        re = n*n-k*k
        im = ft(2.0)*n*k
        a = re - (ft(1.0)-ct*ct)
        mag = wp.sqrt(a*a+im*im)
        u = wp.sqrt(wp.max(ft(0.0), ft(0.5)*(mag+a)))
        v = wp.sqrt(wp.max(ft(0.0), ft(0.5)*(mag-a)))
        phase = four_pi*depth/wavelength
        decay = wp.exp(-phase*v)
        er = decay*wp.cos(phase*u)
        ei = decay*wp.sin(phase*u)
        rs, ts = wp_film_pol(ct, ft(0.0), u, v, er, ei, decay)
        rp, tp = wp_film_pol(re*ct, im*ct, u, v, er, ei, decay)
        tr = wp.clamp(ft(0.5)*(ts+tp), ft(0.0), ft(1.0))
        return wp.clamp(ft(0.5)*(rs+rp), ft(0.0), ft(1.0)-tr), tr

    @wp.kernel
    def wp_trace_keyhole_rays_kernel(
        origins: wp.array(dtype=vt),
        dirs: wp.array(dtype=vt),
        powers: wp.array(dtype=ft),
        phi: wp.array3d(dtype=ft),
        fl_field: wp.array3d(dtype=ft),
        normals: wp.array3d(dtype=vt),
        power_out: wp.array3d(dtype=ft),
        first_bounce_out: wp.array(dtype=ft),
        multi_bounce_out: wp.array(dtype=ft),
        escaped_out: wp.array(dtype=ft),
        plume_escape_out: wp.array(dtype=ft),
        bounces_out: wp.array(dtype=int),
        dx: ft,
        dy: ft,
        dz: ft,
        nx: int,
        ny: int,
        nz: int,
        iso_phi: ft,
        n_refract: ft,
        k_extinct: ft,
        k_solid: ft,
        max_bounces: int,
        min_power_frac: ft,
        beer_lambert_ell: ft,
        wavelength: ft,
        patch_xy: ft,
        apertures: wp.array(dtype=vt),
        y_symmetry: int,
        temp_field: wp.array3d(dtype=ft),
        use_temp_optics: int,
        t_sol_opt: ft,
        t_hot_opt: ft,
        n_sol_opt: ft,
        n_hot_opt: ft,
        k_sol_opt: ft,
        k_hot_opt: ft,
        rho_table: wp.array(dtype=wp.float64),
        rho_nodes: int,
        plasma_ratio2: wp.float64,
        collision_per_rho: wp.float64,
        plume_atten: ft,
        plume_t_min: ft,
        use_plic: int,
        plane_n: wp.array(dtype=wp.float64),
        plane_a: wp.array(dtype=wp.float64),
        pending: wp.array2d(dtype=vt),
        totals: wp.array(dtype=wp.float64),
        units: wp.array3d(dtype=wp.uint64),
        scale: wp.float64,
        active_ids: wp.array(dtype=int),
        next_ids: wp.array(dtype=int),
        next_size: wp.array(dtype=int),
        saved_straight: wp.array(dtype=int),
        resume: int,
        compact: int,
    ):
        tid = wp.tid()
        if resume != 0:
            tid = active_ids[tid]
        pos = origins[tid]
        d = dirs[tid]
        p_init = powers[tid]
        p_rem = p_init
        p_cut = p_init * min_power_frac

        lx = ft(nx) * dx
        ly = ft(ny) * dy
        lz = ft(nz) * dz
        h_min = wp.min(dx, wp.min(dy, dz))
        step_ds = (ft(9.0) / ft(20.0)) * h_min
        max_steps = int(ft(2.5) * ft(nx + ny + nz) / (ft(9.0) / ft(20.0))) + 16

        bounce = int(0)
        p_first = ft(0.0)
        p_multi = ft(0.0)
        p_plume_carry = ft(0.0)
        p_plume_esc = ft(0.0)
        prev_phi = ft(0.0)
        escaped_flag = int(0)
        has_last_hit = int(0)
        last_hi = int(0)
        last_hj = int(0)
        last_hk = int(0)
        # Depth-first ray splitting. Each level can defer one reflection.
        stack = int(0)
        escaped = ft(0.0)
        deepest = int(0)
        straight_steps = int(0)
        if resume != 0:
            pos = pending[3*max_bounces+1, tid]
            d = pending[3*max_bounces+2, tid]
            p_first = first_bounce_out[tid]
            p_multi = multi_bounce_out[tid]
            escaped = escaped_out[tid]
            deepest = bounces_out[tid]
            saved = pending[3*max_bounces, tid]
            p_rem = saved[0]
            bounce = int(saved[1])
            stack = int(saved[2])
            straight_steps = saved_straight[tid]
        visited = int(0)
        while (bounce < max_bounces and p_rem > p_cut) or stack > 0:
            # Keep one live thread per input ray. Compact survivors before
            # the next pass, preserving their individual DFS stacks.
            if compact != 0 and visited != 0:
                index = wp.atomic_add(next_size, 0, 1)
                next_ids[index] = tid
                pending[3*max_bounces+1, tid] = pos
                pending[3*max_bounces+2, tid] = d
                pending[3*max_bounces, tid] = vt(p_rem, ft(bounce), ft(stack))
                first_bounce_out[tid] = p_first
                multi_bounce_out[tid] = p_multi
                escaped_out[tid] = escaped
                bounces_out[tid] = deepest
                saved_straight[tid] = straight_steps
                return
            visited = int(1)
            if bounce >= max_bounces or p_rem <= p_cut:
                stack -= 1
                pos = pending[stack*3, tid]
                d = pending[stack*3+1, tid]
                saved = pending[stack*3+2, tid]
                p_rem = saved[0]
                bounce = int(saved[1])
                straight_steps = int(0)
            hit = int(0)
            hit_i = int(0)
            hit_j = int(0)
            hit_k = int(0)
            hit_pos = pos
            surface_n = -d
            if use_plic != 0:
                hit, hit_i, hit_j, hit_k, hit_pos, d, surface_n = wp_walk_plic(
                    pos, d, phi, plane_n, plane_a, dx, dy, dz, nx, ny, nz, y_symmetry)
            else:
                for _ in range(max_steps):
                    if y_symmetry == 1 and pos[1] < ft(0.0):
                        pos = vt(pos[0], -pos[1], pos[2])
                        d = vt(d[0], -d[1], d[2])
                    if (pos[0] <= ft(0.0) or pos[0] >= lx or
                            (y_symmetry == 0 and pos[1] <= ft(0.0)) or pos[1] >= ly or
                            pos[2] <= ft(0.0) or pos[2] >= lz):
                        break
                    ix = wp.clamp(int(pos[0] / dx), 0, nx - 1)
                    iy = wp.clamp(int(pos[1] / dy), 0, ny - 1)
                    iz = wp.clamp(int(pos[2] / dz), 0, nz - 1)
                    cell_phi = phi[ix, iy, iz]
                    if cell_phi >= iso_phi:
                        denom = wp.max(cell_phi - prev_phi, ft(1.0e-12))
                        frac = wp.clamp((iso_phi - prev_phi) / denom, ft(0.0), ft(1.0))
                        hit_pos = pos - (ft(1.0) - frac) * step_ds * d
                        hit = int(1)
                        hit_i = ix
                        hit_j = iy
                        hit_k = iz
                        break
                    if plume_atten > ft(0.0) and p_rem > p_cut:
                        t_gas = temp_field[ix, iy, iz]
                        if t_gas > plume_t_min:
                            dp_plume = p_rem * (ft(1.0) - wp.exp(-plume_atten * step_ds))
                            p_plume_carry += dp_plume
                            p_rem -= dp_plume
                    prev_phi = cell_phi
                    pos = pos + d * step_ds

            if hit == 0:
                if use_plic != 0:
                    escaped += p_rem
                    p_rem = ft(0.0)
                    continue
                escaped_flag = int(1)
                p_plume_esc = p_plume_esc + p_plume_carry
                p_rem = p_rem + p_plume_carry
                p_plume_carry = ft(0.0)
                break

            has_last_hit = int(1)
            last_hi = hit_i
            last_hj = hit_j
            last_hk = hit_k

            p_plume_hit = ft(0.0)
            if p_plume_carry > ft(0.0):
                p_plume_hit = p_plume_carry
                p_plume_carry = ft(0.0)

            n_out = surface_n
            cos_th = wp.clamp(-wp.dot(d, n_out), ft(0.0), ft(1.0))
            if use_plic == 0:
                n_out = wp_trilinear_outward_normal(
                    normals, hit_pos, dx, dy, dz, nx, ny, nz,
                    hit_i, hit_j, hit_k, y_symmetry,
                )
                cos_th = -wp.dot(d, n_out)
                if cos_th <= ft(0.0):
                    n_cell = normals[hit_i, hit_j, hit_k]
                    cos_cell = -wp.dot(d, n_cell)
                    if cos_cell > ft(0.0):
                        n_out = n_cell
                        cos_th = cos_cell
                    else:
                        cos_th = ft(1.0e-4)
            fl_h = wp.clamp(fl_field[hit_i, hit_j, hit_k], ft(0.0), ft(1.0))
            n_eff = n_refract
            k_eff = k_solid + fl_h * (k_extinct - k_solid)
            if use_temp_optics == 1:
                t_cell = temp_field[hit_i, hit_j, hit_k]
                denom_t = wp.max(t_hot_opt - t_sol_opt, ft(1.0))
                s_t = wp.clamp((t_cell - t_sol_opt) / denom_t, ft(0.0), ft(1.0))
                n_eff = n_sol_opt + s_t * (n_hot_opt - n_sol_opt)
                k_eff = k_sol_opt + s_t * (k_hot_opt - k_sol_opt)
            elif use_temp_optics == 2:
                # Linear interpolation of electrical resistivity, constant
                # endpoint extrapolation. Evaluate Drude at each actual hit.
                dr_tk = wp.float64(temp_field[hit_i, hit_j, hit_k])
                dr_j = int(0)
                while dr_j+2 < rho_nodes and dr_tk > rho_table[2*dr_j+2]:
                    dr_j += 1
                dr_w = wp.clamp((dr_tk-rho_table[2*dr_j])/(rho_table[2*dr_j+2]-rho_table[2*dr_j]),
                             wp.float64(0.), wp.float64(1.))
                dr_rho = rho_table[2*dr_j+1]+dr_w*(rho_table[2*dr_j+3]-rho_table[2*dr_j+1])
                dr_ratio = collision_per_rho*dr_rho
                dr_frac = plasma_ratio2/(wp.float64(1.)+dr_ratio*dr_ratio)
                dr_er = wp.float64(1.)-dr_frac
                dr_ei = dr_ratio*dr_frac
                dr_mag = wp.sqrt(dr_er*dr_er+dr_ei*dr_ei)
                dr_big = wp.sqrt(wp.float64(.5)*(dr_mag+wp.abs(dr_er)))
                dr_small = wp.float64(.5)*dr_ei/dr_big
                n_eff = ft(dr_big)
                k_eff = ft(dr_small)
                if dr_er < wp.float64(0.):
                    n_eff = ft(dr_small)
                    k_eff = ft(dr_big)
            alpha_abs = wp_fresnel_absorptivity(cos_th, n_eff, k_eff)
            p_abs = p_rem * alpha_abs
            p_dep = p_abs + p_plume_hit
            coverage = ft(1.0)
            bypass = int(0)
            if use_plic != 0:
                # Stop the normal thickness query only once the film decay
                # underflows and 1-exp(-depth/ell) rounds to one. For
                # 1 <= k <= 10 and 0 <= n <= 10, Im(sqrt(N^2-sin^2)) >= k.
                # The transmitted ray below must still find the true exit.
                stop_depth = ft(0.)
                if k_eff >= ft(1.) and k_eff <= ft(10.) and n_eff >= ft(0.) and n_eff <= ft(10.):
                    stop_depth = wp.max(ft(40.)*beer_lambert_ell, ft(70.)*wavelength/k_eff)
                depth, end_pos, end_dir = wp_metal_segment(
                    hit_pos, -n_out, hit_i, hit_j, hit_k, phi, plane_n, plane_a,
                    nx, ny, nz, dx, dy, dz, y_symmetry, beer_lambert_ell, ft(0.0),
                    power_out, units, scale, stop_depth)
                reflect, transmit = wp_film_rt(cos_th, n_eff, k_eff, depth, wavelength)
                # A quadrature point cannot intercept more than the
                # projected area of the entire donor. This bound does not
                # estimate the exact overlap of two arbitrary polygons.
                fill = ft(1.0)
                footprint = patch_xy*wp.abs(dirs[tid][2])
                if footprint > ft(0.0) and phi[hit_i,hit_j,hit_k] < ft(1.0):
                    q = (hit_i*ny+hit_j)*nz+hit_k
                    shadow = wp_shadow(q, d, dx, dy, dz, plane_n, plane_a, apertures)
                    fill = wp.min(ft(1.0), shadow/footprint)
                if ft(1.0)-fill > fill*transmit:
                    bypass = int(1)
                coverage = fill*(ft(1.0)-transmit)
                p_abs = p_rem * wp.max(ft(0.0), coverage - fill*reflect)
                p_dep = p_abs
                integral = ft(0.0)
                if beer_lambert_ell > ft(0.0):
                    integral = ft(1.0)-wp.exp(-depth/beer_lambert_ell)
                if integral > ft(0.0) and p_dep > ft(0.0):
                    deposited_depth, last_pos, last_dir = wp_metal_segment(
                        hit_pos, -n_out, hit_i, hit_j, hit_k, phi, plane_n, plane_a,
                        nx, ny, nz, dx, dy, dz, y_symmetry, beer_lambert_ell, p_dep/integral,
                        power_out, units, scale, ft(0.))
                else:
                    wp_deposit(power_out, units, scale, hit_i, hit_j, hit_k, p_dep)
            elif beer_lambert_ell > ft(0.0):
                ds_dep = ft(0.5) * beer_lambert_ell
                offset = ft(0.5)
                w_sum = ft(0.0)
                for m in range(8):
                    s_m = (ft(m) + offset) * ds_dep
                    qpos = hit_pos - n_out * s_m
                    if (qpos[0] >= ft(0.0) and qpos[0] < lx and
                            qpos[1] >= ft(0.0) and qpos[1] < ly and
                            qpos[2] >= ft(0.0) and qpos[2] < lz):
                        sx = wp.clamp(int(qpos[0] / dx), 0, nx - 1)
                        sy = wp.clamp(int(qpos[1] / dy), 0, ny - 1)
                        sz = wp.clamp(int(qpos[2] / dz), 0, nz - 1)
                        ph_s = phi[sx, sy, sz]
                        weight = wp_sample_weight(use_plic, qpos, sx, sy, sz, ny, nz, dx, dy, dz,
                                                  ph_s, plane_n, plane_a)
                        if weight > ft(0.0):
                            w_sum += wp.exp(-s_m / beer_lambert_ell) * weight
                if w_sum > ft(1.0e-12):
                    inv_w = p_dep / w_sum
                    for m in range(8):
                        s_m = (ft(m) + offset) * ds_dep
                        qpos = hit_pos - n_out * s_m
                        if (qpos[0] >= ft(0.0) and qpos[0] < lx and
                                qpos[1] >= ft(0.0) and qpos[1] < ly and
                                qpos[2] >= ft(0.0) and qpos[2] < lz):
                            sx = wp.clamp(int(qpos[0] / dx), 0, nx - 1)
                            sy = wp.clamp(int(qpos[1] / dy), 0, ny - 1)
                            sz = wp.clamp(int(qpos[2] / dz), 0, nz - 1)
                            ph_s = phi[sx, sy, sz]
                            weight = wp_sample_weight(use_plic, qpos, sx, sy, sz, ny, nz, dx, dy, dz,
                                                      ph_s, plane_n, plane_a)
                            if weight > ft(0.0):
                                wp_deposit(power_out, units, scale, sx, sy, sz,
                                              wp.exp(-s_m / beer_lambert_ell) * weight * inv_w)
                else:
                    wp_deposit(power_out, units, scale, hit_i, hit_j, hit_k, p_dep)
            else:
                wp_deposit(power_out, units, scale, hit_i, hit_j, hit_k, p_dep)

            if bounce == 0:
                p_first += p_dep
            else:
                p_multi += p_dep

            bounce += 1
            if use_plic != 0:
                deepest = wp.max(deepest, bounce)
                reflected = wp.normalize(d + ft(2.0) * cos_th * n_out)
                rpos = hit_pos + ray_eps * h_min * (n_out + reflected)
                ph_hit = phi[hit_i, hit_j, hit_k]
                if ph_hit < ft(1.0) and _void_box_edge((hit_i*ny+hit_j)*nz+hit_k, plane_n, plane_a) <= wp.float64(0.0):
                    f_hit, g_hit = wp_plane_at(
                        hit_pos, hit_i, hit_j, hit_k, ny, nz, dx, dy, dz, ph_hit, plane_n, plane_a)
                    g_len = wp.length(g_hit)
                    if f_hit < ft(0.0) and g_len > eps_nrm and wp.dot(n_out, g_hit) > ft(0.2) * g_len:
                        # Lift reflected ray onto the exterior (f > 0) side of the cell's
                        # PLIC plane along +g_hit/|g_hit| so grazing/downward reflections
                        # cannot self-intersect the same cell.
                        n_lift = g_hit / g_len
                        rpos = hit_pos + (-f_hit / g_len + ray_eps * h_min) * n_lift + ray_eps * h_min * reflected
                if y_symmetry == 1 and rpos[1] < ft(0.0):
                    rpos = vt(rpos[0], -rpos[1], rpos[2])
                    reflected = vt(reflected[0], -reflected[1], reflected[2])
                pr = wp.max(ft(0.0), p_rem * coverage - p_abs)
                pt = p_rem * (ft(1.0) - coverage)
                # Fold sub-cutoff branches into the larger outgoing bundle.
                # Never deposit a numerical remainder in an empty/tiny cell.
                # Forward passage through an almost transparent trace
                # must not exhaust the reflection budget. Only a branch
                # without a saved reflection can reuse the stack level.
                if pr <= p_cut and pt > p_cut and straight_steps < nx + 2*ny + nz + 8:
                    bounce -= 1
                    straight_steps += 1
                else:
                    straight_steps = int(0)
                if bounce >= max_bounces or pr + pt <= p_cut:
                    # Record unresolved power separately from actual escape.
                    wp.atomic_add(totals, 7, wp.float64(pr + pt))
                    p_rem = ft(0.0)
                    continue
                if pt <= p_cut and pr >= pt:
                    p_rem = pr + pt
                    pos = rpos
                    d = reflected
                else:
                    if pr > p_cut:
                        pending[stack*3, tid] = rpos
                        pending[stack*3+1, tid] = reflected
                        pending[stack*3+2, tid] = vt(pr, ft(bounce), ft(0.0))
                        stack += 1
                        pr = ft(0.0)
                    p_rem = pt + pr
                    if bypass == 1:
                        tx = wp_face_distance(hit_pos[0], d[0], hit_i, dx)
                        ty = wp_face_distance(hit_pos[1], d[1], hit_j, dy)
                        tz = wp_face_distance(hit_pos[2], d[2], hit_k, dz)
                        if y_symmetry == 1 and hit_j == 0 and d[1] < ft(0.0) and ty <= tx and ty <= tz:
                            # Reflect cleanly off the y=0 symmetry plane and exit cell (hit_i, 0, hit_k)
                            # instead of folding back into the exact same cell for a duplicate hit.
                            sym_pos = hit_pos + ty * d
                            sym_pos = vt(sym_pos[0], ft(0.0), sym_pos[2])
                            d = vt(d[0], -d[1], d[2])
                            tx2 = wp_face_distance(sym_pos[0], d[0], hit_i, dx)
                            ty2 = wp_face_distance(sym_pos[1], d[1], hit_j, dy)
                            tz2 = wp_face_distance(sym_pos[2], d[2], hit_k, dz)
                            pos = sym_pos + (wp.min(tx2, wp.min(ty2, tz2)) + ray_eps*h_min)*d
                        else:
                            pos = hit_pos + (wp.min(tx, wp.min(ty, tz)) + ray_eps*h_min)*d
                    else:
                        # Resume in gas beyond the first uninterrupted chord.
                        chord, exit_pos, exit_dir = wp_metal_segment(
                            hit_pos, d, hit_i, hit_j, hit_k, phi, plane_n, plane_a,
                            nx, ny, nz, dx, dy, dz, y_symmetry, beer_lambert_ell, ft(0.0),
                            power_out, units, scale, ft(0.))
                        pos = exit_pos + ray_eps*h_min*exit_dir
                        d = exit_dir
            else:
                p_rem -= p_abs
                d = wp.normalize(d + ft(2.0) * cos_th * n_out)
                pos = hit_pos + (ft(17.0) / ft(20.0)) * h_min * n_out + (ft(7.0) / ft(20.0)) * h_min * d
            if y_symmetry == 1 and pos[1] < ft(0.0):
                pos = vt(pos[0], -pos[1], pos[2])
                d = vt(d[0], -d[1], d[2])
            prev_phi = ft(0.0)

        if use_plic != 0:
            escaped_flag = int(1)
            p_rem += escaped
            bounce = deepest
        if escaped_flag == 0 and p_rem > ft(0.0):
            # Reached max_bounces or min_power_fraction inside cavity: deposit into last metal wall cell
            if has_last_hit == 1:
                wp_deposit(power_out, units, scale, last_hi, last_hj, last_hk, p_rem)
            else:
                ix_r = wp.clamp(int(pos[0] / dx), 0, nx - 1)
                iy_r = wp.clamp(int(pos[1] / dy), 0, ny - 1)
                iz_r = wp.clamp(int(pos[2] / dz), 0, nz - 1)
                wp_deposit(power_out, units, scale, ix_r, iy_r, iz_r, p_rem)
            p_multi += p_rem
            p_rem = ft(0.0)

        first_bounce_out[tid] = p_first
        multi_bounce_out[tid] = p_multi
        escaped_out[tid] = p_rem
        plume_escape_out[tid] = p_plume_esc
        bounces_out[tid] = bounce

    @wp.kernel
    def wp_mg_apply7_kernel(
        p: wp.array(dtype=ft),
        cx: wp.array(dtype=ft),
        cy: wp.array(dtype=ft),
        cz: wp.array(dtype=ft),
        diag: wp.array(dtype=ft),
        out: wp.array(dtype=ft),
        nx: int,
        ny: int,
        nz: int,
    ):
        idx = wp.tid()
        n_total = nx * ny * nz
        if idx >= n_total:
            return
        nyz = ny * nz
        i = idx // nyz
        rem = idx - i * nyz
        j = rem // nz
        k = rem - j * nz

        x0 = (i * ny + j) * nz + k
        x1 = ((i + 1) * ny + j) * nz + k
        y0 = (i * (ny + 1) + j) * nz + k
        y1 = (i * (ny + 1) + j + 1) * nz + k
        z0 = (i * ny + j) * (nz + 1) + k
        z1 = z0 + 1

        v = diag[idx] * p[idx]
        if i > 0:
            v -= cx[x0] * p[idx - nyz]
        if i < nx - 1:
            v -= cx[x1] * p[idx + nyz]
        if j > 0:
            v -= cy[y0] * p[idx - nz]
        if j < ny - 1:
            v -= cy[y1] * p[idx + nz]
        if k > 0:
            v -= cz[z0] * p[idx - 1]
        if k < nz - 1:
            v -= cz[z1] * p[idx + 1]
        out[idx] = v

    @wp.kernel
    def wp_mg_rb_smooth7_kernel(
        x: wp.array(dtype=ft),
        b: wp.array(dtype=ft),
        cx: wp.array(dtype=ft),
        cy: wp.array(dtype=ft),
        cz: wp.array(dtype=ft),
        diag: wp.array(dtype=ft),
        omega: ft,
        color: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        """Red-Black Gauss-Seidel / SOR 7-point smoother (in-place on ``x``)."""
        idx = wp.tid()
        n_total = nx * ny * nz
        if idx >= n_total:
            return
        nyz = ny * nz
        i = idx // nyz
        rem = idx - i * nyz
        j = rem // nz
        k = rem - j * nz
        if ((i + j + k) & 1) != color:
            return

        d_val = diag[idx]
        if d_val <= eps_nrm:
            return

        x0 = (i * ny + j) * nz + k
        x1 = ((i + 1) * ny + j) * nz + k
        y0 = (i * (ny + 1) + j) * nz + k
        y1 = (i * (ny + 1) + j + 1) * nz + k
        z0 = (i * ny + j) * (nz + 1) + k
        z1 = z0 + 1

        rhs = b[idx]
        if i > 0:
            rhs += cx[x0] * x[idx - nyz]
        if i < nx - 1:
            rhs += cx[x1] * x[idx + nyz]
        if j > 0:
            rhs += cy[y0] * x[idx - nz]
        if j < ny - 1:
            rhs += cy[y1] * x[idx + nz]
        if k > 0:
            rhs += cz[z0] * x[idx - 1]
        if k < nz - 1:
            rhs += cz[z1] * x[idx + 1]

        x_gs = rhs / d_val
        x[idx] = x[idx] + omega * (x_gs - x[idx])

    @wp.kernel
    def wp_smooth3d_axis_kernel(
        src: wp.array3d(dtype=ft),
        dst: wp.array3d(dtype=ft),
        axis: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        i, j, k = wp.tid()
        if i >= nx or j >= ny or k >= nz:
            return
        if axis == 0:
            im = wp.max(i - 1, 0)
            ip = wp.min(i + 1, nx - 1)
            dst[i, j, k] = ft(0.25) * (src[im, j, k] + ft(2.0) * src[i, j, k] + src[ip, j, k])
        elif axis == 1:
            jm = wp.max(j - 1, 0)
            jp = wp.min(j + 1, ny - 1)
            dst[i, j, k] = ft(0.25) * (src[i, jm, k] + ft(2.0) * src[i, j, k] + src[i, jp, k])
        else:
            km = wp.max(k - 1, 0)
            kp = wp.min(k + 1, nz - 1)
            dst[i, j, k] = ft(0.25) * (src[i, j, km] + ft(2.0) * src[i, j, k] + src[i, j, kp])

    @wp.kernel
    def wp_outward_normals_kernel(
        phi: wp.array3d(dtype=ft),
        nrm_out: wp.array3d(dtype=vt),
        dx: ft,
        dy: ft,
        dz: ft,
        nx: int,
        ny: int,
        nz: int,
        y_symmetry: int,
    ):
        i, j, k = wp.tid()
        if i >= nx or j >= ny or k >= nz:
            return
        gx = ft(0.0)
        gy = ft(0.0)
        gz = ft(0.0)
        if i > 0 and i < nx - 1:
            gx = (phi[i + 1, j, k] - phi[i - 1, j, k]) / (ft(2.0) * dx)
        if j > 0 and j < ny - 1:
            gy = (phi[i, j + 1, k] - phi[i, j - 1, k]) / (ft(2.0) * dy)
        elif y_symmetry == 1 and j == 0 and ny > 1:
            gy = (phi[i, 1, k] - phi[i, 0, k]) / (ft(2.0) * dy)
        if k > 0 and k < nz - 1:
            gz = (phi[i, j, k + 1] - phi[i, j, k - 1]) / (ft(2.0) * dz)
        mag = wp.sqrt(gx * gx + gy * gy + gz * gz)
        if mag > ft(1.0e-14):
            inv_m = ft(-1.0) / mag
            nrm_out[i, j, k] = vt(gx * inv_m, gy * inv_m, gz * inv_m)
        else:
            nrm_out[i, j, k] = vt(ft(0.0), ft(0.0), ft(1.0))

    @wp.kernel
    def wp_copy_1d_to_3d_kernel(
        src: wp.array(dtype=wp.float64),
        dst: wp.array3d(dtype=ft),
        nx: int,
        ny: int,
        nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        dst[i, j, k] = ft(src[idx])

    @wp.kernel
    def wp_cell3d_to_vol_sum_p1_kernel(
        p_in: wp.array3d(dtype=ft),
        units: wp.array3d(dtype=wp.uint64),
        scale: wp.float64,
        q_vol_out: wp.array(dtype=wp.float64),
        p_red: wp.array(dtype=wp.float64),
        inv_vol: wp.float64,
        nx: int,
        ny: int,
        nz: int,
        n_red: int,
    ):
        tid = wp.tid()
        nc = nx * ny * nz
        acc = wp.float64(0.0)
        idx = tid
        while idx < nc:
            i = idx / (ny * nz)
            rem = idx - i * ny * nz
            j = rem / nz
            k = rem - j * nz
            pv = wp.float64(p_in[i, j, k])
            if scale > wp.float64(0.0):
                pv = wp.float64(units[i, j, k]) / scale
            q_vol_out[idx] = pv * inv_vol
            acc += pv
            idx += n_red
        p_red[tid] = acc

    @wp.kernel
    def wp_ray_reduce_p1_kernel(
        fb: wp.array(dtype=ft),
        mb: wp.array(dtype=ft),
        esc: wp.array(dtype=ft),
        pesc: wp.array(dtype=ft),
        bnc: wp.array(dtype=int),
        pow_arr: wp.array(dtype=ft),
        r_fb: wp.array(dtype=wp.float64),
        r_mb: wp.array(dtype=wp.float64),
        r_esc: wp.array(dtype=wp.float64),
        r_pesc: wp.array(dtype=wp.float64),
        r_wb: wp.array(dtype=wp.float64),
        r_maxb: wp.array(dtype=int),
        n_rays: int,
        n_red: int,
    ):
        tid = wp.tid()
        s_fb = wp.float64(0.0)
        s_mb = wp.float64(0.0)
        s_esc = wp.float64(0.0)
        s_pesc = wp.float64(0.0)
        s_wb = wp.float64(0.0)
        m_b = int(0)
        idx = tid
        while idx < n_rays:
            s_fb += wp.float64(fb[idx])
            s_mb += wp.float64(mb[idx])
            s_esc += wp.float64(esc[idx])
            s_pesc += wp.float64(pesc[idx])
            bi = bnc[idx]
            s_wb += wp.float64(bi) * wp.float64(pow_arr[idx])
            if bi > m_b:
                m_b = bi
            idx += n_red
        r_fb[tid] = s_fb
        r_mb[tid] = s_mb
        r_esc[tid] = s_esc
        r_pesc[tid] = s_pesc
        r_wb[tid] = s_wb
        r_maxb[tid] = m_b

    @wp.kernel
    def wp_ray_cell_reduce_p2_kernel(
        r_abs: wp.array(dtype=wp.float64),
        r_fb: wp.array(dtype=wp.float64),
        r_mb: wp.array(dtype=wp.float64),
        r_esc: wp.array(dtype=wp.float64),
        r_pesc: wp.array(dtype=wp.float64),
        r_wb: wp.array(dtype=wp.float64),
        r_maxb: wp.array(dtype=int),
        out_sc: wp.array(dtype=wp.float64),
        n_red: int,
    ):
        if wp.tid() == 0:
            s_abs = wp.float64(0.0)
            s_fb = wp.float64(0.0)
            s_mb = wp.float64(0.0)
            s_esc = wp.float64(0.0)
            s_pesc = wp.float64(0.0)
            s_wb = wp.float64(0.0)
            m_b = int(0)
            for i in range(n_red):
                s_abs += r_abs[i]
                s_fb += r_fb[i]
                s_mb += r_mb[i]
                s_esc += r_esc[i]
                s_pesc += r_pesc[i]
                s_wb += r_wb[i]
                if r_maxb[i] > m_b:
                    m_b = r_maxb[i]
            out_sc[0] = s_abs
            out_sc[1] = s_fb
            out_sc[2] = s_mb
            out_sc[3] = s_esc
            out_sc[4] = s_wb
            out_sc[5] = wp.float64(m_b)
            out_sc[6] = s_pesc

    bundle = {
        "ft": ft,
        "vt": vt,
        "plic_alpha": wp_plic_alpha_kernel,
        "trace_rays": wp_trace_keyhole_rays_kernel,
        "cache_apertures": wp_cache_apertures,
        "smooth3d_axis": wp_smooth3d_axis_kernel,
        "outward_normals": wp_outward_normals_kernel,
        "copy_1d_to_3d": wp_copy_1d_to_3d_kernel,
        "cell3d_to_vol_sum_p1": wp_cell3d_to_vol_sum_p1_kernel,
        "ray_reduce_p1": wp_ray_reduce_p1_kernel,
        "ray_cell_reduce_p2": wp_ray_cell_reduce_p2_kernel,
        "mg_apply7": wp_mg_apply7_kernel,
        "mg_rb_smooth7": wp_mg_rb_smooth7_kernel,
    }
    _KERNELS[prec] = bundle
    return bundle


# ============================================================================ #
#  Public wrappers (Warp GPU/CPU + CuPy zero-copy + NumPy fallback)
# ============================================================================ #
def plic_alpha_warp_or_cpu(
    normals: Any,
    phi: Any,
    device: str = "cuda",
    precision: str = "fp64",
) -> Any:
    """Compute PLIC plane constants alpha(n, phi) via Warp (FP32/FP64) or CPU."""
    prec = _normalize_precision(precision)
    if WARP_AVAILABLE:
        k = _build_warp_kernels_for_precision(prec)
        dev = _resolve_device(device)
        n_wp = as_warp_array(
            np.asarray(normals).reshape(-1, 3) if not isinstance(normals, wp.array) and not _is_cupy_array(normals) else normals,
            dtype=k["vt"],
            device=dev,
        )
        p_wp = as_warp_array(
            np.asarray(phi).reshape(-1) if not isinstance(phi, wp.array) and not _is_cupy_array(phi) else phi,
            dtype=k["ft"],
            device=dev,
        )
        out_wp = wp.zeros(p_wp.shape[0], dtype=k["ft"], device=dev)
        wp.launch(k["plic_alpha"], dim=p_wp.shape[0],
                  inputs=[n_wp, p_wp, out_wp], device=dev)
        return from_warp_array(out_wp, like=phi)

    from .plic_flux import _alpha_many
    np_dt = np.float32 if prec == "fp32" else np.float64
    nv = np.asarray(normals, dtype=np_dt).reshape(-1, 3)
    ph = np.asarray(phi, dtype=np_dt).reshape(-1)
    out = _alpha_many(nv.astype(np.float64), ph.astype(np.float64), method="fast")
    return out.astype(np_dt)


def mg_apply7_warp_or_cpu(
    p: Any,
    cond: tuple[Any, Any, Any],
    nx: int,
    ny: int,
    nz: int,
    device: str = "cuda",
    precision: str = "fp64",
) -> tuple[Any, Any]:
    """Apply 7-point variable-mobility stencil via Warp (FP32/FP64) or NumPy."""
    prec = _normalize_precision(precision)
    np_dt = np.float32 if prec == "fp32" else np.float64

    if WARP_AVAILABLE:
        k = _build_warp_kernels_for_precision(prec)
        dev = _resolve_device(device)
        cx_np = np.asarray(cond[0], dtype=np_dt) if not _is_cupy_array(cond[0]) else cond[0]
        cy_np = np.asarray(cond[1], dtype=np_dt) if not _is_cupy_array(cond[1]) else cond[1]
        cz_np = np.asarray(cond[2], dtype=np_dt) if not _is_cupy_array(cond[2]) else cond[2]
        diag = (cx_np[:-1] + cx_np[1:]) + (cy_np[:, :-1] + cy_np[:, 1:]) + (cz_np[:, :, :-1] + cz_np[:, :, 1:])

        p_wp = as_warp_array(p.ravel() if hasattr(p, "ravel") else p, dtype=k["ft"], device=dev)
        cx_wp = as_warp_array(cx_np.ravel(), dtype=k["ft"], device=dev)
        cy_wp = as_warp_array(cy_np.ravel(), dtype=k["ft"], device=dev)
        cz_wp = as_warp_array(cz_np.ravel(), dtype=k["ft"], device=dev)
        dg_wp = as_warp_array(diag.ravel(), dtype=k["ft"], device=dev)
        out_wp = wp.zeros(nx * ny * nz, dtype=k["ft"], device=dev)
        wp.launch(
            k["mg_apply7"],
            dim=nx * ny * nz,
            inputs=[p_wp, cx_wp, cy_wp, cz_wp, dg_wp, out_wp, int(nx), int(ny), int(nz)],
            device=dev,
        )
        return from_warp_array(out_wp, like=p, shape=(nx, ny, nz)), diag

    from .mg import apply_operator
    c_cast = tuple(np.asarray(c, dtype=np_dt) for c in cond)
    out, diag = apply_operator(np.asarray(p, dtype=np_dt).reshape(nx, ny, nz), c_cast)
    return out.astype(np_dt), diag.astype(np_dt)


def mg_rb_smooth7_warp_or_cpu(
    x: Any,
    b: Any,
    cond: tuple[Any, Any, Any],
    nx: int,
    ny: int,
    nz: int,
    sweeps: int = 2,
    omega: float = 1.0,
    device: str = "cuda",
    precision: str = "fp64",
) -> Any:
    """Red-Black Gauss-Seidel / SOR 7-point smoother via Warp or NumPy fallback.

    Updates ``x`` in red-then-black order for ``sweeps`` full sweeps so each
    color pass has zero data races on GPU and matches the CPU reference.
    """
    prec = _normalize_precision(precision)
    np_dt = np.float32 if prec == "fp32" else np.float64

    if WARP_AVAILABLE:
        k = _build_warp_kernels_for_precision(prec)
        dev = _resolve_device(device)
        cx_arr = np.asarray(cond[0], dtype=np_dt) if not _is_cupy_array(cond[0]) else cond[0]
        cy_arr = np.asarray(cond[1], dtype=np_dt) if not _is_cupy_array(cond[1]) else cond[1]
        cz_arr = np.asarray(cond[2], dtype=np_dt) if not _is_cupy_array(cond[2]) else cond[2]
        diag = (cx_arr[:-1] + cx_arr[1:]) + (cy_arr[:, :-1] + cy_arr[:, 1:]) + (cz_arr[:, :, :-1] + cz_arr[:, :, 1:])

        x_in = x.copy() if hasattr(x, "copy") and not isinstance(x, wp.array) else x
        x_wp = as_warp_array(x_in.ravel() if hasattr(x_in, "ravel") else x_in, dtype=k["ft"], device=dev)
        b_wp = as_warp_array(b.ravel() if hasattr(b, "ravel") else b, dtype=k["ft"], device=dev)
        cx_wp = as_warp_array(cx_arr.ravel(), dtype=k["ft"], device=dev)
        cy_wp = as_warp_array(cy_arr.ravel(), dtype=k["ft"], device=dev)
        cz_wp = as_warp_array(cz_arr.ravel(), dtype=k["ft"], device=dev)
        dg_wp = as_warp_array(diag.ravel(), dtype=k["ft"], device=dev)

        w_val = k["ft"](omega)
        n_total = int(nx * ny * nz)
        for _ in range(max(0, int(sweeps))):
            for color in (0, 1):
                wp.launch(
                    k["mg_rb_smooth7"],
                    dim=n_total,
                    inputs=[x_wp, b_wp, cx_wp, cy_wp, cz_wp, dg_wp, w_val, color,
                            int(nx), int(ny), int(nz)],
                    device=dev,
                )
        return from_warp_array(x_wp, like=x, shape=(nx, ny, nz))

    # Vectorised NumPy Red-Black Gauss-Seidel / SOR fallback
    cx, cy, cz = (np.asarray(c, dtype=np_dt) for c in cond)
    diag = (cx[:-1] + cx[1:]) + (cy[:, :-1] + cy[:, 1:]) + (cz[:, :, :-1] + cz[:, :, 1:])
    x3 = np.array(x, dtype=np_dt, copy=True).reshape(nx, ny, nz)
    b3 = np.asarray(b, dtype=np_dt).reshape(nx, ny, nz)
    safe_diag = np.where(diag > np_dt(1e-30), diag, np_dt(1.0))
    active = diag > np_dt(1e-30)

    ii, jj, kk = np.indices((nx, ny, nz))
    parity = (ii + jj + kk) & 1
    w = np_dt(omega)

    for _ in range(max(0, int(sweeps))):
        for color in (0, 1):
            rhs = b3.copy()
            rhs[1:, :, :] += cx[1:-1, :, :] * x3[:-1, :, :]
            rhs[:-1, :, :] += cx[1:-1, :, :] * x3[1:, :, :]
            rhs[:, 1:, :] += cy[:, 1:-1, :] * x3[:, :-1, :]
            rhs[:, :-1, :] += cy[:, 1:-1, :] * x3[:, 1:, :]
            rhs[:, :, 1:] += cz[:, :, 1:-1] * x3[:, :, :-1]
            rhs[:, :, :-1] += cz[:, :, 1:-1] * x3[:, :, 1:]
            mask = (parity == color) & active
            x_gs = rhs[mask] / safe_diag[mask]
            x3[mask] = x3[mask] + w * (x_gs - x3[mask])
    return x3


def trace_keyhole_rays_warp_or_cpu(
    phi: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    bx: float,
    by: float,
    params,
    normals: np.ndarray | None = None,
    device: str = "cuda",
    precision: str = "fp64",
    liquid_fraction: np.ndarray | None = None,
    temp: np.ndarray | None = None,
    plume_scale: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Multi-reflection Fresnel keyhole ray-tracing via Warp GPU or CPU fallback."""
    prec = _normalize_precision(precision)
    if not WARP_AVAILABLE:
        from .raytrace_laser import trace_keyhole_rays
        return trace_keyhole_rays(
            phi, dx, dy, dz, bx, by, params, normals=normals,
            liquid_fraction=liquid_fraction, temp=temp,
        )

    from .optical import read_temp_optics_config
    from .raytrace_laser import build_gaussian_rays, compute_outward_normals
    p = np.asarray(phi, dtype=np.float64)
    nx, ny, nz = p.shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    z_eps = 1e-4 if prec == "fp32" else 1e-9
    origins, dirs, powers, p_in = build_gaussian_rays(
        params, float(bx), float(by), lz - z_eps * dz, lx, ly, dx=dx, dy=dy
    )
    if origins.shape[0] == 0:
        return np.zeros((nx, ny, nz), dtype=np.float64), {
            "incident_power_W": 0.0,
            "absorbed_power_W": 0.0,
            "first_bounce_power_W": 0.0,
            "multi_bounce_power_W": 0.0,
            "escaped_power_W": 0.0,
            "energy_balance_error_W": 0.0,
            "effective_absorptivity": 0.0,
            "first_bounce_absorptivity": 0.0,
            "mean_bounces": 0.0,
            "max_bounces_observed": 0,
            "n_rays": 0,
        }

    k = _build_warp_kernels_for_precision(prec)
    dev = _resolve_device(device)
    ft = k["ft"]
    vt = k["vt"]
    np_dt = np.float32 if prec == "fp32" else np.float64
    n_rays = int(origins.shape[0])

    # Cached device scratch buffers to avoid per-step cudaMalloc & CPU normal computation
    if not hasattr(trace_keyhole_rays_warp_or_cpu, "_grid_cache"):
        trace_keyhole_rays_warp_or_cpu._grid_cache = {}
        trace_keyhole_rays_warp_or_cpu._ray_cache = {}
    gkey = (nx, ny, nz, prec, dev)
    gbuf = trace_keyhole_rays_warp_or_cpu._grid_cache.get(gkey)
    if gbuf is None:
        gbuf = {
            "phi": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "fl": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "temp": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "sm_a": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "sm_b": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "nrm": wp.zeros((nx, ny, nz), dtype=vt, device=dev),
            "p_out": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
        }
        trace_keyhole_rays_warp_or_cpu._grid_cache[gkey] = gbuf

    phi_wp = gbuf["phi"]
    wp.copy(phi_wp, wp.from_numpy(np.ascontiguousarray(p, dtype=np_dt), dtype=ft, device="cpu"))

    use_phase_k = (liquid_fraction is not None and
                   getattr(params, "k_extinct_solid", None) is not None)
    fl_wp = gbuf["fl"]
    if use_phase_k:
        fl_arr = np.ascontiguousarray(np.asarray(liquid_fraction, dtype=np_dt))
        wp.copy(fl_wp, wp.from_numpy(fl_arr, dtype=ft, device="cpu"))
    k_solid_value = float(params.k_extinct_solid) if use_phase_k else float(params.k_extinct)

    nrm_wp = gbuf["nrm"]
    if normals is None:
        # [D15] optional number of 3-axis [1,2,1]/4 smoothing passes; default 2
        # keeps legacy CPU-path behaviour. Ping-pong sm_a/sm_b; phi_wp is never
        # used as a write target. 0 passes => normals from the raw phi field.
        _ray_smooth = max(0, int(os.environ.get("LPBF_RAY_SMOOTH_PASSES", "2")))
        _src = phi_wp
        _dst = gbuf["sm_a"]
        _alt = gbuf["sm_b"]
        for _ in range(_ray_smooth):
            for _ax in range(3):
                wp.launch(k["smooth3d_axis"], dim=(nx, ny, nz),
                          inputs=[_src, _dst, _ax, nx, ny, nz], device=dev)
                _src = _dst
                _dst, _alt = _alt, _dst
        y_sym_flag = 1 if getattr(params, "y_symmetry", False) else 0
        wp.launch(k["outward_normals"], dim=(nx, ny, nz),
                  inputs=[_src, nrm_wp, ft(dx), ft(dy), ft(dz), nx, ny, nz, int(y_sym_flag)], device=dev)
    else:
        wp.copy(nrm_wp, wp.from_numpy(np.ascontiguousarray(normals, dtype=np_dt), dtype=vt, device="cpu"))

    p_out_wp = gbuf["p_out"]
    p_out_wp.zero_()

    rkey = (n_rays, prec, dev)
    rbuf = trace_keyhole_rays_warp_or_cpu._ray_cache.get(rkey)
    if rbuf is None:
        rbuf = {
            "orig": wp.zeros(n_rays, dtype=vt, device=dev),
            "dirs": wp.zeros(n_rays, dtype=vt, device=dev),
            "pow": wp.zeros(n_rays, dtype=ft, device=dev),
            "fb": wp.zeros(n_rays, dtype=ft, device=dev),
            "mb": wp.zeros(n_rays, dtype=ft, device=dev),
            "esc": wp.zeros(n_rays, dtype=ft, device=dev),
            "pesc": wp.zeros(n_rays, dtype=ft, device=dev),
            "bnc": wp.zeros(n_rays, dtype=int, device=dev),
        }
        trace_keyhole_rays_warp_or_cpu._ray_cache[rkey] = rbuf

    orig_wp = rbuf["orig"]
    dirs_wp = rbuf["dirs"]
    pow_wp = rbuf["pow"]
    fb_wp = rbuf["fb"]
    mb_wp = rbuf["mb"]
    esc_wp = rbuf["esc"]
    pesc_wp = rbuf["pesc"]
    bnc_wp = rbuf["bnc"]
    wp.copy(orig_wp, wp.from_numpy(np.ascontiguousarray(origins, dtype=np_dt), dtype=vt, device="cpu"))
    wp.copy(dirs_wp, wp.from_numpy(np.ascontiguousarray(dirs, dtype=np_dt), dtype=vt, device="cpu"))
    wp.copy(pow_wp, wp.from_numpy(np.ascontiguousarray(powers, dtype=np_dt), dtype=ft, device="cpu"))

    t_opt = read_temp_optics_config()
    if "temp" not in gbuf:
        gbuf["temp"] = wp.zeros((nx, ny, nz), dtype=ft, device=dev)
    temp_wp = gbuf["temp"]
    use_temp_opt = 1 if (t_opt["enabled"] and temp is not None) else 0
    plume_atten = float(t_opt["plume_atten"]) * max(0.0, float(plume_scale)) if temp is not None else 0.0
    if (use_temp_opt == 1 or plume_atten > 0.0) and temp is not None:
        t_arr = np.ascontiguousarray(np.asarray(temp, dtype=np_dt))
        wp.copy(temp_wp, wp.from_numpy(t_arr, dtype=ft, device="cpu"))

    wp.launch(
        k["trace_rays"],
        dim=n_rays,
        inputs=[
            orig_wp, dirs_wp, pow_wp, phi_wp, fl_wp, nrm_wp, p_out_wp,
            fb_wp, mb_wp, esc_wp, pesc_wp, bnc_wp,
            ft(dx), ft(dy), ft(dz), int(nx), int(ny), int(nz),
            ft(params.iso_phi), ft(params.n_refract), ft(params.k_extinct),
            ft(k_solid_value),
            int(params.max_bounces), ft(params.min_power_fraction),
            ft(getattr(params, "beer_lambert_ell_m", 0.0)),
            ft(float(getattr(params, "wavelength_nm", 1064.0))*1.e-9),
            ft(0.0), None,
            int(1 if getattr(params, "y_symmetry", False) else 0),
            temp_wp, int(use_temp_opt),
            ft(t_opt["t_solid"]), ft(t_opt["t_hot"]),
            ft(t_opt["n_solid"]), ft(t_opt["n_hot"]),
            ft(t_opt["k_solid"]), ft(t_opt["k_hot"]),
            None, 0, wp.float64(0.), wp.float64(0.),
            ft(plume_atten), ft(t_opt["plume_t_min"]),
            0, None, None, None, None, None, wp.float64(0.0),
            None, None, None, None, 0, 0,
        ],
        device=dev,
    )

    power_cell = p_out_wp.numpy().astype(np.float64)
    p_first = float(fb_wp.numpy().astype(np.float64).sum())
    p_multi = float(mb_wp.numpy().astype(np.float64).sum())
    p_esc = float(esc_wp.numpy().astype(np.float64).sum())
    p_pesc = float(pesc_wp.numpy().astype(np.float64).sum())
    bounces = bnc_wp.numpy()
    p_abs = float(power_cell.sum())
    mean_bounces = float((bounces * powers).sum() / max(p_in, 1e-30))

    info = {
        "incident_power_W": float(p_in),
        "absorbed_power_W": p_abs,
        "first_bounce_power_W": p_first,
        "multi_bounce_power_W": p_multi,
        "escaped_power_W": p_esc,
        "plume_escape_power_W": p_pesc,
        "energy_balance_error_W": abs(p_in - (p_abs + p_esc)),
        "effective_absorptivity": p_abs / max(p_in, 1e-30),
        "first_bounce_absorptivity": p_first / max(p_in, 1e-30),
        "multi_bounce_absorptivity": p_multi / max(p_in, 1e-30),
        "apparent_absorptivity": (p_abs + p_pesc) / max(p_in, 1e-30),
        "mean_bounces": mean_bounces,
        "max_bounces_observed": int(bounces.max()) if bounces.size else 0,
        "n_rays": n_rays,
    }
    return power_cell, info


def trace_keyhole_rays_device(
    phi_1d_w: Any,
    fl_1d_w: Any,
    q_vol_1d_out_w: Any,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    bx: float,
    by: float,
    params,
    device: str = "cuda",
    precision: str = "fp64",
    temp_1d_w: Any = None,
    plume_scale: float = 1.0,
    void_planes=None,
) -> dict:
    """Device-resident keyhole ray-tracing reading VRAM phi/fl and writing q_vol [W/m^3].

    Transfers the beam bundle and eight scalar reductions. Large PLIC
    batches also read one live-ray count after each compacting pass.
    For split rays the bounce count is the deepest interaction per input ray.
    """
    from .void_mode import void_baseline, void_mode
    from .optical import read_temp_optics_config
    from .raytrace_laser import build_gaussian_rays

    prec = _normalize_precision(precision)
    single = void_mode()
    use_plic = single and not void_baseline()
    if single and not use_plic and getattr(params, "drude", None) is not None:
        raise ValueError("2280832 uses temperature-dependent Fresnel optics. A Drude card requires PLIC.")
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    z_eps = 1e-4 if prec == "fp32" else 1e-9
    origins, dirs, powers, p_in = build_gaussian_rays(
        params, float(bx), float(by), lz - z_eps * dz, lx, ly, dx=dx, dy=dy,
        group_cells=single,
    )
    if origins.shape[0] == 0:
        q_vol_1d_out_w.zero_()
        return {
            "incident_power_W": 0.0,
            "absorbed_power_W": 0.0,
            "first_bounce_power_W": 0.0,
            "multi_bounce_power_W": 0.0,
            "escaped_power_W": 0.0,
            "energy_balance_error_W": 0.0,
            "effective_absorptivity": 0.0,
            "first_bounce_absorptivity": 0.0,
            "mean_bounces": 0.0,
            "max_bounces_observed": 0,
            "n_rays": 0,
            **({"plume_scale": 0.0, "plume_escape_power_W": 0.0, "cutoff_power_W": 0.0,
                "apparent_absorptivity": 0.0, "multi_bounce_absorptivity": 0.0} if single else {}),
        }

    patch_xy = 0.0
    if use_plic:
        if os.environ.get("LPBF_CELL_ALIGNED_RAYS", "1") != "0":
            patch_xy = dx*dy/max(1, int(os.environ.get("LPBF_RAY_SUBCELL", "2")))**2
        else:
            rx = params.r0_m
            ry = params.ry_m if params.ry_m is not None else rx
            span_x = params.cutoff_radius_factor*rx
            span_y = params.cutoff_radius_factor*ry
            patch_xy = ((min(lx, bx+span_x)-max(0., bx-span_x)) *
                        (min(ly, by+span_y)-max(0., by-span_y)) / max(2, params.rays_per_axis)**2)

    k = _build_warp_kernels_for_precision(prec)
    dev = _resolve_device(device)
    ft = k["ft"]
    vt = k["vt"]
    np_dt = np.float32 if prec == "fp32" else np.float64
    n_rays = int(origins.shape[0])
    nc = int(nx * ny * nz)

    if not hasattr(trace_keyhole_rays_warp_or_cpu, "_grid_cache"):
        trace_keyhole_rays_warp_or_cpu._grid_cache = {}
        trace_keyhole_rays_warp_or_cpu._ray_cache = {}
    gkey = (nx, ny, nz, prec, dev)
    gbuf = trace_keyhole_rays_warp_or_cpu._grid_cache.get(gkey)
    if gbuf is None:
        gbuf = {
            "phi": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "fl": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "temp": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "sm_a": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "sm_b": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
            "nrm": wp.zeros((nx, ny, nz), dtype=vt, device=dev),
            "p_out": wp.zeros((nx, ny, nz), dtype=ft, device=dev),
        }
        trace_keyhole_rays_warp_or_cpu._grid_cache[gkey] = gbuf

    n_red = 256
    if "r_abs" not in gbuf:
        gbuf["r_abs"] = wp.zeros(n_red, dtype=wp.float64, device=dev)
        gbuf["r_fb"] = wp.zeros(n_red, dtype=wp.float64, device=dev)
        gbuf["r_mb"] = wp.zeros(n_red, dtype=wp.float64, device=dev)
        gbuf["r_esc"] = wp.zeros(n_red, dtype=wp.float64, device=dev)
        gbuf["r_pesc"] = wp.zeros(n_red, dtype=wp.float64, device=dev)
        gbuf["r_wb"] = wp.zeros(n_red, dtype=wp.float64, device=dev)
        gbuf["r_maxb"] = wp.zeros(n_red, dtype=int, device=dev)
        gbuf["sc"] = wp.zeros(8, dtype=wp.float64, device=dev)

    phi_wp = gbuf["phi"]
    fl_wp = gbuf["fl"]
    wp.launch(k["copy_1d_to_3d"], dim=nc, inputs=[phi_1d_w, phi_wp, int(nx), int(ny), int(nz)], device=dev)
    use_phase_k = (fl_1d_w is not None and getattr(params, "k_extinct_solid", None) is not None)
    if use_phase_k:
        wp.launch(k["copy_1d_to_3d"], dim=nc, inputs=[fl_1d_w, fl_wp, int(nx), int(ny), int(nz)], device=dev)
    k_solid_value = float(params.k_extinct_solid) if use_phase_k else float(params.k_extinct)

    nrm_wp = gbuf["nrm"]
    plane_n, plane_a = None, None
    apertures = None
    if use_plic:
        lam = float(getattr(params, "wavelength_nm", 1064.0))
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("Invalid optical wavelength")
        from .vof_warp import void_plic_planes
        if void_planes is None:
            void_planes = void_plic_planes(phi_1d_w, nx, ny, nz, dx, dy, dz,
                                           getattr(params, "y_symmetry", False))
        plane_n, plane_a = void_planes
        if "apertures" not in gbuf:
            gbuf["apertures"] = wp.empty(2*nc, dtype=vt, device=dev)
        apertures = gbuf["apertures"]
        wp.launch(k["cache_apertures"], dim=nc,
                  inputs=[phi_1d_w, plane_n, plane_a, apertures], device=dev)
    else:
        _ray_smooth = max(0, int(os.environ.get("LPBF_RAY_SMOOTH_PASSES", "2")))
        _src = phi_wp
        _dst = gbuf["sm_a"]
        _alt = gbuf["sm_b"]
        for _ in range(_ray_smooth):
            for _ax in range(3):
                wp.launch(k["smooth3d_axis"], dim=(nx, ny, nz),
                          inputs=[_src, _dst, _ax, int(nx), int(ny), int(nz)], device=dev)
                _src = _dst
                _dst, _alt = _alt, _dst
        y_sym_flag = 1 if getattr(params, "y_symmetry", False) else 0
        wp.launch(k["outward_normals"], dim=(nx, ny, nz),
                  inputs=[_src, nrm_wp, ft(dx), ft(dy), ft(dz), int(nx), int(ny), int(nz), int(y_sym_flag)], device=dev)

    p_out_wp = gbuf["p_out"]
    p_out_wp.zero_()

    # One grow-only allocation per resident device and precision. Both
    # launches and reductions use n_rays, never the capacity of the buffer.
    rkey = ("void", prec, dev) if single else (n_rays, prec, dev)
    rbuf = trace_keyhole_rays_warp_or_cpu._ray_cache.get(rkey)
    if rbuf is None or rbuf["pow"].size < n_rays:
        block = _RAY_CAPACITY_BLOCK if single and n_rays >= _RAY_CAPACITY_BLOCK else 1
        capacity = ((n_rays + block - 1) // block) * block
        rbuf = {
            "orig": wp.empty(capacity, dtype=vt, device=dev),
            "dirs": wp.empty(capacity, dtype=vt, device=dev),
            "pow": wp.empty(capacity, dtype=ft, device=dev),
            "fb": wp.empty(capacity, dtype=ft, device=dev),
            "mb": wp.empty(capacity, dtype=ft, device=dev),
            "esc": wp.empty(capacity, dtype=ft, device=dev),
            "pesc": wp.empty(capacity, dtype=ft, device=dev),
            "bnc": wp.empty(capacity, dtype=int, device=dev),
        }
        trace_keyhole_rays_warp_or_cpu._ray_cache[rkey] = rbuf

    wp.copy(rbuf["orig"], wp.from_numpy(np.ascontiguousarray(origins, dtype=np_dt), dtype=vt, device="cpu"), count=n_rays)
    if single and dirs.strides[0] == 0:
        # Grouped Gaussian beams share one direction. Avoid a host copy
        # of three identical components per ray.
        rbuf["dirs"].fill_(vt(*map(float, dirs[0])))
    else:
        wp.copy(rbuf["dirs"], wp.from_numpy(np.ascontiguousarray(dirs, dtype=np_dt), dtype=vt, device="cpu"), count=n_rays)
    wp.copy(rbuf["pow"], wp.from_numpy(np.ascontiguousarray(powers, dtype=np_dt), dtype=ft, device="cpu"), count=n_rays)

    t_opt = read_temp_optics_config()
    if "temp" not in gbuf:
        gbuf["temp"] = wp.zeros((nx, ny, nz), dtype=ft, device=dev)
    temp_wp = gbuf["temp"]
    use_temp_opt = 1 if (t_opt["enabled"] and temp_1d_w is not None) else 0
    n_value, k_value = params.n_refract, params.k_extinct
    table, nodes, plasma, collision = None, 0, 0., 0.
    drude = getattr(params, "drude", None) if use_plic else None
    if drude is not None:
        from .drude import device_table
        nodes = len(drude.resistivity_table_K_ohm_m)
        use_temp_opt = 0
        if nodes:
            if temp_1d_w is None:
                raise ValueError("Drude resistivity table requires a temperature field")
            table = device_table(drude, dev)
            plasma, collision = drude.coefficients(lam)
            use_temp_opt = 2
        else:
            n_value, k_value = drude.nk(lam)
            k_solid_value = k_value
    plume_atten = float(t_opt["plume_atten"]) * max(0.0, float(plume_scale)) if temp_1d_w is not None else 0.0
    if (use_temp_opt != 0 or plume_atten > 0.0) and temp_1d_w is not None:
        wp.launch(k["copy_1d_to_3d"], dim=nc, inputs=[temp_1d_w, temp_wp, int(nx), int(ny), int(nz)], device=dev)

    gbuf["sc"].zero_()
    pending = None
    units = None
    scale = wp.float64(0.0)
    if use_plic:
        # At most one incident bundle in any cell. Leave >3 overflow
        # bits and round each deposit to within half of P_in / 2**60.
        scale = wp.float64((1 << 60) / p_in)
        if "units" not in gbuf:
            gbuf["units"] = wp.empty((nx, ny, nz), dtype=wp.uint64, device=dev)
        units = gbuf["units"]
        units.zero_()
        # Level-major for coalesced reads. The last three rows hold
        # the current path separately from the deferred reflections.
        depth = 3 * (int(params.max_bounces) + 1)
        if "pending" not in rbuf or rbuf["pending"].shape[0] < depth:
            rbuf["pending"] = wp.empty((depth, rbuf["pow"].size), dtype=vt, device=dev)
        pending = rbuf["pending"]

    trace_inputs = [
        rbuf["orig"], rbuf["dirs"], rbuf["pow"], phi_wp, fl_wp, nrm_wp, p_out_wp,
        rbuf["fb"], rbuf["mb"], rbuf["esc"], rbuf["pesc"], rbuf["bnc"],
        ft(dx), ft(dy), ft(dz), int(nx), int(ny), int(nz),
        ft(params.iso_phi), ft(n_value), ft(k_value),
        ft(k_solid_value),
        int(params.max_bounces), ft(params.min_power_fraction),
        ft(getattr(params, "beer_lambert_ell_m", 0.0)),
        ft(float(getattr(params, "wavelength_nm", 1064.0))*1.e-9),
        ft(patch_xy), apertures,
        int(1 if getattr(params, "y_symmetry", False) else 0),
        temp_wp, int(use_temp_opt),
        ft(t_opt["t_solid"]), ft(t_opt["t_hot"]),
        ft(t_opt["n_solid"]), ft(t_opt["n_hot"]),
        ft(t_opt["k_solid"]), ft(t_opt["k_hot"]),
        table, nodes, wp.float64(plasma), wp.float64(collision),
        ft(plume_atten), ft(t_opt["plume_t_min"]),
        int(use_plic), plane_n, plane_a, pending, gbuf["sc"], units, scale,
    ]
    wave = use_plic and n_rays >= _COMPACT_MIN_RAYS
    if wave and "queue" not in rbuf:
        rbuf["queue"] = (wp.empty(rbuf["pow"].size, dtype=int, device=dev),
                         wp.empty(rbuf["pow"].size, dtype=int, device=dev),
                         wp.empty(1, dtype=int, device=dev),
                         wp.empty(rbuf["pow"].size, dtype=int, device=dev))
    ids, nxt, count, straight = rbuf["queue"] if wave else (None, None, None, None)
    live = n_rays
    for turn in range(_COMPACT_PASSES + 1):
        compact = int(wave and live >= _COMPACT_MIN_LIVE and turn < _COMPACT_PASSES)
        if compact:
            count.zero_()
        wp.launch(k["trace_rays"], dim=live,
                  inputs=trace_inputs + [ids, nxt, count, straight, int(turn > 0), compact], device=dev)
        if not compact:
            break
        live = int(count.numpy()[0])
        if live == 0:
            break
        ids, nxt = nxt, ids

    inv_vol = 1.0 / float(dx * dy * dz)
    wp.launch(
        k["cell3d_to_vol_sum_p1"],
        dim=n_red,
        inputs=[p_out_wp, units, scale, q_vol_1d_out_w, gbuf["r_abs"], wp.float64(inv_vol), int(nx), int(ny), int(nz), n_red],
        device=dev,
    )
    wp.launch(
        k["ray_reduce_p1"],
        dim=n_red,
        inputs=[
            rbuf["fb"], rbuf["mb"], rbuf["esc"], rbuf["pesc"], rbuf["bnc"], rbuf["pow"],
            gbuf["r_fb"], gbuf["r_mb"], gbuf["r_esc"], gbuf["r_pesc"], gbuf["r_wb"], gbuf["r_maxb"],
            n_rays, n_red,
        ],
        device=dev,
    )
    wp.launch(
        k["ray_cell_reduce_p2"],
        dim=1,
        inputs=[
            gbuf["r_abs"], gbuf["r_fb"], gbuf["r_mb"], gbuf["r_esc"], gbuf["r_pesc"], gbuf["r_wb"], gbuf["r_maxb"],
            gbuf["sc"], n_red,
        ],
        device=dev,
    )
    sc = gbuf["sc"].numpy()
    p_abs = float(sc[0])
    p_first = float(sc[1])
    p_multi = float(sc[2])
    p_esc = float(sc[3])
    mean_bounces = float(sc[4]) / max(p_in, 1e-30)
    max_bounces = int(round(float(sc[5])))
    p_pesc = float(sc[6])
    cutoff = float(sc[7])
    return {
        "incident_power_W": float(p_in),
        "absorbed_power_W": p_abs,
        "first_bounce_power_W": p_first,
        "multi_bounce_power_W": p_multi,
        "escaped_power_W": p_esc,
        "plume_escape_power_W": p_pesc,
        **({"cutoff_power_W": cutoff, "plume_scale": 0.0} if single else {}),
        **({"drude_nodes": nodes} if drude is not None else {}),
        "energy_balance_error_W": abs(p_in - (p_abs + p_esc + cutoff)),
        "effective_absorptivity": p_abs / max(p_in, 1e-30),
        "first_bounce_absorptivity": p_first / max(p_in, 1e-30),
        "multi_bounce_absorptivity": p_multi / max(p_in, 1e-30),
        "apparent_absorptivity": (p_abs + p_pesc) / max(p_in, 1e-30),
        "mean_bounces": mean_bounces,
        "max_bounces_observed": max_bounces,
        "n_rays": n_rays,
    }


@dataclass
class WarpFieldState:
    """Resident GPU field container avoiding per-step host-device transfers."""

    phi: Any
    temperature: Any
    enthalpy: Any
    pressure: Any
    precision: str = "fp64"
    device: str = "cuda"

    @classmethod
    def from_numpy(cls, phi: np.ndarray, temperature: np.ndarray,
                   enthalpy: np.ndarray, pressure: np.ndarray,
                   precision: str = "fp64", device: str = "cuda") -> "WarpFieldState":
        prec = _normalize_precision(precision)
        if WARP_AVAILABLE:
            ft = _build_warp_kernels_for_precision(prec)["ft"]
            dev = _resolve_device(device)
            return cls(
                phi=as_warp_array(phi, dtype=ft, device=dev),
                temperature=as_warp_array(temperature, dtype=ft, device=dev),
                enthalpy=as_warp_array(enthalpy, dtype=ft, device=dev),
                pressure=as_warp_array(pressure, dtype=ft, device=dev),
                precision=prec,
                device=dev,
            )
        np_dt = np.float32 if prec == "fp32" else np.float64
        return cls(
            phi=np.array(phi, dtype=np_dt, copy=True),
            temperature=np.array(temperature, dtype=np_dt, copy=True),
            enthalpy=np.array(enthalpy, dtype=np_dt, copy=True),
            pressure=np.array(pressure, dtype=np_dt, copy=True),
            precision=prec,
            device="cpu",
        )

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            from_warp_array(self.phi),
            from_warp_array(self.temperature),
            from_warp_array(self.enthalpy),
            from_warp_array(self.pressure),
        )
