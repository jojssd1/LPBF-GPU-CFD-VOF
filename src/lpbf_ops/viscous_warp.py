# -*- coding: utf-8 -*-
"""Matrix-free Warp FP64 implicit viscous predictor (Jacobi-PCG on MAC faces).

Mirrors ``viscous.viscous_predict`` and ``viscous.mac_viscous_matrix`` term for
term (variable rho, variable mu, Darcy drag, free_top, symmetry, body_force,
top_shear) without assembling any SciPy sparse matrix on CPU.
"""

from __future__ import annotations

import os
import numpy as np

from .viscous import component_lattice, uniform_geometry

try:
    import warp as wp
    wp.init()
    WARP_AVAILABLE = True
    _DEV = "cuda" if wp.is_cuda_available() else "cpu"
except Exception:  # pragma: no cover
    wp = None
    WARP_AVAILABLE = False
    _DEV = "cpu"


if WARP_AVAILABLE:
    @wp.kernel
    def _visc_face_avg_kernel(cell_field: wp.array(dtype=wp.float64),
                              face_int: wp.array(dtype=wp.float64),
                              axis: int, nx: int, ny: int, nz: int,
                              dnx: int, dny: int, dnz: int):
        """Interior face arithmetic mean of a cell field along ``axis``."""
        idx = wp.tid()
        n = dnx * dny * dnz
        if idx >= n:
            return
        i = idx / (dny * dnz)
        rem = idx - i * dny * dnz
        j = rem / dnz
        k = rem - j * dnz
        if axis == 0:
            c0 = (i * ny + j) * nz + k
            c1 = ((i + 1) * ny + j) * nz + k
        elif axis == 1:
            c0 = (i * ny + j) * nz + k
            c1 = (i * ny + (j + 1)) * nz + k
        else:
            c0 = (i * ny + j) * nz + k
            c1 = (i * ny + j) * nz + (k + 1)
        face_int[idx] = wp.float64(0.5) * (cell_field[c0] + cell_field[c1])

    @wp.func
    def _shear_link(a: wp.float64, b: wp.float64) -> wp.float64:
        # A zero-viscosity void DOF must contribute neither a spring nor
        # a diagonal penalty. Keep the existing rule for two viscous faces.
        if a <= wp.float64(0.0) or b <= wp.float64(0.0):
            return wp.float64(0.0)
        return wp.float64(0.5) * (a + b)

    @wp.kernel
    def _visc_diag_rhs_kernel(rho_int: wp.array(dtype=wp.float64),
                              mu_int: wp.array(dtype=wp.float64),
                              drag_int: wp.array(dtype=wp.float64),
                              u_prev: wp.array(dtype=wp.float64),
                              diag_out: wp.array(dtype=wp.float64),
                              inv_diag_out: wp.array(dtype=wp.float64),
                              rhs_out: wp.array(dtype=wp.float64),
                              axis: int, dnx: int, dny: int, dnz: int,
                              vol_over_dt: wp.float64, vol: wp.float64,
                              vhx: wp.float64, vhy: wp.float64, vhz: wp.float64,
                              free_top: int, sym_axis: int, sym_side: int,
                              has_drag: int):
        """Assemble diagonal, Jacobi inverse diagonal, and base RHS on GPU."""
        idx = wp.tid()
        n = dnx * dny * dnz
        if idx >= n:
            return
        i = idx / (dny * dnz)
        rem = idx - i * dny * dnz
        j = rem / dnz
        k = rem - j * dnz

        mc = mu_int[idx]
        d = rho_int[idx] * vol_over_dt
        if has_drag == 1:
            d += drag_int[idx] * vol

        # Interior couplings along x (j_dir=0)
        sx = dny * dnz
        if i > 0:
            d += vhx * _shear_link(mc, mu_int[idx - sx])
        if i < dnx - 1:
            d += vhx * _shear_link(mc, mu_int[idx + sx])

        # Interior couplings along y (j_dir=1)
        sy = dnz
        if j > 0:
            d += vhy * _shear_link(mc, mu_int[idx - sy])
        if j < dny - 1:
            d += vhy * _shear_link(mc, mu_int[idx + sy])

        # Interior couplings along z (j_dir=2)
        if k > 0:
            d += vhz * _shear_link(mc, mu_int[idx - 1])
        if k < dnz - 1:
            d += vhz * _shear_link(mc, mu_int[idx + 1])

        # Boundary Dirichlet / symmetry / free-top terms (matches mac_viscous_matrix)
        # x boundaries (dir 0)
        wx = wp.float64(1.0)
        if axis != 0:
            wx = wp.float64(2.0)
        if i == 0:
            if not (axis != 0 and sym_axis == 0 and sym_side < 0):
                d += vhx * mc * wx
        if i == dnx - 1:
            if not (axis != 0 and sym_axis == 0 and sym_side > 0):
                d += vhx * mc * wx

        # y boundaries (dir 1)
        wy = wp.float64(1.0)
        if axis != 1:
            wy = wp.float64(2.0)
        if j == 0:
            if not (axis != 1 and sym_axis == 1 and sym_side < 0):
                d += vhy * mc * wy
        if j == dny - 1:
            if not (axis != 1 and sym_axis == 1 and sym_side > 0):
                d += vhy * mc * wy

        # z boundaries (dir 2)
        wz = wp.float64(1.0)
        if axis != 2:
            wz = wp.float64(2.0)
        if k == 0:
            if not (axis != 2 and sym_axis == 2 and sym_side < 0):
                d += vhz * mc * wz
        if k == dnz - 1:
            skip_hi = int(0)
            if axis != 2 and sym_axis == 2 and sym_side > 0:
                skip_hi = int(1)
            if free_top == 1 and axis != 2:
                skip_hi = int(1)
            if skip_hi == 0:
                d += vhz * mc * wz

        diag_out[idx] = d
        if d > wp.float64(0.0):
            inv_diag_out[idx] = wp.float64(1.0) / d
        else:
            inv_diag_out[idx] = wp.float64(1.0)
        rhs_out[idx] = (rho_int[idx] * vol_over_dt) * u_prev[idx]

    @wp.kernel
    def _visc_matvec_kernel(p: wp.array(dtype=wp.float64),
                            mu_int: wp.array(dtype=wp.float64),
                            diag: wp.array(dtype=wp.float64),
                            Ap: wp.array(dtype=wp.float64),
                            dnx: int, dny: int, dnz: int,
                            vhx: wp.float64, vhy: wp.float64, vhz: wp.float64):
        """Matrix-free 7-point SPD viscous operator (A p)."""
        idx = wp.tid()
        n = dnx * dny * dnz
        if idx >= n:
            return
        i = idx / (dny * dnz)
        rem = idx - i * dny * dnz
        j = rem / dnz
        k = rem - j * dnz

        mc = mu_int[idx]
        acc = diag[idx] * p[idx]
        sx = dny * dnz
        sy = dnz
        if i > 0:
            acc -= vhx * _shear_link(mc, mu_int[idx - sx]) * p[idx - sx]
        if i < dnx - 1:
            acc -= vhx * _shear_link(mc, mu_int[idx + sx]) * p[idx + sx]
        if j > 0:
            acc -= vhy * _shear_link(mc, mu_int[idx - sy]) * p[idx - sy]
        if j < dny - 1:
            acc -= vhy * _shear_link(mc, mu_int[idx + sy]) * p[idx + sy]
        if k > 0:
            acc -= vhz * _shear_link(mc, mu_int[idx - 1]) * p[idx - 1]
        if k < dnz - 1:
            acc -= vhz * _shear_link(mc, mu_int[idx + 1]) * p[idx + 1]
        Ap[idx] = acc

    _VISC_RED_THREADS = 1024

    @wp.kernel
    def _pcg_init_r_z_p_kernel(rhs: wp.array(dtype=wp.float64),
                               Ax: wp.array(dtype=wp.float64),
                               inv_diag: wp.array(dtype=wp.float64),
                               r: wp.array(dtype=wp.float64),
                               z: wp.array(dtype=wp.float64),
                               p: wp.array(dtype=wp.float64),
                               n: int):
        """Initialize r = rhs - Ax, z = inv_diag * r, p = z (zero atomics)."""
        i = wp.tid()
        if i >= n:
            return
        ri = rhs[i] - Ax[i]
        zi = inv_diag[i] * ri
        r[i] = ri
        z[i] = zi
        p[i] = zi

    @wp.kernel
    def _pcg_init_red_p1_kernel(rhs: wp.array(dtype=wp.float64),
                                r: wp.array(dtype=wp.float64),
                                z: wp.array(dtype=wp.float64),
                                p0: wp.array(dtype=wp.float64),
                                p1: wp.array(dtype=wp.float64),
                                p2: wp.array(dtype=wp.float64),
                                n: int, n_red: int):
        tid = wp.tid()
        s0 = wp.float64(0.0)
        s1 = wp.float64(0.0)
        s2 = wp.float64(0.0)
        idx = tid
        while idx < n:
            bi = rhs[idx]
            ri = r[idx]
            zi = z[idx]
            s0 += bi * bi
            s1 += ri * ri
            s2 += ri * zi
            idx += n_red
        p0[tid] = s0
        p1[tid] = s1
        p2[tid] = s2

    @wp.kernel
    def _pcg_init_red_p2_kernel(p0: wp.array(dtype=wp.float64),
                                p1: wp.array(dtype=wp.float64),
                                p2: wp.array(dtype=wp.float64),
                                scalars: wp.array(dtype=wp.float64),
                                n_red: int):
        if wp.tid() == 0:
            s0 = wp.float64(0.0)
            s1 = wp.float64(0.0)
            s2 = wp.float64(0.0)
            for i in range(n_red):
                s0 += p0[i]
                s1 += p1[i]
                s2 += p2[i]
            scalars[0] = s0
            scalars[1] = s1
            scalars[2] = s2

    @wp.kernel
    def _pcg_pAp_p1_kernel(p: wp.array(dtype=wp.float64),
                           Ap: wp.array(dtype=wp.float64),
                           p0: wp.array(dtype=wp.float64),
                           n: int, n_red: int):
        tid = wp.tid()
        acc = wp.float64(0.0)
        idx = tid
        while idx < n:
            acc += p[idx] * Ap[idx]
            idx += n_red
        p0[tid] = acc

    @wp.kernel
    def _pcg_pAp_p2_kernel(p0: wp.array(dtype=wp.float64),
                           scalars: wp.array(dtype=wp.float64),
                           n_red: int):
        if wp.tid() == 0:
            acc = wp.float64(0.0)
            for i in range(n_red):
                acc += p0[i]
            scalars[3] = acc

    @wp.kernel
    def _pcg_update_xr_z_kernel(x: wp.array(dtype=wp.float64),
                                r: wp.array(dtype=wp.float64),
                                z: wp.array(dtype=wp.float64),
                                p: wp.array(dtype=wp.float64),
                                Ap: wp.array(dtype=wp.float64),
                                inv_diag: wp.array(dtype=wp.float64),
                                scalars: wp.array(dtype=wp.float64),
                                n: int):
        """x += alpha*p; r -= alpha*Ap; z = inv_diag*r (zero atomics)."""
        i = wp.tid()
        if i >= n:
            return
        rz = scalars[2]
        pAp = scalars[3]
        alpha = wp.float64(0.0)
        if pAp > wp.float64(1e-300):
            alpha = rz / pAp
        ri = r[i] - alpha * Ap[i]
        x[i] = x[i] + alpha * p[i]
        r[i] = ri
        z[i] = inv_diag[i] * ri

    @wp.kernel
    def _pcg_rr_rz_p1_kernel(r: wp.array(dtype=wp.float64),
                             z: wp.array(dtype=wp.float64),
                             p0: wp.array(dtype=wp.float64),
                             p1: wp.array(dtype=wp.float64),
                             n: int, n_red: int):
        tid = wp.tid()
        s0 = wp.float64(0.0)
        s1 = wp.float64(0.0)
        idx = tid
        while idx < n:
            ri = r[idx]
            zi = z[idx]
            s0 += ri * ri
            s1 += ri * zi
            idx += n_red
        p0[tid] = s0
        p1[tid] = s1

    @wp.kernel
    def _pcg_rr_rz_p2_kernel(p0: wp.array(dtype=wp.float64),
                             p1: wp.array(dtype=wp.float64),
                             scalars: wp.array(dtype=wp.float64),
                             n_red: int):
        if wp.tid() == 0:
            s0 = wp.float64(0.0)
            s1 = wp.float64(0.0)
            for i in range(n_red):
                s0 += p0[i]
                s1 += p1[i]
            scalars[4] = s0
            scalars[5] = s1

    @wp.kernel
    def _pcg_update_p_kernel(p: wp.array(dtype=wp.float64),
                             z: wp.array(dtype=wp.float64),
                             scalars: wp.array(dtype=wp.float64),
                             n: int):
        i = wp.tid()
        if i >= n:
            return
        rz_old = scalars[2]
        rz_new = scalars[5]
        beta = wp.float64(0.0)
        if rz_old > wp.float64(1e-300):
            beta = rz_new / rz_old
        p[i] = z[i] + beta * p[i]

    @wp.kernel
    def _pcg_advance_scalars_kernel(scalars: wp.array(dtype=wp.float64)):
        if wp.tid() == 0:
            scalars[1] = scalars[4]
            scalars[2] = scalars[5]
            scalars[3] = wp.float64(0.0)
            scalars[4] = wp.float64(0.0)
            scalars[5] = wp.float64(0.0)



    @wp.kernel
    def _visc_gather_f64_kernel(src: wp.array(dtype=wp.float64),
                                idx: wp.array(dtype=wp.int32),
                                dst: wp.array(dtype=wp.float64),
                                n: int):
        i = wp.tid()
        if i < n:
            dst[i] = src[idx[i]]

    @wp.kernel
    def _visc_scatter_f64_kernel(src: wp.array(dtype=wp.float64),
                                 idx: wp.array(dtype=wp.int32),
                                 dst: wp.array(dtype=wp.float64),
                                 n: int):
        i = wp.tid()
        if i < n:
            dst[idx[i]] = src[i]


_VISC_BUF_CACHE: dict = {}
_VISC_GRAPH_CACHE: dict = {}


def _get_visc_buffers(nx: int, ny: int, nz: int):
    key = (nx, ny, nz)
    buf = _VISC_BUF_CACHE.get(key)
    if buf is not None:
        return buf
    nc = nx * ny * nz
    max_unk = max((nx - 1) * ny * nz, nx * (ny - 1) * nz, nx * ny * (nz - 1))
    buf = {
        "rho_cell": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "mu_cell": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "rho_int": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "mu_int": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "drag_int": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "u_prev": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "diag": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "inv_diag": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "rhs": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "x": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "r": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "z": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "p": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "Ap": wp.zeros(max_unk, dtype=wp.float64, device=_DEV),
        "scalars": wp.zeros(6, dtype=wp.float64, device=_DEV),
        "red0": wp.zeros(_VISC_RED_THREADS, dtype=wp.float64, device=_DEV),
        "red1": wp.zeros(_VISC_RED_THREADS, dtype=wp.float64, device=_DEV),
        "red2": wp.zeros(_VISC_RED_THREADS, dtype=wp.float64, device=_DEV),
    }
    _VISC_BUF_CACHE[key] = buf
    return buf


def viscous_predict_warp(mesh, velocities, dt: float, rho, mu,
                         body_force=None, free_top: bool = False,
                         rtol: float = 1e-12, symmetry=None, top_shear=None,
                         drag_face=None, maxiter: int = 2000,
                         check_every: int = 4):
    """GPU Warp matrix-free Jacobi-PCG implicit viscous predictor."""
    if not WARP_AVAILABLE:
        from .viscous import viscous_predict
        return viscous_predict(mesh, velocities, dt, rho, mu,
                               body_force=body_force, free_top=free_top,
                               rtol=rtol, symmetry=symmetry,
                               top_shear=top_shear, drag_face=drag_face)

    geom = uniform_geometry(mesh)
    nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
    shape = (nx, ny, nz)
    hx, hy, hz = float(geom["dx"]), float(geom["dy"]), float(geom["dz"])
    vol = float(geom["volume"])
    vol_over_dt = vol / float(dt)
    vhx = vol / (hx * hx)
    vhy = vol / (hy * hy)
    vhz = vol / (hz * hz)

    buf = _get_visc_buffers(nx, ny, nz)
    rho_arr = (np.ascontiguousarray(rho, dtype=np.float64).reshape(shape)
               if np.ndim(rho) else np.full(shape, float(rho), dtype=np.float64))
    mu_arr = (np.ascontiguousarray(mu, dtype=np.float64).reshape(shape)
              if np.ndim(mu) else np.full(shape, float(mu), dtype=np.float64))
    wp.copy(buf["rho_cell"], wp.from_numpy(rho_arr.ravel(), device="cpu"))
    wp.copy(buf["mu_cell"], wp.from_numpy(mu_arr.ravel(), device="cpu"))

    sym_axis, sym_side = (-1, 0) if symmetry is None else (int(symmetry[0]), int(symmetry[1]))
    drag_flat = None if drag_face is None else np.asarray(drag_face, dtype=np.float64)

    result = []
    info = {"dt": float(dt), "iterations": [], "relative_residual": []}

    for axis, velocity in enumerate(velocities):
        comp = np.asarray(velocity, dtype=np.float64)
        expected = list(shape)
        expected[axis] += 1
        if comp.shape != tuple(expected):
            raise ValueError(f"component {axis} must have shape {tuple(expected)}")

        dims = tuple(d - (1 if k == axis else 0) for k, d in enumerate(shape))
        dnx, dny, dnz = dims
        n_unk = dnx * dny * dnz
        if n_unk == 0:
            result.append(comp.copy())
            info["iterations"].append(0)
            info["relative_residual"].append(0.0)
            continue

        free = 1 if (free_top or (top_shear is not None and axis < 2)) else 0
        interior = np.arange(1, shape[axis])
        prev = np.ascontiguousarray(np.take(comp, interior, axis=axis), dtype=np.float64)

        rho_int = buf["rho_int"]
        mu_int = buf["mu_int"]
        drag_int = buf["drag_int"]
        u_prev_w = buf["u_prev"]
        diag_w = buf["diag"]
        inv_diag_w = buf["inv_diag"]
        rhs_w = buf["rhs"]
        x_w = buf["x"]
        r_w = buf["r"]
        z_w = buf["z"]
        p_w = buf["p"]
        Ap_w = buf["Ap"]
        scalars = buf["scalars"]

        # Upload previous interior velocity (also used as warm-start x0)
        u_host = prev.ravel()
        wp.copy(u_prev_w, wp.from_numpy(u_host, device="cpu"), count=n_unk)
        wp.copy(x_w, u_prev_w, count=n_unk)

        has_drag = 0
        if drag_flat is not None:
            has_drag = 1
            if drag_flat.size == mesh.n_faces:
                d_sub = np.ascontiguousarray(
                    drag_flat[component_lattice(mesh, axis, geom).ravel()], dtype=np.float64)
            else:
                d_sub = np.ascontiguousarray(drag_flat, dtype=np.float64).ravel()
            wp.copy(drag_int, wp.from_numpy(d_sub, device="cpu"), count=n_unk)

        wp.launch(_visc_face_avg_kernel, dim=n_unk,
                  inputs=[buf["rho_cell"], rho_int, int(axis), nx, ny, nz, dnx, dny, dnz],
                  device=_DEV)
        wp.launch(_visc_face_avg_kernel, dim=n_unk,
                  inputs=[buf["mu_cell"], mu_int, int(axis), nx, ny, nz, dnx, dny, dnz],
                  device=_DEV)
        wp.launch(_visc_diag_rhs_kernel, dim=n_unk,
                  inputs=[rho_int, mu_int, drag_int, u_prev_w, diag_w, inv_diag_w, rhs_w,
                          int(axis), dnx, dny, dnz,
                          wp.float64(vol_over_dt), wp.float64(vol),
                          wp.float64(vhx), wp.float64(vhy), wp.float64(vhz),
                          int(free), int(sym_axis), int(sym_side), int(has_drag)],
                  device=_DEV)

        # Optional body_force / top_shear additions to RHS
        if body_force is not None or (top_shear is not None and axis < 2):
            rhs_host = rhs_w.numpy()[:n_unk].reshape(dims)
            if body_force is not None:
                f_int = np.take(np.asarray(body_force[axis], dtype=np.float64), interior, axis=axis)
                rhs_host = rhs_host + vol * f_int
            if top_shear is not None and axis < 2:
                tau = np.asarray(top_shear[axis], dtype=np.float64)
                rhs_host[:, :, -1] += tau * (hx * hy)
            wp.copy(rhs_w, wp.from_numpy(np.ascontiguousarray(rhs_host).ravel(), device="cpu"), count=n_unk)

        # Warm-start residual: r = rhs - A * x0
        scalars.zero_()
        wp.launch(_visc_matvec_kernel, dim=n_unk,
                  inputs=[x_w, mu_int, diag_w, Ap_w, dnx, dny, dnz,
                          wp.float64(vhx), wp.float64(vhy), wp.float64(vhz)],
                  device=_DEV)
        red0, red1, red2 = buf["red0"], buf["red1"], buf["red2"]
        wp.launch(_pcg_init_r_z_p_kernel, dim=n_unk,
                  inputs=[rhs_w, Ap_w, inv_diag_w, r_w, z_w, p_w, int(n_unk)],
                  device=_DEV)
        wp.launch(_pcg_init_red_p1_kernel, dim=_VISC_RED_THREADS,
                  inputs=[rhs_w, r_w, z_w, red0, red1, red2, int(n_unk), _VISC_RED_THREADS],
                  device=_DEV)
        wp.launch(_pcg_init_red_p2_kernel, dim=1,
                  inputs=[red0, red1, red2, scalars, _VISC_RED_THREADS],
                  device=_DEV)

        sc0 = scalars.numpy()
        if not np.isfinite(sc0[:3]).all() or min(sc0[:2]) < 0:
            raise FloatingPointError(f"Invalid viscous PCG initial norms on axis {axis}")
        b_norm = float(np.sqrt(max(sc0[0], 0.0)))
        r_norm = float(np.sqrt(max(sc0[1], 0.0)))
        if b_norm <= 1e-300:
            x_w.zero_()
            iters_done = 0
            rel_res = 0.0
        elif r_norm <= rtol * b_norm:
            iters_done = 0
            rel_res = r_norm / b_norm
        else:
            tol_sq = (rtol * b_norm) ** 2
            iters_done = 0
            rel_res = r_norm / b_norm
            step_blk = max(1, int(check_every))
            while iters_done < maxiter:
                n_sub = min(step_blk, maxiter - iters_done)
                for _ in range(n_sub):
                    wp.launch(_visc_matvec_kernel, dim=n_unk,
                              inputs=[p_w, mu_int, diag_w, Ap_w, dnx, dny, dnz,
                                      wp.float64(vhx), wp.float64(vhy), wp.float64(vhz)],
                              device=_DEV)
                    wp.launch(_pcg_pAp_p1_kernel, dim=_VISC_RED_THREADS,
                              inputs=[p_w, Ap_w, red0, int(n_unk), _VISC_RED_THREADS],
                              device=_DEV)
                    wp.launch(_pcg_pAp_p2_kernel, dim=1,
                              inputs=[red0, scalars, _VISC_RED_THREADS],
                              device=_DEV)
                    wp.launch(_pcg_update_xr_z_kernel, dim=n_unk,
                              inputs=[x_w, r_w, z_w, p_w, Ap_w, inv_diag_w, scalars, int(n_unk)],
                              device=_DEV)
                    wp.launch(_pcg_rr_rz_p1_kernel, dim=_VISC_RED_THREADS,
                              inputs=[r_w, z_w, red0, red1, int(n_unk), _VISC_RED_THREADS],
                              device=_DEV)
                    wp.launch(_pcg_rr_rz_p2_kernel, dim=1,
                              inputs=[red0, red1, scalars, _VISC_RED_THREADS],
                              device=_DEV)
                    wp.launch(_pcg_update_p_kernel, dim=n_unk,
                              inputs=[p_w, z_w, scalars, int(n_unk)],
                              device=_DEV)
                    wp.launch(_pcg_advance_scalars_kernel, dim=1,
                              inputs=[scalars], device=_DEV)
                iters_done += n_sub
                sc = scalars.numpy()
                if not np.isfinite(sc[:3]).all() or sc[1] < 0:
                    raise FloatingPointError(f"Invalid viscous PCG norms on axis {axis}")
                r_sq = float(sc[1])
                rel_res = float(np.sqrt(r_sq)) / b_norm
                if r_sq <= tol_sq or float(sc[2]) <= 1e-300:
                    break

        solved = x_w.numpy()[:n_unk].reshape(dims)
        out = comp.copy()
        np.moveaxis(out, axis, 0)[interior] = np.moveaxis(solved, axis, 0)
        result.append(out)
        info["iterations"].append(int(iters_done))
        info["relative_residual"].append(float(rel_res))

    return tuple(result), info


def viscous_predict_warp_device(
    nx: int, ny: int, nz: int,
    hx: float, hy: float, hz: float, vol: float,
    dt: float,
    rho_cell_w, mu_cell_w,
    u_f_w, drag_f_w, has_drag: int,
    idx_axes: tuple,
    free_top: bool = False,
    symmetry=None,
    rtol: float = 1e-7,
    maxiter: int = 2000,
    check_every: int = 4,
):
    """Device-resident Warp matrix-free Jacobi-PCG viscous predictor.

    Reads (rho_cell_w, mu_cell_w, u_f_w, drag_f_w) directly from GPU VRAM and
    scatters the updated interior MAC velocities back into u_f_w in-place with
    zero host-device velocity/drag copies and zero CPU pack/unpack_faces.
    """
    shape = (int(nx), int(ny), int(nz))
    vol_over_dt = float(vol) / float(dt)
    vhx = float(vol) / (float(hx) * float(hx))
    vhy = float(vol) / (float(hy) * float(hy))
    vhz = float(vol) / (float(hz) * float(hz))
    buf = _get_visc_buffers(int(nx), int(ny), int(nz))
    sym_axis, sym_side = (-1, 0) if symmetry is None else (int(symmetry[0]), int(symmetry[1]))

    rho_int = buf["rho_int"]
    mu_int = buf["mu_int"]
    drag_int = buf["drag_int"]
    u_prev_w = buf["u_prev"]
    diag_w = buf["diag"]
    inv_diag_w = buf["inv_diag"]
    rhs_w = buf["rhs"]
    x_w = buf["x"]
    r_w = buf["r"]
    z_w = buf["z"]
    p_w = buf["p"]
    Ap_w = buf["Ap"]
    scalars = buf["scalars"]
    red0, red1, red2 = buf["red0"], buf["red1"], buf["red2"]

    info = {"dt": float(dt), "iterations": [], "relative_residual": []}
    for axis in range(3):
        dims = tuple(d - (1 if k == axis else 0) for k, d in enumerate(shape))
        dnx, dny, dnz = dims
        n_unk = int(dnx * dny * dnz)
        if n_unk == 0:
            info["iterations"].append(0)
            info["relative_residual"].append(0.0)
            continue

        idx_a = idx_axes[axis]
        free = 1 if free_top else 0

        # Gather previous interior velocity & drag directly on GPU
        wp.launch(_visc_gather_f64_kernel, dim=n_unk,
                  inputs=[u_f_w, idx_a, u_prev_w, n_unk], device=_DEV)
        wp.launch(_visc_gather_f64_kernel, dim=n_unk,
                  inputs=[u_f_w, idx_a, x_w, n_unk], device=_DEV)
        if has_drag != 0:
            wp.launch(_visc_gather_f64_kernel, dim=n_unk,
                      inputs=[drag_f_w, idx_a, drag_int, n_unk], device=_DEV)

        wp.launch(_visc_face_avg_kernel, dim=n_unk,
                  inputs=[rho_cell_w, rho_int, int(axis), int(nx), int(ny), int(nz),
                          int(dnx), int(dny), int(dnz)],
                  device=_DEV)
        wp.launch(_visc_face_avg_kernel, dim=n_unk,
                  inputs=[mu_cell_w, mu_int, int(axis), int(nx), int(ny), int(nz),
                          int(dnx), int(dny), int(dnz)],
                  device=_DEV)
        wp.launch(_visc_diag_rhs_kernel, dim=n_unk,
                  inputs=[rho_int, mu_int, drag_int, u_prev_w, diag_w, inv_diag_w, rhs_w,
                          int(axis), int(dnx), int(dny), int(dnz),
                          wp.float64(vol_over_dt), wp.float64(vol),
                          wp.float64(vhx), wp.float64(vhy), wp.float64(vhz),
                          int(free), int(sym_axis), int(sym_side), int(has_drag)],
                  device=_DEV)

        scalars.zero_()
        wp.launch(_visc_matvec_kernel, dim=n_unk,
                  inputs=[x_w, mu_int, diag_w, Ap_w, int(dnx), int(dny), int(dnz),
                          wp.float64(vhx), wp.float64(vhy), wp.float64(vhz)],
                  device=_DEV)
        wp.launch(_pcg_init_r_z_p_kernel, dim=n_unk,
                  inputs=[rhs_w, Ap_w, inv_diag_w, r_w, z_w, p_w, n_unk],
                  device=_DEV)
        wp.launch(_pcg_init_red_p1_kernel, dim=_VISC_RED_THREADS,
                  inputs=[rhs_w, r_w, z_w, red0, red1, red2, n_unk, _VISC_RED_THREADS],
                  device=_DEV)
        wp.launch(_pcg_init_red_p2_kernel, dim=1,
                  inputs=[red0, red1, red2, scalars, _VISC_RED_THREADS],
                  device=_DEV)

        sc0 = scalars.numpy()
        if not np.isfinite(sc0[:3]).all() or min(sc0[:2]) < 0:
            raise FloatingPointError(f"Invalid viscous PCG initial norms on axis {axis}")
        b_norm = float(np.sqrt(max(sc0[0], 0.0)))
        r_norm = float(np.sqrt(max(sc0[1], 0.0)))
        if b_norm <= 1e-300:
            x_w.zero_()
            iters_done = 0
            rel_res = 0.0
        elif r_norm <= rtol * b_norm:
            iters_done = 0
            rel_res = r_norm / b_norm
        else:
            tol_sq = (rtol * b_norm) ** 2
            iters_done = 0
            rel_res = r_norm / b_norm
            step_blk = max(1, int(os.environ.get("LPBF_VISC_CHECK_EVERY", str(check_every))))
            use_visc_graph = (_DEV.startswith("cuda") and os.environ.get("WARP_VISC_NOGRAPH", "0").strip() != "1")
            gkey = (int(nx), int(ny), int(nz), int(axis), float(vhx), float(vhy), float(vhz), int(step_blk))
            visc_graph = _VISC_GRAPH_CACHE.get(gkey) if use_visc_graph else None
            if use_visc_graph and gkey not in _VISC_GRAPH_CACHE:
                try:
                    with wp.ScopedCapture() as cap:
                        for _ in range(step_blk):
                            wp.launch(_visc_matvec_kernel, dim=n_unk,
                                      inputs=[p_w, mu_int, diag_w, Ap_w, int(dnx), int(dny), int(dnz),
                                              wp.float64(vhx), wp.float64(vhy), wp.float64(vhz)],
                                      device=_DEV)
                            wp.launch(_pcg_pAp_p1_kernel, dim=_VISC_RED_THREADS,
                                      inputs=[p_w, Ap_w, red0, n_unk, _VISC_RED_THREADS],
                                      device=_DEV)
                            wp.launch(_pcg_pAp_p2_kernel, dim=1,
                                      inputs=[red0, scalars, _VISC_RED_THREADS],
                                      device=_DEV)
                            wp.launch(_pcg_update_xr_z_kernel, dim=n_unk,
                                      inputs=[x_w, r_w, z_w, p_w, Ap_w, inv_diag_w, scalars, n_unk],
                                      device=_DEV)
                            wp.launch(_pcg_rr_rz_p1_kernel, dim=_VISC_RED_THREADS,
                                      inputs=[r_w, z_w, red0, red1, n_unk, _VISC_RED_THREADS],
                                      device=_DEV)
                            wp.launch(_pcg_rr_rz_p2_kernel, dim=1,
                                      inputs=[red0, red1, scalars, _VISC_RED_THREADS],
                                      device=_DEV)
                            wp.launch(_pcg_update_p_kernel, dim=n_unk,
                                      inputs=[p_w, z_w, scalars, n_unk],
                                      device=_DEV)
                            wp.launch(_pcg_advance_scalars_kernel, dim=1,
                                      inputs=[scalars], device=_DEV)
                    visc_graph = cap.graph
                except Exception:
                    visc_graph = None
                _VISC_GRAPH_CACHE[gkey] = visc_graph

            while iters_done < maxiter:
                n_sub = min(step_blk, maxiter - iters_done)
                if visc_graph is not None and n_sub == step_blk:
                    wp.capture_launch(visc_graph)
                else:
                    for _ in range(n_sub):
                        wp.launch(_visc_matvec_kernel, dim=n_unk,
                                  inputs=[p_w, mu_int, diag_w, Ap_w, int(dnx), int(dny), int(dnz),
                                          wp.float64(vhx), wp.float64(vhy), wp.float64(vhz)],
                                  device=_DEV)
                        wp.launch(_pcg_pAp_p1_kernel, dim=_VISC_RED_THREADS,
                                  inputs=[p_w, Ap_w, red0, n_unk, _VISC_RED_THREADS],
                                  device=_DEV)
                        wp.launch(_pcg_pAp_p2_kernel, dim=1,
                                  inputs=[red0, scalars, _VISC_RED_THREADS],
                                  device=_DEV)
                        wp.launch(_pcg_update_xr_z_kernel, dim=n_unk,
                                  inputs=[x_w, r_w, z_w, p_w, Ap_w, inv_diag_w, scalars, n_unk],
                                  device=_DEV)
                        wp.launch(_pcg_rr_rz_p1_kernel, dim=_VISC_RED_THREADS,
                                  inputs=[r_w, z_w, red0, red1, n_unk, _VISC_RED_THREADS],
                                  device=_DEV)
                        wp.launch(_pcg_rr_rz_p2_kernel, dim=1,
                                  inputs=[red0, red1, scalars, _VISC_RED_THREADS],
                                  device=_DEV)
                        wp.launch(_pcg_update_p_kernel, dim=n_unk,
                                  inputs=[p_w, z_w, scalars, n_unk],
                                  device=_DEV)
                        wp.launch(_pcg_advance_scalars_kernel, dim=1,
                                  inputs=[scalars], device=_DEV)
                iters_done += n_sub
                sc = scalars.numpy()
                if not np.isfinite(sc[:3]).all() or sc[1] < 0:
                    raise FloatingPointError(f"Invalid viscous PCG norms on axis {axis}")
                r_sq = float(sc[1])
                rel_res = float(np.sqrt(r_sq)) / b_norm
                if r_sq <= tol_sq or float(sc[2]) <= 1e-300:
                    break

        if not np.isfinite(rel_res) or rel_res > rtol:
            raise RuntimeError(f"Viscous PCG failed on axis {axis} after {iters_done} iterations, residual={rel_res:.3e}, tol={rtol:.3e}")
        # Scatter updated interior velocity directly back to u_f_w on GPU
        wp.launch(_visc_scatter_f64_kernel, dim=n_unk,
                  inputs=[x_w, idx_a, u_f_w, n_unk], device=_DEV)
        info["iterations"].append(int(iters_done))
        info["relative_residual"].append(float(rel_res))

    return info
