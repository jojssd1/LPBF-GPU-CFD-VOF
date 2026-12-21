# -*- coding: utf-8 -*-
"""Warp FP64 GPU kernels + CPU fallback for MAC-face Navier-Stokes momentum advection.

Computes the convective acceleration step:
    u_out = u - dt * (u . grad) u
on staggered MAC faces (ux, uy, uz) using first-order upwind differences
(unconditionally monotone / TVD for CFL <= 0.5, with automatic subcycling).

Restores true Navier-Stokes convective inertia (Bernoulli dynamic pressure
0.5 * rho * u^2 = P_rec -> u_Bernoulli ~ 23.7 m/s at P_rec = 1.24 MPa) instead
of unbounded unsteady-Stokes acceleration under keyhole recoil pressure.

Warp 1.4.2 safe: uses explicit if-branches (zero Python ternary expressions).
"""

from __future__ import annotations

import math
import numpy as np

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
    def _advect_ux_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        ux_out: wp.array(dtype=wp.float64),
        dt: wp.float64,
        inv_dx: wp.float64,
        inv_dy: wp.float64,
        inv_dz: wp.float64,
        nx: int, ny: int, nz: int,
    ):
        fid = wp.tid()
        n_ux = (nx + 1) * ny * nz
        if fid >= n_ux:
            return
        sy = ny * nz
        i = fid / sy
        rem = fid - i * sy
        j = rem / nz
        k = rem - j * nz

        uc = ux[fid]
        if i == 0 or i == nx:
            ux_out[fid] = uc
            return

        # Interpolate uy and uz to ux face (i - 1/2, j, k)
        v00 = uy[((i - 1) * (ny + 1) + j) * nz + k]
        v10 = uy[(i * (ny + 1) + j) * nz + k]
        v01 = uy[((i - 1) * (ny + 1) + (j + 1)) * nz + k]
        v11 = uy[(i * (ny + 1) + (j + 1)) * nz + k]
        v_adv = wp.float64(0.25) * (v00 + v10 + v01 + v11)

        w00 = uz[((i - 1) * ny + j) * (nz + 1) + k]
        w10 = uz[(i * ny + j) * (nz + 1) + k]
        w01 = uz[((i - 1) * ny + j) * (nz + 1) + (k + 1)]
        w11 = uz[(i * ny + j) * (nz + 1) + (k + 1)]
        w_adv = wp.float64(0.25) * (w00 + w10 + w01 + w11)

        du_dx = wp.float64(0.0)
        if uc >= wp.float64(0.0):
            du_dx = (uc - ux[fid - sy]) * inv_dx
        else:
            du_dx = (ux[fid + sy] - uc) * inv_dx

        du_dy = wp.float64(0.0)
        if v_adv >= wp.float64(0.0):
            if j > 0:
                du_dy = (uc - ux[fid - nz]) * inv_dy
        else:
            if j < ny - 1:
                du_dy = (ux[fid + nz] - uc) * inv_dy

        du_dz = wp.float64(0.0)
        if w_adv >= wp.float64(0.0):
            if k > 0:
                du_dz = (uc - ux[fid - 1]) * inv_dz
        else:
            if k < nz - 1:
                du_dz = (ux[fid + 1] - uc) * inv_dz

        ux_out[fid] = uc - dt * (uc * du_dx + v_adv * du_dy + w_adv * du_dz)

    @wp.kernel
    def _advect_uy_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        uy_out: wp.array(dtype=wp.float64),
        dt: wp.float64,
        inv_dx: wp.float64,
        inv_dy: wp.float64,
        inv_dz: wp.float64,
        nx: int, ny: int, nz: int,
    ):
        fid = wp.tid()
        n_uy = nx * (ny + 1) * nz
        if fid >= n_uy:
            return
        sy = (ny + 1) * nz
        i = fid / sy
        rem = fid - i * sy
        j = rem / nz
        k = rem - j * nz

        vc = uy[fid]
        if j == 0 or j == ny:
            uy_out[fid] = vc
            return

        # Interpolate ux and uz to uy face (i, j - 1/2, k)
        u00 = ux[(i * ny + (j - 1)) * nz + k]
        u10 = ux[((i + 1) * ny + (j - 1)) * nz + k]
        u01 = ux[(i * ny + j) * nz + k]
        u11 = ux[((i + 1) * ny + j) * nz + k]
        u_adv = wp.float64(0.25) * (u00 + u10 + u01 + u11)

        w00 = uz[(i * ny + (j - 1)) * (nz + 1) + k]
        w10 = uz[(i * ny + j) * (nz + 1) + k]
        w01 = uz[(i * ny + (j - 1)) * (nz + 1) + (k + 1)]
        w11 = uz[(i * ny + j) * (nz + 1) + (k + 1)]
        w_adv = wp.float64(0.25) * (w00 + w10 + w01 + w11)

        dv_dx = wp.float64(0.0)
        if u_adv >= wp.float64(0.0):
            if i > 0:
                dv_dx = (vc - uy[fid - sy]) * inv_dx
        else:
            if i < nx - 1:
                dv_dx = (uy[fid + sy] - vc) * inv_dx

        dv_dy = wp.float64(0.0)
        if vc >= wp.float64(0.0):
            dv_dy = (vc - uy[fid - nz]) * inv_dy
        else:
            dv_dy = (uy[fid + nz] - vc) * inv_dy

        dv_dz = wp.float64(0.0)
        if w_adv >= wp.float64(0.0):
            if k > 0:
                dv_dz = (vc - uy[fid - 1]) * inv_dz
        else:
            if k < nz - 1:
                dv_dz = (uy[fid + 1] - vc) * inv_dz

        uy_out[fid] = vc - dt * (u_adv * dv_dx + vc * dv_dy + w_adv * dv_dz)

    @wp.kernel
    def _advect_uz_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        uz_out: wp.array(dtype=wp.float64),
        dt: wp.float64,
        inv_dx: wp.float64,
        inv_dy: wp.float64,
        inv_dz: wp.float64,
        open_top: int,
        nx: int, ny: int, nz: int,
    ):
        fid = wp.tid()
        n_uz = nx * ny * (nz + 1)
        if fid >= n_uz:
            return
        sy = ny * (nz + 1)
        sz = nz + 1
        i = fid / sy
        rem = fid - i * sy
        j = rem / sz
        k = rem - j * sz

        wc = uz[fid]
        if k == 0:
            uz_out[fid] = wc
            return
        if k == nz:
            if open_top == 1 and wc > wp.float64(0.0):
                uz_out[fid] = wc - dt * wc * (wc - uz[fid - 1]) * inv_dz
            else:
                uz_out[fid] = wc
            return

        # Interpolate ux and uy to uz face (i, j, k - 1/2)
        u00 = ux[(i * ny + j) * nz + (k - 1)]
        u10 = ux[((i + 1) * ny + j) * nz + (k - 1)]
        u01 = ux[(i * ny + j) * nz + k]
        u11 = ux[((i + 1) * ny + j) * nz + k]
        u_adv = wp.float64(0.25) * (u00 + u10 + u01 + u11)

        v00 = uy[(i * (ny + 1) + j) * nz + (k - 1)]
        v10 = uy[(i * (ny + 1) + (j + 1)) * nz + (k - 1)]
        v01 = uy[(i * (ny + 1) + j) * nz + k]
        v11 = uy[(i * (ny + 1) + (j + 1)) * nz + k]
        v_adv = wp.float64(0.25) * (v00 + v10 + v01 + v11)

        dw_dx = wp.float64(0.0)
        if u_adv >= wp.float64(0.0):
            if i > 0:
                dw_dx = (wc - uz[fid - sy]) * inv_dx
        else:
            if i < nx - 1:
                dw_dx = (uz[fid + sy] - wc) * inv_dx

        dw_dy = wp.float64(0.0)
        if v_adv >= wp.float64(0.0):
            if j > 0:
                dw_dy = (wc - uz[fid - sz]) * inv_dy
        else:
            if j < ny - 1:
                dw_dy = (uz[fid + sz] - wc) * inv_dy

        dw_dz = wp.float64(0.0)
        if wc >= wp.float64(0.0):
            dw_dz = (wc - uz[fid - 1]) * inv_dz
        else:
            dw_dz = (uz[fid + 1] - wc) * inv_dz

        uz_out[fid] = wc - dt * (u_adv * dw_dx + v_adv * dw_dy + wc * dw_dz)

    @wp.func
    def _face_rho_x(phi: wp.array(dtype=wp.float64), i: int, j: int, k: int,
                    ny: int, nz: int, rho_l: wp.float64, rho_g: wp.float64) -> wp.float64:
        pl = phi[((i - 1) * ny + j) * nz + k]
        pr = phi[(i * ny + j) * nz + k]
        return rho_g + (rho_l - rho_g) * wp.float64(0.5) * (pl + pr)

    @wp.func
    def _face_rho_y(phi: wp.array(dtype=wp.float64), i: int, j: int, k: int,
                    ny: int, nz: int, rho_l: wp.float64, rho_g: wp.float64) -> wp.float64:
        pl = phi[(i * ny + (j - 1)) * nz + k]
        pr = phi[(i * ny + j) * nz + k]
        return rho_g + (rho_l - rho_g) * wp.float64(0.5) * (pl + pr)

    @wp.func
    def _face_rho_z(phi: wp.array(dtype=wp.float64), i: int, j: int, k: int,
                    ny: int, nz: int, rho_l: wp.float64, rho_g: wp.float64) -> wp.float64:
        pl = phi[(i * ny + j) * nz + (k - 1)]
        pr = phi[(i * ny + j) * nz + k]
        return rho_g + (rho_l - rho_g) * wp.float64(0.5) * (pl + pr)

    @wp.kernel
    def _advect_ux_rho_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        phi: wp.array(dtype=wp.float64),
        ux_out: wp.array(dtype=wp.float64),
        dt: wp.float64,
        inv_dx: wp.float64,
        inv_dy: wp.float64,
        inv_dz: wp.float64,
        rho_l: wp.float64,
        rho_g: wp.float64,
        nx: int, ny: int, nz: int,
    ):
        fid = wp.tid()
        n_ux = (nx + 1) * ny * nz
        if fid >= n_ux:
            return
        sy = ny * nz
        i = fid / sy
        rem = fid - i * sy
        j = rem / nz
        k = rem - j * nz

        uc = ux[fid]
        if i == 0 or i == nx:
            ux_out[fid] = uc
            return

        v00 = uy[((i - 1) * (ny + 1) + j) * nz + k]
        v10 = uy[(i * (ny + 1) + j) * nz + k]
        v01 = uy[((i - 1) * (ny + 1) + (j + 1)) * nz + k]
        v11 = uy[(i * (ny + 1) + (j + 1)) * nz + k]
        v_adv = wp.float64(0.25) * (v00 + v10 + v01 + v11)

        w00 = uz[((i - 1) * ny + j) * (nz + 1) + k]
        w10 = uz[(i * ny + j) * (nz + 1) + k]
        w01 = uz[((i - 1) * ny + j) * (nz + 1) + (k + 1)]
        w11 = uz[(i * ny + j) * (nz + 1) + (k + 1)]
        w_adv = wp.float64(0.25) * (w00 + w10 + w01 + w11)

        rho_c = wp.max(_face_rho_x(phi, i, j, k, ny, nz, rho_l, rho_g), wp.float64(1e-30))

        du_dx = wp.float64(0.0)
        if uc >= wp.float64(0.0):
            rho_u = rho_c
            if i > 1:
                rho_u = _face_rho_x(phi, i - 1, j, k, ny, nz, rho_l, rho_g)
            du_dx = wp.min(wp.float64(1.0), rho_u / rho_c) * (uc - ux[fid - sy]) * inv_dx
        else:
            rho_u = rho_c
            if i < nx - 1:
                rho_u = _face_rho_x(phi, i + 1, j, k, ny, nz, rho_l, rho_g)
            du_dx = wp.min(wp.float64(1.0), rho_u / rho_c) * (ux[fid + sy] - uc) * inv_dx

        du_dy = wp.float64(0.0)
        if v_adv >= wp.float64(0.0):
            if j > 0:
                rho_u = _face_rho_x(phi, i, j - 1, k, ny, nz, rho_l, rho_g)
                du_dy = wp.min(wp.float64(1.0), rho_u / rho_c) * (uc - ux[fid - nz]) * inv_dy
        else:
            if j < ny - 1:
                rho_u = _face_rho_x(phi, i, j + 1, k, ny, nz, rho_l, rho_g)
                du_dy = wp.min(wp.float64(1.0), rho_u / rho_c) * (ux[fid + nz] - uc) * inv_dy

        du_dz = wp.float64(0.0)
        if w_adv >= wp.float64(0.0):
            if k > 0:
                rho_u = _face_rho_x(phi, i, j, k - 1, ny, nz, rho_l, rho_g)
                du_dz = wp.min(wp.float64(1.0), rho_u / rho_c) * (uc - ux[fid - 1]) * inv_dz
        else:
            if k < nz - 1:
                rho_u = _face_rho_x(phi, i, j, k + 1, ny, nz, rho_l, rho_g)
                du_dz = wp.min(wp.float64(1.0), rho_u / rho_c) * (ux[fid + 1] - uc) * inv_dz

        ux_out[fid] = uc - dt * (uc * du_dx + v_adv * du_dy + w_adv * du_dz)

    @wp.kernel
    def _advect_uy_rho_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        phi: wp.array(dtype=wp.float64),
        uy_out: wp.array(dtype=wp.float64),
        dt: wp.float64,
        inv_dx: wp.float64,
        inv_dy: wp.float64,
        inv_dz: wp.float64,
        rho_l: wp.float64,
        rho_g: wp.float64,
        nx: int, ny: int, nz: int,
    ):
        fid = wp.tid()
        n_uy = nx * (ny + 1) * nz
        if fid >= n_uy:
            return
        sy = (ny + 1) * nz
        i = fid / sy
        rem = fid - i * sy
        j = rem / nz
        k = rem - j * nz

        vc = uy[fid]
        if j == 0 or j == ny:
            uy_out[fid] = vc
            return

        u00 = ux[(i * ny + (j - 1)) * nz + k]
        u10 = ux[((i + 1) * ny + (j - 1)) * nz + k]
        u01 = ux[(i * ny + j) * nz + k]
        u11 = ux[((i + 1) * ny + j) * nz + k]
        u_adv = wp.float64(0.25) * (u00 + u10 + u01 + u11)

        w00 = uz[(i * ny + (j - 1)) * (nz + 1) + k]
        w10 = uz[(i * ny + j) * (nz + 1) + k]
        w01 = uz[(i * ny + (j - 1)) * (nz + 1) + (k + 1)]
        w11 = uz[(i * ny + j) * (nz + 1) + (k + 1)]
        w_adv = wp.float64(0.25) * (w00 + w10 + w01 + w11)

        rho_c = wp.max(_face_rho_y(phi, i, j, k, ny, nz, rho_l, rho_g), wp.float64(1e-30))

        dv_dx = wp.float64(0.0)
        if u_adv >= wp.float64(0.0):
            if i > 0:
                rho_u = _face_rho_y(phi, i - 1, j, k, ny, nz, rho_l, rho_g)
                dv_dx = wp.min(wp.float64(1.0), rho_u / rho_c) * (vc - uy[fid - sy]) * inv_dx
        else:
            if i < nx - 1:
                rho_u = _face_rho_y(phi, i + 1, j, k, ny, nz, rho_l, rho_g)
                dv_dx = wp.min(wp.float64(1.0), rho_u / rho_c) * (uy[fid + sy] - vc) * inv_dx

        dv_dy = wp.float64(0.0)
        if vc >= wp.float64(0.0):
            rho_u = rho_c
            if j > 1:
                rho_u = _face_rho_y(phi, i, j - 1, k, ny, nz, rho_l, rho_g)
            dv_dy = wp.min(wp.float64(1.0), rho_u / rho_c) * (vc - uy[fid - nz]) * inv_dy
        else:
            rho_u = rho_c
            if j < ny - 1:
                rho_u = _face_rho_y(phi, i, j + 1, k, ny, nz, rho_l, rho_g)
            dv_dy = wp.min(wp.float64(1.0), rho_u / rho_c) * (uy[fid + nz] - vc) * inv_dy

        dv_dz = wp.float64(0.0)
        if w_adv >= wp.float64(0.0):
            if k > 0:
                rho_u = _face_rho_y(phi, i, j, k - 1, ny, nz, rho_l, rho_g)
                dv_dz = wp.min(wp.float64(1.0), rho_u / rho_c) * (vc - uy[fid - 1]) * inv_dz
        else:
            if k < nz - 1:
                rho_u = _face_rho_y(phi, i, j, k + 1, ny, nz, rho_l, rho_g)
                dv_dz = wp.min(wp.float64(1.0), rho_u / rho_c) * (uy[fid + 1] - vc) * inv_dz

        uy_out[fid] = vc - dt * (u_adv * dv_dx + vc * dv_dy + w_adv * dv_dz)

    @wp.kernel
    def _advect_uz_rho_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        phi: wp.array(dtype=wp.float64),
        uz_out: wp.array(dtype=wp.float64),
        dt: wp.float64,
        inv_dx: wp.float64,
        inv_dy: wp.float64,
        inv_dz: wp.float64,
        rho_l: wp.float64,
        rho_g: wp.float64,
        open_top: int,
        nx: int, ny: int, nz: int,
    ):
        fid = wp.tid()
        n_uz = nx * ny * (nz + 1)
        if fid >= n_uz:
            return
        sy = ny * (nz + 1)
        sz = nz + 1
        i = fid / sy
        rem = fid - i * sy
        j = rem / sz
        k = rem - j * sz

        wc = uz[fid]
        if k == 0:
            uz_out[fid] = wc
            return
        if k == nz:
            if open_top == 1 and wc > wp.float64(0.0):
                uz_out[fid] = wc - dt * wc * (wc - uz[fid - 1]) * inv_dz
            else:
                uz_out[fid] = wc
            return

        u00 = ux[(i * ny + j) * nz + (k - 1)]
        u10 = ux[((i + 1) * ny + j) * nz + (k - 1)]
        u01 = ux[(i * ny + j) * nz + k]
        u11 = ux[((i + 1) * ny + j) * nz + k]
        u_adv = wp.float64(0.25) * (u00 + u10 + u01 + u11)

        v00 = uy[(i * (ny + 1) + j) * nz + (k - 1)]
        v10 = uy[(i * (ny + 1) + (j + 1)) * nz + (k - 1)]
        v01 = uy[(i * (ny + 1) + j) * nz + k]
        v11 = uy[(i * (ny + 1) + (j + 1)) * nz + k]
        v_adv = wp.float64(0.25) * (v00 + v10 + v01 + v11)

        rho_c = wp.max(_face_rho_z(phi, i, j, k, ny, nz, rho_l, rho_g), wp.float64(1e-30))

        dw_dx = wp.float64(0.0)
        if u_adv >= wp.float64(0.0):
            if i > 0:
                rho_u = _face_rho_z(phi, i - 1, j, k, ny, nz, rho_l, rho_g)
                dw_dx = wp.min(wp.float64(1.0), rho_u / rho_c) * (wc - uz[fid - sy]) * inv_dx
        else:
            if i < nx - 1:
                rho_u = _face_rho_z(phi, i + 1, j, k, ny, nz, rho_l, rho_g)
                dw_dx = wp.min(wp.float64(1.0), rho_u / rho_c) * (uz[fid + sy] - wc) * inv_dx

        dw_dy = wp.float64(0.0)
        if v_adv >= wp.float64(0.0):
            if j > 0:
                rho_u = _face_rho_z(phi, i, j - 1, k, ny, nz, rho_l, rho_g)
                dw_dy = wp.min(wp.float64(1.0), rho_u / rho_c) * (wc - uz[fid - sz]) * inv_dy
        else:
            if j < ny - 1:
                rho_u = _face_rho_z(phi, i, j + 1, k, ny, nz, rho_l, rho_g)
                dw_dy = wp.min(wp.float64(1.0), rho_u / rho_c) * (uz[fid + sz] - wc) * inv_dy

        dw_dz = wp.float64(0.0)
        if wc >= wp.float64(0.0):
            rho_u = rho_c
            if k > 1:
                rho_u = _face_rho_z(phi, i, j, k - 1, ny, nz, rho_l, rho_g)
            dw_dz = wp.min(wp.float64(1.0), rho_u / rho_c) * (wc - uz[fid - 1]) * inv_dz
        else:
            rho_u = rho_c
            if k < nz - 1:
                rho_u = _face_rho_z(phi, i, j, k + 1, ny, nz, rho_l, rho_g)
            dw_dz = wp.min(wp.float64(1.0), rho_u / rho_c) * (uz[fid + 1] - wc) * inv_dz

        uz_out[fid] = wc - dt * (u_adv * dw_dx + v_adv * dw_dy + wc * dw_dz)


_MOM_BUF_CACHE: dict = {}


def _get_mom_buffers(nx: int, ny: int, nz: int):
    key = (nx, ny, nz)
    buf = _MOM_BUF_CACHE.get(key)
    if buf is not None:
        return buf
    n_ux = (nx + 1) * ny * nz
    n_uy = nx * (ny + 1) * nz
    n_uz = nx * ny * (nz + 1)
    buf = {
        "ux_a": wp.zeros(n_ux, dtype=wp.float64, device=_DEV),
        "ux_b": wp.zeros(n_ux, dtype=wp.float64, device=_DEV),
        "uy_a": wp.zeros(n_uy, dtype=wp.float64, device=_DEV),
        "uy_b": wp.zeros(n_uy, dtype=wp.float64, device=_DEV),
        "uz_a": wp.zeros(n_uz, dtype=wp.float64, device=_DEV),
        "uz_b": wp.zeros(n_uz, dtype=wp.float64, device=_DEV),
    }
    _MOM_BUF_CACHE[key] = buf
    return buf


def _advect_substep_numpy(
    ux: np.ndarray, uy: np.ndarray, uz: np.ndarray,
    dt: float, dx: float, dy: float, dz: float, open_top: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy CPU parity with Warp MAC-face upwind momentum advection."""
    nx, ny, nz = ux.shape[0] - 1, ux.shape[1], ux.shape[2]
    ux_out = ux.copy()
    uy_out = uy.copy()
    uz_out = uz.copy()

    # ux interior faces i = 1..nx-1
    if nx > 1:
        uc = ux[1:-1, :, :]
        v_adv = 0.25 * (uy[:-1, :-1, :] + uy[1:, :-1, :] + uy[:-1, 1:, :] + uy[1:, 1:, :])
        w_adv = 0.25 * (uz[:-1, :, :-1] + uz[1:, :, :-1] + uz[:-1, :, 1:] + uz[1:, :, 1:])
        du_dx = np.where(uc >= 0.0, (uc - ux[:-2, :, :]) / dx, (ux[2:, :, :] - uc) / dx)

        du_dy = np.zeros_like(uc)
        if ny > 1:
            du_dy_b = np.zeros_like(uc)
            du_dy_b[:, 1:, :] = (uc[:, 1:, :] - uc[:, :-1, :]) / dy
            du_dy_f = np.zeros_like(uc)
            du_dy_f[:, :-1, :] = (uc[:, 1:, :] - uc[:, :-1, :]) / dy
            du_dy = np.where(v_adv >= 0.0, du_dy_b, du_dy_f)

        du_dz = np.zeros_like(uc)
        if nz > 1:
            du_dz_b = np.zeros_like(uc)
            du_dz_b[:, :, 1:] = (uc[:, :, 1:] - uc[:, :, :-1]) / dz
            du_dz_f = np.zeros_like(uc)
            du_dz_f[:, :, :-1] = (uc[:, :, 1:] - uc[:, :, :-1]) / dz
            du_dz = np.where(w_adv >= 0.0, du_dz_b, du_dz_f)

        ux_out[1:-1, :, :] = uc - dt * (uc * du_dx + v_adv * du_dy + w_adv * du_dz)

    # uy interior faces j = 1..ny-1
    if ny > 1:
        vc = uy[:, 1:-1, :]
        u_adv = 0.25 * (ux[:-1, :-1, :] + ux[1:, :-1, :] + ux[:-1, 1:, :] + ux[1:, 1:, :])
        w_adv = 0.25 * (uz[:, :-1, :-1] + uz[:, 1:, :-1] + uz[:, :-1, 1:] + uz[:, 1:, 1:])
        dv_dy = np.where(vc >= 0.0, (vc - uy[:, :-2, :]) / dy, (uy[:, 2:, :] - vc) / dy)

        dv_dx = np.zeros_like(vc)
        if nx > 1:
            dv_dx_b = np.zeros_like(vc)
            dv_dx_b[1:, :, :] = (vc[1:, :, :] - vc[:-1, :, :]) / dx
            dv_dx_f = np.zeros_like(vc)
            dv_dx_f[:-1, :, :] = (vc[1:, :, :] - vc[:-1, :, :]) / dx
            dv_dx = np.where(u_adv >= 0.0, dv_dx_b, dv_dx_f)

        dv_dz = np.zeros_like(vc)
        if nz > 1:
            dv_dz_b = np.zeros_like(vc)
            dv_dz_b[:, :, 1:] = (vc[:, :, 1:] - vc[:, :, :-1]) / dz
            dv_dz_f = np.zeros_like(vc)
            dv_dz_f[:, :, :-1] = (vc[:, :, 1:] - vc[:, :, :-1]) / dz
            dv_dz = np.where(w_adv >= 0.0, dv_dz_b, dv_dz_f)

        uy_out[:, 1:-1, :] = vc - dt * (u_adv * dv_dx + vc * dv_dy + w_adv * dv_dz)

    # uz interior faces k = 1..nz-1
    if nz > 1:
        wc = uz[:, :, 1:-1]
        u_adv = 0.25 * (ux[:-1, :, :-1] + ux[1:, :, :-1] + ux[:-1, :, 1:] + ux[1:, :, 1:])
        v_adv = 0.25 * (uy[:, :-1, :-1] + uy[:, 1:, :-1] + uy[:, :-1, 1:] + uy[:, 1:, 1:])
        dw_dz = np.where(wc >= 0.0, (wc - uz[:, :, :-2]) / dz, (uz[:, :, 2:] - wc) / dz)

        dw_dx = np.zeros_like(wc)
        if nx > 1:
            dw_dx_b = np.zeros_like(wc)
            dw_dx_b[1:, :, :] = (wc[1:, :, :] - wc[:-1, :, :]) / dx
            dw_dx_f = np.zeros_like(wc)
            dw_dx_f[:-1, :, :] = (wc[1:, :, :] - wc[:-1, :, :]) / dx
            dw_dx = np.where(u_adv >= 0.0, dw_dx_b, dw_dx_f)

        dw_dy = np.zeros_like(wc)
        if ny > 1:
            dw_dy_b = np.zeros_like(wc)
            dw_dy_b[:, 1:, :] = (wc[:, 1:, :] - wc[:, :-1, :]) / dy
            dw_dy_f = np.zeros_like(wc)
            dw_dy_f[:, :-1, :] = (wc[:, 1:, :] - wc[:, :-1, :]) / dy
            dw_dy = np.where(v_adv >= 0.0, dw_dy_b, dw_dy_f)

        uz_out[:, :, 1:-1] = wc - dt * (u_adv * dw_dx + v_adv * dw_dy + wc * dw_dz)

    if open_top and nz >= 1:
        wt = uz[:, :, -1]
        uz_out[:, :, -1] = np.where(wt > 0.0, wt - dt * wt * (wt - uz[:, :, -2]) / dz, wt)

    return ux_out, uy_out, uz_out


def advect_momentum_mac(
    velocity: tuple[np.ndarray, np.ndarray, np.ndarray],
    dt: float, dx: float, dy: float, dz: float,
    use_warp: bool = True,
    open_top: bool = False,
    max_cfl: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-cycled upwind Navier-Stokes momentum advection u <- u - dt*(u.grad)u."""
    ux = np.ascontiguousarray(velocity[0], dtype=np.float64)
    uy = np.ascontiguousarray(velocity[1], dtype=np.float64)
    uz = np.ascontiguousarray(velocity[2], dtype=np.float64)
    nx, ny, nz = ux.shape[0] - 1, ux.shape[1], ux.shape[2]

    umax = sum((
        float(np.abs(ux).max()) / dx if ux.size else 0.0,
        float(np.abs(uy).max()) / dy if uy.size else 0.0,
        float(np.abs(uz).max()) / dz if uz.size else 0.0,
    ))
    if umax * dt <= 1e-15:
        return (ux, uy, uz)

    # Unsplit upwind needs the sum of directional Courant numbers.
    if not 0.0 < max_cfl <= 1.0 or not math.isfinite(umax):
        raise ValueError("Invalid velocity or momentum CFL limit")
    n_sub = max(1, int(math.ceil(umax * dt / max_cfl)))
    sub_dt = float(dt) / n_sub

    if use_warp and WARP_AVAILABLE:
        buf = _get_mom_buffers(nx, ny, nz)
        wp.copy(buf["ux_a"], wp.from_numpy(ux.ravel(), device="cpu"))
        wp.copy(buf["uy_a"], wp.from_numpy(uy.ravel(), device="cpu"))
        wp.copy(buf["uz_a"], wp.from_numpy(uz.ravel(), device="cpu"))
        ux_cur, ux_nxt = buf["ux_a"], buf["ux_b"]
        uy_cur, uy_nxt = buf["uy_a"], buf["uy_b"]
        uz_cur, uz_nxt = buf["uz_a"], buf["uz_b"]

        n_ux = (nx + 1) * ny * nz
        n_uy = nx * (ny + 1) * nz
        n_uz = nx * ny * (nz + 1)
        inv_dx, inv_dy, inv_dz = 1.0 / dx, 1.0 / dy, 1.0 / dz
        ot = 1 if open_top else 0

        for _ in range(n_sub):
            wp.launch(_advect_ux_kernel, dim=n_ux,
                      inputs=[ux_cur, uy_cur, uz_cur, ux_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              nx, ny, nz], device=_DEV)
            wp.launch(_advect_uy_kernel, dim=n_uy,
                      inputs=[ux_cur, uy_cur, uz_cur, uy_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              nx, ny, nz], device=_DEV)
            wp.launch(_advect_uz_kernel, dim=n_uz,
                      inputs=[ux_cur, uy_cur, uz_cur, uz_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              ot, nx, ny, nz], device=_DEV)
            ux_cur, ux_nxt = ux_nxt, ux_cur
            uy_cur, uy_nxt = uy_nxt, uy_cur
            uz_cur, uz_nxt = uz_nxt, uz_cur

        return (
            ux_cur.numpy().reshape(ux.shape),
            uy_cur.numpy().reshape(uy.shape),
            uz_cur.numpy().reshape(uz.shape),
        )

    for _ in range(n_sub):
        ux, uy, uz = _advect_substep_numpy(ux, uy, uz, sub_dt, dx, dy, dz, open_top)
    return (ux, uy, uz)


def advect_momentum_mac_device(
    ux_w, uy_w, uz_w,
    dt: float, dx: float, dy: float, dz: float,
    nx: int, ny: int, nz: int,
    open_top: bool = False,
    max_cfl: float = 0.4,
    umax_xyz: tuple[float, float, float] | None = None,
    phi_w=None,
    rho_l: float = 4120.0,
    rho_g: float = 1.6,
) -> int:
    """In-place device-resident sub-cycled upwind momentum advection u <- u - dt*(u.grad)u.

    Updates (ux_w, uy_w, uz_w) directly in GPU VRAM with zero full-field H2D/D2H.
    Returns the number of advection substeps executed.
    """
    if not WARP_AVAILABLE:
        raise RuntimeError("advect_momentum_mac_device requires Warp")
    if umax_xyz is not None:
        umax_x, umax_y, umax_z = float(umax_xyz[0]), float(umax_xyz[1]), float(umax_xyz[2])
    else:
        umax_x = float(np.abs(ux_w.numpy()).max()) if ux_w.size else 0.0
        umax_y = float(np.abs(uy_w.numpy()).max()) if uy_w.size else 0.0
        umax_z = float(np.abs(uz_w.numpy()).max()) if uz_w.size else 0.0

    umax = umax_x / dx + umax_y / dy + umax_z / dz
    if umax * dt <= 1e-15:
        return 0

    # Unsplit upwind needs the sum of directional Courant numbers.
    if not 0.0 < max_cfl <= 1.0 or not math.isfinite(umax):
        raise ValueError("Invalid velocity or momentum CFL limit")
    n_sub = max(1, int(math.ceil(umax * dt / max_cfl)))
    sub_dt = float(dt) / n_sub
    buf = _get_mom_buffers(nx, ny, nz)

    ux_cur, ux_nxt = ux_w, buf["ux_b"]
    uy_cur, uy_nxt = uy_w, buf["uy_b"]
    uz_cur, uz_nxt = uz_w, buf["uz_b"]

    n_ux = (nx + 1) * ny * nz
    n_uy = nx * (ny + 1) * nz
    n_uz = nx * ny * (nz + 1)
    inv_dx, inv_dy, inv_dz = 1.0 / dx, 1.0 / dy, 1.0 / dz
    ot = 1 if open_top else 0

    import os as _os
    use_rho_gate = (phi_w is not None) and (_os.environ.get("LPBF_ADVECT_RHO_GATE", "0").strip() == "1")
    for _ in range(n_sub):
        if use_rho_gate:
            wp.launch(_advect_ux_rho_kernel, dim=n_ux,
                      inputs=[ux_cur, uy_cur, uz_cur, phi_w, ux_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              wp.float64(rho_l), wp.float64(rho_g), nx, ny, nz], device=_DEV)
            wp.launch(_advect_uy_rho_kernel, dim=n_uy,
                      inputs=[ux_cur, uy_cur, uz_cur, phi_w, uy_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              wp.float64(rho_l), wp.float64(rho_g), nx, ny, nz], device=_DEV)
            wp.launch(_advect_uz_rho_kernel, dim=n_uz,
                      inputs=[ux_cur, uy_cur, uz_cur, phi_w, uz_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              wp.float64(rho_l), wp.float64(rho_g), ot, nx, ny, nz], device=_DEV)
        else:
            wp.launch(_advect_ux_kernel, dim=n_ux,
                      inputs=[ux_cur, uy_cur, uz_cur, ux_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              nx, ny, nz], device=_DEV)
            wp.launch(_advect_uy_kernel, dim=n_uy,
                      inputs=[ux_cur, uy_cur, uz_cur, uy_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              nx, ny, nz], device=_DEV)
            wp.launch(_advect_uz_kernel, dim=n_uz,
                      inputs=[ux_cur, uy_cur, uz_cur, uz_nxt, wp.float64(sub_dt),
                              wp.float64(inv_dx), wp.float64(inv_dy), wp.float64(inv_dz),
                              ot, nx, ny, nz], device=_DEV)
        ux_cur, ux_nxt = ux_nxt, ux_cur
        uy_cur, uy_nxt = uy_nxt, uy_cur
        uz_cur, uz_nxt = uz_nxt, uz_cur

    if ux_cur is not ux_w:
        wp.copy(ux_w, ux_cur, count=n_ux)
        wp.copy(uy_w, uy_cur, count=n_uy)
        wp.copy(uz_w, uz_cur, count=n_uz)
    return n_sub
