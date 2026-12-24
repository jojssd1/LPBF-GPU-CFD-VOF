# -*- coding: utf-8 -*-
"""Warp GPU implementations of curvature, CSF force, Hysing mu_cap, and Marangoni CSF.

The kernels intentionally mirror the CPU formulas in ``curvature.py``,
``csf.py``, ``step.py``, and ``step_fs.py`` so that FP64 parity holds to < 1e-12
while caching static mesh arrays and preallocating device scratch buffers.
"""

from __future__ import annotations

import os
from .void_mode import void_threshold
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
    def _surface_height_kernel(phi: wp.array(dtype=wp.float64), height: wp.array(dtype=wp.float64),
                               nx: int, ny: int, nz: int, dz: wp.float64):
        ij = wp.tid()
        if ij >= nx * ny:
            return
        i = ij / ny
        j = ij - i * ny
        s = wp.float64(0.0)
        for k in range(nz):
            s += phi[(i * ny + j) * nz + k]
        height[ij] = s * dz

    @wp.kernel
    def _height_normal_kernel(height: wp.array(dtype=wp.float64),
                              nrm2d: wp.array(dtype=wp.float64),
                              nx: int, ny: int, dx: wp.float64, dy: wp.float64):
        """Matches curvature.height_normal(fl, dx, dy, dz)."""
        ij = wp.tid()
        if ij >= nx * ny:
            return
        i = ij / ny
        j = ij - i * ny
        hx = wp.float64(0.0)
        hy = wp.float64(0.0)
        if 0 < i < nx - 1:
            hx = (height[(i + 1) * ny + j] - height[(i - 1) * ny + j]) / (wp.float64(2.0) * dx)
        if 0 < j < ny - 1:
            hy = (height[i * ny + (j + 1)] - height[i * ny + (j - 1)]) / (wp.float64(2.0) * dy)
        tilt = wp.sqrt(wp.float64(1.0) + hx * hx + hy * hy)
        inv_t = wp.float64(1.0) / tilt
        nrm2d[ij * 3 + 0] = -hx * inv_t
        nrm2d[ij * 3 + 1] = -hy * inv_t
        nrm2d[ij * 3 + 2] = inv_t

    @wp.kernel
    def _curvature_lsq_kernel(height: wp.array(dtype=wp.float64),
                              coeff: wp.array(dtype=wp.float64),
                              out: wp.array(dtype=wp.float64),
                              nx: int, ny: int, radius: int):
        ij = wp.tid()
        if ij >= nx * ny:
            return
        i = ij / ny
        j = ij - i * ny
        acc3 = wp.float64(0.0)
        acc4 = wp.float64(0.0)
        width = 2 * radius + 1
        for di in range(-radius, radius + 1):
            ii = i + di
            if ii < 0:
                ii = 0
            elif ii >= nx:
                ii = nx - 1
            for dj in range(-radius, radius + 1):
                jj = j + dj
                if jj < 0:
                    jj = 0
                elif jj >= ny:
                    jj = ny - 1
                h = height[ii * ny + jj]
                base = (di + radius) * width + (dj + radius)
                acc3 += coeff[base * 6 + 3] * h
                acc4 += coeff[base * 6 + 4] * h
        out[ij] = -wp.float64(2.0) * (acc3 + acc4)

    @wp.kernel
    def _smooth_x_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                         nx: int, ny: int):
        i = wp.tid()
        if i >= nx:
            return
        for j in range(ny):
            if i == 0 or i == nx - 1:
                dst[i * ny + j] = src[i * ny + j]
            else:
                dst[i * ny + j] = wp.float64(0.5) * src[i * ny + j] + wp.float64(0.25) * (
                    src[(i + 1) * ny + j] + src[(i - 1) * ny + j])

    @wp.kernel
    def _smooth_y_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                         nx: int, ny: int, mirror_y: int):
        j = wp.tid()
        if j >= ny:
            return
        for i in range(nx):
            if j == 0:
                if mirror_y != 0 and ny >= 2:
                    dst[i * ny] = wp.float64(0.75) * src[i * ny] + wp.float64(0.25) * src[i * ny + 1]
                else:
                    dst[i * ny] = src[i * ny]
            elif j == ny - 1:
                dst[i * ny + j] = src[i * ny + j]
            else:
                dst[i * ny + j] = wp.float64(0.5) * src[i * ny + j] + wp.float64(0.25) * (
                    src[i * ny + j + 1] + src[i * ny + j - 1])

    @wp.kernel
    def _laplacian_3pt_neg_kernel(h: wp.array(dtype=wp.float64),
                                  out: wp.array(dtype=wp.float64),
                                  inv_dx2: wp.float64, inv_dy2: wp.float64,
                                  nx: int, ny: int):
        ij = wp.tid()
        if ij >= nx * ny:
            return
        i = ij / ny
        j = ij - i * ny
        im1 = wp.max(i - 1, 0)
        ip1 = wp.min(i + 1, nx - 1)
        jm1 = wp.max(j - 1, 0)
        jp1 = wp.min(j + 1, ny - 1)
        hc = h[ij]
        hxx = (h[ip1 * ny + j] - wp.float64(2.0) * hc + h[im1 * ny + j]) * inv_dx2
        hyy = (h[i * ny + jp1] - wp.float64(2.0) * hc + h[i * ny + jm1]) * inv_dy2
        out[ij] = -(hxx + hyy)

    @wp.kernel
    def _nonlinear_height_curv_kernel(h: wp.array(dtype=wp.float64),
                                      out: wp.array(dtype=wp.float64),
                                      steep: wp.array(dtype=wp.int32),
                                      has_steep: wp.array(dtype=wp.int32),
                                      inv_2dx: wp.float64, inv_2dy: wp.float64,
                                      inv_dx2: wp.float64, inv_dy2: wp.float64,
                                      inv_4dxdy: wp.float64,
                                      nx: int, ny: int, mirror_y: int):
        """Exact nonlinear mean curvature of height field H(x,y) + steep-slope flag.

        Computes:
            kappa = -((1+Hy^2)*Hxx + (1+Hx^2)*Hyy - 2*Hx*Hy*Hxy) / (1+Hx^2+Hy^2)^(3/2)
        with exact mirror symmetry at j=0 when mirror_y==1 (ghost j=-1 equals j=0).
        Columns with |grad H| > 1.0 (slope > 45 deg, e.g., deep keyhole walls) are
        flagged in ``steep`` so 3D normal-divergence curvature replaces the 2D graph.
        """
        ij = wp.tid()
        if ij >= nx * ny:
            return
        i = ij / ny
        j = ij - i * ny
        im1 = wp.max(i - 1, 0)
        ip1 = wp.min(i + 1, nx - 1)
        jm1 = wp.max(j - 1, 0)
        jp1 = wp.min(j + 1, ny - 1)
        hc = h[ij]
        h_xm = h[im1 * ny + j]
        h_xp = h[ip1 * ny + j]
        h_ym = h[i * ny + jm1]
        h_yp = h[i * ny + jp1]
        # Note: for mirror_y==1 at j==0, cell center is at +dy/2 so mirror ghost at -dy/2 equals j=0 (jm1==0).
        hx = (h_xp - h_xm) * inv_2dx
        hy = (h_yp - h_ym) * inv_2dy
        hxx = (h_xp - wp.float64(2.0) * hc + h_xm) * inv_dx2
        hyy = (h_yp - wp.float64(2.0) * hc + h_ym) * inv_dy2
        h_pp = h[ip1 * ny + jp1]
        h_pm = h[ip1 * ny + jm1]
        h_mp = h[im1 * ny + jp1]
        h_mm = h[im1 * ny + jm1]
        hxy = (h_pp - h_pm - h_mp + h_mm) * inv_4dxdy
        one = wp.float64(1.0)
        g2 = hx * hx + hy * hy
        den = one + g2
        num = (one + hy * hy) * hxx + (one + hx * hx) * hyy - wp.float64(2.0) * hx * hy * hxy
        out[ij] = -num / (den * wp.sqrt(den))
        if g2 > one:
            steep[ij] = int(1)
            has_steep[0] = int(1)
        else:
            steep[ij] = int(0)

    @wp.kernel
    def _main_height_and_overhang_kernel(
        phi: wp.array(dtype=wp.float64),
        h_main: wp.array(dtype=wp.float64),
        k_gap: wp.array(dtype=wp.int32),
        oh_raw: wp.array(dtype=wp.int32),
        has_oh: wp.array(dtype=wp.int32),
        nx: int,
        ny: int,
        nz: int,
        dz: wp.float64, threshold: wp.float64,
    ):
        ij = wp.tid()
        if ij >= nx * ny:
            return
        base = ij * nz
        seen_gap = int(0)
        kg = int(nz)
        h_acc = wp.float64(0.0)
        h_total = wp.float64(0.0)
        any_oh = int(0)
        for k in range(nz):
            idx = base + k
            val = phi[idx]
            h_total = h_total + val
            oh_raw[idx] = int(0)
            if seen_gap == 0:
                if val < threshold:
                    seen_gap = int(1)
                    kg = k
                else:
                    h_acc = h_acc + val
            else:
                if val >= threshold:
                    oh_raw[idx] = int(1)
                    any_oh = int(1)
        if any_oh != 0:
            h_main[ij] = h_acc * dz
            k_gap[ij] = kg
            has_oh[0] = int(1)
        else:
            h_main[ij] = h_total * dz
            k_gap[ij] = int(nz)

    @wp.kernel
    def _copy_f64_kernel(
        src: wp.array(dtype=wp.float64),
        dst: wp.array(dtype=wp.float64),
        n: int,
    ):
        tid = wp.tid()
        if tid < n:
            dst[tid] = src[tid]

    @wp.kernel
    def _smooth_phi_axis_kernel(
        src: wp.array(dtype=wp.float64),
        dst: wp.array(dtype=wp.float64),
        nx: int,
        ny: int,
        nz: int,
        axis: int,
        mirror_y: int,
    ):
        tid = wp.tid()
        nc = nx * ny * nz
        if tid >= nc:
            return
        i = tid // (ny * nz)
        rem = tid - i * (ny * nz)
        j = rem // nz
        k = rem - j * nz
        c = src[tid]
        out = c
        if axis == 0:
            if nx >= 3 and i > 0 and i < nx - 1:
                stride = ny * nz
                out = wp.float64(0.5) * c + wp.float64(0.25) * (src[tid + stride] + src[tid - stride])
        elif axis == 1:
            if ny >= 2:
                if ny >= 3 and j > 0 and j < ny - 1:
                    out = wp.float64(0.5) * c + wp.float64(0.25) * (src[tid + nz] + src[tid - nz])
                elif j == 0 and mirror_y == 1:
                    out = wp.float64(0.75) * c + wp.float64(0.25) * src[tid + nz]
        else:
            if nz >= 3 and k > 0 and k < nz - 1:
                out = wp.float64(0.5) * c + wp.float64(0.25) * (src[tid + 1] + src[tid - 1])
        dst[tid] = out

    @wp.kernel
    def _normal_from_phi_3d_kernel(
        phi_s: wp.array(dtype=wp.float64),
        n3x: wp.array(dtype=wp.float64),
        n3y: wp.array(dtype=wp.float64),
        n3z: wp.array(dtype=wp.float64),
        nx: int,
        ny: int,
        nz: int,
        inv_2dx: wp.float64,
        inv_2dy: wp.float64,
        inv_2dz: wp.float64,
        thresh: wp.float64,
    ):
        tid = wp.tid()
        nc = nx * ny * nz
        if tid >= nc:
            return
        i = tid // (ny * nz)
        rem = tid - i * (ny * nz)
        j = rem // nz
        k = rem - j * nz
        im = wp.max(0, i - 1)
        ip = wp.min(nx - 1, i + 1)
        jm = wp.max(0, j - 1)
        jp = wp.min(ny - 1, j + 1)
        km = wp.max(0, k - 1)
        kp = wp.min(nz - 1, k + 1)
        nyz = ny * nz
        gx = (phi_s[ip * nyz + j * nz + k] - phi_s[im * nyz + j * nz + k]) * inv_2dx
        gy = (phi_s[i * nyz + jp * nz + k] - phi_s[i * nyz + jm * nz + k]) * inv_2dy
        gz = (phi_s[i * nyz + j * nz + kp] - phi_s[i * nyz + j * nz + km]) * inv_2dz
        gmag = wp.sqrt(gx * gx + gy * gy + gz * gz)
        if gmag > thresh:
            inv_g = wp.float64(1.0) / gmag
            n3x[tid] = gx * inv_g
            n3y[tid] = gy * inv_g
            n3z[tid] = gz * inv_g
        else:
            n3x[tid] = wp.float64(0.0)
            n3y[tid] = wp.float64(0.0)
            n3z[tid] = wp.float64(0.0)

    @wp.kernel
    def _kappa_from_normal_3d_kernel(
        n3x: wp.array(dtype=wp.float64),
        n3y: wp.array(dtype=wp.float64),
        n3z: wp.array(dtype=wp.float64),
        k3_3d: wp.array(dtype=wp.float64),
        nx: int,
        ny: int,
        nz: int,
        inv_2dx: wp.float64,
        inv_2dy: wp.float64,
        inv_2dz: wp.float64,
        lim: wp.float64,
        mirror_y: int,
    ):
        tid = wp.tid()
        nc = nx * ny * nz
        if tid >= nc:
            return
        i = tid // (ny * nz)
        rem = tid - i * (ny * nz)
        j = rem // nz
        k = rem - j * nz
        im = wp.max(0, i - 1)
        ip = wp.min(nx - 1, i + 1)
        jm = wp.max(0, j - 1)
        jp = wp.min(ny - 1, j + 1)
        km = wp.max(0, k - 1)
        kp = wp.min(nz - 1, k + 1)
        nyz = ny * nz
        dnx = (n3x[ip * nyz + j * nz + k] - n3x[im * nyz + j * nz + k]) * inv_2dx
        dny = wp.float64(0.0)
        if mirror_y == 1 and j == 0 and ny >= 2:
            dny = (n3y[i * nyz + nz + k] + n3y[tid]) * inv_2dy
        else:
            dny = (n3y[i * nyz + jp * nz + k] - n3y[i * nyz + jm * nz + k]) * inv_2dy
        dnz = (n3z[i * nyz + j * nz + kp] - n3z[i * nyz + j * nz + km]) * inv_2dz
        kv = -(dnx + dny + dnz)
        k3_3d[tid] = wp.min(lim, wp.max(-lim, kv))

    @wp.kernel
    def _apply_overhang_halo_kernel(
        oh_raw: wp.array(dtype=wp.int32),
        k_gap: wp.array(dtype=wp.int32),
        k3_3d: wp.array(dtype=wp.float64),
        k3_out: wp.array(dtype=wp.float64),
        nx: int,
        ny: int,
        nz: int,
    ):
        tid = wp.tid()
        nc = nx * ny * nz
        if tid >= nc:
            return
        i = tid // (ny * nz)
        rem = tid - i * (ny * nz)
        j = rem // nz
        k = rem - j * nz
        ij = i * ny + j
        if k < k_gap[ij]:
            return
        nyz = ny * nz
        halo = oh_raw[tid]
        if i > 0:
            halo = halo + oh_raw[(i - 1) * nyz + j * nz + k]
        if i + 1 < nx:
            halo = halo + oh_raw[(i + 1) * nyz + j * nz + k]
        if j > 0:
            halo = halo + oh_raw[i * nyz + (j - 1) * nz + k]
        if j + 1 < ny:
            halo = halo + oh_raw[i * nyz + (j + 1) * nz + k]
        if k > 0:
            halo = halo + oh_raw[i * nyz + j * nz + (k - 1)]
        if k + 1 < nz:
            halo = halo + oh_raw[i * nyz + j * nz + (k + 1)]
        if halo > 0:
            k3_out[tid] = k3_3d[tid]

    @wp.kernel
    def _apply_steep_halo_kernel(
        steep: wp.array(dtype=wp.int32),
        k3_3d: wp.array(dtype=wp.float64),
        k3_out: wp.array(dtype=wp.float64),
        nx: int,
        ny: int,
        nz: int,
    ):
        tid = wp.tid()
        nc = nx * ny * nz
        if tid >= nc:
            return
        i = tid // (ny * nz)
        rem = tid - i * (ny * nz)
        j = rem // nz
        ij = i * ny + j
        st = steep[ij]
        if i > 0:
            st = st + steep[(i - 1) * ny + j]
        if i + 1 < nx:
            st = st + steep[(i + 1) * ny + j]
        if j > 0:
            st = st + steep[i * ny + (j - 1)]
        if j + 1 < ny:
            st = st + steep[i * ny + (j + 1)]
        if st > 0:
            k3_out[tid] = k3_3d[tid]

    @wp.kernel
    def _clip_kernel(a: wp.array(dtype=wp.float64), nx: int, ny: int, lim: wp.float64):
        ij = wp.tid()
        if ij < nx * ny:
            a[ij] = wp.clamp(a[ij], -lim, lim)

    @wp.kernel
    def _broadcast_kappa_kernel(k2: wp.array(dtype=wp.float64), k3: wp.array(dtype=wp.float64),
                                nx: int, ny: int, nz: int):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        ij = idx / nz
        k3[idx] = k2[ij]

    @wp.kernel
    def _csf_face_kernel(phi: wp.array(dtype=wp.float64), kappa: wp.array(dtype=wp.float64),
                         left: wp.array(dtype=wp.int32), right: wp.array(dtype=wp.int32),
                         dist: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                         sigma: wp.float64, n: int):
        f = wp.tid()
        if f >= n:
            return
        kf = wp.float64(0.5) * (kappa[left[f]] + kappa[right[f]])
        gphi = (phi[right[f]] - phi[left[f]]) / dist[f]
        out[f] = sigma * kf * gphi

    @wp.kernel
    def _cell_grad_faces(phi: wp.array(dtype=wp.float64),
                         left: wp.array(dtype=wp.int32), right: wp.array(dtype=wp.int32),
                         area: wp.array(dtype=wp.float64), normal_x: wp.array(dtype=wp.float64),
                         normal_y: wp.array(dtype=wp.float64), normal_z: wp.array(dtype=wp.float64),
                         gx: wp.array(dtype=wp.float64), gy: wp.array(dtype=wp.float64),
                         gz: wp.array(dtype=wp.float64), n: int):
        f = wp.tid()
        if f >= n:
            return
        pf = wp.float64(0.5) * (phi[left[f]] + phi[right[f]])
        c = area[f] * pf
        cx = c * normal_x[f]
        cy = c * normal_y[f]
        cz = c * normal_z[f]
        wp.atomic_add(gx, left[f], cx)
        wp.atomic_add(gy, left[f], cy)
        wp.atomic_add(gz, left[f], cz)
        wp.atomic_add(gx, right[f], -cx)
        wp.atomic_add(gy, right[f], -cy)
        wp.atomic_add(gz, right[f], -cz)

    @wp.kernel
    def _cell_grad_bc(phi: wp.array(dtype=wp.float64),
                      bc_cell: wp.array(dtype=wp.int32), bc_area: wp.array(dtype=wp.float64),
                      bc_nx: wp.array(dtype=wp.float64), bc_ny: wp.array(dtype=wp.float64),
                      bc_nz: wp.array(dtype=wp.float64),
                      gx: wp.array(dtype=wp.float64), gy: wp.array(dtype=wp.float64),
                      gz: wp.array(dtype=wp.float64), n: int):
        f = wp.tid()
        if f >= n:
            return
        c = bc_area[f] * phi[bc_cell[f]]
        wp.atomic_add(gx, bc_cell[f], c * bc_nx[f])
        wp.atomic_add(gy, bc_cell[f], c * bc_ny[f])
        wp.atomic_add(gz, bc_cell[f], c * bc_nz[f])

    @wp.kernel
    def _cell_grad_norm(gx: wp.array(dtype=wp.float64), gy: wp.array(dtype=wp.float64),
                        gz: wp.array(dtype=wp.float64), volume: wp.array(dtype=wp.float64),
                        out: wp.array(dtype=wp.float64), n: int):
        i = wp.tid()
        if i < n:
            inv = wp.float64(1.0) / volume[i]
            out[i * 3 + 0] = gx[i] * inv
            out[i * 3 + 1] = gy[i] * inv
            out[i * 3 + 2] = gz[i] * inv

    @wp.kernel
    def _mu_cap_kernel(phi: wp.array(dtype=wp.float64), grad: wp.array(dtype=wp.float64),
                       out: wp.array(dtype=wp.float64), theta: wp.float64,
                       dt: wp.float64, sigma: wp.float64, threshold: wp.float64, n: int):
        i = wp.tid()
        if i < n:
            gx = grad[i * 3 + 0]; gy = grad[i * 3 + 1]; gz = grad[i * 3 + 2]
            mag = wp.sqrt(gx * gx + gy * gy + gz * gz)
            if phi[i] >= threshold and mag > wp.float64(1e-6):
                out[i] = theta * dt * sigma * mag
            else:
                out[i] = wp.float64(0.0)

    # -----------------------------------------------------------------------
    # Marangoni CSF GPU kernels (matching step.marangoni_csf_faces exactly)
    # -----------------------------------------------------------------------

    @wp.kernel
    def _mag_weighted_kernel(gP: wp.array(dtype=wp.float64), phi: wp.array(dtype=wp.float64),
                             out: wp.array(dtype=wp.float64), n: int):
        i = wp.tid()
        if i < n:
            gx = gP[i * 3 + 0]; gy = gP[i * 3 + 1]; gz = gP[i * 3 + 2]
            out[i] = wp.sqrt(gx * gx + gy * gy + gz * gz) * phi[i]

    @wp.kernel
    def _mag_density_3d_kernel(gP: wp.array(dtype=wp.float64), phi: wp.array(dtype=wp.float64),
                               out: wp.array(dtype=wp.float64),
                               rho_l: wp.float64, rho_g: wp.float64, n: int):
        i = wp.tid()
        if i < n:
            pv = phi[i]
            if pv >= wp.float64(1.0) / wp.float64(100.0):
                gx = gP[i * 3 + 0]; gy = gP[i * 3 + 1]; gz = gP[i * 3 + 2]
                rho_c = rho_g + (rho_l - rho_g) * pv
                scale_rho = (wp.float64(2.0) * rho_c) / (rho_l + rho_g)
                out[i] = wp.sqrt(gx * gx + gy * gy + gz * gz) * scale_rho
            else:
                out[i] = wp.float64(0.0)

    @wp.kernel
    def _col_norm_z_kernel(mag3: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int,
                           dz: wp.float64):
        ij = wp.tid()
        if ij >= nx * ny:
            return
        base = ij * nz
        s = wp.float64(0.0)
        for k in range(nz):
            s += mag3[base + k]
        col = s * dz
        if col > wp.float64(1e-12):
            inv_c = wp.float64(1.0) / col
            for k in range(nz):
                mag3[base + k] = mag3[base + k] * inv_c

    @wp.kernel
    def _smooth3d_x_keep_bc_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                                   nx: int, ny: int, nz: int):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        if i == 0 or i == nx - 1:
            dst[idx] = src[idx]
        else:
            stride = ny * nz
            dst[idx] = wp.float64(0.5) * src[idx] + wp.float64(0.25) * (src[idx + stride] + src[idx - stride])

    @wp.kernel
    def _smooth3d_y_keep_bc_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                                   nx: int, ny: int, nz: int):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        if j == 0 or j == ny - 1:
            dst[idx] = src[idx]
        else:
            dst[idx] = wp.float64(0.5) * src[idx] + wp.float64(0.25) * (src[idx + nz] + src[idx - nz])

    @wp.kernel
    def _liq_gate_kernel(mag3: wp.array(dtype=wp.float64), fl: wp.array(dtype=wp.float64),
                         liq_lo: wp.float64, n: int):
        i = wp.tid()
        if i < n:
            t = wp.clamp((fl[i] - liq_lo) / (wp.float64(1.0) / wp.float64(10.0)), wp.float64(0.0), wp.float64(1.0))
            mag3[i] = mag3[i] * (t * t * (wp.float64(3.0) - wp.float64(2.0) * t))

    @wp.kernel
    def _marangoni_cell_force_3d_kernel(gT: wp.array(dtype=wp.float64),
                                        n3x: wp.array(dtype=wp.float64),
                                        n3y: wp.array(dtype=wp.float64),
                                        n3z: wp.array(dtype=wp.float64),
                                        mag: wp.array(dtype=wp.float64),
                                        out: wp.array(dtype=wp.float64),
                                        dgamma_dT: wp.float64,
                                        n: int):
        idx = wp.tid()
        if idx >= n:
            return
        tx = gT[idx * 3 + 0]; ty = gT[idx * 3 + 1]; tz = gT[idx * 3 + 2]
        nxv = n3x[idx]; nyv = n3y[idx]; nzv = n3z[idx]
        gdotn = tx * nxv + ty * nyv + tz * nzv
        scale = dgamma_dT * mag[idx]
        out[idx * 3 + 0] = scale * (tx - nxv * gdotn)
        out[idx * 3 + 1] = scale * (ty - nyv * gdotn)
        out[idx * 3 + 2] = scale * (tz - nzv * gdotn)

    @wp.kernel
    def _marangoni_cell_force_kernel(gT: wp.array(dtype=wp.float64),
                                     gP: wp.array(dtype=wp.float64),
                                     nrm2d: wp.array(dtype=wp.float64),
                                     mag: wp.array(dtype=wp.float64),
                                     out: wp.array(dtype=wp.float64),
                                     dgamma_dT: wp.float64,
                                     use_height: int,
                                     nx: int, ny: int, nz: int):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        tx = gT[idx * 3 + 0]; ty = gT[idx * 3 + 1]; tz = gT[idx * 3 + 2]
        if use_height == 1:
            ij = idx / nz
            nxv = nrm2d[ij * 3 + 0]; nyv = nrm2d[ij * 3 + 1]; nzv = nrm2d[ij * 3 + 2]
        else:
            px = gP[idx * 3 + 0]; py = gP[idx * 3 + 1]; pz = gP[idx * 3 + 2]
            pmag = wp.max(wp.sqrt(px * px + py * py + pz * pz), wp.float64(1e-30))
            nxv = px / pmag; nyv = py / pmag; nzv = pz / pmag
        gdotn = tx * nxv + ty * nyv + tz * nzv
        scale = dgamma_dT * mag[idx]
        out[idx * 3 + 0] = scale * (tx - nxv * gdotn)
        out[idx * 3 + 1] = scale * (ty - nyv * gdotn)
        out[idx * 3 + 2] = scale * (tz - nzv * gdotn)

    @wp.kernel
    def _smooth_vec3_axis_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                                 axis: int, nx: int, ny: int, nz: int):
        """Edge-padded [1,2,1]/4 smoothing of (nx, ny, nz, 3) along axis (matches step._smooth_vec3)."""
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        if axis == 0:
            im = i - 1
            if im < 0:
                im = 0
            ip = i + 1
            if ip >= nx:
                ip = nx - 1
            lm = (im * ny + j) * nz + k
            lp = (ip * ny + j) * nz + k
        elif axis == 1:
            jm = j - 1
            if jm < 0:
                jm = 0
            jp = j + 1
            if jp >= ny:
                jp = ny - 1
            lm = (i * ny + jm) * nz + k
            lp = (i * ny + jp) * nz + k
        else:
            km = k - 1
            if km < 0:
                km = 0
            kp = k + 1
            if kp >= nz:
                kp = nz - 1
            lm = (i * ny + j) * nz + km
            lp = (i * ny + j) * nz + kp
        dst[idx * 3 + 0] = wp.float64(0.25) * (src[lm * 3 + 0] + wp.float64(2.0) * src[idx * 3 + 0] + src[lp * 3 + 0])
        dst[idx * 3 + 1] = wp.float64(0.25) * (src[lm * 3 + 1] + wp.float64(2.0) * src[idx * 3 + 1] + src[lp * 3 + 1])
        dst[idx * 3 + 2] = wp.float64(0.25) * (src[lm * 3 + 2] + wp.float64(2.0) * src[idx * 3 + 2] + src[lp * 3 + 2])

    @wp.kernel
    def _cell_to_faces_axis_kernel(f_cell: wp.array(dtype=wp.float64),
                                   f_face: wp.array(dtype=wp.float64),
                                   axis: int, nx: int, ny: int, nz: int):
        """Matches step.cell_to_faces on a uniform structured grid."""
        fid = wp.tid()
        if axis == 0:
            if fid >= (nx + 1) * ny * nz:
                return
            i = fid / (ny * nz)
            rem = fid - i * ny * nz
            j = rem / nz
            k = rem - j * nz
            if i == 0:
                c = (0 * ny + j) * nz + k
                f_face[fid] = f_cell[c * 3 + 0]
            elif i == nx:
                c = ((nx - 1) * ny + j) * nz + k
                f_face[fid] = f_cell[c * 3 + 0]
            else:
                cl = ((i - 1) * ny + j) * nz + k
                cr = (i * ny + j) * nz + k
                f_face[fid] = wp.float64(0.5) * (f_cell[cl * 3 + 0] + f_cell[cr * 3 + 0])
        elif axis == 1:
            if fid >= nx * (ny + 1) * nz:
                return
            i = fid / ((ny + 1) * nz)
            rem = fid - i * (ny + 1) * nz
            j = rem / nz
            k = rem - j * nz
            if j == 0:
                c = (i * ny + 0) * nz + k
                f_face[fid] = f_cell[c * 3 + 1]
            elif j == ny:
                c = (i * ny + (ny - 1)) * nz + k
                f_face[fid] = f_cell[c * 3 + 1]
            else:
                cl = (i * ny + (j - 1)) * nz + k
                cr = (i * ny + j) * nz + k
                f_face[fid] = wp.float64(0.5) * (f_cell[cl * 3 + 1] + f_cell[cr * 3 + 1])
        else:
            if fid >= nx * ny * (nz + 1):
                return
            i = fid / (ny * (nz + 1))
            rem = fid - i * ny * (nz + 1)
            j = rem / (nz + 1)
            k = rem - j * (nz + 1)
            if k == 0:
                c = (i * ny + j) * nz + 0
                f_face[fid] = f_cell[c * 3 + 2]
            elif k == nz:
                c = (i * ny + j) * nz + (nz - 1)
                f_face[fid] = f_cell[c * 3 + 2]
            else:
                cl = (i * ny + j) * nz + (k - 1)
                cr = (i * ny + j) * nz + k
                f_face[fid] = wp.float64(0.5) * (f_cell[cl * 3 + 2] + f_cell[cr * 3 + 2])

    @wp.kernel
    def _clamp_max_scalar_kernel(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                                 tmax: wp.float64, n: int):
        i = wp.tid()
        if i < n:
            v = src[i]
            if v > tmax:
                v = tmax
            dst[i] = v


_PSEUDO_CACHE: dict = {}
_MESH_CACHE: dict = {}
_FORCES_BUF_CACHE: dict = {}


def _pseudo(shape, radius, dx, dy):
    key = (shape, radius, dx, dy)
    if key in _PSEUDO_CACHE:
        return _PSEUDO_CACHE[key]
    offsets = [(di, dj) for di in range(-radius, radius + 1)
               for dj in range(-radius, radius + 1)]
    design = np.array([[1.0, di * dx, dj * dy,
                        (di * dx) ** 2, (dj * dy) ** 2, (di * dx) * (dj * dy)]
                       for di, dj in offsets], dtype=np.float64)
    pseudo = np.linalg.pinv(design)
    flat = np.ascontiguousarray(pseudo.T)
    wp_arr = wp.from_numpy(flat.ravel(), dtype=wp.float64, device=_DEV) if WARP_AVAILABLE else flat
    _PSEUDO_CACHE[key] = wp_arr
    return wp_arr


def _get_mesh_cache(mesh):
    key = id(mesh)
    entry = _MESH_CACHE.get(key)
    if entry is not None and entry["mesh_ref"] is mesh:
        return entry
    nrm = np.ascontiguousarray(mesh.normal, dtype=np.float64)
    bc = np.ascontiguousarray(mesh.bc_normal, dtype=np.float64)
    n = mesh.n_cells
    entry = {
        "mesh_ref": mesh,
        "left": wp.from_numpy(np.ascontiguousarray(mesh.left, dtype=np.int32), device=_DEV),
        "right": wp.from_numpy(np.ascontiguousarray(mesh.right, dtype=np.int32), device=_DEV),
        "dist": wp.from_numpy(np.ascontiguousarray(mesh.dist, dtype=np.float64), device=_DEV),
        "area": wp.from_numpy(np.ascontiguousarray(mesh.area, dtype=np.float64), device=_DEV),
        "nx": wp.from_numpy(np.ascontiguousarray(nrm[:, 0]), device=_DEV),
        "ny": wp.from_numpy(np.ascontiguousarray(nrm[:, 1]), device=_DEV),
        "nz": wp.from_numpy(np.ascontiguousarray(nrm[:, 2]), device=_DEV),
        "bc_cell": wp.from_numpy(np.ascontiguousarray(mesh.bc_cell, dtype=np.int32), device=_DEV),
        "bc_area": wp.from_numpy(np.ascontiguousarray(mesh.bc_area, dtype=np.float64), device=_DEV),
        "bc_nx": wp.from_numpy(np.ascontiguousarray(bc[:, 0]), device=_DEV),
        "bc_ny": wp.from_numpy(np.ascontiguousarray(bc[:, 1]), device=_DEV),
        "bc_nz": wp.from_numpy(np.ascontiguousarray(bc[:, 2]), device=_DEV),
        "volume": wp.from_numpy(np.ascontiguousarray(mesh.volume, dtype=np.float64), device=_DEV),
        "gx": wp.zeros(n, dtype=wp.float64, device=_DEV),
        "gy": wp.zeros(n, dtype=wp.float64, device=_DEV),
        "gz": wp.zeros(n, dtype=wp.float64, device=_DEV),
        "scalar_in": wp.zeros(n, dtype=wp.float64, device=_DEV),
        "grad_a": wp.zeros(n * 3, dtype=wp.float64, device=_DEV),
        "grad_b": wp.zeros(n * 3, dtype=wp.float64, device=_DEV),
        "csf_out": wp.zeros(mesh.n_faces, dtype=wp.float64, device=_DEV),
        "mu_out": wp.zeros(n, dtype=wp.float64, device=_DEV),
    }
    _MESH_CACHE[key] = entry
    return entry


def _get_forces_buffers(nx: int, ny: int, nz: int):
    key = (nx, ny, nz)
    buf = _FORCES_BUF_CACHE.get(key)
    if buf is not None:
        return buf
    nc = nx * ny * nz
    nxy = nx * ny
    buf = {
        "phi": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "temp": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "fl": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "height": wp.zeros(nxy, dtype=wp.float64, device=_DEV),
        "nrm2d": wp.zeros(nxy * 3, dtype=wp.float64, device=_DEV),
        "k2_a": wp.zeros(nxy, dtype=wp.float64, device=_DEV),
        "k2_b": wp.zeros(nxy, dtype=wp.float64, device=_DEV),
        "k3": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "k_gap": wp.zeros(nxy, dtype=wp.int32, device=_DEV),
        "oh_raw": wp.zeros(nc, dtype=wp.int32, device=_DEV),
        "has_oh": wp.zeros(1, dtype=wp.int32, device=_DEV),
        "steep": wp.zeros(nxy, dtype=wp.int32, device=_DEV),
        "has_steep": wp.zeros(1, dtype=wp.int32, device=_DEV),
        "phi_sa": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "phi_sb": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "n3x": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "n3y": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "n3z": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "k3_3d": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "mag_a": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "mag_b": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "vec_a": wp.zeros(nc * 3, dtype=wp.float64, device=_DEV),
        "vec_b": wp.zeros(nc * 3, dtype=wp.float64, device=_DEV),
        "fx": wp.zeros((nx + 1) * ny * nz, dtype=wp.float64, device=_DEV),
        "fy": wp.zeros(nx * (ny + 1) * nz, dtype=wp.float64, device=_DEV),
        "fz": wp.zeros(nx * ny * (nz + 1), dtype=wp.float64, device=_DEV),
    }
    _FORCES_BUF_CACHE[key] = buf
    return buf


def _cell_gradient_device(mesh, f_w, out_w):
    mc = _get_mesh_cache(mesh)
    mc["gx"].zero_()
    mc["gy"].zero_()
    mc["gz"].zero_()
    wp.launch(_cell_grad_faces, dim=mesh.n_faces,
              inputs=[f_w, mc["left"], mc["right"], mc["area"],
                      mc["nx"], mc["ny"], mc["nz"],
                      mc["gx"], mc["gy"], mc["gz"], mesh.n_faces],
              device=_DEV)
    if mesh.bc_cell.size > 0:
        wp.launch(_cell_grad_bc, dim=mesh.bc_cell.size,
                  inputs=[f_w, mc["bc_cell"], mc["bc_area"],
                          mc["bc_nx"], mc["bc_ny"], mc["bc_nz"],
                          mc["gx"], mc["gy"], mc["gz"], mesh.bc_cell.size],
                  device=_DEV)
    wp.launch(_cell_grad_norm, dim=mesh.n_cells,
              inputs=[mc["gx"], mc["gy"], mc["gz"], mc["volume"], out_w, mesh.n_cells],
              device=_DEV)
    return out_w


def curvature_lsq_warp(phi3: np.ndarray, dx: float, dy: float, dz: float,
                       radius: int = 2) -> np.ndarray:
    if not WARP_AVAILABLE:
        from .curvature import curvature_lsq
        return curvature_lsq(phi3, dx, dy, dz, radius)
    phi3 = np.ascontiguousarray(phi3, dtype=np.float64)
    nx, ny, nz = phi3.shape
    buf = _get_forces_buffers(nx, ny, nz)
    wp.copy(buf["phi"], wp.from_numpy(phi3.ravel(), device="cpu"))
    wp.launch(_surface_height_kernel, dim=nx * ny,
              inputs=[buf["phi"], buf["height"], nx, ny, nz, wp.float64(dz)], device=_DEV)
    coeff = _pseudo((nx, ny), radius, dx, dy)
    wp.launch(_curvature_lsq_kernel, dim=nx * ny,
              inputs=[buf["height"], coeff, buf["k2_a"], nx, ny, radius], device=_DEV)
    return buf["k2_a"].numpy().reshape(nx, ny)


def smooth_clip_kappa_warp(kappa2d: np.ndarray, dx: float, nz: int,
                           passes: int = 2, mirror_y: bool = False) -> np.ndarray:
    k = np.ascontiguousarray(kappa2d, dtype=np.float64)
    if not WARP_AVAILABLE:
        from .curvature import _smooth_2d_step
        k = _smooth_2d_step(k, passes, mirror_y=mirror_y)
        return np.repeat(np.clip(k, -1.0 / dx, 1.0 / dx)[:, :, None], nz, axis=2)
    nx, ny = k.shape
    buf = _get_forces_buffers(nx, ny, nz)
    a = buf["k2_a"]
    b = buf["k2_b"]
    mir_flag = 1 if mirror_y else 0
    wp.copy(a, wp.from_numpy(k.ravel(), device="cpu"))
    for _ in range(passes):
        wp.launch(_smooth_x_kernel, dim=nx, inputs=[a, b, nx, ny], device=_DEV)
        a, b = b, a
        wp.launch(_smooth_y_kernel, dim=ny, inputs=[a, b, nx, ny, mir_flag], device=_DEV)
        a, b = b, a
    wp.launch(_clip_kernel, dim=nx * ny,
              inputs=[a, nx, ny, wp.float64(1.0 / dx)], device=_DEV)
    wp.launch(_broadcast_kappa_kernel, dim=nx * ny * nz,
              inputs=[a, buf["k3"], nx, ny, nz], device=_DEV)
    return buf["k3"].numpy().reshape(nx, ny, nz)


def curvature_psd_warp(phi3: np.ndarray, dx: float, dy: float, dz: float,
                       pre: int = 1, post: int = 2, mirror_y: bool = False) -> np.ndarray:
    """GPU Warp implementation of ``curvature.curvature_psd`` (exact FP64 parity)."""
    if not WARP_AVAILABLE:
        from .curvature import curvature_psd
        return curvature_psd(phi3, dx, dy, dz, pre=pre, post=post, mirror_y=mirror_y)
    phi3 = np.ascontiguousarray(phi3, dtype=np.float64)
    nx, ny, nz = phi3.shape
    buf = _get_forces_buffers(nx, ny, nz)
    wp.copy(buf["phi"], wp.from_numpy(phi3.ravel(), device="cpu"))
    wp.launch(_surface_height_kernel, dim=nx * ny,
              inputs=[buf["phi"], buf["height"], nx, ny, nz, wp.float64(dz)], device=_DEV)
    a = buf["height"]
    b = buf["k2_b"]
    mir_flag = 1 if mirror_y else 0
    for _ in range(max(0, int(pre))):
        wp.launch(_smooth_x_kernel, dim=nx, inputs=[a, b, nx, ny], device=_DEV)
        a, b = b, a
        wp.launch(_smooth_y_kernel, dim=ny, inputs=[a, b, nx, ny, mir_flag], device=_DEV)
        a, b = b, a
    out = b
    wp.launch(_laplacian_3pt_neg_kernel, dim=nx * ny,
              inputs=[a, out, wp.float64(1.0 / (dx * dx)), wp.float64(1.0 / (dy * dy)), nx, ny], device=_DEV)
    a = out
    b = buf["k2_a"] if out is buf["k2_b"] else buf["k2_b"]
    for _ in range(max(0, int(post))):
        wp.launch(_smooth_x_kernel, dim=nx, inputs=[a, b, nx, ny], device=_DEV)
        a, b = b, a
        wp.launch(_smooth_y_kernel, dim=ny, inputs=[a, b, nx, ny, mir_flag], device=_DEV)
        a, b = b, a
    return a.numpy().reshape(nx, ny)


def curvature_psd_hybrid_warp(phi3: np.ndarray, dx: float, dy: float, dz: float,
                              pre: int = 1, post: int = 2, mirror_y: bool = False,
                              mode: str | None = None, radius: int = 2) -> np.ndarray:
    """Warp GPU hybrid curvature: 2D main-pool height curvature + 3D overhang droplet curvature."""
    p = np.ascontiguousarray(phi3, dtype=np.float64)
    nx, ny, nz = p.shape
    buf = _get_forces_buffers(nx, ny, nz)
    buf["phi"].assign(p.reshape(-1))
    curvature_device(
        buf["phi"], buf["k3"], dx, dy, dz, nx, ny, nz,
        radius=radius, passes=post, mode=mode, mirror_y=mirror_y,
        hybrid_3d=True, pre=pre,
    )
    return buf["k3"].numpy().reshape(nx, ny, nz)


def csf_force_warp(mesh, phi: np.ndarray, kappa: np.ndarray, sigma: float) -> np.ndarray:
    if not WARP_AVAILABLE:
        from .csf import csf_force
        return csf_force(mesh, phi, kappa, sigma)
    mc = _get_mesh_cache(mesh)
    phi_w = wp.from_numpy(np.ascontiguousarray(phi, dtype=np.float64).ravel(), device=_DEV)
    kap_w = wp.from_numpy(np.ascontiguousarray(kappa, dtype=np.float64).ravel(), device=_DEV)
    wp.launch(_csf_face_kernel, dim=mesh.n_faces,
              inputs=[phi_w, kap_w, mc["left"], mc["right"], mc["dist"],
                      mc["csf_out"], wp.float64(sigma), mesh.n_faces],
              device=_DEV)
    return mc["csf_out"].numpy()


def cell_gradient_warp(mesh, field: np.ndarray) -> np.ndarray:
    field = np.ascontiguousarray(field, dtype=np.float64).ravel()
    if not WARP_AVAILABLE:
        from .operators import cell_gradient
        return cell_gradient(mesh, field)
    mc = _get_mesh_cache(mesh)
    wp.copy(mc["scalar_in"], wp.from_numpy(field, device="cpu"))
    _cell_gradient_device(mesh, mc["scalar_in"], mc["grad_a"])
    return mc["grad_a"].numpy().reshape(mesh.n_cells, 3)


def hysing_mu_cap_warp(mesh, phi3: np.ndarray, theta: float, dt: float,
                       sigma: float) -> np.ndarray:
    if not WARP_AVAILABLE:
        from .operators import cell_gradient
        shape = phi3.shape
        gP = cell_gradient(mesh, np.ascontiguousarray(phi3, dtype=np.float64).ravel())
        grad_phi_mag = np.sqrt((gP * gP).sum(axis=1)).reshape(shape)
        iface_mask = (phi3 >= void_threshold()) & (grad_phi_mag > 1e-6)
        return np.where(iface_mask, theta * dt * sigma * grad_phi_mag, 0.0)
    shape = phi3.shape
    mc = _get_mesh_cache(mesh)
    phi_flat = np.ascontiguousarray(phi3, dtype=np.float64).ravel()
    wp.copy(mc["scalar_in"], wp.from_numpy(phi_flat, device="cpu"))
    _cell_gradient_device(mesh, mc["scalar_in"], mc["grad_a"])
    wp.launch(_mu_cap_kernel, dim=mesh.n_cells,
              inputs=[mc["scalar_in"], mc["grad_a"], mc["mu_out"],
                      wp.float64(theta), wp.float64(dt), wp.float64(sigma), wp.float64(void_threshold()), mesh.n_cells],
              device=_DEV)
    return mc["mu_out"].numpy().reshape(shape)


def marangoni_csf_faces_warp(mesh, temperature, phi, params, geom: dict,
                             mag_smooth: int = 1, liquid_fraction=None,
                             liq_lo: float = 0.90, grad_smooth: int = 0,
                             grad_tmax=None, normal_from: str = "phi",
                             force_smooth: int = 0, mode_3d: bool | None = None,
                             rho_l: float = 4405.0, rho_g: float = 15.0,
                             mirror_y: bool = False, normal_smooth_passes: int = 2):
    """GPU Warp implementation of ``step.marangoni_csf_faces`` (exact FP64 parity)."""
    if mode_3d is None:
        mode_3d = (os.environ.get("LPBF_MARANGONI_3D", "0").strip() == "1")
    if not WARP_AVAILABLE:
        from .step import marangoni_csf_faces
        return marangoni_csf_faces(
            mesh, temperature, phi, params, geom,
            mag_smooth=mag_smooth, liquid_fraction=liquid_fraction,
            liq_lo=liq_lo, grad_smooth=grad_smooth, grad_tmax=grad_tmax,
            normal_from=normal_from, force_smooth=force_smooth,
            mode_3d=mode_3d, rho_l=rho_l, rho_g=rho_g,
            mirror_y=mirror_y, normal_smooth_passes=normal_smooth_passes,
        )
    nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
    dx, dy, dz = float(geom["dx"]), float(geom["dy"]), float(geom["dz"])
    nc = nx * ny * nz

    T3 = np.ascontiguousarray(temperature, dtype=np.float64).reshape(nx, ny, nz)
    if grad_tmax:
        T3 = np.minimum(T3, float(grad_tmax))
    P3 = np.ascontiguousarray(phi, dtype=np.float64).reshape(nx, ny, nz)

    mc = _get_mesh_cache(mesh)
    buf = _get_forces_buffers(nx, ny, nz)

    wp.copy(buf["temp"], wp.from_numpy(T3.ravel(), device="cpu"))
    wp.copy(buf["phi"], wp.from_numpy(P3.ravel(), device="cpu"))
    fl_w = None
    if liquid_fraction is not None:
        fl3 = np.ascontiguousarray(liquid_fraction, dtype=np.float64).reshape(nc)
        wp.copy(buf["fl"], wp.from_numpy(fl3, device="cpu"))
        fl_w = buf["fl"]

    fx_w, fy_w, fz_w = marangoni_csf_faces_device(
        mesh, buf["temp"], buf["phi"], fl_w, float(params.dgamma_dT), geom,
        mag_smooth=mag_smooth, liq_lo=liq_lo, grad_smooth=grad_smooth,
        grad_tmax=None, normal_from=normal_from, force_smooth=force_smooth,
        mode_3d=mode_3d, rho_l=rho_l, rho_g=rho_g,
        mirror_y=mirror_y, normal_smooth_passes=normal_smooth_passes,
    )
    return (
        fx_w.numpy().reshape(nx + 1, ny, nz),
        fy_w.numpy().reshape(nx, ny + 1, nz),
        fz_w.numpy().reshape(nx, ny, nz + 1),
    )


def curvature_device(phi_w, k3_out_w, dx: float, dy: float, dz: float,
                     nx: int, ny: int, nz: int, radius: int = 2,
                     passes: int | None = None, mode: str | None = None,
                     mirror_y: bool = False, hybrid_3d: bool | None = None,
                     pre: int = 1):
    """Device-resident column-height (or hybrid 3D overhang) curvature + smooth + clip into k3_out_w."""
    if mode is None:
        mode = os.environ.get("LPBF_CURVATURE_MODE", "psd").strip().lower()
    if passes is None:
        passes = max(0, int(os.environ.get("LPBF_KAPPA_SMOOTH_PASSES", "2")))
    if hybrid_3d is None:
        hybrid_3d = os.environ.get("LPBF_HYBRID_3D_CURV", "1").strip().lower() not in ("0", "false", "no", "off")
    mir_flag = 1 if mirror_y else 0
    buf = _get_forces_buffers(nx, ny, nz)
    has_overhang = False
    if hybrid_3d:
        buf["has_oh"].zero_()
        wp.launch(_main_height_and_overhang_kernel, dim=nx * ny,
                  inputs=[phi_w, buf["height"], buf["k_gap"], buf["oh_raw"], buf["has_oh"],
                          int(nx), int(ny), int(nz), wp.float64(dz), wp.float64(void_threshold())], device=_DEV)
        has_overhang = int(buf["has_oh"].numpy()[0]) != 0
    else:
        wp.launch(_surface_height_kernel, dim=nx * ny,
                  inputs=[phi_w, buf["height"], int(nx), int(ny), int(nz), wp.float64(dz)], device=_DEV)

    has_steep = False
    if mode == "nonlinear" and int(nx) >= 3 and int(ny) >= 3:
        a = buf["height"]
        b = buf["k2_b"]
        for _ in range(int(pre)):
            wp.launch(_smooth_x_kernel, dim=nx, inputs=[a, b, int(nx), int(ny)], device=_DEV)
            a, b = b, a
            wp.launch(_smooth_y_kernel, dim=ny, inputs=[a, b, int(nx), int(ny), mir_flag], device=_DEV)
            a, b = b, a
        out = b
        buf["has_steep"].zero_()
        wp.launch(
            _nonlinear_height_curv_kernel, dim=nx * ny,
            inputs=[
                a, out, buf["steep"], buf["has_steep"],
                wp.float64(0.5 / float(dx)), wp.float64(0.5 / float(dy)),
                wp.float64(1.0 / (float(dx) * float(dx))),
                wp.float64(1.0 / (float(dy) * float(dy))),
                wp.float64(0.25 / (float(dx) * float(dy))),
                int(nx), int(ny), mir_flag,
            ],
            device=_DEV,
        )
        if hybrid_3d:
            has_steep = int(buf["has_steep"].numpy()[0]) != 0
        a = out
        b = buf["k2_a"] if out is buf["k2_b"] else buf["k2_b"]
    elif mode == "psd" or int(nx) < 5 or int(ny) < 5:
        a = buf["height"]
        b = buf["k2_b"]
        for _ in range(int(pre)):
            wp.launch(_smooth_x_kernel, dim=nx, inputs=[a, b, int(nx), int(ny)], device=_DEV)
            a, b = b, a
            wp.launch(_smooth_y_kernel, dim=ny, inputs=[a, b, int(nx), int(ny), mir_flag], device=_DEV)
            a, b = b, a
        out = b
        wp.launch(_laplacian_3pt_neg_kernel, dim=nx * ny,
                  inputs=[a, out, wp.float64(1.0 / (float(dx) * float(dx))),
                          wp.float64(1.0 / (float(dy) * float(dy))), int(nx), int(ny)], device=_DEV)
        a = out
        b = buf["k2_a"] if out is buf["k2_b"] else buf["k2_b"]
    else:
        coeff = _pseudo((nx, ny), int(radius), float(dx), float(dy))
        wp.launch(_curvature_lsq_kernel, dim=nx * ny,
                  inputs=[buf["height"], coeff, buf["k2_a"], int(nx), int(ny), int(radius)], device=_DEV)
        a = buf["k2_a"]
        b = buf["k2_b"]
    for _ in range(int(passes)):
        wp.launch(_smooth_x_kernel, dim=nx, inputs=[a, b, int(nx), int(ny)], device=_DEV)
        a, b = b, a
        wp.launch(_smooth_y_kernel, dim=ny, inputs=[a, b, int(nx), int(ny), mir_flag], device=_DEV)
        a, b = b, a
    lim = wp.float64(1.0 / float(dx))
    wp.launch(_clip_kernel, dim=nx * ny,
              inputs=[a, int(nx), int(ny), lim], device=_DEV)
    wp.launch(_broadcast_kappa_kernel, dim=nx * ny * nz,
              inputs=[a, k3_out_w, int(nx), int(ny), int(nz)], device=_DEV)

    if has_overhang or has_steep:
        nc = int(nx) * int(ny) * int(nz)
        sa = buf["phi_sa"]
        sb = buf["phi_sb"]
        wp.launch(_copy_f64_kernel, dim=nc, inputs=[phi_w, sa, nc], device=_DEV)
        for _ in range(2):
            wp.launch(_smooth_phi_axis_kernel, dim=nc,
                      inputs=[sa, sb, int(nx), int(ny), int(nz), 0, mir_flag], device=_DEV)
            sa, sb = sb, sa
            wp.launch(_smooth_phi_axis_kernel, dim=nc,
                      inputs=[sa, sb, int(nx), int(ny), int(nz), 1, mir_flag], device=_DEV)
            sa, sb = sb, sa
            wp.launch(_smooth_phi_axis_kernel, dim=nc,
                      inputs=[sa, sb, int(nx), int(ny), int(nz), 2, mir_flag], device=_DEV)
            sa, sb = sb, sa
        inv_2dx = wp.float64(0.5 / float(dx))
        inv_2dy = wp.float64(0.5 / float(dy))
        inv_2dz = wp.float64(0.5 / float(dz))
        thresh = wp.float64(1.0e-6 / float(dx))
        wp.launch(_normal_from_phi_3d_kernel, dim=nc,
                  inputs=[sa, buf["n3x"], buf["n3y"], buf["n3z"],
                          int(nx), int(ny), int(nz), inv_2dx, inv_2dy, inv_2dz, thresh], device=_DEV)
        wp.launch(_kappa_from_normal_3d_kernel, dim=nc,
                  inputs=[buf["n3x"], buf["n3y"], buf["n3z"], buf["k3_3d"],
                          int(nx), int(ny), int(nz), inv_2dx, inv_2dy, inv_2dz, lim, mir_flag], device=_DEV)
        if has_steep:
            wp.launch(_apply_steep_halo_kernel, dim=nc,
                      inputs=[buf["steep"], buf["k3_3d"], k3_out_w,
                              int(nx), int(ny), int(nz)], device=_DEV)
        if has_overhang:
            wp.launch(_apply_overhang_halo_kernel, dim=nc,
                      inputs=[buf["oh_raw"], buf["k_gap"], buf["k3_3d"], k3_out_w,
                              int(nx), int(ny), int(nz)], device=_DEV)
    return k3_out_w


def hysing_mu_cap_device(mesh, phi_w, mu_out_w, theta: float, dt: float, sigma: float):
    """Device-resident Hysing capillary viscosity directly into mu_out_w."""
    mc = _get_mesh_cache(mesh)
    _cell_gradient_device(mesh, phi_w, mc["grad_a"])
    wp.launch(_mu_cap_kernel, dim=mesh.n_cells,
              inputs=[phi_w, mc["grad_a"], mu_out_w,
                      wp.float64(theta), wp.float64(dt), wp.float64(sigma), wp.float64(void_threshold()), mesh.n_cells],
              device=_DEV)
    return mu_out_w


def marangoni_csf_faces_device(mesh, T_w, phi_w, fl_w, dgamma_dT: float, geom: dict,
                               mag_smooth: int = 1, liq_lo: float = 0.50,
                               grad_smooth: int = 0, grad_tmax=None,
                               normal_from: str = "height", force_smooth: int = 1,
                               mode_3d: bool | None = None,
                               rho_l: float = 4405.0, rho_g: float = 15.0,
                               mirror_y: bool = False, normal_smooth_passes: int = 2):
    """Device-resident Marangoni CSF traction writing directly into GPU face buffers (fx, fy, fz)."""
    if mode_3d is None:
        mode_3d = (os.environ.get("LPBF_MARANGONI_3D", "0").strip() == "1")
    nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
    dx, dy, dz = float(geom["dx"]), float(geom["dy"]), float(geom["dz"])
    nc = nx * ny * nz
    mc = _get_mesh_cache(mesh)
    buf = _get_forces_buffers(nx, ny, nz)

    t_in = T_w
    if grad_tmax:
        wp.launch(_clamp_max_scalar_kernel, dim=nc,
                  inputs=[T_w, buf["temp"], wp.float64(float(grad_tmax)), nc], device=_DEV)
        t_in = buf["temp"]

    gT_w = _cell_gradient_device(mesh, t_in, mc["grad_a"])
    if grad_smooth:
        src = gT_w
        dst = buf["vec_b"]
        for _ in range(int(grad_smooth)):
            for ax in range(3):
                wp.launch(_smooth_vec3_axis_kernel, dim=nc,
                          inputs=[src, dst, int(ax), nx, ny, nz], device=_DEV)
                src, dst = dst, src
        gT_w = src

    gP_w = _cell_gradient_device(mesh, phi_w, mc["grad_b"])
    mag_a = buf["mag_a"]
    mag_b = buf["mag_b"]

    if mode_3d:
        wp.launch(_mag_density_3d_kernel, dim=nc,
                  inputs=[gP_w, phi_w, mag_a, wp.float64(rho_l), wp.float64(rho_g), nc], device=_DEV)
        if fl_w is not None:
            wp.launch(_liq_gate_kernel, dim=nc, inputs=[mag_a, fl_w, wp.float64(liq_lo), nc], device=_DEV)

        mir_flag = 1 if mirror_y else 0
        sa = buf["phi_sa"]
        sb = buf["phi_sb"]
        wp.launch(_copy_f64_kernel, dim=nc, inputs=[phi_w, sa, nc], device=_DEV)
        for _ in range(max(0, int(normal_smooth_passes))):
            wp.launch(_smooth_phi_axis_kernel, dim=nc,
                      inputs=[sa, sb, int(nx), int(ny), int(nz), 0, mir_flag], device=_DEV)
            sa, sb = sb, sa
            wp.launch(_smooth_phi_axis_kernel, dim=nc,
                      inputs=[sa, sb, int(nx), int(ny), int(nz), 1, mir_flag], device=_DEV)
            sa, sb = sb, sa
            wp.launch(_smooth_phi_axis_kernel, dim=nc,
                      inputs=[sa, sb, int(nx), int(ny), int(nz), 2, mir_flag], device=_DEV)
            sa, sb = sb, sa
        inv_2dx = wp.float64(0.5 / float(dx))
        inv_2dy = wp.float64(0.5 / float(dy))
        inv_2dz = wp.float64(0.5 / float(dz))
        thresh = wp.float64(1.0e-6 / float(dx))
        wp.launch(_normal_from_phi_3d_kernel, dim=nc,
                  inputs=[sa, buf["n3x"], buf["n3y"], buf["n3z"],
                          int(nx), int(ny), int(nz), inv_2dx, inv_2dy, inv_2dz, thresh], device=_DEV)

        f_src = buf["vec_a"]
        f_dst = buf["vec_b"]
        if gT_w is f_src:
            f_src = buf["vec_b"]
            f_dst = buf["vec_a"]
        wp.launch(_marangoni_cell_force_3d_kernel, dim=nc,
                  inputs=[gT_w, buf["n3x"], buf["n3y"], buf["n3z"], mag_a, f_src,
                          wp.float64(dgamma_dT), nc], device=_DEV)
        f_sm = int(os.environ.get("LPBF_MARANGONI_3D_SMOOTH", "0").strip() or "0")
        if f_sm > 0:
            for _ in range(f_sm):
                for ax in range(3):
                    wp.launch(_smooth_vec3_axis_kernel, dim=nc, inputs=[f_src, f_dst, int(ax), nx, ny, nz], device=_DEV)
                    f_src, f_dst = f_dst, f_src
    else:
        wp.launch(_mag_weighted_kernel, dim=nc, inputs=[gP_w, phi_w, mag_a, nc], device=_DEV)
        wp.launch(_col_norm_z_kernel, dim=nx * ny, inputs=[mag_a, nx, ny, nz, wp.float64(dz)], device=_DEV)
        if mag_smooth:
            for _ in range(int(mag_smooth)):
                wp.launch(_smooth3d_x_keep_bc_kernel, dim=nc, inputs=[mag_a, mag_b, nx, ny, nz], device=_DEV)
                mag_a, mag_b = mag_b, mag_a
                wp.launch(_smooth3d_y_keep_bc_kernel, dim=nc, inputs=[mag_a, mag_b, nx, ny, nz], device=_DEV)
                mag_a, mag_b = mag_b, mag_a
            wp.launch(_col_norm_z_kernel, dim=nx * ny, inputs=[mag_a, nx, ny, nz, wp.float64(dz)], device=_DEV)

        if fl_w is not None:
            wp.launch(_liq_gate_kernel, dim=nc, inputs=[mag_a, fl_w, wp.float64(liq_lo), nc], device=_DEV)

        use_height = 1 if normal_from == "height" else 0
        if use_height == 1:
            wp.launch(_surface_height_kernel, dim=nx * ny, inputs=[phi_w, buf["height"], nx, ny, nz, wp.float64(dz)], device=_DEV)
            wp.launch(_height_normal_kernel, dim=nx * ny,
                      inputs=[buf["height"], buf["nrm2d"], nx, ny, wp.float64(dx), wp.float64(dy)], device=_DEV)

        f_src = buf["vec_a"]
        f_dst = buf["vec_b"]
        if gT_w is f_src:
            f_src = buf["vec_b"]
            f_dst = buf["vec_a"]
        wp.launch(_marangoni_cell_force_kernel, dim=nc,
                  inputs=[gT_w, gP_w, buf["nrm2d"], mag_a, f_src,
                          wp.float64(dgamma_dT), int(use_height), nx, ny, nz],
                  device=_DEV)

        if force_smooth:
            for _ in range(int(force_smooth)):
                for ax in range(3):
                    wp.launch(_smooth_vec3_axis_kernel, dim=nc, inputs=[f_src, f_dst, int(ax), nx, ny, nz], device=_DEV)
                    f_src, f_dst = f_dst, f_src

    wp.launch(_cell_to_faces_axis_kernel, dim=(nx + 1) * ny * nz, inputs=[f_src, buf["fx"], 0, nx, ny, nz], device=_DEV)
    wp.launch(_cell_to_faces_axis_kernel, dim=nx * (ny + 1) * nz, inputs=[f_src, buf["fy"], 1, nx, ny, nz], device=_DEV)
    wp.launch(_cell_to_faces_axis_kernel, dim=nx * ny * (nz + 1), inputs=[f_src, buf["fz"], 2, nx, ny, nz], device=_DEV)
    return buf["fx"], buf["fy"], buf["fz"]
