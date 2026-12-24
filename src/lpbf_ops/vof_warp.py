# -*- coding: utf-8 -*-
"""Warp FP64 implementation of upwind/compression VOF and GPU-resident PLIC.

The numerical schemes mirror ``vof.vof_step`` and ``plic_flux.plic_flux_step``
so that FP64 CPU vs Warp parity holds to < 1e-12 while keeping the entire
3-axis PLIC sweep (interface_normals, canonical sign, alpha solve, face flux,
and single-axis conservative update) GPU-resident with preallocated buffers.
"""

from __future__ import annotations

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
    def _upwind_x(f: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.float64),
                  out: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int):
        fid = wp.tid()
        if fid >= (nx + 1) * ny * nz:
            return
        fy = fid / nz % ny
        fz = fid % nz
        i = fid / (ny * nz)
        if i == 0:
            if u[fid] < wp.float64(0.0):
                out[fid] = f[fy * nz + fz]
            else:
                out[fid] = wp.float64(0.0)
            return
        if i == nx:
            ci = (nx - 1) * ny * nz + fy * nz + fz
            if u[fid] > wp.float64(0.0):
                out[fid] = f[ci]
            else:
                out[fid] = wp.float64(0.0)
            return
        if u[fid] > wp.float64(0.0):
            out[fid] = f[(i - 1) * ny * nz + fy * nz + fz]
        else:
            out[fid] = f[i * ny * nz + fy * nz + fz]

    @wp.kernel
    def _upwind_y(f: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.float64),
                  out: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int):
        fid = wp.tid()
        if fid >= nx * (ny + 1) * nz:
            return
        j = fid / nz % (ny + 1)
        k = fid % nz
        i = fid / ((ny + 1) * nz)
        if j == 0:
            ci = (i * ny) * nz + k
            if u[fid] < wp.float64(0.0):
                out[fid] = f[ci]
            else:
                out[fid] = wp.float64(0.0)
            return
        if j == ny:
            ci = (i * ny + ny - 1) * nz + k
            if u[fid] > wp.float64(0.0):
                out[fid] = f[ci]
            else:
                out[fid] = wp.float64(0.0)
            return
        if u[fid] > wp.float64(0.0):
            out[fid] = f[(i * ny + j - 1) * nz + k]
        else:
            out[fid] = f[(i * ny + j) * nz + k]

    @wp.kernel
    def _upwind_z(f: wp.array(dtype=wp.float64), u: wp.array(dtype=wp.float64),
                  out: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int):
        fid = wp.tid()
        if fid >= nx * ny * (nz + 1):
            return
        i = fid / (ny * (nz + 1))
        j = fid / (nz + 1) % ny
        k = fid % (nz + 1)
        if k == 0:
            ci = (i * ny + j) * nz
            if u[fid] < wp.float64(0.0):
                out[fid] = f[ci]
            else:
                out[fid] = wp.float64(0.0)
            return
        if k == nz:
            ci = (i * ny + j) * nz + nz - 1
            if u[fid] > wp.float64(0.0):
                out[fid] = f[ci]
            else:
                out[fid] = wp.float64(0.0)
            return
        if u[fid] > wp.float64(0.0):
            out[fid] = f[(i * ny + j) * nz + k - 1]
        else:
            out[fid] = f[(i * ny + j) * nz + k]

    @wp.kernel
    def _mul_u_kernel(u: wp.array(dtype=wp.float64), up: wp.array(dtype=wp.float64),
                      out: wp.array(dtype=wp.float64), n: int):
        i = wp.tid()
        if i < n:
            out[i] = u[i] * up[i]

    @wp.kernel
    def _normal_kernel(f: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int,
                       dx: wp.float64, dy: wp.float64, dz: wp.float64,
                       out: wp.array(dtype=wp.float64)):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        gx = wp.float64(0.0)
        gy = wp.float64(0.0)
        gz = wp.float64(0.0)
        if 0 < i < nx - 1:
            gx = (f[idx + ny * nz] - f[idx - ny * nz]) / (wp.float64(2.0) * dx)
        if 0 < j < ny - 1:
            gy = (f[idx + nz] - f[idx - nz]) / (wp.float64(2.0) * dy)
        if 0 < k < nz - 1:
            gz = (f[idx + 1] - f[idx - 1]) / (wp.float64(2.0) * dz)
        mag = wp.sqrt(gx * gx + gy * gy + gz * gz)
        safe = wp.float64(1.0)
        if mag > wp.float64(1e-14):
            safe = mag
        out[idx * 3 + 0] = gx / safe
        out[idx * 3 + 1] = gy / safe
        out[idx * 3 + 2] = gz / safe

    @wp.kernel
    def _comp_x(u: wp.array(dtype=wp.float64), up: wp.array(dtype=wp.float64),
                nrm: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                compression: wp.float64, nx: int, ny: int, nz: int):
        fid = wp.tid()
        if fid >= (nx + 1) * ny * nz:
            return
        i = fid / (ny * nz)
        if i == 0 or i == nx:
            out[fid] = wp.float64(0.0)
            return
        rem = fid - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        left = ((i - 1) * ny + j) * nz + k
        right = (i * ny + j) * nz + k
        nf = wp.float64(0.5) * (nrm[left * 3] + nrm[right * 3])
        upf = up[fid]
        out[fid] = compression * wp.abs(u[fid]) * nf * upf * (wp.float64(1.0) - upf)

    @wp.kernel
    def _comp_y(u: wp.array(dtype=wp.float64), up: wp.array(dtype=wp.float64),
                nrm: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                compression: wp.float64, nx: int, ny: int, nz: int):
        fid = wp.tid()
        if fid >= nx * (ny + 1) * nz:
            return
        j = fid / nz % (ny + 1)
        k = fid % nz
        i = fid / ((ny + 1) * nz)
        if j == 0 or j == ny:
            out[fid] = wp.float64(0.0)
            return
        left = (i * ny + j - 1) * nz + k
        right = (i * ny + j) * nz + k
        nf = wp.float64(0.5) * (nrm[left * 3 + 1] + nrm[right * 3 + 1])
        upf = up[fid]
        out[fid] = compression * wp.abs(u[fid]) * nf * upf * (wp.float64(1.0) - upf)

    @wp.kernel
    def _comp_z(u: wp.array(dtype=wp.float64), up: wp.array(dtype=wp.float64),
                nrm: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                compression: wp.float64, nx: int, ny: int, nz: int):
        fid = wp.tid()
        if fid >= nx * ny * (nz + 1):
            return
        i = fid / (ny * (nz + 1))
        j = fid / (nz + 1) % ny
        k = fid % (nz + 1)
        if k == 0 or k == nz:
            out[fid] = wp.float64(0.0)
            return
        left = (i * ny + j) * nz + k - 1
        right = (i * ny + j) * nz + k
        nf = wp.float64(0.5) * (nrm[left * 3 + 2] + nrm[right * 3 + 2])
        upf = up[fid]
        out[fid] = compression * wp.abs(u[fid]) * nf * upf * (wp.float64(1.0) - upf)

    @wp.kernel
    def _flux_update_kernel(f: wp.array(dtype=wp.float64),
                            fx0: wp.array(dtype=wp.float64), fx1: wp.array(dtype=wp.float64),
                            fy0: wp.array(dtype=wp.float64), fy1: wp.array(dtype=wp.float64),
                            fz0: wp.array(dtype=wp.float64), fz1: wp.array(dtype=wp.float64),
                            out: wp.array(dtype=wp.float64), dt: wp.float64,
                            idx_dx: wp.float64, idx_dy: wp.float64, idx_dz: wp.float64,
                            nx: int, ny: int, nz: int):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        fx = i * ny * nz + j * nz + k
        fy = (i * (ny + 1) + j) * nz + k
        fz = (i * ny + j) * (nz + 1) + k
        div = ((fx1[fx + ny * nz] - fx0[fx]) * idx_dx
               + (fy1[fy + nz] - fy0[fy]) * idx_dy
               + (fz1[fz + 1] - fz0[fz]) * idx_dz)
        out[idx] = f[idx] - dt * div

    @wp.kernel
    def _div_comp_kernel(fx: wp.array(dtype=wp.float64), fy: wp.array(dtype=wp.float64),
                         fz: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                         dt: wp.float64, idx_dx: wp.float64, idx_dy: wp.float64, idx_dz: wp.float64,
                         nx: int, ny: int, nz: int):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        fxi = i * ny * nz + j * nz + k
        fyi = (i * (ny + 1) + j) * nz + k
        fzi = (i * ny + j) * (nz + 1) + k
        div = ((fx[fxi + ny * nz] - fx[fxi]) * idx_dx
               + (fy[fyi + nz] - fy[fyi]) * idx_dy
               + (fz[fzi + 1] - fz[fzi]) * idx_dz)
        out[idx] = -dt * div

    @wp.kernel
    def _final_kernel(phi_a: wp.array(dtype=wp.float64), dcomp: wp.array(dtype=wp.float64),
                      out: wp.array(dtype=wp.float64), lam: wp.float64, n: int):
        i = wp.tid()
        if i < n:
            out[i] = wp.clamp(phi_a[i] + lam * dcomp[i], wp.float64(0.0), wp.float64(1.0))

    # -----------------------------------------------------------------------
    # GPU-resident PLIC kernels (matching lpbf_ops.plic_flux to FP64 precision)
    # -----------------------------------------------------------------------

    @wp.func
    def _plic_area2d(a: wp.float64, b: wp.float64, c: wp.float64) -> wp.float64:
        aa = wp.abs(a)
        bb = wp.abs(b)
        if c <= wp.float64(0.0):
            return wp.float64(0.0)
        if c >= aa + bb:
            return wp.float64(1.0)
        if aa < wp.float64(1e-15) and bb < wp.float64(1e-15):
            if c > wp.float64(0.0):
                return wp.float64(1.0)
            return wp.float64(0.0)
        if aa < wp.float64(1e-15) or bb < wp.float64(1e-15):
            den = wp.max(aa, bb)
            return wp.clamp(c / wp.max(den, wp.float64(1e-35)), wp.float64(0.0), wp.float64(1.0))
        ab = wp.max(aa * bb, wp.float64(1e-35))
        m = wp.min(aa, bb)
        M = wp.max(aa, bb)
        if c <= m:
            return c * c / (wp.float64(2.0) * ab)
        if c >= M:
            d = aa + bb - c
            return wp.float64(1.0) - d * d / (wp.float64(2.0) * ab)
        return (c - wp.float64(0.5) * m) / wp.max(M, wp.float64(1e-35))

    @wp.func
    def _plic_antideriv(a: wp.float64, b: wp.float64, c: wp.float64) -> wp.float64:
        aa = wp.abs(a)
        bb = wp.abs(b)
        if aa < wp.float64(1e-15) and bb < wp.float64(1e-15):
            return wp.max(c, wp.float64(0.0))
        if aa < wp.float64(1e-15) or bb < wp.float64(1e-15):
            a_s = wp.max(aa, bb)
            ab = a_s
            m = wp.float64(0.0)
            M = a_s
        else:
            ab = wp.max(aa * bb, wp.float64(1e-35))
            m = wp.min(aa, bb)
            M = wp.max(aa, bb)
        cc = wp.max(c, wp.float64(0.0))
        F_m = m * m * m / (wp.float64(6.0) * ab)
        F_M = F_m + ((M - wp.float64(0.5) * m) * (M - wp.float64(0.5) * m)
                     - (wp.float64(0.5) * m) * (wp.float64(0.5) * m)) / (wp.float64(2.0) * M)
        F_tot = F_M + m - m * m * m / (wp.float64(6.0) * ab)
        if cc <= m:
            return cc * cc * cc / (wp.float64(6.0) * ab)
        if cc <= M:
            return F_m + ((cc - wp.float64(0.5) * m) * (cc - wp.float64(0.5) * m)
                          - (wp.float64(0.5) * m) * (wp.float64(0.5) * m)) / (wp.float64(2.0) * M)
        if cc <= m + M:
            d = m + M - cc
            return F_M + (cc - M) - (m * m * m - d * d * d) / (wp.float64(6.0) * ab)
        return F_tot + (cc - (m + M))

    @wp.func
    def _plic_volume(nx: wp.float64, ny: wp.float64, nz: wp.float64,
                     a: wp.float64) -> wp.float64:
        return (_plic_antideriv(ny, nz, a) - _plic_antideriv(ny, nz, a - nx)) / wp.max(nx, wp.float64(1e-35))

    @wp.kernel
    def _interface_normals_kernel(phi: wp.array(dtype=wp.float64),
                                  out: wp.array(dtype=wp.float64),
                                  hx: wp.float64, hy: wp.float64, hz: wp.float64,
                                  nx: int, ny: int, nz: int, single_void: int):
        """Hybrid 3x3x3 WLS + Youngs interface normals, matching plic_flux.interface_normals."""
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz

        # Accumulate symmetric 4x4 WLS normal equations and Youngs gradient
        a00 = wp.float64(0.0); a01 = wp.float64(0.0); a02 = wp.float64(0.0); a03 = wp.float64(0.0)
        a11 = wp.float64(0.0); a12 = wp.float64(0.0); a13 = wp.float64(0.0)
        a22 = wp.float64(0.0); a23 = wp.float64(0.0); a33 = wp.float64(0.0)
        b0 = wp.float64(0.0); b1 = wp.float64(0.0); b2 = wp.float64(0.0); b3 = wp.float64(0.0)
        gyx = wp.float64(0.0); gyy = wp.float64(0.0); gyz = wp.float64(0.0)

        for dk in range(-1, 2):
            kk = k + wp.int32(dk)
            if kk < 0:
                kk = 0
            elif kk >= nz:
                kk = nz - 1
            fdk = wp.float64(dk)
            wk_y = wp.float64(2.0)
            if dk != 0:
                wk_y = wp.float64(1.0)
            for dj in range(-1, 2):
                jj = j + wp.int32(dj)
                if jj < 0:
                    jj = 0
                elif jj >= ny:
                    jj = ny - 1
                fdj = wp.float64(dj)
                wj_y = wp.float64(2.0)
                if dj != 0:
                    wj_y = wp.float64(1.0)
                for di in range(-1, 2):
                    ii = i + wp.int32(di)
                    if ii < 0:
                        ii = 0
                    elif ii >= nx:
                        ii = nx - 1
                    fdi = wp.float64(di)
                    wi_y = wp.float64(2.0)
                    if di != 0:
                        wi_y = wp.float64(1.0)

                    val = phi[(ii * ny + jj) * nz + kk]
                    pc = wp.clamp(val, wp.float64(0.0), wp.float64(1.0))
                    wt = pc * (wp.float64(1.0) - pc)

                    a00 += wt
                    a01 += wt * fdi
                    a02 += wt * fdj
                    a03 += wt * fdk
                    a11 += wt * fdi * fdi
                    a12 += wt * fdi * fdj
                    a13 += wt * fdi * fdk
                    a22 += wt * fdj * fdj
                    a23 += wt * fdj * fdk
                    a33 += wt * fdk * fdk

                    wv = wt * val
                    b0 += wv
                    b1 += wv * fdi
                    b2 += wv * fdj
                    b3 += wv * fdk

                    if di != 0:
                        gyx += fdi * wj_y * wk_y * val
                    if dj != 0:
                        gyy += fdj * wi_y * wk_y * val
                    if dk != 0:
                        gyz += fdk * wi_y * wj_y * val

        gyx = gyx / wp.float64(16.0)
        gyy = gyy / wp.float64(16.0)
        gyz = gyz / wp.float64(16.0)

        # Closed-form symmetric 4x4 cofactor solve (matches np.linalg.solve to ~4e-16)
        s0 = a02 * a13 - a12 * a03
        s1 = a02 * a23 - a22 * a03
        s2 = a02 * a33 - a23 * a03
        s3 = a12 * a23 - a22 * a13
        s4 = a12 * a33 - a23 * a13
        s5 = a22 * a33 - a23 * a23

        c00 = a11 * s5 - a12 * s4 + a13 * s3
        c01 = -a01 * s5 + a12 * s2 - a13 * s1
        c02 = a01 * s4 - a11 * s2 + a13 * s0
        c03 = -a01 * s3 + a11 * s1 - a12 * s0
        det = a00 * c00 + a01 * c01 + a02 * c02 + a03 * c03

        gwx = wp.float64(0.0); gwy = wp.float64(0.0); gwz = wp.float64(0.0)
        okw = int(0)
        if wp.abs(det) > wp.float64(1e-12):
            t0 = a00 * a11 - a01 * a01
            t1 = a00 * a12 - a02 * a01
            t2 = a00 * a13 - a03 * a01
            t3 = a01 * a12 - a02 * a11
            t4 = a01 * a13 - a03 * a11

            c11 = a00 * s5 - a02 * s2 + a03 * s1
            c12 = -a00 * s4 + a01 * s2 - a03 * s0
            c13 = a00 * s3 - a01 * s1 + a02 * s0
            c22 = a33 * t0 - a13 * t2 + a03 * t4
            c23 = -a23 * t0 + a13 * t1 - a03 * t3
            c33 = a22 * t0 - a12 * t1 + a02 * t3

            inv_det = wp.float64(1.0) / det
            gwx = (c01 * b0 + c11 * b1 + c12 * b2 + c13 * b3) * inv_det
            gwy = (c02 * b0 + c12 * b1 + c22 * b2 + c23 * b3) * inv_det
            gwz = (c03 * b0 + c13 * b1 + c23 * b2 + c33 * b3) * inv_det
            wmag = wp.sqrt(gwx * gwx + gwy * gwy + gwz * gwz)
            if wmag > wp.float64(0.05):
                okw = int(1)

        ymag = wp.sqrt(gyx * gyx + gyy * gyy + gyz * gyz)
        oky = int(0)
        uyx = wp.float64(0.0); uyy = wp.float64(0.0); uyz = wp.float64(0.0)
        # Do not turn cancellation roundoff in a symmetric stencil into
        # an arbitrary unit vector for an unresolved single-phase sheet.
        youngs_eps = wp.float64(1e-30)
        if single_void != 0:
            youngs_eps = wp.float64(1e-14)
        if ymag > youngs_eps:
            oky = int(1)
            uyx = gyx / ymag
            uyy = gyy / ymag
            uyz = gyz / ymag

        use_wls = int(0)
        if okw == 1 and oky == 1:
            wmag2 = wp.sqrt(gwx * gwx + gwy * gwy + gwz * gwz)
            if wmag2 > wp.float64(1e-30):
                dot = (gwx / wmag2) * uyx + (gwy / wmag2) * uyy + (gwz / wmag2) * uyz
                # cos(30 deg) = 0.8660254037844387
                if dot > wp.float64(0.8660254037844387):
                    use_wls = int(1)

        gx = wp.float64(0.0); gy = wp.float64(0.0); gz = wp.float64(0.0)
        if okw == 1 or oky == 1:
            if use_wls == 1:
                gx = gwx; gy = gwy; gz = gwz
            else:
                gx = gyx; gy = gyy; gz = gyz

        gpx = gx / hx
        gpy = gy / hy
        gpz = gz / hz
        pmag = wp.sqrt(gpx * gpx + gpy * gpy + gpz * gpz)
        if pmag > wp.float64(1e-30):
            inv_p = wp.float64(-1.0) / pmag
            out[idx * 3 + 0] = gpx * inv_p
            out[idx * 3 + 1] = gpy * inv_p
            out[idx * 3 + 2] = gpz * inv_p
        else:
            out[idx * 3 + 0] = wp.float64(0.0)
            out[idx * 3 + 1] = wp.float64(0.0)
            out[idx * 3 + 2] = wp.float64(0.0)

    @wp.kernel
    def _plic_canonical_normal_kernel(m_in: wp.array(dtype=wp.float64),
                                      phi: wp.array(dtype=wp.float64),
                                      m_out: wp.array(dtype=wp.float64),
                                      hx: wp.float64, hy: wp.float64, hz: wp.float64,
                                      nx: int, ny: int, nz: int,
                                      mirror_y: int, unit_cell: int, flip_sign: int):
        """Canonical sign (only when flip_sign!=0 for caller-supplied normals) + normalise."""
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        mx = m_in[idx * 3 + 0]
        my = m_in[idx * 3 + 1]
        mz = m_in[idx * 3 + 2]

        if flip_sign != 0:
            i = idx / (ny * nz)
            rem = idx - i * ny * nz
            j = rem / nz
            k = rem - j * nz

            # np.gradient(phi, h, axis=a, edge_order=1)
            gx = wp.float64(0.0)
            if nx > 1:
                if i == 0:
                    gx = (phi[idx + ny * nz] - phi[idx]) / hx
                elif i == nx - 1:
                    gx = (phi[idx] - phi[idx - ny * nz]) / hx
                else:
                    gx = (phi[idx + ny * nz] - phi[idx - ny * nz]) / (wp.float64(2.0) * hx)

            gy = wp.float64(0.0)
            if ny > 1:
                if j == 0:
                    gy = (phi[idx + nz] - phi[idx]) / hy
                    if mirror_y != 0:
                        # Cell-centred reflection: phi[-1] = phi[0].
                        gy *= wp.float64(0.5)
                elif j == ny - 1:
                    gy = (phi[idx] - phi[idx - nz]) / hy
                else:
                    gy = (phi[idx + nz] - phi[idx - nz]) / (wp.float64(2.0) * hy)

            gz = wp.float64(0.0)
            if nz > 1:
                if k == 0:
                    gz = (phi[idx + 1] - phi[idx]) / hz
                elif k == nz - 1:
                    gz = (phi[idx] - phi[idx - 1]) / hz
                else:
                    gz = (phi[idx + 1] - phi[idx - 1]) / (wp.float64(2.0) * hz)

            gmag = wp.sqrt(gx * gx + gy * gy + gz * gz)
            if gmag > wp.float64(1e-30):
                dot = (mx * gx + my * gy + mz * gz) / gmag
                if dot > wp.float64(1e-6):
                    mx = -mx
                    my = -my
                    mz = -mz

        if unit_cell != 0:
            # Convert physical normal to the unit cube used by alpha and flux.
            mx *= hx
            my *= hy
            mz *= hz
        nrm = wp.sqrt(mx * mx + my * my + mz * mz)
        if nrm > wp.float64(1e-12):
            inv_n = wp.float64(1.0) / nrm
            m_out[idx * 3 + 0] = mx * inv_n
            m_out[idx * 3 + 1] = my * inv_n
            m_out[idx * 3 + 2] = mz * inv_n
        else:
            m_out[idx * 3 + 0] = wp.float64(0.0)
            m_out[idx * 3 + 1] = wp.float64(0.0)
            m_out[idx * 3 + 2] = wp.float64(0.0)

    @wp.kernel
    def _plic_alpha_flat_kernel(normals: wp.array(dtype=wp.float64),
                                phi: wp.array(dtype=wp.float64),
                                alpha_out: wp.array(dtype=wp.float64),
                                n_cells: int):
        """FP64 PLIC inverse alpha(n, phi) directly on flat 3*N normal array."""
        tid = wp.tid()
        if tid >= n_cells:
            return
        nx0 = normals[tid * 3 + 0]
        ny0 = normals[tid * 3 + 1]
        nz0 = normals[tid * 3 + 2]
        ph = wp.clamp(phi[tid], wp.float64(0.0), wp.float64(1.0))
        nrm = wp.sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0)
        if nrm < wp.float64(1e-30):
            alpha_out[tid] = wp.float64(0.0)
            return

        ux = nx0 / nrm
        uy = ny0 / nrm
        uz = nz0 / nrm
        wx = wp.abs(ux)
        wy = wp.abs(uy)
        wz = wp.abs(uz)

        nx_dom = wp.max(wx, wp.max(wy, wz))
        nz_min = wp.min(wx, wp.min(wy, wz))
        ny_mid = (wx + wy + wz) - nx_dom - nz_min

        a_off = wp.float64(0.0)
        if ux < wp.float64(0.0):
            a_off += wx
        if uy < wp.float64(0.0):
            a_off += wy
        if uz < wp.float64(0.0):
            a_off += wz
        amax = wx + wy + wz

        if ny_mid < wp.float64(1e-15) and nz_min < wp.float64(1e-15):
            alpha_out[tid] = (ph - a_off) * nrm
            return

        lo = wp.float64(0.0)
        hi = amax
        k_tail = wp.float64(6.0) * nx_dom * ny_mid * nz_min
        if ph < wp.float64(0.5):
            a = wp.pow(k_tail * ph, wp.float64(1.0 / 3.0))
        else:
            a = amax - wp.pow(k_tail * (wp.float64(1.0) - ph), wp.float64(1.0 / 3.0))
        a = wp.clamp(a, wp.float64(0.0), amax)

        for _ in range(9):
            vol = (_plic_antideriv(ny_mid, nz_min, a)
                   - _plic_antideriv(ny_mid, nz_min, a - nx_dom)) / nx_dom
            r = vol - ph
            if r < wp.float64(0.0):
                lo = a
            else:
                hi = a
            dvol = (_plic_area2d(ny_mid, nz_min, a)
                    - _plic_area2d(ny_mid, nz_min, a - nx_dom)) / nx_dom
            if dvol > wp.float64(1e-14):
                nxt = a - r / dvol
                if nxt > lo and nxt < hi:
                    a = nxt
                else:
                    a = wp.float64(0.5) * (lo + hi)
            else:
                a = wp.float64(0.5) * (lo + hi)

        vol_chk = (_plic_antideriv(ny_mid, nz_min, a)
                   - _plic_antideriv(ny_mid, nz_min, a - nx_dom)) / nx_dom
        if wp.abs(vol_chk - ph) > wp.float64(5e-15):
            for _ in range(56):
                mid = wp.float64(0.5) * (lo + hi)
                vm = (_plic_antideriv(ny_mid, nz_min, mid)
                      - _plic_antideriv(ny_mid, nz_min, mid - nx_dom)) / nx_dom
                if vm < ph:
                    lo = mid
                else:
                    hi = mid
            a = wp.float64(0.5) * (lo + hi)

        alpha_out[tid] = (a - a_off) * nrm

    @wp.kernel
    def _cfl_face_kernel(vel: wp.array(dtype=wp.float64),
                         cfl_out: wp.array(dtype=wp.float64),
                         scale: wp.float64,
                         axis: int, nx: int, ny: int, nz: int):
        """Compute clamped face CFL with zero boundary faces on GPU."""
        fid = wp.tid()
        if axis == 0:
            nface = (nx + 1) * ny * nz
            if fid >= nface:
                return
            i = fid / (ny * nz)
            if i == 0 or i == nx:
                cfl_out[fid] = wp.float64(0.0)
                return
        elif axis == 1:
            nface = nx * (ny + 1) * nz
            if fid >= nface:
                return
            i = fid / ((ny + 1) * nz)
            rem = fid - i * (ny + 1) * nz
            j = rem / nz
            if j == 0 or j == ny:
                cfl_out[fid] = wp.float64(0.0)
                return
        else:
            nface = nx * ny * (nz + 1)
            if fid >= nface:
                return
            k = fid % (nz + 1)
            if k == 0 or k == nz:
                cfl_out[fid] = wp.float64(0.0)
                return
        cfl_out[fid] = wp.clamp(vel[fid] * scale, wp.float64(-1.0), wp.float64(1.0))

    @wp.func
    def _void_box_edge(q: int, m: wp.array(dtype=wp.float64), a: wp.array(dtype=wp.float64)):
        # A plane always has a unit normal. For a centred subcell box the
        # normal is zero and alpha stores the side fraction, not a plane offset.
        if m[3*q] == wp.float64(0.) and m[3*q+1] == wp.float64(0.) and m[3*q+2] == wp.float64(0.):
            return a[q]
        return wp.float64(0.)

    @wp.func
    def _void_aperture(q: int, axis: int, side: int,
                       p: wp.array(dtype=wp.float64), m: wp.array(dtype=wp.float64),
                       alpha: wp.array(dtype=wp.float64)) -> wp.float64:
        # Area fraction of the square covered by the donor half-space.
        if p[q] <= wp.float64(0.0) or p[q] >= wp.float64(1.0):
            return wp.clamp(p[q], wp.float64(0.0), wp.float64(1.0))
        a = m[3*q+axis]
        b = m[3*q+(axis+1)%3]
        c = m[3*q+(axis+2)%3]
        if a*a+b*b+c*c < wp.float64(1.e-30):
            if alpha[q] > wp.float64(0.):
                return wp.float64(0.)
            # Same volume-matched horizontal slab as wp_plane_at.
            if axis == 2:
                return wp.float64(1-side)
            return p[q]
        cut = alpha[q] - wp.float64(side)*a - wp.min(b, wp.float64(0.0)) - wp.min(c, wp.float64(0.0))
        return _plic_area2d(b, c, cut)

    @wp.func
    def _surface_parts(q: int, p: wp.array(dtype=wp.float64), m: wp.array(dtype=wp.float64),
                       alpha: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int,
                       dx: wp.float64, dy: wp.float64, dz: wp.float64):
        cut = wp.vec3d(wp.float64(0.))
        exposed = wp.vec3d(wp.float64(0.))
        edge = _void_box_edge(q, m, alpha)
        if edge > wp.float64(0.) and p[q] < wp.float64(1.):
            s = wp.float64(2.)*edge*edge
            return cut, wp.vec3d(s/dx, s/dy, s/dz)
        for axis in range(3):
            stride = int(1)
            size = nz
            h = dz
            if axis == 0:
                stride = ny*nz
                size = nx
                h = dx
            elif axis == 1:
                stride = nz
                size = ny
                h = dy
            index = (q/stride)%size
            lo = _void_aperture(q, axis, 0, p, m, alpha)
            hi = _void_aperture(q, axis, 1, p, m, alpha)
            cut[axis] = (lo-hi)/h
            if index > 0 and lo > wp.float64(0.0):
                exposed[axis] += wp.max(wp.float64(0.0), lo-_void_aperture(q-stride, axis, 1, p, m, alpha))/h
            if index+1 < size and hi > wp.float64(0.0):
                exposed[axis] += wp.max(wp.float64(0.0), hi-_void_aperture(q+stride, axis, 0, p, m, alpha))/h
        return cut, exposed

    @wp.kernel
    def _void_surface_density(p: wp.array(dtype=wp.float64), m: wp.array(dtype=wp.float64),
                              alpha: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64),
                              nx: int, ny: int, nz: int, dx: wp.float64, dy: wp.float64, dz: wp.float64):
        # Surface area per volume [1/m]. Divergence theorem on the metal
        # polyhedron gives the internal cut vector from its six apertures.
        # Add only net exposed face area on the metal side. This is exact
        # for nested footprints and a lower bound for crossing footprints.
        q = wp.tid()
        area[q] = wp.float64(0.0)
        if p[q] <= wp.float64(0.0):
            return
        cut, exposed = _surface_parts(q, p, m, alpha, nx, ny, nz, dx, dy, dz)
        area[q] = wp.length(cut) + exposed[0] + exposed[1] + exposed[2]

    @wp.func
    def _unresolved_donor(p: wp.array(dtype=wp.float64), q: int,
                          nx: int, ny: int, nz: int, threshold: wp.float64) -> bool:
        # Freeze the connectivity for all three sweeps. Only true interior
        # neighbours count. A symmetry ghost is the donor's own reflection.
        if p[q] <= wp.float64(0.0) or p[q] >= wp.float64(1.0):
            return False
        i = q / (ny * nz)
        j = (q / nz) % ny
        k = q % nz
        # Warp 1.4 evaluates both operands of "and" before combining them.
        # Keep every neighbour load inside its own bounds-checked branch.
        if i > 0:
            if p[q - ny*nz] >= threshold:
                return False
        if i+1 < nx:
            if p[q + ny*nz] >= threshold:
                return False
        if j > 0:
            if p[q - nz] >= threshold:
                return False
        if j+1 < ny:
            if p[q + nz] >= threshold:
                return False
        if k > 0:
            if p[q - 1] >= threshold:
                return False
        if k+1 < nz:
            if p[q + 1] >= threshold:
                return False
        return True

    @wp.kernel
    def _void_subcell_geometry(p: wp.array(dtype=wp.float64), m: wp.array(dtype=wp.float64),
                               a: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int,
                               threshold: wp.float64):
        # Use the same connectivity as the conservative donor fallback.
        # A laterally continuous sheet still has two supported tangents.
        q = wp.tid()
        if not _unresolved_donor(p, q, nx, ny, nz, threshold):
            return
        tangents = int(0)
        for axis in range(3):
            stride = int(1)
            size = nz
            if axis == 0:
                stride = ny*nz
                size = nx
            elif axis == 1:
                stride = nz
                size = ny
            index = (q/stride)%size
            supported = int(1)
            # As above, compound conditions can read beyond either end.
            if index > 0:
                if p[q-stride] < p[q]:
                    supported = 0
            if index+1 < size:
                if p[q+stride] < p[q]:
                    supported = 0
            if size > 1:
                tangents += supported
        if tangents < 2:
            # A centred, volume-matched box is an unresolved shape model.
            # Its area vanishes as phi^(2/3), with no mass or heat clipping.
            m[3*q] = wp.float64(0.)
            m[3*q+1] = wp.float64(0.)
            m[3*q+2] = wp.float64(0.)
            a[q] = wp.pow(p[q], wp.float64(1.)/wp.float64(3.))

    @wp.kernel
    def _plic_flux_kernel(phi: wp.array(dtype=wp.float64),
                          normals: wp.array(dtype=wp.float64),
                          alpha: wp.array(dtype=wp.float64),
                          cfl: wp.array(dtype=wp.float64),
                          flux: wp.array(dtype=wp.float64),
                          axis: int, nx: int, ny: int, nz: int,
                          initial: wp.array(dtype=wp.float64), threshold: wp.float64):
        fid = wp.tid()
        nface = 0
        if axis == 0:
            nface = (nx + 1) * ny * nz
        elif axis == 1:
            nface = nx * (ny + 1) * nz
        else:
            nface = nx * ny * (nz + 1)
        if fid >= nface:
            return
        if fid == 0 or fid == nface - 1:
            flux[fid] = wp.float64(0.0)
            return
        c = cfl[fid]
        if c == wp.float64(0.0):
            flux[fid] = wp.float64(0.0)
            return
        i0 = wp.int32(0); j0 = wp.int32(0); k0 = wp.int32(0)
        i1 = wp.int32(0); j1 = wp.int32(0); k1 = wp.int32(0)
        if axis == 0:
            rem = fid - (fid / (ny * nz)) * (ny * nz)
            i0 = fid / (ny * nz) - 1
            j0 = rem / nz
            k0 = rem - j0 * nz
            i1 = i0 + 1
            j1 = j0
            k1 = k0
        elif axis == 1:
            i0 = fid / ((ny + 1) * nz)
            rem = fid - i0 * (ny + 1) * nz
            j0 = rem / nz - 1
            k0 = rem - (j0 + 1) * nz
            i1 = i0
            j1 = j0 + 1
            k1 = k0
        else:
            i0 = fid / (ny * (nz + 1))
            rem = fid - i0 * ny * (nz + 1)
            j0 = rem / (nz + 1)
            k0 = rem - j0 * (nz + 1) - 1
            i1 = i0
            j1 = j0
            k1 = k0 + 1
        donor = i0 * ny * nz + j0 * nz + k0
        upper = i1 * ny * nz + j1 * nz + k1
        if c < wp.float64(0.0):
            donor = upper
        ph = phi[donor]
        if ph >= wp.float64(1.0):
            flux[fid] = c
            return
        if ph <= wp.float64(0.0):
            flux[fid] = wp.float64(0.0)
            return
        if threshold > wp.float64(0.0):
            if _unresolved_donor(initial, donor, nx, ny, nz, threshold):
                # A single plane cannot track a translating subcell drop.
                # Use a bounded donor fraction on the SAME face for VOF and H.
                flux[fid] = c * ph
                return
        nxv = normals[donor * 3]
        nyv = normals[donor * 3 + 1]
        nzv = normals[donor * 3 + 2]
        nrm = wp.sqrt(nxv * nxv + nyv * nyv + nzv * nzv)
        if nrm < wp.float64(1e-12):
            flux[fid] = c * ph
            return
        t = wp.abs(c)
        if axis == 0:
            nxv = nxv * t
        elif axis == 1:
            nyv = nyv * t
        else:
            nzv = nzv * t
        a_eff = alpha[donor]
        if c > wp.float64(0.0):
            if axis == 0:
                a_eff = a_eff - normals[donor * 3] * (wp.float64(1.0) - t)
            elif axis == 1:
                a_eff = a_eff - normals[donor * 3 + 1] * (wp.float64(1.0) - t)
            else:
                a_eff = a_eff - normals[donor * 3 + 2] * (wp.float64(1.0) - t)
        nrm_eff = wp.sqrt(nxv * nxv + nyv * nyv + nzv * nzv)
        if nrm_eff <= wp.float64(1e-30):
            flux[fid] = c * ph
            return
        u = nxv / nrm_eff
        v = nyv / nrm_eff
        w = nzv / nrm_eff
        au = wp.abs(u); av = wp.abs(v); aw = wp.abs(w)
        aa = wp.max(au, wp.max(av, aw))
        cc = wp.min(au, wp.min(av, aw))
        bb = au + av + aw - aa - cc
        a_off = wp.float64(0.0)
        if u < wp.float64(0.0):
            a_off += au
        if v < wp.float64(0.0):
            a_off += av
        if w < wp.float64(0.0):
            a_off += aw
        a_scaled = a_eff / nrm_eff + a_off
        flux[fid] = c * _plic_volume(aa, bb, cc, a_scaled)

    @wp.kernel
    def _plic_update_axis_kernel(phi: wp.array(dtype=wp.float64),
                                 flux: wp.array(dtype=wp.float64),
                                 out: wp.array(dtype=wp.float64),
                                 axis: int, nx: int, ny: int, nz: int):
        """Single-axis conservative PLIC update (no zero-filled dummy buffers)."""
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        if axis == 0:
            fxi = i * ny * nz + j * nz + k
            out[idx] = phi[idx] + flux[fxi] - flux[fxi + ny * nz]
        elif axis == 1:
            fyi = (i * (ny + 1) + j) * nz + k
            out[idx] = phi[idx] + flux[fyi] - flux[fyi + nz]
        else:
            fzi = (i * ny + j) * (nz + 1) + k
            out[idx] = phi[idx] + flux[fzi] - flux[fzi + 1]

    @wp.kernel
    def _plic_wy_cref_kernel(phi: wp.array(dtype=wp.float64),
                             c_ref: wp.array(dtype=wp.float64),
                             n_cells: int):
        """Freeze Weymouth-Yue (2010) indicator c_ref = 1 if phi_0 > 0.5 else 0."""
        idx = wp.tid()
        if idx >= n_cells:
            return
        if phi[idx] > wp.float64(0.5):
            c_ref[idx] = wp.float64(1.0)
        else:
            c_ref[idx] = wp.float64(0.0)

    @wp.kernel
    def _plic_update_axis_wy_kernel(phi: wp.array(dtype=wp.float64),
                                    flux: wp.array(dtype=wp.float64),
                                    cfl: wp.array(dtype=wp.float64),
                                    c_ref: wp.array(dtype=wp.float64),
                                    out: wp.array(dtype=wp.float64),
                                    axis: int, nx: int, ny: int, nz: int):
        """Weymouth-Yue (2010) 1D conservative update with dilatation correction."""
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        val = wp.float64(0.0)
        cr = c_ref[idx]
        if axis == 0:
            fxi = i * ny * nz + j * nz + k
            fxi_r = fxi + ny * nz
            val = phi[idx] + flux[fxi] - flux[fxi_r] + cr * (cfl[fxi_r] - cfl[fxi])
        elif axis == 1:
            fyi = (i * (ny + 1) + j) * nz + k
            fyi_r = fyi + nz
            val = phi[idx] + flux[fyi] - flux[fyi_r] + cr * (cfl[fyi_r] - cfl[fyi])
        else:
            fzi = (i * ny + j) * (nz + 1) + k
            fzi_r = fzi + 1
            val = phi[idx] + flux[fzi] - flux[fzi_r] + cr * (cfl[fzi_r] - cfl[fzi])
        if val < wp.float64(0.0):
            val = wp.float64(0.0)
        elif val > wp.float64(1.0):
            val = wp.float64(1.0)
        out[idx] = val


    @wp.kernel
    def _plic_update_kernel(phi: wp.array(dtype=wp.float64),
                            fx: wp.array(dtype=wp.float64),
                            fy: wp.array(dtype=wp.float64),
                            fz: wp.array(dtype=wp.float64),
                            out: wp.array(dtype=wp.float64),
                            nx: int, ny: int, nz: int):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        fxi = i * ny * nz + j * nz + k
        fyi = (i * (ny + 1) + j) * nz + k
        fzi = (i * ny + j) * (nz + 1) + k
        out[idx] = (phi[idx] + fx[fxi] - fx[fxi + ny * nz]
                    + fy[fyi] - fy[fyi + nz]
                    + fz[fzi] - fz[fzi + 1])

    @wp.kernel
    def _plic_volume_atomic_kernel(n_sorted: wp.array(dtype=wp.float64),
                                   a_scaled: wp.array(dtype=wp.float64),
                                   out: wp.array(dtype=wp.float64)):
        i = wp.tid()
        out[i] = _plic_volume(n_sorted[i * 3], n_sorted[i * 3 + 1],
                              n_sorted[i * 3 + 2], a_scaled[i])

    @wp.kernel
    def _plic_copy_clip01_kernel(src: wp.array(dtype=wp.float64),
                                 dst: wp.array(dtype=wp.float64),
                                 n: int, clip_out: int):
        i = wp.tid()
        if i >= n:
            return
        v = src[i]
        if clip_out != 0:
            v = wp.clamp(v, wp.float64(0.0), wp.float64(1.0))
        dst[i] = v


def _limiter(phi_a, dcomp):
    phi_a = phi_a.numpy() if hasattr(phi_a, "numpy") else phi_a
    dcomp = dcomp.numpy() if hasattr(dcomp, "numpy") else dcomp
    tiny = 1e-12
    up = np.where(dcomp > tiny, (1.0 - phi_a) / np.maximum(dcomp, tiny), 1.0)
    lo = np.where(dcomp < -tiny, phi_a / np.maximum(-dcomp, tiny), 1.0)
    return float(np.clip(min(up.min(), lo.min()), 0.0, 1.0))


def vof_step_warp(phi, uf, vf, wf, dt, dx, dy, dz,
                  compression=0.5, max_co=None):
    if not WARP_AVAILABLE:
        from .vof import vof_step
        return vof_step(phi, uf, vf, wf, dt, dx, dy, dz,
                        compression=compression, max_co=max_co)
    f = np.ascontiguousarray(phi, dtype=np.float64)
    ux = np.ascontiguousarray(uf, dtype=np.float64)
    uy = np.ascontiguousarray(vf, dtype=np.float64)
    uz = np.ascontiguousarray(wf, dtype=np.float64)
    nx, ny, nz = f.shape
    if max_co is not None:
        co = max(np.abs(ux).max() * dt / dx,
                 np.abs(uy).max() * dt / dy,
                 np.abs(uz).max() * dt / dz)
        nsub = int(np.ceil(co / max_co)) if co > max_co else 1
    else:
        nsub = 1
    sub_dt = dt / nsub
    phi_w = wp.from_numpy(f.ravel(), device=_DEV)
    ux_w = wp.from_numpy(ux.ravel(), device=_DEV)
    uy_w = wp.from_numpy(uy.ravel(), device=_DEV)
    uz_w = wp.from_numpy(uz.ravel(), device=_DEV)
    cf = wp.float64(compression)
    for _ in range(nsub):
        nrm = wp.zeros(nx * ny * nz * 3, dtype=wp.float64, device=_DEV)
        wp.launch(_normal_kernel, dim=nx * ny * nz,
                  inputs=[phi_w, nx, ny, nz, wp.float64(dx), wp.float64(dy), wp.float64(dz), nrm],
                  device=_DEV)
        upx = wp.zeros((nx + 1) * ny * nz, dtype=wp.float64, device=_DEV)
        upy = wp.zeros(nx * (ny + 1) * nz, dtype=wp.float64, device=_DEV)
        upz = wp.zeros(nx * ny * (nz + 1), dtype=wp.float64, device=_DEV)
        wp.launch(_upwind_x, dim=(nx + 1) * ny * nz, inputs=[phi_w, ux_w, upx, nx, ny, nz], device=_DEV)
        wp.launch(_upwind_y, dim=nx * (ny + 1) * nz, inputs=[phi_w, uy_w, upy, nx, ny, nz], device=_DEV)
        wp.launch(_upwind_z, dim=nx * ny * (nz + 1), inputs=[phi_w, uz_w, upz, nx, ny, nz], device=_DEV)
        fx = wp.zeros_like(upx); fy = wp.zeros_like(upy); fz = wp.zeros_like(upz)
        wp.launch(_mul_u_kernel, dim=(nx + 1) * ny * nz, inputs=[ux_w, upx, fx, (nx + 1) * ny * nz], device=_DEV)
        wp.launch(_mul_u_kernel, dim=nx * (ny + 1) * nz, inputs=[uy_w, upy, fy, nx * (ny + 1) * nz], device=_DEV)
        wp.launch(_mul_u_kernel, dim=nx * ny * (nz + 1), inputs=[uz_w, upz, fz, nx * ny * (nz + 1)], device=_DEV)
        cpx = wp.zeros_like(upx); cpy = wp.zeros_like(upy); cpz = wp.zeros_like(upz)
        wp.launch(_comp_x, dim=(nx + 1) * ny * nz, inputs=[ux_w, upx, nrm, cpx, cf, nx, ny, nz], device=_DEV)
        wp.launch(_comp_y, dim=nx * (ny + 1) * nz, inputs=[uy_w, upy, nrm, cpy, cf, nx, ny, nz], device=_DEV)
        wp.launch(_comp_z, dim=nx * ny * (nz + 1), inputs=[uz_w, upz, nrm, cpz, cf, nx, ny, nz], device=_DEV)
        phi_a = wp.zeros(nx * ny * nz, dtype=wp.float64, device=_DEV)
        dcomp = wp.zeros(nx * ny * nz, dtype=wp.float64, device=_DEV)
        out = wp.zeros(nx * ny * nz, dtype=wp.float64, device=_DEV)
        wp.launch(_flux_update_kernel, dim=nx * ny * nz,
                  inputs=[phi_w, fx, fx, fy, fy, fz, fz, phi_a, wp.float64(sub_dt),
                          wp.float64(1.0 / dx), wp.float64(1.0 / dy), wp.float64(1.0 / dz),
                          nx, ny, nz], device=_DEV)
        wp.launch(_div_comp_kernel, dim=nx * ny * nz,
                  inputs=[cpx, cpy, cpz, dcomp, wp.float64(sub_dt),
                          wp.float64(1.0 / dx), wp.float64(1.0 / dy), wp.float64(1.0 / dz),
                          nx, ny, nz], device=_DEV)
        lam = wp.float64(_limiter(phi_a, dcomp))
        wp.launch(_final_kernel, dim=nx * ny * nz,
                  inputs=[phi_a, dcomp, out, lam, nx * ny * nz], device=_DEV)
        phi_w, out = out, phi_w
    return phi_w.numpy().reshape(nx, ny, nz)


_PLIC_BUF_CACHE: dict[tuple[int, int, int], dict] = {}


def _get_plic_buffers(nx: int, ny: int, nz: int) -> dict:
    key = (nx, ny, nz)
    buf = _PLIC_BUF_CACHE.get(key)
    if buf is not None:
        return buf
    nc = nx * ny * nz
    fn0 = (nx + 1) * ny * nz
    fn1 = nx * (ny + 1) * nz
    fn2 = nx * ny * (nz + 1)
    buf = {
        "phi_a": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "phi_b": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "c_ref": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "nrm_raw": wp.zeros(nc * 3, dtype=wp.float64, device=_DEV),
        "nrm_fixed": wp.zeros(nc * 3, dtype=wp.float64, device=_DEV),
        "nrm_now": wp.zeros(nc * 3, dtype=wp.float64, device=_DEV),
        "alpha": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "cfl": [
            wp.zeros(fn0, dtype=wp.float64, device=_DEV),
            wp.zeros(fn1, dtype=wp.float64, device=_DEV),
            wp.zeros(fn2, dtype=wp.float64, device=_DEV),
        ],
        "flux": [
            wp.zeros(fn0, dtype=wp.float64, device=_DEV),
            wp.zeros(fn1, dtype=wp.float64, device=_DEV),
            wp.zeros(fn2, dtype=wp.float64, device=_DEV),
        ],
        "fn": (fn0, fn1, fn2),
    }
    _PLIC_BUF_CACHE[key] = buf
    return buf


def interface_normals_warp(phi: np.ndarray, dx: float = 1.0, dy: float = 1.0,
                           dz: float = 1.0) -> np.ndarray:
    """GPU Warp implementation of ``plic_flux.interface_normals``."""
    if not WARP_AVAILABLE:
        from .plic_flux import interface_normals
        return interface_normals(phi, dx, dy, dz)
    p = np.ascontiguousarray(phi, dtype=np.float64)
    nx, ny, nz = p.shape
    buf = _get_plic_buffers(nx, ny, nz)
    wp.copy(buf["phi_a"], wp.from_numpy(p.ravel(), device="cpu"))
    wp.launch(_interface_normals_kernel, dim=nx * ny * nz,
              inputs=[buf["phi_a"], buf["nrm_raw"],
                      wp.float64(dx), wp.float64(dy), wp.float64(dz),
                      int(nx), int(ny), int(nz), 0],
              device=_DEV)
    return buf["nrm_raw"].numpy().reshape(nx, ny, nz, 3)


def _cfl_from_velocity(vel, shape, axis, dt, h):
    nax = shape[axis]
    fshape = list(shape)
    fshape[axis] = nax + 1
    v = np.asarray(vel, dtype=np.float64)
    if v.ndim == 1:
        dshape = [1, 1, 1]
        dshape[axis] = nax + 1
        cfl = np.broadcast_to(v.reshape(dshape), fshape).astype(np.float64).copy()
    else:
        cfl = np.array(v, dtype=np.float64).reshape(fshape)
    cfl = cfl * (dt / h)
    if axis == 0:
        cfl[0, :, :] = 0.0; cfl[-1, :, :] = 0.0
    elif axis == 1:
        cfl[:, 0, :] = 0.0; cfl[:, -1, :] = 0.0
    else:
        cfl[:, :, 0] = 0.0; cfl[:, :, -1] = 0.0
    return np.clip(cfl, -1.0, 1.0)


def plic_flux_step_warp(phi, vel_face, dt, dx, normals=None, alpha_method="fast",
                        reuse_normals=False, use_warp=True, warp_precision="fp64",
                        return_fluxes=True, axis_order=None, weymouth_yue=False):
    """GPU-resident directionally-split PLIC sweep (zero host sync inside axis loop)."""
    if not WARP_AVAILABLE:
        from .plic_flux import plic_flux_step
        return plic_flux_step(phi, vel_face, dt, dx, normals=normals,
                              alpha_method=alpha_method, reuse_normals=reuse_normals,
                              use_warp=False, warp_precision=warp_precision,
                              axis_order=axis_order, weymouth_yue=weymouth_yue)
    p = np.ascontiguousarray(phi, dtype=np.float64)
    nx, ny, nz = p.shape
    nc = nx * ny * nz
    hx, hy, hz = (float(dx) if np.isscalar(dx) else float(dx[0]),
                  float(dx) if np.isscalar(dx) else float(dx[1]),
                  float(dx) if np.isscalar(dx) else float(dx[2]))
    hval = (hx, hy, hz)

    order = (0, 1, 2) if axis_order is None else tuple(int(a) for a in axis_order)

    buf = _get_plic_buffers(nx, ny, nz)
    pcur = buf["phi_a"]
    out = buf["phi_b"]
    c_ref = buf["c_ref"]
    nrm_raw = buf["nrm_raw"]
    nrm_fixed = buf["nrm_fixed"]
    nrm_now = buf["nrm_now"]
    alpha_w = buf["alpha"]

    wp.copy(pcur, wp.from_numpy(p.ravel(), device="cpu"))

    if weymouth_yue:
        wp.launch(_plic_wy_cref_kernel, dim=nc,
                  inputs=[pcur, c_ref, int(nc)],
                  device=_DEV)

    # Upload / compute face CFL arrays on GPU once before the 3-axis sweep
    for axis in range(3):
        v = np.asarray(vel_face[axis], dtype=np.float64)
        if v.ndim == 1:
            cfl_host = _cfl_from_velocity(v, p.shape, axis, dt, hval[axis])
            wp.copy(buf["cfl"][axis], wp.from_numpy(np.ascontiguousarray(cfl_host).ravel(), device="cpu"))
        else:
            vel_w = wp.from_numpy(np.ascontiguousarray(v).ravel(), device=_DEV)
            wp.launch(_cfl_face_kernel, dim=buf["fn"][axis],
                      inputs=[vel_w, buf["cfl"][axis], wp.float64(dt / hval[axis]),
                              int(axis), int(nx), int(ny), int(nz)],
                      device=_DEV)

    # Initial normal reconstruction on GPU (or upload caller-supplied normals)
    if normals is not None:
        m_arr = np.ascontiguousarray(normals, dtype=np.float64).ravel()
        wp.copy(nrm_raw, wp.from_numpy(m_arr, device="cpu"))
    else:
        wp.launch(_interface_normals_kernel, dim=nc,
                  inputs=[pcur, nrm_raw, wp.float64(hx), wp.float64(hy), wp.float64(hz),
                          int(nx), int(ny), int(nz), 0],
                  device=_DEV)

    # Canonicalise & normalise fixed normals once (matching plic_flux_step:
    # only orient caller-supplied normals; WLS/Youngs normals are already oriented)
    ext_flip = 1 if normals is not None else 0
    wp.launch(_plic_canonical_normal_kernel, dim=nc,
              inputs=[nrm_raw, pcur, nrm_fixed,
                      wp.float64(hx), wp.float64(hy), wp.float64(hz),
                      int(nx), int(ny), int(nz), 0, 0, ext_flip],
              device=_DEV)

    # 3-axis sweep: 100% GPU-resident, zero D2H/H2D or allocations inside loop
    for step_idx, axis in enumerate(order):
        if (not reuse_normals) and (normals is None) and step_idx > 0:
            wp.launch(_interface_normals_kernel, dim=nc,
                      inputs=[pcur, nrm_fixed, wp.float64(hx), wp.float64(hy), wp.float64(hz),
                              int(nx), int(ny), int(nz), 0],
                      device=_DEV)
        wp.launch(_plic_canonical_normal_kernel, dim=nc,
                  inputs=[nrm_fixed, pcur, nrm_now,
                          wp.float64(hx), wp.float64(hy), wp.float64(hz),
                          int(nx), int(ny), int(nz), 0, 0, ext_flip if reuse_normals else 0],
                  device=_DEV)
        wp.launch(_plic_alpha_flat_kernel, dim=nc,
                  inputs=[nrm_now, pcur, alpha_w, int(nc)],
                  device=_DEV)
        wp.launch(_plic_flux_kernel, dim=buf["fn"][axis],
                  inputs=[pcur, nrm_now, alpha_w, buf["cfl"][axis], buf["flux"][axis],
                          int(axis), int(nx), int(ny), int(nz), pcur, wp.float64(0.0)],
                  device=_DEV)
        if weymouth_yue:
            wp.launch(_plic_update_axis_wy_kernel, dim=nc,
                      inputs=[pcur, buf["flux"][axis], buf["cfl"][axis], c_ref, out,
                              int(axis), int(nx), int(ny), int(nz)],
                      device=_DEV)
        else:
            wp.launch(_plic_update_axis_kernel, dim=nc,
                      inputs=[pcur, buf["flux"][axis], out,
                              int(axis), int(nx), int(ny), int(nz)],
                      device=_DEV)
        pcur, out = out, pcur

    phi_out = pcur.numpy().reshape(nx, ny, nz)
    if return_fluxes:
        fluxes = [
            buf["flux"][0].numpy().reshape(nx + 1, ny, nz),
            buf["flux"][1].numpy().reshape(nx, ny + 1, nz),
            buf["flux"][2].numpy().reshape(nx, ny, nz + 1),
        ]
    else:
        fluxes = None
    return phi_out, fluxes


def plic_volume_warp(n_sorted, a_scaled):
    """Atomic FP64 helper: _plic_volume on pre-sorted unit components."""
    if not WARP_AVAILABLE:
        raise RuntimeError("Warp is not available")
    ns = np.ascontiguousarray(n_sorted, dtype=np.float64).reshape(-1, 3)
    a = np.ascontiguousarray(a_scaled, dtype=np.float64).ravel()
    out = wp.zeros(a.size, dtype=wp.float64, device=_DEV)
    wp.launch(_plic_volume_atomic_kernel, dim=a.size,
              inputs=[wp.from_numpy(ns.ravel(), device=_DEV),
                      wp.from_numpy(a, device=_DEV), out], device=_DEV)
    return out.numpy()


def void_plic_planes(phi, nx, ny, nz, dx, dy, dz, mirror_y, threshold=None):
    """Borrow the VOF workspace until the next sweep. All geometry stays on GPU."""
    buf = _get_plic_buffers(nx, ny, nz)
    raw, normal, alpha = buf["nrm_raw"], buf["nrm_now"], buf["alpha"]
    nc = nx * ny * nz
    grid = [wp.float64(dx), wp.float64(dy), wp.float64(dz), nx, ny, nz]
    wp.launch(_interface_normals_kernel, dim=nc, inputs=[phi, raw, *grid, 1], device=_DEV)
    wp.launch(_plic_canonical_normal_kernel, dim=nc,
              inputs=[raw, phi, normal, *grid, int(mirror_y), 1, 0], device=_DEV)
    wp.launch(_plic_alpha_flat_kernel, dim=nc, inputs=[normal, phi, alpha, nc], device=_DEV)
    if threshold is None:
        from .void_mode import void_threshold
        threshold = void_threshold()
    wp.launch(_void_subcell_geometry, dim=nc, inputs=[
        phi, normal, alpha, nx, ny, nz, wp.float64(threshold)], device=_DEV)
    return normal, alpha


def void_surface_density(phi, planes, out, nx, ny, nz, dx, dy, dz):
    """Freeze A/V on the supplied PLIC planes before the transport sweep reuses them."""
    wp.launch(_void_surface_density, dim=nx*ny*nz, inputs=[
        phi, *planes, out, nx, ny, nz, wp.float64(dx), wp.float64(dy), wp.float64(dz)],
        device=_DEV)
    return out


def plic_flux_step_device(
    phi_in_w,
    phi_out_w,
    u_comps_w,
    flux_out_w,
    dt: float,
    hx: float,
    hy: float,
    hz: float,
    nx: int,
    ny: int,
    nz: int,
    reuse_normals: bool = False,
    axis_order=(0, 1, 2),
    weymouth_yue: bool = True,
    clip_output: bool = True,
    void_threshold: float = 0.0,
    mirror_y: bool = False,
    initial_planes=None,
    budget_checked: bool = False,
    c_ref_override=None,
):
    """One PLIC substep. Single-phase WY needs <= 1/2 cell inflow and outflow.

    The resident driver enforces this before subcycling. For standalone
    calls reject an excessive step before computing any clipped CFL.
    """
    nc = int(nx * ny * nz)
    order = tuple(int(a) for a in axis_order)
    hval = (float(hx), float(hy), float(hz))
    buf = _get_plic_buffers(nx, ny, nz)
    pcur = buf["phi_a"]
    out = buf["phi_b"]
    c_ref = c_ref_override if c_ref_override is not None else buf["c_ref"]
    nrm_raw = buf["nrm_raw"]
    nrm_fixed = buf["nrm_fixed"]
    nrm_now = buf["nrm_now"]
    alpha_w = buf["alpha"]

    if void_threshold > 0 and weymouth_yue and not budget_checked:
        from .void_transport import volume_budget
        scale = wp.vec3d(*(float(dt)/h for h in hval))
        if "budget_flag" not in buf:
            buf["budget_flag"] = wp.zeros(1, dtype=wp.float64, device=_DEV)
        flag = buf["budget_flag"]
        flag.zero_()
        wp.launch(volume_budget, dim=nc, inputs=[*u_comps_w, flag, scale, ny, nz, 1], device=_DEV)
        if flag.numpy()[0] != 0.:
            raise ValueError("Single-phase WY volume budget exceeded. Subcycle the step.")
    wp.copy(pcur, phi_in_w, count=nc)
    if weymouth_yue and c_ref_override is None:
        wp.launch(_plic_wy_cref_kernel, dim=nc, inputs=[pcur, c_ref, nc], device=_DEV)

    for axis in range(3):
        wp.launch(
            _cfl_face_kernel,
            dim=buf["fn"][axis],
            inputs=[u_comps_w[axis], buf["cfl"][axis], wp.float64(float(dt) / hval[axis]),
                    int(axis), int(nx), int(ny), int(nz)],
            device=_DEV,
        )

    if initial_planes is not None and (void_threshold <= 0 or reuse_normals):
        raise ValueError("Step-start planes require single-phase reconstruction per sweep")
    if void_threshold > 0 and not reuse_normals:
        if initial_planes is None:
            initial_planes = void_plic_planes(pcur, nx, ny, nz, hx, hy, hz, mirror_y, void_threshold)
    else:
        wp.launch(_interface_normals_kernel, dim=nc,
                  inputs=[pcur, nrm_raw, wp.float64(hval[0]), wp.float64(hval[1]), wp.float64(hval[2]),
                          int(nx), int(ny), int(nz), int(void_threshold > 0.0)],
                  device=_DEV)
        wp.launch(_plic_canonical_normal_kernel, dim=nc,
                  inputs=[nrm_raw, pcur, nrm_fixed,
                          wp.float64(hval[0]), wp.float64(hval[1]), wp.float64(hval[2]),
                          int(nx), int(ny), int(nz), int(mirror_y), 0, 0],
                  device=_DEV)

    for step_idx, axis in enumerate(order):
        if (not reuse_normals) and step_idx > 0:
            wp.launch(_interface_normals_kernel, dim=nc,
                      inputs=[pcur, nrm_fixed, wp.float64(hval[0]), wp.float64(hval[1]), wp.float64(hval[2]),
                              int(nx), int(ny), int(nz), int(void_threshold > 0.0)],
                      device=_DEV)
        if step_idx == 0 and initial_planes is not None:
            normal, alpha = initial_planes
        else:
            wp.launch(_plic_canonical_normal_kernel, dim=nc,
                      inputs=[nrm_fixed, pcur, nrm_now,
                              wp.float64(hval[0]), wp.float64(hval[1]), wp.float64(hval[2]),
                              int(nx), int(ny), int(nz), int(mirror_y), int(void_threshold > 0.0), 0],
                      device=_DEV)
            wp.launch(_plic_alpha_flat_kernel, dim=nc, inputs=[nrm_now, pcur, alpha_w, nc], device=_DEV)
            normal, alpha = nrm_now, alpha_w
        flux_w = flux_out_w[axis]
        wp.launch(_plic_flux_kernel, dim=buf["fn"][axis],
                  inputs=[pcur, normal, alpha, buf["cfl"][axis], flux_w,
                          int(axis), int(nx), int(ny), int(nz), phi_in_w, wp.float64(void_threshold)],
                  device=_DEV)
        if weymouth_yue and void_threshold > 0.0:
            from .void_transport import limit_flux, wy_update
            wp.launch(limit_flux, dim=nc, inputs=[
                pcur, buf["cfl"][axis], flux_w, axis, ny, nz], device=_DEV)
            wp.launch(wy_update, dim=nc, inputs=[
                pcur, flux_w, buf["cfl"][axis], c_ref, out, axis, ny, nz], device=_DEV)
        elif weymouth_yue:
            wp.launch(_plic_update_axis_wy_kernel, dim=nc,
                      inputs=[pcur, flux_w, buf["cfl"][axis], c_ref, out,
                              int(axis), int(nx), int(ny), int(nz)],
                      device=_DEV)
        else:
            wp.launch(_plic_update_axis_kernel, dim=nc,
                      inputs=[pcur, flux_w, out, int(axis), int(nx), int(ny), int(nz)],
                      device=_DEV)
        pcur, out = out, pcur

    wp.launch(_plic_copy_clip01_kernel, dim=nc,
              inputs=[pcur, phi_out_w, nc, int(clip_output and not (void_threshold > 0 and weymouth_yue))], device=_DEV)
    return phi_out_w
