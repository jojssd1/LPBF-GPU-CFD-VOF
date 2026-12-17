# -*- coding: utf-8 -*-
"""Full GPU-resident LPBF thermo-fluid-VOF-laser step orchestrator (Scheme C).

Keeps all persistent 3-D fields (phi, T, fl, T_peak, velocity u, pressure p,
laser power, capillary curvature, and force/drag buffers) resident in GPU VRAM
across time steps, eliminating per-step CPU NumPy glue and ~20-30 host-device
round-trips per step. Host downloads happen only for lightweight scalar
reductions (for adaptive-dt & conservation gates) and at audit/VTK/final steps.

Zero Python ternary expressions inside @wp.kernel / @wp.func (Warp 1.4.2 safe).
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np

from .faces import FaceMesh
from .forces_warp import (
    WARP_AVAILABLE as FORCES_WARP_AVAILABLE,
    curvature_device,
    hysing_mu_cap_device,
    marangoni_csf_faces_device,
)
from .gfm_warp import (
    WARP_AVAILABLE as GFM_WARP_AVAILABLE,
    eval_mu_of_T_device,
    get_fused_mg_state,
    run_fused_visc_mg_device,
)
from .momentum_advect_warp import advect_momentum_mac_device
from .recoil_warp import recoil_csf_lit_device, recoil_gfm_device
from .two_fluid_thermal import two_fluid_thermal_step_device
from .viscous import uniform_geometry
from .vof_warp import WARP_AVAILABLE as VOF_WARP_AVAILABLE, plic_flux_step_device
from .warp_kernels import WARP_AVAILABLE as RT_WARP_AVAILABLE, trace_keyhole_rays_device

try:
    import warp as wp
    wp.init()
    WARP_AVAILABLE = True
    _DEV = "cuda" if wp.is_cuda_available() else "cpu"
except Exception:  # pragma: no cover
    wp = None
    WARP_AVAILABLE = False
    _DEV = "cpu"


_RED_THREADS = 256
_WY_AXIS_ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


if WARP_AVAILABLE:
    @wp.kernel
    def _apply_sigmaT_cap_fl_gate_kernel(
        kappa_in: wp.array(dtype=wp.float64),
        T_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        kappa_out: wp.array(dtype=wp.float64),
        sigma: wp.float64,
        dgamma_dT: wp.float64,
        T_liq: wp.float64,
        do_sigma_T: int,
        do_cap_fl_gate: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        kap = kappa_in[idx]
        if do_sigma_T != 0 and sigma > wp.float64(0.0):
            dT = T_arr[idx] - T_liq
            if dT < wp.float64(0.0):
                dT = wp.float64(0.0)
            sig_T = wp.clamp(sigma + dgamma_dT * dT, wp.float64(0.25) * sigma, sigma)
            kap = kap * (sig_T / sigma)

        if do_cap_fl_gate != 0:
            i = idx / (ny * nz)
            rem = idx - i * ny * nz
            j = rem / nz
            k = rem - j * nz
            sx = ny * nz
            fl_cap = wp.float64(0.0)
            if phi_arr[idx] >= wp.float64(0.5):
                fl_cap = fl_arr[idx]
            else:
                if i > 0:
                    nb = idx - sx
                    if phi_arr[nb] >= wp.float64(0.5) and fl_arr[nb] > fl_cap:
                        fl_cap = fl_arr[nb]
                if i < nx - 1:
                    nb = idx + sx
                    if phi_arr[nb] >= wp.float64(0.5) and fl_arr[nb] > fl_cap:
                        fl_cap = fl_arr[nb]
                if j > 0:
                    nb = idx - nz
                    if phi_arr[nb] >= wp.float64(0.5) and fl_arr[nb] > fl_cap:
                        fl_cap = fl_arr[nb]
                if j < ny - 1:
                    nb = idx + nz
                    if phi_arr[nb] >= wp.float64(0.5) and fl_arr[nb] > fl_cap:
                        fl_cap = fl_arr[nb]
                if k > 0:
                    nb = idx - 1
                    if phi_arr[nb] >= wp.float64(0.5) and fl_arr[nb] > fl_cap:
                        fl_cap = fl_arr[nb]
                if k < nz - 1:
                    nb = idx + 1
                    if phi_arr[nb] >= wp.float64(0.5) and fl_arr[nb] > fl_cap:
                        fl_cap = fl_arr[nb]
            t_cap = wp.clamp(fl_cap / wp.float64(0.5), wp.float64(0.0), wp.float64(1.0))
            fl_gate = t_cap * t_cap * (wp.float64(3.0) - wp.float64(2.0) * t_cap)
            kap = kap * fl_gate
        kappa_out[idx] = kap

    @wp.kernel
    def _mushy_drag_cell_kernel(
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        beta_out: wp.array(dtype=wp.float64),
        mushy_C: wp.float64,
        mushy_eps: wp.float64,
        n_cells: int,
    ):
        i = wp.tid()
        if i >= n_cells:
            return
        efl = wp.clamp(fl_arr[i] + (wp.float64(1.0) - phi_arr[i]), wp.float64(0.0), wp.float64(1.0))
        om = wp.float64(1.0) - efl
        beta_out[i] = mushy_C * (om * om) / (efl * efl * efl + mushy_eps)

    @wp.kernel
    def _pack_axis_from_3d_kernel(
        comp3d: wp.array(dtype=wp.float64),
        idx_axis: wp.array(dtype=wp.int32),
        dst_f: wp.array(dtype=wp.float64),
        add_val: wp.float64,
        axis: int,
        nx: int,
        ny: int,
        nz: int,
        n_unk: int,
    ):
        t = wp.tid()
        if t >= n_unk:
            return
        fid3 = int(0)
        if axis == 0:
            fid3 = t + ny * nz
        elif axis == 1:
            sy = (ny - 1) * nz
            i = t / sy
            rem = t - i * sy
            j_int = rem / nz
            k = rem - j_int * nz
            fid3 = (i * (ny + 1) + (j_int + 1)) * nz + k
        else:
            ij = t / (nz - 1)
            k_int = t - ij * (nz - 1)
            fid3 = ij * (nz + 1) + (k_int + 1)
        dst_f[idx_axis[t]] = comp3d[fid3] + add_val

    @wp.kernel
    def _unpack_axis_to_3d_kernel(
        src_f: wp.array(dtype=wp.float64),
        idx_axis: wp.array(dtype=wp.int32),
        comp3d: wp.array(dtype=wp.float64),
        axis: int,
        nx: int,
        ny: int,
        nz: int,
        n_unk: int,
    ):
        t = wp.tid()
        if t >= n_unk:
            return
        fid3 = int(0)
        if axis == 0:
            fid3 = t + ny * nz
        elif axis == 1:
            sy = (ny - 1) * nz
            i = t / sy
            rem = t - i * sy
            j_int = rem / nz
            k = rem - j_int * nz
            fid3 = (i * (ny + 1) + (j_int + 1)) * nz + k
        else:
            ij = t / (nz - 1)
            k_int = t - ij * (nz - 1)
            fid3 = ij * (nz + 1) + (k_int + 1)
        comp3d[fid3] = src_f[idx_axis[t]]

    @wp.kernel
    def _extract_uz_top_kernel(
        uz3d: wp.array(dtype=wp.float64),
        uz_top_out: wp.array(dtype=wp.float64),
        add_val: wp.float64,
        nx: int,
        ny: int,
        nz: int,
    ):
        ij = wp.tid()
        if ij < nx * ny:
            uz_top_out[ij] = uz3d[ij * (nz + 1) + nz] + add_val

    @wp.kernel
    def _write_uz_top_kernel(
        uz_top_in: wp.array(dtype=wp.float64),
        uz3d: wp.array(dtype=wp.float64),
        nx: int,
        ny: int,
        nz: int,
    ):
        ij = wp.tid()
        if ij < nx * ny:
            uz3d[ij * (nz + 1) + nz] = uz_top_in[ij]

    @wp.kernel
    def _finalize_extra_drag_face_kernel(
        extra_f: wp.array(dtype=wp.float64),
        drag_f: wp.array(dtype=wp.float64),
        f_rec_lit: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        beta_cell: wp.array(dtype=wp.float64),
        left: wp.array(dtype=wp.int32),
        right: wp.array(dtype=wp.int32),
        rho_f: wp.array(dtype=wp.float64),
        u_f: wp.array(dtype=wp.float64),
        rho_l: wp.float64,
        rho_g: wp.float64,
        dt: wp.float64,
        has_extra: int,
        has_rec_lit: int,
        no_rf_gate: int,
        n_faces: int,
    ):
        f = wp.tid()
        if f >= n_faces:
            return
        il = left[f]
        ir = right[f]
        ph = wp.float64(0.5) * (phi_arr[il] + phi_arr[ir])
        rf = rho_g + (rho_l - rho_g) * ph
        rho_f[f] = rf
        drag_f[f] = wp.float64(0.5) * (beta_cell[il] + beta_cell[ir])

        ex = wp.float64(0.0)
        if has_extra != 0:
            if ph >= wp.float64(1.0) / wp.float64(20.0):
                if no_rf_gate == 1:
                    ex = extra_f[f]
                else:
                    ex = extra_f[f] * (rf / rho_l)
        if has_rec_lit != 0:
            ex = ex + f_rec_lit[f]
        extra_f[f] = ex
        if has_extra != 0 or has_rec_lit != 0:
            u_f[f] = u_f[f] + dt * ex / rf

    @wp.kernel
    def _pure_gas_u_cap_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        phi: wp.array(dtype=wp.float64),
        scale_c: wp.array(dtype=wp.float64),
        u_cap: wp.float64,
        nx: int,
        ny: int,
        nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        if phi[idx] >= wp.float64(0.01):
            scale_c[idx] = wp.float64(1.0)
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        ucx = wp.float64(0.5) * (ux[(i * ny + j) * nz + k] + ux[((i + 1) * ny + j) * nz + k])
        ucy = wp.float64(0.5) * (uy[(i * (ny + 1) + j) * nz + k] + uy[(i * (ny + 1) + (j + 1)) * nz + k])
        ucz = wp.float64(0.5) * (uz[(i * ny + j) * (nz + 1) + k] + uz[(i * ny + j) * (nz + 1) + (k + 1)])
        umag = wp.sqrt(ucx * ucx + ucy * ucy + ucz * ucz)
        if umag > u_cap:
            scale_c[idx] = u_cap / wp.max(umag, wp.float64(1.0e-12))
        else:
            scale_c[idx] = wp.float64(1.0)

    @wp.kernel
    def _apply_gas_u_cap_faces_kernel(
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        phi: wp.array(dtype=wp.float64),
        scale_c: wp.array(dtype=wp.float64),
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
        pg = phi[idx] < wp.float64(0.01)
        if not pg:
            return
        sc = scale_c[idx]
        sx = ny * nz
        if i == 0:
            ux[(0 * ny + j) * nz + k] *= sc
        if i == nx - 1:
            ux[(nx * ny + j) * nz + k] *= sc
        if i < nx - 1:
            nb = idx + sx
            if phi[nb] < wp.float64(0.01):
                s_min = sc
                if scale_c[nb] < s_min:
                    s_min = scale_c[nb]
                ux[((i + 1) * ny + j) * nz + k] *= s_min
        if j == 0:
            uy[(i * (ny + 1) + 0) * nz + k] *= sc
        if j == ny - 1:
            uy[(i * (ny + 1) + ny) * nz + k] *= sc
        if j < ny - 1:
            nb = idx + nz
            if phi[nb] < wp.float64(0.01):
                s_min = sc
                if scale_c[nb] < s_min:
                    s_min = scale_c[nb]
                uy[(i * (ny + 1) + (j + 1)) * nz + k] *= s_min
        if k == 0:
            uz[(i * ny + j) * (nz + 1) + 0] *= sc
        if k == nz - 1:
            uz[(i * ny + j) * (nz + 1) + nz] *= sc
        if k < nz - 1:
            nb = idx + 1
            if phi[nb] < wp.float64(0.01):
                s_min = sc
                if scale_c[nb] < s_min:
                    s_min = scale_c[nb]
                uz[(i * ny + j) * (nz + 1) + (k + 1)] *= s_min

    @wp.kernel
    def _freeze_solid_columns_kernel(
        phi_adv: wp.array(dtype=wp.float64),
        phi_prev: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        n_metal: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        ij = wp.tid()
        if ij >= nx * ny:
            return
        base = ij * nz
        found = int(0)
        iz = int(0)
        for rev in range(n_metal):
            k = (n_metal - 1) - rev
            if found == 0 and phi_prev[base + k] > wp.float64(0.3):
                iz = k
                found = 1
        frozen = int(0)
        if found == 0:
            frozen = 1
        else:
            if fl_arr[base + iz] < wp.float64(0.5):
                frozen = 1
        if frozen != 0:
            for k in range(nz):
                phi_adv[base + k] = phi_prev[base + k]

    @wp.kernel
    def _freeze_solid_columns_full_kernel(
        phi_adv: wp.array(dtype=wp.float64),
        phi_prev: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        nx: int,
        ny: int,
        nz: int,
    ):
        """Powder-bed & multi-track safe solid column freeze: freezes column (i, j)
        only if NO cell in the entire column 0..nz-1 contains molten metal (phi>0.05 & fl>=0.05)."""
        ij = wp.tid()
        if ij >= nx * ny:
            return
        base = ij * nz
        has_liquid = int(0)
        for k in range(nz):
            if phi_prev[base + k] > wp.float64(0.05) and fl_arr[base + k] >= wp.float64(0.05):
                has_liquid = 1
        if has_liquid == 0:
            for k in range(nz):
                phi_adv[base + k] = phi_prev[base + k]

    @wp.kernel
    def _pin_solid_and_top_exit_kernel(
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        pin_metal: int,
        n_metal: int,
        n_top_exit: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        k = idx - (idx / nz) * nz
        if pin_metal > 0 and k < n_metal:
            if fl_arr[idx] < wp.float64(0.5):
                phi_arr[idx] = wp.float64(1.0)
        if n_top_exit > 0 and n_metal > 0 and (nz - n_top_exit) > (n_metal + 2):
            if k >= nz - n_top_exit:
                phi_arr[idx] = wp.float64(0.0)

    @wp.kernel
    def _post_thermal_update_kernel(
        T_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        T_peak_arr: wp.array(dtype=wp.float64),
        T_sol: wp.float64,
        inv_mushy: wp.float64,
        T_amb: wp.float64,
        n_metal: int,
        n_top_exit: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        k = idx - (idx / nz) * nz
        Tv = T_arr[idx]
        if n_top_exit > 0 and n_metal > 0 and (nz - n_top_exit) > (n_metal + 2):
            if k >= nz - n_top_exit:
                Tv = T_amb
                T_arr[idx] = Tv
                fl_arr[idx] = wp.float64(0.0)
                if Tv > T_peak_arr[idx]:
                    T_peak_arr[idx] = Tv
                return
        fl_v = wp.clamp((Tv - T_sol) * inv_mushy, wp.float64(0.0), wp.float64(1.0))
        fl_arr[idx] = fl_v
        if Tv > T_peak_arr[idx]:
            T_peak_arr[idx] = Tv

    @wp.kernel
    def _reduce_max_abs_f64_p1(arr: wp.array(dtype=wp.float64), p_out: wp.array(dtype=wp.float64),
                               n: int, n_red: int):
        tid = wp.tid()
        mx = wp.float64(0.0)
        idx = tid
        while idx < n:
            v = wp.abs(arr[idx])
            if v > mx:
                mx = v
            idx += n_red
        p_out[tid] = mx

    @wp.kernel
    def _reduce_sum_f64_p1(arr: wp.array(dtype=wp.float64), p_out: wp.array(dtype=wp.float64),
                           n: int, n_red: int):
        tid = wp.tid()
        acc = wp.float64(0.0)
        idx = tid
        while idx < n:
            acc += arr[idx]
            idx += n_red
        p_out[tid] = acc

    @wp.kernel
    def _reduce_sum_3_p2_kernel(r0: wp.array(dtype=wp.float64),
                                r1: wp.array(dtype=wp.float64),
                                r2: wp.array(dtype=wp.float64),
                                out_sc: wp.array(dtype=wp.float64),
                                offset: int,
                                n_red: int,
                                mode: int):
        """mode=0: all sum; mode=1: all max."""
        if wp.tid() == 0:
            a0 = wp.float64(0.0)
            a1 = wp.float64(0.0)
            a2 = wp.float64(0.0)
            for i in range(n_red):
                if mode == 0:
                    a0 += r0[i]
                    a1 += r1[i]
                    a2 += r2[i]
                else:
                    if r0[i] > a0:
                        a0 = r0[i]
                    if r1[i] > a1:
                        a1 = r1[i]
                    if r2[i] > a2:
                        a2 = r2[i]
            out_sc[offset + 0] = a0
            out_sc[offset + 1] = a1
            out_sc[offset + 2] = a2

    @wp.kernel
    def _step_end_scalars_p1(
        T_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        r_tmax: wp.array(dtype=wp.float64),
        r_tmin: wp.array(dtype=wp.float64),
        r_phisum: wp.array(dtype=wp.float64),
        n_cells: int,
        n_red: int,
    ):
        tid = wp.tid()
        tmx = wp.float64(-1.0e30)
        tmn = wp.float64(1.0e30)
        ps = wp.float64(0.0)
        idx = tid
        while idx < n_cells:
            tv = T_arr[idx]
            if tv > tmx:
                tmx = tv
            if tv < tmn:
                tmn = tv
            ps += phi_arr[idx]
            idx += n_red
        r_tmax[tid] = tmx
        r_tmin[tid] = tmn
        r_phisum[tid] = ps

    @wp.kernel
    def _step_end_scalars_p2(
        r_tmax: wp.array(dtype=wp.float64),
        r_tmin: wp.array(dtype=wp.float64),
        r_phisum: wp.array(dtype=wp.float64),
        out_sc: wp.array(dtype=wp.float64),
        n_red: int,
    ):
        if wp.tid() == 0:
            tmx = wp.float64(-1.0e30)
            tmn = wp.float64(1.0e30)
            ps = wp.float64(0.0)
            for i in range(n_red):
                if r_tmax[i] > tmx:
                    tmx = r_tmax[i]
                if r_tmin[i] < tmn:
                    tmn = r_tmin[i]
                ps += r_phisum[i]
            out_sc[0] = tmx
            out_sc[1] = tmn
            out_sc[2] = ps

    @wp.kernel
    def _audit_cells_p1(
        T_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        kappa_fs: wp.array(dtype=wp.float64),
        kappa_raw: wp.array(dtype=wp.float64),
        T_liq: wp.float64,
        nx: int,
        ny: int,
        nz: int,
        r_liq_cnt: wp.array(dtype=wp.float64),
        r_melt_all: wp.array(dtype=wp.float64),
        r_melt_met: wp.array(dtype=wp.float64),
        r_upool_max: wp.array(dtype=wp.float64),
        r_upool_sum: wp.array(dtype=wp.float64),
        r_upool_cnt: wp.array(dtype=wp.float64),
        r_ugas_max: wp.array(dtype=wp.float64),
        r_kap_max: wp.array(dtype=wp.float64),
        r_kraw_max: wp.array(dtype=wp.float64),
        n_red: int,
    ):
        tid = wp.tid()
        nc = nx * ny * nz
        c_liq = wp.float64(0.0)
        c_mall = wp.float64(0.0)
        c_mmet = wp.float64(0.0)
        up_mx = wp.float64(0.0)
        up_sm = wp.float64(0.0)
        up_ct = wp.float64(0.0)
        ug_mx = wp.float64(0.0)
        kp_mx = wp.float64(0.0)
        kr_mx = wp.float64(0.0)

        idx = tid
        while idx < nc:
            i = idx / (ny * nz)
            rem = idx - i * ny * nz
            j = rem / nz
            k = rem - j * nz
            tv = T_arr[idx]
            pv = phi_arr[idx]
            fv = fl_arr[idx]
            kv = wp.abs(kappa_fs[idx])
            if kv > kp_mx:
                kp_mx = kv
            krv = wp.abs(kappa_raw[idx])
            if krv > kr_mx:
                kr_mx = krv
            if fv > wp.float64(0.5):
                c_liq += wp.float64(1.0)
            if tv >= T_liq:
                c_mall += wp.float64(1.0)
                if pv > wp.float64(0.5):
                    c_mmet += wp.float64(1.0)

            ucx = wp.float64(0.5) * (ux[(i * ny + j) * nz + k] + ux[((i + 1) * ny + j) * nz + k])
            ucy = wp.float64(0.5) * (uy[(i * (ny + 1) + j) * nz + k] + uy[(i * (ny + 1) + (j + 1)) * nz + k])
            ucz = wp.float64(0.5) * (uz[(i * ny + j) * (nz + 1) + k] + uz[(i * ny + j) * (nz + 1) + (k + 1)])
            umag = wp.sqrt(ucx * ucx + ucy * ucy + ucz * ucz)

            if fv > wp.float64(0.5) and pv > wp.float64(0.5):
                up_sm += umag
                up_ct += wp.float64(1.0)
                if umag > up_mx:
                    up_mx = umag
            if pv < wp.float64(0.1):
                if umag > ug_mx:
                    ug_mx = umag
            idx += n_red

        r_liq_cnt[tid] = c_liq
        r_melt_all[tid] = c_mall
        r_melt_met[tid] = c_mmet
        r_upool_max[tid] = up_mx
        r_upool_sum[tid] = up_sm
        r_upool_cnt[tid] = up_ct
        r_ugas_max[tid] = ug_mx
        r_kap_max[tid] = kp_mx
        r_kraw_max[tid] = kr_mx

    @wp.kernel
    def _audit_cells_p2(
        r_liq_cnt: wp.array(dtype=wp.float64),
        r_melt_all: wp.array(dtype=wp.float64),
        r_melt_met: wp.array(dtype=wp.float64),
        r_upool_max: wp.array(dtype=wp.float64),
        r_upool_sum: wp.array(dtype=wp.float64),
        r_upool_cnt: wp.array(dtype=wp.float64),
        r_ugas_max: wp.array(dtype=wp.float64),
        r_kap_max: wp.array(dtype=wp.float64),
        r_kraw_max: wp.array(dtype=wp.float64),
        out_sc: wp.array(dtype=wp.float64),
        n_red: int,
    ):
        if wp.tid() == 0:
            c_liq = wp.float64(0.0)
            c_mall = wp.float64(0.0)
            c_mmet = wp.float64(0.0)
            up_mx = wp.float64(0.0)
            up_sm = wp.float64(0.0)
            up_ct = wp.float64(0.0)
            ug_mx = wp.float64(0.0)
            kp_mx = wp.float64(0.0)
            kr_mx = wp.float64(0.0)
            for i in range(n_red):
                c_liq += r_liq_cnt[i]
                c_mall += r_melt_all[i]
                c_mmet += r_melt_met[i]
                if r_upool_max[i] > up_mx:
                    up_mx = r_upool_max[i]
                up_sm += r_upool_sum[i]
                up_ct += r_upool_cnt[i]
                if r_ugas_max[i] > ug_mx:
                    ug_mx = r_ugas_max[i]
                if r_kap_max[i] > kp_mx:
                    kp_mx = r_kap_max[i]
                if r_kraw_max[i] > kr_mx:
                    kr_mx = r_kraw_max[i]
            out_sc[0] = c_liq
            out_sc[1] = c_mall
            out_sc[2] = c_mmet
            out_sc[3] = up_mx
            out_sc[4] = up_sm
            out_sc[5] = up_ct
            out_sc[6] = ug_mx
            out_sc[7] = kp_mx
            out_sc[8] = kr_mx


def can_use_gpu_resident(flow_cfg, env: dict[str, str] | None = None) -> bool:
    """Return True iff every physics backend matches the unified VRAM pipeline."""
    if not (
        WARP_AVAILABLE
        and GFM_WARP_AVAILABLE
        and FORCES_WARP_AVAILABLE
        and VOF_WARP_AVAILABLE
        and RT_WARP_AVAILABLE
    ):
        return False
    e = os.environ if env is None else env
    return (
        flow_cfg.capillary_mode == "gfm"
        and str(flow_cfg.projection).lower() == "warp"
        and str(flow_cfg.preconditioner).lower() == "mg"
        and str(flow_cfg.vof_backend).lower() == "warp"
        and str(flow_cfg.forces_backend).lower() == "warp"
        and str(flow_cfg.viscous_backend).lower() == "warp"
        and str(flow_cfg.thermal_backend).lower() == "warp"
        and e.get("LPBF_TWO_FLUID_ENTHALPY", "0").strip() == "1"
        and e.get("LPBF_VOF_WEYMOUTH_YUE", "0").strip() == "1"
    )


class GPUResidentState:
    """Holds all 3-D thermo-fluid-VOF state permanently on GPU for zero-transfer stepping."""

    def __init__(
        self,
        mesh: FaceMesh,
        geom: dict,
        material,
        flow_cfg,
        phi_w,
        phi_prev_w,
        T_w,
        fl_w,
        T_peak_w,
        ux_w,
        uy_w,
        uz_w,
    ):
        self.mesh = mesh
        self.geom = geom
        self.material = material
        self.flow_cfg = flow_cfg
        self.nx = int(geom["nx"])
        self.ny = int(geom["ny"])
        self.nz = int(geom["nz"])
        self.dx = float(geom["dx"])
        self.dy = float(geom["dy"])
        self.dz = float(geom["dz"])
        self.cell_vol = float(geom["volume"])
        self.shape = (self.nx, self.ny, self.nz)
        self.nc = int(self.nx * self.ny * self.nz)
        self.open_top_p = (os.environ.get("LPBF_OPEN_TOP_P", "0").strip() == "1")

        self.phi = phi_w
        self.phi_prev = phi_prev_w
        self.T = T_w
        self.fl = fl_w
        self.T_peak = T_peak_w
        self.ux = ux_w
        self.uy = uy_w
        self.uz = uz_w

        self.proj, self.mc = get_fused_mg_state(
            mesh, geom,
            mg_precision=flow_cfg.mg_precision,
            warp_graph_block=flow_cfg.warp_graph_block,
            open_top_p=self.open_top_p,
        )
        self.nf = int(self.mc["n_faces"])
        self.proj.x.zero_()

        self.q_laser_vol = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self.kappa_raw = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self.beta_cell = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self.scale_c = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)

        # Optional tabulated liquid viscosity mu_l(T) nodes in GPU VRAM
        mu_T = getattr(material, "mu_T_nodes", None)
        mu_v = getattr(material, "mu_nodes", None)
        if mu_T is not None and mu_v is not None and len(mu_T) >= 2:
            self.mu_T_nodes_w = wp.from_numpy(
                np.ascontiguousarray(mu_T, dtype=np.float64), device=_DEV
            )
            self.mu_nodes_w = wp.from_numpy(
                np.ascontiguousarray(mu_v, dtype=np.float64), device=_DEV
            )
            self.n_mu_nodes = int(len(mu_T))
        else:
            self.mu_T_nodes_w = None
            self.mu_nodes_w = None
            self.n_mu_nodes = 0

        # Reduction scratch buffers
        self._r0 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r1 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r2 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r3 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r4 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r5 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r6 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r7 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._r8 = wp.zeros(_RED_THREADS, dtype=wp.float64, device=_DEV)
        self._sc = wp.zeros(12, dtype=wp.float64, device=_DEV)

        self._vof_slots: list[dict] = []
        self._wy_counter = 0

    @classmethod
    def from_numpy(
        cls,
        phi: np.ndarray,
        temperature: np.ndarray,
        velocity: tuple[np.ndarray, np.ndarray, np.ndarray],
        pressure: np.ndarray,
        mesh: FaceMesh,
        material,
        flow_cfg,
    ) -> "GPUResidentState":
        if not WARP_AVAILABLE:
            raise RuntimeError("Warp is required for GPUResidentState")
        geom = uniform_geometry(mesh)
        nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
        phi_arr = np.ascontiguousarray(phi, dtype=np.float64).reshape(-1)
        T_arr = np.ascontiguousarray(temperature, dtype=np.float64).reshape(-1)
        fl_arr = np.ascontiguousarray(material.liquid_fraction(T_arr), dtype=np.float64).reshape(-1)

        phi_w = wp.from_numpy(phi_arr.copy(), device=_DEV)
        phi_prev_w = wp.from_numpy(phi_arr.copy(), device=_DEV)
        T_w = wp.from_numpy(T_arr.copy(), device=_DEV)
        fl_w = wp.from_numpy(fl_arr, device=_DEV)
        T_peak_w = wp.from_numpy(T_arr.copy(), device=_DEV)
        ux_w = wp.from_numpy(np.ascontiguousarray(velocity[0], dtype=np.float64).ravel().copy(), device=_DEV)
        uy_w = wp.from_numpy(np.ascontiguousarray(velocity[1], dtype=np.float64).ravel().copy(), device=_DEV)
        uz_w = wp.from_numpy(np.ascontiguousarray(velocity[2], dtype=np.float64).ravel().copy(), device=_DEV)

        state = cls(
            mesh, geom, material, flow_cfg,
            phi_w, phi_prev_w, T_w, fl_w, T_peak_w, ux_w, uy_w, uz_w,
        )
        if pressure is not None:
            p_arr = np.ascontiguousarray(pressure, dtype=np.float64).ravel()
            wp.copy(state.proj.x, wp.from_numpy(p_arr, device="cpu"), count=state.nc)
        return state

    def _ensure_vof_slots(self, n_sub: int) -> None:
        while len(self._vof_slots) < n_sub:
            self._vof_slots.append({
                "phi": wp.zeros(self.nc, dtype=wp.float64, device=_DEV),
                "fx": wp.zeros((self.nx + 1) * self.ny * self.nz, dtype=wp.float64, device=_DEV),
                "fy": wp.zeros(self.nx * (self.ny + 1) * self.nz, dtype=wp.float64, device=_DEV),
                "fz": wp.zeros(self.nx * self.ny * (self.nz + 1), dtype=wp.float64, device=_DEV),
            })

    def _gpu_max_abs_3(self, a0, n0: int, a1, n1: int, a2, n2: int) -> tuple[float, float, float]:
        wp.launch(_reduce_max_abs_f64_p1, dim=_RED_THREADS, inputs=[a0, self._r0, int(n0), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_max_abs_f64_p1, dim=_RED_THREADS, inputs=[a1, self._r1, int(n1), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_max_abs_f64_p1, dim=_RED_THREADS, inputs=[a2, self._r2, int(n2), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_sum_3_p2_kernel, dim=1, inputs=[self._r0, self._r1, self._r2, self._sc, 0, _RED_THREADS, 1], device=_DEV)
        sc = self._sc.numpy()
        return float(sc[0]), float(sc[1]), float(sc[2])

    def _gpu_max_abs_1(self, arr, n: int) -> float:
        wp.launch(_reduce_max_abs_f64_p1, dim=_RED_THREADS, inputs=[arr, self._r0, int(n), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_sum_3_p2_kernel, dim=1, inputs=[self._r0, self._r0, self._r0, self._sc, 0, _RED_THREADS, 1], device=_DEV)
        return float(self._sc.numpy()[0])

    def _gpu_sum_1(self, arr, n: int) -> float:
        wp.launch(_reduce_sum_f64_p1, dim=_RED_THREADS, inputs=[arr, self._r0, int(n), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_sum_3_p2_kernel, dim=1, inputs=[self._r0, self._r0, self._r0, self._sc, 0, _RED_THREADS, 0], device=_DEV)
        return float(self._sc.numpy()[0])

    def step(
        self,
        dt: float,
        laser_params=None,
        beam_xy: tuple[float, float] | None = None,
        need_full_diag: bool = True,
    ) -> dict:
        t_step_start = time.perf_counter()
        nx, ny, nz = self.nx, self.ny, self.nz
        dx, dy, dz = self.dx, self.dy, self.dz
        nc, nf = self.nc, self.nf
        cfg = self.flow_cfg
        mat = self.material

        # ------------------------------------------------------------------ #
        # 1. Laser source (raytrace directly in VRAM; falls back cleanly for beer_lambert)
        # ------------------------------------------------------------------ #
        if laser_params is not None and beam_xy is not None:
            if cfg.laser_mode == "beer_lambert":
                from .source import compute_beer_lambert_vof_source
                phi_h = self.phi.numpy().reshape(self.shape)
                p_cell, laser_info = compute_beer_lambert_vof_source(
                    phi=phi_h, dx=dx, dy=dy, dz=dz,
                    bx=float(beam_xy[0]), by=float(beam_xy[1]),
                    power_w=laser_params.power_w, r0_m=laser_params.r0_m,
                    eta=cfg.laser_eta, d_p=cfg.laser_d_p,
                )
                q_arr = np.ascontiguousarray(p_cell, dtype=np.float64).ravel() / self.cell_vol
                wp.copy(self.q_laser_vol, wp.from_numpy(q_arr, device="cpu"), count=nc)
            else:
                from .optical import read_temp_optics_config as _read_topt, compute_plume_gate as _plume_gate
                _topt = _read_topt()
                _pscale = _plume_gate(
                    getattr(self, "_last_evap_power_W", 0.0),
                    _topt["plume_pevap_lo"],
                    _topt["plume_pevap_hi"],
                )
                laser_info = trace_keyhole_rays_device(
                    self.phi, self.fl, self.q_laser_vol,
                    nx, ny, nz, dx, dy, dz,
                    float(beam_xy[0]), float(beam_xy[1]), laser_params,
                    device=_DEV, precision=cfg.warp_precision,
                    temp_1d_w=self.T,
                    plume_scale=_pscale,
                )
        else:
            self.q_laser_vol.zero_()
            laser_info = {
                "incident_power_W": 0.0,
                "absorbed_power_W": 0.0,
                "effective_absorptivity": 0.0,
                "max_bounces_observed": 0,
            }
        t_laser_done = time.perf_counter()

        # ------------------------------------------------------------------ #
        # 2. Free-surface curvature via LSQ column height function in VRAM
        # ------------------------------------------------------------------ #
        if nx >= 3 and ny >= 3:
            curvature_device(
                self.phi, self.kappa_raw, dx, dy, dz, nx, ny, nz,
                radius=2, passes=None, mirror_y=(cfg.symmetry == (1, -1)),
            )
        else:
            self.kappa_raw.zero_()

        # ------------------------------------------------------------------ #
        # 3 & 4. Marangoni + Recoil + pack_faces + gas_gate + mushy_drag in VRAM
        # ------------------------------------------------------------------ #
        has_extra = 0
        f_mar_comps = None
        mar_3d = (os.environ.get("LPBF_MARANGONI_3D", "0").strip() == "1")
        if cfg.enable_marangoni and abs(cfg.dgamma_dT) > 0.0:
            normal_mode = "height" if (nx >= 3 and ny >= 3) else "phi"
            f_mar_comps = marangoni_csf_faces_device(
                self.mesh, self.T, self.phi, self.fl, cfg.dgamma_dT, self.geom,
                mag_smooth=1, liq_lo=0.50, normal_from=normal_mode, force_smooth=1,
                mode_3d=mar_3d, rho_l=cfg.rho_liquid, rho_g=cfg.rho_gas,
                mirror_y=(cfg.symmetry == (1, -1)),
            )
            has_extra = 1

        use_lit_csf = (not cfg.recoil_in_gfm) and (os.environ.get("LPBF_CSF_RECOIL_LIT", "0").strip() == "1")
        has_rec_lit = 0
        f_rec_lit_w = self.mc["extra_f"]  # dummy non-null array when unused
        p_rec_gfm_w = self.mc["prec_c"]
        _rec_kw = {
            "T_boil": cfg.T_boil_K,
            "L_vap": getattr(cfg, "L_vap_J_per_kg", 1.05e7),
            "M": getattr(cfg, "M_mol_kg_per_mol", 0.047867),
        }
        p_rec_lit_max = 0.0
        if cfg.enable_recoil and cfg.recoil_factor > 0.0:
            if cfg.recoil_in_gfm:
                recoil_gfm_device(
                    self.T, self.phi, self.fl, p_rec_gfm_w, nc,
                    factor=cfg.recoil_factor, mode="gfm", **_rec_kw,
                )
            elif use_lit_csf:
                p_rec_gfm_w.zero_()
                f_rec_lit_w, p_rec_lit_cur_w = recoil_csf_lit_device(
                    self.mesh, self.T, self.phi, self.fl, cfg.rho_liquid, cfg.rho_gas,
                    nx, ny, nz, factor=cfg.recoil_factor, smooth_p=1, spatter_guard=True,
                    mirror_y=(cfg.symmetry == (1, -1)), **_rec_kw,
                )
                has_rec_lit = 1
                if need_full_diag:
                    p_rec_lit_max = self._gpu_max_abs_1(p_rec_lit_cur_w, nc)
            else:
                p_rec_gfm_w.zero_()
        else:
            p_rec_gfm_w.zero_()

        self.mc["extra_f"].zero_()
        if has_extra != 0 and f_mar_comps is not None:
            n_ux = (nx - 1) * ny * nz
            n_uy = nx * (ny - 1) * nz
            n_uz = nx * ny * (nz - 1)
            wp.launch(_pack_axis_from_3d_kernel, dim=n_ux,
                      inputs=[f_mar_comps[0], self.mc["idx_x"], self.mc["extra_f"], wp.float64(0.0), 0, nx, ny, nz, n_ux], device=_DEV)
            wp.launch(_pack_axis_from_3d_kernel, dim=n_uy,
                      inputs=[f_mar_comps[1], self.mc["idx_y"], self.mc["extra_f"], wp.float64(0.0), 1, nx, ny, nz, n_uy], device=_DEV)
            wp.launch(_pack_axis_from_3d_kernel, dim=n_uz,
                      inputs=[f_mar_comps[2], self.mc["idx_z"], self.mc["extra_f"], wp.float64(0.0), 2, nx, ny, nz, n_uz], device=_DEV)

        wp.launch(
            _mushy_drag_cell_kernel, dim=nc,
            inputs=[self.phi, self.fl, self.beta_cell, wp.float64(cfg.mushy_C), wp.float64(cfg.mushy_eps), nc],
            device=_DEV,
        )

        # Navier-Stokes convective momentum advection in VRAM (matches step_fs.py)
        if os.environ.get("LPBF_MOMENTUM_ADVECTION", "0").strip() == "1":
            umx0, umy0, umz0 = self._gpu_max_abs_3(
                self.ux, (nx + 1) * ny * nz,
                self.uy, nx * (ny + 1) * nz,
                self.uz, nx * ny * (nz + 1),
            )
            advect_momentum_mac_device(
                self.ux, self.uy, self.uz,
                dt, dx, dy, dz, nx, ny, nz,
                open_top=self.open_top_p,
                umax_xyz=(umx0, umy0, umz0),
                phi_w=self.phi,
                rho_l=float(cfg.rho_liquid),
                rho_g=float(cfg.rho_gas),
            )

        # Pack current 3D velocity (plus g_z*dt) into mc["u_f"] directly in VRAM
        n_ux = (nx - 1) * ny * nz
        n_uy = nx * (ny - 1) * nz
        n_uz = nx * ny * (nz - 1)
        gz_dt = float(dt) * float(cfg.gravity_z) if cfg.gravity_z else 0.0
        wp.launch(_pack_axis_from_3d_kernel, dim=n_ux,
                  inputs=[self.ux, self.mc["idx_x"], self.mc["u_f"], wp.float64(0.0), 0, nx, ny, nz, n_ux], device=_DEV)
        wp.launch(_pack_axis_from_3d_kernel, dim=n_uy,
                  inputs=[self.uy, self.mc["idx_y"], self.mc["u_f"], wp.float64(0.0), 1, nx, ny, nz, n_uy], device=_DEV)
        wp.launch(_pack_axis_from_3d_kernel, dim=n_uz,
                  inputs=[self.uz, self.mc["idx_z"], self.mc["u_f"], wp.float64(gz_dt), 2, nx, ny, nz, n_uz], device=_DEV)

        # Apply gas_gate, recoil CSF, compute rho_f, drag_f, and u* += dt * extra / rho_f on GPU
        wp.launch(
            _finalize_extra_drag_face_kernel, dim=nf,
            inputs=[
                self.mc["extra_f"], self.mc["drag_f"], f_rec_lit_w,
                self.phi, self.beta_cell, self.mc["left"], self.mc["right"],
                self.mc["rho_f"], self.mc["u_f"],
                wp.float64(cfg.rho_liquid), wp.float64(cfg.rho_gas), wp.float64(dt),
                has_extra, has_rec_lit, int(1 if mar_3d else 0), nf,
            ],
            device=_DEV,
        )
        t_forces_done = time.perf_counter()

        # ------------------------------------------------------------------ #
        # 5. sigma(T) + cap fl gate + Hysing mu_cap + viscous CUDA Graph + MG-PCG in VRAM
        # ------------------------------------------------------------------ #
        do_sig_t = 1 if (os.environ.get("LPBF_SIGMA_OF_T", "0").strip() == "1" and cfg.sigma > 0.0) else 0
        do_cap_gate = 1 if (os.environ.get("LPBF_CAP_FL_GATE", "0").strip() == "1") else 0
        wp.copy(self.mc["phi_c"], self.phi, count=nc)
        wp.launch(
            _apply_sigmaT_cap_fl_gate_kernel, dim=nc,
            inputs=[
                self.kappa_raw, self.T, self.phi, self.fl, self.mc["kappa_c"],
                wp.float64(cfg.sigma), wp.float64(cfg.dgamma_dT), wp.float64(mat.T_liq),
                do_sig_t, do_cap_gate, nx, ny, nz,
            ],
            device=_DEV,
        )

        has_cap = 0
        if cfg.sigma > 0.0 and cfg.capillary_theta > 0.0:
            has_cap = 1
            hysing_mu_cap_device(self.mesh, self.phi, self.mc["mu_cap_c"], cfg.capillary_theta, dt, cfg.sigma)

        rel_kh_damp = (os.environ.get("LPBF_RELEASE_KEYHOLE_DAMPING", "0").strip() == "1")
        prec_damp_w = self.mc["prec_c"]
        if (not cfg.recoil_in_gfm) and rel_kh_damp:
            recoil_gfm_device(
                self.T, self.phi, self.fl, self.mc["prec_damp_c"], nc,
                factor=cfg.recoil_factor, mode="damp", **_rec_kw,
            )
            prec_damp_w = self.mc["prec_damp_c"]

        if self.open_top_p:
            wp.launch(_extract_uz_top_kernel, dim=nx * ny,
                      inputs=[self.uz, self.mc["uz_top"], wp.float64(gz_dt), nx, ny, nz], device=_DEV)

        has_mu_field = 0
        if (os.environ.get("LPBF_MU_OF_T", "0").strip() == "1"
                and self.n_mu_nodes >= 2):
            mu_min = float(os.environ.get("LPBF_MU_MIN", "0").strip() or "0")
            eval_mu_of_T_device(
                self.T, self.mu_T_nodes_w, self.mu_nodes_w, self.n_mu_nodes,
                self.mc["mu_liq_c"], nc, mu_min=mu_min,
            )
            has_mu_field = 1

        _tp, t_viscous_s, t_face_jump_s, t_h2d, t_cg, t3, iters, res = run_fused_visc_mg_device(
            self.proj, self.mc, self.geom, dt,
            cfg.rho_liquid, cfg.rho_gas, cfg.mu_liquid, cfg.sigma,
            mu_gas=cfg.mu_gas, projection_rtol=cfg.projection_rtol,
            do_viscous=True, has_drag=1, has_cap=has_cap,
            free_top=cfg.free_top, symmetry=cfg.symmetry,
            viscous_rtol=cfg.viscous_rtol, maxiter=4000,
            open_top_p=self.open_top_p, release_keyhole_damping=rel_kh_damp,
            prec_damp_w=prec_damp_w, p_init=None, p_init_resident=True,
            has_mu_field=has_mu_field,
        )

        # Unpack updated mc["u_f"] directly back into 3D (self.ux, self.uy, self.uz) in VRAM
        wp.launch(_unpack_axis_to_3d_kernel, dim=n_ux,
                  inputs=[self.mc["u_f"], self.mc["idx_x"], self.ux, 0, nx, ny, nz, n_ux], device=_DEV)
        wp.launch(_unpack_axis_to_3d_kernel, dim=n_uy,
                  inputs=[self.mc["u_f"], self.mc["idx_y"], self.uy, 1, nx, ny, nz, n_uy], device=_DEV)
        wp.launch(_unpack_axis_to_3d_kernel, dim=n_uz,
                  inputs=[self.mc["u_f"], self.mc["idx_z"], self.uz, 2, nx, ny, nz, n_uz], device=_DEV)
        if self.open_top_p:
            wp.launch(_write_uz_top_kernel, dim=nx * ny,
                      inputs=[self.mc["uz_top"], self.uz, nx, ny, nz], device=_DEV)

        div_linf = float(self.proj.div_max.numpy()[0])
        t_d2h = time.perf_counter() - t3
        t_projection_s = time.perf_counter() - _tp

        pure_gas_u_cap = float(os.environ.get("LPBF_PURE_GAS_U_CAP", "0").strip() or "0")
        if pure_gas_u_cap > 0.0:
            wp.launch(_pure_gas_u_cap_kernel, dim=nc,
                      inputs=[self.ux, self.uy, self.uz, self.phi, self.scale_c,
                              wp.float64(pure_gas_u_cap), nx, ny, nz], device=_DEV)
            wp.launch(_apply_gas_u_cap_faces_kernel, dim=nc,
                      inputs=[self.ux, self.uy, self.uz, self.phi, self.scale_c, nx, ny, nz], device=_DEV)

        t_momentum_done = time.perf_counter()

        # ------------------------------------------------------------------ #
        # 6. Sub-cycled Weymouth-Yue PLIC VOF + solid freeze/pin in VRAM
        # ------------------------------------------------------------------ #
        umax_x, umax_y, umax_z = self._gpu_max_abs_3(
            self.ux, (nx + 1) * ny * nz,
            self.uy, nx * (ny + 1) * nz,
            self.uz, nx * ny * (nz + 1),
        )
        u_max = max(umax_x, umax_y, umax_z)
        co_max = max(umax_x * dt / dx, umax_y * dt / dy, umax_z * dt / dz)
        n_vof_sub = max(1, int(math.ceil(co_max / max(cfg.max_vof_cfl, 1e-3))))
        dt_vof = dt / n_vof_sub

        vol_before = self._gpu_sum_1(self.phi, nc) * self.cell_vol
        wp.copy(self.phi_prev, self.phi, count=nc)
        self._ensure_vof_slots(n_vof_sub)
        gpu_vof_records = []
        phi_cur_in = self.phi_prev
        for sub_i in range(n_vof_sub):
            slot = self._vof_slots[sub_i]
            axis_order = _WY_AXIS_ORDERS[self._wy_counter % 3]
            self._wy_counter += 1
            plic_flux_step_device(
                phi_cur_in, slot["phi"],
                (self.ux, self.uy, self.uz),
                (slot["fx"], slot["fy"], slot["fz"]),
                dt_vof, dx, dy, dz, nx, ny, nz,
                reuse_normals=False, axis_order=axis_order,
                weymouth_yue=True, clip_output=True,
            )
            gpu_vof_records.append((slot["phi"], (slot["fx"], slot["fy"], slot["fz"])))
            phi_cur_in = slot["phi"]

        wp.copy(self.phi, phi_cur_in, count=nc)
        vol_after_adv = self._gpu_sum_1(self.phi, nc) * self.cell_vol

        n_metal = cfg.n_metal_layers
        n_top_exit = int(os.environ.get("LPBF_TOP_SPATTER_OUTFLOW", "0").strip())
        powder_freeze = (os.environ.get("LPBF_POWDER_FREEZE_MODE", "0").strip() == "1")
        no_sub_refill = (os.environ.get("LPBF_NO_SUBSTRATE_REFILL", "0").strip() == "1")
        pin_layers = min(2, int(n_metal)) if (no_sub_refill and n_metal is not None) else (int(n_metal) if n_metal is not None else 0)
        if n_metal is not None and n_metal > 0:
            if cfg.freeze_solid_surface:
                if powder_freeze:
                    wp.launch(_freeze_solid_columns_full_kernel, dim=nx * ny,
                              inputs=[self.phi, self.phi_prev, self.fl, nx, ny, nz], device=_DEV)
                else:
                    wp.launch(_freeze_solid_columns_kernel, dim=nx * ny,
                              inputs=[self.phi, self.phi_prev, self.fl, int(n_metal), nx, ny, nz], device=_DEV)
            if cfg.pin_solid_substrate or (n_top_exit > 0 and (nz - n_top_exit) > n_metal + 2):
                wp.launch(
                    _pin_solid_and_top_exit_kernel, dim=nc,
                    inputs=[self.phi, self.fl, int(1 if cfg.pin_solid_substrate else 0),
                            int(pin_layers), int(n_top_exit), nx, ny, nz],
                    device=_DEV,
                )
        elif n_top_exit > 0:
            wp.launch(_pin_solid_and_top_exit_kernel, dim=nc,
                      inputs=[self.phi, self.fl, 0, 0, int(n_top_exit), nx, ny, nz], device=_DEV)

        vol_after_pin = self._gpu_sum_1(self.phi, nc) * self.cell_vol
        t_vof_done = time.perf_counter()

        # ------------------------------------------------------------------ #
        # 7. Two-fluid thermal conduction + evap + consistent advection in VRAM
        # ------------------------------------------------------------------ #
        cp_gas = float(os.environ.get("LPBF_CP_GAS", "520.0"))
        k_gas = float(os.environ.get("LPBF_K_GAS", "0.02"))
        Cg = float(cfg.rho_gas) * cp_gas
        cp_min = float(np.min(mat.cp_nodes))
        k_max_metal = float(np.max(mat.k_nodes))
        _kc_str = os.environ.get("LPBF_K_LIQUID_CLAMP", "").strip()
        if _kc_str:
            k_max_metal = min(k_max_metal, float(_kc_str))
        alpha_metal = k_max_metal / max(mat.rho_s * cp_min, 1.0)
        alpha_gas = k_gas / max(Cg, 1.0)
        alpha_max = max(alpha_metal, alpha_gas)
        fo_sum = alpha_max * dt * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz))
        n_cond_sub = max(1, int(math.ceil(fo_sum / max(cfg.max_cond_fo, 1e-3))))

        evap_power_W = two_fluid_thermal_step_device(
            self.T, self.phi_prev, self.fl, self.q_laser_vol,
            gpu_vof_records, (self.ux, self.uy, self.uz),
            nx, ny, nz, dx, dy, dz, dt, dt_vof, n_cond_sub,
            mat, Cg, k_gas,
            enable_evaporation=cfg.enable_evaporation,
            evap_factor=cfg.evap_factor,
            bottom_temperature_K=cfg.bottom_temperature_K,
            T_ambient=getattr(cfg, "T_ambient_K", 300.0),
            open_top=self.open_top_p,
            evap_T_boil_K=cfg.T_boil_K,
            evap_L_vap=getattr(cfg, "L_vap_J_per_kg", 1.05e7),
            evap_M_mol=getattr(cfg, "M_mol_kg_per_mol", 0.047867),
            compute_evap_power=need_full_diag,
        )
        if need_full_diag:
            self._last_evap_power_W = float(evap_power_W)

        T_amb = float(getattr(cfg, "T_ambient_K", 300.0))
        nm_eff = int(n_metal) if (n_metal is not None and n_metal > 0) else 0
        wp.launch(
            _post_thermal_update_kernel, dim=nc,
            inputs=[
                self.T, self.fl, self.T_peak,
                wp.float64(mat.T_sol), wp.float64(1.0 / max(mat.T_liq - mat.T_sol, 1e-12)),
                wp.float64(T_amb), nm_eff, int(n_top_exit), nx, ny, nz,
            ],
            device=_DEV,
        )
        t_thermal_done = time.perf_counter()

        # Essential per-step scalar reductions (1 tiny D2H transfer)
        wp.launch(_step_end_scalars_p1, dim=_RED_THREADS,
                  inputs=[self.T, self.phi, self._r0, self._r1, self._r2, nc, _RED_THREADS], device=_DEV)
        wp.launch(_step_end_scalars_p2, dim=1,
                  inputs=[self._r0, self._r1, self._r2, self._sc, _RED_THREADS], device=_DEV)
        sc_end = self._sc.numpy()
        T_max = float(sc_end[0])
        T_min = float(sc_end[1])

        marangoni_max = 0.0
        recoil_max = 0.0
        recoil_p_max = 0.0
        capillary_jump_max = 0.0
        capillary_force_max = 0.0
        u_pool_max = 0.0
        u_pool_mean = 0.0
        u_gas_max = 0.0
        liquid_cells = 0
        melted_all_cells = 0
        melted_metal_cells = 0

        if need_full_diag:
            if has_extra != 0 and f_mar_comps is not None:
                m0, m1, m2 = self._gpu_max_abs_3(
                    f_mar_comps[0], (nx + 1) * ny * nz,
                    f_mar_comps[1], nx * (ny + 1) * nz,
                    f_mar_comps[2], nx * ny * (nz + 1),
                )
                marangoni_max = max(m0, m1, m2)
            if cfg.enable_recoil and cfg.recoil_factor > 0.0:
                if cfg.recoil_in_gfm:
                    recoil_p_max = self._gpu_max_abs_1(p_rec_gfm_w, nc)
                    recoil_max = recoil_p_max / dz if nc else 0.0
                elif use_lit_csf:
                    recoil_p_max = p_rec_lit_max
                    recoil_max = self._gpu_max_abs_1(f_rec_lit_w, nf)

            wp.launch(
                _audit_cells_p1, dim=_RED_THREADS,
                inputs=[
                    self.T, self.phi, self.fl, self.ux, self.uy, self.uz,
                    self.mc["kappa_c"], self.kappa_raw,
                    wp.float64(mat.T_liq), nx, ny, nz,
                    self._r0, self._r1, self._r2, self._r3, self._r4, self._r5,
                    self._r6, self._r7, self._r8,
                    _RED_THREADS,
                ],
                device=_DEV,
            )
            wp.launch(
                _audit_cells_p2, dim=1,
                inputs=[
                    self._r0, self._r1, self._r2, self._r3, self._r4, self._r5,
                    self._r6, self._r7, self._r8,
                    self._sc, _RED_THREADS,
                ],
                device=_DEV,
            )
            au = self._sc.numpy()
            liquid_cells = int(round(float(au[0])))
            melted_all_cells = int(round(float(au[1])))
            melted_metal_cells = int(round(float(au[2])))
            u_pool_max = float(au[3])
            up_cnt = float(au[5])
            u_pool_mean = float(au[4]) / up_cnt if up_cnt > 0.0 else 0.0
            u_gas_max = float(au[6])
            capillary_jump_max = float(cfg.sigma) * float(au[7])
            capillary_force_max = (float(cfg.sigma) * float(au[8])) / min(dx, dy, dz) if cfg.sigma != 0.0 else 0.0

        gravity_force_max = float(cfg.rho_liquid * abs(cfg.gravity_z)) if cfg.gravity_z else 0.0

        return {
            "laser": laser_info,
            "evaporative_cooling_W": evap_power_W,
            "marangoni_force_max_N_m3": marangoni_max,
            "recoil_force_max_N_m3": recoil_max,
            "recoil_pressure_max_Pa": recoil_p_max,
            "recoil_in_gfm": bool(cfg.recoil_in_gfm),
            "capillary_theta": float(cfg.capillary_theta),
            "timings_s": {
                "laser": t_laser_done - t_step_start,
                "forces": t_forces_done - t_laser_done,
                "momentum": t_momentum_done - t_forces_done,
                "viscous": t_viscous_s,
                "projection": t_projection_s,
                "face_jump": t_face_jump_s,
                "projection_assembly": 0.0,
                "projection_h2d": t_h2d,
                "projection_cg": t_cg,
                "projection_d2h": t_d2h,
                "projection_copy": t_h2d + t_d2h,
                "pcg_iterations": int(iters),
                "vof": t_vof_done - t_momentum_done,
                "thermal": t_thermal_done - t_vof_done,
                "total": time.perf_counter() - t_step_start,
            },
            "capillary_force_max_N_m3_csf_equiv": capillary_force_max,
            "capillary_jump_max_Pa": capillary_jump_max,
            "gravity_force_max_N_m3": gravity_force_max,
            "u_max_m_s": u_max,
            "u_pool_max_m_s": u_pool_max,
            "u_pool_mean_m_s": u_pool_mean,
            "u_gas_max_m_s": u_gas_max,
            "div_linf": div_linf,
            "vof_courant_max": co_max,
            "vof_substeps": int(n_vof_sub),
            "vof_volume_Before_m3": vol_before,
            "vof_volume_AfterAdv_m3": vol_after_adv,
            "vof_adv_relative_drift": abs(vol_after_adv - vol_before) / max(vol_before, 1e-30),
            "vof_net_relative_drift": abs(vol_after_pin - vol_before) / max(vol_before, 1e-30),
            "cond_substeps": int(n_cond_sub),
            "T_max_K": T_max,
            "T_min_K": T_min,
            "liquid_cells": liquid_cells,
            "melted_all_cells": melted_all_cells,
            "melted_metal_cells": melted_metal_cells,
        }

    def snapshot_to_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        """Download current (phi, T, fl, u_tuple, p) to host ONLY for audit/VTK/end."""
        nx, ny, nz = self.nx, self.ny, self.nz
        phi = self.phi.numpy().reshape(self.shape).copy()
        T = self.T.numpy().reshape(self.shape).copy()
        fl = self.fl.numpy().reshape(self.shape).copy()
        ux = self.ux.numpy().reshape((nx + 1, ny, nz)).copy()
        uy = self.uy.numpy().reshape((nx, ny + 1, nz)).copy()
        uz = self.uz.numpy().reshape((nx, ny, nz + 1)).copy()
        p = self.proj.x.numpy().copy()
        return phi, T, fl, (ux, uy, uz), p

    def T_peak_to_numpy(self) -> np.ndarray:
        """Download running peak temperature array once at simulation end."""
        return self.T_peak.numpy().reshape(self.shape).copy()
