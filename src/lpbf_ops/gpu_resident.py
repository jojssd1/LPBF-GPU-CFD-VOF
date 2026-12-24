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
from .void_mode import check_void_options, void_baseline, void_mode, void_threshold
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
        single_phase: int,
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
            if single_phase != 0 or phi_arr[idx] >= wp.float64(0.5):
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
        anchored_arr: wp.array(dtype=wp.int32),
        beta_out: wp.array(dtype=wp.float64),
        mushy_C: wp.float64,
        mushy_eps: wp.float64,
        single_void: int,
        void_thr: wp.float64,
        n_cells: int,
    ):
        i = wp.tid()
        if i >= n_cells:
            return
        if single_void != 0:
            if phi_arr[i] < void_thr or anchored_arr[i] == 0:
                beta_out[i] = wp.float64(0.0)
                return
            efl = wp.clamp(fl_arr[i], wp.float64(0.0), wp.float64(1.0))
        else:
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
        gas_harm: int,
        single_void: int,
        void_thr: wp.float64,
        n_faces: int,
    ):
        f = wp.tid()
        if f >= n_faces:
            return
        il = left[f]
        ir = right[f]
        pl = phi_arr[il]
        pr = phi_arr[ir]
        ph = wp.float64(0.5) * (pl + pr)
        if single_void != 0:
            if pl < void_thr:
                if pr < void_thr:
                    rho_f[f] = rho_l
                    drag_f[f] = wp.float64(0.0)
                    extra_f[f] = wp.float64(0.0)
                    u_f[f] = wp.float64(0.0)
                    return
            rf = rho_l
        else:
            rf = rho_g + (rho_l - rho_g) * ph
        rho_f[f] = rf
        bl = beta_cell[il]
        br = beta_cell[ir]
        if gas_harm != 0 and wp.max(pl, pr) < wp.float64(0.5):
            bsum = bl + br
            if bsum > wp.float64(1e-30):
                drag_f[f] = wp.float64(2.0) * bl * br / bsum
            else:
                drag_f[f] = wp.float64(0.0)
        else:
            drag_f[f] = wp.float64(0.5) * (bl + br)

        ex = wp.float64(0.0)
        if has_extra != 0:
            if single_void != 0 or ph >= void_thr:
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
    def _void_cell_velocity(phi: wp.array(dtype=wp.float64), ux: wp.array(dtype=wp.float64),
                            uy: wp.array(dtype=wp.float64), uz: wp.array(dtype=wp.float64),
                            vel: wp.array(dtype=wp.vec3d), ny: int, nz: int, threshold: wp.float64):
        # Seed from MAC at startup. Thereafter only the pressure domain
        # refreshes its velocity. Detached traces carry their own momentum.
        q = wp.tid()
        if phi[q] >= threshold:
            y = q + (q/(ny*nz))*nz
            z = q + q/nz
            vel[q] = wp.vec3d(ux[q]+ux[q+ny*nz], uy[y]+uy[y+nz], uz[z]+uz[z+1])*wp.float64(0.5)

    @wp.kernel
    def _void_transport_faces(phi: wp.array(dtype=wp.float64), vel: wp.array(dtype=wp.vec3d),
                              ux: wp.array(dtype=wp.float64), uy: wp.array(dtype=wp.float64),
                              uz: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int,
                              threshold: wp.float64):
        # Touch only faces excluded from projection. Interior faces owned
        # by the lower cell, no change to solid constraints or domain walls.
        q = wp.tid()
        if phi[q] >= threshold:
            return
        for axis in range(3):
            stride = int(1)
            size = nz
            face = q + q/nz + 1
            if axis == 0:
                stride = ny*nz
                size = nx
                face = q + stride
            elif axis == 1:
                stride = nz
                size = ny
                face = q + (q/(ny*nz)+1)*nz
            if (q/stride)%size + 1 < size:
                r = q+stride
                if phi[r] < threshold and phi[q]+phi[r] > wp.float64(0.0):
                    u = (phi[q]*vel[q][axis]+phi[r]*vel[r][axis])/(phi[q]+phi[r])
                    if axis == 0:
                        ux[face] = u
                    elif axis == 1:
                        uy[face] = u
                    else:
                        uz[face] = u

    @wp.kernel
    def _void_carry_velocity(phi: wp.array(dtype=wp.float64), vel: wp.array(dtype=wp.vec3d),
                             dest: wp.array(dtype=wp.vec3d), fx: wp.array(dtype=wp.float64),
                             fy: wp.array(dtype=wp.float64), fz: wp.array(dtype=wp.float64),
                             ny: int, nz: int):
        # Use actual signed VOF fluxes for the incoming momentum. Any
        # retained volume keeps its velocity. No mass or heat correction.
        q = wp.tid()
        inc = wp.float64(0.0)
        mom = wp.vec3d(wp.float64(0.0))
        if phi[q] > wp.float64(0.0):
            for axis in range(3):
                stride = int(1)
                y = q + (q/(ny*nz))*nz
                z = q + q/nz
                lo = fz[z]
                hi = -fz[z+1]
                if axis == 0:
                    stride = ny*nz
                    lo = fx[q]
                    hi = -fx[q+stride]
                elif axis == 1:
                    stride = nz
                    lo = fy[y]
                    hi = -fy[y+nz]
                if lo > wp.float64(0.0):
                    inc += lo
                    mom += vel[q-stride]*lo
                if hi > wp.float64(0.0):
                    inc += hi
                    mom += vel[q+stride]*hi
            rem = wp.max(wp.float64(0.0), phi[q]-inc)
            mom = (mom + vel[q]*rem)/(rem+inc)
        dest[q] = mom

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
    def _init_unmelted_powder_kernel(
        phi: wp.array(dtype=wp.float64),
        fl: wp.array(dtype=wp.float64),
        unmelted: wp.array(dtype=wp.int32),
        void_thr: wp.float64,
        fl_thr: wp.float64,
        n_metal: int,
        nz: int,
        n_cells: int,
    ):
        idx = wp.tid()
        if idx >= n_cells:
            return
        k = idx - (idx / nz) * nz
        if k >= n_metal and phi[idx] >= void_thr and fl[idx] < fl_thr:
            unmelted[idx] = int(1)
        else:
            unmelted[idx] = int(0)

    @wp.kernel
    def _anchor_init_kernel(
        phi: wp.array(dtype=wp.float64),
        fl: wp.array(dtype=wp.float64),
        unmelted: wp.array(dtype=wp.int32),
        core_out: wp.array(dtype=wp.int32),
        void_thr: wp.float64,
        fl_thr: wp.float64,
        n_metal: int,
        powder_freeze: int,
        nz: int,
        n_cells: int,
    ):
        idx = wp.tid()
        if idx >= n_cells:
            return
        k = idx - (idx / nz) * nz
        # Monotonic decay: once an initial powder voxel melts or empties,
        # it can never re-anchor a passing airborne spatter droplet.
        if unmelted[idx] != 0:
            if phi[idx] < void_thr or fl[idx] >= fl_thr:
                unmelted[idx] = int(0)
        if n_metal > 0:
            if k < n_metal:
                core_out[idx] = int(1)
            elif powder_freeze != 0 and unmelted[idx] != 0:
                core_out[idx] = int(1)
            else:
                core_out[idx] = int(0)
        else:
            if k == 0 and phi[idx] >= void_thr:
                core_out[idx] = int(1)
            elif powder_freeze != 0 and unmelted[idx] != 0:
                core_out[idx] = int(1)
            else:
                core_out[idx] = int(0)

    @wp.kernel
    def _anchor_flood_step_kernel(
        phi: wp.array(dtype=wp.float64),
        src: wp.array(dtype=wp.int32),
        dst: wp.array(dtype=wp.int32),
        changed: wp.array(dtype=wp.int32),
        k_start: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        nz_top = nz - k_start
        t = wp.tid()
        if t >= nx * ny * nz_top:
            return
        ij = t / nz_top
        k = k_start + (t - ij * nz_top)
        i = ij / ny
        j = ij - i * ny
        idx = (i * ny + j) * nz + k
        if src[idx] != 0:
            dst[idx] = int(1)
            return
        if phi[idx] < wp.float64(0.5):
            dst[idx] = int(0)
            return
        s = ny * nz
        hit = int(0)
        if i > 0:
            if src[idx - s] != 0:
                hit = int(1)
        if i < nx - 1:
            if src[idx + s] != 0:
                hit = int(1)
        if j > 0:
            if src[idx - nz] != 0:
                hit = int(1)
        if j < ny - 1:
            if src[idx + nz] != 0:
                hit = int(1)
        if k > 0:
            if src[idx - 1] != 0:
                hit = int(1)
        if k < nz - 1:
            if src[idx + 1] != 0:
                hit = int(1)
        dst[idx] = hit
        if hit != 0:
            changed[0] = int(1)

    @wp.kernel
    def _anchor_dilate_halo_kernel(
        phi: wp.array(dtype=wp.float64),
        core: wp.array(dtype=wp.int32),
        anchored_out: wp.array(dtype=wp.int32),
        void_thr: wp.float64,
        k_start: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        nz_top = nz - k_start
        t = wp.tid()
        if t >= nx * ny * nz_top:
            return
        ij = t / nz_top
        k = k_start + (t - ij * nz_top)
        i = ij / ny
        j = ij - i * ny
        idx = (i * ny + j) * nz + k
        if core[idx] != 0:
            anchored_out[idx] = int(1)
            return
        if phi[idx] < void_thr:
            anchored_out[idx] = int(0)
            return
        s = ny * nz
        hit = int(0)
        if i > 0:
            if core[idx - s] != 0:
                hit = int(1)
        if i < nx - 1:
            if core[idx + s] != 0:
                hit = int(1)
        if j > 0:
            if core[idx - nz] != 0:
                hit = int(1)
        if j < ny - 1:
            if core[idx + nz] != 0:
                hit = int(1)
        if k > 0:
            if core[idx - 1] != 0:
                hit = int(1)
        if k < nz - 1:
            if core[idx + 1] != 0:
                hit = int(1)
        anchored_out[idx] = hit

    @wp.kernel
    def _block_solid_faces(
        phi: wp.array(dtype=wp.float64), fl: wp.array(dtype=wp.float64),
        anchored: wp.array(dtype=wp.int32),
        left: wp.array(dtype=wp.int32), right: wp.array(dtype=wp.int32),
        blocked: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.float64),
        nz: int, layers: int, threshold: wp.float64, fl_thr: wp.float64,
    ):
        # One shared no-penetration constraint for both neighbours. Cold gas
        # never turns into metal, and detached airborne spatter (anchored == 0)
        # is never pinned in mid-air. Exclude the same faces from Poisson solve.
        f = wp.tid()
        l = left[f]
        h = right[f]
        blocked[f] = 0
        if ((l % nz < layers and anchored[l] != 0 and phi[l] >= threshold and fl[l] < fl_thr)
                or (h % nz < layers and anchored[h] != 0 and phi[h] >= threshold and fl[h] < fl_thr)):
            blocked[f] = 1
            u[f] = wp.float64(0.0)

    @wp.kernel
    def _post_thermal_update_kernel(
        T_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        T_peak_arr: wp.array(dtype=wp.float64),
        phi: wp.array(dtype=wp.float64),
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
                phi[idx] = wp.float64(0.0)
                return
        fl_v = wp.clamp((Tv - T_sol) * inv_mushy, wp.float64(0.0), wp.float64(1.0))
        fl_arr[idx] = fl_v
        if phi[idx] > wp.float64(0.5) and Tv > T_peak_arr[idx]:
            T_peak_arr[idx] = Tv

    @wp.kernel
    def _reduce_max_abs_f64_p1(arr: wp.array(dtype=wp.float64), p_out: wp.array(dtype=wp.float64),
                               n: int, n_red: int):
        tid = wp.tid()
        mx = wp.float64(0.0)
        idx = tid
        while idx < n:
            v = wp.abs(arr[idx])
            if not wp.isfinite(v):
                mx = wp.float64(1.0e30)
            elif v > mx:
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
            if not wp.isfinite(tv):
                tmx = wp.float64(1.0e30)
            elif tv > tmx:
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
        gas_threshold: wp.float64,
        metal_only: int,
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
            if fv > wp.float64(0.5) and (metal_only == 0 or pv > wp.float64(0.5)):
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
            if pv < gas_threshold:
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

        self.single_void = void_mode()
        self.baseline_2280832 = void_baseline()
        self.void_thr = void_threshold()
        check_void_options(can_use_gpu_resident(flow_cfg), self.open_top_p,
                           float(os.getenv("LPBF_VAPOR_COND_TAU_US", "0") or "0") > 0)
        self.phi = phi_w
        self.phi_prev = phi_prev_w
        self.T = T_w
        self.fl = fl_w
        self.T_peak = T_peak_w
        self.ux = ux_w
        self.uy = uy_w
        self.uz = uz_w
        if self.single_void:
            self._carry = wp.zeros(self.nc, dtype=wp.vec3d, device=_DEV)
            self._carry_next = wp.zeros_like(self._carry)
            self._transport = tuple(wp.zeros_like(u) for u in (ux_w, uy_w, uz_w))
            wp.launch(_void_cell_velocity, dim=self.nc, inputs=[
                self.phi, ux_w, uy_w, uz_w, self._carry, self.ny, self.nz, wp.float64(0.0)], device=_DEV)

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
        self._unmelted_powder = None
        self._anchor_a = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self._anchor_b = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self._anchored = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self._anchor_changed = wp.zeros(1, dtype=wp.int32, device=_DEV)

        # Optional Option C: two-species (metal vapor Yv + Argon) closed-cavity condensation
        self._vapor_cond_tau_s = float(os.environ.get("LPBF_VAPOR_COND_TAU_US", "0").strip() or "0") * 1e-6
        if self._vapor_cond_tau_s > 0.0:
            from .vapor_condensation_warp import VaporCondensationState
            self.vapor_cond = VaporCondensationState(
                self.nx, self.ny, self.nz, half_y=(flow_cfg.symmetry == (1, -1))
            )
        else:
            self.vapor_cond = None

        # Optional single-phase void enclosed cold-bubble condensation pressure
        if self.single_void and os.environ.get("LPBF_VOID_BUBBLE_COND", "0").strip() == "1":
            from .void_bubble_cond import VoidBubbleCondensation
            self.void_bubble_cond = VoidBubbleCondensation(
                self.nx, self.ny, self.nz, half_y=(flow_cfg.symmetry == (1, -1))
            )
            self.mc["void_p_cond"] = self.void_bubble_cond.p_cond
            self.mc["void_s_div"] = self.void_bubble_cond.s_div
        else:
            self.void_bubble_cond = None
            self.mc["void_p_cond"] = None
            self.mc["void_s_div"] = None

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
        T_peak_w = wp.from_numpy(np.where(phi_arr > 0.5, T_arr, 0.0), device=_DEV)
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
        if not np.isfinite(sc[:3]).all() or max(sc[:3]) >= 1e30:
            raise FloatingPointError("Invalid velocity/force during reduction")
        return float(sc[0]), float(sc[1]), float(sc[2])

    def _gpu_max_abs_1(self, arr, n: int) -> float:
        wp.launch(_reduce_max_abs_f64_p1, dim=_RED_THREADS, inputs=[arr, self._r0, int(n), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_sum_3_p2_kernel, dim=1, inputs=[self._r0, self._r0, self._r0, self._sc, 0, _RED_THREADS, 1], device=_DEV)
        return float(self._sc.numpy()[0])

    def _gpu_sum_1(self, arr, n: int) -> float:
        wp.launch(_reduce_sum_f64_p1, dim=_RED_THREADS, inputs=[arr, self._r0, int(n), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_sum_3_p2_kernel, dim=1, inputs=[self._r0, self._r0, self._r0, self._sc, 0, _RED_THREADS, 0], device=_DEV)
        return float(self._sc.numpy()[0])

    def _update_anchored_solid(self, n_metal: int, powder_freeze: bool, fl_block_thr: float) -> None:
        """Compute anchored-solid mask in VRAM (1 = substrate, undisturbed initial
        cold powder, or substrate-connected metal + 1-cell interface halo;
        0 = detached airborne spatter exempt from Eulerian solid pinning/drag)."""
        nx, ny, nz = self.nx, self.ny, self.nz
        nc = self.nc
        v_thr = wp.float64(self.void_thr)
        f_thr = wp.float64(fl_block_thr)
        if self._unmelted_powder is None:
            self._unmelted_powder = wp.zeros(nc, dtype=wp.int32, device=_DEV)
            wp.launch(
                _init_unmelted_powder_kernel, dim=nc,
                inputs=[self.phi, self.fl, self._unmelted_powder, v_thr, f_thr, int(n_metal), nz, nc],
                device=_DEV,
            )
        wp.launch(
            _anchor_init_kernel, dim=nc,
            inputs=[self.phi, self.fl, self._unmelted_powder, self._anchor_a,
                    v_thr, f_thr, int(n_metal), int(1 if powder_freeze else 0), nz, nc],
            device=_DEV,
        )
        k_start = int(n_metal) if (0 < n_metal < nz) else 1
        if k_start < nz:
            wp.copy(self._anchor_b, self._anchor_a)
            n_top = nx * ny * (nz - k_start)
            src, dst = self._anchor_a, self._anchor_b
            max_iters = nx + ny + (nz - k_start)
            for it in range(max_iters):
                if it % 8 == 0:
                    self._anchor_changed.zero_()
                wp.launch(
                    _anchor_flood_step_kernel, dim=n_top,
                    inputs=[self.phi, src, dst, self._anchor_changed, k_start, nx, ny, nz],
                    device=_DEV,
                )
                src, dst = dst, src
                if (it % 8 == 7) or (it == max_iters - 1):
                    if int(self._anchor_changed.numpy()[0]) == 0:
                        break
            wp.copy(self._anchored, src)
            wp.launch(
                _anchor_dilate_halo_kernel, dim=n_top,
                inputs=[self.phi, src, self._anchored, v_thr, k_start, nx, ny, nz],
                device=_DEV,
            )
        else:
            wp.copy(self._anchored, self._anchor_a)

    def _project_remap(self, dt, layers, fl_block_thr: float = 0.05):
        """Enforce the new active set without repeating any physical source."""
        cfg, mc = self.flow_cfg, self.mc
        components = (self.ux, self.uy, self.uz)
        indices = (mc["idx_x"], mc["idx_y"], mc["idx_z"])
        wp.copy(mc["phi_c"], self.phi)
        for d, (u, idx) in enumerate(zip(components, indices)):
            wp.launch(_pack_axis_from_3d_kernel, dim=idx.size, inputs=[
                u, idx, mc["u_f"], wp.float64(0.), d, *self.shape, idx.size], device=_DEV)
        wp.launch(_block_solid_faces, dim=self.nf, inputs=[
            self.phi, self.fl, self._anchored, mc["left"], mc["right"], mc["blocked"], mc["u_f"],
            self.nz, layers, wp.float64(self.void_thr), wp.float64(fl_block_thr)], device=_DEV)
        # Keep the physical pressure for snapshots and next-step warm start.
        # beta_cell has already been consumed by the viscous predictor.
        wp.copy(self.beta_cell, self.proj.x)
        self.proj.x.zero_()
        visc = self.proj.viscous_residual
        result = run_fused_visc_mg_device(
            self.proj, mc, self.geom, dt, cfg.rho_liquid, cfg.rho_gas, cfg.mu_liquid, 0.,
            projection_rtol=cfg.projection_rtol, do_viscous=False, p_init_resident=True,
            correction_only=True)
        wp.copy(self.proj.x, self.beta_cell)
        self.proj.viscous_residual = visc
        for d, (u, idx) in enumerate(zip(components, indices)):
            wp.launch(_unpack_axis_to_3d_kernel, dim=idx.size, inputs=[
                mc["u_f"], idx, u, d, *self.shape, idx.size], device=_DEV)
        div = float(self.proj.div_max.numpy()[0])
        if not math.isfinite(div) or div >= 1e30:
            raise FloatingPointError("Invalid divergence after MAC remap")
        return div, result[-2], result[-1]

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
        if self.single_void and not (math.isfinite(dt) and dt > 0.0):
            raise ValueError("Single-phase dt must be finite and positive")
        single_void = int(self.single_void)
        void_thr = self.void_thr
        if self.baseline_2280832 != void_baseline():
            raise RuntimeError("LPBF_VOID_BASELINE changed during a resident run")
        if (void_mode(), void_threshold()) != (self.single_void, void_thr):
            raise RuntimeError("Recreate resident state after changing phase mode or threshold")
        n_metal = int(cfg.n_metal_layers or 0)
        n_top_exit = int(os.environ.get("LPBF_TOP_SPATTER_OUTFLOW", "0").strip())
        if not (0 < n_top_exit and 0 < n_metal < nz - n_top_exit - 2):
            n_top_exit = 0
        powder_freeze = os.getenv("LPBF_POWDER_FREEZE_MODE", "0").strip() == "1"
        _sbf = os.getenv("LPBF_SOLID_BLOCK_FL", "0.05").strip()
        fl_block_thr = float(_sbf) if _sbf else 0.05
        if not (0.0 < fl_block_thr <= 0.5):
            raise ValueError(f"LPBF_SOLID_BLOCK_FL must be in (0, 0.5], got {fl_block_thr}")
        no_sub_refill = os.getenv("LPBF_NO_SUBSTRATE_REFILL", "0").strip() == "1"
        pin_layers = min(2, n_metal) if no_sub_refill else n_metal
        # A gated plume needs the physical previous step even with output off.
        need_evap = bool(need_full_diag or single_void or float(os.getenv("LPBF_PLUME_ATTEN_M", "0")) > 0)

        # One step-start interface. The first transport sweep consumes the
        # borrowed planes, so the thermal sink retains only their area density.
        planes = area = None
        mirror_y = bool(single_void and cfg.symmetry == (1, -1))
        if single_void:
            from .vof_warp import void_plic_planes, void_surface_density
            if (laser_params is not None and beam_xy is not None and cfg.laser_mode != "beer_lambert"
                    and bool(getattr(laser_params, "y_symmetry", False)) != mirror_y):
                raise ValueError("Single-phase laser and flow must use the same y symmetry")
            planes = void_plic_planes(self.phi, nx, ny, nz, dx, dy, dz, mirror_y)
            if (cfg.enable_marangoni or (cfg.enable_recoil and cfg.recoil_in_gfm)
                    or (cfg.enable_evaporation and cfg.evap_factor > 0
                        and os.getenv("LPBF_EVAP_3D_CSF", "0").strip() == "1")):
                if not hasattr(self, "_void_area"):
                    self._void_area = wp.zeros_like(self.phi)
                area = void_surface_density(self.phi, planes, self._void_area, nx, ny, nz, dx, dy, dz)

            self.mc["void_area"] = area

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
                    half_y=mirror_y,
                )
                q_arr = np.ascontiguousarray(p_cell, dtype=np.float64).ravel() / self.cell_vol
                wp.copy(self.q_laser_vol, wp.from_numpy(q_arr, device="cpu"), count=nc)
            else:
                # Evaporation still cools the metal in void mode, but cannot gate optical loss.
                _pscale = 0.0
                if not single_void:
                    from .optical import read_temp_optics_config, compute_plume_gate
                    _topt = read_temp_optics_config()
                    _pevap_full = getattr(self, "_last_evap_power_W", 0.0) * (2.0 if mirror_y else 1.0)
                    _pscale = compute_plume_gate(
                        _pevap_full,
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
                    void_planes=planes,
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
            if (single_void and not self.baseline_2280832 and cfg.sigma > 0.0
                    and os.environ.get("LPBF_VOID_HEIGHT_REFINE", "1").strip() != "0"):
                from .void_capillary import refine_curvature
                refine_curvature(self, planes, mirror_y)
        else:
            self.kappa_raw.zero_()

        # ------------------------------------------------------------------ #
        # 3 & 4. Marangoni + Recoil + pack_faces + gas_gate + mushy_drag in VRAM
        # ------------------------------------------------------------------ #
        has_extra = 0
        f_mar_comps = None
        mar_3d = (os.environ.get("LPBF_MARANGONI_3D", "0").strip() == "1")
        if cfg.enable_marangoni and abs(cfg.dgamma_dT) > 0.0:
            if single_void:
                from .void_stress import marangoni
                f_mar_comps = marangoni(self, planes, area, mirror_y)
            else:
                normal_mode = "height" if (nx >= 3 and ny >= 3) else "phi"
                f_mar_comps = marangoni_csf_faces_device(
                    self.mesh, self.T, self.phi, self.fl, cfg.dgamma_dT, self.geom,
                    mag_smooth=1, liq_lo=0.50, normal_from=normal_mode, force_smooth=1,
                    mode_3d=mar_3d, rho_l=cfg.rho_liquid,
                    rho_g=cfg.rho_liquid if single_void else cfg.rho_gas,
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
                    factor=cfg.recoil_factor, mode="void" if single_void else "gfm",
                    void_thr=void_thr, **_rec_kw,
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
                raise ValueError(
                    "GPU-resident recoil with recoil_in_gfm=False requires LPBF_CSF_RECOIL_LIT=1 "
                    "(otherwise recoil pressure would be silently dropped)"
                )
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

        if single_void:
            self._update_anchored_solid(n_metal, powder_freeze, fl_block_thr)

        wp.launch(
            _mushy_drag_cell_kernel, dim=nc,
            inputs=[self.phi, self.fl, self._anchored, self.beta_cell, wp.float64(cfg.mushy_C),
                    wp.float64(cfg.mushy_eps), single_void, wp.float64(void_thr), nc],
            device=_DEV,
        )

        # Navier-Stokes convective momentum advection in VRAM (matches step_fs.py)
        momentum_substeps = 0
        momentum_cfl = 0.0
        advect_u = os.environ.get("LPBF_MOMENTUM_ADVECTION", "0").strip() == "1"
        remap = single_void and advect_u
        if advect_u and not single_void:
            umx0, umy0, umz0 = self._gpu_max_abs_3(
                self.ux, (nx + 1) * ny * nz,
                self.uy, nx * (ny + 1) * nz,
                self.uz, nx * ny * (nz + 1),
            )
            momentum_cfl = (umx0 / dx + umy0 / dy + umz0 / dz) * dt
            momentum_substeps = advect_momentum_mac_device(
                self.ux, self.uy, self.uz,
                dt, dx, dy, dz, nx, ny, nz,
                open_top=self.open_top_p,
                umax_xyz=(umx0, umy0, umz0),
                phi_w=None if single_void else self.phi,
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
        gas_harm = 1 if (os.environ.get("LPBF_DRAG_GAS_HARMONIC", "0").strip() == "1") else 0
        wp.launch(
            _finalize_extra_drag_face_kernel, dim=nf,
            inputs=[
                self.mc["extra_f"], self.mc["drag_f"], f_rec_lit_w,
                self.phi, self.beta_cell, self.mc["left"], self.mc["right"],
                self.mc["rho_f"], self.mc["u_f"],
                wp.float64(cfg.rho_liquid), wp.float64(cfg.rho_gas), wp.float64(dt),
                has_extra, has_rec_lit, int(1 if mar_3d else 0), gas_harm,
                single_void, wp.float64(void_thr), nf,
            ],
            device=_DEV,
        )
        if single_void:
            # 3D cell-wise no-penetration on solid metal (phi>=void_thr, fl<0.5)
            # never overwrites phi or refills keyholes, so powder_freeze blocks
            # both substrate and cold powder even when column-freeze is off.
            if powder_freeze:
                layers = nz
            elif cfg.freeze_solid_surface or cfg.pin_solid_substrate:
                layers = n_metal
            else:
                layers = 0
            wp.launch(_block_solid_faces, dim=nf,
                      inputs=[self.phi, self.fl, self._anchored, self.mc["left"], self.mc["right"],
                              self.mc["blocked"], self.mc["u_f"], nz, layers,
                              wp.float64(void_thr), wp.float64(fl_block_thr)],
                      device=_DEV)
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
                do_sig_t, do_cap_gate, single_void, nx, ny, nz,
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

        s_div_w = None
        if self.vapor_cond is not None and self._vapor_cond_tau_s > 0.0:
            s_div_w = self.vapor_cond.update(
                self.phi, self.T, self.fl,
                self.ux, self.uy, self.uz,
                T_boil=float(cfg.T_boil_K),
                T_liq=float(mat.T_liq),
                dx=dx, dy=dy, dz=dz, dt=dt,
                tau_cond_s=self._vapor_cond_tau_s,
            )
        if self.void_bubble_cond is not None:
            self.void_bubble_cond.update(
                self.phi, self.T, void_thr,
                T_boil=float(cfg.T_boil_K),
                T_liq=float(mat.T_liq),
                fl=self.fl,
                dt=float(dt),
            )

        _tp, t_viscous_s, t_face_jump_s, t_h2d, t_cg, t3, iters, res = run_fused_visc_mg_device(
            self.proj, self.mc, self.geom, dt,
            cfg.rho_liquid, cfg.rho_gas, cfg.mu_liquid, cfg.sigma,
            mu_gas=cfg.mu_gas, projection_rtol=cfg.projection_rtol,
            do_viscous=True, has_drag=1, has_cap=has_cap,
            free_top=cfg.free_top, symmetry=cfg.symmetry,
            viscous_rtol=cfg.viscous_rtol, maxiter=4000,
            open_top_p=self.open_top_p, release_keyhole_damping=rel_kh_damp,
            prec_damp_w=prec_damp_w, p_init=None, p_init_resident=True,
            has_mu_field=has_mu_field, s_div_w=s_div_w,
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
        if not math.isfinite(div_linf) or div_linf >= 1e30:
            raise FloatingPointError("Invalid velocity divergence after pressure projection")
        t_d2h = time.perf_counter() - t3
        t_projection_s = time.perf_counter() - _tp

        pure_gas_u_cap = float(os.environ.get("LPBF_PURE_GAS_U_CAP", "0").strip() or "0")
        if not single_void and pure_gas_u_cap > 0.0:
            wp.launch(_pure_gas_u_cap_kernel, dim=nc,
                      inputs=[self.ux, self.uy, self.uz, self.phi, self.scale_c,
                              wp.float64(pure_gas_u_cap), nx, ny, nz], device=_DEV)
            wp.launch(_apply_gas_u_cap_faces_kernel, dim=nc,
                      inputs=[self.ux, self.uy, self.uz, self.phi, self.scale_c, nx, ny, nz], device=_DEV)

        t_momentum_done = time.perf_counter()

        # ------------------------------------------------------------------ #
        # 6. Sub-cycled Weymouth-Yue PLIC VOF + solid freeze/pin in VRAM
        # ------------------------------------------------------------------ #
        transport = (self.ux, self.uy, self.uz)
        if single_void:
            wp.launch(_void_cell_velocity, dim=nc, inputs=[
                self.phi, *transport, self._carry, ny, nz, wp.float64(void_thr)], device=_DEV)
            for target, source in zip(self._transport, transport):
                wp.copy(target, source)
            transport = self._transport
            wp.launch(_void_transport_faces, dim=nc, inputs=[
                self.phi, self._carry, *transport, nx, ny, nz, wp.float64(void_thr)], device=_DEV)
        umax_x, umax_y, umax_z = self._gpu_max_abs_3(
            transport[0], (nx + 1) * ny * nz,
            transport[1], nx * (ny + 1) * nz,
            transport[2], nx * ny * (nz + 1),
        )
        u_max = max(umax_x, umax_y, umax_z)
        co_max = max(umax_x * dt / dx, umax_y * dt / dy, umax_z * dt / dz)
        n_vof_sub = max(1, int(math.ceil(co_max / max(cfg.max_vof_cfl, 1e-3))))
        if single_void:
            # Each axis can have two inward faces. Bound the entire WY
            # substep so even a converging minority phase fits in its cell.
            sum_co = dt * (umax_x/dx + umax_y/dy + umax_z/dz)
            if 4.0*sum_co > n_vof_sub:
                from .void_transport import volume_budget
                wp.launch(volume_budget, dim=nc, inputs=[
                    *transport, self.scale_c, wp.vec3d(dt/dx,dt/dy,dt/dz), ny, nz, 0], device=_DEV)
                max_swept = self._gpu_max_abs_1(self.scale_c, nc)
                n_vof_sub = max(n_vof_sub, int(math.ceil(2.0*max_swept)))
        dt_vof = dt / n_vof_sub

        # Reuse the step-end reduction from the preceding step.
        if not hasattr(self, "_volume"):
            self._volume = self._gpu_sum_1(self.phi, nc) * self.cell_vol
        vol_before = self._volume
        wp.copy(self.phi_prev, self.phi, count=nc)
        self._ensure_vof_slots(n_vof_sub)
        gpu_vof_records = []
        phi_cur_in = self.phi_prev
        if remap:
            from .void_transport import advect_mac
            velocity = (self.ux, self.uy, self.uz)
            momentum_substeps = n_vof_sub
            momentum_cfl = sum_co
            if not hasattr(self, "_mac_tmp"):
                self._mac_tmp = wp.empty_like(max(velocity, key=lambda u: u.size))
            for u, src in zip(velocity, transport):
                wp.copy(u, src)
        # Freeze Weymouth-Yue c_ref across all VOF substeps in single-phase void mode
        # so cells with div(u) != 0 (advancing void or zombie bubble sink) never flip
        # c_ref from 0 -> 1 mid-subcycle and destroy global metal volume.
        wy_cref_w = None
        if single_void:
            from .vof_warp import _plic_wy_cref_kernel
            if not hasattr(self, "_wy_cref"):
                self._wy_cref = wp.zeros(nc, dtype=wp.float64, device=_DEV)
            wp.launch(_plic_wy_cref_kernel, dim=nc, inputs=[self.phi_prev, self._wy_cref, nc], device=_DEV)
            wy_cref_w = self._wy_cref
        for sub_i in range(n_vof_sub):
            slot = self._vof_slots[sub_i]
            axis_order = _WY_AXIS_ORDERS[self._wy_counter % 3]
            self._wy_counter += 1
            plic_flux_step_device(
                phi_cur_in, slot["phi"],
                transport,
                (slot["fx"], slot["fy"], slot["fz"]),
                dt_vof, dx, dy, dz, nx, ny, nz,
                reuse_normals=False, axis_order=axis_order,
                weymouth_yue=True, clip_output=True,
                void_threshold=void_thr if single_void else 0.0,
                mirror_y=mirror_y,
                initial_planes=planes if sub_i == 0 else None,
                budget_checked=bool(single_void),
                c_ref_override=wy_cref_w,
            )
            if single_void:
                gpu_vof_records.append((slot["phi"], (slot["fx"], slot["fy"], slot["fz"]), axis_order, wy_cref_w))
            else:
                gpu_vof_records.append((slot["phi"], (slot["fx"], slot["fy"], slot["fz"])))
            if remap:
                wp.copy(self.scale_c, phi_cur_in)
                advect_mac(velocity, self.scale_c, self._mac_tmp, gpu_vof_records[-1][1],
                           axis_order, self.shape)
            elif single_void:
                wp.launch(_void_carry_velocity, dim=nc, inputs=[
                    slot["phi"], self._carry, self._carry_next,
                    slot["fx"], slot["fy"], slot["fz"], ny, nz], device=_DEV)
                self._carry, self._carry_next = self._carry_next, self._carry
            phi_cur_in = slot["phi"]

        wp.copy(self.phi, phi_cur_in, count=nc)
        # Closed single-phase VOF has no post-advection refill. Thermal
        # transport consumes the unmodified slots before the paired exit sink.
        vol_after_adv = self._gpu_sum_1(self.phi, nc) * self.cell_vol
        if not single_void and n_metal > 0:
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
        ledger = {} if single_void else None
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
        # Harmonic-mean face conductivity can double effective interface diffusivity (4*Fo_sub <= 1)
        safe_max_fo = min(max(cfg.max_cond_fo, 1e-3), 0.24)
        n_cond_sub = max(1, int(math.ceil(fo_sum / safe_max_fo)))

        evap_power_W = two_fluid_thermal_step_device(
            self.T, self.phi_prev, self.fl, self.q_laser_vol,
            gpu_vof_records, transport,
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
            compute_evap_power=need_evap, void_ledger=ledger, exit_start=nz - n_top_exit,
            void_mirror_y=mirror_y, void_area=area,
        )
        if need_evap:
            self._last_evap_power_W = float(evap_power_W)

        T_amb = float(getattr(cfg, "T_ambient_K", 300.0))
        nm_eff = int(n_metal) if (n_metal is not None and n_metal > 0) else 0
        wp.launch(
            _post_thermal_update_kernel, dim=nc,
            inputs=[
                self.T, self.fl, self.T_peak, self.phi,
                wp.float64(mat.T_sol), wp.float64(1.0 / max(mat.T_liq - mat.T_sol, 1e-12)),
                wp.float64(T_amb), nm_eff, int(n_top_exit), nx, ny, nz,
            ],
            device=_DEV,
        )
        remap_time = 0.0
        if remap:
            start_remap = time.perf_counter()
            if single_void:
                self._update_anchored_solid(n_metal, powder_freeze, fl_block_thr)
            # Preserve subthreshold transport before the pressure solve
            # zeros faces outside its domain. Refresh active cells afterwards.
            wp.launch(_void_cell_velocity, dim=nc, inputs=[
                self.phi, *velocity, self._carry, ny, nz, wp.float64(0.)], device=_DEV)
            div2, it2, res2 = self._project_remap(dt, layers, fl_block_thr)
            wp.launch(_void_cell_velocity, dim=nc, inputs=[
                self.phi, *velocity, self._carry, ny, nz, wp.float64(void_thr)], device=_DEV)
            div_linf = max(div_linf, div2)
            iters += it2
            res = max(res, res2)
            # The next adaptive step must also see newly active faces.
            end_max = self._gpu_max_abs_3(self.ux,self.ux.size,self.uy,self.uy.size,self.uz,self.uz.size)
            umax_x, umax_y, umax_z = (max(a,b) for a,b in zip((umax_x,umax_y,umax_z),end_max))
            u_max = max(umax_x,umax_y,umax_z)
            remap_time = time.perf_counter()-start_remap
        t_thermal_done = time.perf_counter()

        # Essential per-step scalar reductions (1 tiny D2H transfer)
        wp.launch(_step_end_scalars_p1, dim=_RED_THREADS,
                  inputs=[self.T, self.phi, self._r0, self._r1, self._r2, nc, _RED_THREADS], device=_DEV)
        wp.launch(_step_end_scalars_p2, dim=1,
                  inputs=[self._r0, self._r1, self._r2, self._sc, _RED_THREADS], device=_DEV)
        sc_end = self._sc.numpy()
        T_max = float(sc_end[0])
        T_min = float(sc_end[1])
        vol_after_pin = float(sc_end[2]) * self.cell_vol
        if T_max >= 1e30 or not np.isfinite(sc_end[:3]).all():
            raise FloatingPointError("Invalid temperature or metal volume")
        self._volume = vol_after_pin
        if ledger is not None:
            ledger["volume_residual_m3"] = vol_after_pin - vol_before + ledger["exit_m3"]
            ledger["adv_delta_m3"] = vol_after_adv - vol_before
            ledger["post_delta_m3"] = vol_after_pin - vol_after_adv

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
                    wp.float64(mat.T_liq), wp.float64(void_thr if single_void else 0.1), single_void, nx, ny, nz,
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
                "thermal": t_thermal_done - t_vof_done - remap_time,
                "remap_projection": remap_time,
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
            "pressure_rel_residual": res,
            "viscous_rel_residual": self.proj.viscous_residual,
            "momentum_substeps": momentum_substeps,
            "momentum_cfl": (
                momentum_cfl / max(1, momentum_substeps)
                if momentum_substeps > 0
                else (umax_x / dx + umax_y / dy + umax_z / dz) * dt
            ),
            "momentum_cfl_unsplit": (umax_x / dx + umax_y / dy + umax_z / dz) * dt,
            "momentum_rate_s": umax_x / dx + umax_y / dy + umax_z / dz,
            "balance": ledger,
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
