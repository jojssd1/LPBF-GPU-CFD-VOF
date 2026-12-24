# -*- coding: utf-8 -*-
"""Two-fluid phase-consistent enthalpy transport for PLIC-VOF LPBF simulations.

v5 GPU-Fused Fast-Path:
  - ``two_fluid_thermal_step_fused(...)`` runs the ENTIRE Step 7 thermal pipeline
    (mixture enthalpy E3 & k_cell init -> Fo-guarded conduction+laser substeps ->
    GPU 1 K evaporative cooling sink with column-normalized |grad(phi)|*phi ->
    PLIC-flux-consistent 3D enthalpy advection -> E->T & liquid_fraction) 100%
    inside GPU VRAM with zero CPU np.interp, zero CPU binary search, and zero
    intermediate D2H/H2D transfers.
  - Preserves all v4 helper APIs (``mixture_enthalpy_from_temp``,
    ``temp_from_mixture_enthalpy``, ``two_fluid_conduction_step``,
    ``two_fluid_advect_enthalpy``) with exact FP64 CPU fallback parity.
"""

from __future__ import annotations

import os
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


_EVAP_T_MIN = 293.0
_EVAP_T_MAX = 8000.0
_EVAP_N_TAB = int(_EVAP_T_MAX - _EVAP_T_MIN) + 1  # 1 K spacing


def _invert_E_numpy(E_arr: np.ndarray, phi_arr: np.ndarray,
                    H_grid: np.ndarray, T_grid: np.ndarray,
                    Cg: float) -> np.ndarray:
    """Exact piecewise-linear monotone inverse T = E^{-1}(phi, E) on CPU."""
    E = np.asarray(E_arr, dtype=np.float64).ravel()
    phi = np.asarray(phi_arr, dtype=np.float64).ravel()
    om_phi = 1.0 - phi
    T0 = float(T_grid[0])
    n = int(T_grid.size)
    last = n - 1

    Hg_grid = Cg * (T_grid - T0)
    E_min = phi * H_grid[0] + om_phi * Hg_grid[0]
    E_max = phi * H_grid[last] + om_phi * Hg_grid[last]

    lo = np.zeros(E.size, dtype=np.int32)
    hi = np.full(E.size, last, dtype=np.int32)
    for _ in range(12):
        mid = (lo + hi) >> 1
        E_mid = phi * H_grid[mid] + om_phi * Hg_grid[mid]
        go_right = E_mid <= E
        lo = np.where(go_right, mid, lo)
        hi = np.where(go_right, hi, mid)

    E_lo = phi * H_grid[lo] + om_phi * Hg_grid[lo]
    E_hi = phi * H_grid[hi] + om_phi * Hg_grid[hi]
    denom = np.maximum(E_hi - E_lo, 1e-30)
    frac = np.where(hi > lo, np.clip((E - E_lo) / denom, 0.0, 1.0), 0.0)
    T = T_grid[lo] + frac * (T_grid[hi] - T_grid[lo])
    T = np.where(E <= E_min, T_grid[0], T)
    T = np.where(E >= E_max, T_grid[last], T)
    return T.reshape(np.asarray(E_arr).shape)


def mixture_enthalpy_from_temp(T3: np.ndarray, phi3: np.ndarray,
                               material, Cg: float) -> np.ndarray:
    """Compute two-fluid mixture volumetric enthalpy E(phi, T) [J/m^3]."""
    T = np.asarray(T3, dtype=np.float64)
    phi = np.clip(np.asarray(phi3, dtype=np.float64), 0.0, 1.0)
    T0 = float(material._T_grid[0])
    Hm = material.enthalpy_from_temperature(T)
    Hg = float(Cg) * np.maximum(T - T0, 0.0)
    return phi * Hm + (1.0 - phi) * Hg


def temp_from_mixture_enthalpy(E3: np.ndarray, phi3: np.ndarray,
                               material, Cg: float) -> np.ndarray:
    """Invert two-fluid mixture enthalpy E(phi, T) -> T [K]."""
    return _invert_E_numpy(E3, phi3, material._H_grid, material._T_grid, float(Cg))


if WARP_AVAILABLE:
    @wp.func
    def _harmonic_k_tf(ka: wp.float64, kb: wp.float64) -> wp.float64:
        return wp.float64(2.0) * ka * kb / wp.max(ka + kb, wp.float64(1e-30))

    @wp.func
    def _interp_uniform_grid(x: wp.float64, x0: wp.float64, inv_dx: wp.float64,
                             y_grid: wp.array(dtype=wp.float64), n: int) -> wp.float64:
        if x <= x0:
            return y_grid[0]
        last = n - 1
        pos = (x - x0) * inv_dx
        if pos >= wp.float64(last):
            return y_grid[last]
        i0 = int(pos)
        if i0 >= last:
            return y_grid[last]
        frac = pos - wp.float64(i0)
        return y_grid[i0] + frac * (y_grid[i0 + 1] - y_grid[i0])

    @wp.func
    def _interp_nonuniform(x: wp.float64, x_nodes: wp.array(dtype=wp.float64),
                           y_nodes: wp.array(dtype=wp.float64), n: int) -> wp.float64:
        if x <= x_nodes[0]:
            return y_nodes[0]
        last = n - 1
        if x >= x_nodes[last]:
            return y_nodes[last]
        lo = int(0)
        hi = last
        for _ in range(12):
            mid = (lo + hi) / 2
            if x_nodes[mid] <= x:
                lo = mid
            else:
                hi = mid
        if hi <= lo:
            return y_nodes[lo]
        dx = x_nodes[hi] - x_nodes[lo]
        frac = wp.float64(0.0)
        if dx > wp.float64(0.0):
            frac = (x - x_nodes[lo]) / dx
        return y_nodes[lo] + frac * (y_nodes[hi] - y_nodes[lo])

    @wp.func
    def _phase_enthalpies(t: wp.float64, ref: wp.float64, inv_dT: wp.float64,
                          H: wp.array(dtype=wp.float64), n: int, Cg: wp.float64,
                          extend: int):
        # Continue the first/last linear segment. Use the same endpoints
        # as the inverse, including the gas contribution below Tref.
        if extend != 0:
            x = (t - ref) * inv_dT
            i = int(wp.clamp(x, wp.float64(0.0), wp.float64(n - 2)))
            return H[i] + (x - wp.float64(i)) * (H[i+1] - H[i]), Cg * (t - ref)
        return _interp_uniform_grid(t, ref, inv_dT, H, n), Cg * wp.max(t - ref, wp.float64(0.0))

    @wp.kernel
    def _tf_init_E_k_kernel(
        T_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        H_grid: wp.array(dtype=wp.float64),
        T0: wp.float64,
        inv_dT: wp.float64,
        n_H: int,
        k_T_nodes: wp.array(dtype=wp.float64),
        k_nodes: wp.array(dtype=wp.float64),
        n_k: int,
        k_clamp: wp.float64,
        Cg: wp.float64,
        k_gas: wp.float64,
        E_out: wp.array(dtype=wp.float64),
        k_out: wp.array(dtype=wp.float64),
        T_copy: wp.array(dtype=wp.float64),
        n_cells: int,
        extend: int,
    ):
        idx = wp.tid()
        if idx >= n_cells:
            return
        Tc = T_arr[idx]
        p = wp.clamp(phi_arr[idx], wp.float64(0.0), wp.float64(1.0))
        Hm, Hg = _phase_enthalpies(Tc, T0, inv_dT, H_grid, n_H, Cg, extend)
        E_out[idx] = p * Hm + (wp.float64(1.0) - p) * Hg
        km = wp.min(_interp_nonuniform(Tc, k_T_nodes, k_nodes, n_k), k_clamp)
        k_out[idx] = p * km + (wp.float64(1.0) - p) * k_gas
        T_copy[idx] = Tc

    @wp.kernel
    def _tf_conduction_substep_kernel(
        T_sub: wp.array(dtype=wp.float64),
        k_cell: wp.array(dtype=wp.float64),
        q_laser: wp.array(dtype=wp.float64),
        E_star: wp.array(dtype=wp.float64),
        dt_cond: wp.float64,
        inv_dx2: wp.float64,
        inv_dy2: wp.float64,
        inv_dz2: wp.float64,
        has_bottom_T: int,
        bottom_T: wp.float64,
        nx: int, ny: int, nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz

        Tc = T_sub[idx]
        kc = k_cell[idx]
        q_cond = wp.float64(0.0)
        sx = ny * nz

        if i > 0:
            q_cond += _harmonic_k_tf(kc, k_cell[idx - sx]) * (T_sub[idx - sx] - Tc) * inv_dx2
        if i < nx - 1:
            q_cond += _harmonic_k_tf(kc, k_cell[idx + sx]) * (T_sub[idx + sx] - Tc) * inv_dx2
        if j > 0:
            q_cond += _harmonic_k_tf(kc, k_cell[idx - nz]) * (T_sub[idx - nz] - Tc) * inv_dy2
        if j < ny - 1:
            q_cond += _harmonic_k_tf(kc, k_cell[idx + nz]) * (T_sub[idx + nz] - Tc) * inv_dy2
        if k > 0:
            q_cond += _harmonic_k_tf(kc, k_cell[idx - 1]) * (T_sub[idx - 1] - Tc) * inv_dz2
        if k < nz - 1:
            q_cond += _harmonic_k_tf(kc, k_cell[idx + 1]) * (T_sub[idx + 1] - Tc) * inv_dz2
        if has_bottom_T == 1 and k == 0:
            q_cond += wp.float64(2.0) * kc * (bottom_T - Tc) * inv_dz2

        E_star[idx] = E_star[idx] + dt_cond * (q_cond + q_laser[idx])

    @wp.func
    def _invert_E_scalar(
        e: wp.float64,
        p: wp.float64,
        H_grid: wp.array(dtype=wp.float64),
        T_grid: wp.array(dtype=wp.float64),
        Cg: wp.float64,
        n_grid: int,
        extend: int,
    ) -> wp.float64:
        omp = wp.float64(1.0) - p
        T0 = T_grid[0]
        last = n_grid - 1
        e_min = p * H_grid[0]
        if e <= e_min:
            if extend != 0:
                slope = p * (H_grid[1] - H_grid[0]) / (T_grid[1] - T0) + omp * Cg
                return T0 + (e - e_min) / slope
            return T0
        e_max = p * H_grid[last] + omp * Cg * (T_grid[last] - T0)
        if extend == 0 and e >= e_max:
            return T_grid[last]
        # Above the table the search selects [last-1,last].
        # The unbounded interpolation fraction then preserves excess energy.
        lo = int(0)
        hi = last
        for _ in range(12):
            mid = (lo + hi) / 2
            e_mid = p * H_grid[mid] + omp * Cg * (T_grid[mid] - T0)
            if e_mid <= e:
                lo = mid
            else:
                hi = mid
        if hi <= lo:
            return T_grid[lo]
        e0 = p * H_grid[lo] + omp * Cg * (T_grid[lo] - T0)
        e1 = p * H_grid[hi] + omp * Cg * (T_grid[hi] - T0)
        frac = wp.float64(0.0)
        if e1 > e0:
            frac = (e - e0) / (e1 - e0)
        return T_grid[lo] + frac * (T_grid[hi] - T_grid[lo])

    @wp.kernel
    def _tf_E_to_T_kernel(
        E_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        H_grid: wp.array(dtype=wp.float64),
        T_grid: wp.array(dtype=wp.float64),
        Cg: wp.float64,
        T_out: wp.array(dtype=wp.float64),
        n_cells: int,
        n_grid: int,
        extend: int,
    ):
        idx = wp.tid()
        if idx >= n_cells:
            return
        T_out[idx] = _invert_E_scalar(
            E_arr[idx], phi_arr[idx], H_grid, T_grid, Cg, n_grid, extend
        )

    @wp.kernel
    def _void_interface_cond_pair_kernel(
        E_arr: wp.array(dtype=wp.float64),
        T_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        k_cell: wp.array(dtype=wp.float64),
        H_grid: wp.array(dtype=wp.float64),
        T_grid: wp.array(dtype=wp.float64),
        T0: wp.float64,
        inv_dT: wp.float64,
        n_H: int,
        k_T_nodes: wp.array(dtype=wp.float64),
        k_nodes: wp.array(dtype=wp.float64),
        n_k: int,
        k_clamp: wp.float64,
        Cg: wp.float64,
        dt_inv_h2: wp.float64,
        axis: int,
        parity: int,
        nx: int, ny: int, nz: int,
    ):
        """Conservative pairwise implicit metal-contact conduction for partial VOF cells.

        Restores metal-to-metal face conductance where mixture k_cell = p*km + (1-p)*k_gas
        artificially insulates thin surface slivers from adjacent bulk metal, while keeping
        pure-void faces insulating and preserving exact enthalpy conservation and maximum principle.
        """
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz

        nb = int(-1)
        if axis == 0:
            if (i % 2) != parity or i >= nx - 1:
                return
            nb = idx + ny * nz
        elif axis == 1:
            if (j % 2) != parity or j >= ny - 1:
                return
            nb = idx + nz
        else:
            if (k % 2) != parity or k >= nz - 1:
                return
            nb = idx + 1

        zero = wp.float64(0.0)
        half = wp.float64(0.5)
        one = wp.float64(1.0)
        pa = wp.clamp(phi_arr[idx], zero, one)
        pb = wp.clamp(phi_arr[nb], zero, one)
        if pa <= zero or pb <= zero:
            return
        if pa >= one and pb >= one:
            return

        Ta = T_arr[idx]
        Tb = T_arr[nb]
        dT = Ta - Tb
        if wp.abs(dT) <= wp.float64(1.0e-12):
            return

        kma = wp.min(_interp_nonuniform(Ta, k_T_nodes, k_nodes, n_k), k_clamp)
        kmb = wp.min(_interp_nonuniform(Tb, k_T_nodes, k_nodes, n_k), k_clamp)
        contact = wp.min(one, wp.max(pa, pb) / half)
        k_metal = _harmonic_k_tf(kma, kmb) * contact
        k_old = _harmonic_k_tf(k_cell[idx], k_cell[nb])
        dk = k_metal - k_old
        if dk <= zero:
            return

        Hma_a, Hga_a = _phase_enthalpies(Ta, T0, inv_dT, H_grid, n_H, Cg, 1)
        Hma_b, Hga_b = _phase_enthalpies(Tb, T0, inv_dT, H_grid, n_H, Cg, 1)
        dHm = Hma_a - Hma_b
        dHg = Hga_a - Hga_b
        Ca = (pa * dHm + (one - pa) * dHg) / dT
        Cb = (pb * dHm + (one - pb) * dHg) / dT
        if Ca <= wp.float64(1.0e-30) or Cb <= wp.float64(1.0e-30):
            return

        g_dt = dk * dt_inv_h2
        dE = (g_dt / (one + g_dt * (one / Ca + one / Cb))) * dT
        ea_new = E_arr[idx] - dE
        eb_new = E_arr[nb] + dE
        E_arr[idx] = ea_new
        E_arr[nb] = eb_new
        T_arr[idx] = _invert_E_scalar(ea_new, pa, H_grid, T_grid, Cg, n_H, 1)
        T_arr[nb] = _invert_E_scalar(eb_new, pb, H_grid, T_grid, Cg, n_H, 1)

    @wp.kernel
    def _tf_evap_column_kernel(
        T_init: wp.array(dtype=wp.float64),
        T_star: wp.array(dtype=wp.float64),
        E_star: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        q_evap_tab: wp.array(dtype=wp.float64),
        evap_t0: wp.float64,
        n_evap: int,
        Hm_liq: wp.float64,
        Hg_liq: wp.float64,
        dt: wp.float64,
        dx: wp.float64, dy: wp.float64, dz: wp.float64,
        dE_out: wp.array(dtype=wp.float64),
        nx: int, ny: int, nz: int,
    ):
        """One thread per (i, j) column: exact central |grad(phi)|*phi column normalization + evap sink."""
        col_id = wp.tid()
        if col_id >= nx * ny:
            return
        i = col_id / ny
        j = col_id - i * ny
        sx = ny * nz
        base = i * sx + j * nz
        inv_2dx = wp.float64(0.5) / dx
        inv_2dy = wp.float64(0.5) / dy
        inv_2dz = wp.float64(0.5) / dz

        # Pass 1: column integral of |grad(phi)| * phi
        col_sum = wp.float64(0.0)
        for k in range(nz):
            idx = base + k
            p = phi_arr[idx]
            if p > wp.float64(0.0):
                # Central difference matching operators.cell_gradient (one-sided / zero-Neumann at walls)
                px_l = p
                if i > 0:
                    px_l = phi_arr[idx - sx]
                px_r = p
                if i < nx - 1:
                    px_r = phi_arr[idx + sx]
                py_l = p
                if j > 0:
                    py_l = phi_arr[idx - nz]
                py_r = p
                if j < ny - 1:
                    py_r = phi_arr[idx + nz]
                pz_l = p
                if k > 0:
                    pz_l = phi_arr[idx - 1]
                pz_r = p
                if k < nz - 1:
                    pz_r = phi_arr[idx + 1]
                gx = (px_r - px_l) * inv_2dx
                gy = (py_r - py_l) * inv_2dy
                gz = (pz_r - pz_l) * inv_2dz
                col_sum += wp.sqrt(gx * gx + gy * gy + gz * gz) * p * dz

        scale = wp.float64(1.0)
        if col_sum > wp.float64(1.0e-12):
            scale = wp.float64(1.0) / col_sum

        # Pass 2: apply evaporative sink
        for k in range(nz):
            idx = base + k
            p = phi_arr[idx]
            fl = fl_arr[idx]
            t_fl = wp.clamp((fl - wp.float64(0.50)) / wp.float64(0.10), wp.float64(0.0), wp.float64(1.0))
            gate = t_fl * t_fl * (wp.float64(3.0) - wp.float64(2.0) * t_fl)
            if p <= wp.float64(0.0) or gate <= wp.float64(0.0):
                dE_out[idx] = wp.float64(0.0)
                continue
            px_l = p
            if i > 0:
                px_l = phi_arr[idx - sx]
            px_r = p
            if i < nx - 1:
                px_r = phi_arr[idx + sx]
            py_l = p
            if j > 0:
                py_l = phi_arr[idx - nz]
            py_r = p
            if j < ny - 1:
                py_r = phi_arr[idx + nz]
            pz_l = p
            if k > 0:
                pz_l = phi_arr[idx - 1]
            pz_r = p
            if k < nz - 1:
                pz_r = phi_arr[idx + 1]
            gx = (px_r - px_l) * inv_2dx
            gy = (py_r - py_l) * inv_2dy
            gz = (pz_r - pz_l) * inv_2dz
            mag = wp.sqrt(gx * gx + gy * gy + gz * gz) * p * scale * gate

            Tev = wp.max(wp.float64(0.5) * (T_init[idx] + T_star[idx]), wp.float64(300.0))
            q_area = _interp_uniform_grid(Tev, evap_t0, wp.float64(1.0), q_evap_tab, n_evap)
            E_floor = p * Hm_liq + (wp.float64(1.0) - p) * Hg_liq
            avail = wp.max(wp.float64(0.0), E_star[idx] - E_floor)
            dE = wp.min(q_area * mag * dt, avail)
            E_star[idx] = E_star[idx] - dE
            dE_out[idx] = dE

    @wp.kernel
    def _void_evap_implicit(
        p: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64),
        temp: wp.array(dtype=wp.float64), energy: wp.array(dtype=wp.float64),
        loss: wp.array(dtype=wp.float64), flux: wp.array(dtype=wp.float64),
        t0q: wp.float64, nq: int, H: wp.array(dtype=wp.float64), nh: int,
        ref: wp.float64, inv_dT: wp.float64, Cg: wp.float64,
        t_liq: wp.float64, dt: wp.float64,
        eps_rad: wp.float64, h_conv: wp.float64, T_surr: wp.float64,
    ):
        # Backward Euler for the stiff surface sink (evaporation + optional
        # radiation eps*sigma_SB*(T^4 - T_surr^4) + convection h*(T - T_surr)).
        # Evaluate liquid state after laser/conduction, so a newly molten thin cell can also cool.
        q = wp.tid()
        zero = wp.float64(0.0)
        loss[q] = zero
        has_rc = (eps_rad > zero) or (h_conv > zero)
        if area[q] <= zero:
            return
        if (not has_rc) and temp[q] <= t_liq:
            return
        if has_rc and temp[q] <= T_surr and temp[q] <= t_liq:
            return
        metal = p[q]
        gas = wp.float64(1.0)-metal
        t_floor = t_liq
        if has_rc:
            t_floor = wp.max(T_surr, ref)
            if temp[q] < t_floor:
                return
        hm, hg = _phase_enthalpies(t_floor, ref, inv_dT, H, nh, Cg, 1)
        available = wp.max(zero, energy[q] - metal*hm - gas*hg)
        factor = area[q]*dt
        sig_sb = wp.float64(5.670374419e-8)
        ts2 = T_surr*T_surr
        ts4 = ts2*ts2
        # Split strictly around the evaporative onset jump at T = t_liq so
        # backward Euler never subcools below t_liq when radiation/convection is on.
        hm_l, hg_l = _phase_enthalpies(t_liq, ref, inv_dT, H, nh, Cg, 1)
        E_liq = metal*hm_l + gas*hg_l
        q_rc_liq = zero
        if has_rc and t_liq > T_surr:
            tl2 = t_liq*t_liq
            q_rc_liq = eps_rad*sig_sb*(tl2*tl2 - ts4) + h_conv*(t_liq - T_surr)
        q_ev_liq = _interp_uniform_grid(t_liq, t0q, wp.float64(1.0), flux, nq)

        if has_rc and (temp[q] <= t_liq or E_liq + factor*q_rc_liq >= energy[q]):
            # Pure smooth radiation + convection regime: T_new in [t_floor, min(temp[q], t_liq)]
            lo = t_floor
            hi = wp.min(temp[q], t_liq)
            for it in range(36):
                mid = (lo+hi)*wp.float64(0.5)
                h1, h2 = _phase_enthalpies(mid, ref, inv_dT, H, nh, Cg, 1)
                q_surf = zero
                if mid > T_surr:
                    m2 = mid*mid
                    q_surf = eps_rad*sig_sb*(m2*m2 - ts4) + h_conv*(mid - T_surr)
                if metal*h1+gas*h2+factor*q_surf > energy[q]:
                    hi = mid
                else:
                    lo = mid
            q_final = zero
            if hi > T_surr:
                h2_f = hi*hi
                q_final = eps_rad*sig_sb*(h2_f*h2_f - ts4) + h_conv*(hi - T_surr)
            de = wp.min(available, factor*q_final)
        elif E_liq + factor*(q_rc_liq + q_ev_liq) >= energy[q]:
            # Exact implicit equilibrium sits at the jump T_new == t_liq
            de = wp.min(available, wp.max(zero, energy[q] - E_liq))
        else:
            # Smooth evaporation + radiation + convection regime: T_new in (t_liq, temp[q]]
            lo = t_liq
            hi = temp[q]
            for it in range(36):
                mid = (lo+hi)*wp.float64(0.5)
                h1, h2 = _phase_enthalpies(mid, ref, inv_dT, H, nh, Cg, 1)
                q_surf = _interp_uniform_grid(mid, t0q, wp.float64(1.0), flux, nq)
                if has_rc and mid > T_surr:
                    m2 = mid*mid
                    q_surf += eps_rad*sig_sb*(m2*m2 - ts4) + h_conv*(mid - T_surr)
                if metal*h1+gas*h2+factor*q_surf > energy[q]:
                    hi = mid
                else:
                    lo = mid
            q_final = _interp_uniform_grid(hi, t0q, wp.float64(1.0), flux, nq)
            if has_rc and hi > T_surr:
                h2_f = hi*hi
                q_final += eps_rad*sig_sb*(h2_f*h2_f - ts4) + h_conv*(hi - T_surr)
            de = wp.min(available, factor*q_final)
        loss[q] = de
        energy[q] -= de

    @wp.kernel
    def _tf_evap_3d_csf_kernel(
        T_init: wp.array(dtype=wp.float64),
        T_star: wp.array(dtype=wp.float64),
        E_star: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        q_evap_tab: wp.array(dtype=wp.float64),
        evap_t0: wp.float64,
        n_evap: int,
        Hm_liq: wp.float64,
        Hg_liq: wp.float64,
        rho_l: wp.float64,
        rho_g: wp.float64,
        dt: wp.float64,
        dx: wp.float64, dy: wp.float64, dz: wp.float64,
        dE_out: wp.array(dtype=wp.float64),
        nx: int, ny: int, nz: int,
    ):
        """Literature-standard 3D CSF evaporative cooling: q_evap * |grad(phi)| * 2*rho/(rho_l+rho_g).

        Removes legacy 1/col vertical column normalization so steep keyhole walls
        retain their true 3D surface area and floating droplets cannot suppress
        keyhole-bottom evaporative cooling. Zero Python ternaries (Warp 1.4.2 safe).
        """
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        sx = ny * nz

        p = phi_arr[idx]
        fl = fl_arr[idx]
        t_fl = wp.clamp((fl - wp.float64(0.50)) / wp.float64(0.10), wp.float64(0.0), wp.float64(1.0))
        gate = t_fl * t_fl * (wp.float64(3.0) - wp.float64(2.0) * t_fl)
        if p <= wp.float64(1.0e-6) or gate <= wp.float64(0.0):
            dE_out[idx] = wp.float64(0.0)
            return

        px_l = p
        if i > 0:
            px_l = phi_arr[idx - sx]
        px_r = p
        if i < nx - 1:
            px_r = phi_arr[idx + sx]
        py_l = p
        if j > 0:
            py_l = phi_arr[idx - nz]
        py_r = p
        if j < ny - 1:
            py_r = phi_arr[idx + nz]
        pz_l = p
        if k > 0:
            pz_l = phi_arr[idx - 1]
        pz_r = p
        if k < nz - 1:
            pz_r = phi_arr[idx + 1]

        gx = (px_r - px_l) * (wp.float64(0.5) / dx)
        gy = (py_r - py_l) * (wp.float64(0.5) / dy)
        gz = (pz_r - pz_l) * (wp.float64(0.5) / dz)
        grad_mag = wp.sqrt(gx * gx + gy * gy + gz * gz)
        if grad_mag <= wp.float64(1.0e-12):
            dE_out[idx] = wp.float64(0.0)
            return

        rho_c = rho_g + (rho_l - rho_g) * p
        weight = (wp.float64(2.0) * rho_c) / (rho_l + rho_g)
        mag = grad_mag * weight * gate

        Tev = wp.max(wp.float64(0.5) * (T_init[idx] + T_star[idx]), wp.float64(300.0))
        q_area = _interp_uniform_grid(Tev, evap_t0, wp.float64(1.0), q_evap_tab, n_evap)
        E_floor = p * Hm_liq + (wp.float64(1.0) - p) * Hg_liq
        avail = wp.max(wp.float64(0.0), E_star[idx] - E_floor)
        dE = wp.min(q_area * mag * dt, avail)
        E_star[idx] = E_star[idx] - dE
        dE_out[idx] = dE

    @wp.kernel
    def _tf_build_Hm_Hg_kernel(
        T_arr: wp.array(dtype=wp.float64),
        H_grid: wp.array(dtype=wp.float64),
        T0: wp.float64,
        inv_dT: wp.float64,
        n_H: int,
        Cg: wp.float64,
        Hm_out: wp.array(dtype=wp.float64),
        Hg_out: wp.array(dtype=wp.float64),
        n_cells: int,
        extend: int,
    ):
        idx = wp.tid()
        if idx >= n_cells:
            return
        Tc = T_arr[idx]
        hm, hg = _phase_enthalpies(Tc, T0, inv_dT, H_grid, n_H, Cg, extend)
        Hm_out[idx] = hm
        Hg_out[idx] = hg

    @wp.kernel
    def _tf_advect_consistent_kernel(
        E_in: wp.array(dtype=wp.float64),
        Hm_in: wp.array(dtype=wp.float64),
        Hg_in: wp.array(dtype=wp.float64),
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        fx: wp.array(dtype=wp.float64),
        fy: wp.array(dtype=wp.float64),
        fz: wp.array(dtype=wp.float64),
        E_out: wp.array(dtype=wp.float64),
        dt_over_dx: wp.float64,
        dt_over_dy: wp.float64,
        dt_over_dz: wp.float64,
        Hg_ambient: wp.float64,
        open_top: int,
        nx: int, ny: int, nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        sx = ny * nz

        Hm_c = Hm_in[idx]
        Hg_c = Hg_in[idx]
        net = wp.float64(0.0)

        if i > 0:
            fid = (i * ny + j) * nz + k
            cf = ux[fid] * dt_over_dx
            fp = fx[fid]
            fg = cf - fp
            if cf >= wp.float64(0.0):
                net += fp * Hm_in[idx - sx] + fg * Hg_in[idx - sx]
            else:
                net += fp * Hm_c + fg * Hg_c
        if i < nx - 1:
            fid = ((i + 1) * ny + j) * nz + k
            cf = ux[fid] * dt_over_dx
            fp = fx[fid]
            fg = cf - fp
            if cf >= wp.float64(0.0):
                net -= fp * Hm_c + fg * Hg_c
            else:
                net -= fp * Hm_in[idx + sx] + fg * Hg_in[idx + sx]

        if j > 0:
            fid = (i * (ny + 1) + j) * nz + k
            cf = uy[fid] * dt_over_dy
            fp = fy[fid]
            fg = cf - fp
            if cf >= wp.float64(0.0):
                net += fp * Hm_in[idx - nz] + fg * Hg_in[idx - nz]
            else:
                net += fp * Hm_c + fg * Hg_c
        if j < ny - 1:
            fid = (i * (ny + 1) + (j + 1)) * nz + k
            cf = uy[fid] * dt_over_dy
            fp = fy[fid]
            fg = cf - fp
            if cf >= wp.float64(0.0):
                net -= fp * Hm_c + fg * Hg_c
            else:
                net -= fp * Hm_in[idx + nz] + fg * Hg_in[idx + nz]

        if k > 0:
            fid = (i * ny + j) * (nz + 1) + k
            cf = uz[fid] * dt_over_dz
            fp = fz[fid]
            fg = cf - fp
            if cf >= wp.float64(0.0):
                net += fp * Hm_in[idx - 1] + fg * Hg_in[idx - 1]
            else:
                net += fp * Hm_c + fg * Hg_c
        if k < nz - 1:
            fid = (i * ny + j) * (nz + 1) + (k + 1)
            cf = uz[fid] * dt_over_dz
            fp = fz[fid]
            fg = cf - fp
            if cf >= wp.float64(0.0):
                net -= fp * Hm_c + fg * Hg_c
            else:
                net -= fp * Hm_in[idx + 1] + fg * Hg_in[idx + 1]
        elif open_top == 1:
            fid = (i * ny + j) * (nz + 1) + nz
            cf = uz[fid] * dt_over_dz
            fp = fz[fid]
            fg = cf - fp
            if cf >= wp.float64(0.0):
                net -= fp * Hm_c + fg * Hg_c
            else:
                net -= fg * Hg_ambient

        E_out[idx] = E_in[idx] + net

    _TF_RED_THREADS = 256

    @wp.kernel
    def _tf_advect_axis_wy_kernel(
        E_in: wp.array(dtype=wp.float64),
        phi_in: wp.array(dtype=wp.float64),
        Hm_in: wp.array(dtype=wp.float64),
        Hg_in: wp.array(dtype=wp.float64),
        u_ax: wp.array(dtype=wp.float64),
        f_ax: wp.array(dtype=wp.float64),
        c_ref: wp.array(dtype=wp.float64),
        E_out: wp.array(dtype=wp.float64),
        phi_out: wp.array(dtype=wp.float64),
        exchange: wp.array(dtype=wp.float64),
        dt_over_h: wp.float64,
        axis: int,
        nx: int,
        ny: int,
        nz: int,
    ):
        """One directional sweep of 3-sweep sequential WY enthalpy advection.

        Matches void_transport.wy_update sweep-by-sweep so metal arriving on
        sweep 0 carries its true temperature when departing on sweeps 1-2,
        eliminating unsplit-advection 15,000-37,000 K and negative-K spikes,
        and adds the exact uniform-T dilatation + void complement correction
            delta = (Hg + c_ref * (Hm - Hg)) * (cf_hi - cf_lo)
        into both E_out and the thermal ledger reservoir ``exchange``.
        """
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        z = wp.float64(0.0)
        one = wp.float64(1.0)

        coord = k
        dim_ax = nz
        stride = int(1)
        fid_lo = (i * ny + j) * (nz + 1) + k
        fid_hi = fid_lo + 1
        if axis == 0:
            coord = i
            dim_ax = nx
            stride = ny * nz
            fid_lo = (i * ny + j) * nz + k
            fid_hi = fid_lo + stride
        elif axis == 1:
            coord = j
            dim_ax = ny
            stride = nz
            fid_lo = (i * (ny + 1) + j) * nz + k
            fid_hi = fid_lo + stride

        Hm_c = Hm_in[idx]
        Hg_c = Hg_in[idx]
        cf_lo = z
        fp_lo = z
        cf_hi = z
        fp_hi = z
        net = z

        if coord > 0:
            cf_lo = wp.clamp(u_ax[fid_lo] * dt_over_h, wp.float64(-1.0), one)
            fp_lo = f_ax[fid_lo]
            fg_lo = cf_lo - fp_lo
            if cf_lo >= z:
                net += fp_lo * Hm_in[idx - stride] + fg_lo * Hg_in[idx - stride]
            else:
                net += fp_lo * Hm_c + fg_lo * Hg_c

        if coord < dim_ax - 1:
            cf_hi = wp.clamp(u_ax[fid_hi] * dt_over_h, wp.float64(-1.0), one)
            fp_hi = f_ax[fid_hi]
            fg_hi = cf_hi - fp_hi
            if cf_hi >= z:
                net -= fp_hi * Hm_c + fg_hi * Hg_c
            else:
                net -= fp_hi * Hm_in[idx + stride] + fg_hi * Hg_in[idx + stride]

        ref = c_ref[idx]
        div_ax = cf_hi - cf_lo
        delta = (Hg_c + ref * (Hm_c - Hg_c)) * div_ax
        E_out[idx] = E_in[idx] + net + delta
        exchange[idx] += delta

        # Exact WY sweep update matching void_transport.wy_update
        v = phi_in[idx]
        l = fp_lo
        r = fp_hi
        if ref > z:
            v = one - v
            l = cf_lo - l
            r = cf_hi - r
        rem_v = v - (wp.max(-l, z) + wp.max(r, z))
        if rem_v < z and rem_v >= wp.float64(-2.0e-15):
            rem_v = z
        v = rem_v + (wp.max(l, z) + wp.max(-r, z))
        if v > one and v <= one + wp.float64(2.0e-15):
            v = one
        if ref > z:
            v = one - v
        phi_out[idx] = v

    @wp.kernel
    def _void_heat_correction(
        E: wp.array(dtype=wp.float64), Hg: wp.array(dtype=wp.float64),
        ux: wp.array(dtype=wp.float64), uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64), exchange: wp.array(dtype=wp.float64),
        dt_x: wp.float64, dt_y: wp.float64, dt_z: wp.float64, ny: int, nz: int,
    ):
        # Metal flux is the same PLIC flux as in VOF. Gas fills its complement
        # without a continuity solve. Add Hg*dt*div(u) so that uniform T is
        # preserved in voids. Account for this reservoir exchange separately.
        q = wp.tid()
        i = q / (ny * nz)
        ij = q / nz
        y = q + i * nz
        z = q + ij
        div_dt = (ux[q + ny * nz] - ux[q]) * dt_x
        div_dt += (uy[y + nz] - uy[y]) * dt_y
        div_dt += (uz[z + 1] - uz[z]) * dt_z
        delta = Hg[q] * div_dt
        E[q] += delta
        exchange[q] += delta

    @wp.kernel
    def _bottom_exchange(T: wp.array(dtype=wp.float64), k: wp.array(dtype=wp.float64),
                         total: wp.array(dtype=wp.float64), bottom: wp.float64,
                         scale: wp.float64, nz: int):
        q = wp.tid() * nz
        total[q] += scale * k[q] * (bottom - T[q])

    @wp.kernel
    def _finish_ledger(parts: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64), stride: int):
        row = wp.tid()
        value = wp.float64(0.0)
        for i in range(stride):
            value += parts[row * stride + i]
        out[row] = value

    @wp.kernel
    def _thermal_ledger(
        phi0: wp.array(dtype=wp.float64), phi_adv: wp.array(dtype=wp.float64),
        T0_arr: wp.array(dtype=wp.float64), T: wp.array(dtype=wp.float64),
        H: wp.array(dtype=wp.float64), qlaser: wp.array(dtype=wp.float64),
        bottom: wp.array(dtype=wp.float64), exchange: wp.array(dtype=wp.float64),
        out: wp.array(dtype=wp.float64), Tref: wp.float64, inv_dT: wp.float64,
        Cg: wp.float64, Ta: wp.float64, dt: wp.float64, nH: int,
        nz: int, exit_start: int, n: int, stride: int,
    ):
        tid = wp.tid()
        start = wp.float64(0.0)
        end = wp.float64(0.0)
        laser = wp.float64(0.0)
        floor = wp.float64(0.0)
        reservoir = wp.float64(0.0)
        removed = wp.float64(0.0)
        volume = wp.float64(0.0)
        excess = wp.float64(0.0)
        deficit = wp.float64(0.0)
        eg_max = Cg * wp.float64(nH - 1) / inv_dT
        q = tid
        while q < n:
            a = T0_arr[q]
            b = T[q]
            p = phi_adv[q]
            em0, eg0 = _phase_enthalpies(a, Tref, inv_dT, H, nH, Cg, 1)
            em1, eg1 = _phase_enthalpies(b, Tref, inv_dT, H, nH, Cg, 1)
            start += eg0 + phi0[q] * (em0 - eg0)
            eb = eg1 + p * (em1 - eg1)
            if q % nz >= exit_start:
                replacement = Cg * (Ta - Tref)
                removed += eb - replacement
                volume += p
                eb = replacement
            else:
                excess += wp.max(eb - (eg_max + p * (H[nH-1] - eg_max)), wp.float64(0.0))
                deficit += wp.max(p * H[0] - eb, wp.float64(0.0))
            end += eb
            laser += dt * qlaser[q]
            floor += bottom[q]
            reservoir += exchange[q]
            q += stride
        out[tid] = start
        out[stride + tid] = end
        out[2 * stride + tid] = laser
        out[3 * stride + tid] = floor
        out[4 * stride + tid] = reservoir
        out[5 * stride + tid] = removed
        out[6 * stride + tid] = volume
        # Row 7 is filled by the evaporation reduction.
        out[8 * stride + tid] = excess
        out[9 * stride + tid] = deficit

    @wp.kernel
    def _tf_sum_p1_kernel(src: wp.array(dtype=wp.float64), p_red: wp.array(dtype=wp.float64),
                          n: int, n_red: int):
        tid = wp.tid()
        acc = wp.float64(0.0)
        idx = tid
        while idx < n:
            acc += src[idx]
            idx += n_red
        p_red[tid] = acc

    @wp.kernel
    def _tf_sum_p2_kernel(p_red: wp.array(dtype=wp.float64), out_s: wp.array(dtype=wp.float64), n_red: int):
        if wp.tid() == 0:
            acc = wp.float64(0.0)
            for i in range(n_red):
                acc += p_red[i]
            out_s[0] = acc


_TF_BUF_CACHE: dict = {}
_TF_TABLE_CACHE: dict = {}
_TF_MAT_CACHE: dict = {}
_TF_EVAP_CACHE: dict = {}


def _get_tf_buffers(nx: int, ny: int, nz: int):
    key = (nx, ny, nz)
    buf = _TF_BUF_CACHE.get(key)
    if buf is not None:
        return buf
    nc = nx * ny * nz
    buf = {
        "T_init": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "T": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "phi": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "fl": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "k": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "q": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "E_a": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "E_b": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "dE": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "Hm": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "Hg": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "ux": wp.zeros((nx + 1) * ny * nz, dtype=wp.float64, device=_DEV),
        "uy": wp.zeros(nx * (ny + 1) * nz, dtype=wp.float64, device=_DEV),
        "uz": wp.zeros(nx * ny * (nz + 1), dtype=wp.float64, device=_DEV),
        "fx": wp.zeros((nx + 1) * ny * nz, dtype=wp.float64, device=_DEV),
        "fy": wp.zeros(nx * (ny + 1) * nz, dtype=wp.float64, device=_DEV),
        "fz": wp.zeros(nx * ny * (nz + 1), dtype=wp.float64, device=_DEV),
        "red": wp.zeros(_TF_RED_THREADS, dtype=wp.float64, device=_DEV),
        "sum": wp.zeros(1, dtype=wp.float64, device=_DEV),
    }
    _TF_BUF_CACHE[key] = buf
    return buf


def _get_tf_tables(H_grid: np.ndarray, T_grid: np.ndarray):
    key = (id(H_grid), id(T_grid), H_grid.size)
    entry = _TF_TABLE_CACHE.get(key)
    if entry is not None:
        return entry
    entry = (
        wp.from_numpy(np.ascontiguousarray(H_grid, dtype=np.float64), device=_DEV),
        wp.from_numpy(np.ascontiguousarray(T_grid, dtype=np.float64), device=_DEV),
    )
    _TF_TABLE_CACHE[key] = entry
    return entry


def _read_k_liquid_clamp() -> float:
    """Return LPBF_K_LIQUID_CLAMP float value if set, else 1e30 (no clamp)."""
    kc = os.environ.get("LPBF_K_LIQUID_CLAMP", "").strip()
    return float(kc) if kc else 1.0e30


def _get_tf_mat_tables(material):
    key = (id(material), int(material._H_grid.size), int(material.k_nodes.size))
    entry = _TF_MAT_CACHE.get(key)
    if entry is not None:
        return entry
    H_grid_w, T_grid_w = _get_tf_tables(material._H_grid, material._T_grid)
    k_T_w = wp.from_numpy(np.ascontiguousarray(material.k_T_nodes, dtype=np.float64), device=_DEV)
    k_w = wp.from_numpy(np.ascontiguousarray(material.k_nodes, dtype=np.float64), device=_DEV)
    T0 = float(material._T_grid[0])
    dT = float(material._T_grid[1] - material._T_grid[0])
    Hm_liq = float(material.enthalpy_from_temperature(material.T_liq))
    entry = (H_grid_w, T_grid_w, k_T_w, k_w, T0, 1.0 / dT, Hm_liq)
    _TF_MAT_CACHE[key] = entry
    return entry


def _get_evap_table_gpu(
    beta: float,
    T_boil: float | None = None,
    L_vap: float | None = None,
    M: float | None = None,
):
    from .recoil import _evap_model_mode, _resolve_single_params, evaporative_heat_flux
    evap_mode = _evap_model_mode()
    t_b, _, l_v, m_m, _ = _resolve_single_params(T_boil=T_boil, L_vap=L_vap, M=M)
    evap_3c = (
        os.environ.get("LPBF_EVAP_CARD", "").strip(),
        os.environ.get("LPBF_EVAP_BRANCH", "").strip(),
        os.environ.get("LPBF_EVAP_GAMMA_AL", "").strip(),
    )
    key = (evap_mode, float(beta), float(t_b), float(l_v), float(m_m), evap_3c)
    entry = _TF_EVAP_CACHE.get(key)
    if entry is not None:
        return entry
    T_nodes = np.linspace(_EVAP_T_MIN, _EVAP_T_MAX, _EVAP_N_TAB, dtype=np.float64)
    q_vals = np.asarray(
        evaporative_heat_flux(T_nodes, beta=beta, T_boil=t_b, L_vap=l_v, M=m_m),
        dtype=np.float64,
    )
    entry = wp.from_numpy(np.ascontiguousarray(q_vals), device=_DEV)
    _TF_EVAP_CACHE[key] = entry
    return entry


def two_fluid_thermal_step_fused(
    T3: np.ndarray,
    phi3: np.ndarray,
    fl3: np.ndarray,
    q_laser: np.ndarray,
    vof_substep_records: list[tuple[np.ndarray, list[np.ndarray]]],
    u_comps: tuple[np.ndarray, np.ndarray, np.ndarray],
    dx: float, dy: float, dz: float,
    dt: float, dt_vof: float, n_cond_sub: int,
    material, Cg: float, k_gas: float,
    enable_evaporation: bool = True,
    evap_factor: float = 0.82,
    bottom_temperature_K: float | None = None,
    T_ambient: float = 300.0,
    open_top: bool = False,
    use_warp: bool = True,
    evap_T_boil_K: float | None = None,
    evap_L_vap: float | None = None,
    evap_M_mol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Full GPU-resident Step 7 (init -> conduction -> evap -> consistent advection).

    Returns ``(T_new, fl_new, evap_power_W)`` with zero intermediate D2H/H2D
    transfers and zero CPU binary searches when Warp is available.
    """
    nx, ny, nz = T3.shape
    nc = nx * ny * nz
    cell_vol = dx * dy * dz
    Cg_f = float(Cg)
    k_gas_f = float(k_gas)

    if use_warp and WARP_AVAILABLE:
        buf = _get_tf_buffers(nx, ny, nz)
        H_grid_w, T_grid_w, k_T_w, k_w, T0, inv_dT, Hm_liq = _get_tf_mat_tables(material)

        wp.copy(buf["T_init"], wp.from_numpy(np.ascontiguousarray(T3, dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["phi"], wp.from_numpy(np.ascontiguousarray(phi3, dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["q"], wp.from_numpy(np.ascontiguousarray(q_laser, dtype=np.float64).ravel(), device="cpu"))

        # 1. Init E_a, k_cell, T on GPU
        k_clamp_val = _read_k_liquid_clamp()
        wp.launch(
            _tf_init_E_k_kernel, dim=nc,
            inputs=[buf["T_init"], buf["phi"], H_grid_w,
                    wp.float64(T0), wp.float64(inv_dT), int(material._H_grid.size),
                    k_T_w, k_w, int(material.k_nodes.size), wp.float64(k_clamp_val),
                    wp.float64(Cg_f), wp.float64(k_gas_f),
                    buf["E_a"], buf["k"], buf["T"], nc, 0],
            device=_DEV,
        )

        # 2. Fo-guarded explicit conduction + laser substeps on GPU
        dt_cond = float(dt) / int(n_cond_sub)
        has_bot = 1 if bottom_temperature_K is not None else 0
        bot_T = float(bottom_temperature_K) if bottom_temperature_K is not None else 0.0
        for _ in range(int(n_cond_sub)):
            wp.launch(
                _tf_conduction_substep_kernel, dim=nc,
                inputs=[buf["T"], buf["k"], buf["q"], buf["E_a"],
                        wp.float64(dt_cond),
                        wp.float64(1.0 / (dx * dx)),
                        wp.float64(1.0 / (dy * dy)),
                        wp.float64(1.0 / (dz * dz)),
                        int(has_bot), wp.float64(bot_T),
                        nx, ny, nz],
                device=_DEV,
            )
            wp.launch(
                _tf_E_to_T_kernel, dim=nc,
                inputs=[buf["E_a"], buf["phi"], H_grid_w, T_grid_w,
                        wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), 0],
                device=_DEV,
            )

        # 3. Evaporative cooling sink on GPU
        evap_power_W = 0.0
        if enable_evaporation and evap_factor > 0.0:
            wp.copy(buf["fl"], wp.from_numpy(np.ascontiguousarray(fl3, dtype=np.float64).ravel(), device="cpu"))
            q_evap_w = _get_evap_table_gpu(
                evap_factor, T_boil=evap_T_boil_K, L_vap=evap_L_vap, M=evap_M_mol
            )
            Hg_liq = Cg_f * max(float(material.T_liq) - T0, 0.0)
            use_evap_3d_csf = (os.environ.get("LPBF_EVAP_3D_CSF", "0").strip() == "1")
            if use_evap_3d_csf:
                cp_gas_eff = float(os.environ.get("LPBF_CP_GAS", "520.0"))
                rho_g_eff = Cg_f / max(cp_gas_eff, 1.0)
                rho_l_eff = float(material.rho_s)
                wp.launch(
                    _tf_evap_3d_csf_kernel, dim=nc,
                    inputs=[buf["T_init"], buf["T"], buf["E_a"], buf["phi"], buf["fl"],
                            q_evap_w, wp.float64(_EVAP_T_MIN), int(_EVAP_N_TAB),
                            wp.float64(Hm_liq), wp.float64(Hg_liq),
                            wp.float64(rho_l_eff), wp.float64(rho_g_eff),
                            wp.float64(dt), wp.float64(dx), wp.float64(dy), wp.float64(dz),
                            buf["dE"], nx, ny, nz],
                    device=_DEV,
                )
            else:
                wp.launch(
                    _tf_evap_column_kernel, dim=nx * ny,
                    inputs=[buf["T_init"], buf["T"], buf["E_a"], buf["phi"], buf["fl"],
                            q_evap_w, wp.float64(_EVAP_T_MIN), int(_EVAP_N_TAB),
                            wp.float64(Hm_liq), wp.float64(Hg_liq),
                            wp.float64(dt), wp.float64(dx), wp.float64(dy), wp.float64(dz),
                            buf["dE"], nx, ny, nz],
                    device=_DEV,
                )
            wp.launch(
                _tf_E_to_T_kernel, dim=nc,
                inputs=[buf["E_a"], buf["phi"], H_grid_w, T_grid_w,
                        wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), 0],
                device=_DEV,
            )
            wp.launch(_tf_sum_p1_kernel, dim=_TF_RED_THREADS,
                      inputs=[buf["dE"], buf["red"], nc, _TF_RED_THREADS], device=_DEV)
            wp.launch(_tf_sum_p2_kernel, dim=1,
                      inputs=[buf["red"], buf["sum"], _TF_RED_THREADS], device=_DEV)
            evap_power_W = float(buf["sum"].numpy()[0]) * cell_vol / float(dt)

        # 4. PLIC-flux-consistent 3D enthalpy advection on GPU
        if vof_substep_records:
            Hg_amb = Cg_f * max(float(T_ambient) - T0, 0.0)
            wp.copy(buf["ux"], wp.from_numpy(np.ascontiguousarray(u_comps[0], dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["uy"], wp.from_numpy(np.ascontiguousarray(u_comps[1], dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["uz"], wp.from_numpy(np.ascontiguousarray(u_comps[2], dtype=np.float64).ravel(), device="cpu"))

            E_cur_w = buf["E_a"]
            E_nxt_w = buf["E_b"]
            for phi_next, fluxes in vof_substep_records:
                wp.launch(
                    _tf_build_Hm_Hg_kernel, dim=nc,
                    inputs=[buf["T"], H_grid_w, wp.float64(T0), wp.float64(inv_dT),
                            int(material._H_grid.size), wp.float64(Cg_f),
                            buf["Hm"], buf["Hg"], nc, 0],
                    device=_DEV,
                )
                wp.copy(buf["fx"], wp.from_numpy(np.ascontiguousarray(fluxes[0], dtype=np.float64).ravel(), device="cpu"))
                wp.copy(buf["fy"], wp.from_numpy(np.ascontiguousarray(fluxes[1], dtype=np.float64).ravel(), device="cpu"))
                wp.copy(buf["fz"], wp.from_numpy(np.ascontiguousarray(fluxes[2], dtype=np.float64).ravel(), device="cpu"))
                wp.copy(buf["phi"], wp.from_numpy(np.ascontiguousarray(phi_next, dtype=np.float64).ravel(), device="cpu"))

                wp.launch(
                    _tf_advect_consistent_kernel, dim=nc,
                    inputs=[E_cur_w, buf["Hm"], buf["Hg"],
                            buf["ux"], buf["uy"], buf["uz"],
                            buf["fx"], buf["fy"], buf["fz"],
                            E_nxt_w,
                            wp.float64(dt_vof / dx),
                            wp.float64(dt_vof / dy),
                            wp.float64(dt_vof / dz),
                            wp.float64(Hg_amb),
                            1 if open_top else 0,
                            nx, ny, nz],
                    device=_DEV,
                )
                wp.launch(
                    _tf_E_to_T_kernel, dim=nc,
                    inputs=[E_nxt_w, buf["phi"], H_grid_w, T_grid_w,
                            wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), 0],
                    device=_DEV,
                )
                E_cur_w, E_nxt_w = E_nxt_w, E_cur_w

        T_new = buf["T"].numpy().reshape(T3.shape)
        fl_new = material.liquid_fraction(T_new)
        return T_new, fl_new, evap_power_W

    # Pure NumPy CPU fallback (exact parity with GPU fused pipeline)
    from .recoil import evaporative_heat_flux
    k_cell = phi3 * material.conductivity(T3) + (1.0 - phi3) * k_gas_f
    E3 = mixture_enthalpy_from_temp(T3, phi3, material, Cg_f)
    E_star, T_star = two_fluid_conduction_step(
        T3, E3, phi3, k_cell, q_laser, dx, dy, dz, dt, n_cond_sub,
        material, Cg_f, bottom_temperature_K=bottom_temperature_K, use_warp=False,
    )
    evap_power_W = 0.0
    if enable_evaporation and evap_factor > 0.0:
        T_eval = np.maximum(0.5 * (T3 + T_star), 300.0)
        q_evap_area = evaporative_heat_flux(
            T_eval, beta=evap_factor, T_boil=evap_T_boil_K, L_vap=evap_L_vap, M=evap_M_mol
        )
        # Central gradient matching _tf_evap_column_kernel
        gx = np.zeros_like(phi3)
        gy = np.zeros_like(phi3)
        gz = np.zeros_like(phi3)
        if nx > 1:
            gx[1:-1, :, :] = (phi3[2:, :, :] - phi3[:-2, :, :]) / (2.0 * dx)
            gx[0, :, :] = (phi3[1, :, :] - phi3[0, :, :]) / (2.0 * dx)
            gx[-1, :, :] = (phi3[-1, :, :] - phi3[-2, :, :]) / (2.0 * dx)
        if ny > 1:
            gy[:, 1:-1, :] = (phi3[:, 2:, :] - phi3[:, :-2, :]) / (2.0 * dy)
            gy[:, 0, :] = (phi3[:, 1, :] - phi3[:, 0, :]) / (2.0 * dy)
            gy[:, -1, :] = (phi3[:, -1, :] - phi3[:, -2, :]) / (2.0 * dy)
        if nz > 1:
            gz[:, :, 1:-1] = (phi3[:, :, 2:] - phi3[:, :, :-2]) / (2.0 * dz)
            gz[:, :, 0] = (phi3[:, :, 1] - phi3[:, :, 0]) / (2.0 * dz)
            gz[:, :, -1] = (phi3[:, :, -1] - phi3[:, :, -2]) / (2.0 * dz)
        grad_mag3 = np.sqrt(gx * gx + gy * gy + gz * gz)
        if os.environ.get("LPBF_EVAP_3D_CSF", "0").strip() == "1":
            cp_gas_eff = float(os.environ.get("LPBF_CP_GAS", "520.0"))
            rho_g_eff = Cg_f / max(cp_gas_eff, 1.0)
            rho_l_eff = float(material.rho_s)
            rho_c3 = rho_g_eff + (rho_l_eff - rho_g_eff) * phi3
            weight3 = (2.0 * rho_c3) / (rho_l_eff + rho_g_eff)
            mag3 = np.where(phi3 > 1.0e-6, grad_mag3 * weight3, 0.0)
        else:
            mag3 = grad_mag3 * phi3
            col = mag3.sum(axis=2) * dz
            scale = np.where(col > 1e-12, 1.0 / np.maximum(col, 1e-12), 1.0)
            mag3 = mag3 * scale[:, :, None]
        t_fl = np.clip((fl3 - 0.50) / 0.10, 0.0, 1.0)
        mag3 = mag3 * (t_fl * t_fl * (3.0 - 2.0 * t_fl))
        q_evap_vol = q_evap_area * mag3
        E_floor = mixture_enthalpy_from_temp(np.full(T3.shape, material.T_liq), phi3, material, Cg_f)
        avail_excess = np.maximum(0.0, E_star - E_floor)
        dE_evap = np.minimum(q_evap_vol * dt, avail_excess)
        E_after_evap = E_star - dE_evap
        evap_power_W = float(dE_evap.sum() * cell_vol / dt)
        T_after_evap = temp_from_mixture_enthalpy(E_after_evap, phi3, material, Cg_f)
    else:
        T_after_evap = T_star

    _, T_new = two_fluid_advect_enthalpy(
        T_after_evap, phi3, vof_substep_records, u_comps,
        dt_vof, dx, dy, dz, material, Cg_f,
        T_ambient=T_ambient, open_top=open_top, use_warp=False,
    )
    fl_new = material.liquid_fraction(T_new)
    return T_new, fl_new, evap_power_W


def two_fluid_thermal_step_device(
    T_w,
    phi_prev_w,
    fl_w,
    q_laser_vol_w,
    gpu_substep_records: list[tuple],
    u_comps_w: tuple,
    nx: int, ny: int, nz: int,
    dx: float, dy: float, dz: float,
    dt: float, dt_vof: float, n_cond_sub: int,
    material, Cg: float, k_gas: float,
    enable_evaporation: bool = True,
    evap_factor: float = 0.82,
    bottom_temperature_K: float | None = None,
    T_ambient: float = 300.0,
    open_top: bool = False,
    evap_T_boil_K: float | None = None,
    evap_L_vap: float | None = None,
    evap_M_mol: float | None = None,
    compute_evap_power: bool = True,
    void_ledger: dict | None = None,
    exit_start: int | None = None,
    void_mirror_y: bool = False,
    void_area=None,
) -> float:
    """Device-resident Step 7 updating T_w in place in VRAM with zero full-field H2D/D2H."""
    nc = int(nx * ny * nz)
    cell_vol = float(dx * dy * dz)
    Cg_f = float(Cg)
    k_gas_f = float(k_gas)
    buf = _get_tf_buffers(nx, ny, nz)
    H_grid_w, T_grid_w, k_T_w, k_w, T0, inv_dT, Hm_liq = _get_tf_mat_tables(material)

    if void_ledger is not None:
        if open_top or not gpu_substep_records:
            raise ValueError("Void heat balance requires closed faces and a VOF flux record")
        if "ledger" not in buf:
            buf["ledger"] = wp.zeros(10 * _TF_RED_THREADS, dtype=wp.float64, device=_DEV)
            buf["totals"] = wp.zeros(10, dtype=wp.float64, device=_DEV)
        # These host-upload scratch arrays are unused by the resident path.
        exchange, bottom = buf["q"], buf["fl"]
        exchange.zero_()
        bottom.zero_()
    wp.copy(buf["T_init"], T_w, count=nc)

    # 1. Init E_a, k_cell, T on GPU directly from VRAM T_init & phi_prev_w
    k_clamp_val = _read_k_liquid_clamp()
    wp.launch(
        _tf_init_E_k_kernel, dim=nc,
        inputs=[buf["T_init"], phi_prev_w, H_grid_w,
                wp.float64(T0), wp.float64(inv_dT), int(material._H_grid.size),
                k_T_w, k_w, int(material.k_nodes.size), wp.float64(k_clamp_val),
                wp.float64(Cg_f), wp.float64(k_gas_f),
                buf["E_a"], buf["k"], buf["T"], nc, int(void_ledger is not None)],
        device=_DEV,
    )

    # 2. Fo-guarded explicit conduction + laser substeps on GPU
    dt_cond = float(dt) / int(n_cond_sub)
    has_bot = 1 if bottom_temperature_K is not None else 0
    bot_T = float(bottom_temperature_K) if bottom_temperature_K is not None else 0.0
    inv_dx2 = wp.float64(1.0 / (dx * dx))
    inv_dy2 = wp.float64(1.0 / (dy * dy))
    inv_dz2 = wp.float64(1.0 / (dz * dz))
    use_void_iface_cond = (
        void_ledger is not None
        and os.environ.get("LPBF_VOID_INTERFACE_COND", "1").strip() != "0"
    )
    inv_h2_axes = (inv_dx2, inv_dy2, inv_dz2)
    for sub_i in range(int(n_cond_sub)):
        if void_ledger is not None and has_bot:
            wp.launch(_bottom_exchange, dim=nx * ny,
                      inputs=[buf["T"], buf["k"], bottom, wp.float64(bot_T),
                              wp.float64(2.0 * dt_cond / (dz * dz)), nz], device=_DEV)
        wp.launch(
            _tf_conduction_substep_kernel, dim=nc,
            inputs=[buf["T"], buf["k"], q_laser_vol_w, buf["E_a"],
                    wp.float64(dt_cond), inv_dx2, inv_dy2, inv_dz2,
                    int(has_bot), wp.float64(bot_T),
                    int(nx), int(ny), int(nz)],
            device=_DEV,
        )
        wp.launch(
            _tf_E_to_T_kernel, dim=nc,
            inputs=[buf["E_a"], phi_prev_w, H_grid_w, T_grid_w,
                    wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), int(void_ledger is not None)],
            device=_DEV,
        )
        if use_void_iface_cond:
            axes_order = (2, 1, 0) if (sub_i % 2 == 0) else (0, 1, 2)
            parities = (0, 1) if (sub_i % 2 == 0) else (1, 0)
            for ax in axes_order:
                dt_inv_h2 = wp.float64(dt_cond) * inv_h2_axes[ax]
                for par in parities:
                    wp.launch(
                        _void_interface_cond_pair_kernel, dim=nc,
                        inputs=[buf["E_a"], buf["T"], phi_prev_w, buf["k"],
                                H_grid_w, T_grid_w,
                                wp.float64(T0), wp.float64(inv_dT), int(material._H_grid.size),
                                k_T_w, k_w, int(material.k_nodes.size), wp.float64(k_clamp_val),
                                wp.float64(Cg_f), dt_inv_h2,
                                int(ax), int(par), int(nx), int(ny), int(nz)],
                        device=_DEV,
                    )

    # 3. Evaporative cooling sink on GPU
    evap_power_W = 0.0
    if enable_evaporation and evap_factor > 0.0:
        q_evap_w = _get_evap_table_gpu(
            evap_factor, T_boil=evap_T_boil_K, L_vap=evap_L_vap, M=evap_M_mol
        )
        Hg_liq = Cg_f * max(float(material.T_liq) - T0, 0.0)
        use_evap_3d_csf = (os.environ.get("LPBF_EVAP_3D_CSF", "0").strip() == "1")
        if void_ledger is not None and use_evap_3d_csf:
            area = void_area
            if area is None:  # standalone thermal calls, no resident geometry
                from .vof_warp import void_plic_planes, void_surface_density
                planes = void_plic_planes(phi_prev_w, nx, ny, nz, dx, dy, dz, void_mirror_y)
                area = void_surface_density(phi_prev_w, planes, buf["Hm"], nx, ny, nz, dx, dy, dz)
            eps_rad = float(os.environ.get("LPBF_RAD_EPS", "0.0").strip() or "0.0")
            h_conv = float(os.environ.get("LPBF_CONV_H", "0.0").strip() or "0.0")
            t_surr = float(os.environ.get("LPBF_T_SURR_K", "300.0").strip() or "300.0")
            wp.launch(_void_evap_implicit, dim=nc, inputs=[
                phi_prev_w, area, buf["T"], buf["E_a"], buf["dE"], q_evap_w,
                wp.float64(_EVAP_T_MIN), int(_EVAP_N_TAB), H_grid_w, int(material._H_grid.size),
                wp.float64(T0), wp.float64(inv_dT), wp.float64(Cg_f),
                wp.float64(material.T_liq), wp.float64(dt),
                wp.float64(eps_rad), wp.float64(h_conv), wp.float64(t_surr)], device=_DEV)
        elif use_evap_3d_csf:
            cp_gas_eff = float(os.environ.get("LPBF_CP_GAS", "520.0"))
            rho_g_eff = Cg_f / max(cp_gas_eff, 1.0)
            rho_l_eff = float(material.rho_s)
            wp.launch(
                _tf_evap_3d_csf_kernel, dim=nc,
                inputs=[buf["T_init"], buf["T"], buf["E_a"], phi_prev_w, fl_w,
                        q_evap_w, wp.float64(_EVAP_T_MIN), int(_EVAP_N_TAB),
                        wp.float64(Hm_liq), wp.float64(Hg_liq),
                        wp.float64(rho_l_eff), wp.float64(rho_g_eff),
                        wp.float64(dt), wp.float64(dx), wp.float64(dy), wp.float64(dz),
                        buf["dE"], int(nx), int(ny), int(nz)],
                device=_DEV,
            )
        else:
            wp.launch(
                _tf_evap_column_kernel, dim=nx * ny,
                inputs=[buf["T_init"], buf["T"], buf["E_a"], phi_prev_w, fl_w,
                        q_evap_w, wp.float64(_EVAP_T_MIN), int(_EVAP_N_TAB),
                        wp.float64(Hm_liq), wp.float64(Hg_liq),
                        wp.float64(dt), wp.float64(dx), wp.float64(dy), wp.float64(dz),
                        buf["dE"], int(nx), int(ny), int(nz)],
                device=_DEV,
            )
        wp.launch(
            _tf_E_to_T_kernel, dim=nc,
            inputs=[buf["E_a"], phi_prev_w, H_grid_w, T_grid_w,
                    wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), int(void_ledger is not None)],
            device=_DEV,
        )
        if compute_evap_power and void_ledger is None:
            wp.launch(_tf_sum_p1_kernel, dim=_TF_RED_THREADS,
                      inputs=[buf["dE"], buf["red"], nc, _TF_RED_THREADS], device=_DEV)
            wp.launch(_tf_sum_p2_kernel, dim=1,
                      inputs=[buf["red"], buf["sum"], _TF_RED_THREADS], device=_DEV)
            evap_power_W = float(buf["sum"].numpy()[0]) * cell_vol / float(dt)

    # 4. PLIC-flux-consistent 3D enthalpy advection reading GPU flux & velocity arrays directly
    if gpu_substep_records:
        Hg_amb = Cg_f * max(float(T_ambient) - T0, 0.0)
        ux_w, uy_w, uz_w = u_comps_w
        u_axes = (ux_w, uy_w, uz_w)
        dth_axes = (
            wp.float64(dt_vof / dx),
            wp.float64(dt_vof / dy),
            wp.float64(dt_vof / dz),
        )
        E_cur_w = buf["E_a"]
        E_nxt_w = buf["E_b"]
        phi_cur_w = buf["phi"]
        if "phi_tmp" not in buf:
            buf["phi_tmp"] = wp.zeros(nc, dtype=wp.float64, device=_DEV)
        phi_nxt_w = buf["phi_tmp"]
        wp.copy(phi_cur_w, phi_prev_w, count=nc)
        for rec in gpu_substep_records:
            if len(rec) >= 4 and void_ledger is not None:
                phi_next_w, f_axes, axis_order, c_ref_w = rec[0], rec[1], rec[2], rec[3]
                for ax in axis_order:
                    ax_i = int(ax)
                    wp.launch(
                        _tf_build_Hm_Hg_kernel, dim=nc,
                        inputs=[buf["T"], H_grid_w, wp.float64(T0), wp.float64(inv_dT),
                                int(material._H_grid.size), wp.float64(Cg_f),
                                buf["Hm"], buf["Hg"], nc, 1],
                        device=_DEV,
                    )
                    wp.launch(
                        _tf_advect_axis_wy_kernel, dim=nc,
                        inputs=[
                            E_cur_w, phi_cur_w, buf["Hm"], buf["Hg"],
                            u_axes[ax_i], f_axes[ax_i], c_ref_w,
                            E_nxt_w, phi_nxt_w, exchange,
                            dth_axes[ax_i], ax_i, int(nx), int(ny), int(nz),
                        ],
                        device=_DEV,
                    )
                    wp.launch(
                        _tf_E_to_T_kernel, dim=nc,
                        inputs=[E_nxt_w, phi_nxt_w, H_grid_w, T_grid_w,
                                wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), 1],
                        device=_DEV,
                    )
                    E_cur_w, E_nxt_w = E_nxt_w, E_cur_w
                    phi_cur_w, phi_nxt_w = phi_nxt_w, phi_cur_w
                # Sync phi_cur_w to authoritative VOF substep end state
                wp.copy(phi_cur_w, phi_next_w, count=nc)
            else:
                phi_next_w, (fx_w, fy_w, fz_w) = rec[0], rec[1]
                wp.launch(
                    _tf_build_Hm_Hg_kernel, dim=nc,
                    inputs=[buf["T"], H_grid_w, wp.float64(T0), wp.float64(inv_dT),
                            int(material._H_grid.size), wp.float64(Cg_f),
                            buf["Hm"], buf["Hg"], nc, int(void_ledger is not None)],
                    device=_DEV,
                )
                wp.launch(
                    _tf_advect_consistent_kernel, dim=nc,
                    inputs=[E_cur_w, buf["Hm"], buf["Hg"],
                            ux_w, uy_w, uz_w,
                            fx_w, fy_w, fz_w,
                            E_nxt_w,
                            wp.float64(dt_vof / dx),
                            wp.float64(dt_vof / dy),
                            wp.float64(dt_vof / dz),
                            wp.float64(Hg_amb),
                            1 if open_top else 0,
                            int(nx), int(ny), int(nz)],
                    device=_DEV,
                )
                if void_ledger is not None:
                    wp.launch(_void_heat_correction, dim=nc,
                              inputs=[E_nxt_w, buf["Hg"], ux_w, uy_w, uz_w, exchange,
                                      wp.float64(dt_vof / dx), wp.float64(dt_vof / dy),
                                      wp.float64(dt_vof / dz), ny, nz], device=_DEV)
                wp.launch(
                    _tf_E_to_T_kernel, dim=nc,
                    inputs=[E_nxt_w, phi_next_w, H_grid_w, T_grid_w,
                            wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), int(void_ledger is not None)],
                    device=_DEV,
                )
                E_cur_w, E_nxt_w = E_nxt_w, E_cur_w

    if void_ledger is not None:
        # Measure the final state from T, including inversion/clipping error.
        # The top sink is committed together with phi after this transport.
        wp.launch(_thermal_ledger, dim=_TF_RED_THREADS,
                  inputs=[phi_prev_w, gpu_substep_records[-1][0], buf["T_init"], buf["T"],
                          H_grid_w, q_laser_vol_w, bottom, exchange, buf["ledger"],
                          wp.float64(T0), wp.float64(inv_dT), wp.float64(Cg_f),
                          wp.float64(T_ambient), wp.float64(dt), int(material._H_grid.size),
                          nz, nz if exit_start is None else int(exit_start), nc, _TF_RED_THREADS],
                  device=_DEV)
        if enable_evaporation and evap_factor > 0.0:
            wp.launch(_tf_sum_p1_kernel, dim=_TF_RED_THREADS,
                      inputs=[buf["dE"], buf["red"], nc, _TF_RED_THREADS], device=_DEV)
        else:
            buf["red"].zero_()
        wp.copy(buf["ledger"], buf["red"], dest_offset=7 * _TF_RED_THREADS, count=_TF_RED_THREADS)
        wp.launch(_finish_ledger, dim=10, inputs=[buf["ledger"], buf["totals"], _TF_RED_THREADS], device=_DEV)
        amounts = buf["totals"].numpy() * cell_vol
        evap_power_W = float(amounts[7]) / dt
        if not np.isfinite(amounts).all() or not np.isfinite(evap_power_W):
            raise FloatingPointError("Non-finite thermal balance")
        e0, e1, laser, floor, gas, removed, volume = map(float, amounts[:7])
        evap = evap_power_W * dt
        residual = (e1 - e0) - (laser + floor + gas - removed - evap)
        void_ledger.update(heat_before_J=e0, heat_after_J=e1, laser_J=laser, bottom_J=floor,
                           gas_exchange_J=gas, exit_J=removed, evaporation_J=evap,
                           heat_residual_J=residual, exit_m3=volume,
                           above_table_J=float(amounts[8]), below_table_J=float(amounts[9]))
    wp.copy(T_w, buf["T"], count=nc)
    return evap_power_W


def two_fluid_conduction_step(
    T3: np.ndarray,
    E3: np.ndarray,
    phi3: np.ndarray,
    k_cell: np.ndarray,
    q_laser: np.ndarray,
    dx: float, dy: float, dz: float,
    dt: float, n_cond_sub: int,
    material, Cg: float,
    bottom_temperature_K: float | None = None,
    use_warp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fo-guarded explicit 3D conduction + laser source on mixture enthalpy E(phi, T)."""
    nx, ny, nz = T3.shape
    nc = nx * ny * nz
    dt_cond = float(dt) / int(n_cond_sub)
    Cg_f = float(Cg)

    if use_warp and WARP_AVAILABLE:
        buf = _get_tf_buffers(nx, ny, nz)
        H_grid_w, T_grid_w = _get_tf_tables(material._H_grid, material._T_grid)
        wp.copy(buf["T"], wp.from_numpy(np.ascontiguousarray(T3, dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["phi"], wp.from_numpy(np.ascontiguousarray(phi3, dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["k"], wp.from_numpy(np.ascontiguousarray(k_cell, dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["q"], wp.from_numpy(np.ascontiguousarray(q_laser, dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["E_a"], wp.from_numpy(np.ascontiguousarray(E3, dtype=np.float64).ravel(), device="cpu"))

        has_bot = 1 if bottom_temperature_K is not None else 0
        bot_T = float(bottom_temperature_K) if bottom_temperature_K is not None else 0.0
        for _ in range(int(n_cond_sub)):
            wp.launch(
                _tf_conduction_substep_kernel, dim=nc,
                inputs=[buf["T"], buf["k"], buf["q"], buf["E_a"],
                        wp.float64(dt_cond),
                        wp.float64(1.0 / (dx * dx)),
                        wp.float64(1.0 / (dy * dy)),
                        wp.float64(1.0 / (dz * dz)),
                        int(has_bot), wp.float64(bot_T),
                        nx, ny, nz],
                device=_DEV,
            )
            wp.launch(
                _tf_E_to_T_kernel, dim=nc,
                inputs=[buf["E_a"], buf["phi"], H_grid_w, T_grid_w,
                        wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), 0],
                device=_DEV,
            )
        return buf["E_a"].numpy().reshape(T3.shape), buf["T"].numpy().reshape(T3.shape)

    E_cur = np.array(E3, dtype=np.float64, copy=True)
    T_cur = np.array(T3, dtype=np.float64, copy=True)
    k3 = np.asarray(k_cell, dtype=np.float64)
    q3 = np.asarray(q_laser, dtype=np.float64).reshape(T3.shape)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    kx = 2.0 * k3[:-1, :, :] * k3[1:, :, :] / np.maximum(k3[:-1, :, :] + k3[1:, :, :], 1e-30)
    ky = 2.0 * k3[:, :-1, :] * k3[:, 1:, :] / np.maximum(k3[:, :-1, :] + k3[:, 1:, :], 1e-30)
    kz = 2.0 * k3[:, :, :-1] * k3[:, :, 1:] / np.maximum(k3[:, :, :-1] + k3[:, :, 1:], 1e-30)

    for _ in range(int(n_cond_sub)):
        q_cond = np.zeros_like(T_cur)
        fx = kx * (T_cur[1:, :, :] - T_cur[:-1, :, :]) * inv_dx2
        q_cond[:-1, :, :] += fx
        q_cond[1:, :, :] -= fx
        fy = ky * (T_cur[:, 1:, :] - T_cur[:, :-1, :]) * inv_dy2
        q_cond[:, :-1, :] += fy
        q_cond[:, 1:, :] -= fy
        fz = kz * (T_cur[:, :, 1:] - T_cur[:, :, :-1]) * inv_dz2
        q_cond[:, :, :-1] += fz
        q_cond[:, :, 1:] -= fz
        if bottom_temperature_K is not None:
            q_cond[:, :, 0] += 2.0 * k3[:, :, 0] * (float(bottom_temperature_K) - T_cur[:, :, 0]) * inv_dz2
        E_cur = E_cur + dt_cond * (q_cond + q3)
        T_cur = temp_from_mixture_enthalpy(E_cur, phi3, material, Cg_f)
    return E_cur, T_cur


def _advect_substep_numpy(
    E_in: np.ndarray,
    Hm_in: np.ndarray,
    Hg_in: np.ndarray,
    u_comps: tuple[np.ndarray, np.ndarray, np.ndarray],
    fluxes: list[np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray],
    dt_vof: float, dx: float, dy: float, dz: float,
    Hg_ambient: float, open_top: bool,
) -> np.ndarray:
    ux, uy, uz = u_comps
    fx, fy, fz = fluxes
    net = np.zeros_like(E_in, dtype=np.float64)

    if E_in.shape[0] > 1:
        cf = ux[1:-1, :, :] * (dt_vof / dx)
        fp = fx[1:-1, :, :]
        fg = cf - fp
        Hm_d = np.where(cf >= 0.0, Hm_in[:-1, :, :], Hm_in[1:, :, :])
        Hg_d = np.where(cf >= 0.0, Hg_in[:-1, :, :], Hg_in[1:, :, :])
        FE = fp * Hm_d + fg * Hg_d
        net[:-1, :, :] -= FE
        net[1:, :, :] += FE

    if E_in.shape[1] > 1:
        cf = uy[:, 1:-1, :] * (dt_vof / dy)
        fp = fy[:, 1:-1, :]
        fg = cf - fp
        Hm_d = np.where(cf >= 0.0, Hm_in[:, :-1, :], Hm_in[:, 1:, :])
        Hg_d = np.where(cf >= 0.0, Hg_in[:, :-1, :], Hg_in[:, 1:, :])
        FE = fp * Hm_d + fg * Hg_d
        net[:, :-1, :] -= FE
        net[:, 1:, :] += FE

    if E_in.shape[2] > 1:
        cf = uz[:, :, 1:-1] * (dt_vof / dz)
        fp = fz[:, :, 1:-1]
        fg = cf - fp
        Hm_d = np.where(cf >= 0.0, Hm_in[:, :, :-1], Hm_in[:, :, 1:])
        Hg_d = np.where(cf >= 0.0, Hg_in[:, :, :-1], Hg_in[:, :, 1:])
        FE = fp * Hm_d + fg * Hg_d
        net[:, :, :-1] -= FE
        net[:, :, 1:] += FE

    if open_top:
        cf_top = uz[:, :, -1] * (dt_vof / dz)
        fp_top = fz[:, :, -1]
        fg_top = cf_top - fp_top
        FE_top = np.where(
            cf_top >= 0.0,
            fp_top * Hm_in[:, :, -1] + fg_top * Hg_in[:, :, -1],
            fg_top * float(Hg_ambient),
        )
        net[:, :, -1] -= FE_top

    return E_in + net


def two_fluid_advect_enthalpy(
    T_init: np.ndarray,
    phi_init: np.ndarray,
    vof_substep_records: list[tuple[np.ndarray, list[np.ndarray]]],
    u_comps: tuple[np.ndarray, np.ndarray, np.ndarray],
    dt_vof: float, dx: float, dy: float, dz: float,
    material, Cg: float,
    T_ambient: float = 300.0,
    open_top: bool = False,
    use_warp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Advect two-fluid mixture enthalpy E(phi, T) consistently with PLIC VOF fluxes."""
    nx, ny, nz = T_init.shape
    nc = nx * ny * nz
    Cg_f = float(Cg)
    T0 = float(material._T_grid[0])
    Hg_amb = Cg_f * max(float(T_ambient) - T0, 0.0)

    T_cur = np.asarray(T_init, dtype=np.float64)
    phi_cur = np.clip(np.asarray(phi_init, dtype=np.float64), 0.0, 1.0)
    E_cur = mixture_enthalpy_from_temp(T_cur, phi_cur, material, Cg_f)

    if not vof_substep_records:
        return E_cur, T_cur

    if use_warp and WARP_AVAILABLE:
        buf = _get_tf_buffers(nx, ny, nz)
        H_grid_w, T_grid_w = _get_tf_tables(material._H_grid, material._T_grid)
        wp.copy(buf["ux"], wp.from_numpy(np.ascontiguousarray(u_comps[0], dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["uy"], wp.from_numpy(np.ascontiguousarray(u_comps[1], dtype=np.float64).ravel(), device="cpu"))
        wp.copy(buf["uz"], wp.from_numpy(np.ascontiguousarray(u_comps[2], dtype=np.float64).ravel(), device="cpu"))

        for phi_next, fluxes in vof_substep_records:
            Hm_cur = material.enthalpy_from_temperature(T_cur)
            Hg_cur = Cg_f * np.maximum(T_cur - T0, 0.0)
            wp.copy(buf["E_a"], wp.from_numpy(np.ascontiguousarray(E_cur, dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["Hm"], wp.from_numpy(np.ascontiguousarray(Hm_cur, dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["Hg"], wp.from_numpy(np.ascontiguousarray(Hg_cur, dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["fx"], wp.from_numpy(np.ascontiguousarray(fluxes[0], dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["fy"], wp.from_numpy(np.ascontiguousarray(fluxes[1], dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["fz"], wp.from_numpy(np.ascontiguousarray(fluxes[2], dtype=np.float64).ravel(), device="cpu"))
            wp.copy(buf["phi"], wp.from_numpy(np.ascontiguousarray(phi_next, dtype=np.float64).ravel(), device="cpu"))

            wp.launch(
                _tf_advect_consistent_kernel, dim=nc,
                inputs=[buf["E_a"], buf["Hm"], buf["Hg"],
                        buf["ux"], buf["uy"], buf["uz"],
                        buf["fx"], buf["fy"], buf["fz"],
                        buf["E_b"],
                        wp.float64(dt_vof / dx),
                        wp.float64(dt_vof / dy),
                        wp.float64(dt_vof / dz),
                        wp.float64(Hg_amb),
                        1 if open_top else 0,
                        nx, ny, nz],
                device=_DEV,
            )
            wp.launch(
                _tf_E_to_T_kernel, dim=nc,
                inputs=[buf["E_b"], buf["phi"], H_grid_w, T_grid_w,
                        wp.float64(Cg_f), buf["T"], nc, int(material._H_grid.size), 0],
                device=_DEV,
            )
            E_cur = buf["E_b"].numpy().reshape(T_init.shape)
            T_cur = buf["T"].numpy().reshape(T_init.shape)
            phi_cur = phi_next
        return E_cur, T_cur

    for phi_next, fluxes in vof_substep_records:
        Hm_cur = material.enthalpy_from_temperature(T_cur)
        Hg_cur = Cg_f * np.maximum(T_cur - T0, 0.0)
        E_cur = _advect_substep_numpy(
            E_cur, Hm_cur, Hg_cur, u_comps, fluxes,
            dt_vof, dx, dy, dz, Hg_amb, open_top,
        )
        T_cur = temp_from_mixture_enthalpy(E_cur, phi_next, material, Cg_f)
        phi_cur = phi_next
    return E_cur, T_cur
