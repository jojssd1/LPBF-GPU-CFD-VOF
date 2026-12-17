# -*- coding: utf-8 -*-
"""Warp FP64 GPU kernels for 3D thermal conduction substepping & upwind enthalpy advection.

Mirrors the thermal step in ``coupled_step.py`` (harmonic-mean face conductivity,
Fo-guarded explicit substepping with in-device enthalpy->temperature table lookup,
optional bottom Dirichlet BC, and conservative donor-cell upwind enthalpy advection)
without assembling any SciPy sparse Laplacian matrix on CPU.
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
    @wp.func
    def _harmonic_k(ka: wp.float64, kb: wp.float64) -> wp.float64:
        return wp.float64(2.0) * ka * kb / wp.max(ka + kb, wp.float64(1e-30))

    @wp.kernel
    def _thermal_conduction_substep_kernel(
        T_sub: wp.array(dtype=wp.float64),
        k_cell: wp.array(dtype=wp.float64),
        q_laser: wp.array(dtype=wp.float64),
        H_star: wp.array(dtype=wp.float64),
        dt_cond: wp.float64,
        inv_dx2: wp.float64,
        inv_dy2: wp.float64,
        inv_dz2: wp.float64,
        has_bottom_T: int,
        bottom_T: wp.float64,
        nx: int, ny: int, nz: int,
    ):
        """One explicit conservative 7-point conduction + laser step (zero sparse matrix)."""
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
            q_cond += _harmonic_k(kc, k_cell[idx - sx]) * (T_sub[idx - sx] - Tc) * inv_dx2
        if i < nx - 1:
            q_cond += _harmonic_k(kc, k_cell[idx + sx]) * (T_sub[idx + sx] - Tc) * inv_dx2
        if j > 0:
            q_cond += _harmonic_k(kc, k_cell[idx - nz]) * (T_sub[idx - nz] - Tc) * inv_dy2
        if j < ny - 1:
            q_cond += _harmonic_k(kc, k_cell[idx + nz]) * (T_sub[idx + nz] - Tc) * inv_dy2
        if k > 0:
            q_cond += _harmonic_k(kc, k_cell[idx - 1]) * (T_sub[idx - 1] - Tc) * inv_dz2
        if k < nz - 1:
            q_cond += _harmonic_k(kc, k_cell[idx + 1]) * (T_sub[idx + 1] - Tc) * inv_dz2

        if has_bottom_T == 1 and k == 0:
            q_cond += wp.float64(2.0) * kc * (bottom_T - Tc) * inv_dz2

        H_star[idx] = H_star[idx] + dt_cond * (q_cond + q_laser[idx])

    @wp.kernel
    def _enthalpy_to_temp_kernel(
        H_arr: wp.array(dtype=wp.float64),
        H_grid: wp.array(dtype=wp.float64),
        T_grid: wp.array(dtype=wp.float64),
        T_out: wp.array(dtype=wp.float64),
        n_cells: int,
        n_grid: int,
    ):
        """Exact piecewise-linear monotone lookup matching np.interp(H, H_grid, T_grid)."""
        idx = wp.tid()
        if idx >= n_cells:
            return
        h = H_arr[idx]
        if h <= H_grid[0]:
            T_out[idx] = T_grid[0]
            return
        last = n_grid - 1
        if h >= H_grid[last]:
            T_out[idx] = T_grid[last]
            return
        lo = int(0)
        hi = last
        # 12 iterations covers tables up to 4096 entries (TC4 table is 2049)
        for _ in range(12):
            mid = (lo + hi) / 2
            if H_grid[mid] <= h:
                lo = mid
            else:
                hi = mid
        if hi <= lo:
            T_out[idx] = T_grid[lo]
            return
        h0 = H_grid[lo]
        h1 = H_grid[hi]
        frac = wp.float64(0.0)
        if h1 > h0:
            frac = (h - h0) / (h1 - h0)
        T_out[idx] = T_grid[lo] + frac * (T_grid[hi] - T_grid[lo])

    @wp.kernel
    def _advect_upwind_3d_kernel(
        a_in: wp.array(dtype=wp.float64),
        ux: wp.array(dtype=wp.float64),
        uy: wp.array(dtype=wp.float64),
        uz: wp.array(dtype=wp.float64),
        a_out: wp.array(dtype=wp.float64),
        dt: wp.float64,
        inv_dx: wp.float64,
        inv_dy: wp.float64,
        inv_dz: wp.float64,
        nx: int, ny: int, nz: int,
    ):
        """Conservative 3D donor-cell upwind advection (matches operators.advect_upwind)."""
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz

        ac = a_in[idx]
        sx = ny * nz
        net = wp.float64(0.0)

        # x-minus face (between i-1 and i): interior only
        if i > 0:
            f = ux[(i * ny + j) * nz + k]
            if f > wp.float64(0.0):
                net += (f * a_in[idx - sx]) * inv_dx
            else:
                net += (f * ac) * inv_dx
        # x-plus face (between i and i+1): interior only
        if i < nx - 1:
            f = ux[((i + 1) * ny + j) * nz + k]
            if f > wp.float64(0.0):
                net -= (f * ac) * inv_dx
            else:
                net -= (f * a_in[idx + sx]) * inv_dx

        # y-minus face
        if j > 0:
            f = uy[(i * (ny + 1) + j) * nz + k]
            if f > wp.float64(0.0):
                net += (f * a_in[idx - nz]) * inv_dy
            else:
                net += (f * ac) * inv_dy
        # y-plus face
        if j < ny - 1:
            f = uy[(i * (ny + 1) + (j + 1)) * nz + k]
            if f > wp.float64(0.0):
                net -= (f * ac) * inv_dy
            else:
                net -= (f * a_in[idx + nz]) * inv_dy

        # z-minus face
        if k > 0:
            f = uz[(i * ny + j) * (nz + 1) + k]
            if f > wp.float64(0.0):
                net += (f * a_in[idx - 1]) * inv_dz
            else:
                net += (f * ac) * inv_dz
        # z-plus face
        if k < nz - 1:
            f = uz[(i * ny + j) * (nz + 1) + (k + 1)]
            if f > wp.float64(0.0):
                net -= (f * ac) * inv_dz
            else:
                net -= (f * a_in[idx + 1]) * inv_dz

        a_out[idx] = ac + dt * net


_THERM_BUF_CACHE: dict = {}
_TABLE_CACHE: dict = {}


def _get_therm_buffers(nx: int, ny: int, nz: int):
    key = (nx, ny, nz)
    buf = _THERM_BUF_CACHE.get(key)
    if buf is not None:
        return buf
    nc = nx * ny * nz
    buf = {
        "T": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "k": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "q": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "H_a": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "H_b": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "ux": wp.zeros((nx + 1) * ny * nz, dtype=wp.float64, device=_DEV),
        "uy": wp.zeros(nx * (ny + 1) * nz, dtype=wp.float64, device=_DEV),
        "uz": wp.zeros(nx * ny * (nz + 1), dtype=wp.float64, device=_DEV),
    }
    _THERM_BUF_CACHE[key] = buf
    return buf


def _get_table_buffers(H_grid: np.ndarray, T_grid: np.ndarray):
    key = (id(H_grid), id(T_grid), H_grid.size)
    entry = _TABLE_CACHE.get(key)
    if entry is not None:
        return entry
    entry = (
        wp.from_numpy(np.ascontiguousarray(H_grid, dtype=np.float64), device=_DEV),
        wp.from_numpy(np.ascontiguousarray(T_grid, dtype=np.float64), device=_DEV),
    )
    _TABLE_CACHE[key] = entry
    return entry


def thermal_conduction_warp(T3: np.ndarray, H3: np.ndarray, k_cell: np.ndarray,
                            q_laser: np.ndarray, dx: float, dy: float, dz: float,
                            dt: float, n_cond_sub: int,
                            H_grid: np.ndarray, T_grid: np.ndarray,
                            bottom_temperature_K: float | None = None) -> np.ndarray:
    """GPU-resident Fo-guarded explicit 3D heat conduction + laser source."""
    if not WARP_AVAILABLE:
        raise RuntimeError("Warp is not available")
    nx, ny, nz = T3.shape
    nc = nx * ny * nz
    buf = _get_therm_buffers(nx, ny, nz)
    H_grid_w, T_grid_w = _get_table_buffers(H_grid, T_grid)

    wp.copy(buf["T"], wp.from_numpy(np.ascontiguousarray(T3, dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["H_a"], wp.from_numpy(np.ascontiguousarray(H3, dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["k"], wp.from_numpy(np.ascontiguousarray(k_cell, dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["q"], wp.from_numpy(np.ascontiguousarray(q_laser, dtype=np.float64).ravel(), device="cpu"))

    dt_cond = float(dt) / int(n_cond_sub)
    has_bot = 1 if bottom_temperature_K is not None else 0
    bot_T = float(bottom_temperature_K) if bottom_temperature_K is not None else 0.0

    for _ in range(int(n_cond_sub)):
        wp.launch(_thermal_conduction_substep_kernel, dim=nc,
                  inputs=[buf["T"], buf["k"], buf["q"], buf["H_a"],
                          wp.float64(dt_cond),
                          wp.float64(1.0 / (dx * dx)),
                          wp.float64(1.0 / (dy * dy)),
                          wp.float64(1.0 / (dz * dz)),
                          int(has_bot), wp.float64(bot_T),
                          nx, ny, nz],
                  device=_DEV)
        if n_cond_sub > 1:
            wp.launch(_enthalpy_to_temp_kernel, dim=nc,
                      inputs=[buf["H_a"], H_grid_w, T_grid_w, buf["T"],
                              nc, int(H_grid.size)],
                      device=_DEV)

    return buf["H_a"].numpy()


def advect_upwind_warp(H_flat: np.ndarray, u_comps: tuple[np.ndarray, np.ndarray, np.ndarray],
                       shape: tuple[int, int, int], dx: float, dy: float, dz: float,
                       dt: float, n_th_sub: int) -> np.ndarray:
    """GPU-resident conservative donor-cell upwind advection for n_th_sub substeps."""
    if not WARP_AVAILABLE:
        raise RuntimeError("Warp is not available")
    nx, ny, nz = shape
    nc = nx * ny * nz
    buf = _get_therm_buffers(nx, ny, nz)

    wp.copy(buf["H_a"], wp.from_numpy(np.ascontiguousarray(H_flat, dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["ux"], wp.from_numpy(np.ascontiguousarray(u_comps[0], dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["uy"], wp.from_numpy(np.ascontiguousarray(u_comps[1], dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["uz"], wp.from_numpy(np.ascontiguousarray(u_comps[2], dtype=np.float64).ravel(), device="cpu"))

    sub_dt = float(dt) / int(n_th_sub)
    src = buf["H_a"]
    dst = buf["H_b"]
    for _ in range(int(n_th_sub)):
        wp.launch(_advect_upwind_3d_kernel, dim=nc,
                  inputs=[src, buf["ux"], buf["uy"], buf["uz"], dst,
                          wp.float64(sub_dt),
                          wp.float64(1.0 / dx), wp.float64(1.0 / dy), wp.float64(1.0 / dz),
                          nx, ny, nz],
                  device=_DEV)
        src, dst = dst, src
    return src.numpy()
