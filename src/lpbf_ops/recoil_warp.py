# -*- coding: utf-8 -*-
"""Warp FP64 GPU kernels for literature-standard CSF recoil force (recoil_csf_lit_flat).

Exact FP64 parity (< 1e-11 rel err) with CPU ``recoil.recoil_csf_lit_flat``:
  - 1 K GPU-cached recoil_pressure(T) table (automatically mirrors LPBF_EVAP_MODEL
    and LPBF_RECOIL_NET settings by sampling recoil.recoil_pressure once per key)
  - Smoothstep liquid-fraction gating on fl3 in [0.50, 0.60]
  - 6-neighbor isolated floating spatter droplet guard (LPBF_SPATTER_GUARD != "0")
  - Separable x/y [0.25, 0.5, 0.25] smoothing passes (LPBF_CSF_RECOIL_SMOOTH)
  - Exact MAC-face OpenFOAM/IJHMT density weighting 2*rho_f/(rho_l + rho_g)
"""

from __future__ import annotations

import os
import numpy as np

from .recoil import ANISIMOV, recoil_csf_lit_flat, recoil_pressure

try:
    import warp as wp
    wp.init()
    WARP_AVAILABLE = True
    _DEV = "cuda" if wp.is_cuda_available() else "cpu"
except Exception:  # pragma: no cover
    wp = None
    WARP_AVAILABLE = False
    _DEV = "cpu"


_T_MIN_TAB = 293.0
_T_MAX_TAB = 8000.0
_N_TAB = int(_T_MAX_TAB - _T_MIN_TAB) + 1  # 1 K spacing

_PREC_TABLE_CACHE: dict = {}
_REC_BUF_CACHE: dict = {}
_REC_MESH_CACHE: dict = {}


if WARP_AVAILABLE:
    @wp.func
    def _lookup_1k(T: wp.float64, tab: wp.array(dtype=wp.float64),
                   t_min: wp.float64, n_tab: int) -> wp.float64:
        if T <= t_min:
            return tab[0]
        x = T - t_min
        last = n_tab - 1
        if x >= wp.float64(last):
            return tab[last]
        i0 = int(x)
        if i0 >= last:
            return tab[last]
        t = x - wp.float64(i0)
        if i0 >= 1 and i0 <= last - 2:
            tm1 = t - wp.float64(1.0)
            tm2 = t - wp.float64(2.0)
            tp1 = t + wp.float64(1.0)
            w_m1 = -t * tm1 * tm2 / wp.float64(6.0)
            w_0 = tp1 * tm1 * tm2 * wp.float64(0.5)
            w_1 = -tp1 * t * tm2 * wp.float64(0.5)
            w_2 = tp1 * t * tm1 / wp.float64(6.0)
            return wp.max(wp.float64(0.0), w_m1 * tab[i0 - 1] + w_0 * tab[i0] + w_1 * tab[i0 + 1] + w_2 * tab[i0 + 2])
        return wp.max(wp.float64(0.0), tab[i0] + t * (tab[i0 + 1] - tab[i0]))

    @wp.kernel
    def _recoil_pcell_kernel(
        T_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        p_tab: wp.array(dtype=wp.float64),
        p_out: wp.array(dtype=wp.float64),
        t_min: wp.float64,
        n_tab: int,
        do_spatter: int,
        min_vol27: wp.float64,
        mirror_y: int,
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

        fl = fl_arr[idx]
        t_fl = wp.clamp((fl - wp.float64(0.5)) / (wp.float64(1.0) / wp.float64(10.0)), wp.float64(0.0), wp.float64(1.0))
        gate = t_fl * t_fl * (wp.float64(3.0) - wp.float64(2.0) * t_fl)
        if gate <= wp.float64(0.0):
            p_out[idx] = wp.float64(0.0)
            return

        if do_spatter == 1:
            if min_vol27 > wp.float64(0.0):
                vol27 = wp.float64(0.0)
                for di in range(-1, 2):
                    ii = i + di
                    if ii >= 0 and ii < nx:
                        for dj in range(-1, 2):
                            jj = j + dj
                            if jj == -1 and mirror_y == 1:
                                jj = 0
                            if jj >= 0 and jj < ny:
                                for dk in range(-1, 2):
                                    kk = k + dk
                                    if kk >= 0 and kk < nz:
                                        vol27 += phi_arr[(ii * ny + jj) * nz + kk]
                if vol27 < min_vol27:
                    p_out[idx] = wp.float64(0.0)
                    return
            else:
                nbr = wp.float64(0.0)
                if i > 0:
                    nbr += phi_arr[idx - sx]
                if i < nx - 1:
                    nbr += phi_arr[idx + sx]
                if j > 0:
                    nbr += phi_arr[idx - nz]
                elif mirror_y == 1:
                    nbr += phi_arr[idx]
                if j < ny - 1:
                    nbr += phi_arr[idx + nz]
                if k > 0:
                    nbr += phi_arr[idx - 1]
                if k < nz - 1:
                    nbr += phi_arr[idx + 1]
                if nbr < wp.float64(0.5):
                    p_out[idx] = wp.float64(0.0)
                    return

        p_val = _lookup_1k(T_arr[idx], p_tab, t_min, n_tab)
        p_out[idx] = p_val * gate

    @wp.kernel
    def _recoil_smooth_x_kernel(
        p_in: wp.array(dtype=wp.float64),
        p_out: wp.array(dtype=wp.float64),
        nx: int, ny: int, nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        sx = ny * nz
        if i > 0 and i < nx - 1:
            p_out[idx] = (wp.float64(0.5) * p_in[idx]
                          + wp.float64(0.25) * (p_in[idx + sx] + p_in[idx - sx]))
        else:
            p_out[idx] = p_in[idx]

    @wp.kernel
    def _recoil_smooth_y_kernel(
        p_in: wp.array(dtype=wp.float64),
        p_out: wp.array(dtype=wp.float64),
        mirror_y: int,
        nx: int, ny: int, nz: int,
    ):
        idx = wp.tid()
        if idx >= nx * ny * nz:
            return
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        if j > 0 and j < ny - 1:
            p_out[idx] = (wp.float64(0.5) * p_in[idx]
                          + wp.float64(0.25) * (p_in[idx + nz] + p_in[idx - nz]))
        elif mirror_y == 1 and j == 0 and ny >= 2:
            p_out[idx] = wp.float64(0.75) * p_in[idx] + wp.float64(0.25) * p_in[idx + nz]
        else:
            p_out[idx] = p_in[idx]

    @wp.kernel
    def _recoil_face_force_kernel(
        p_cell: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        il_arr: wp.array(dtype=wp.int32),
        ir_arr: wp.array(dtype=wp.int32),
        dist_arr: wp.array(dtype=wp.float64),
        f_out: wp.array(dtype=wp.float64),
        rho_l: wp.float64,
        rho_g: wp.float64,
        use_iface_w: int,
        n_faces: int,
    ):
        fid = wp.tid()
        if fid >= n_faces:
            return
        il = il_arr[fid]
        ir = ir_arr[fid]
        pl = phi_arr[il]
        pr = phi_arr[ir]
        phi_f = wp.float64(0.5) * (pl + pr)
        if phi_f <= wp.float64(1.0) / wp.float64(10000.0):
            f_out[fid] = wp.float64(0.0)
            return
        dphi = pr - pl
        rho_f = rho_g + (rho_l - rho_g) * phi_f
        eps_w = wp.float64(1.0) / wp.float64(1000000000000.0)
        p_f = (p_cell[il] * pl + p_cell[ir] * pr) / wp.max(pl + pr, eps_w)
        if use_iface_w == 1:
            phi_lo = wp.float64(1.0) / wp.float64(20.0)
            phi_span = wp.float64(1.0) / wp.float64(10.0)
            wl = wp.clamp((pl - phi_lo) / phi_span, wp.float64(0.0), wp.float64(1.0)) * wp.max(wp.float64(1.0) - pl, wp.float64(0.0))
            wr = wp.clamp((pr - phi_lo) / phi_span, wp.float64(0.0), wp.float64(1.0)) * wp.max(wp.float64(1.0) - pr, wp.float64(0.0))
            wsum = wl + wr
            if wsum > eps_w:
                p_f = (p_cell[il] * wl + p_cell[ir] * wr) / wsum
        scale = (wp.float64(2.0) * rho_f) / (rho_l + rho_g)
        f_out[fid] = p_f * (dphi / dist_arr[fid]) * scale

    @wp.kernel
    def _recoil_gfm_or_damp_kernel(
        T_arr: wp.array(dtype=wp.float64),
        phi_arr: wp.array(dtype=wp.float64),
        fl_arr: wp.array(dtype=wp.float64),
        p_tab: wp.array(dtype=wp.float64),
        p_out: wp.array(dtype=wp.float64),
        t_min: wp.float64,
        n_tab: int,
        mode: int,
        void_thr: wp.float64,
        n_cells: int,
    ):
        """mode=0: IBF GFM p_rec; mode=1: CSF keyhole damping p_rec*(fl>0.5)."""
        idx = wp.tid()
        if idx >= n_cells:
            return
        fl = fl_arr[idx]
        if mode == 1:
            if fl > wp.float64(0.5):
                p_out[idx] = _lookup_1k(T_arr[idx], p_tab, t_min, n_tab)
            else:
                p_out[idx] = wp.float64(0.0)
            return
        t_rec = wp.clamp((fl - wp.float64(0.50)) / wp.float64(0.10), wp.float64(0.0), wp.float64(1.0))
        phi_g = wp.clamp((phi_arr[idx] - wp.float64(0.02)) / wp.float64(0.13), wp.float64(0.0), wp.float64(1.0))
        g_rec = t_rec * t_rec * (wp.float64(3.0) - wp.float64(2.0) * t_rec)
        g_phi = phi_g * phi_g * (wp.float64(3.0) - wp.float64(2.0) * phi_g)
        if mode == 2:
            g_phi = wp.float64(0.)
            if phi_arr[idx] >= void_thr:
                g_phi = wp.float64(1.)
        p_out[idx] = _lookup_1k(T_arr[idx], p_tab, t_min, n_tab) * g_rec * g_phi


def _get_prec_table_gpu(factor: float, recoil_kw: dict):
    evap_mode = os.environ.get("LPBF_EVAP_MODEL", "").strip().lower()
    recoil_net = os.environ.get("LPBF_RECOIL_NET", "0").strip()
    env_single = (
        os.environ.get("LPBF_T_BOIL_K", "").strip(),
        os.environ.get("LPBF_L_VAP_J_KG", "").strip(),
        os.environ.get("LPBF_M_MOL_KG", "").strip(),
        os.environ.get("LPBF_EVAP_CARD", "").strip(),
        os.environ.get("LPBF_EVAP_BRANCH", "").strip(),
        os.environ.get("LPBF_EVAP_GAMMA_AL", "").strip(),
    )
    kw_key = tuple(sorted((k, float(v) if isinstance(v, (int, float)) else str(v))
                          for k, v in recoil_kw.items()))
    key = (evap_mode, recoil_net, float(factor), env_single, kw_key)
    entry = _PREC_TABLE_CACHE.get(key)
    if entry is not None:
        return entry
    T_nodes = np.linspace(_T_MIN_TAB, _T_MAX_TAB, _N_TAB, dtype=np.float64)
    p_vals = np.asarray(recoil_pressure(T_nodes, factor=factor, **recoil_kw), dtype=np.float64)
    entry = wp.from_numpy(np.ascontiguousarray(p_vals), device=_DEV)
    _PREC_TABLE_CACHE[key] = entry
    return entry


def _get_rec_buffers(nx: int, ny: int, nz: int, n_faces: int):
    key = (nx, ny, nz, n_faces)
    buf = _REC_BUF_CACHE.get(key)
    if buf is not None:
        return buf
    nc = nx * ny * nz
    buf = {
        "T": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "phi": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "fl": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "p_a": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "p_b": wp.zeros(nc, dtype=wp.float64, device=_DEV),
        "f_out": wp.zeros(n_faces, dtype=wp.float64, device=_DEV),
    }
    _REC_BUF_CACHE[key] = buf
    return buf


def _get_rec_mesh_gpu(mesh):
    key = (id(mesh), int(mesh.left.size))
    mc = _REC_MESH_CACHE.get(key)
    if mc is not None:
        return mc
    mc = {
        "il": wp.from_numpy(np.ascontiguousarray(mesh.left, dtype=np.int32), device=_DEV),
        "ir": wp.from_numpy(np.ascontiguousarray(mesh.right, dtype=np.int32), device=_DEV),
        "dist": wp.from_numpy(np.ascontiguousarray(mesh.dist, dtype=np.float64), device=_DEV),
    }
    _REC_MESH_CACHE[key] = mc
    return mc


def recoil_csf_lit_flat_warp(
    mesh,
    T3: np.ndarray,
    phi3: np.ndarray,
    fl3: np.ndarray,
    rho_l: float,
    rho_g: float,
    factor: float = ANISIMOV,
    smooth_p: int = 1,
    spatter_guard: bool = True,
    mirror_y: bool = False,
    **recoil_kw,
) -> tuple[np.ndarray, float]:
    """GPU Warp implementation of ``recoil.recoil_csf_lit_flat`` (exact FP64 parity)."""
    if not WARP_AVAILABLE:
        return recoil_csf_lit_flat(
            mesh, T3, phi3, fl3, rho_l, rho_g,
            factor=factor, smooth_p=smooth_p, spatter_guard=spatter_guard,
            mirror_y=mirror_y, **recoil_kw,
        )

    nx, ny, nz = T3.shape
    nc = nx * ny * nz
    n_faces = int(mesh.left.size)
    buf = _get_rec_buffers(nx, ny, nz, n_faces)
    mc = _get_rec_mesh_gpu(mesh)
    p_tab = _get_prec_table_gpu(factor, recoil_kw)

    wp.copy(buf["T"], wp.from_numpy(np.ascontiguousarray(T3, dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["phi"], wp.from_numpy(np.ascontiguousarray(phi3, dtype=np.float64).ravel(), device="cpu"))
    wp.copy(buf["fl"], wp.from_numpy(np.ascontiguousarray(fl3, dtype=np.float64).ravel(), device="cpu"))

    do_spatter = 1 if (spatter_guard and os.environ.get("LPBF_SPATTER_GUARD", "1").strip() != "0") else 0
    min_vol27 = float(os.environ.get("LPBF_SPATTER_GUARD_MIN_VOL", "0.0").strip() or "0.0")
    my_int = 1 if mirror_y else 0
    wp.launch(
        _recoil_pcell_kernel, dim=nc,
        inputs=[buf["T"], buf["phi"], buf["fl"], p_tab, buf["p_a"],
                wp.float64(_T_MIN_TAB), int(_N_TAB), int(do_spatter),
                wp.float64(min_vol27), int(my_int), int(nx), int(ny), int(nz)],
        device=_DEV,
    )

    n_sm = int(os.environ.get("LPBF_CSF_RECOIL_SMOOTH", str(smooth_p)))
    p_cur = buf["p_a"]
    p_tmp = buf["p_b"]
    for _ in range(max(0, n_sm)):
        wp.launch(_recoil_smooth_x_kernel, dim=nc,
                  inputs=[p_cur, p_tmp, int(nx), int(ny), int(nz)], device=_DEV)
        wp.launch(_recoil_smooth_y_kernel, dim=nc,
                  inputs=[p_tmp, p_cur, int(my_int), int(nx), int(ny), int(nz)], device=_DEV)

    use_iface_w = 1 if os.environ.get("LPBF_RECOIL_IFACE_WEIGHT", "1").strip() != "0" else 0
    wp.launch(
        _recoil_face_force_kernel, dim=n_faces,
        inputs=[p_cur, buf["phi"], mc["il"], mc["ir"], mc["dist"], buf["f_out"],
                wp.float64(rho_l), wp.float64(rho_g), int(use_iface_w), int(n_faces)],
        device=_DEV,
    )
    p_max = float(p_cur.numpy().max()) if nc > 0 else 0.0
    f_flat = buf["f_out"].numpy()
    return f_flat, p_max


def recoil_csf_lit_device(
    mesh,
    T_w,
    phi_w,
    fl_w,
    rho_l: float,
    rho_g: float,
    nx: int,
    ny: int,
    nz: int,
    factor: float = ANISIMOV,
    smooth_p: int = 1,
    spatter_guard: bool = True,
    mirror_y: bool = False,
    **recoil_kw,
):
    """Device-resident literature MAC-face CSF recoil force returning GPU (f_out_w, p_cur_w)."""
    nc = int(nx * ny * nz)
    n_faces = int(mesh.left.size)
    buf = _get_rec_buffers(nx, ny, nz, n_faces)
    mc = _get_rec_mesh_gpu(mesh)
    p_tab = _get_prec_table_gpu(factor, recoil_kw)

    do_spatter = 1 if (spatter_guard and os.environ.get("LPBF_SPATTER_GUARD", "1").strip() != "0") else 0
    min_vol27 = float(os.environ.get("LPBF_SPATTER_GUARD_MIN_VOL", "0.0").strip() or "0.0")
    my_int = 1 if mirror_y else 0
    wp.launch(
        _recoil_pcell_kernel, dim=nc,
        inputs=[T_w, phi_w, fl_w, p_tab, buf["p_a"],
                wp.float64(_T_MIN_TAB), int(_N_TAB), int(do_spatter),
                wp.float64(min_vol27), int(my_int), int(nx), int(ny), int(nz)],
        device=_DEV,
    )
    n_sm = int(os.environ.get("LPBF_CSF_RECOIL_SMOOTH", str(smooth_p)))
    p_cur = buf["p_a"]
    p_tmp = buf["p_b"]
    for _ in range(max(0, n_sm)):
        wp.launch(_recoil_smooth_x_kernel, dim=nc, inputs=[p_cur, p_tmp, int(nx), int(ny), int(nz)], device=_DEV)
        wp.launch(_recoil_smooth_y_kernel, dim=nc, inputs=[p_tmp, p_cur, int(my_int), int(nx), int(ny), int(nz)], device=_DEV)

    use_iface_w = 1 if os.environ.get("LPBF_RECOIL_IFACE_WEIGHT", "1").strip() != "0" else 0
    wp.launch(
        _recoil_face_force_kernel, dim=n_faces,
        inputs=[p_cur, phi_w, mc["il"], mc["ir"], mc["dist"], buf["f_out"],
                wp.float64(rho_l), wp.float64(rho_g), int(use_iface_w), int(n_faces)],
        device=_DEV,
    )
    return buf["f_out"], p_cur


def recoil_gfm_device(
    T_w,
    phi_w,
    fl_w,
    out_w,
    nc: int,
    factor: float = ANISIMOV,
    mode: str = "gfm",
    void_thr: float = 0.05,
    **recoil_kw,
):
    """Populate cell-centred recoil pressure directly into out_w (gfm, damp or void)."""
    p_tab = _get_prec_table_gpu(factor, recoil_kw)
    mode_id = {"gfm": 0, "damp": 1, "void": 2}[mode]
    wp.launch(
        _recoil_gfm_or_damp_kernel, dim=int(nc),
        inputs=[T_w, phi_w, fl_w, p_tab, out_w, wp.float64(_T_MIN_TAB), int(_N_TAB), mode_id, wp.float64(float(void_thr)), int(nc)],
        device=_DEV,
    )
    return out_w
