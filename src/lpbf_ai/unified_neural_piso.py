# -*- coding: utf-8 -*-
"""Neural-PISO v4.2: 100% Unified Elliptic Neural Solver for 3D Free-Surface LPBF.

Replaces BOTH implicit 3D elliptic PDE solvers in the full Navier-Stokes PISO step —
  1. Implicit Viscous-Brinkman-Hysing Momentum Predictor  (batched B=3: ux, uy, uz)
  2. Free-Surface GFM Pressure Projection + MAC Remap     (B=1: p)
with ONE SINGLE 462.9K-parameter Operator-Conditioned Linear Neural Multigrid
(`OpCondLinearMG`) operating in the universal unit-diagonal symmetric congruence space:
    A_tilde = D^{-1/2} A D^{-1/2} = I - C_tilde,   x = D^{-1/2} x_tilde.

Key Properties:
  - ZERO classical viscous PCG, ZERO classical Galerkin MG, ZERO classical pressure PCG!
  - ONE single set of neural weights solves BOTH momentum & pressure PDEs via bucketed
    `torch.cuda.CUDAGraph` replays directly in GPU VRAM (zero edits to `src/lpbf_ops/`).
  - Exact 7-point SPD stencil parity with `viscous_warp.py` (< 1e-8) and `gfm_warp.py` (< 1e-7),
    exact `y=0` symmetry plane handling, and exact FP32 pairwise-contact transport & thermal.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    import warp as wp
except Exception:  # pragma: no cover
    wp = None

from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard
from lpbf_ops.forces_warp import curvature_device, hysing_mu_cap_device
from lpbf_ops.gfm_warp import _fs_cell_rho_mu_kernel, run_fused_visc_mg_device
from lpbf_ops.gpu_resident import (
    _apply_sigmaT_cap_fl_gate_kernel,
    _block_solid_faces,
    _finalize_extra_drag_face_kernel,
    _mushy_drag_cell_kernel,
    _pack_axis_from_3d_kernel,
    _unpack_axis_to_3d_kernel,
)
from lpbf_ops.raytrace_laser import RayTraceLaserParameters
from lpbf_ops.recoil_warp import recoil_gfm_device
from lpbf_ops.vof_warp import void_plic_planes, void_surface_density
from lpbf_ops.void_capillary import refine_curvature
from lpbf_ops.void_stress import marangoni
from lpbf_ops.warp_kernels import trace_keyhole_rays_device

from .fast_neural_piso import (
    _apply_precond_fast,
    _compute_bucket_bbox,
    _f32_conduction_substep_exact_kernel,
    _f32_E_to_T_exact_kernel,
    _f32_init_E_k_exact_kernel,
    _f32_mac_sweep_kernel,
    _f32_mass_sweep_kernel,
    _f32_void_cell_vel_kernel,
    _f32_void_evap_implicit_kernel,
    _f32_void_interface_cond_pair_kernel,
    _f32_void_transport_faces_kernel,
    _f32_volume_budget_kernel,
    apply_gfm_poisson_3d_inplace,
)
from .fast_warp_transport import (
    _EVAP_N_TAB,
    _EVAP_T_MIN,
    _WY_ORDERS,
    FastWarpTransportEngine,
    _f32_advect_axis_wy_kernel,
    _f32_build_Hm_Hg_kernel,
    _f32_cast_to_f64_kernel,
    _f32_cfl_face_kernel,
    _f32_limit_flux_kernel,
    _f32_plic_area2d,
    _f32_plic_flux_kernel,
    _f32_plic_volume,
    _f32_post_thermal_update_kernel,
    _f32_wy_cref_kernel,
    _f32_wy_update_kernel,
    _f32_youngs_normals_and_alpha_kernel,
    _f64_cast_to_f32_kernel,
)
from .hybrid_rollout import WarpCFDEscalator, compute_melt_and_keyhole_metrics
from .long_horizon_distill import HardOperatorBuffer, compute_long_horizon_telemetry
from .neural_piso import NeuralPoissonStats
from .neural_poisson import OpCondLinearMG, apply_gfm_poisson_3d, build_matrix_stencil_features
from .neural_poisson_v5 import OpCondLinearMGv5

_DEV = "cuda:0"


# ============================================================================
# Exact FP32 WLS+Youngs MYC Normal + Alpha Kernel (matches vof_warp.py!)
# ============================================================================
if wp is not None:
    @wp.kernel
    def _f32_wls_youngs_normals_and_alpha_kernel(
        phi: wp.array(dtype=wp.float32),
        m_out: wp.array(dtype=wp.float32),
        alpha_out: wp.array(dtype=wp.float32),
        nx: int, ny: int, nz: int,
        mirror_y: int, void_thr: wp.float32,
    ):
        """Exact FP32 port of vof_warp._interface_normals_kernel (3x3x3 WLS + Youngs) + PLIC alpha."""
        q = wp.tid()
        if q >= nx * ny * nz:
            return
        ph = wp.clamp(phi[q], wp.float32(0.0), wp.float32(1.0))
        if ph <= wp.float32(1e-6) or ph >= wp.float32(1.0 - 1e-6):
            m_out[3 * q + 0] = wp.float32(0.0)
            m_out[3 * q + 1] = wp.float32(0.0)
            m_out[3 * q + 2] = wp.float32(0.0)
            alpha_out[q] = wp.float32(0.0)
            return

        i = q / (ny * nz)
        rem = q - i * ny * nz
        j = rem / nz
        k = rem - j * nz

        # Unresolved isolated sub-cell droplet check (matches vof_warp._unresolved_donor!)
        if ph < void_thr:
            has_res_nb = int(0)
            if i > 0:
                if phi[q - ny * nz] >= void_thr:
                    has_res_nb = 1
            if i + 1 < nx:
                if phi[q + ny * nz] >= void_thr:
                    has_res_nb = 1
            if j > 0:
                if phi[q - nz] >= void_thr:
                    has_res_nb = 1
            if j + 1 < ny:
                if phi[q + nz] >= void_thr:
                    has_res_nb = 1
            if k > 0:
                if phi[q - 1] >= void_thr:
                    has_res_nb = 1
            if k + 1 < nz:
                if phi[q + 1] >= void_thr:
                    has_res_nb = 1
            if has_res_nb == 0:
                m_out[3 * q + 0] = wp.float32(0.0)
                m_out[3 * q + 1] = wp.float32(0.0)
                m_out[3 * q + 2] = wp.float32(0.0)
                alpha_out[q] = wp.pow(ph, wp.float32(0.33333334))
                return

        # 3x3x3 WLS normal equations + Youngs gradient
        a00 = wp.float32(0.0); a01 = wp.float32(0.0); a02 = wp.float32(0.0); a03 = wp.float32(0.0)
        a11 = wp.float32(0.0); a12 = wp.float32(0.0); a13 = wp.float32(0.0)
        a22 = wp.float32(0.0); a23 = wp.float32(0.0); a33 = wp.float32(0.0)
        b0 = wp.float32(0.0); b1 = wp.float32(0.0); b2 = wp.float32(0.0); b3 = wp.float32(0.0)
        gyx = wp.float32(0.0); gyy = wp.float32(0.0); gyz = wp.float32(0.0)

        for dk in range(-1, 2):
            kk = wp.clamp(k + dk, 0, nz - 1)
            fdk = wp.float32(dk)
            wk_y = wp.float32(2.0)
            if dk != 0:
                wk_y = wp.float32(1.0)
            for dj in range(-1, 2):
                jj = j + dj
                if jj < 0:
                    jj = 0
                elif jj >= ny:
                    jj = ny - 1
                fdj = wp.float32(dj)
                wj_y = wp.float32(2.0)
                if dj != 0:
                    wj_y = wp.float32(1.0)
                for di in range(-1, 2):
                    ii = wp.clamp(i + di, 0, nx - 1)
                    fdi = wp.float32(di)
                    wi_y = wp.float32(2.0)
                    if di != 0:
                        wi_y = wp.float32(1.0)
                    val = phi[(ii * ny + jj) * nz + kk]
                    pc = wp.clamp(val, wp.float32(0.0), wp.float32(1.0))
                    wt = pc * (wp.float32(1.0) - pc)
                    a00 += wt
                    a01 += wt * fdi; a02 += wt * fdj; a03 += wt * fdk
                    a11 += wt * fdi * fdi; a12 += wt * fdi * fdj; a13 += wt * fdi * fdk
                    a22 += wt * fdj * fdj; a23 += wt * fdj * fdk; a33 += wt * fdk * fdk
                    wv = wt * val
                    b0 += wv; b1 += wv * fdi; b2 += wv * fdj; b3 += wv * fdk
                    if di != 0:
                        gyx += fdi * wj_y * wk_y * val
                    if dj != 0:
                        gyy += fdj * wi_y * wk_y * val
                    if dk != 0:
                        gyz += fdk * wi_y * wj_y * val

        gyx = gyx * wp.float32(0.0625)
        gyy = gyy * wp.float32(0.0625)
        gyz = gyz * wp.float32(0.0625)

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

        gwx = wp.float32(0.0); gwy = wp.float32(0.0); gwz = wp.float32(0.0)
        okw = int(0)
        if wp.abs(det) > wp.float32(1e-7):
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
            inv_det = wp.float32(1.0) / det
            gwx = (c01 * b0 + c11 * b1 + c12 * b2 + c13 * b3) * inv_det
            gwy = (c02 * b0 + c12 * b1 + c22 * b2 + c23 * b3) * inv_det
            gwz = (c03 * b0 + c13 * b1 + c23 * b2 + c33 * b3) * inv_det
            wmag = wp.sqrt(gwx * gwx + gwy * gwy + gwz * gwz)
            if wmag > wp.float32(0.05):
                okw = 1

        ymag = wp.sqrt(gyx * gyx + gyy * gyy + gyz * gyz)
        oky = int(0)
        uyx = wp.float32(0.0); uyy = wp.float32(0.0); uyz = wp.float32(0.0)
        if ymag > wp.float32(1e-6):
            oky = 1
            uyx = gyx / ymag; uyy = gyy / ymag; uyz = gyz / ymag

        use_wls = int(0)
        if okw == 1 and oky == 1:
            wmag2 = wp.sqrt(gwx * gwx + gwy * gwy + gwz * gwz)
            if wmag2 > wp.float32(1e-10):
                dot = (gwx / wmag2) * uyx + (gwy / wmag2) * uyy + (gwz / wmag2) * uyz
                if dot > wp.float32(0.8660254):
                    use_wls = 1

        gx = wp.float32(0.0); gy = wp.float32(0.0); gz = wp.float32(0.0)
        if okw == 1 or oky == 1:
            if use_wls == 1:
                gx = gwx; gy = gwy; gz = gwz
            else:
                gx = gyx; gy = gyy; gz = gyz

        mx = -gx; my = -gy; mz = -gz
        if mirror_y != 0 and j == 0:
            my = wp.float32(0.0)
        nrm = wp.sqrt(mx * mx + my * my + mz * mz)
        if nrm <= wp.float32(1e-7):
            m_out[3 * q + 0] = wp.float32(0.0)
            m_out[3 * q + 1] = wp.float32(0.0)
            m_out[3 * q + 2] = wp.float32(0.0)
            alpha_out[q] = wp.float32(0.0)
            return

        ux = mx / nrm; uy = my / nrm; uz = mz / nrm
        m_out[3 * q + 0] = ux; m_out[3 * q + 1] = uy; m_out[3 * q + 2] = uz

        wx = wp.abs(ux); wy = wp.abs(uy); wz = wp.abs(uz)
        nx_dom = wp.max(wx, wp.max(wy, wz))
        nz_min = wp.min(wx, wp.min(wy, wz))
        ny_mid = (wx + wy + wz) - nx_dom - nz_min

        a_off = wp.float32(0.0)
        if ux < wp.float32(0.0):
            a_off += wx
        if uy < wp.float32(0.0):
            a_off += wy
        if uz < wp.float32(0.0):
            a_off += wz
        amax = wx + wy + wz

        if ny_mid < wp.float32(1e-6) and nz_min < wp.float32(1e-6):
            alpha_out[q] = ph - a_off
            return

        lo = wp.float32(0.0)
        hi = amax
        k_tail = wp.float32(6.0) * nx_dom * ny_mid * nz_min
        if ph < wp.float32(0.5):
            a = wp.pow(wp.max(k_tail * ph, wp.float32(0.0)), wp.float32(0.33333334))
        else:
            a = amax - wp.pow(wp.max(k_tail * (wp.float32(1.0) - ph), wp.float32(0.0)), wp.float32(0.33333334))
        a = wp.clamp(a, wp.float32(0.0), amax)

        for _ in range(7):
            vol = _f32_plic_volume(nx_dom, ny_mid, nz_min, a)
            r = vol - ph
            if r < wp.float32(0.0):
                lo = a
            else:
                hi = a
            dvol = (_f32_plic_area2d(ny_mid, nz_min, a) - _f32_plic_area2d(ny_mid, nz_min, a - nx_dom)) / nx_dom
            if dvol > wp.float32(1e-6):
                nxt = a - r / dvol
                if nxt > lo and nxt < hi:
                    a = nxt
                else:
                    a = wp.float32(0.5) * (lo + hi)
            else:
                a = wp.float32(0.5) * (lo + hi)

        vol_chk = _f32_plic_volume(nx_dom, ny_mid, nz_min, a)
        if wp.abs(vol_chk - ph) > wp.float32(2e-6):
            for _ in range(18):
                mid = wp.float32(0.5) * (lo + hi)
                if _f32_plic_volume(nx_dom, ny_mid, nz_min, mid) < ph:
                    lo = mid
                else:
                    hi = mid
            a = wp.float32(0.5) * (lo + hi)

        alpha_out[q] = a - a_off


# ============================================================================
# Universal Unit-Diagonal Congruence Solver (B=1 Pressure OR B=3 Viscous!)
# ============================================================================
def _solve_congruence_graph_body(
    model: OpCondLinearMG,
    cx_raw: torch.Tensor,
    cy_raw: torch.Tensor,
    cz_raw: torch.Tensor,
    diag_raw: torch.Tensor,
    b_raw: torch.Tensor,
    x_prev_raw: torch.Tensor,
    act: torch.Tensor,
    n_iters: int,
    amp_dtype: torch.dtype | None,
    use_warm_start: bool,
    force_warm_start: bool = False,
) -> torch.Tensor:
    """100% branchless batched GPU solver in universal D^{-1/2} A D^{-1/2} congruence space.

    Supports arbitrary batch size `B` (e.g. `B=1` for Pressure, `B=3` for Viscous `(ux, uy, uz)`),
    with independent per-sample normalization, MinRes step sizes `alpha_k[b]`, and warm-start guards.
    """
    dims = (1, 2, 3, 4)
    # Pre-scale per sample so rsqrt never sees extreme exponents (<1e-30 or >1e30)
    d_max = (diag_raw * act).amax(dim=dims, keepdim=True).clamp_min(1e-30)
    inv_d_max = 1.0 / d_max
    cx_s = cx_raw * inv_d_max
    cy_s = cy_raw * inv_d_max
    cz_s = cz_raw * inv_d_max
    d_s = torch.where(act > 0.5, (diag_raw * inv_d_max).clamp_min(1e-24), torch.ones_like(diag_raw))
    b_s = (b_raw * inv_d_max) * act

    # Exact symmetric congruence: A_tilde = D^{-1/2} A D^{-1/2} = I - C_tilde
    inv_sd = torch.where(act > 0.5, d_s.rsqrt(), torch.zeros_like(d_s))
    sd = torch.where(act > 0.5, d_s.sqrt(), torch.zeros_like(d_s))
    cx = cx_s * inv_sd[:, :, :-1, :, :] * inv_sd[:, :, 1:, :, :]
    cy = cy_s * inv_sd[:, :, :, :-1, :] * inv_sd[:, :, :, 1:, :]
    cz = cz_s * inv_sd[:, :, :, :, :-1] * inv_sd[:, :, :, :, 1:]
    diag = torch.ones_like(d_s)
    b_t = (b_s * inv_sd).mul_(act)
    b_norm = torch.sqrt((b_t * b_t).sum(dim=dims, keepdim=True).clamp_min(1e-30))

    if use_warm_start:
        x0_t = (x_prev_raw * sd).mul_(act)
        r0_t = (b_t - apply_gfm_poisson_3d_inplace(x0_t, cx, cy, cz, diag, act)).mul_(act)
        if force_warm_start:
            x_base_t = x0_t
            rhs_t = r0_t
        else:
            r0_norm = torch.sqrt((r0_t * r0_t).sum(dim=dims, keepdim=True).clamp_min(1e-30))
            use_ws = (r0_norm < (0.90 * b_norm)).to(b_t.dtype)
            x_base_t = x0_t * use_ws
            rhs_t = r0_t * use_ws + b_t * (1.0 - use_ws)
    else:
        x_base_t = torch.zeros_like(b_t)
        rhs_t = b_t

    rhs_norm = torch.sqrt((rhs_t * rhs_t).sum(dim=dims, keepdim=True).clamp_min(1e-30))
    nonzero_rhs = (rhs_norm > 1e-24).to(b_t.dtype)
    r = (rhs_t / rhs_norm) * nonzero_rhs

    # Encode operator ONCE for the entire batch (supports BOTH v4.2 OpCondLinearMG & v5.0 OpCondLinearMGv5!)
    is_v5 = isinstance(model, OpCondLinearMGv5)
    if is_v5:
        ctx = model.encode_operator(cx, cy, cz, diag, act)
    else:
        mat_feats = build_matrix_stencil_features(cx, cy, cz, diag, act)
        with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=(amp_dtype or torch.float32)):
            ctx = model.mat_encoder(mat_feats)
        ctx["inv_diag"] = act
        ctx["inv_d_ref"] = act

    dx_t = torch.zeros_like(r)
    for _ in range(n_iters):
        rn = torch.sqrt((r * r).sum(dim=dims, keepdim=True).clamp_min(1e-24))
        if is_v5:
            z = model.apply_precond(r / rn, ctx, cx, cy, cz, diag, act)
        else:
            z = _apply_precond_fast(model, r / rn, ctx, cx, cy, cz, diag, act, amp_dtype)
        z = z * rn
        az = apply_gfm_poisson_3d_inplace(z, cx, cy, cz, diag, act)
        num = (r * az).sum(dim=dims, keepdim=True)
        den = (az * az).sum(dim=dims, keepdim=True).clamp_min(1e-24)
        alpha = (num / den).clamp(0.0, 2.5)
        dx_t = (dx_t + alpha * z).mul_(act)
        r = (r - alpha * az).mul_(act)

    x_t = (x_base_t + dx_t * rhs_norm).mul_(act)
    return (x_t * inv_sd).mul_(act)


def _shear_link_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch port of viscous_warp._shear_link."""
    return torch.where((a > 0.0) & (b > 0.0), 0.5 * (a + b), torch.zeros_like(a))


def assemble_viscous_brinkman_batch_gpu(
    rho_cell: torch.Tensor,
    mu_cell: torch.Tensor,
    u_f: torch.Tensor,
    drag_f: torch.Tensor,
    idx_axes_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    dt: float,
    dx: float,
    has_drag: bool = True,
    free_top: bool = False,
    half_y: bool = True,
    bbox: tuple[int, int, int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Assemble exact 3-component batched `(B=3, 1, Bx, By, Bz)` viscous Helmholtz-Brinkman system on GPU.

    Matches `viscous_warp._visc_diag_rhs_kernel` and `_visc_matvec_kernel` term-for-term
    (variable rho, variable mu + Hysing mu_cap, Darcy mushy drag, symmetry y=0, free_top,
    and exact boundary Dirichlet terms including cropped halo border coupling).
    """
    nx, ny, nz = rho_cell.shape
    vol = float(dx ** 3)
    vol_over_dt = vol / float(dt)
    vh = vol / float(dx * dx)
    dev = rho_cell.device

    # Gather full-grid 3D views of interior MAC u_prev and drag for all 3 axes (zero host sync!)
    u_axes = (
        u_f[idx_axes_t[0]].view(nx - 1, ny, nz),
        u_f[idx_axes_t[1]].view(nx, ny - 1, nz),
        u_f[idx_axes_t[2]].view(nx, ny, nz - 1),
    )
    if has_drag:
        drag_axes = (
            drag_f[idx_axes_t[0]].view(nx - 1, ny, nz),
            drag_f[idx_axes_t[1]].view(nx, ny - 1, nz),
            drag_f[idx_axes_t[2]].view(nx, ny, nz - 1),
        )
    else:
        drag_axes = (None, None, None)

    if bbox is None:
        # Union of cells touching any nonzero-velocity MAC face across all 3 axes!
        cell_act = torch.zeros((nx, ny, nz), device=dev, dtype=torch.bool)
        nz0 = u_axes[0].abs() > 1e-15
        cell_act[:-1] |= nz0
        cell_act[1:] |= nz0
        nz1 = u_axes[1].abs() > 1e-15
        cell_act[:, :-1] |= nz1
        cell_act[:, 1:] |= nz1
        nz2 = u_axes[2].abs() > 1e-15
        cell_act[:, :, :-1] |= nz2
        cell_act[:, :, 1:] |= nz2
        bbox = _compute_bucket_bbox(cell_act, half_y=half_y, margin=6, bucket_mult=8, min_shape=(24, 16, 24))
        if bbox is None:
            return {"empty": True}

    x0, x1, y0, y1, z0, z1 = bbox
    bx, by, bz = x1 - x0, y1 - y0, z1 - z0
    sym_axis, sym_side = (1, -1) if half_y else (-1, 0)

    # Pre-allocate batched (3, 1, Bx, By, Bz) FP32 buffers for ONE single CUDA Graph replay
    cx_b = torch.zeros((3, 1, bx - 1, by, bz), device=dev, dtype=torch.float32)
    cy_b = torch.zeros((3, 1, bx, by - 1, bz), device=dev, dtype=torch.float32)
    cz_b = torch.zeros((3, 1, bx, by, bz - 1), device=dev, dtype=torch.float32)
    diag_b = torch.ones((3, 1, bx, by, bz), device=dev, dtype=torch.float32)
    rhs_b = torch.zeros((3, 1, bx, by, bz), device=dev, dtype=torch.float32)
    uprev_b = torch.zeros((3, 1, bx, by, bz), device=dev, dtype=torch.float32)
    act_b = torch.zeros((3, 1, bx, by, bz), device=dev, dtype=torch.float32)
    slices_meta: list[tuple[int, int, int, int, int, int]] = []

    for axis in range(3):
        dnx = nx - (1 if axis == 0 else 0)
        dny = ny - (1 if axis == 1 else 0)
        dnz = nz - (1 if axis == 2 else 0)
        ax0, ax1 = x0, min(x1, dnx)
        ay0, ay1 = y0, min(y1, dny)
        az0, az1 = z0, min(z1, dnz)
        sx, sy, sz = ax1 - ax0, ay1 - ay0, az1 - az0
        slices_meta.append((ax0, ax1, ay0, ay1, az0, az1))

        # Face-averaged rho and mu with 1-cell halo where available for exact cropped diag!
        px0 = max(0, ax0 - 1); px1 = min(dnx, ax1 + 1)
        py0 = max(0, ay0 - 1); py1 = min(dny, ay1 + 1)
        pz0 = max(0, az0 - 1); pz1 = min(dnz, az1 + 1)
        if axis == 0:
            rho_p = 0.5 * (rho_cell[px0:px1, py0:py1, pz0:pz1] + rho_cell[px0 + 1 : px1 + 1, py0:py1, pz0:pz1])
            mu_p = 0.5 * (mu_cell[px0:px1, py0:py1, pz0:pz1] + mu_cell[px0 + 1 : px1 + 1, py0:py1, pz0:pz1])
        elif axis == 1:
            rho_p = 0.5 * (rho_cell[px0:px1, py0:py1, pz0:pz1] + rho_cell[px0:px1, py0 + 1 : py1 + 1, pz0:pz1])
            mu_p = 0.5 * (mu_cell[px0:px1, py0:py1, pz0:pz1] + mu_cell[px0:px1, py0 + 1 : py1 + 1, pz0:pz1])
        else:
            rho_p = 0.5 * (rho_cell[px0:px1, py0:py1, pz0:pz1] + rho_cell[px0:px1, py0:py1, pz0 + 1 : pz1 + 1])
            mu_p = 0.5 * (mu_cell[px0:px1, py0:py1, pz0:pz1] + mu_cell[px0:px1, py0:py1, pz0 + 1 : pz1 + 1])

        ox0 = ax0 - px0; ox1 = ox0 + sx
        oy0 = ay0 - py0; oy1 = oy0 + sy
        oz0 = az0 - pz0; oz1 = oz0 + sz

        rho_s = rho_p[ox0:ox1, oy0:oy1, oz0:oz1]
        mu_s = mu_p[ox0:ox1, oy0:oy1, oz0:oz1]
        up_s = u_axes[axis][ax0:ax1, ay0:ay1, az0:az1]

        cx_a = vh * _shear_link_t(mu_s[:-1, :, :], mu_s[1:, :, :])
        cy_a = vh * _shear_link_t(mu_s[:, :-1, :], mu_s[:, 1:, :])
        cz_a = vh * _shear_link_t(mu_s[:, :, :-1], mu_s[:, :, 1:])

        d_a = rho_s * vol_over_dt
        if has_drag and drag_axes[axis] is not None:
            d_a = d_a + drag_axes[axis][ax0:ax1, ay0:ay1, az0:az1] * vol

        d_a[:-1, :, :] = d_a[:-1, :, :] + cx_a
        d_a[1:, :, :] = d_a[1:, :, :] + cx_a
        d_a[:, :-1, :] = d_a[:, :-1, :] + cy_a
        d_a[:, 1:, :] = d_a[:, 1:, :] + cy_a
        d_a[:, :, :-1] = d_a[:, :, :-1] + cz_a
        d_a[:, :, 1:] = d_a[:, :, 1:] + cz_a

        # Exact boundary Dirichlet OR cropped-halo link terms (matches _visc_diag_rhs_kernel!)
        wx = 1.0 if axis == 0 else 2.0
        if ax0 == 0:
            if not (axis != 0 and sym_axis == 0 and sym_side < 0):
                d_a[0, :, :] = d_a[0, :, :] + vh * mu_s[0, :, :] * wx
        else:
            d_a[0, :, :] = d_a[0, :, :] + vh * _shear_link_t(mu_s[0, :, :], mu_p[ox0 - 1, oy0:oy1, oz0:oz1])
        if ax1 == dnx:
            if not (axis != 0 and sym_axis == 0 and sym_side > 0):
                d_a[-1, :, :] = d_a[-1, :, :] + vh * mu_s[-1, :, :] * wx
        else:
            d_a[-1, :, :] = d_a[-1, :, :] + vh * _shear_link_t(mu_s[-1, :, :], mu_p[ox1, oy0:oy1, oz0:oz1])

        wy = 1.0 if axis == 1 else 2.0
        if ay0 == 0:
            if not (axis != 1 and sym_axis == 1 and sym_side < 0):
                d_a[:, 0, :] = d_a[:, 0, :] + vh * mu_s[:, 0, :] * wy
        else:
            d_a[:, 0, :] = d_a[:, 0, :] + vh * _shear_link_t(mu_s[:, 0, :], mu_p[ox0:ox1, oy0 - 1, oz0:oz1])
        if ay1 == dny:
            if not (axis != 1 and sym_axis == 1 and sym_side > 0):
                d_a[:, -1, :] = d_a[:, -1, :] + vh * mu_s[:, -1, :] * wy
        else:
            d_a[:, -1, :] = d_a[:, -1, :] + vh * _shear_link_t(mu_s[:, -1, :], mu_p[ox0:ox1, oy1, oz0:oz1])

        wz = 1.0 if axis == 2 else 2.0
        if az0 == 0:
            if not (axis != 2 and sym_axis == 2 and sym_side < 0):
                d_a[:, :, 0] = d_a[:, :, 0] + vh * mu_s[:, :, 0] * wz
        else:
            d_a[:, :, 0] = d_a[:, :, 0] + vh * _shear_link_t(mu_s[:, :, 0], mu_p[ox0:ox1, oy0:oy1, oz0 - 1])
        if az1 == dnz:
            skip_hi = (axis != 2 and sym_axis == 2 and sym_side > 0) or (free_top and axis != 2)
            if not skip_hi:
                d_a[:, :, -1] = d_a[:, :, -1] + vh * mu_s[:, :, -1] * wz
        else:
            d_a[:, :, -1] = d_a[:, :, -1] + vh * _shear_link_t(mu_s[:, :, -1], mu_p[ox0:ox1, oy0:oy1, oz1])

        rhs_a = (rho_s * vol_over_dt) * up_s
        act_a = (d_a > 0.0)

        cx_b[axis, 0, : sx - 1, :sy, :sz].copy_(cx_a.float())
        cy_b[axis, 0, :sx, : sy - 1, :sz].copy_(cy_a.float())
        cz_b[axis, 0, :sx, :sy, : sz - 1].copy_(cz_a.float())
        diag_b[axis, 0, :sx, :sy, :sz].copy_(torch.where(act_a, d_a, torch.ones_like(d_a)).float())
        rhs_b[axis, 0, :sx, :sy, :sz].copy_(rhs_a.float())
        uprev_b[axis, 0, :sx, :sy, :sz].copy_(up_s.float())
        act_b[axis, 0, :sx, :sy, :sz].copy_(act_a.float())

    return {
        "empty": False,
        "bbox": bbox,
        "shape": (bx, by, bz),
        "slices": slices_meta,
        "cx": cx_b,
        "cy": cy_b,
        "cz": cz_b,
        "diag": diag_b,
        "rhs": rhs_b,
        "u_prev": uprev_b,
        "act": act_b,
        "u_axes": u_axes,
    }


class CongruenceCUDAGraphRunner:
    """Unified Bucketed `torch.cuda.CUDAGraph` Engine for BOTH Viscous (`B=3`) AND Pressure (`B=1`).

    Uses ONE single `OpCondLinearMG` model strictly in universal `D^{-1/2} A D^{-1/2}` space!
    """

    def __init__(
        self,
        model: OpCondLinearMG,
        amp_dtype: torch.dtype | None = None,
        use_cuda_graph: bool = True,
        half_y: bool = True,
        bucket_mult: int = 8,
    ):
        self.model = model.eval()
        self.amp_dtype = amp_dtype
        self.use_cuda_graph = bool(use_cuda_graph)
        self.half_y = bool(half_y)
        self.bucket_mult = int(bucket_mult)
        self._graphs: dict[tuple[int, int, int, int, int, bool, bool], dict[str, Any]] = {}
        self._graph_pool = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None

    def _get_or_capture(
        self,
        batch_size: int,
        bx: int,
        by: int,
        bz: int,
        n_iters: int,
        warm: bool,
        force_warm: bool,
        device: torch.device,
    ) -> dict[str, Any]:
        key = (int(batch_size), int(bx), int(by), int(bz), int(n_iters), bool(warm), bool(force_warm))
        entry = self._graphs.get(key)
        if entry is not None:
            return entry

        # Drain any in-flight Warp/PyTorch kernels cleanly before CUDA Graph capture (once per bucket)
        if wp is not None:
            wp.synchronize()
        torch.cuda.synchronize(device=device)

        B = int(batch_size)
        cx_buf = torch.zeros((B, 1, bx - 1, by, bz), device=device, dtype=torch.float32)
        cy_buf = torch.zeros((B, 1, bx, by - 1, bz), device=device, dtype=torch.float32)
        cz_buf = torch.zeros((B, 1, bx, by, bz - 1), device=device, dtype=torch.float32)
        diag_buf = torch.ones((B, 1, bx, by, bz), device=device, dtype=torch.float32)
        b_buf = torch.zeros((B, 1, bx, by, bz), device=device, dtype=torch.float32)
        x_prev_buf = torch.zeros((B, 1, bx, by, bz), device=device, dtype=torch.float32)
        act_buf = torch.zeros((B, 1, bx, by, bz), device=device, dtype=torch.float32)

        act_buf[:, :, 1:-1, 0 : max(1, by - 1), 1:-1] = 1.0
        b_buf[:, :, bx // 2, 0, bz // 2] = 1.0

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device=device))
        with torch.no_grad(), torch.cuda.stream(s):
            for _ in range(3):
                _ = _solve_congruence_graph_body(
                    self.model, cx_buf, cy_buf, cz_buf, diag_buf, b_buf, x_prev_buf, act_buf,
                    n_iters=n_iters, amp_dtype=self.amp_dtype,
                    use_warm_start=warm, force_warm_start=force_warm,
                )
        torch.cuda.current_stream(device=device).wait_stream(s)
        torch.cuda.synchronize(device=device)

        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, pool=self._graph_pool):
            x_out = _solve_congruence_graph_body(
                self.model, cx_buf, cy_buf, cz_buf, diag_buf, b_buf, x_prev_buf, act_buf,
                n_iters=n_iters, amp_dtype=self.amp_dtype,
                use_warm_start=warm, force_warm_start=force_warm,
            )
        torch.cuda.synchronize(device=device)

        entry = {
            "graph": g,
            "cx": cx_buf,
            "cy": cy_buf,
            "cz": cz_buf,
            "diag": diag_buf,
            "b": b_buf,
            "x_prev": x_prev_buf,
            "act": act_buf,
            "x_out": x_out,
        }
        self._graphs[key] = entry
        return entry

    @torch.no_grad()
    def solve_batch(
        self,
        cx: torch.Tensor,
        cy: torch.Tensor,
        cz: torch.Tensor,
        diag: torch.Tensor,
        b: torch.Tensor,
        x_prev: torch.Tensor,
        act: torch.Tensor,
        n_iters: int,
        warm_start: bool = True,
        force_warm_start: bool = False,
    ) -> torch.Tensor:
        """Solve a `(B, 1, Bx, By, Bz)` batch in congruence space via CUDA Graph (or eager fallback)."""
        B, _, bx, by, bz = b.shape
        if self.use_cuda_graph and b.is_cuda:
            entry = self._get_or_capture(B, bx, by, bz, n_iters, warm_start, force_warm_start, b.device)
            entry["cx"].copy_(cx)
            entry["cy"].copy_(cy)
            entry["cz"].copy_(cz)
            entry["diag"].copy_(diag)
            entry["b"].copy_(b)
            if warm_start:
                entry["x_prev"].copy_(x_prev)
            entry["act"].copy_(act)
            entry["graph"].replay()
            return entry["x_out"]
        return _solve_congruence_graph_body(
            self.model, cx, cy, cz, diag, b, x_prev, act,
            n_iters=n_iters, amp_dtype=self.amp_dtype,
            use_warm_start=warm_start, force_warm_start=force_warm_start,
        )

    @torch.no_grad()
    def solve_warp_projector(
        self,
        proj: Any,
        n_iters: int = 3,
        warm_start: bool = True,
        audit_residual: bool = False,
        res_guard_tol: float | None = None,
        res_guard_max_fcg: int = 4,
        stats: NeuralPoissonStats | None = None,
        hard_op_collector: HardOperatorBuffer | None = None,
        op_tag: str = "pressure",
    ) -> float:
        """Solve Warp GFM Pressure projector zero-copy in universal D^{-1/2} A D^{-1/2} space.

        If `res_guard_tol` is set (e.g. `1e-4`), monitors exact FP64 residual after the fast
        CUDA-Graph solve and automatically runs up to `res_guard_max_fcg` FP64-outer Unified
        Neural-FCG correction iterations whenever a stiff collapse/pinch-off spike exceeds tol!
        If `hard_op_collector` is attached, records pre/post-guard residuals and harvests compact
        congruence-normalized sparse matrices (ZERO GT needed!) for self-supervised distillation.
        """
        t0 = time.perf_counter()
        nx, ny, nz = proj.fine_shape
        cx_full = wp.to_torch(proj.outer_cx)[: (nx - 1) * ny * nz].view(nx - 1, ny, nz)
        cy_full = wp.to_torch(proj.outer_cy)[: nx * (ny - 1) * nz].view(nx, ny - 1, nz)
        cz_full = wp.to_torch(proj.outer_cz)[: nx * ny * (nz - 1)].view(nx, ny, nz - 1)
        diag_full = wp.to_torch(proj.outer_diag).view(nx, ny, nz)
        b_full = wp.to_torch(proj.b).view(nx, ny, nz)
        x_full = wp.to_torch(proj.x).view(nx, ny, nz)
        res_scalar = wp.to_torch(proj.res)

        sum_off = torch.zeros_like(diag_full)
        sum_off[:-1, :, :].add_(cx_full)
        sum_off[1:, :, :].add_(cx_full)
        sum_off[:, :-1, :].add_(cy_full)
        sum_off[:, 1:, :].add_(cy_full)
        sum_off[:, :, :-1].add_(cz_full)
        sum_off[:, :, 1:].add_(cz_full)
        active_bool = (sum_off > 0.0) | (b_full.abs() > 0.0)

        bbox = _compute_bucket_bbox(active_bool, half_y=self.half_y, margin=4, bucket_mult=self.bucket_mult)
        if bbox is None:
            x_full.zero_()
            res_scalar.zero_()
            return 0.0

        x0, x1, y0, y1, z0, z1 = bbox
        bx, by, bz = x1 - x0, y1 - y0, z1 - z0
        p_sol = self.solve_batch(
            cx_full[x0 : x1 - 1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0).float(),
            cy_full[x0:x1, y0 : y1 - 1, z0:z1].unsqueeze(0).unsqueeze(0).float(),
            cz_full[x0:x1, y0:y1, z0 : z1 - 1].unsqueeze(0).unsqueeze(0).float(),
            diag_full[x0:x1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0).float(),
            b_full[x0:x1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0).float(),
            x_full[x0:x1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0).float(),
            active_bool[x0:x1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0).float(),
            n_iters=n_iters,
            warm_start=warm_start,
            force_warm_start=False,
        )
        p64 = p_sol.double()
        extra_iters = 0
        true_rel = 0.0
        pre_guard_rel = 0.0
        cx_t = cy_t = cz_t = act_f = None

        if audit_residual or (res_guard_tol is not None) or (hard_op_collector is not None):
            cx64 = cx_full[x0 : x1 - 1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0)
            cy64 = cy_full[x0:x1, y0 : y1 - 1, z0:z1].unsqueeze(0).unsqueeze(0)
            cz64 = cz_full[x0:x1, y0:y1, z0 : z1 - 1].unsqueeze(0).unsqueeze(0)
            d64 = diag_full[x0:x1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0)
            act64 = active_bool[x0:x1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0).double()
            b64 = b_full[x0:x1, y0:y1, z0:z1].unsqueeze(0).unsqueeze(0) * act64
            bn = float(torch.linalg.vector_norm(b64).item())
            if bn > 1e-30:
                r64 = (b64 - apply_gfm_poisson_3d(p64 * act64, cx64, cy64, cz64, d64, act64)) * act64
                true_rel = float(torch.linalg.vector_norm(r64).item()) / bn
                pre_guard_rel = true_rel

                need_guard = (
                    res_guard_tol is not None
                    and true_rel > float(res_guard_tol)
                    and res_guard_max_fcg > 0
                )
                need_collect = (
                    hard_op_collector is not None
                    and (
                        pre_guard_rel > hard_op_collector.collect_thr
                        or (
                            hard_op_collector.periodic_stride > 0
                            and (hard_op_collector.n_seen % hard_op_collector.periodic_stride == 0)
                        )
                    )
                )
                if need_guard or need_collect:
                    d_max = float((d64 * act64).amax().item())
                    inv_dm = 1.0 / max(d_max, 1e-30)
                    ds64 = torch.where(act64 > 0.5, (d64 * inv_dm).clamp_min(1e-24), torch.ones_like(d64))
                    inv_sd = torch.where(act64 > 0.5, ds64.rsqrt(), torch.zeros_like(d64))
                    cx_t = (cx64 * inv_dm * inv_sd[:, :, :-1] * inv_sd[:, :, 1:]).float()
                    cy_t = (cy64 * inv_dm * inv_sd[:, :, :, :-1] * inv_sd[:, :, :, 1:]).float()
                    cz_t = (cz64 * inv_dm * inv_sd[:, :, :, :, :-1] * inv_sd[:, :, :, :, 1:]).float()
                    act_f = act64.float()

                # Residual-Gated Safety Fuse: automatic FP64-outer Unified Neural-FCG polishing!
                if need_guard:
                    d_t = torch.ones_like(cx_t[:, :, :1, :1, :1]).expand_as(ds64).float()
                    ctx_f = self.model.encode_operator(cx_t, cy_t, cz_t, d_t, act_f)
                    d_hist, ad_hist, dad_hist = [], [], []
                    for _ in range(int(res_guard_max_fcg)):
                        if true_rel <= float(res_guard_tol):
                            break
                        r_t = (r64 * inv_dm * inv_sd).float()
                        rn = float(torch.linalg.vector_norm(r_t).item())
                        if rn <= 1e-30:
                            break
                        z_t = self.model.apply_precond(r_t / rn, ctx_f, cx_t, cy_t, cz_t, d_t, act_f)
                        z64 = (z_t.double() * rn) * inv_sd * act64
                        d_dir = z64
                        for dj, adj, dadj in zip(d_hist, ad_hist, dad_hist):
                            beta = (z64 * adj).sum() / dadj.clamp_min(1e-30)
                            d_dir = d_dir - beta * dj
                        ad = apply_gfm_poisson_3d(d_dir, cx64, cy64, cz64, d64, act64)
                        dad = (d_dir * ad).sum()
                        if float(dad.item()) <= 1e-30:
                            break
                        alpha = (r64 * d_dir).sum() / dad
                        p64 = (p64 + alpha * d_dir) * act64
                        r64 = (r64 - alpha * ad) * act64
                        extra_iters += 1
                        true_rel = float(torch.linalg.vector_norm(r64).item()) / bn
                        d_hist.append(d_dir); ad_hist.append(ad); dad_hist.append(dad)

                if hard_op_collector is not None:
                    hard_op_collector.observe(
                        pre_guard_rel=pre_guard_rel,
                        post_guard_rel=true_rel,
                        extra_fcg_iters=extra_iters,
                        cx_t=cx_t,
                        cy_t=cy_t,
                        cz_t=cz_t,
                        act_t=act_f,
                        tag=op_tag,
                    )

        x_full.zero_()
        x_full[x0:x1, y0:y1, z0:z1].copy_(p64[0, 0])
        res_scalar.zero_()

        if stats is not None:
            solve_ms = (time.perf_counter() - t0) * 1e3
            stats.n_solves += 1
            stats.total_solve_ms += solve_ms
            stats.total_inner_iters += int(n_iters + extra_iters)
            stats.true_rel_residuals.append(true_rel)
            stats.inner_iters_list.append(int(n_iters + extra_iters))
            stats.solve_ms_list.append(solve_ms)
            stats.bbox_voxels_list.append(int(bx * by * bz))
            if extra_iters > 0:
                stats.warm_start_hits += 1
        return true_rel


class _UnifiedProjectorHook:
    def __init__(
        self,
        proj: Any,
        runner: CongruenceCUDAGraphRunner,
        stats: NeuralPoissonStats,
        audit_residual: bool = False,
        res_guard_tol: float | None = None,
        remap_guard_tol: float | None = None,
        res_guard_max_fcg: int = 4,
        hard_op_collector: HardOperatorBuffer | None = None,
    ):
        self.proj = proj
        self.runner = runner
        self.stats = stats
        self.audit_residual = audit_residual
        self.res_guard_tol = res_guard_tol
        self.remap_guard_tol = remap_guard_tol
        self.res_guard_max_fcg = int(res_guard_max_fcg)
        self.hard_op_collector = hard_op_collector
        self.n_iters = 3
        self.warm_start = True
        self.op_tag = "pressure_main"
        self._saved: dict[str, Any] = {}
        self._attached = False

    def attach(self):
        if self._attached:
            return
        p = self.proj
        self._saved = {
            "graph_ok": p.graph_ok,
            "graph": p.graph,
            "block": p.block,
            "_build_mg_levels_from_outer": p._build_mg_levels_from_outer,
            "precondition": p.precondition,
            "iteration": p.iteration,
        }
        p.graph_ok = False
        p.graph = None
        p.block = 1
        p._build_mg_levels_from_outer = self._noop
        p.precondition = self._noop
        p.iteration = self._iteration
        self._attached = True

    def detach(self):
        if not self._attached:
            return
        for k, v in self._saved.items():
            setattr(self.proj, k, v)
        self._saved.clear()
        self._attached = False

    @staticmethod
    def _noop(*a, **k):
        return None

    def _iteration(self):
        tol = self.remap_guard_tol if (self.op_tag == "pressure_remap" and self.remap_guard_tol is not None) else self.res_guard_tol
        self.runner.solve_warp_projector(
            self.proj, n_iters=self.n_iters, warm_start=self.warm_start,
            audit_residual=self.audit_residual,
            res_guard_tol=tol,
            res_guard_max_fcg=self.res_guard_max_fcg,
            stats=self.stats,
            hard_op_collector=self.hard_op_collector,
            op_tag=self.op_tag,
        )


# ============================================================================
# UnifiedNeuralPISOEngine (Neural-PISO v4.2): ZERO Classical PCG / MG Anywhere!
# ============================================================================
class UnifiedNeuralPISOEngine:
    """Neural-PISO v4.2: 100% Unified Neural Viscous + Neural Pressure 3D LPBF Solver.

    Uses ONE SINGLE `OpCondLinearMG` checkpoint (`checkpoint_unified_elliptic_v42.pt`) to
    solve BOTH:
      - Stage 3A: Implicit Viscous-Brinkman-Hysing Momentum Predictor (batched B=3 CUDA Graph!)
      - Stage 3B & 6: Free-Surface GFM Pressure Projection + MAC Remap (B=1 CUDA Graph!)
    coupled with exact MYC PLIC geometry + FP32 Multi-Bounce RayTrace + FP32 WY PLIC VOF +
    FP32 Split MAC Momentum Advection + Exact FP32 Pairwise-Contact Thermal + Implicit HK Evap.
    """

    def __init__(
        self,
        model: OpCondLinearMG,
        shape: tuple[int, int, int],
        dx: float,
        n_metal: int,
        material: TC4MaterialCard,
        laser_params: RayTraceLaserParameters,
        half_y: bool = True,
        T_boil: float = 3315.0,
        L_vap: float = 9.7e6,
        M_mol: float = 0.042638,
        evap_factor: float = 0.82,
        k_visc: int = 2,
        k_main: int = 3,
        k_remap: int = 2,
        ray_stride: int = 1,
        bubble_cond_stride: int = 1,
        bucket_mult: int = 8,
        amp_dtype: torch.dtype | None = None,
        use_cuda_graph: bool = True,
        audit_residual: bool = False,
        res_guard_tol: float | None = None,
        remap_guard_tol: float | None = None,
        res_guard_max_fcg: int = 4,
        use_wls_myc_vof: bool = True,
        hard_op_collector: HardOperatorBuffer | None = None,
        use_active_zone: bool = False,
        active_zone_pad_x: int = 12,
        far_field_stride: int = 8,
        large_dt_stabilize: bool = False,
        capillary_theta_large_dt: float = 0.60,
        max_vof_sub: int = 16,
    ):
        self.model = model.eval()
        self.shape = tuple(int(v) for v in shape)
        self.nx, self.ny, self.nz = self.shape
        self.nc = self.nx * self.ny * self.nz
        self.dx = float(dx)
        self.n_metal = int(n_metal)
        self.material = material
        self.laser_params = laser_params
        self.half_y = bool(half_y)
        self.k_visc = int(k_visc)
        self.k_main = int(k_main)
        self.k_remap = int(k_remap)
        self.ray_stride = max(1, int(ray_stride))
        self.bubble_cond_stride = max(1, int(bubble_cond_stride))
        self.bucket_mult = max(4, int(bucket_mult))
        self._cached_planes_f64: Any = None
        self._bubble_dt_accum: float = 0.0
        self.audit_residual = bool(audit_residual)
        self.res_guard_tol = res_guard_tol
        self.remap_guard_tol = remap_guard_tol
        self.res_guard_max_fcg = int(res_guard_max_fcg)
        self.use_wls_myc_vof = bool(use_wls_myc_vof)
        self.hard_op_collector = hard_op_collector
        self.use_active_zone = bool(use_active_zone)
        self.active_zone_pad_x = max(6, int(active_zone_pad_x))
        self.far_field_stride = max(1, int(far_field_stride))
        self.large_dt_stabilize = bool(large_dt_stabilize)
        self.capillary_theta_large_dt = float(capillary_theta_large_dt)
        self.max_vof_sub = max(16, int(max_vof_sub))
        if self.large_dt_stabilize and self.max_vof_sub < 32:
            self.max_vof_sub = 32
        self._dt_ff_accum: float = 0.0
        self._az_fracs: list[float] = []

        flow_cfg = CoupledLPBFConfig(
            rho_liquid=float(material.rho_s),
            rho_gas=1.6,
            mu_liquid=0.005,
            mu_gas=1.8e-5,
            sigma=1.5,
            dgamma_dT=-0.00026,
            mushy_C=1.0e6,
            mushy_eps=1.0e-4,
            recoil_factor=0.54,
            T_boil_K=float(T_boil),
            L_vap_J_per_kg=float(L_vap),
            M_mol_kg_per_mol=float(M_mol),
            evap_factor=float(evap_factor),
            T_ambient_K=300.0,
            bottom_temperature_K=300.0,
            enable_recoil=True,
            enable_marangoni=True,
            enable_evaporation=True,
            recoil_in_gfm=True,
            capillary_theta=0.25,
            laser_mode="raytrace",
            projection="warp",
            preconditioner="mg",
            use_warp=True,
            warp_precision="fp32",
            mg_precision="fp64",
            projection_rtol=1.0e-11,
            viscous_rtol=1.0e-7,
            warp_graph_block=4,
            vof_backend="warp",
            forces_backend="warp",
            viscous_backend="warp",
            thermal_backend="warp",
            n_metal_layers=int(n_metal),
            freeze_solid_surface=False,
            pin_solid_substrate=True,
            symmetry=(1, -1) if half_y else None,
        )
        self.escalator = WarpCFDEscalator(
            shape=self.shape, dx=self.dx, n_metal=self.n_metal, material=self.material,
            laser_params=self.laser_params, half_y=self.half_y, T_boil=T_boil, L_vap=L_vap,
            M_mol=M_mol, evap_factor=evap_factor, flow_cfg=flow_cfg,
        )
        self.ft = FastWarpTransportEngine(
            shape=self.shape, dx=self.dx, n_metal=self.n_metal, material=self.material,
            laser_params=self.laser_params, half_y=self.half_y, T_boil=T_boil, L_vap=L_vap,
            M_mol=M_mol, evap_factor=evap_factor,
        )
        self.runner = CongruenceCUDAGraphRunner(
            model=self.model, amp_dtype=amp_dtype, use_cuda_graph=use_cuda_graph,
            half_y=self.half_y, bucket_mult=self.bucket_mult,
        )

        nx, ny, nz, nc = self.nx, self.ny, self.nz, self.nc
        self._carry_f32 = wp.zeros(nc, dtype=wp.vec3f, device=_DEV)
        self._tr_ux = wp.zeros((nx + 1) * ny * nz, dtype=wp.float32, device=_DEV)
        self._tr_uy = wp.zeros(nx * (ny + 1) * nz, dtype=wp.float32, device=_DEV)
        self._tr_uz = wp.zeros(nx * ny * (nz + 1), dtype=wp.float32, device=_DEV)
        max_face = max((nx + 1) * ny * nz, nx * (ny + 1) * nz, nx * ny * (nz + 1))
        self._mac_tmp_f32 = wp.zeros(max_face, dtype=wp.float32, device=_DEV)
        self._mass_f32 = wp.zeros(nc, dtype=wp.float32, device=_DEV)
        self._budget_max = wp.zeros(1, dtype=wp.float32, device=_DEV)
        self._area_f64 = wp.zeros(nc, dtype=wp.float64, device=_DEV)
        self._T_mid_f64 = wp.zeros(nc, dtype=wp.float64, device=_DEV)
        self._idx_axes_long: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def load_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: str | torch.device = "cuda",
        **kwargs,
    ) -> "UnifiedNeuralPISOEngine":
        ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
        arch = ckpt.get("arch", "OpCondLinearMG")
        if arch == "OpCondLinearMGv5":
            model: OpCondLinearMG | OpCondLinearMGv5 = OpCondLinearMGv5(**ckpt["model_kwargs"]).to(device)
        else:
            model = OpCondLinearMG(**ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return cls(model=model, **kwargs)

    @torch.no_grad()
    def _solve_viscous_unified_gpu(
        self,
        st: Any,
        dt: float,
        has_cap: int,
        visc_stats: NeuralPoissonStats,
    ) -> None:
        """100% Neural Viscous-Brinkman-Hysing Predictor using batched B=3 CUDA-Graph OpCondLinearMG."""
        t0 = time.perf_counter()
        nx, ny, nz, nc = self.nx, self.ny, self.nz, self.nc
        cfg = st.flow_cfg
        void_thr = float(st.void_thr)

        # 1. Exact cell density & effective viscosity (incl. Hysing mu_cap!) via certified Warp kernel
        wp.launch(
            _fs_cell_rho_mu_kernel, dim=nc,
            inputs=[
                st.mc["phi_c"], st.mc["mu_cap_c"], st.mc["prec_c"], st.mc["mu_liq_c"],
                st.mc["rho_c"], st.mc["mu_c"],
                wp.float64(float(cfg.rho_liquid)), wp.float64(float(cfg.rho_gas)),
                wp.float64(float(cfg.mu_liquid)), wp.float64(float(cfg.mu_gas)),
                int(has_cap), 1, 0, 1, wp.float64(void_thr), nc,
            ],
            device=_DEV,
        )

        if self._idx_axes_long is None:
            self._idx_axes_long = (
                wp.to_torch(st.mc["idx_x"]).long(),
                wp.to_torch(st.mc["idx_y"]).long(),
                wp.to_torch(st.mc["idx_z"]).long(),
            )

        rho_c = wp.to_torch(st.mc["rho_c"]).view(nx, ny, nz)
        mu_c = wp.to_torch(st.mc["mu_c"]).view(nx, ny, nz)
        u_f = wp.to_torch(st.mc["u_f"])
        drag_f = wp.to_torch(st.mc["drag_f"])

        # 2. Assemble exact 3-component batched (B=3, 1, Bx, By, Bz) viscous system on GPU
        pack = assemble_viscous_brinkman_batch_gpu(
            rho_c, mu_c, u_f, drag_f, self._idx_axes_long,
            dt=float(dt), dx=self.dx, has_drag=True,
            free_top=bool(cfg.free_top), half_y=self.half_y,
        )
        if pack["empty"]:
            return

        # 3. ONE SINGLE batched B=3 CUDA-Graph replay of the EXACT SAME Unified OpCondLinearMG!
        u_sol_b = self.runner.solve_batch(
            pack["cx"], pack["cy"], pack["cz"], pack["diag"],
            pack["rhs"], pack["u_prev"], pack["act"],
            n_iters=self.k_visc, warm_start=True, force_warm_start=True,
        )

        # 4. Scatter all 3 updated interior velocity components straight back into st.mc["u_f"] in VRAM!
        true_res = 0.0
        for axis in range(3):
            ax0, ax1, ay0, ay1, az0, az1 = pack["slices"][axis]
            sx, sy, sz = ax1 - ax0, ay1 - ay0, az1 - az0
            u_out_a = pack["u_axes"][axis].clone()
            u_out_a[ax0:ax1, ay0:ay1, az0:az1].copy_(u_sol_b[axis, 0, :sx, :sy, :sz].double())
            u_f.index_copy_(0, self._idx_axes_long[axis], u_out_a.view(-1))

            if self.audit_residual:
                ba = pack["rhs"][axis : axis + 1]
                bn = float(torch.linalg.vector_norm(ba).item())
                if bn > 1e-24:
                    ap = apply_gfm_poisson_3d(
                        u_sol_b[axis : axis + 1],
                        pack["cx"][axis : axis + 1],
                        pack["cy"][axis : axis + 1],
                        pack["cz"][axis : axis + 1],
                        pack["diag"][axis : axis + 1],
                        pack["act"][axis : axis + 1],
                    )
                    true_res = max(true_res, float(torch.linalg.vector_norm((ba - ap) * pack["act"][axis : axis + 1]).item()) / bn)

        solve_ms = (time.perf_counter() - t0) * 1e3
        bx, by, bz = pack["shape"]
        visc_stats.n_solves += 1
        visc_stats.total_solve_ms += solve_ms
        visc_stats.total_inner_iters += int(self.k_visc)
        visc_stats.true_rel_residuals.append(true_res)
        visc_stats.inner_iters_list.append(int(self.k_visc))
        visc_stats.solve_ms_list.append(solve_ms)
        visc_stats.bbox_voxels_list.append(int(bx * by * bz))

    @torch.no_grad()
    def _compute_active_x_slab(self, st: Any, beam_x_m: float) -> tuple[int, int]:
        """Compute zero-copy contiguous X-slab `[x0, x1)` enclosing all hot & moving cells."""
        nx, ny, nz = self.nx, self.ny, self.nz
        if (not self.use_active_zone) or nx <= 32:
            return 0, nx
        ft = self.ft
        t_thr = float(self.material.T_sol) - 450.0
        hot_x = ft.T_t.amax(dim=(1, 2)) > t_thr
        ux_t64 = wp.to_torch(st.ux).view(nx + 1, ny, nz)
        uy_t64 = wp.to_torch(st.uy).view(nx, ny + 1, nz)
        uz_t64 = wp.to_torch(st.uz).view(nx, ny, nz + 1)
        vel_x = (
            (ux_t64[:-1].abs().amax(dim=(1, 2)) > 1e-6)
            | (ux_t64[1:].abs().amax(dim=(1, 2)) > 1e-6)
            | (uy_t64.abs().amax(dim=(1, 2)) > 1e-6)
            | (uz_t64.abs().amax(dim=(1, 2)) > 1e-6)
        )
        mask_x = hot_x | vel_x
        b_ix = int(round(float(beam_x_m) / self.dx))
        bx_lo = max(0, b_ix - 10)
        bx_hi = min(nx - 1, b_ix + 10)
        idx = torch.nonzero(mask_x, as_tuple=False).view(-1)
        if idx.numel() > 0:
            x0 = min(bx_lo, int(idx[0].item()))
            x1 = max(bx_hi, int(idx[-1].item())) + 1
        else:
            x0, x1 = bx_lo, bx_hi + 1
        x0 = max(0, x0 - self.active_zone_pad_x)
        x1 = min(nx, x1 + self.active_zone_pad_x)
        if (x1 - x0) >= int(0.85 * nx):
            return 0, nx
        return x0, x1

    @torch.no_grad()
    def _flush_far_field_conduction_gpu(self, st: Any, x0: int, x1: int, dt_ff: float) -> None:
        """GPU explicit solid-metal thermal conduction strictly outside `[x0, x1)` (<0.1 ms)."""
        if dt_ff <= 1e-15 or (x0 <= 0 and x1 >= self.nx):
            return
        ft = self.ft
        nx, ny, nz = self.nx, self.ny, self.nz
        dx = self.dx
        rho = float(self.material.rho_s)
        # Solid TC4 diffusivity outside active zone (T < T_sol - 450 K)
        k_solid_max = float(np.interp(float(self.material.T_sol), self.material.T_nodes, self.material.k_nodes))
        cp_min = float(np.min(self.material.cp_nodes))
        alpha_max = max(k_solid_max / max(rho * cp_min, 1.0), 1e-7)
        dt_stable = 0.13 * (dx * dx) / alpha_max
        n_sub = min(16, max(1, int(math.ceil(dt_ff / dt_stable))))
        dt_sub = float(dt_ff) / float(n_sub)
        inv_dx2 = 1.0 / (dx * dx)

        T = ft.T_t[None, None]
        metal = (ft.phi_t > 0.5).to(torch.float32)[None, None]
        outer = torch.ones((1, 1, nx, 1, 1), dtype=torch.bool, device=T.device)
        outer[:, :, x0:x1, :, :] = False
        outer_m = outer & (metal > 0.5)
        if not bool(outer_m.any().item()):
            return

        # Linear TC4 solid conductivity approximation (k ~ 7.0 + 0.0145*(T-300), cp ~ 546 + 0.14*(T-300))
        dT = (T - 300.0).clamp(0.0, 2000.0)
        k_eff = (7.0 + 0.0135 * dT).clamp(5.0, k_solid_max)
        cp_eff = (546.0 + 0.13 * dT).clamp(cp_min, 950.0)
        alpha_dt = (k_eff / (rho * cp_eff)) * (dt_sub * inv_dx2)

        T_cur = T
        for _ in range(n_sub):
            Tp = F.pad(T_cur, (1, 1, 1, 1, 1, 1), mode="replicate")
            mp = F.pad(metal, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)
            lap = (
                mp[:, :, :-2, 1:-1, 1:-1] * (Tp[:, :, :-2, 1:-1, 1:-1] - T_cur)
                + mp[:, :, 2:, 1:-1, 1:-1] * (Tp[:, :, 2:, 1:-1, 1:-1] - T_cur)
                + mp[:, :, 1:-1, :-2, 1:-1] * (Tp[:, :, 1:-1, :-2, 1:-1] - T_cur)
                + mp[:, :, 1:-1, 2:, 1:-1] * (Tp[:, :, 1:-1, 2:, 1:-1] - T_cur)
                + mp[:, :, 1:-1, 1:-1, :-2] * (Tp[:, :, 1:-1, 1:-1, :-2] - T_cur)
                + mp[:, :, 1:-1, 1:-1, 2:] * (Tp[:, :, 1:-1, 1:-1, 2:] - T_cur)
            ) * metal
            T_nxt = torch.clamp(T_cur + alpha_dt * lap, min=float(ft.T_amb), max=6000.0)
            T_nxt[:, :, :, :, 0] = torch.where(
                outer_m[:, :, :, :, 0],
                torch.clamp(T_cur[:, :, :, :, 0] + 2.0 * alpha_dt[:, :, :, :, 0] * (float(ft.T_amb) - T_cur[:, :, :, :, 0]), min=float(ft.T_amb)),
                T_nxt[:, :, :, :, 0],
            )
            T_cur = torch.where(outer_m, T_nxt, T_cur)

        ft.T_t.copy_(T_cur[0, 0])
        # Sync updated outer T back to FP64 Warp state
        T_w = wp.from_torch(ft.T_t.view(-1))
        yz = ny * nz
        if x0 > 0:
            wp.launch(_f32_cast_to_f64_kernel, dim=x0 * yz, inputs=[T_w[: x0 * yz], st.T[: x0 * yz], x0 * yz], device=_DEV)
        if x1 < nx:
            rem = (nx - x1) * yz
            wp.launch(_f32_cast_to_f64_kernel, dim=rem, inputs=[T_w[x1 * yz :], st.T[x1 * yz :], rem], device=_DEV)

    def _step_unified(
        self,
        st: Any,
        dt: float,
        beam_xy: tuple[float, float],
        laser_params: RayTraceLaserParameters,
        step_idx: int,
        hook: _UnifiedProjectorHook,
        visc_stats: NeuralPoissonStats,
        timings: dict[str, float],
    ) -> float:
        nx, ny, nz, nc = self.nx, self.ny, self.nz, self.nc
        nf = st.nf
        dx = self.dx
        cfg = st.flow_cfg
        ft = self.ft
        void_thr = float(st.void_thr)
        mirror_y = bool(self.half_y)
        powder_freeze = os.getenv("LPBF_POWDER_FREEZE_MODE", "0").strip() == "1"
        fl_block_thr = float(os.getenv("LPBF_SOLID_BLOCK_FL", "0.25").strip() or "0.25")
        layers = nz if powder_freeze else (self.n_metal if cfg.pin_solid_substrate else 0)

        phi_w = wp.from_torch(ft.phi_t.view(-1))
        T_w = wp.from_torch(ft.T_t.view(-1))
        fl_w = wp.from_torch(ft.fl_t.view(-1))
        ux_w = wp.from_torch(ft.ux_t.view(-1))
        uy_w = wp.from_torch(ft.uy_t.view(-1))
        uz_w = wp.from_torch(ft.uz_t.view(-1))

        # Stage 1: Exact Certified MYC PLIC Geometry + FP32 Multi-Bounce Ray-Tracing (strided reuse!)
        t0 = time.perf_counter()
        if step_idx % self.ray_stride == 0 or self._cached_planes_f64 is None:
            planes_f64 = void_plic_planes(st.phi, nx, ny, nz, dx, dx, dx, mirror_y)
            void_surface_density(st.phi, planes_f64, self._area_f64, nx, ny, nz, dx, dx, dx)
            self._cached_planes_f64 = planes_f64
            st.mc["void_area"] = self._area_f64
            wp.launch(_f64_cast_to_f32_kernel, dim=3 * nc, inputs=[planes_f64[0], ft._nrm, 3 * nc], device=_DEV)
            wp.launch(_f64_cast_to_f32_kernel, dim=nc, inputs=[planes_f64[1], ft._alpha, nc], device=_DEV)
            wp.launch(_f64_cast_to_f32_kernel, dim=nc, inputs=[self._area_f64, ft._area, nc], device=_DEV)
            trace_keyhole_rays_device(
                st.phi, st.fl, st.q_laser_vol,
                nx, ny, nz, dx, dx, dx,
                float(beam_xy[0]), float(beam_xy[1]), laser_params,
                device=_DEV, precision="fp32", temp_1d_w=st.T, plume_scale=0.0,
                void_planes=planes_f64,
            )
            wp.launch(_f64_cast_to_f32_kernel, dim=nc, inputs=[st.q_laser_vol, ft._q_f32, nc], device=_DEV)
        else:
            planes_f64 = self._cached_planes_f64
            st.mc["void_area"] = self._area_f64
            # Refresh fast FP32 WLS-MYC normals (~0.15 ms) so Stage 4 VOF always uses fresh current-step normals!
            wp.launch(
                _f32_wls_youngs_normals_and_alpha_kernel, dim=nc,
                inputs=[phi_w, ft._nrm, ft._alpha, nx, ny, nz, int(mirror_y), wp.float32(void_thr)],
                device=_DEV,
            )
        t1 = time.perf_counter()
        timings["laser"] = timings.get("laser", 0.0) + (t1 - t0)

        # Stage 2: Exact Surface Forces, Anchored Solid, Mushy Drag & Face Prep
        curvature_device(st.phi, st.kappa_raw, dx, dx, dx, nx, ny, nz, radius=2, passes=None, mirror_y=mirror_y)
        if cfg.sigma > 0.0 and os.environ.get("LPBF_VOID_HEIGHT_REFINE", "1").strip() != "0":
            refine_curvature(st, planes_f64, mirror_y)

        has_extra = 0
        f_mar_comps = None
        if cfg.enable_marangoni and abs(cfg.dgamma_dT) > 0.0:
            f_mar_comps = marangoni(st, planes_f64, self._area_f64, mirror_y)
            has_extra = 1

        if cfg.enable_recoil and cfg.recoil_factor > 0.0:
            T_recoil_w = st.T
            if self.large_dt_stabilize and float(dt) > 80.0e-9:
                # Mechanism C1 (v6.0): Strang Midpoint Thermal-Recoil Predictor (dt/2 conduction + HK evap)
                # Eliminates frozen-T^n recoil impulse overshoot at large dt (200-400 ns)!
                dt_half = 0.5 * float(dt)
                alpha_max_m = max(ft.k_clamp / max(ft.Cm_ref, 1.0), ft.k_gas / max(ft.Cg, 1.0))
                n_sub_m = max(1, int(math.ceil(alpha_max_m * dt_half * (3.0 / (dx * dx)) / 0.24)))
                dt_cm = dt_half / float(n_sub_m)
                inv_h2_m = float(1.0 / (dx * dx))
                wp.launch(
                    _f32_init_E_k_exact_kernel, dim=nc,
                    inputs=[
                        T_w, phi_w, ft._H_grid_w,
                        wp.float32(ft._T0), wp.float32(ft._inv_dT), int(self.material._H_grid.size),
                        ft._k_T_w, ft._k_w, int(self.material.k_nodes.size),
                        wp.float32(ft.k_clamp), wp.float32(ft.Cg), wp.float32(ft.k_gas),
                        ft._E_a, ft._k_c, ft._T_a, nc,
                    ],
                    device=_DEV,
                )
                for _ in range(n_sub_m):
                    wp.launch(
                        _f32_conduction_substep_exact_kernel, dim=nc,
                        inputs=[
                            ft._T_a, ft._k_c, ft._q_f32, ft._E_a,
                            wp.float32(dt_cm), wp.float32(inv_h2_m), wp.float32(ft.T_amb),
                            nx, ny, nz,
                        ],
                        device=_DEV,
                    )
                    wp.launch(
                        _f32_E_to_T_exact_kernel, dim=nc,
                        inputs=[
                            ft._E_a, phi_w, ft._H_grid_w, ft._T_grid_w,
                            wp.float32(ft.Cg), ft._T_a, nc, int(self.material._H_grid.size),
                        ],
                        device=_DEV,
                    )
                wp.launch(
                    _f32_void_evap_implicit_kernel, dim=nc,
                    inputs=[
                        phi_w, ft._area, ft._T_a, ft._E_a, ft._evap_w,
                        wp.float32(_EVAP_T_MIN), int(_EVAP_N_TAB),
                        ft._H_grid_w, ft._T_grid_w,
                        wp.float32(ft._T0), wp.float32(ft._inv_dT), int(self.material._H_grid.size),
                        wp.float32(ft.Cg), wp.float32(self.material.T_liq), wp.float32(dt_half),
                        wp.float32(ft.eps_rad), wp.float32(ft.h_conv), wp.float32(ft.T_surr),
                        nc,
                    ],
                    device=_DEV,
                )
                wp.launch(_f32_cast_to_f64_kernel, dim=nc, inputs=[ft._T_a, self._T_mid_f64, nc], device=_DEV)
                T_recoil_w = self._T_mid_f64

            recoil_gfm_device(
                T_recoil_w, st.phi, st.fl, st.mc["prec_c"], nc,
                factor=cfg.recoil_factor, mode="void", void_thr=void_thr,
                T_boil=cfg.T_boil_K, L_vap=cfg.L_vap_J_per_kg, M=cfg.M_mol_kg_per_mol,
            )
        else:
            st.mc["prec_c"].zero_()

        st.mc["extra_f"].zero_()
        n_ux = (nx - 1) * ny * nz
        n_uy = nx * (ny - 1) * nz
        n_uz = nx * ny * (nz - 1)
        if has_extra != 0 and f_mar_comps is not None:
            wp.launch(_pack_axis_from_3d_kernel, dim=n_ux,
                      inputs=[f_mar_comps[0], st.mc["idx_x"], st.mc["extra_f"], wp.float64(0.0), 0, nx, ny, nz, n_ux], device=_DEV)
            wp.launch(_pack_axis_from_3d_kernel, dim=n_uy,
                      inputs=[f_mar_comps[1], st.mc["idx_y"], st.mc["extra_f"], wp.float64(0.0), 1, nx, ny, nz, n_uy], device=_DEV)
            wp.launch(_pack_axis_from_3d_kernel, dim=n_uz,
                      inputs=[f_mar_comps[2], st.mc["idx_z"], st.mc["extra_f"], wp.float64(0.0), 2, nx, ny, nz, n_uz], device=_DEV)

        st._update_anchored_solid(self.n_metal, powder_freeze, fl_block_thr)
        wp.launch(
            _mushy_drag_cell_kernel, dim=nc,
            inputs=[st.phi, st.fl, st._anchored, st.beta_cell, wp.float64(cfg.mushy_C),
                    wp.float64(cfg.mushy_eps), 1, wp.float64(void_thr), nc],
            device=_DEV,
        )

        gz_dt = float(dt) * float(cfg.gravity_z) if cfg.gravity_z else 0.0
        wp.launch(_pack_axis_from_3d_kernel, dim=n_ux,
                  inputs=[st.ux, st.mc["idx_x"], st.mc["u_f"], wp.float64(0.0), 0, nx, ny, nz, n_ux], device=_DEV)
        wp.launch(_pack_axis_from_3d_kernel, dim=n_uy,
                  inputs=[st.uy, st.mc["idx_y"], st.mc["u_f"], wp.float64(0.0), 1, nx, ny, nz, n_uy], device=_DEV)
        wp.launch(_pack_axis_from_3d_kernel, dim=n_uz,
                  inputs=[st.uz, st.mc["idx_z"], st.mc["u_f"], wp.float64(gz_dt), 2, nx, ny, nz, n_uz], device=_DEV)

        wp.launch(
            _finalize_extra_drag_face_kernel, dim=nf,
            inputs=[
                st.mc["extra_f"], st.mc["drag_f"], st.mc["extra_f"],
                st.phi, st.beta_cell, st.mc["left"], st.mc["right"],
                st.mc["rho_f"], st.mc["u_f"],
                wp.float64(cfg.rho_liquid), wp.float64(cfg.rho_gas), wp.float64(dt),
                has_extra, 0, 1, 0, 1, wp.float64(void_thr), nf,
            ],
            device=_DEV,
        )
        wp.launch(
            _block_solid_faces, dim=nf,
            inputs=[st.phi, st.fl, st._anchored, st.mc["left"], st.mc["right"],
                    st.mc["blocked"], st.mc["u_f"], nz, layers,
                    wp.float64(void_thr), wp.float64(fl_block_thr)],
            device=_DEV,
        )

        do_sig_t = 1 if (os.environ.get("LPBF_SIGMA_OF_T", "0").strip() == "1" and cfg.sigma > 0.0) else 0
        do_cap_gate = 1 if (os.environ.get("LPBF_CAP_FL_GATE", "0").strip() == "1") else 0
        wp.copy(st.mc["phi_c"], st.phi, count=nc)
        wp.launch(
            _apply_sigmaT_cap_fl_gate_kernel, dim=nc,
            inputs=[
                st.kappa_raw, st.T, st.phi, st.fl, st.mc["kappa_c"],
                wp.float64(cfg.sigma), wp.float64(cfg.dgamma_dT), wp.float64(self.material.T_liq),
                do_sig_t, do_cap_gate, 1, nx, ny, nz,
            ],
            device=_DEV,
        )
        has_cap = 0
        if cfg.sigma > 0.0 and cfg.capillary_theta > 0.0:
            has_cap = 1
            theta_eff = float(cfg.capillary_theta)
            if self.large_dt_stabilize:
                # Mechanism C2 (v6.0): Smoothly ramp Hysing implicit capillary damping above 0.50
                # as dt approaches/exceeds Brackbill capillary wave limit!
                dt_cap = math.sqrt(float(cfg.rho_liquid) * (dx ** 3) / (2.0 * math.pi * float(cfg.sigma)))
                ratio = max(0.0, min(1.0, (float(dt) / max(dt_cap, 1e-12) - 0.45) / 0.55))
                theta_eff = theta_eff + ratio * max(0.0, self.capillary_theta_large_dt - theta_eff)
            hysing_mu_cap_device(st.mesh, st.phi, st.mc["mu_cap_c"], theta_eff, dt, cfg.sigma)
        if st.void_bubble_cond is not None:
            self._bubble_dt_accum += float(dt)
            if step_idx % self.bubble_cond_stride == 0:
                st.void_bubble_cond.update(
                    st.phi, st.T, void_thr,
                    T_boil=float(cfg.T_boil_K), T_liq=float(self.material.T_liq),
                    fl=st.fl, dt=float(self._bubble_dt_accum),
                )
                self._bubble_dt_accum = 0.0
        t2 = time.perf_counter()
        timings["forces"] = timings.get("forces", 0.0) + (t2 - t1)

        # Stage 3A: 100% UNIFIED NEURAL VISCOUS-BRINKMAN-HYSING PREDICTOR (B=3 CUDA Graph, ZERO PCG!)
        self._solve_viscous_unified_gpu(st, dt, has_cap, visc_stats)
        t2b = time.perf_counter()
        timings["viscous_neural"] = timings.get("viscous_neural", 0.0) + (t2b - t2)

        # Stage 3B: 100% UNIFIED NEURAL GFM PRESSURE PROJECTION (do_viscous=False, ZERO MG / ZERO PCG!)
        hook.n_iters = self.k_main
        hook.warm_start = True
        hook.op_tag = "pressure_main"
        run_fused_visc_mg_device(
            st.proj, st.mc, st.geom, dt,
            cfg.rho_liquid, cfg.rho_gas, cfg.mu_liquid, cfg.sigma,
            mu_gas=cfg.mu_gas, projection_rtol=cfg.projection_rtol,
            do_viscous=False, has_drag=1, has_cap=has_cap,
            free_top=cfg.free_top, symmetry=cfg.symmetry,
            viscous_rtol=cfg.viscous_rtol, maxiter=4000,
            open_top_p=st.open_top_p, release_keyhole_damping=True,
            prec_damp_w=st.mc["prec_c"], p_init=None, p_init_resident=True,
            has_mu_field=0, s_div_w=None,
        )
        wp.launch(_unpack_axis_to_3d_kernel, dim=n_ux,
                  inputs=[st.mc["u_f"], st.mc["idx_x"], st.ux, 0, nx, ny, nz, n_ux], device=_DEV)
        wp.launch(_unpack_axis_to_3d_kernel, dim=n_uy,
                  inputs=[st.mc["u_f"], st.mc["idx_y"], st.uy, 1, nx, ny, nz, n_uy], device=_DEV)
        wp.launch(_unpack_axis_to_3d_kernel, dim=n_uz,
                  inputs=[st.mc["u_f"], st.mc["idx_z"], st.uz, 2, nx, ny, nz, n_uz], device=_DEV)
        t3 = time.perf_counter()
        timings["projection_neural"] = timings.get("projection_neural", 0.0) + (t3 - t2b)

        # Active-Zone X-Slab Slicing (zero-copy contiguous views for O(L_pool) VOF + Thermal scaling!)
        x0, x1 = self._compute_active_x_slab(st, float(beam_xy[0]))
        is_slab = (x0 > 0) or (x1 < nx)
        nx_s = x1 - x0
        yz = ny * nz
        nc_s = nx_s * yz
        self._az_fracs.append(float(nx_s) / float(nx))

        if is_slab:
            c0, c1 = x0 * yz, x1 * yz
            ux0, ux1 = x0 * yz, (x1 + 1) * yz
            uy0, uy1 = x0 * (ny + 1) * nz, x1 * (ny + 1) * nz
            uz0, uz1 = x0 * ny * (nz + 1), x1 * ny * (nz + 1)
            fn_s = ((nx_s + 1) * yz, nx_s * (ny + 1) * nz, nx_s * ny * (nz + 1))

            phi_s = phi_w[c0:c1]
            T_s = T_w[c0:c1]
            fl_s = fl_w[c0:c1]
            ux_s = ux_w[ux0:ux1]
            uy_s = uy_w[uy0:uy1]
            uz_s = uz_w[uz0:uz1]
            st_phi_s = st.phi[c0:c1]
            st_T_s = st.T[c0:c1]
            st_fl_s = st.fl[c0:c1]
            st_ux_s = st.ux[ux0:ux1]
            st_uy_s = st.uy[uy0:uy1]
            st_uz_s = st.uz[uz0:uz1]
            carry_s = self._carry_f32[c0:c1]
            tr_ux_s = self._tr_ux[ux0:ux1]
            tr_uy_s = self._tr_uy[uy0:uy1]
            tr_uz_s = self._tr_uz[uz0:uz1]
            mass_s = self._mass_f32[:nc_s]
            phi_prev_s = ft._phi_prev[:nc_s]
            c_ref_s = ft._c_ref[:nc_s]
            phi_a_s = ft._phi_a[:nc_s]
            phi_b_s = ft._phi_b[:nc_s]
            nrm_s = ft._nrm[3 * c0 : 3 * c1]
            alpha_s = ft._alpha[c0:c1]
            area_s = ft._area[c0:c1]
            q_s = ft._q_f32[c0:c1]
            E_a_s = ft._E_a[:nc_s]
            E_b_s = ft._E_b[:nc_s]
            k_c_s = ft._k_c[:nc_s]
            T_a_s = ft._T_a[:nc_s]
            Hm_s = ft._Hm[:nc_s]
            Hg_s = ft._Hg[:nc_s]
            cfl_s = (ft._cfl[0][: fn_s[0]], ft._cfl[1][: fn_s[1]], ft._cfl[2][: fn_s[2]])
        else:
            fn_s = ft._fn
            phi_s, T_s, fl_s = phi_w, T_w, fl_w
            ux_s, uy_s, uz_s = ux_w, uy_w, uz_w
            st_phi_s, st_T_s, st_fl_s = st.phi, st.T, st.fl
            st_ux_s, st_uy_s, st_uz_s = st.ux, st.uy, st.uz
            carry_s = self._carry_f32
            tr_ux_s, tr_uy_s, tr_uz_s = self._tr_ux, self._tr_uy, self._tr_uz
            mass_s = self._mass_f32
            phi_prev_s, c_ref_s = ft._phi_prev, ft._c_ref
            phi_a_s, phi_b_s = ft._phi_a, ft._phi_b
            nrm_s, alpha_s, area_s, q_s = ft._nrm, ft._alpha, ft._area, ft._q_f32
            E_a_s, E_b_s, k_c_s, T_a_s = ft._E_a, ft._E_b, ft._k_c, ft._T_a
            Hm_s, Hg_s = ft._Hm, ft._Hg
            cfl_s = (ft._cfl[0], ft._cfl[1], ft._cfl[2])

        # Stage 4: Exact FP32 WY PLIC VOF + Split MAC Momentum Advection (full or active X-slab!)
        wp.launch(_f64_cast_to_f32_kernel, dim=fn_s[0], inputs=[st_ux_s, ux_s, fn_s[0]], device=_DEV)
        wp.launch(_f64_cast_to_f32_kernel, dim=fn_s[1], inputs=[st_uy_s, uy_s, fn_s[1]], device=_DEV)
        wp.launch(_f64_cast_to_f32_kernel, dim=fn_s[2], inputs=[st_uz_s, uz_s, fn_s[2]], device=_DEV)

        wp.launch(
            _f32_void_cell_vel_kernel, dim=nc_s,
            inputs=[phi_s, ux_s, uy_s, uz_s, carry_s, ny, nz, wp.float32(void_thr)],
            device=_DEV,
        )
        wp.copy(tr_ux_s, ux_s, count=fn_s[0])
        wp.copy(tr_uy_s, uy_s, count=fn_s[1])
        wp.copy(tr_uz_s, uz_s, count=fn_s[2])
        wp.launch(
            _f32_void_transport_faces_kernel, dim=nc_s,
            inputs=[phi_s, carry_s, tr_ux_s, tr_uy_s, tr_uz_s,
                    nx_s, ny, nz, wp.float32(void_thr)],
            device=_DEV,
        )
        wp.copy(ux_s, tr_ux_s, count=fn_s[0])
        wp.copy(uy_s, tr_uy_s, count=fn_s[1])
        wp.copy(uz_s, tr_uz_s, count=fn_s[2])

        self._budget_max.zero_()
        sc = float(dt / dx)
        wp.launch(
            _f32_volume_budget_kernel, dim=nc_s,
            inputs=[tr_ux_s, tr_uy_s, tr_uz_s, self._budget_max,
                    wp.float32(sc), wp.float32(sc), wp.float32(sc), nx_s, ny, nz],
            device=_DEV,
        )
        max_swept = float(wp.to_torch(self._budget_max).item())
        n_vof_sub = min(self.max_vof_sub, max(1, int(math.ceil(max(2.0 * max_swept, max_swept / 0.25)))))
        dt_vof = float(dt) / float(n_vof_sub)

        wp.copy(phi_prev_s, phi_s, count=nc_s)
        wp.launch(_f32_wy_cref_kernel, dim=nc_s, inputs=[phi_prev_s, c_ref_s, nc_s], device=_DEV)
        ft._ensure_slots(n_vof_sub)

        tr_axes = (tr_ux_s, tr_uy_s, tr_uz_s)
        vel_axes = (ux_s, uy_s, uz_s)
        for ax in range(3):
            wp.launch(
                _f32_cfl_face_kernel, dim=fn_s[ax],
                inputs=[tr_axes[ax], cfl_s[ax], wp.float32(dt_vof / dx), ax, nx_s, ny, nz],
                device=_DEV,
            )

        records = []
        p_in = phi_prev_s
        for sub_i in range(n_vof_sub):
            slot = ft._vof_slots[sub_i]
            ao = _WY_ORDERS[ft._wy_counter % 3]
            ft._wy_counter += 1
            if is_slab:
                slot_phi = slot["phi"][:nc_s]
                f_axes = (slot["fx"][: fn_s[0]], slot["fy"][: fn_s[1]], slot["fz"][: fn_s[2]])
            else:
                slot_phi = slot["phi"]
                f_axes = (slot["fx"], slot["fy"], slot["fz"])

            wp.copy(phi_a_s, p_in, count=nc_s)
            pcur = phi_a_s
            pout = phi_b_s
            for step_idx_ax, ax in enumerate(ao):
                if not (sub_i == 0 and step_idx_ax == 0):
                    if self.use_wls_myc_vof:
                        wp.launch(
                            _f32_wls_youngs_normals_and_alpha_kernel, dim=nc_s,
                            inputs=[pcur, nrm_s, alpha_s, nx_s, ny, nz, int(mirror_y), wp.float32(void_thr)],
                            device=_DEV,
                        )
                    else:
                        wp.launch(
                            _f32_youngs_normals_and_alpha_kernel, dim=nc_s,
                            inputs=[pcur, nrm_s, alpha_s, wp.float32(dx), wp.float32(dx), wp.float32(dx),
                                    nx_s, ny, nz, int(mirror_y)],
                            device=_DEV,
                        )
                wp.launch(
                    _f32_plic_flux_kernel, dim=fn_s[ax],
                    inputs=[pcur, nrm_s, alpha_s, cfl_s[ax], f_axes[ax], ax, nx_s, ny, nz],
                    device=_DEV,
                )
                wp.launch(
                    _f32_limit_flux_kernel, dim=nc_s,
                    inputs=[pcur, cfl_s[ax], f_axes[ax], ax, ny, nz],
                    device=_DEV,
                )
                wp.launch(
                    _f32_wy_update_kernel, dim=nc_s,
                    inputs=[pcur, f_axes[ax], cfl_s[ax], c_ref_s, pout, ax, ny, nz],
                    device=_DEV,
                )
                pcur, pout = pout, pcur
            wp.copy(slot_phi, pcur, count=nc_s)
            records.append((slot_phi, f_axes, ao))

            wp.copy(mass_s, p_in, count=nc_s)
            for ax in ao:
                for d_idx, u_comp in enumerate(vel_axes):
                    n_fc = fn_s[d_idx]
                    mac_tmp_s = self._mac_tmp_f32[:n_fc] if is_slab else self._mac_tmp_f32
                    wp.launch(
                        _f32_mac_sweep_kernel, dim=n_fc,
                        inputs=[mass_s, f_axes[ax], u_comp, mac_tmp_s, d_idx, ax, nx_s, ny, nz],
                        device=_DEV,
                    )
                    wp.copy(u_comp, mac_tmp_s, count=n_fc)
                wp.launch(
                    _f32_mass_sweep_kernel, dim=nc_s,
                    inputs=[mass_s, f_axes[ax], ax, ny, nz],
                    device=_DEV,
                )
            p_in = slot_phi
        wp.copy(phi_s, p_in, count=nc_s)
        t4 = time.perf_counter()
        timings["vof"] = timings.get("vof", 0.0) + (t4 - t3)

        # Stage 5: Exact FP32 Thermal (Conduction + Pairwise Metal Contact + Full-dt HK Evap + WY Enthalpy)
        alpha_max = max(ft.k_clamp / max(ft.Cm_ref, 1.0), ft.k_gas / max(ft.Cg, 1.0))
        fo_sum = alpha_max * float(dt) * (3.0 / (dx * dx))
        n_cond_sub = max(1, int(math.ceil(fo_sum / 0.24)))
        dt_cond = float(dt) / float(n_cond_sub)
        inv_h2 = float(1.0 / (dx * dx))

        wp.launch(
            _f32_init_E_k_exact_kernel, dim=nc_s,
            inputs=[
                T_s, phi_prev_s, ft._H_grid_w,
                wp.float32(ft._T0), wp.float32(ft._inv_dT), int(self.material._H_grid.size),
                ft._k_T_w, ft._k_w, int(self.material.k_nodes.size),
                wp.float32(ft.k_clamp), wp.float32(ft.Cg), wp.float32(ft.k_gas),
                E_a_s, k_c_s, T_a_s, nc_s,
            ],
            device=_DEV,
        )
        for sub_c in range(n_cond_sub):
            wp.launch(
                _f32_conduction_substep_exact_kernel, dim=nc_s,
                inputs=[
                    T_a_s, k_c_s, q_s, E_a_s,
                    wp.float32(dt_cond), wp.float32(inv_h2), wp.float32(ft.T_amb),
                    nx_s, ny, nz,
                ],
                device=_DEV,
            )
            wp.launch(
                _f32_E_to_T_exact_kernel, dim=nc_s,
                inputs=[
                    E_a_s, phi_prev_s, ft._H_grid_w, ft._T_grid_w,
                    wp.float32(ft.Cg), T_a_s, nc_s, int(self.material._H_grid.size),
                ],
                device=_DEV,
            )
            axes_ord = (0, 1, 2) if (sub_c % 2 == 0) else (2, 1, 0)
            pars_ord = (0, 1) if (sub_c % 2 == 0) else (1, 0)
            dt_inv_h2 = wp.float32(dt_cond * inv_h2)
            for ax_c in axes_ord:
                for par_c in pars_ord:
                    wp.launch(
                        _f32_void_interface_cond_pair_kernel, dim=nc_s,
                        inputs=[
                            E_a_s, T_a_s, phi_prev_s, k_c_s,
                            ft._H_grid_w, ft._T_grid_w,
                            wp.float32(ft._T0), wp.float32(ft._inv_dT), int(self.material._H_grid.size),
                            ft._k_T_w, ft._k_w, int(self.material.k_nodes.size),
                            wp.float32(ft.k_clamp), wp.float32(ft.Cg), dt_inv_h2,
                            int(ax_c), int(par_c), nx_s, ny, nz,
                        ],
                        device=_DEV,
                    )

        wp.launch(
            _f32_void_evap_implicit_kernel, dim=nc_s,
            inputs=[
                phi_prev_s, area_s, T_a_s, E_a_s, ft._evap_w,
                wp.float32(_EVAP_T_MIN), int(_EVAP_N_TAB),
                ft._H_grid_w, ft._T_grid_w,
                wp.float32(ft._T0), wp.float32(ft._inv_dT), int(self.material._H_grid.size),
                wp.float32(ft.Cg), wp.float32(self.material.T_liq), wp.float32(dt),
                wp.float32(ft.eps_rad), wp.float32(ft.h_conv), wp.float32(ft.T_surr),
                nc_s,
            ],
            device=_DEV,
        )
        T_cur = T_a_s

        E_cur, E_nxt = E_a_s, E_b_s
        wp.copy(phi_a_s, phi_prev_s, count=nc_s)
        p_cur, p_nxt = phi_a_s, phi_b_s
        for phi_end, f_axes, ao in records:
            for ax in ao:
                wp.launch(
                    _f32_build_Hm_Hg_kernel, dim=nc_s,
                    inputs=[
                        T_cur, ft._H_grid_w, wp.float32(ft._T0), wp.float32(ft._inv_dT),
                        int(self.material._H_grid.size), wp.float32(ft.Cg),
                        Hm_s, Hg_s, nc_s,
                    ],
                    device=_DEV,
                )
                wp.launch(
                    _f32_advect_axis_wy_kernel, dim=nc_s,
                    inputs=[
                        E_cur, p_cur, Hm_s, Hg_s,
                        cfl_s[ax], f_axes[ax], c_ref_s,
                        E_nxt, p_nxt, T_cur,
                        ft._H_grid_w, ft._T_grid_w,
                        wp.float32(ft.Cg), int(self.material._H_grid.size),
                        int(ax), nx_s, ny, nz,
                    ],
                    device=_DEV,
                )
                E_cur, E_nxt = E_nxt, E_cur
                p_cur, p_nxt = p_nxt, p_cur
            wp.copy(p_cur, phi_end, count=nc_s)

        wp.copy(T_s, T_cur, count=nc_s)
        wp.launch(
            _f32_post_thermal_update_kernel, dim=nc_s,
            inputs=[
                T_s, fl_s, phi_s,
                wp.float32(self.material.T_sol),
                wp.float32(1.0 / max(float(self.material.T_liq - self.material.T_sol), 1e-6)),
                wp.float32(ft.T_amb), int(ft.n_top_exit), nx_s, ny, nz,
            ],
            device=_DEV,
        )

        # Dual-timescale far-field solid cooling outside active X-slab
        if is_slab:
            self._dt_ff_accum += float(dt)
            if (step_idx + 1) % self.far_field_stride == 0:
                self._flush_far_field_conduction_gpu(st, x0, x1, self._dt_ff_accum)
                self._dt_ff_accum = 0.0
        elif self._dt_ff_accum > 0.0:
            self._dt_ff_accum = 0.0

        t5 = time.perf_counter()
        timings["thermal"] = timings.get("thermal", 0.0) + (t5 - t4)

        wp.launch(_f32_cast_to_f64_kernel, dim=nc_s, inputs=[phi_s, st_phi_s, nc_s], device=_DEV)
        wp.launch(_f32_cast_to_f64_kernel, dim=nc_s, inputs=[T_s, st_T_s, nc_s], device=_DEV)
        wp.launch(_f32_cast_to_f64_kernel, dim=nc_s, inputs=[fl_s, st_fl_s, nc_s], device=_DEV)
        wp.launch(_f32_cast_to_f64_kernel, dim=fn_s[0], inputs=[ux_s, st_ux_s, fn_s[0]], device=_DEV)
        wp.launch(_f32_cast_to_f64_kernel, dim=fn_s[1], inputs=[uy_s, st_uy_s, fn_s[1]], device=_DEV)
        wp.launch(_f32_cast_to_f64_kernel, dim=fn_s[2], inputs=[uz_s, st_uz_s, fn_s[2]], device=_DEV)

        # Stage 6: Unified Neural Remap Projection (same OpCondLinearMG, k_remap!)
        st._update_anchored_solid(self.n_metal, powder_freeze, fl_block_thr)
        if self.k_remap > 0:
            wp.launch(
                _f32_void_cell_vel_kernel, dim=nc_s,
                inputs=[phi_s, ux_s, uy_s, uz_s, carry_s, ny, nz, wp.float32(0.0)],
                device=_DEV,
            )
            hook.n_iters = self.k_remap
            hook.warm_start = False
            hook.op_tag = "pressure_remap"
            st._project_remap(dt, layers, fl_block_thr)
            wp.launch(_f64_cast_to_f32_kernel, dim=fn_s[0], inputs=[st_ux_s, ux_s, fn_s[0]], device=_DEV)
            wp.launch(_f64_cast_to_f32_kernel, dim=fn_s[1], inputs=[st_uy_s, uy_s, fn_s[1]], device=_DEV)
            wp.launch(_f64_cast_to_f32_kernel, dim=fn_s[2], inputs=[st_uz_s, uz_s, fn_s[2]], device=_DEV)
            wp.launch(
                _f32_void_cell_vel_kernel, dim=nc_s,
                inputs=[phi_s, ux_s, uy_s, uz_s, carry_s, ny, nz, wp.float32(void_thr)],
                device=_DEV,
            )
        t6 = time.perf_counter()
        timings["remap_neural"] = timings.get("remap_neural", 0.0) + (t6 - t5)

        rate_vec = torch.stack([
            ft.ux_t[x0 : x1 + 1].abs().amax(),
            ft.uy_t[x0:x1].abs().amax(),
            ft.uz_t[x0:x1].abs().amax(),
        ]).sum()
        return float(rate_vec.item()) / dx

    def rollout_trajectory(
        self,
        snaps: list[dict],
        pw0: np.ndarray,
        cfl_target: float = 0.65,
        dt_max: float = 100.0e-9,
        dt_min: float = 10.0e-9,
        record_long_horizon: bool = False,
        save_snap_indices: set[int] | None = None,
    ) -> dict[str, Any]:
        """Run full closed-loop 100% Unified Elliptic Neural-PISO v5.1 rollout."""
        s0 = snaps[0]
        st = self.escalator._sync_state(s0["phi"], s0["T"], s0["u"], pw0)
        self.ft.sync_from_numpy(s0["phi"], s0["T"], s0["u"], pw0)
        phi_w = wp.from_torch(self.ft.phi_t.view(-1))
        ux_w = wp.from_torch(self.ft.ux_t.view(-1))
        uy_w = wp.from_torch(self.ft.uy_t.view(-1))
        uz_w = wp.from_torch(self.ft.uz_t.view(-1))
        self._carry_f32.zero_()
        self._dt_ff_accum = 0.0
        self._az_fracs = []
        self._cached_planes_f64 = None
        self._bubble_dt_accum = 0.0
        wp.launch(
            _f32_void_cell_vel_kernel, dim=self.nc,
            inputs=[phi_w, ux_w, uy_w, uz_w, self._carry_f32, self.ny, self.nz, wp.float32(0.0)],
            device=_DEV,
        )

        lp = self.laser_params
        dx_um = self.dx * 1e6
        T_liq = float(self.material.T_liq)
        vol0 = float(s0["phi"].sum()) * (self.dx ** 3)
        p_in_domain = (0.5 if self.half_y else 1.0) * max(float(lp.power_w), 1e-12)

        press_stats = NeuralPoissonStats()
        visc_stats = NeuralPoissonStats()
        hook = _UnifiedProjectorHook(
            st.proj,
            self.runner,
            press_stats,
            audit_residual=self.audit_residual,
            res_guard_tol=self.res_guard_tol,
            remap_guard_tol=self.remap_guard_tol,
            res_guard_max_fcg=self.res_guard_max_fcg,
            hard_op_collector=self.hard_op_collector,
        )

        hist_pred: list[dict[str, float]] = []
        long_hist: list[dict[str, float]] = []
        saved_snaps: dict[int, dict[str, Any]] = {}
        timings: dict[str, float] = {}
        n_steps = 0
        t_cur = float(s0["t_s"])
        dt_adapt = min(float(dt_max), 25.0e-9)

        hook.attach()
        try:
            torch.cuda.synchronize()
            t_wall0 = time.perf_counter()
            for i in range(len(snaps) - 1):
                t_end = float(snaps[i + 1]["t_s"])
                bx0 = float(snaps[i]["beam_x_m"])
                t_seg0 = float(snaps[i]["t_s"])
                speed = float(s0["speed_m_s"])
                by = float(s0["beam_y_m"])
                bx_last = bx0

                while t_cur < t_end - 1e-13:
                    dt_step = min(dt_adapt, t_end - t_cur)
                    bx = bx0 + speed * (t_cur - t_seg0)
                    bx_last = bx
                    mom_rate = self._step_unified(st, dt_step, (bx, by), lp, n_steps, hook, visc_stats, timings)
                    t_cur += dt_step
                    n_steps += 1
                    dt_adapt = min(
                        float(dt_max),
                        max(float(dt_min), min(float(cfl_target) / max(mom_rate, 1e-12), 1.35 * dt_step)),
                    )

                if self.use_active_zone and self._dt_ff_accum > 0.0:
                    x0_f, x1_f = self._compute_active_x_slab(st, bx_last)
                    self._flush_far_field_conduction_gpu(st, x0_f, x1_f, self._dt_ff_accum)
                    self._dt_ff_accum = 0.0

                phi_c = self.ft.phi_t.cpu().numpy().astype(np.float32)
                T_c = self.ft.T_t.cpu().numpy().astype(np.float32)
                if record_long_horizon:
                    p_abs = float(wp.to_torch(self.ft._q_f32).sum().item()) * (self.dx ** 3)
                    eta_c = p_abs / p_in_domain
                    tele = compute_long_horizon_telemetry(
                        phi_c, T_c, dx_um, self.n_metal, T_liq, self.half_y, eta_eff=eta_c
                    )
                    tele["t_us"] = float(t_cur * 1e6)
                    tele["step"] = int(n_steps)
                    tele["wall_s"] = float(time.perf_counter() - t_wall0)
                    tele["dv_rel"] = abs(float(phi_c.sum()) * (self.dx ** 3) - vol0) / max(vol0, 1e-30)
                    long_hist.append(tele)
                    hist_pred.append({
                        "D_kh_um": tele["D_kh_um"],
                        "Melt_D_um": tele["Melt_D_um"],
                        "Melt_W_um": tele["Melt_W_um"],
                        "T_max_K": tele["T_max_K"],
                        "metal_vol_cells": tele["metal_vol_cells"],
                    })
                else:
                    hist_pred.append(compute_melt_and_keyhole_metrics(phi_c, T_c, dx_um, self.n_metal, T_liq, self.half_y))
                if save_snap_indices is not None and (i + 1) in save_snap_indices:
                    saved_snaps[i + 1] = {
                        "t_us": float(t_cur * 1e6),
                        "phi": phi_c.copy(),
                        "T": T_c.copy(),
                    }
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t_wall0
        finally:
            hook.detach()

        phi_end = self.ft.phi_t.cpu().numpy().astype(np.float32)
        T_end = self.ft.T_t.cpu().numpy().astype(np.float32)
        vol_end = float(phi_end.sum()) * (self.dx ** 3)
        dv_rel = abs(vol_end - vol0) / max(vol0, 1e-30)

        gt_hist = [
            compute_melt_and_keyhole_metrics(s["phi"], s["T"], dx_um, self.n_metal, T_liq, self.half_y)
            for s in snaps[1:]
        ]
        gt_last = snaps[-1]
        melt_gt = (gt_last["phi"] > 0.5) & (gt_last["T"] >= T_liq)
        melt_pr = (phi_end > 0.5) & (T_end >= T_liq)
        iou = float(np.logical_and(melt_gt, melt_pr).sum()) / max(float(np.logical_or(melt_gt, melt_pr).sum()), 1.0)
        mu = (gt_last["phi"] > 0.5) | (phi_end > 0.5)
        t_rmse = float(np.sqrt(np.mean((T_end[mu] - gt_last["T"][mu]) ** 2)))
        dkh_mae = float(np.mean([abs(p["D_kh_um"] - g["D_kh_um"]) for p, g in zip(hist_pred, gt_hist)]))
        md_mae = float(np.mean([abs(p["Melt_D_um"] - g["Melt_D_um"]) for p, g in zip(hist_pred, gt_hist)]))
        mw_mae = float(np.mean([abs(p["Melt_W_um"] - g["Melt_W_um"]) for p, g in zip(hist_pred, gt_hist)]))

        out = {
            "phi_end": phi_end,
            "T_end": T_end,
            "hist_pred": hist_pred,
            "gt_hist": gt_hist,
            "n_steps": n_steps,
            "wall_s": wall_s,
            "iou": iou,
            "t_rmse_K": t_rmse,
            "dkh_mae_um": dkh_mae,
            "melt_d_mae_um": md_mae,
            "melt_w_mae_um": mw_mae,
            "final_dkh_um": float(hist_pred[-1]["D_kh_um"]),
            "gt_final_dkh_um": float(gt_hist[-1]["D_kh_um"]),
            "final_melt_d_um": float(hist_pred[-1]["Melt_D_um"]),
            "gt_final_melt_d_um": float(gt_hist[-1]["Melt_D_um"]),
            "final_tmax_K": float(T_end.max()),
            "gt_final_tmax_K": float(gt_last["T"].max()),
            "dv_rel": dv_rel,
            "pressure_stats": press_stats.summary(),
            "viscous_stats": visc_stats.summary(),
            "timings_s": timings,
            "n_graphs_captured": len(self.runner._graphs),
            "active_zone_mean_frac": float(np.mean(self._az_fracs)) if self._az_fracs else 1.0,
        }
        if record_long_horizon:
            out["long_horizon_hist"] = long_hist
        if save_snap_indices is not None:
            out["saved_snaps"] = saved_snaps
        if self.hard_op_collector is not None:
            out["hard_op_summary"] = self.hard_op_collector.summary()
        return out
