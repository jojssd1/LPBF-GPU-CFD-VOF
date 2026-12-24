# -*- coding: utf-8 -*-
"""Native NVIDIA Warp projection with the IBF capillary/recoil jump.

CPU/GPU parity is enforced by reusing the same discrete stencil and the same
face_jump logic (including the 0.005/0.01 gas gate and phi-weighted recoil).
Only the linear solve and the face-jump evaluation move to the device.
"""
from __future__ import annotations

import os
import time
import warnings
from typing import Any
from .void_mode import void_mode, void_threshold, check_void_options

import numpy as np

try:
    import warp as wp
    wp.init()
    WARP_AVAILABLE = bool(wp.is_cuda_available())
except Exception:  # pragma: no cover
    wp = None
    WARP_AVAILABLE = False

from .gfm import face_jump
from .operators import divergence, gradient, laplacian, pcg
from .viscous import component_lattice, uniform_geometry

_DEV = "cuda"


@wp.kernel
def _face_jump_kernel(left: wp.array(dtype=wp.int32),
                      right: wp.array(dtype=wp.int32),
                      phi: wp.array(dtype=wp.float64),
                      kappa: wp.array(dtype=wp.float64),
                      prec: wp.array(dtype=wp.float64),
                      jump: wp.array(dtype=wp.float64),
                      sigma: wp.float64,
                      lowphi_gate: int,
                      n_faces: int):
    tid = wp.tid()
    if tid >= n_faces:
        return
    il = left[tid]
    ir = right[tid]
    pl = phi[il]
    pr = phi[ir]
    dphi = pr - pl
    phi_f = wp.float64(0.5) * (pl + pr)
    phi_max = wp.max(pl, pr)
    inside = wp.abs(dphi) > wp.float64(0.02)
    if lowphi_gate != 0:
        if inside and phi_f >= wp.float64(0.02) and phi_max >= wp.float64(0.05):
            pf = (prec[il] * pl + prec[ir] * pr) / wp.max(pl + pr, wp.float64(1e-12))
            kf = wp.float64(0.5) * (kappa[il] + kappa[ir])
            t = wp.clamp((phi_f - wp.float64(0.02)) / wp.float64(0.13), wp.float64(0.0), wp.float64(1.0))
            g = t * t * (wp.float64(3.0) - wp.float64(2.0) * t)
            jump[tid] = g * (sigma * kf + pf) * dphi
        else:
            jump[tid] = wp.float64(0.0)
    else:
        if inside and phi_f >= wp.float64(0.005) and phi_max >= wp.float64(0.01):
            pf = (prec[il] * pl + prec[ir] * pr) / wp.max(pl + pr, wp.float64(1e-12))
            kf = wp.float64(0.5) * (kappa[il] + kappa[ir])
            jump[tid] = (sigma * kf + pf) * dphi
        else:
            jump[tid] = wp.float64(0.0)


@wp.kernel
def _apply7_kernel(p: wp.array(dtype=wp.float64),
                   cx: wp.array(dtype=wp.float64),
                   cy: wp.array(dtype=wp.float64),
                   cz: wp.array(dtype=wp.float64),
                   diag: wp.array(dtype=wp.float64),
                   out: wp.array(dtype=wp.float64),
                   nx: int, ny: int, nz: int):
    idx = wp.tid()
    n = nx * ny * nz
    if idx >= n:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    v = diag[idx] * p[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v -= cx[fi] * p[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v -= cx[fi] * p[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v -= cy[fi] * p[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v -= cy[fi] * p[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v -= cz[fi] * p[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v -= cz[fi] * p[idx + 1]
    out[idx] = v


@wp.kernel
def _zero_kernel(a: wp.array(dtype=wp.float64)):
    a[0] = wp.float64(0.0)


@wp.kernel
def _dot_kernel(a: wp.array(dtype=wp.float64),
                b: wp.array(dtype=wp.float64),
                total: wp.array(dtype=wp.float64),
                n: int):
    i = wp.tid()
    if i < n:
        wp.atomic_add(total, 0, a[i] * b[i])


@wp.kernel
def _precond_kernel(r: wp.array(dtype=wp.float64),
                    inv_diag: wp.array(dtype=wp.float64),
                    z: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        z[i] = inv_diag[i] * r[i]


@wp.kernel
def _update_xr_kernel(x: wp.array(dtype=wp.float64),
                      r: wp.array(dtype=wp.float64),
                      p: wp.array(dtype=wp.float64),
                      ap: wp.array(dtype=wp.float64),
                      alpha: wp.float64, n: int):
    i = wp.tid()
    if i < n:
        x[i] += alpha * p[i]
        r[i] -= alpha * ap[i]


@wp.kernel
def _update_p_kernel(p: wp.array(dtype=wp.float64),
                     z: wp.array(dtype=wp.float64),
                     beta: wp.float64, n: int):
    i = wp.tid()
    if i < n:
        p[i] = z[i] + beta * p[i]


def available() -> bool:
    return WARP_AVAILABLE


def face_jump_warp(mesh, phi, kappa_cell, sigma: float, p_recoil=None) -> np.ndarray:
    """IBF face jump evaluated on the GPU; exact CPU fallback if Warp is absent."""
    if not WARP_AVAILABLE:
        return face_jump(mesh, phi, kappa_cell, sigma, p_recoil=p_recoil)
    p = np.ascontiguousarray(phi, dtype=np.float64)
    k = np.ascontiguousarray(kappa_cell, dtype=np.float64)
    rec = (np.zeros_like(p) if p_recoil is None
           else np.ascontiguousarray(p_recoil, dtype=np.float64))
    left = wp.from_numpy(np.asarray(mesh.left, dtype=np.int32), device=_DEV)
    right = wp.from_numpy(np.asarray(mesh.right, dtype=np.int32), device=_DEV)
    p_wp = wp.from_numpy(p, device=_DEV)
    k_wp = wp.from_numpy(k, device=_DEV)
    rec_wp = wp.from_numpy(rec, device=_DEV)
    out = wp.zeros(mesh.n_faces, dtype=wp.float64, device=_DEV)
    lowphi_gate = 1 if os.environ.get("LPBF_GFM_LOWPHI_GATE", "0").strip() == "1" else 0
    wp.launch(_face_jump_kernel, dim=mesh.n_faces,
              inputs=[left, right, p_wp, k_wp, rec_wp, out,
                      wp.float64(float(sigma)), int(lowphi_gate), int(mesh.n_faces)], device=_DEV)
    return out.numpy()


def _dot(x, y, total, n) -> float:
    wp.launch(_zero_kernel, dim=1, inputs=[total], device=_DEV)
    wp.launch(_dot_kernel, dim=n, inputs=[x, y, total, int(n)], device=_DEV)
    return float(total.numpy()[0])


def _gfm_project_warp_legacy(mesh, u_face, dt, rho_face, jump, rtol: float = 1e-10,
                             maxiter: int = 4000, drag_face=None):
    """Legacy per-iteration-sync Warp PCG (kept as a correctness reference)."""
    if not WARP_AVAILABLE:
        from .gfm import gfm_project
        return gfm_project(mesh, u_face, dt, rho_face, jump, rtol=rtol,
                           maxiter=maxiter, drag_face=drag_face)

    t0 = time.perf_counter()
    u = np.asarray(u_face, dtype=float).copy()
    j = np.asarray(jump, dtype=float)
    rho_eff = np.asarray(rho_face, dtype=float)
    if drag_face is not None:
        rho_eff = rho_eff + dt * np.asarray(drag_face, dtype=float)
    w = mesh.area / mesh.dist / rho_eff

    geom = uniform_geometry(mesh)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    cx = w[component_lattice(mesh, 0, geom)].astype(np.float64)
    cy = w[component_lattice(mesh, 1, geom)].astype(np.float64)
    cz = w[component_lattice(mesh, 2, geom)].astype(np.float64)
    diag = np.zeros(shape, dtype=np.float64)
    diag[:-1, :, :] += cx
    diag[1:, :, :] += cx
    diag[:, :-1, :] += cy
    diag[:, 1:, :] += cy
    diag[:, :, :-1] += cz
    diag[:, :, 1:] += cz

    div_star = divergence(mesh, u)
    n = mesh.n_cells
    cell_jump = (np.bincount(mesh.left, weights=w * j, minlength=n)
                 - np.bincount(mesh.right, weights=w * j, minlength=n))
    b = (-mesh.volume * div_star / dt - cell_jump)
    b = b - b.mean()
    b0 = float(np.linalg.norm(b))
    t_cpu = time.perf_counter() - t0

    t1 = time.perf_counter()
    cx_wp = wp.from_numpy(cx.ravel(), device=_DEV)
    cy_wp = wp.from_numpy(cy.ravel(), device=_DEV)
    cz_wp = wp.from_numpy(cz.ravel(), device=_DEV)
    dg_wp = wp.from_numpy(diag.ravel(), device=_DEV)
    inv_wp = wp.from_numpy((1.0 / np.where(diag.ravel() > 0.0, diag.ravel(), 1.0)), device=_DEV)
    b_wp = wp.from_numpy(b.astype(np.float64), device=_DEV)
    r_wp = wp.from_numpy(b.astype(np.float64).copy(), device=_DEV)
    z_wp = wp.zeros(n, dtype=wp.float64, device=_DEV)
    p_wp = wp.zeros(n, dtype=wp.float64, device=_DEV)
    ap_wp = wp.zeros(n, dtype=wp.float64, device=_DEV)
    x_wp = wp.zeros(n, dtype=wp.float64, device=_DEV)
    total = wp.zeros(1, dtype=wp.float64, device=_DEV)
    t_h2d = time.perf_counter() - t1

    t2 = time.perf_counter()
    nx, ny, nz = shape
    wp.launch(_precond_kernel, dim=n, inputs=[r_wp, inv_wp, z_wp, int(n)], device=_DEV)
    wp.launch(_update_p_kernel, dim=n, inputs=[p_wp, z_wp, wp.float64(1.0), int(n)], device=_DEV)
    rz = _dot(r_wp, z_wp, total, n)
    iters = 0
    residual = 0.0
    if b0 > 0.0:
        for it in range(maxiter):
            wp.launch(_apply7_kernel, dim=n,
                      inputs=[p_wp, cx_wp, cy_wp, cz_wp, dg_wp, ap_wp,
                              int(nx), int(ny), int(nz)], device=_DEV)
            pap = _dot(p_wp, ap_wp, total, n)
            if pap <= 0.0:
                break
            alpha = rz / pap
            wp.launch(_update_xr_kernel, dim=n,
                      inputs=[x_wp, r_wp, p_wp, ap_wp, wp.float64(alpha), int(n)], device=_DEV)
            rr = _dot(r_wp, r_wp, total, n)
            residual = float(np.sqrt(max(rr, 0.0))) / b0
            iters = it + 1
            if residual < rtol:
                break
            wp.launch(_precond_kernel, dim=n, inputs=[r_wp, inv_wp, z_wp, int(n)], device=_DEV)
            rz_new = _dot(r_wp, z_wp, total, n)
            beta = rz_new / max(rz, 1e-300)
            wp.launch(_update_p_kernel, dim=n,
                      inputs=[p_wp, z_wp, wp.float64(beta), int(n)], device=_DEV)
            rz = rz_new
    t_cg = time.perf_counter() - t2

    t3 = time.perf_counter()
    p = x_wp.numpy().copy()
    t_d2h = time.perf_counter() - t3
    p = p - p.mean()

    t4 = time.perf_counter()
    u = u - dt * gradient(mesh, p) / rho_eff + dt * j / (rho_eff * mesh.dist)
    out = {
        "cg_iterations": iters,
        "cg_relative_residual": residual,
        "div_linf": float(np.abs(divergence(mesh, u)).max()),
        "t_assembly_s": t_cpu,
        "t_h2d_s": t_h2d,
        "t_cg_s": t_cg,
        "t_d2h_s": t_d2h,
        "t_copy_s": t_h2d + t_d2h,
    }
    return u, p, out


# ---------------------------------------------------------------------------
# Fast path: FP32 device-resident PCG with CUDA Graph and FP64 refinement.
# ---------------------------------------------------------------------------

@wp.kernel
def _apply7_f32_kernel(p: wp.array(dtype=wp.float32),
                       cx: wp.array(dtype=wp.float32),
                       cy: wp.array(dtype=wp.float32),
                       cz: wp.array(dtype=wp.float32),
                       diag: wp.array(dtype=wp.float32),
                       out: wp.array(dtype=wp.float32),
                       nx: int, ny: int, nz: int):
    idx = wp.tid()
    n = nx * ny * nz
    if idx >= n:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    v = diag[idx] * p[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v -= cx[fi] * p[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v -= cx[fi] * p[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v -= cy[fi] * p[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v -= cy[fi] * p[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v -= cz[fi] * p[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v -= cz[fi] * p[idx + 1]
    out[idx] = v


@wp.kernel
def _dot_f32_to_f64_kernel(a: wp.array(dtype=wp.float32),
                           b: wp.array(dtype=wp.float32),
                           total: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        wp.atomic_add(total, 0, wp.float64(a[i]) * wp.float64(b[i]))


@wp.kernel
def _precond_f32_kernel(r: wp.array(dtype=wp.float32),
                        inv: wp.array(dtype=wp.float32),
                        z: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    if i < n:
        z[i] = inv[i] * r[i]


@wp.kernel
def _r_init_f32_kernel(r: wp.array(dtype=wp.float32),
                       b: wp.array(dtype=wp.float32),
                       ap: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    if i < n:
        r[i] = b[i] - ap[i]


@wp.kernel
def _alpha_f32_kernel(rz: wp.array(dtype=wp.float64),
                      pap: wp.array(dtype=wp.float64),
                      alpha: wp.array(dtype=wp.float32)):
    if pap[0] > wp.float64(1e-300):
        alpha[0] = wp.float32(rz[0] / pap[0])
    else:
        alpha[0] = wp.float32(0.0)


@wp.kernel
def _update_xr_f32_kernel(x: wp.array(dtype=wp.float32),
                          r: wp.array(dtype=wp.float32),
                          p: wp.array(dtype=wp.float32),
                          ap: wp.array(dtype=wp.float32),
                          alpha: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    if i < n:
        a = alpha[0]
        x[i] += a * p[i]
        r[i] -= a * ap[i]


@wp.kernel
def _residual_f32_kernel(rr: wp.array(dtype=wp.float64),
                         b0: wp.array(dtype=wp.float64),
                         res: wp.array(dtype=wp.float64)):
    if not wp.isfinite(rr[0]) or not wp.isfinite(b0[0]) or rr[0] < wp.float64(0.0):
        res[0] = wp.float64(-1.0)
    elif b0[0] > wp.float64(0.0):
        res[0] = wp.sqrt(rr[0]) / b0[0]
    else:
        res[0] = wp.float64(0.0)


@wp.kernel
def _beta_f32_kernel(rz: wp.array(dtype=wp.float64),
                     rz_new: wp.array(dtype=wp.float64),
                     beta: wp.array(dtype=wp.float32),
                     rz_out: wp.array(dtype=wp.float64)):
    if rz[0] > wp.float64(1e-300):
        beta[0] = wp.float32(rz_new[0] / rz[0])
    else:
        beta[0] = wp.float32(0.0)
    rz_out[0] = rz_new[0]


@wp.kernel
def _update_p_f32_kernel(p: wp.array(dtype=wp.float32),
                         z: wp.array(dtype=wp.float32),
                         beta: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    if i < n:
        p[i] = z[i] + beta[0] * p[i]


class _FastProjector:
    """Persistent device arrays + captured 10-iteration PCG graph."""

    def __init__(self, shape, block: int = 10):
        nx, ny, nz = shape
        self.shape = shape
        self.n = nx * ny * nz
        self.block = int(block)
        if self.block < 1:
            raise ValueError("graph-block must be positive")
        dev = _DEV
        f32, f64 = wp.float32, wp.float64
        self.cx = wp.zeros(self.n, dtype=f32, device=dev)
        self.cy = wp.zeros(self.n, dtype=f32, device=dev)
        self.cz = wp.zeros(self.n, dtype=f32, device=dev)
        self.diag = wp.zeros(self.n, dtype=f32, device=dev)
        self.inv = wp.zeros(self.n, dtype=f32, device=dev)
        self.b = wp.zeros(self.n, dtype=f32, device=dev)
        self.x = wp.zeros(self.n, dtype=f32, device=dev)
        self.r = wp.zeros(self.n, dtype=f32, device=dev)
        self.z = wp.zeros(self.n, dtype=f32, device=dev)
        self.p = wp.zeros(self.n, dtype=f32, device=dev)
        self.ap = wp.zeros(self.n, dtype=f32, device=dev)
        self.rz = wp.zeros(1, dtype=f64, device=dev)
        self.pap = wp.zeros(1, dtype=f64, device=dev)
        self.rr = wp.zeros(1, dtype=f64, device=dev)
        self.rz_new = wp.zeros(1, dtype=f64, device=dev)
        self.b0 = wp.zeros(1, dtype=f64, device=dev)
        self.res = wp.zeros(1, dtype=f64, device=dev)
        self.alpha = wp.zeros(1, dtype=f32, device=dev)
        self.beta = wp.zeros(1, dtype=f32, device=dev)
        self.graph = self._capture()

    def _capture(self):
        n, shp = self.n, self.shape
        nx, ny, nz = shp
        with wp.ScopedCapture() as cap:
            for _ in range(self.block):
                wp.launch(_zero_kernel, dim=1, inputs=[self.pap], device=_DEV)
                wp.launch(_zero_kernel, dim=1, inputs=[self.rr], device=_DEV)
                wp.launch(_zero_kernel, dim=1, inputs=[self.rz_new], device=_DEV)
                wp.launch(_apply7_f32_kernel, dim=n,
                          inputs=[self.p, self.cx, self.cy, self.cz, self.diag, self.ap,
                                  int(nx), int(ny), int(nz)], device=_DEV)
                wp.launch(_dot_f32_to_f64_kernel, dim=n,
                          inputs=[self.p, self.ap, self.pap, int(n)], device=_DEV)
                wp.launch(_alpha_f32_kernel, dim=1,
                          inputs=[self.rz, self.pap, self.alpha], device=_DEV)
                wp.launch(_update_xr_f32_kernel, dim=n,
                          inputs=[self.x, self.r, self.p, self.ap, self.alpha, int(n)], device=_DEV)
                wp.launch(_dot_f32_to_f64_kernel, dim=n,
                          inputs=[self.r, self.r, self.rr, int(n)], device=_DEV)
                wp.launch(_residual_f32_kernel, dim=1,
                          inputs=[self.rr, self.b0, self.res], device=_DEV)
                wp.launch(_precond_f32_kernel, dim=n,
                          inputs=[self.r, self.inv, self.z, int(n)], device=_DEV)
                wp.launch(_dot_f32_to_f64_kernel, dim=n,
                          inputs=[self.r, self.z, self.rz_new, int(n)], device=_DEV)
                wp.launch(_beta_f32_kernel, dim=1,
                          inputs=[self.rz, self.rz_new, self.beta, self.rz], device=_DEV)
                wp.launch(_update_p_f32_kernel, dim=n,
                          inputs=[self.p, self.z, self.beta, int(n)], device=_DEV)
        return cap.graph


_FAST_CACHE = {}


def _apply_operator_numpy(p, cx, cy, cz, diag, shape):
    nx, ny, nz = shape
    out = diag * p
    out[:-1, :, :] -= cx * p[1:, :, :]
    out[1:, :, :] -= cx * p[:-1, :, :]
    out[:, :-1, :] -= cy * p[:, 1:, :]
    out[:, 1:, :] -= cy * p[:, :-1, :]
    out[:, :, :-1] -= cz * p[:, :, 1:]
    out[:, :, 1:] -= cz * p[:, :, :-1]
    return out


def gfm_project_warp_graph(mesh, u_face, dt, rho_face, jump, rtol: float = 1e-10,
                           maxiter: int = 4000, drag_face=None, p_init=None,
                           graph_block: int = 10, refinement: int = 2):
    """Fast Warp projection: FP32 PCG graph + FP64 residual refinement."""
    if not WARP_AVAILABLE:
        return _gfm_project_warp_legacy(mesh, u_face, dt, rho_face, jump,
                                        rtol=rtol, maxiter=maxiter, drag_face=drag_face)
    t0 = time.perf_counter()
    u = np.asarray(u_face, dtype=float).copy()
    j = np.asarray(jump, dtype=float)
    rho_eff = np.asarray(rho_face, dtype=float)
    if drag_face is not None:
        rho_eff = rho_eff + dt * np.asarray(drag_face, dtype=float)
    w = mesh.area / mesh.dist / rho_eff
    geom = uniform_geometry(mesh)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    cx = w[component_lattice(mesh, 0, geom)].astype(np.float64)
    cy = w[component_lattice(mesh, 1, geom)].astype(np.float64)
    cz = w[component_lattice(mesh, 2, geom)].astype(np.float64)
    diag = np.zeros(shape, dtype=np.float64)
    diag[:-1, :, :] += cx
    diag[1:, :, :] += cx
    diag[:, :-1, :] += cy
    diag[:, 1:, :] += cy
    diag[:, :, :-1] += cz
    diag[:, :, 1:] += cz

    div_star = divergence(mesh, u)
    n = mesh.n_cells
    cell_jump = (np.bincount(mesh.left, weights=w * j, minlength=n)
                 - np.bincount(mesh.right, weights=w * j, minlength=n))
    b = (-mesh.volume * div_star / dt - cell_jump)
    b = b - b.mean()
    b0 = float(np.linalg.norm(b))
    t_cpu = time.perf_counter() - t0

    key = (shape, int(graph_block))
    fp = _FAST_CACHE.get(key)
    if fp is None:
        fp = _FastProjector(shape, graph_block)
        _FAST_CACHE[key] = fp
    t1 = time.perf_counter()
    for dst, src in ((fp.cx, cx), (fp.cy, cy), (fp.cz, cz), (fp.diag, diag),
                     (fp.b, b), (fp.b0, np.asarray([b0], dtype=np.float64))):
        wp.copy(dst, wp.from_numpy(np.ascontiguousarray(src, dtype=np.float32 if dst.dtype == wp.float32 else np.float64).ravel(), device=_DEV))
    inv = 1.0 / np.where(diag.ravel() > 0.0, diag.ravel(), 1.0)
    wp.copy(fp.inv, wp.from_numpy(inv.astype(np.float32), device=_DEV))
    x0 = (np.zeros(n) if p_init is None else np.asarray(p_init, dtype=float).ravel())
    x0 = x0 - x0.mean()
    wp.copy(fp.x, wp.from_numpy(x0.astype(np.float32), device=_DEV))
    wp.launch(_apply7_f32_kernel, dim=n,
              inputs=[fp.x, fp.cx, fp.cy, fp.cz, fp.diag, fp.ap,
                      int(shape[0]), int(shape[1]), int(shape[2])], device=_DEV)
    wp.launch(_r_init_f32_kernel, dim=n, inputs=[fp.r, fp.b, fp.ap, int(n)], device=_DEV)
    wp.launch(_precond_f32_kernel, dim=n, inputs=[fp.r, fp.inv, fp.z, int(n)], device=_DEV)
    wp.copy(fp.p, fp.z, count=n)
    wp.launch(_zero_kernel, dim=1, inputs=[fp.rz], device=_DEV)
    wp.launch(_dot_f32_to_f64_kernel, dim=n, inputs=[fp.r, fp.z, fp.rz, int(n)], device=_DEV)
    t_h2d = time.perf_counter() - t1

    t2 = time.perf_counter()
    iters = 0
    res = 1.0
    if b0 > 0.0:
        while iters < maxiter:
            wp.capture_launch(fp.graph)
            iters += fp.block
            res = float(fp.res.numpy()[0])
            if not np.isfinite(res) or res < 0:
                raise FloatingPointError("Invalid pressure residual")
            if res < rtol:
                break
    t_cg = time.perf_counter() - t2

    t3 = time.perf_counter()
    p = fp.x.numpy().astype(np.float64).reshape(shape)
    t_d2h = time.perf_counter() - t3

    t4 = time.perf_counter()
    refine_iters = 0
    if b0 > 0.0 and refinement > 0:
        A = laplacian(mesh, mobility=1.0 / rho_eff)
        for _ in range(int(refinement)):
            r64 = b - A @ p.ravel()
            if float(np.linalg.norm(r64)) / b0 <= rtol:
                break
            corr, _, _ = pcg(A, r64, rtol=rtol, maxiter=200)
            p = (p.ravel() + corr).reshape(shape)
            refine_iters += 1
    p = p - p.mean()
    p = p.ravel()
    u = u - dt * gradient(mesh, p) / rho_eff + dt * j / (rho_eff * mesh.dist)
    t_fix = time.perf_counter() - t4

    info = {
        "cg_iterations": iters,
        "cg_relative_residual": res,
        "refine_iterations": refine_iters,
        "div_linf": float(np.abs(divergence(mesh, u)).max()),
        "t_assembly_s": t_cpu,
        "t_h2d_s": t_h2d,
        "t_cg_s": t_cg,
        "t_d2h_s": t_d2h,
        "t_copy_s": t_h2d + t_d2h,
        "t_refine_s": t_fix,
    }
    return u, p, info


def gfm_project_warp(mesh, u_face, dt, rho_face, jump, rtol: float = 1e-10,
                     maxiter: int = 4000, drag_face=None, p_init=None,
                     fast: bool = True, graph_block: int = 10, refinement: int = 2,
                     precision: str = "fp64", precond: str = "jacobi",
                     mg_precision: str = "fp32"):
    """Warp projection with Jacobi or 3-level geometric MG preconditioner."""
    if fast and str(precond).lower() == "mg":
        return gfm_project_warp_mg(mesh, u_face, dt, rho_face, jump,
                                   rtol=rtol, maxiter=maxiter, drag_face=drag_face,
                                   p_init=p_init, graph_block=graph_block,
                                   precision=mg_precision)
    if fast:
        if str(precision).lower() == "fp64":
            return gfm_project_warp_graph64(mesh, u_face, dt, rho_face, jump,
                                            rtol=rtol, maxiter=maxiter,
                                            drag_face=drag_face, p_init=p_init,
                                            graph_block=graph_block)
        return gfm_project_warp_graph(mesh, u_face, dt, rho_face, jump,
                                      rtol=rtol, maxiter=maxiter, drag_face=drag_face,
                                      p_init=p_init, graph_block=graph_block,
                                      refinement=refinement)
    return _gfm_project_warp_legacy(mesh, u_face, dt, rho_face, jump,
                                    rtol=rtol, maxiter=maxiter, drag_face=drag_face)


# ---------------------------------------------------------------------------
# FP64 device-resident graph path (no per-iteration D2H, no host sync).
# ---------------------------------------------------------------------------

@wp.kernel
def _r_init_f64_kernel(r: wp.array(dtype=wp.float64),
                       b: wp.array(dtype=wp.float64),
                       ap: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        r[i] = b[i] - ap[i]


@wp.kernel
def _alpha_f64_kernel(rz: wp.array(dtype=wp.float64),
                      pap: wp.array(dtype=wp.float64),
                      alpha: wp.array(dtype=wp.float64)):
    if pap[0] > wp.float64(1e-300):
        alpha[0] = rz[0] / pap[0]
    else:
        alpha[0] = wp.float64(0.0)


@wp.kernel
def _update_xr_f64_kernel(x: wp.array(dtype=wp.float64),
                          r: wp.array(dtype=wp.float64),
                          p: wp.array(dtype=wp.float64),
                          ap: wp.array(dtype=wp.float64),
                          alpha: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        a = alpha[0]
        x[i] += a * p[i]
        r[i] -= a * ap[i]


@wp.kernel
def _residual_f64_kernel(rr: wp.array(dtype=wp.float64),
                         b0: wp.array(dtype=wp.float64),
                         res: wp.array(dtype=wp.float64)):
    if not wp.isfinite(rr[0]) or not wp.isfinite(b0[0]) or rr[0] < wp.float64(0.0):
        res[0] = wp.float64(-1.0)
    elif b0[0] > wp.float64(0.0):
        res[0] = wp.sqrt(rr[0]) / b0[0]
    else:
        res[0] = wp.float64(0.0)


@wp.kernel
def _beta_f64_kernel(rz: wp.array(dtype=wp.float64),
                     rz_new: wp.array(dtype=wp.float64),
                     beta: wp.array(dtype=wp.float64),
                     rz_out: wp.array(dtype=wp.float64)):
    if rz[0] > wp.float64(1e-300):
        beta[0] = rz_new[0] / rz[0]
    else:
        beta[0] = wp.float64(0.0)
    rz_out[0] = rz_new[0]


@wp.kernel
def _update_p_f64_kernel(p: wp.array(dtype=wp.float64),
                         z: wp.array(dtype=wp.float64),
                         beta: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        p[i] = z[i] + beta[0] * p[i]


class _FastProjector64:
    def __init__(self, shape, block: int = 10):
        nx, ny, nz = shape
        self.shape = shape
        self.n = nx * ny * nz
        self.block = int(block)
        if self.block < 1:
            raise ValueError("graph-block must be positive")
        f = wp.float64
        self.cx = wp.zeros(self.n, dtype=f, device=_DEV)
        self.cy = wp.zeros(self.n, dtype=f, device=_DEV)
        self.cz = wp.zeros(self.n, dtype=f, device=_DEV)
        self.diag = wp.zeros(self.n, dtype=f, device=_DEV)
        self.inv = wp.zeros(self.n, dtype=f, device=_DEV)
        self.b = wp.zeros(self.n, dtype=f, device=_DEV)
        self.x = wp.zeros(self.n, dtype=f, device=_DEV)
        self.r = wp.zeros(self.n, dtype=f, device=_DEV)
        self.z = wp.zeros(self.n, dtype=f, device=_DEV)
        self.p = wp.zeros(self.n, dtype=f, device=_DEV)
        self.ap = wp.zeros(self.n, dtype=f, device=_DEV)
        self.rz = wp.zeros(1, dtype=f, device=_DEV)
        self.pap = wp.zeros(1, dtype=f, device=_DEV)
        self.rr = wp.zeros(1, dtype=f, device=_DEV)
        self.rz_new = wp.zeros(1, dtype=f, device=_DEV)
        self.b0 = wp.zeros(1, dtype=f, device=_DEV)
        self.res = wp.zeros(1, dtype=f, device=_DEV)
        self.alpha = wp.zeros(1, dtype=f, device=_DEV)
        self.beta = wp.zeros(1, dtype=f, device=_DEV)
        self.one = wp.from_numpy(np.asarray([1.0], dtype=np.float64), device=_DEV)
        self.graph = self._capture()

    def _capture(self):
        n, (nx, ny, nz) = self.n, self.shape
        with wp.ScopedCapture() as cap:
            for _ in range(self.block):
                wp.launch(_zero_kernel, dim=1, inputs=[self.pap], device=_DEV)
                wp.launch(_zero_kernel, dim=1, inputs=[self.rr], device=_DEV)
                wp.launch(_zero_kernel, dim=1, inputs=[self.rz_new], device=_DEV)
                wp.launch(_apply7_kernel, dim=n,
                          inputs=[self.p, self.cx, self.cy, self.cz, self.diag, self.ap,
                                  int(nx), int(ny), int(nz)], device=_DEV)
                wp.launch(_dot_kernel, dim=n, inputs=[self.p, self.ap, self.pap, int(n)], device=_DEV)
                wp.launch(_alpha_f64_kernel, dim=1, inputs=[self.rz, self.pap, self.alpha], device=_DEV)
                wp.launch(_update_xr_f64_kernel, dim=n,
                          inputs=[self.x, self.r, self.p, self.ap, self.alpha, int(n)], device=_DEV)
                wp.launch(_dot_kernel, dim=n, inputs=[self.r, self.r, self.rr, int(n)], device=_DEV)
                wp.launch(_residual_f64_kernel, dim=1, inputs=[self.rr, self.b0, self.res], device=_DEV)
                wp.launch(_precond_kernel, dim=n, inputs=[self.r, self.inv, self.z, int(n)], device=_DEV)
                wp.launch(_dot_kernel, dim=n, inputs=[self.r, self.z, self.rz_new, int(n)], device=_DEV)
                wp.launch(_beta_f64_kernel, dim=1,
                          inputs=[self.rz, self.rz_new, self.beta, self.rz], device=_DEV)
                wp.launch(_update_p_f64_kernel, dim=n,
                          inputs=[self.p, self.z, self.beta, int(n)], device=_DEV)
        return cap.graph


_FAST64_CACHE = {}


def gfm_project_warp_graph64(mesh, u_face, dt, rho_face, jump, rtol: float = 1e-10,
                             maxiter: int = 4000, drag_face=None, p_init=None,
                             graph_block: int = 10, refinement: int = 1):
    """FP64 device-resident PCG with CUDA Graph and warm start."""
    if not WARP_AVAILABLE:
        return _gfm_project_warp_legacy(mesh, u_face, dt, rho_face, jump,
                                        rtol=rtol, maxiter=maxiter, drag_face=drag_face)
    t0 = time.perf_counter()
    u = np.asarray(u_face, dtype=float).copy()
    j = np.asarray(jump, dtype=float)
    rho_eff = np.asarray(rho_face, dtype=float)
    if drag_face is not None:
        rho_eff = rho_eff + dt * np.asarray(drag_face, dtype=float)
    w = mesh.area / mesh.dist / rho_eff
    geom = uniform_geometry(mesh)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    cx = w[component_lattice(mesh, 0, geom)].astype(np.float64)
    cy = w[component_lattice(mesh, 1, geom)].astype(np.float64)
    cz = w[component_lattice(mesh, 2, geom)].astype(np.float64)
    diag = np.zeros(shape, dtype=np.float64)
    diag[:-1, :, :] += cx
    diag[1:, :, :] += cx
    diag[:, :-1, :] += cy
    diag[:, 1:, :] += cy
    diag[:, :, :-1] += cz
    diag[:, :, 1:] += cz
    div_star = divergence(mesh, u)
    n = mesh.n_cells
    cell_jump = (np.bincount(mesh.left, weights=w * j, minlength=n)
                 - np.bincount(mesh.right, weights=w * j, minlength=n))
    b = (-mesh.volume * div_star / dt - cell_jump)
    b = b - b.mean()
    b0 = float(np.linalg.norm(b))
    t_cpu = time.perf_counter() - t0

    key = (shape, int(graph_block))
    fp = _FAST64_CACHE.get(key)
    if fp is None:
        fp = _FastProjector64(shape, graph_block)
        _FAST64_CACHE[key] = fp
    t1 = time.perf_counter()
    for dst, src in ((fp.cx, cx), (fp.cy, cy), (fp.cz, cz), (fp.diag, diag),
                     (fp.b, b), (fp.b0, np.asarray([b0], dtype=np.float64))):
        wp.copy(dst, wp.from_numpy(np.ascontiguousarray(src).ravel(), device=_DEV))
    wp.copy(fp.inv, wp.from_numpy((1.0 / np.where(diag.ravel() > 0.0, diag.ravel(), 1.0)).astype(np.float64), device=_DEV))
    x0 = (np.zeros(n) if p_init is None else np.asarray(p_init, dtype=float).ravel())
    x0 = x0 - x0.mean()
    wp.copy(fp.x, wp.from_numpy(x0.astype(np.float64), device=_DEV))
    wp.launch(_apply7_kernel, dim=n,
              inputs=[fp.x, fp.cx, fp.cy, fp.cz, fp.diag, fp.ap,
                      int(shape[0]), int(shape[1]), int(shape[2])], device=_DEV)
    wp.launch(_r_init_f64_kernel, dim=n, inputs=[fp.r, fp.b, fp.ap, int(n)], device=_DEV)
    wp.launch(_precond_kernel, dim=n, inputs=[fp.r, fp.inv, fp.z, int(n)], device=_DEV)
    wp.copy(fp.p, fp.z, count=n)
    wp.launch(_zero_kernel, dim=1, inputs=[fp.rz], device=_DEV)
    wp.launch(_dot_kernel, dim=n, inputs=[fp.r, fp.z, fp.rz, int(n)], device=_DEV)
    t_h2d = time.perf_counter() - t1

    t2 = time.perf_counter()
    iters = 0
    res = 1.0
    if b0 > 0.0:
        while iters < maxiter:
            wp.capture_launch(fp.graph)
            iters += fp.block
            res = float(fp.res.numpy()[0])
            if not np.isfinite(res) or res < 0:
                raise FloatingPointError("Invalid pressure residual")
            if res < rtol:
                break
    t_cg = time.perf_counter() - t2

    t3 = time.perf_counter()
    p = fp.x.numpy().astype(np.float64).copy()
    t_d2h = time.perf_counter() - t3
    p = p - p.mean()

    t4 = time.perf_counter()
    refine_iters = 0
    if b0 > 0.0 and refinement > 0:
        A = laplacian(mesh, mobility=1.0 / rho_eff)
        for _ in range(int(refinement)):
            r64 = b - A @ p
            if float(np.linalg.norm(r64)) / b0 <= 1e-12:
                break
            corr, _, _ = pcg(A, r64, rtol=1e-12, maxiter=100)
            p += corr
            p -= p.mean()
            refine_iters += 1
    u = u - dt * gradient(mesh, p) / rho_eff + dt * j / (rho_eff * mesh.dist)
    t_fix = time.perf_counter() - t4
    info = {
        "cg_iterations": iters,
        "cg_relative_residual": res,
        "refine_iterations": refine_iters,
        "div_linf": float(np.abs(divergence(mesh, u)).max()),
        "t_assembly_s": t_cpu,
        "t_h2d_s": t_h2d,
        "t_cg_s": t_cg,
        "t_d2h_s": t_d2h,
        "t_copy_s": t_h2d + t_d2h,
        "t_refine_s": t_fix,
    }
    return u, p, info


# ---------------------------------------------------------------------------
# 3-level geometric multigrid-preconditioned CG (MG-PCG), Warp native.
# ---------------------------------------------------------------------------

@wp.kernel
def _mg_rbgs_f64(x: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
                 cx: wp.array(dtype=wp.float64), cy: wp.array(dtype=wp.float64),
                 cz: wp.array(dtype=wp.float64), diag: wp.array(dtype=wp.float64),
                 omega: wp.float64, color: int, nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    if ((i + j + k) & 1) != color:
        return
    v = b[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v += cx[fi] * x[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v += cx[fi] * x[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v += cy[fi] * x[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v += cy[fi] * x[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v += cz[fi] * x[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v += cz[fi] * x[idx + 1]
    d = diag[idx]
    if d > 0.0:
        x[idx] += omega * (v / d - x[idx])


@wp.kernel
def _mg_rbgs_f32(x: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32),
                 cx: wp.array(dtype=wp.float32), cy: wp.array(dtype=wp.float32),
                 cz: wp.array(dtype=wp.float32), diag: wp.array(dtype=wp.float32),
                 omega: wp.float32, color: int, nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    if ((i + j + k) & 1) != color:
        return
    v = b[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v += cx[fi] * x[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v += cx[fi] * x[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v += cy[fi] * x[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v += cy[fi] * x[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v += cz[fi] * x[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v += cz[fi] * x[idx + 1]
    d = diag[idx]
    if d > wp.float32(0.0):
        x[idx] += omega * (v / d - x[idx])


@wp.kernel
def _mg_residual_f64(r: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
                     x: wp.array(dtype=wp.float64), cx: wp.array(dtype=wp.float64),
                     cy: wp.array(dtype=wp.float64), cz: wp.array(dtype=wp.float64),
                     diag: wp.array(dtype=wp.float64), nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    v = diag[idx] * x[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v -= cx[fi] * x[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v -= cx[fi] * x[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v -= cy[fi] * x[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v -= cy[fi] * x[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v -= cz[fi] * x[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v -= cz[fi] * x[idx + 1]
    r[idx] = b[idx] - v


@wp.kernel
def _mg_residual_f32(r: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32),
                     x: wp.array(dtype=wp.float32), cx: wp.array(dtype=wp.float32),
                     cy: wp.array(dtype=wp.float32), cz: wp.array(dtype=wp.float32),
                     diag: wp.array(dtype=wp.float32), nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    v = diag[idx] * x[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v -= cx[fi] * x[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v -= cx[fi] * x[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v -= cy[fi] * x[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v -= cy[fi] * x[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v -= cz[fi] * x[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v -= cz[fi] * x[idx + 1]
    r[idx] = b[idx] - v


@wp.kernel
def _mg_restrict_f64(fine: wp.array(dtype=wp.float64), coarse: wp.array(dtype=wp.float64),
                     nx: int, ny: int, nz: int):
    idx = wp.tid()
    cn = (nx / 2) * (ny / 2) * (nz / 2)
    if idx >= cn:
        return
    i = idx / ((ny / 2) * (nz / 2))
    rem = idx - i * (ny / 2) * (nz / 2)
    j = rem / (nz / 2)
    k = rem - j * (nz / 2)
    base = ((2 * i) * ny + (2 * j)) * nz + (2 * k)
    s = fine[base] + fine[base + 1] + fine[base + nz] + fine[base + nz + 1]
    s += fine[base + ny * nz] + fine[base + ny * nz + 1]
    s += fine[base + ny * nz + nz] + fine[base + ny * nz + nz + 1]
    coarse[idx] = s


@wp.kernel
def _mg_restrict_f32(fine: wp.array(dtype=wp.float32), coarse: wp.array(dtype=wp.float32),
                     nx: int, ny: int, nz: int):
    idx = wp.tid()
    cn = (nx / 2) * (ny / 2) * (nz / 2)
    if idx >= cn:
        return
    i = idx / ((ny / 2) * (nz / 2))
    rem = idx - i * (ny / 2) * (nz / 2)
    j = rem / (nz / 2)
    k = rem - j * (nz / 2)
    base = ((2 * i) * ny + (2 * j)) * nz + (2 * k)
    s = fine[base] + fine[base + 1] + fine[base + nz] + fine[base + nz + 1]
    s += fine[base + ny * nz] + fine[base + ny * nz + 1]
    s += fine[base + ny * nz + nz] + fine[base + ny * nz + nz + 1]
    coarse[idx] = s


@wp.kernel
def _mg_prolong_f64(fine: wp.array(dtype=wp.float64), coarse: wp.array(dtype=wp.float64),
                    nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    ci = ((i / 2) * (ny / 2) + (j / 2)) * (nz / 2) + (k / 2)
    fine[idx] += coarse[ci]


@wp.kernel
def _mg_prolong_f32(fine: wp.array(dtype=wp.float32), coarse: wp.array(dtype=wp.float32),
                    nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    ci = ((i / 2) * (ny / 2) + (j / 2)) * (nz / 2) + (k / 2)
    fine[idx] += coarse[ci]


@wp.kernel
def _mg_sum_f64(a: wp.array(dtype=wp.float64), total: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        wp.atomic_add(total, 0, a[i])


@wp.kernel
def _mg_sum_f32(a: wp.array(dtype=wp.float32), total: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        wp.atomic_add(total, 0, wp.float64(a[i]))


@wp.kernel
def _mg_submean_f64(a: wp.array(dtype=wp.float64), mean: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        a[i] -= mean[0]


@wp.kernel
def _mg_submean_f32(a: wp.array(dtype=wp.float32), mean: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        a[i] -= wp.float32(mean[0])


@wp.kernel
def _copy_f64_to_f32_kernel(dst: wp.array(dtype=wp.float32),
                            src: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        dst[i] = wp.float32(src[i])


@wp.kernel
def _dot_f64_f32_kernel(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float32),
                        total: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        wp.atomic_add(total, 0, a[i] * wp.float64(b[i]))


@wp.kernel
def _copy_f32_to_f64_kernel(dst: wp.array(dtype=wp.float64),
                            src: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    if i < n:
        dst[i] = wp.float64(src[i])


@wp.kernel
def _update_p_mixed_kernel(p: wp.array(dtype=wp.float64),
                           z: wp.array(dtype=wp.float32),
                           beta: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        p[i] = wp.float64(z[i]) + beta[0] * p[i]


def _mg_diag_from_cond(cx, cy, cz, shape):
    d = np.zeros(shape, dtype=np.float64)
    d[:-1, :, :] += cx
    d[1:, :, :] += cx
    d[:, :-1, :] += cy
    d[:, 1:, :] += cy
    d[:, :, :-1] += cz
    d[:, :, 1:] += cz
    return d


def _mg_coarsen_cond(cx, cy, cz):
    if min(cx.shape) < 2 or min(cy.shape) < 2 or min(cz.shape) < 2:
        return None
    if any(s % 2 for s in cx.shape[1:]) or (cx.shape[0] + 1) % 2:
        return None
    nx, ny, nz = cx.shape[0] + 1, cx.shape[1], cx.shape[2]
    # Exact Galerkin: R = P^T (8-cell sum), P = constant, so each coarse
    # face conductance is the direct sum of the 4 corresponding fine faces.
    cx2 = cx[1:-1:2].reshape(nx // 2 - 1, ny // 2, 2, nz // 2, 2).sum(axis=(2, 4))
    cy2 = cy[:, 1:-1:2, :].reshape(nx // 2, 2, ny // 2 - 1, nz // 2, 2).sum(axis=(1, 4))
    cz2 = cz[:, :, 1:-1:2].reshape(nx // 2, 2, ny // 2, 2, nz // 2 - 1).sum(axis=(1, 3))
    return cx2, cy2, cz2, (nx // 2, ny // 2, nz // 2)



_RED_THREADS = 1024


@wp.kernel
def _dot_reduce_p1_f64(a: wp.array(dtype=wp.float64),
                       b: wp.array(dtype=wp.float64),
                       partial: wp.array(dtype=wp.float64),
                       n: int, n_red: int):
    tid = wp.tid()
    acc = wp.float64(0.0)
    idx = tid
    while idx < n:
        acc += a[idx] * b[idx]
        idx += n_red
    partial[tid] = acc


@wp.kernel
def _dot_reduce_p1_f64_f32(a: wp.array(dtype=wp.float64),
                           b: wp.array(dtype=wp.float32),
                           partial: wp.array(dtype=wp.float64),
                           n: int, n_red: int):
    tid = wp.tid()
    acc = wp.float64(0.0)
    idx = tid
    while idx < n:
        acc += a[idx] * wp.float64(b[idx])
        idx += n_red
    partial[tid] = acc


@wp.kernel
def _sum_reduce_p1_f64(a: wp.array(dtype=wp.float64),
                       partial: wp.array(dtype=wp.float64),
                       n: int, n_red: int):
    tid = wp.tid()
    acc = wp.float64(0.0)
    idx = tid
    while idx < n:
        acc += a[idx]
        idx += n_red
    partial[tid] = acc


@wp.kernel
def _sum_reduce_p1_f32(a: wp.array(dtype=wp.float32),
                       partial: wp.array(dtype=wp.float64),
                       n: int, n_red: int):
    tid = wp.tid()
    acc = wp.float64(0.0)
    idx = tid
    while idx < n:
        acc += wp.float64(a[idx])
        idx += n_red
    partial[tid] = acc


@wp.kernel
def _reduce_p2_f64(partial: wp.array(dtype=wp.float64),
                   total: wp.array(dtype=wp.float64),
                   n_red: int):
    if wp.tid() == 0:
        acc = wp.float64(0.0)
        for i in range(n_red):
            acc += partial[i]
        total[0] = acc


@wp.kernel
def _mg_diag_f64_kernel(cx: wp.array(dtype=wp.float64),
                        cy: wp.array(dtype=wp.float64),
                        cz: wp.array(dtype=wp.float64),
                        diag: wp.array(dtype=wp.float64),
                        nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    d = wp.float64(0.0)
    if i > 0:
        d += cx[(i - 1) * ny * nz + j * nz + k]
    if i < nx - 1:
        d += cx[i * ny * nz + j * nz + k]
    if j > 0:
        d += cy[i * (ny - 1) * nz + (j - 1) * nz + k]
    if j < ny - 1:
        d += cy[i * (ny - 1) * nz + j * nz + k]
    if k > 0:
        d += cz[(i * ny + j) * (nz - 1) + (k - 1)]
    if k < nz - 1:
        d += cz[(i * ny + j) * (nz - 1) + k]
    if d <= wp.float64(0.0):
        d = wp.float64(1.0)
    diag[idx] = d


@wp.kernel
def _mg_diag_f32_kernel(cx: wp.array(dtype=wp.float32),
                        cy: wp.array(dtype=wp.float32),
                        cz: wp.array(dtype=wp.float32),
                        diag: wp.array(dtype=wp.float32),
                        nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    d = wp.float32(0.0)
    if i > 0:
        d += cx[(i - 1) * ny * nz + j * nz + k]
    if i < nx - 1:
        d += cx[i * ny * nz + j * nz + k]
    if j > 0:
        d += cy[i * (ny - 1) * nz + (j - 1) * nz + k]
    if j < ny - 1:
        d += cy[i * (ny - 1) * nz + j * nz + k]
    if k > 0:
        d += cz[(i * ny + j) * (nz - 1) + (k - 1)]
    if k < nz - 1:
        d += cz[(i * ny + j) * (nz - 1) + k]
    if d <= wp.float32(0.0):
        d = wp.float32(1.0)
    diag[idx] = d


@wp.kernel
def _galerkin_diag(cx: wp.array(dtype=Any), cy: wp.array(dtype=Any), cz: wp.array(dtype=Any),
                   diag: wp.array(dtype=Any), out: wp.array(dtype=Any), ny: int, nz: int):
    # Diagonal of P^T A P for piecewise constant 2x2x2 aggregation.
    # Internal edges appear twice on the diagonal, eliminated boundary edges once.
    q = wp.tid()
    i = 2 * (q / ((ny / 2) * (nz / 2)))
    j = 2 * ((q / (nz / 2)) % (ny / 2))
    k = 2 * (q % (nz / 2))
    base = (i * ny + j) * nz + k
    total = diag[base] - diag[base]
    for a in range(2):
        for b in range(2):
            u = base + a * ny * nz + b * nz
            total += diag[u] + diag[u + 1]
            internal = cx[base + a * nz + b] + cy[((i + a) * (ny - 1) + j) * nz + k + b]
            internal += cz[((i + a) * ny + j + b) * (nz - 1) + k]
            total -= internal + internal
    out[q] = total


@wp.kernel
def _mg_coarsen_cx_f64(cx_f: wp.array(dtype=wp.float64),
                       cx_c: wp.array(dtype=wp.float64),
                       nx: int, ny: int, nz: int):
    idx = wp.tid()
    cnx = nx / 2 - 1
    cny = ny / 2
    cnz = nz / 2
    if idx >= cnx * cny * cnz:
        return
    ci = idx / (cny * cnz)
    rem = idx - ci * cny * cnz
    cj = rem / cnz
    ck = rem - cj * cnz
    fi = 2 * ci + 1
    fj = 2 * cj
    fk = 2 * ck
    base = (fi * ny + fj) * nz + fk
    cx_c[idx] = (cx_f[base] + cx_f[base + 1]
                 + cx_f[base + nz] + cx_f[base + nz + 1])


@wp.kernel
def _mg_coarsen_cy_f64(cy_f: wp.array(dtype=wp.float64),
                       cy_c: wp.array(dtype=wp.float64),
                       nx: int, ny: int, nz: int):
    idx = wp.tid()
    cnx = nx / 2
    cny = ny / 2 - 1
    cnz = nz / 2
    if idx >= cnx * cny * cnz:
        return
    ci = idx / (cny * cnz)
    rem = idx - ci * cny * cnz
    cj = rem / cnz
    ck = rem - cj * cnz
    fi = 2 * ci
    fj = 2 * cj + 1
    fk = 2 * ck
    ny1 = ny - 1
    b0 = (fi * ny1 + fj) * nz + fk
    b1 = ((fi + 1) * ny1 + fj) * nz + fk
    cy_c[idx] = cy_f[b0] + cy_f[b0 + 1] + cy_f[b1] + cy_f[b1 + 1]


@wp.kernel
def _mg_coarsen_cz_f64(cz_f: wp.array(dtype=wp.float64),
                       cz_c: wp.array(dtype=wp.float64),
                       nx: int, ny: int, nz: int):
    idx = wp.tid()
    cnx = nx / 2
    cny = ny / 2
    cnz = nz / 2 - 1
    if idx >= cnx * cny * cnz:
        return
    ci = idx / (cny * cnz)
    rem = idx - ci * cny * cnz
    cj = rem / cnz
    ck = rem - cj * cnz
    fi = 2 * ci
    fj = 2 * cj
    fk = 2 * ck + 1
    nz1 = nz - 1
    b00 = (fi * ny + fj) * nz1 + fk
    b01 = (fi * ny + (fj + 1)) * nz1 + fk
    b10 = ((fi + 1) * ny + fj) * nz1 + fk
    b11 = ((fi + 1) * ny + (fj + 1)) * nz1 + fk
    cz_c[idx] = cz_f[b00] + cz_f[b01] + cz_f[b10] + cz_f[b11]


@wp.kernel
def _mg_coarsen_cx_f32(cx_f: wp.array(dtype=wp.float32),
                       cx_c: wp.array(dtype=wp.float32),
                       nx: int, ny: int, nz: int):
    idx = wp.tid()
    cnx = nx / 2 - 1
    cny = ny / 2
    cnz = nz / 2
    if idx >= cnx * cny * cnz:
        return
    ci = idx / (cny * cnz)
    rem = idx - ci * cny * cnz
    cj = rem / cnz
    ck = rem - cj * cnz
    fi = 2 * ci + 1
    fj = 2 * cj
    fk = 2 * ck
    base = (fi * ny + fj) * nz + fk
    cx_c[idx] = (cx_f[base] + cx_f[base + 1]
                 + cx_f[base + nz] + cx_f[base + nz + 1])


@wp.kernel
def _mg_coarsen_cy_f32(cy_f: wp.array(dtype=wp.float32),
                       cy_c: wp.array(dtype=wp.float32),
                       nx: int, ny: int, nz: int):
    idx = wp.tid()
    cnx = nx / 2
    cny = ny / 2 - 1
    cnz = nz / 2
    if idx >= cnx * cny * cnz:
        return
    ci = idx / (cny * cnz)
    rem = idx - ci * cny * cnz
    cj = rem / cnz
    ck = rem - cj * cnz
    fi = 2 * ci
    fj = 2 * cj + 1
    fk = 2 * ck
    ny1 = ny - 1
    b0 = (fi * ny1 + fj) * nz + fk
    b1 = ((fi + 1) * ny1 + fj) * nz + fk
    cy_c[idx] = cy_f[b0] + cy_f[b0 + 1] + cy_f[b1] + cy_f[b1 + 1]


@wp.kernel
def _mg_coarsen_cz_f32(cz_f: wp.array(dtype=wp.float32),
                       cz_c: wp.array(dtype=wp.float32),
                       nx: int, ny: int, nz: int):
    idx = wp.tid()
    cnx = nx / 2
    cny = ny / 2
    cnz = nz / 2 - 1
    if idx >= cnx * cny * cnz:
        return
    ci = idx / (cny * cnz)
    rem = idx - ci * cny * cnz
    cj = rem / cnz
    ck = rem - cj * cnz
    fi = 2 * ci
    fj = 2 * cj
    fk = 2 * ck + 1
    nz1 = nz - 1
    b00 = (fi * ny + fj) * nz1 + fk
    b01 = (fi * ny + (fj + 1)) * nz1 + fk
    b10 = ((fi + 1) * ny + fj) * nz1 + fk
    b11 = ((fi + 1) * ny + (fj + 1)) * nz1 + fk
    cz_c[idx] = cz_f[b00] + cz_f[b01] + cz_f[b10] + cz_f[b11]



@wp.kernel
def _mg_face_prep_kernel(rho_face: wp.array(dtype=wp.float64),
                         drag_face: wp.array(dtype=wp.float64),
                         area: wp.array(dtype=wp.float64),
                         dist: wp.array(dtype=wp.float64),
                         rho_eff: wp.array(dtype=wp.float64),
                         w: wp.array(dtype=wp.float64),
                         dt: wp.float64,
                         has_drag: int,
                         n_faces: int):
    f = wp.tid()
    if f >= n_faces:
        return
    re = rho_face[f]
    if has_drag != 0:
        re = re + dt * drag_face[f]
    rho_eff[f] = re
    w[f] = area[f] / (dist[f] * re)


@wp.kernel
def _mg_gather_face_f64(src: wp.array(dtype=wp.float64),
                        indices: wp.array(dtype=wp.int32),
                        dst: wp.array(dtype=wp.float64),
                        n: int):
    i = wp.tid()
    if i < n:
        dst[i] = src[indices[i]]


@wp.kernel
def _mg_build_rhs_diag_kernel(u_face: wp.array(dtype=wp.float64),
                              jump: wp.array(dtype=wp.float64),
                              w: wp.array(dtype=wp.float64),
                              area: wp.array(dtype=wp.float64),
                              idx_x: wp.array(dtype=wp.int32),
                              idx_y: wp.array(dtype=wp.int32),
                              idx_z: wp.array(dtype=wp.int32),
                              diag: wp.array(dtype=wp.float64),
                              b: wp.array(dtype=wp.float64),
                              inv_dt: wp.float64,
                              nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    vd = wp.float64(0.0)
    cj = wp.float64(0.0)
    dg = wp.float64(0.0)
    if i > 0:
        f = idx_x[(i - 1) * ny * nz + j * nz + k]
        wf = w[f]
        vd -= area[f] * u_face[f]
        cj -= wf * jump[f]
        dg += wf
    if i < nx - 1:
        f = idx_x[i * ny * nz + j * nz + k]
        wf = w[f]
        vd += area[f] * u_face[f]
        cj += wf * jump[f]
        dg += wf
    if j > 0:
        f = idx_y[i * (ny - 1) * nz + (j - 1) * nz + k]
        wf = w[f]
        vd -= area[f] * u_face[f]
        cj -= wf * jump[f]
        dg += wf
    if j < ny - 1:
        f = idx_y[i * (ny - 1) * nz + j * nz + k]
        wf = w[f]
        vd += area[f] * u_face[f]
        cj += wf * jump[f]
        dg += wf
    if k > 0:
        f = idx_z[(i * ny + j) * (nz - 1) + (k - 1)]
        wf = w[f]
        vd -= area[f] * u_face[f]
        cj -= wf * jump[f]
        dg += wf
    if k < nz - 1:
        f = idx_z[(i * ny + j) * (nz - 1) + k]
        wf = w[f]
        vd += area[f] * u_face[f]
        cj += wf * jump[f]
        dg += wf
    diag[idx] = dg
    b[idx] = -vd * inv_dt - cj


@wp.kernel
def _mg_add_div_sink_rhs_kernel(b: wp.array(dtype=wp.float64),
                                s_div: wp.array(dtype=wp.float64),
                                vol_over_dt: wp.float64,
                                n: int):
    idx = wp.tid()
    if idx < n:
        sd = s_div[idx]
        if sd != wp.float64(0.0):
            b[idx] = b[idx] + sd * vol_over_dt


@wp.kernel
def _mg_void_zero_offdiag_kernel(phi: wp.array(dtype=wp.float64),
                                 c_axis: wp.array(dtype=wp.float64),
                                 phi_thr: wp.float64,
                                 axis: int,
                                 nx: int, ny: int, nz: int):
    """Symmetric Dirichlet p=0 elimination on metal-void and void-void faces."""
    t = wp.tid()
    s = ny * nz
    il = int(0)
    ir = int(0)
    if axis == 0:
        if t >= (nx - 1) * ny * nz:
            return
        i = t / s
        rem = t - i * s
        j = rem / nz
        k = rem - j * nz
        il = i * s + j * nz + k
        ir = (i + 1) * s + j * nz + k
    elif axis == 1:
        sy = (ny - 1) * nz
        if t >= nx * sy:
            return
        i = t / sy
        rem = t - i * sy
        j = rem / nz
        k = rem - j * nz
        il = i * s + j * nz + k
        ir = i * s + (j + 1) * nz + k
    else:
        if t >= nx * ny * (nz - 1):
            return
        ij = t / (nz - 1)
        k = t - ij * (nz - 1)
        il = ij * nz + k
        ir = ij * nz + (k + 1)
    if phi[il] < phi_thr:
        c_axis[t] = wp.float64(0.0)
    elif phi[ir] < phi_thr:
        c_axis[t] = wp.float64(0.0)


@wp.kernel
def _mg_void_diag_rhs_kernel(phi: wp.array(dtype=wp.float64),
                             diag: wp.array(dtype=wp.float64),
                             b: wp.array(dtype=wp.float64),
                             p_x: wp.array(dtype=wp.float64),
                             diag_scale: wp.float64,
                             phi_thr: wp.float64,
                             n: int):
    idx = wp.tid()
    if idx < n:
        if phi[idx] < phi_thr or diag[idx] <= wp.float64(0.0):
            diag[idx] = diag_scale
            b[idx] = wp.float64(0.0)
            p_x[idx] = wp.float64(0.0)


@wp.kernel
def _mg_void_diag_rhs_sink_kernel(phi: wp.array(dtype=wp.float64),
                                  diag: wp.array(dtype=wp.float64),
                                  b: wp.array(dtype=wp.float64),
                                  p_x: wp.array(dtype=wp.float64),
                                  s_div: wp.array(dtype=wp.float64),
                                  diag_scale: wp.float64,
                                  phi_thr: wp.float64,
                                  n: int):
    """Decouple void and all-blocked solid rows, also clearing s_div on decoupled rows."""
    idx = wp.tid()
    if idx < n:
        if phi[idx] < phi_thr or diag[idx] <= wp.float64(0.0):
            diag[idx] = diag_scale
            b[idx] = wp.float64(0.0)
            p_x[idx] = wp.float64(0.0)
            s_div[idx] = wp.float64(0.0)


@wp.kernel
def _mg_void_face_prep_kernel(blocked: wp.array(dtype=wp.int32),
                              u: wp.array(dtype=wp.float64),
                              phi: wp.array(dtype=wp.float64),
                              drag_face: wp.array(dtype=wp.float64),
                              area: wp.array(dtype=wp.float64),
                              dist: wp.array(dtype=wp.float64),
                              left: wp.array(dtype=wp.int32),
                              right: wp.array(dtype=wp.int32),
                              rho_eff: wp.array(dtype=wp.float64),
                              w: wp.array(dtype=wp.float64),
                              rho_l: wp.float64,
                              dt: wp.float64,
                              phi_thr: wp.float64,
                              has_drag: int,
                              n_faces: int):
    f = wp.tid()
    if f >= n_faces:
        return
    il = left[f]
    ir = right[f]
    re = rho_l
    if has_drag != 0:
        re = re + dt * drag_face[f]
    rho_eff[f] = re
    if blocked[f] != 0:
        u[f] = wp.float64(0.0)
        w[f] = wp.float64(0.0)
        return
    if phi[il] < phi_thr:
        if phi[ir] < phi_thr:
            u[f] = wp.float64(0.0)
            w[f] = wp.float64(0.0)
            return
    w[f] = area[f] / (dist[f] * re)


@wp.kernel
def _mg_void_zero_u_kernel(blocked: wp.array(dtype=wp.int32),
                           phi: wp.array(dtype=wp.float64),
                           u_face: wp.array(dtype=wp.float64),
                           left: wp.array(dtype=wp.int32),
                           right: wp.array(dtype=wp.int32),
                           phi_thr: wp.float64,
                           n_faces: int):
    f = wp.tid()
    if f < n_faces:
        if blocked[f] != 0 or (phi[left[f]] < phi_thr and phi[right[f]] < phi_thr):
            u_face[f] = wp.float64(0.0)


@wp.kernel
def _mg_sqrt_scalar_kernel(sq: wp.array(dtype=wp.float64),
                           out: wp.array(dtype=wp.float64)):
    if wp.tid() == 0:
        v = sq[0]
        if not wp.isfinite(v) or v < wp.float64(0.0):
            out[0] = wp.float64(-1.0)
        elif v > wp.float64(0.0):
            out[0] = wp.sqrt(v)
        else:
            out[0] = wp.float64(0.0)


@wp.kernel
def _mg_update_u_kernel(u_face: wp.array(dtype=wp.float64),
                        p: wp.array(dtype=wp.float64),
                        jump: wp.array(dtype=wp.float64),
                        rho_eff: wp.array(dtype=wp.float64),
                        dist: wp.array(dtype=wp.float64),
                        left: wp.array(dtype=wp.int32),
                        right: wp.array(dtype=wp.int32),
                        dt: wp.float64,
                        n_faces: int):
    f = wp.tid()
    if f >= n_faces:
        return
    il = left[f]
    ir = right[f]
    denom = dist[f] * rho_eff[f]
    u_face[f] = u_face[f] - dt * (p[ir] - p[il] - jump[f]) / denom


@wp.kernel
def _mg_div_linf_p1_kernel(u_face: wp.array(dtype=wp.float64),
                           area: wp.array(dtype=wp.float64),
                           volume: wp.array(dtype=wp.float64),
                           idx_x: wp.array(dtype=wp.int32),
                           idx_y: wp.array(dtype=wp.int32),
                           idx_z: wp.array(dtype=wp.int32),
                           partial: wp.array(dtype=wp.float64),
                           nx: int, ny: int, nz: int, n_red: int):
    tid = wp.tid()
    n = nx * ny * nz
    m = wp.float64(0.0)
    idx = tid
    while idx < n:
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        vd = wp.float64(0.0)
        if i > 0:
            f = idx_x[(i - 1) * ny * nz + j * nz + k]
            vd -= area[f] * u_face[f]
        if i < nx - 1:
            f = idx_x[i * ny * nz + j * nz + k]
            vd += area[f] * u_face[f]
        if j > 0:
            f = idx_y[i * (ny - 1) * nz + (j - 1) * nz + k]
            vd -= area[f] * u_face[f]
        if j < ny - 1:
            f = idx_y[i * (ny - 1) * nz + j * nz + k]
            vd += area[f] * u_face[f]
        if k > 0:
            f = idx_z[(i * ny + j) * (nz - 1) + (k - 1)]
            vd -= area[f] * u_face[f]
        if k < nz - 1:
            f = idx_z[(i * ny + j) * (nz - 1) + k]
            vd += area[f] * u_face[f]
        val = wp.abs(vd / volume[idx])
        if not wp.isfinite(val):
            m = wp.float64(1.0e30)
        elif val > m:
            m = val
        idx += n_red
    partial[tid] = m


@wp.kernel
def _mg_div_linf_metal_p1_kernel(phi: wp.array(dtype=wp.float64),
                                 u_face: wp.array(dtype=wp.float64),
                                 area: wp.array(dtype=wp.float64),
                                 volume: wp.array(dtype=wp.float64),
                                 idx_x: wp.array(dtype=wp.int32),
                                 idx_y: wp.array(dtype=wp.int32),
                                 idx_z: wp.array(dtype=wp.int32),
                                 partial: wp.array(dtype=wp.float64),
                                 phi_thr: wp.float64,
                                 nx: int, ny: int, nz: int, n_red: int):
    tid = wp.tid()
    n = nx * ny * nz
    m = wp.float64(0.0)
    idx = tid
    while idx < n:
        if phi[idx] >= phi_thr:
            i = idx / (ny * nz)
            rem = idx - i * ny * nz
            j = rem / nz
            k = rem - j * nz
            vd = wp.float64(0.0)
            if i > 0:
                f = idx_x[(i - 1) * ny * nz + j * nz + k]
                vd -= area[f] * u_face[f]
            if i < nx - 1:
                f = idx_x[i * ny * nz + j * nz + k]
                vd += area[f] * u_face[f]
            if j > 0:
                f = idx_y[i * (ny - 1) * nz + (j - 1) * nz + k]
                vd -= area[f] * u_face[f]
            if j < ny - 1:
                f = idx_y[i * (ny - 1) * nz + j * nz + k]
                vd += area[f] * u_face[f]
            if k > 0:
                f = idx_z[(i * ny + j) * (nz - 1) + (k - 1)]
                vd -= area[f] * u_face[f]
            if k < nz - 1:
                f = idx_z[(i * ny + j) * (nz - 1) + k]
                vd += area[f] * u_face[f]
            val = wp.abs(vd / volume[idx])
            if not wp.isfinite(val):
                m = wp.float64(1.0e30)
            elif val > m:
                m = val
        idx += n_red
    partial[tid] = m


@wp.kernel
def _mg_div_linf_metal_sink_p1_kernel(phi: wp.array(dtype=wp.float64),
                                      u_face: wp.array(dtype=wp.float64),
                                      s_div: wp.array(dtype=wp.float64),
                                      area: wp.array(dtype=wp.float64),
                                      volume: wp.array(dtype=wp.float64),
                                      idx_x: wp.array(dtype=wp.int32),
                                      idx_y: wp.array(dtype=wp.int32),
                                      idx_z: wp.array(dtype=wp.int32),
                                      partial: wp.array(dtype=wp.float64),
                                      phi_thr: wp.float64,
                                      nx: int, ny: int, nz: int, n_red: int):
    """Measure projection divergence residual |div(u) - s_div| on active metal cells."""
    tid = wp.tid()
    n = nx * ny * nz
    m = wp.float64(0.0)
    idx = tid
    while idx < n:
        if phi[idx] >= phi_thr:
            i = idx / (ny * nz)
            rem = idx - i * ny * nz
            j = rem / nz
            k = rem - j * nz
            vd = wp.float64(0.0)
            if i > 0:
                f = idx_x[(i - 1) * ny * nz + j * nz + k]
                vd -= area[f] * u_face[f]
            if i < nx - 1:
                f = idx_x[i * ny * nz + j * nz + k]
                vd += area[f] * u_face[f]
            if j > 0:
                f = idx_y[i * (ny - 1) * nz + (j - 1) * nz + k]
                vd -= area[f] * u_face[f]
            if j < ny - 1:
                f = idx_y[i * (ny - 1) * nz + j * nz + k]
                vd += area[f] * u_face[f]
            if k > 0:
                f = idx_z[(i * ny + j) * (nz - 1) + (k - 1)]
                vd -= area[f] * u_face[f]
            if k < nz - 1:
                f = idx_z[(i * ny + j) * (nz - 1) + k]
                vd += area[f] * u_face[f]
            val = wp.abs(vd / volume[idx] - s_div[idx])
            if not wp.isfinite(val):
                m = wp.float64(1.0e30)
            elif val > m:
                m = val
        idx += n_red
    partial[tid] = m


@wp.kernel
def _reduce_max_p2_f64(partial: wp.array(dtype=wp.float64),
                       out: wp.array(dtype=wp.float64),
                       n_red: int):
    if wp.tid() == 0:
        m = wp.float64(0.0)
        for i in range(n_red):
            v = partial[i]
            if v > m:
                m = v
        out[0] = m



@wp.kernel
def _mg_add_ctop_f64_kernel(ctop: wp.array(dtype=wp.float64),
                            diag: wp.array(dtype=wp.float64),
                            nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny:
        return
    i = idx / ny
    j = idx - i * ny
    cell = (i * ny + j) * nz + (nz - 1)
    diag[cell] = diag[cell] + ctop[idx]


@wp.kernel
def _mg_add_ctop_f32_kernel(ctop: wp.array(dtype=wp.float32),
                            diag: wp.array(dtype=wp.float32),
                            nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny:
        return
    i = idx / ny
    j = idx - i * ny
    cell = (i * ny + j) * nz + (nz - 1)
    diag[cell] = diag[cell] + ctop[idx]


@wp.kernel
def _mg_coarsen_ctop_f64(ctop_f: wp.array(dtype=wp.float64),
                         ctop_c: wp.array(dtype=wp.float64),
                         nx: int, ny: int):
    idx = wp.tid()
    cnx = nx / 2
    cny = ny / 2
    if idx >= cnx * cny:
        return
    ci = idx / cny
    cj = idx - ci * cny
    fi = 2 * ci
    fj = 2 * cj
    ctop_c[idx] = (ctop_f[fi * ny + fj] + ctop_f[fi * ny + (fj + 1)]
                   + ctop_f[(fi + 1) * ny + fj] + ctop_f[(fi + 1) * ny + (fj + 1)])


@wp.kernel
def _mg_coarsen_ctop_f32(ctop_f: wp.array(dtype=wp.float32),
                         ctop_c: wp.array(dtype=wp.float32),
                         nx: int, ny: int):
    idx = wp.tid()
    cnx = nx / 2
    cny = ny / 2
    if idx >= cnx * cny:
        return
    ci = idx / cny
    cj = idx - ci * cny
    fi = 2 * ci
    fj = 2 * cj
    ctop_c[idx] = (ctop_f[fi * ny + fj] + ctop_f[fi * ny + (fj + 1)]
                   + ctop_f[(fi + 1) * ny + fj] + ctop_f[(fi + 1) * ny + (fj + 1)])


@wp.kernel
def _fs_open_top_rhs_ctop_kernel(uz_top: wp.array(dtype=wp.float64),
                                 rho_c: wp.array(dtype=wp.float64),
                                 ctop: wp.array(dtype=wp.float64),
                                 diag: wp.array(dtype=wp.float64),
                                 b: wp.array(dtype=wp.float64),
                                 area_top: wp.float64,
                                 hz: wp.float64,
                                 inv_dt: wp.float64,
                                 nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny:
        return
    i = idx / ny
    j = idx - i * ny
    cell = (i * ny + j) * nz + (nz - 1)
    ct = (wp.float64(2.0) * area_top) / (hz * rho_c[cell])
    ctop[idx] = ct
    diag[cell] = diag[cell] + ct
    b[cell] = b[cell] - area_top * uz_top[idx] * inv_dt


@wp.kernel
def _fs_open_top_update_uz_kernel(uz_top: wp.array(dtype=wp.float64),
                                  p: wp.array(dtype=wp.float64),
                                  rho_c: wp.array(dtype=wp.float64),
                                  dt: wp.float64,
                                  hz: wp.float64,
                                  nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny:
        return
    i = idx / ny
    j = idx - i * ny
    cell = (i * ny + j) * nz + (nz - 1)
    # p_top = 0 at distance hz/2 above cell center -> grad_z(p) = (0 - p_cell)/(hz/2)
    uz_top[idx] = uz_top[idx] + dt * (wp.float64(2.0) * p[cell]) / (hz * rho_c[cell])


@wp.kernel
def _mg_div_linf_opentop_p1_kernel(u_face: wp.array(dtype=wp.float64),
                                   uz_top: wp.array(dtype=wp.float64),
                                   area: wp.array(dtype=wp.float64),
                                   volume: wp.array(dtype=wp.float64),
                                   idx_x: wp.array(dtype=wp.int32),
                                   idx_y: wp.array(dtype=wp.int32),
                                   idx_z: wp.array(dtype=wp.int32),
                                   partial: wp.array(dtype=wp.float64),
                                   area_top: wp.float64,
                                   nx: int, ny: int, nz: int, n_red: int):
    tid = wp.tid()
    n = nx * ny * nz
    m = wp.float64(0.0)
    idx = tid
    while idx < n:
        i = idx / (ny * nz)
        rem = idx - i * ny * nz
        j = rem / nz
        k = rem - j * nz
        vd = wp.float64(0.0)
        if i > 0:
            f = idx_x[(i - 1) * ny * nz + j * nz + k]
            vd -= area[f] * u_face[f]
        if i < nx - 1:
            f = idx_x[i * ny * nz + j * nz + k]
            vd += area[f] * u_face[f]
        if j > 0:
            f = idx_y[i * (ny - 1) * nz + (j - 1) * nz + k]
            vd -= area[f] * u_face[f]
        if j < ny - 1:
            f = idx_y[i * (ny - 1) * nz + j * nz + k]
            vd += area[f] * u_face[f]
        if k > 0:
            f = idx_z[(i * ny + j) * (nz - 1) + (k - 1)]
            vd -= area[f] * u_face[f]
        if k < nz - 1:
            f = idx_z[(i * ny + j) * (nz - 1) + k]
            vd += area[f] * u_face[f]
        else:
            vd += area_top * uz_top[i * ny + j]
        val = wp.abs(vd / volume[idx])
        if not wp.isfinite(val):
            m = wp.float64(1.0e30)
        elif val > m:
            m = val
        idx += n_red
    partial[tid] = m


class _MGPCGProjector:
    """Zero-atomic Symmetric-RBGS multi-level (up to 5 levels) MG-PCG on GPU."""

    def __init__(self, shape, precision: str, block: int, open_top_p: bool = False):
        self.fine_shape = tuple(shape)
        self.precision = precision
        self.fp32 = precision == "fp32"
        self.open_top_p = bool(open_top_p)
        self.block = int(block)
        if self.block < 1:
            raise ValueError("graph-block must be positive")
        self.dtype = wp.float32 if self.fp32 else wp.float64
        self.omega = wp.float32(1.0) if self.fp32 else wp.float64(1.0)
        dev = _DEV
        n_fine = int(np.prod(self.fine_shape))
        self.x = wp.zeros(n_fine, dtype=wp.float64, device=dev)
        self.r = wp.zeros_like(self.x)
        self.p = wp.zeros_like(self.x)
        self.ap = wp.zeros_like(self.x)
        self.z = (wp.zeros(n_fine, dtype=wp.float32, device=dev)
                  if self.fp32 else wp.zeros_like(self.x))
        self.rz = wp.zeros(1, dtype=wp.float64, device=dev)
        self.pap = wp.zeros(1, dtype=wp.float64, device=dev)
        self.rr = wp.zeros(1, dtype=wp.float64, device=dev)
        self.rz_new = wp.zeros(1, dtype=wp.float64, device=dev)
        self.b0 = wp.zeros(1, dtype=wp.float64, device=dev)
        self.res = wp.zeros(1, dtype=wp.float64, device=dev)
        self.alpha = wp.zeros(1, dtype=wp.float64, device=dev)
        self.beta = wp.zeros(1, dtype=wp.float64, device=dev)
        self.sum = wp.zeros(1, dtype=wp.float64, device=dev)
        self.mean = wp.zeros(1, dtype=wp.float64, device=dev)
        self.red_buf = wp.zeros(_RED_THREADS, dtype=wp.float64, device=dev)
        self.b = wp.zeros_like(self.x)
        self.outer_cx = wp.zeros_like(self.x)
        self.outer_cy = wp.zeros_like(self.x)
        self.outer_cz = wp.zeros_like(self.x)
        self.outer_diag = wp.zeros_like(self.x)
        self.outer_ctop = wp.zeros(int(self.fine_shape[0] * self.fine_shape[1]), dtype=wp.float64, device=dev)

        self.levels = []
        shp = self.fine_shape
        for li in range(5):
            cx_s, cy_s, cz_s = self._cond_shapes(shp)
            n = int(np.prod(shp))
            if li == 0 and not self.fp32:
                # Zero-copy alias with outer FP64 operator
                lev_cx = self.outer_cx
                lev_cy = self.outer_cy
                lev_cz = self.outer_cz
                lev_dg = self.outer_diag
            else:
                lev_cx = wp.zeros(n, dtype=self.dtype, device=dev)
                lev_cy = wp.zeros(n, dtype=self.dtype, device=dev)
                lev_cz = wp.zeros(n, dtype=self.dtype, device=dev)
                lev_dg = wp.zeros(n, dtype=self.dtype, device=dev)
            self.levels.append({
                "shape": shp, "n": n,
                "ncx": int(np.prod(cx_s)), "ncy": int(np.prod(cy_s)), "ncz": int(np.prod(cz_s)),
                "cx": lev_cx, "cy": lev_cy, "cz": lev_cz, "diag": lev_dg,
                "ctop": (self.outer_ctop if (li == 0 and not self.fp32)
                         else wp.zeros(int(shp[0] * shp[1]), dtype=self.dtype, device=dev)),
                "x": wp.zeros(n, dtype=self.dtype, device=dev),
                "b": wp.zeros(n, dtype=self.dtype, device=dev),
                "r": wp.zeros(n, dtype=self.dtype, device=dev),
                "tmp": wp.zeros(n, dtype=self.dtype, device=dev),
                "sum": wp.zeros(1, dtype=wp.float64, device=dev),
                "mean": wp.zeros(1, dtype=wp.float64, device=dev),
            })
            nxt = _mg_coarsen_cond(np.ones(cx_s), np.ones(cy_s), np.ones(cz_s))
            if nxt is None:
                break
            shp = nxt[3]

        self.b0_sq = wp.zeros(1, dtype=wp.float64, device=dev)
        self.div_max = wp.zeros(1, dtype=wp.float64, device=dev)
        self._mesh_cache = {}
        self.graph = None
        self.graph_ok = True

    @staticmethod
    def _cond_shapes(shp):
        nx, ny, nz = shp
        return (nx - 1, ny, nz), (nx, ny - 1, nz), (nx, ny, nz - 1)

    def _dot_f64(self, a, b, dst, n):
        wp.launch(_dot_reduce_p1_f64, dim=_RED_THREADS,
                  inputs=[a, b, self.red_buf, int(n), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_p2_f64, dim=1,
                  inputs=[self.red_buf, dst, _RED_THREADS], device=_DEV)

    def _dot_f64_f32(self, a, b, dst, n):
        wp.launch(_dot_reduce_p1_f64_f32, dim=_RED_THREADS,
                  inputs=[a, b, self.red_buf, int(n), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_p2_f64, dim=1,
                  inputs=[self.red_buf, dst, _RED_THREADS], device=_DEV)

    def _sum_z(self, a, dst, n):
        k = _sum_reduce_p1_f32 if self.fp32 else _sum_reduce_p1_f64
        wp.launch(k, dim=_RED_THREADS,
                  inputs=[a, self.red_buf, int(n), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_p2_f64, dim=1,
                  inputs=[self.red_buf, dst, _RED_THREADS], device=_DEV)

    def upload(self, cx, cy, cz):
        """Upload fine face conductances once, then build diag & coarse levels on GPU."""
        nx, ny, nz = self.fine_shape
        cx_arr = np.ascontiguousarray(cx, dtype=np.float64).ravel()
        cy_arr = np.ascontiguousarray(cy, dtype=np.float64).ravel()
        cz_arr = np.ascontiguousarray(cz, dtype=np.float64).ravel()
        wp.copy(self.outer_cx, wp.from_numpy(cx_arr, device="cpu"), count=cx_arr.size)
        wp.copy(self.outer_cy, wp.from_numpy(cy_arr, device="cpu"), count=cy_arr.size)
        wp.copy(self.outer_cz, wp.from_numpy(cz_arr, device="cpu"), count=cz_arr.size)
        wp.launch(_mg_diag_f64_kernel, dim=self.levels[0]["n"],
                  inputs=[self.outer_cx, self.outer_cy, self.outer_cz, self.outer_diag,
                          int(nx), int(ny), int(nz)], device=_DEV)

        if self.fp32:
            lev0 = self.levels[0]
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["ncx"],
                      inputs=[lev0["cx"], self.outer_cx, int(lev0["ncx"])], device=_DEV)
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["ncy"],
                      inputs=[lev0["cy"], self.outer_cy, int(lev0["ncy"])], device=_DEV)
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["ncz"],
                      inputs=[lev0["cz"], self.outer_cz, int(lev0["ncz"])], device=_DEV)
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["n"],
                      inputs=[lev0["diag"], self.outer_diag, int(lev0["n"])], device=_DEV)

        if self.fp32 and self.open_top_p:
            lev0 = self.levels[0]
            n_top0 = int(lev0["shape"][0] * lev0["shape"][1])
            wp.launch(_copy_f64_to_f32_kernel, dim=n_top0,
                      inputs=[lev0["ctop"], self.outer_ctop, n_top0], device=_DEV)
        k_cx = _mg_coarsen_cx_f32 if self.fp32 else _mg_coarsen_cx_f64
        k_cy = _mg_coarsen_cy_f32 if self.fp32 else _mg_coarsen_cy_f64
        k_cz = _mg_coarsen_cz_f32 if self.fp32 else _mg_coarsen_cz_f64
        k_dg = _mg_diag_f32_kernel if self.fp32 else _mg_diag_f64_kernel
        k_ct = _mg_coarsen_ctop_f32 if self.fp32 else _mg_coarsen_ctop_f64
        k_add_ct = _mg_add_ctop_f32_kernel if self.fp32 else _mg_add_ctop_f64_kernel
        for li in range(len(self.levels) - 1):
            fine = self.levels[li]
            coarse = self.levels[li + 1]
            fnx, fny, fnz = fine["shape"]
            cnx, cny, cnz = coarse["shape"]
            wp.launch(k_cx, dim=coarse["ncx"],
                      inputs=[fine["cx"], coarse["cx"], int(fnx), int(fny), int(fnz)], device=_DEV)
            wp.launch(k_cy, dim=coarse["ncy"],
                      inputs=[fine["cy"], coarse["cy"], int(fnx), int(fny), int(fnz)], device=_DEV)
            wp.launch(k_cz, dim=coarse["ncz"],
                      inputs=[fine["cz"], coarse["cz"], int(fnx), int(fny), int(fnz)], device=_DEV)
            wp.launch(k_dg, dim=coarse["n"],
                      inputs=[coarse["cx"], coarse["cy"], coarse["cz"], coarse["diag"],
                              int(cnx), int(cny), int(cnz)], device=_DEV)
            if self.open_top_p:
                wp.launch(k_ct, dim=int(cnx * cny),
                          inputs=[fine["ctop"], coarse["ctop"], int(fnx), int(fny)], device=_DEV)
                wp.launch(k_add_ct, dim=int(cnx * cny),
                          inputs=[coarse["ctop"], coarse["diag"], int(cnx), int(cny), int(cnz)], device=_DEV)

    def _get_mesh_cache(self, mesh, geom):
        key = (id(mesh), int(mesh.n_cells), int(mesh.n_faces))
        mc = self._mesh_cache.get(key)
        if mc is not None:
            return mc
        dev = _DEV
        nf = int(mesh.n_faces)
        nc = int(mesh.n_cells)
        ix = np.ascontiguousarray(component_lattice(mesh, 0, geom).ravel(), dtype=np.int32)
        iy = np.ascontiguousarray(component_lattice(mesh, 1, geom).ravel(), dtype=np.int32)
        iz = np.ascontiguousarray(component_lattice(mesh, 2, geom).ravel(), dtype=np.int32)
        mc = {
            "n_faces": nf,
            "idx_x": wp.from_numpy(ix, device=dev),
            "idx_y": wp.from_numpy(iy, device=dev),
            "idx_z": wp.from_numpy(iz, device=dev),
            "left": wp.from_numpy(np.ascontiguousarray(mesh.left, dtype=np.int32), device=dev),
            "right": wp.from_numpy(np.ascontiguousarray(mesh.right, dtype=np.int32), device=dev),
            "area": wp.from_numpy(np.ascontiguousarray(mesh.area, dtype=np.float64), device=dev),
            "dist": wp.from_numpy(np.ascontiguousarray(mesh.dist, dtype=np.float64), device=dev),
            "volume": wp.from_numpy(np.ascontiguousarray(mesh.volume, dtype=np.float64), device=dev),
            "u_f": wp.zeros(nf, dtype=wp.float64, device=dev),
            "rho_f": wp.zeros(nf, dtype=wp.float64, device=dev),
            "jump_f": wp.zeros(nf, dtype=wp.float64, device=dev),
            "drag_f": wp.zeros(nf, dtype=wp.float64, device=dev),
            "rho_eff_f": wp.zeros(nf, dtype=wp.float64, device=dev),
            "w_f": wp.zeros(nf, dtype=wp.float64, device=dev),
        }
        # Keep bounded cache size
        if len(self._mesh_cache) > 4:
            self._mesh_cache.clear()
        self._mesh_cache[key] = mc
        return mc

    def _build_mg_levels_from_outer(self, galerkin=False):
        if self.fp32:
            lev0 = self.levels[0]
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["ncx"],
                      inputs=[lev0["cx"], self.outer_cx, int(lev0["ncx"])], device=_DEV)
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["ncy"],
                      inputs=[lev0["cy"], self.outer_cy, int(lev0["ncy"])], device=_DEV)
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["ncz"],
                      inputs=[lev0["cz"], self.outer_cz, int(lev0["ncz"])], device=_DEV)
            wp.launch(_copy_f64_to_f32_kernel, dim=lev0["n"],
                      inputs=[lev0["diag"], self.outer_diag, int(lev0["n"])], device=_DEV)
        if self.fp32 and self.open_top_p:
            lev0 = self.levels[0]
            n_top0 = int(lev0["shape"][0] * lev0["shape"][1])
            wp.launch(_copy_f64_to_f32_kernel, dim=n_top0,
                      inputs=[lev0["ctop"], self.outer_ctop, n_top0], device=_DEV)
        k_cx = _mg_coarsen_cx_f32 if self.fp32 else _mg_coarsen_cx_f64
        k_cy = _mg_coarsen_cy_f32 if self.fp32 else _mg_coarsen_cy_f64
        k_cz = _mg_coarsen_cz_f32 if self.fp32 else _mg_coarsen_cz_f64
        k_dg = _mg_diag_f32_kernel if self.fp32 else _mg_diag_f64_kernel
        k_ct = _mg_coarsen_ctop_f32 if self.fp32 else _mg_coarsen_ctop_f64
        k_add_ct = _mg_add_ctop_f32_kernel if self.fp32 else _mg_add_ctop_f64_kernel
        for li in range(len(self.levels) - 1):
            fine = self.levels[li]
            coarse = self.levels[li + 1]
            fnx, fny, fnz = fine["shape"]
            cnx, cny, cnz = coarse["shape"]
            wp.launch(k_cx, dim=coarse["ncx"],
                      inputs=[fine["cx"], coarse["cx"], int(fnx), int(fny), int(fnz)], device=_DEV)
            wp.launch(k_cy, dim=coarse["ncy"],
                      inputs=[fine["cy"], coarse["cy"], int(fnx), int(fny), int(fnz)], device=_DEV)
            wp.launch(k_cz, dim=coarse["ncz"],
                      inputs=[fine["cz"], coarse["cz"], int(fnx), int(fny), int(fnz)], device=_DEV)
            if galerkin:
                wp.launch(_galerkin_diag, dim=coarse["n"],
                          inputs=[fine["cx"], fine["cy"], fine["cz"], fine["diag"],
                                  coarse["diag"], int(fny), int(fnz)], device=_DEV)
            else:
                wp.launch(k_dg, dim=coarse["n"],
                          inputs=[coarse["cx"], coarse["cy"], coarse["cz"], coarse["diag"],
                                  int(cnx), int(cny), int(cnz)], device=_DEV)
                if self.open_top_p:
                    wp.launch(k_ct, dim=int(cnx * cny),
                              inputs=[fine["ctop"], coarse["ctop"], int(fnx), int(fny)], device=_DEV)
                    wp.launch(k_add_ct, dim=int(cnx * cny),
                              inputs=[coarse["ctop"], coarse["diag"], int(cnx), int(cny), int(cnz)], device=_DEV)

    def assemble_and_setup_gpu(self, mesh, geom, u_arr, rho_arr, jump_arr, drag_arr, dt, p_init):
        """Full GPU face prep, gather RHS/diag, MG hierarchy build, and PCG init."""
        mc = self._get_mesh_cache(mesh, geom)
        nf = mc["n_faces"]
        nx, ny, nz = self.fine_shape
        n0 = int(self.levels[0]["n"])
        lev0 = self.levels[0]

        wp.copy(mc["u_f"], wp.from_numpy(u_arr, device="cpu"), count=nf)
        wp.copy(mc["rho_f"], wp.from_numpy(rho_arr, device="cpu"), count=nf)
        wp.copy(mc["jump_f"], wp.from_numpy(jump_arr, device="cpu"), count=nf)
        has_drag = 0
        if drag_arr is not None:
            has_drag = 1
            wp.copy(mc["drag_f"], wp.from_numpy(drag_arr, device="cpu"), count=nf)

        wp.launch(_mg_face_prep_kernel, dim=nf,
                  inputs=[mc["rho_f"], mc["drag_f"], mc["area"], mc["dist"],
                          mc["rho_eff_f"], mc["w_f"], wp.float64(float(dt)),
                          int(has_drag), int(nf)], device=_DEV)
        wp.launch(_mg_gather_face_f64, dim=lev0["ncx"],
                  inputs=[mc["w_f"], mc["idx_x"], self.outer_cx, int(lev0["ncx"])], device=_DEV)
        wp.launch(_mg_gather_face_f64, dim=lev0["ncy"],
                  inputs=[mc["w_f"], mc["idx_y"], self.outer_cy, int(lev0["ncy"])], device=_DEV)
        wp.launch(_mg_gather_face_f64, dim=lev0["ncz"],
                  inputs=[mc["w_f"], mc["idx_z"], self.outer_cz, int(lev0["ncz"])], device=_DEV)
        wp.launch(_mg_build_rhs_diag_kernel, dim=n0,
                  inputs=[mc["u_f"], mc["jump_f"], mc["w_f"], mc["area"],
                          mc["idx_x"], mc["idx_y"], mc["idx_z"],
                          self.outer_diag, self.b, wp.float64(1.0 / float(dt)),
                          int(nx), int(ny), int(nz)], device=_DEV)

        # Build coarse MG levels on GPU
        self._build_mg_levels_from_outer()

        # Zero-mean b & compute b0 on GPU
        wp.launch(_sum_reduce_p1_f64, dim=_RED_THREADS,
                  inputs=[self.b, self.red_buf, n0, _RED_THREADS], device=_DEV)
        wp.launch(_reduce_p2_f64, dim=1,
                  inputs=[self.red_buf, self.sum, _RED_THREADS], device=_DEV)
        wp.launch(_mg_scale_mean_kernel, dim=1,
                  inputs=[self.sum, self.mean, wp.float64(1.0 / float(n0))], device=_DEV)
        wp.launch(_mg_submean_f64, dim=n0, inputs=[self.b, self.mean, n0], device=_DEV)
        self._dot_f64(self.b, self.b, self.b0_sq, n0)
        wp.launch(_mg_sqrt_scalar_kernel, dim=1, inputs=[self.b0_sq, self.b0], device=_DEV)

        # Initialize x0 on GPU
        if p_init is None:
            wp.launch(_mg_zero_x_f64, dim=n0, inputs=[self.x, n0], device=_DEV)
        else:
            x0 = np.ascontiguousarray(p_init, dtype=np.float64).ravel()
            wp.copy(self.x, wp.from_numpy(x0, device="cpu"), count=n0)
            wp.launch(_sum_reduce_p1_f64, dim=_RED_THREADS,
                      inputs=[self.x, self.red_buf, n0, _RED_THREADS], device=_DEV)
            wp.launch(_reduce_p2_f64, dim=1,
                      inputs=[self.red_buf, self.sum, _RED_THREADS], device=_DEV)
            wp.launch(_mg_scale_mean_kernel, dim=1,
                      inputs=[self.sum, self.mean, wp.float64(1.0 / float(n0))], device=_DEV)
            wp.launch(_mg_submean_f64, dim=n0, inputs=[self.x, self.mean, n0], device=_DEV)

        # Initial residual r = b - A x0 and first precondition
        wp.launch(_apply7_kernel, dim=n0,
                  inputs=[self.x, self.outer_cx, self.outer_cy, self.outer_cz,
                          self.outer_diag, self.ap, int(nx), int(ny), int(nz)], device=_DEV)
        wp.launch(_r_init_f64_kernel, dim=n0, inputs=[self.r, self.b, self.ap, n0], device=_DEV)
        self.precondition()
        if self.fp32:
            self._dot_f64_f32(self.r, self.z, self.rz, n0)
            wp.launch(_copy_f32_to_f64_kernel, dim=n0, inputs=[self.p, self.z, n0], device=_DEV)
        else:
            self._dot_f64(self.r, self.z, self.rz, n0)
            wp.launch(_mg_copy_f64_kernel, dim=n0, inputs=[self.p, self.z, n0], device=_DEV)
        b0 = float(self.b0.numpy()[0])
        return b0, mc

    def postprocess_gpu(self, mc, dt):
        """Zero-mean p, update face velocity u, and compute div_linf on GPU."""
        nx, ny, nz = self.fine_shape
        n0 = int(self.levels[0]["n"])
        nf = mc["n_faces"]
        wp.launch(_sum_reduce_p1_f64, dim=_RED_THREADS,
                  inputs=[self.x, self.red_buf, n0, _RED_THREADS], device=_DEV)
        wp.launch(_reduce_p2_f64, dim=1,
                  inputs=[self.red_buf, self.sum, _RED_THREADS], device=_DEV)
        wp.launch(_mg_scale_mean_kernel, dim=1,
                  inputs=[self.sum, self.mean, wp.float64(1.0 / float(n0))], device=_DEV)
        wp.launch(_mg_submean_f64, dim=n0, inputs=[self.x, self.mean, n0], device=_DEV)
        wp.launch(_mg_update_u_kernel, dim=nf,
                  inputs=[mc["u_f"], self.x, mc["jump_f"], mc["rho_eff_f"],
                          mc["dist"], mc["left"], mc["right"],
                          wp.float64(float(dt)), int(nf)], device=_DEV)
        wp.launch(_mg_div_linf_p1_kernel, dim=_RED_THREADS,
                  inputs=[mc["u_f"], mc["area"], mc["volume"],
                          mc["idx_x"], mc["idx_y"], mc["idx_z"],
                          self.red_buf, int(nx), int(ny), int(nz), _RED_THREADS], device=_DEV)
        wp.launch(_reduce_max_p2_f64, dim=1,
                  inputs=[self.red_buf, self.div_max, _RED_THREADS], device=_DEV)
        div_linf = float(self.div_max.numpy()[0])
        p = self.x.numpy().copy()
        u = mc["u_f"].numpy().copy()
        return u, p, div_linf

    def _smooth(self, lev, sweeps, reverse: bool = False):
        """Symmetric Red-Black Gauss-Seidel smoother (SPD-preserving in V-cycle)."""
        nx, ny, nz = lev["shape"]
        n = lev["n"]
        k = _mg_rbgs_f32 if self.fp32 else _mg_rbgs_f64
        c0 = 1 if reverse else 0
        c1 = 0 if reverse else 1
        for _ in range(int(sweeps)):
            wp.launch(k, dim=n,
                      inputs=[lev["x"], lev["b"], lev["cx"], lev["cy"], lev["cz"],
                              lev["diag"], self.omega, int(c0),
                              int(nx), int(ny), int(nz)], device=_DEV)
            wp.launch(k, dim=n,
                      inputs=[lev["x"], lev["b"], lev["cx"], lev["cy"], lev["cz"],
                              lev["diag"], self.omega, int(c1),
                              int(nx), int(ny), int(nz)], device=_DEV)

    def _residual(self, lev):
        nx, ny, nz = lev["shape"]
        k = _mg_residual_f32 if self.fp32 else _mg_residual_f64
        wp.launch(k, dim=lev["n"],
                  inputs=[lev["r"], lev["b"], lev["x"], lev["cx"], lev["cy"], lev["cz"],
                          lev["diag"], int(nx), int(ny), int(nz)], device=_DEV)

    def _vcycle(self, li):
        lev = self.levels[li]
        if li == len(self.levels) - 1:
            # Symmetric coarse solve: (RB)^10 followed by (BR)^10 preserves exact SPD
            self._smooth(lev, 10, reverse=False)
            self._smooth(lev, 10, reverse=True)
            return
        self._smooth(lev, 2, reverse=False)
        self._residual(lev)
        coarse = self.levels[li + 1]
        nx, ny, nz = lev["shape"]
        wp.launch(_mg_restrict_f32 if self.fp32 else _mg_restrict_f64,
                  dim=coarse["n"],
                  inputs=[lev["r"], coarse["b"], int(nx), int(ny), int(nz)], device=_DEV)
        wp.launch(_mg_zero_x_f32 if self.fp32 else _mg_zero_x_f64,
                  dim=coarse["n"], inputs=[coarse["x"], int(coarse["n"])], device=_DEV)
        self._vcycle(li + 1)
        wp.launch(_mg_prolong_f32 if self.fp32 else _mg_prolong_f64,
                  dim=lev["n"],
                  inputs=[lev["x"], coarse["x"], int(nx), int(ny), int(nz)], device=_DEV)
        self._smooth(lev, 2, reverse=True)

    def precondition(self):
        lev0 = self.levels[0]
        n0 = int(lev0["n"])
        wp.launch(_mg_zero_x_f32 if self.fp32 else _mg_zero_x_f64,
                  dim=n0, inputs=[lev0["x"], n0], device=_DEV)
        if self.fp32:
            wp.launch(_copy_f64_to_f32_kernel, dim=n0,
                      inputs=[lev0["b"], self.r, n0], device=_DEV)
        else:
            wp.launch(_mg_copy_f64_kernel, dim=n0,
                      inputs=[lev0["b"], self.r, n0], device=_DEV)
        self._vcycle(0)
        z = lev0["x"]
        if not self.open_top_p:
            if getattr(self, "skip_submean", False) is False:
                self._sum_z(z, self.sum, n0)
                wp.launch(_mg_scale_mean_kernel, dim=1,
                          inputs=[self.sum, self.mean, wp.float64(1.0 / float(n0))], device=_DEV)
                wp.launch(_mg_submean_f32 if self.fp32 else _mg_submean_f64,
                          dim=n0, inputs=[z, self.mean, n0], device=_DEV)
        wp.launch(_mg_copy_kernel if self.fp32 else _mg_copy_f64_kernel,
                  dim=n0, inputs=[self.z, z, n0], device=_DEV)

    def setup(self, b, p_init):
        n0 = int(self.levels[0]["n"])
        b_arr = np.ascontiguousarray(b, dtype=np.float64).ravel()
        wp.copy(self.b, wp.from_numpy(b_arr, device="cpu"), count=n0)
        b0 = float(np.linalg.norm(b_arr))
        wp.copy(self.b0, wp.from_numpy(np.asarray([b0], dtype=np.float64), device="cpu"), count=1)
        x0 = np.zeros_like(b_arr) if p_init is None else np.asarray(p_init, dtype=np.float64).ravel().copy()
        x0 -= x0.mean()
        wp.copy(self.x, wp.from_numpy(x0, device="cpu"), count=n0)
        wp.launch(_apply7_kernel, dim=n0,
                  inputs=[self.x, self.outer_cx, self.outer_cy, self.outer_cz,
                          self.outer_diag, self.ap, int(self.fine_shape[0]),
                          int(self.fine_shape[1]), int(self.fine_shape[2])], device=_DEV)
        wp.launch(_r_init_f64_kernel, dim=n0, inputs=[self.r, self.b, self.ap, n0], device=_DEV)
        self.precondition()
        if self.fp32:
            self._dot_f64_f32(self.r, self.z, self.rz, n0)
            wp.launch(_copy_f32_to_f64_kernel, dim=n0, inputs=[self.p, self.z, n0], device=_DEV)
        else:
            self._dot_f64(self.r, self.z, self.rz, n0)
            wp.launch(_mg_copy_f64_kernel, dim=n0, inputs=[self.p, self.z, n0], device=_DEV)
        return b0

    def iteration(self):
        n = int(self.levels[0]["n"])
        nx, ny, nz = self.fine_shape
        wp.launch(_apply7_kernel, dim=n, inputs=[self.p, self.outer_cx, self.outer_cy,
                  self.outer_cz, self.outer_diag, self.ap, int(nx), int(ny), int(nz)], device=_DEV)
        self._dot_f64(self.p, self.ap, self.pap, n)
        wp.launch(_alpha_f64_kernel, dim=1, inputs=[self.rz, self.pap, self.alpha], device=_DEV)
        wp.launch(_update_xr_f64_kernel, dim=n, inputs=[self.x, self.r, self.p, self.ap, self.alpha, n], device=_DEV)
        self._dot_f64(self.r, self.r, self.rr, n)
        wp.launch(_residual_f64_kernel, dim=1, inputs=[self.rr, self.b0, self.res], device=_DEV)
        self.precondition()
        if self.fp32:
            self._dot_f64_f32(self.r, self.z, self.rz_new, n)
            wp.launch(_beta_f64_kernel, dim=1, inputs=[self.rz, self.rz_new, self.beta, self.rz], device=_DEV)
            wp.launch(_update_p_mixed_kernel, dim=n, inputs=[self.p, self.z, self.beta, n], device=_DEV)
        else:
            self._dot_f64(self.r, self.z, self.rz_new, n)
            wp.launch(_beta_f64_kernel, dim=1, inputs=[self.rz, self.rz_new, self.beta, self.rz], device=_DEV)
            wp.launch(_update_p_f64_kernel, dim=n, inputs=[self.p, self.z, self.beta, n], device=_DEV)

    def capture(self):
        with wp.ScopedCapture() as cap:
            for _ in range(self.block):
                self.iteration()
        return cap.graph

@wp.kernel
def _mg_jacobi_f64(x: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
                   out: wp.array(dtype=wp.float64), cx: wp.array(dtype=wp.float64),
                   cy: wp.array(dtype=wp.float64), cz: wp.array(dtype=wp.float64),
                   diag: wp.array(dtype=wp.float64), omega: wp.float64,
                   nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    v = diag[idx] * x[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v -= cx[fi] * x[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v -= cx[fi] * x[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v -= cy[fi] * x[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v -= cy[fi] * x[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v -= cz[fi] * x[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v -= cz[fi] * x[idx + 1]
    d = diag[idx]
    if d > 0.0:
        out[idx] = x[idx] + omega * (b[idx] - v) / d
    else:
        out[idx] = x[idx]


@wp.kernel
def _mg_jacobi_f32(x: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32),
                   out: wp.array(dtype=wp.float32), cx: wp.array(dtype=wp.float32),
                   cy: wp.array(dtype=wp.float32), cz: wp.array(dtype=wp.float32),
                   diag: wp.array(dtype=wp.float32), omega: wp.float32,
                   nx: int, ny: int, nz: int):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    v = diag[idx] * x[idx]
    if i > 0:
        fi = (i - 1) * ny * nz + j * nz + k
        v -= cx[fi] * x[idx - ny * nz]
    if i < nx - 1:
        fi = i * ny * nz + j * nz + k
        v -= cx[fi] * x[idx + ny * nz]
    if j > 0:
        fi = i * (ny - 1) * nz + (j - 1) * nz + k
        v -= cy[fi] * x[idx - nz]
    if j < ny - 1:
        fi = i * (ny - 1) * nz + j * nz + k
        v -= cy[fi] * x[idx + nz]
    if k > 0:
        fi = (i * ny + j) * (nz - 1) + (k - 1)
        v -= cz[fi] * x[idx - 1]
    if k < nz - 1:
        fi = (i * ny + j) * (nz - 1) + k
        v -= cz[fi] * x[idx + 1]
    d = diag[idx]
    if d > wp.float32(0.0):
        out[idx] = x[idx] + omega * (b[idx] - v) / d
    else:
        out[idx] = x[idx]


@wp.kernel
def _mg_copy_kernel(dst: wp.array(dtype=wp.float32), src: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    if i < n:
        dst[i] = src[i]


@wp.kernel
def _mg_copy_f64_kernel(dst: wp.array(dtype=wp.float64), src: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        dst[i] = src[i]


@wp.kernel
def _mg_zero_x_f32(x: wp.array(dtype=wp.float32), n: int):
    i = wp.tid()
    if i < n:
        x[i] = wp.float32(0.0)


@wp.kernel
def _mg_zero_x_f64(x: wp.array(dtype=wp.float64), n: int):
    i = wp.tid()
    if i < n:
        x[i] = wp.float64(0.0)


@wp.kernel
def _mg_scale_mean_kernel(total: wp.array(dtype=wp.float64), mean: wp.array(dtype=wp.float64), inv_n: wp.float64):
    mean[0] = total[0] * inv_n


_MG_CACHE = {}


def gfm_project_warp_mg(mesh, u_face, dt, rho_face, jump, rtol: float = 1e-10,
                        maxiter: int = 4000, drag_face=None, p_init=None,
                        graph_block: int = 4, precision: str = "fp32"):
    if not WARP_AVAILABLE:
        return _gfm_project_warp_legacy(mesh, u_face, dt, rho_face, jump,
                                        rtol=rtol, maxiter=maxiter, drag_face=drag_face)
    t0 = time.perf_counter()
    u_arr = np.ascontiguousarray(u_face, dtype=np.float64)
    j_arr = np.ascontiguousarray(jump, dtype=np.float64)
    rho_arr = np.ascontiguousarray(rho_face, dtype=np.float64)
    drag_arr = (None if drag_face is None
                else np.ascontiguousarray(drag_face, dtype=np.float64))
    geom = uniform_geometry(mesh)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    t_cpu = time.perf_counter() - t0

    key = (shape, precision, int(graph_block))
    proj = _MG_CACHE.get(key)
    if proj is None:
        proj = _MGPCGProjector(shape, precision, graph_block)
        if os.environ.get("WARP_MG_NOGRAPH") == "1":
            proj.graph_ok = False
        _MG_CACHE[key] = proj

    t1 = time.perf_counter()
    b0, mc = proj.assemble_and_setup_gpu(
        mesh, geom, u_arr, rho_arr, j_arr, drag_arr, dt, p_init
    )
    t_h2d = time.perf_counter() - t1

    t2 = time.perf_counter()
    if proj.graph is None and proj.graph_ok:
        try:
            proj.graph = proj.capture()
        except Exception:
            proj.graph_ok = False
    iters = 0
    res = 1.0
    if b0 > 0.0:
        while iters < maxiter:
            if proj.graph is not None and proj.graph_ok:
                wp.capture_launch(proj.graph)
            else:
                for _ in range(proj.block):
                    proj.iteration()
            iters += proj.block
            res = float(proj.res.numpy()[0])
            if not np.isfinite(res) or res < 0:
                raise FloatingPointError("Invalid pressure residual")
            if res < rtol:
                break
    t_cg = time.perf_counter() - t2

    t3 = time.perf_counter()
    u, p, div_linf = proj.postprocess_gpu(mc, dt)
    t_d2h = time.perf_counter() - t3

    info = {
        "cg_iterations": iters,
        "cg_relative_residual": res,
        "refine_iterations": 0,
        "div_linf": div_linf,
        "t_assembly_s": t_cpu,
        "t_h2d_s": t_h2d,
        "t_cg_s": t_cg,
        "t_d2h_s": t_d2h,
        "t_copy_s": t_h2d + t_d2h,
        "t_refine_s": 0.0,
        "mg_levels": len(proj.levels),
        "mg_precision": precision,
        "mg_graph": bool(proj.graph is not None),
    }
    return u, p, info

def mg_precondition_vector_fp64(proj: "_MGPCGProjector", r: np.ndarray) -> np.ndarray:
    """Apply one V-cycle as M^{-1} to a host FP64 vector (test helper)."""
    r = np.asarray(r, dtype=np.float64).ravel()
    wp.copy(proj.r, wp.from_numpy(r, device=_DEV))
    proj.precondition()
    return proj.z.numpy().astype(np.float64).copy()


@wp.kernel
def _fs_face_rho_force_kernel(phi: wp.array(dtype=wp.float64),
                              left: wp.array(dtype=wp.int32),
                              right: wp.array(dtype=wp.int32),
                              extra_f: wp.array(dtype=wp.float64),
                              u_f: wp.array(dtype=wp.float64),
                              rho_f: wp.array(dtype=wp.float64),
                              rho_l: wp.float64,
                              rho_g: wp.float64,
                              dt: wp.float64,
                              has_extra: int,
                              n_faces: int):
    f = wp.tid()
    if f >= n_faces:
        return
    ph = wp.float64(0.5) * (phi[left[f]] + phi[right[f]])
    rf = rho_g + (rho_l - rho_g) * ph
    rho_f[f] = rf
    if has_extra != 0:
        u_f[f] = u_f[f] + dt * extra_f[f] / rf


@wp.kernel
def _fs_pack_axis_kernel(comp: wp.array(dtype=wp.float64),
                         idx: wp.array(dtype=wp.int32),
                         u_f: wp.array(dtype=wp.float64),
                         add_val: wp.float64,
                         n: int):
    i = wp.tid()
    if i < n:
        u_f[idx[i]] = comp[i] + add_val


@wp.kernel
def _fs_unpack_axis_kernel(u_f: wp.array(dtype=wp.float64),
                           idx: wp.array(dtype=wp.int32),
                           comp: wp.array(dtype=wp.float64),
                           n: int):
    i = wp.tid()
    if i < n:
        comp[i] = u_f[idx[i]]


@wp.kernel
def _eval_mu_of_T_kernel(T: wp.array(dtype=wp.float64),
                         mu_T_nodes: wp.array(dtype=wp.float64),
                         mu_nodes: wp.array(dtype=wp.float64),
                         n_nodes: int,
                         mu_out: wp.array(dtype=wp.float64),
                         mu_min: wp.float64,
                         n: int):
    i = wp.tid()
    if i >= n:
        return
    tv = T[i]
    val = mu_nodes[0]
    if tv <= mu_T_nodes[0]:
        val = mu_nodes[0]
    elif tv >= mu_T_nodes[n_nodes - 1]:
        val = mu_nodes[n_nodes - 1]
    else:
        for k in range(n_nodes - 1):
            t0 = mu_T_nodes[k]
            t1 = mu_T_nodes[k + 1]
            if tv >= t0 and tv <= t1:
                dt_n = t1 - t0
                if dt_n > wp.float64(0.0):
                    w = (tv - t0) / dt_n
                    val = mu_nodes[k] + w * (mu_nodes[k + 1] - mu_nodes[k])
                else:
                    val = mu_nodes[k]
    if mu_min > wp.float64(0.0) and val < mu_min:
        val = mu_min
    mu_out[i] = val


def eval_mu_of_T_device(T_w, mu_T_nodes_w, mu_nodes_w, n_nodes: int,
                        mu_out_w, n_cells: int, mu_min: float = 0.0):
    """Evaluate tabulated liquid viscosity mu_l(T) directly in GPU VRAM."""
    wp.launch(
        _eval_mu_of_T_kernel, dim=int(n_cells),
        inputs=[
            T_w, mu_T_nodes_w, mu_nodes_w, int(n_nodes),
            mu_out_w, wp.float64(float(mu_min)), int(n_cells),
        ],
        device=_DEV,
    )
    return mu_out_w


@wp.kernel
def _fs_cell_rho_mu_kernel(phi: wp.array(dtype=wp.float64),
                           mu_cap: wp.array(dtype=wp.float64),
                           prec_c: wp.array(dtype=wp.float64),
                           mu_liq_c: wp.array(dtype=wp.float64),
                           rho_c: wp.array(dtype=wp.float64),
                           mu_c: wp.array(dtype=wp.float64),
                           rho_l: wp.float64,
                           rho_g: wp.float64,
                           mu_l: wp.float64,
                           mu_g: wp.float64,
                           has_cap: int,
                           release_kh_damp: int,
                           has_mu_field: int,
                           single_void: int,
                           void_thr: wp.float64,
                           n: int):
    i = wp.tid()
    if i >= n:
        return
    p = phi[i]
    ml = mu_l
    if has_mu_field != 0:
        ml = mu_liq_c[i]
    if single_void != 0:
        # Single-phase free surface: constant rho_l, zero shear (mu=0) in void cells
        rho_c[i] = rho_l
        if p < void_thr:
            mu_c[i] = wp.float64(0.0)
            return
        mc = ml
    else:
        rho_c[i] = rho_l * p + rho_g * (wp.float64(1.0) - p)
        mc = ml * p + mu_g * (wp.float64(1.0) - p)
    if has_cap != 0:
        cap_add = mu_cap[i]
        if release_kh_damp != 0:
            # Smoothly release artificial Hysing capillary damping inside boiling keyhole
            # where Anisimov recoil pressure exceeds 1 atm (101325 Pa).
            pr = prec_c[i] / wp.float64(101325.0)
            cap_add = cap_add / (wp.float64(1.0) + pr * pr)
        mc = mc + cap_add
    mu_c[i] = mc


def get_fused_mg_state(mesh, geom, mg_precision: str = "fp64",
                       warp_graph_block: int = 4, open_top_p: bool = False):
    """Return cached ``(_MGPCGProjector, mesh_cache)`` with all fused VRAM buffers allocated."""
    nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
    shape = (nx, ny, nz)
    n_cells = nx * ny * nz
    key = (shape, str(mg_precision), int(warp_graph_block), bool(open_top_p), void_mode())
    proj = _MG_CACHE.get(key)
    if proj is None:
        proj = _MGPCGProjector(shape, str(mg_precision), int(warp_graph_block), open_top_p=bool(open_top_p))
        if os.environ.get("WARP_MG_NOGRAPH") == "1":
            proj.graph_ok = False
        _MG_CACHE[key] = proj
    mc = proj._get_mesh_cache(mesh, geom)
    nf = mc["n_faces"]
    if "blocked" not in mc:
        mc["blocked"] = wp.zeros(nf, dtype=wp.int32, device=_DEV)
    if "phi_c" not in mc:
        mc["phi_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["kappa_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["prec_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["prec_damp_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["rho_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["mu_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["mu_liq_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["mu_cap_c"] = wp.zeros(n_cells, dtype=wp.float64, device=_DEV)
        mc["extra_f"] = wp.zeros(nf, dtype=wp.float64, device=_DEV)
        mc["ux_int"] = wp.zeros((nx - 1) * ny * nz, dtype=wp.float64, device=_DEV)
        mc["uy_int"] = wp.zeros(nx * (ny - 1) * nz, dtype=wp.float64, device=_DEV)
        mc["uz_int"] = wp.zeros(nx * ny * (nz - 1), dtype=wp.float64, device=_DEV)
        mc["uz_top"] = wp.zeros(nx * ny, dtype=wp.float64, device=_DEV)
    return proj, mc


def run_fused_visc_mg_device(
    proj,
    mc,
    geom: dict,
    dt: float,
    rho_l: float,
    rho_g: float,
    mu: float,
    sigma: float,
    mu_gas: float = 1.8e-5,
    projection_rtol: float = 1e-10,
    do_viscous: bool = True,
    has_drag: int = 0,
    has_cap: int = 0,
    free_top: bool = False,
    symmetry=None,
    viscous_rtol: float = 1e-7,
    maxiter: int = 4000,
    open_top_p: bool = False,
    release_keyhole_damping: bool = False,
    prec_damp_w=None,
    p_init=None,
    p_init_resident: bool = False,
    has_mu_field: int = 0,
    s_div_w=None,
    correction_only=False,
):
    """Execute device-resident viscous predictor + face jump + MG-PCG + u_f update in VRAM."""
    from .viscous_warp import viscous_predict_warp_device

    nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
    hx, hy, hz = float(geom["dx"]), float(geom["dy"]), float(geom["dz"])
    vol = float(geom["volume"])
    n_cells = nx * ny * nz
    nf = mc["n_faces"]
    if prec_damp_w is None:
        prec_damp_w = mc["prec_c"]

    single_void = void_mode()
    void_thr = void_threshold()
    check_void_options(p_init_resident, open_top_p, s_div_w is not None)
    if not (0.0 < projection_rtol < 1.0 and 0.0 < viscous_rtol < 1.0 and maxiter > 0):
        raise ValueError("Invalid projection or viscous solver controls")
    proj.viscous_residual = 0.0
    t_viscous_s = 0.0
    if do_viscous:
        _tv = time.perf_counter()
        wp.launch(_fs_cell_rho_mu_kernel, dim=n_cells,
                  inputs=[mc["phi_c"], mc["mu_cap_c"], prec_damp_w, mc["mu_liq_c"],
                          mc["rho_c"], mc["mu_c"],
                          wp.float64(float(rho_l)), wp.float64(float(rho_g)),
                          wp.float64(float(mu)), wp.float64(float(mu_gas)),
                          int(has_cap), int(1 if release_keyhole_damping else 0),
                          int(has_mu_field), int(1 if single_void else 0),
                          wp.float64(void_thr), n_cells], device=_DEV)
        visc_info = viscous_predict_warp_device(
            nx, ny, nz, hx, hy, hz, vol, dt,
            mc["rho_c"], mc["mu_c"],
            mc["u_f"], mc["drag_f"], int(has_drag),
            (mc["idx_x"], mc["idx_y"], mc["idx_z"]),
            free_top=free_top, symmetry=symmetry,
            rtol=float(viscous_rtol),
        )
        proj.viscous_residual = max(visc_info["relative_residual"], default=0.0)
        t_viscous_s = time.perf_counter() - _tv
    elif open_top_p:
        wp.launch(_fs_cell_rho_mu_kernel, dim=n_cells,
                  inputs=[mc["phi_c"], mc["mu_cap_c"], mc["prec_c"], mc["mu_liq_c"],
                          mc["rho_c"], mc["mu_c"],
                          wp.float64(float(rho_l)), wp.float64(float(rho_g)),
                          wp.float64(float(mu)), wp.float64(float(mu_gas)),
                          0, 0, int(has_mu_field), int(1 if single_void else 0),
                          wp.float64(void_thr), n_cells], device=_DEV)

    _tp = time.perf_counter()
    _tfj = time.perf_counter()
    # QA Fix #1: In single-phase void mode, disable two-phase low-phi jump attenuation
    lowphi_gate = 0 if single_void else (1 if os.environ.get("LPBF_GFM_LOWPHI_GATE", "0").strip() == "1" else 0)
    if correction_only or (single_void and mc.get("void_area") is None):
        mc["jump_f"].zero_()
    elif single_void:
        from .void_stress import recoil_jump
        wp.launch(recoil_jump, dim=nf, inputs=[
            mc["left"], mc["right"], mc["phi_c"], mc["prec_c"], mc["void_area"],
            mc["jump_f"], wp.float64(void_thr)], device=_DEV)
    else:
        wp.launch(_face_jump_kernel, dim=nf,
                  inputs=[mc["left"], mc["right"], mc["phi_c"], mc["kappa_c"],
                          mc["prec_c"], mc["jump_f"], wp.float64(0.0 if single_void else float(sigma)),
                          int(lowphi_gate), int(nf)],
                  device=_DEV)
    if single_void and sigma > 0.0 and not correction_only:
        from .void_capillary import void_capillary_jump
        wp.launch(void_capillary_jump, dim=nf, inputs=[
            mc["left"], mc["right"], mc["phi_c"], mc["kappa_c"], mc["jump_f"],
            wp.float64(float(sigma)), wp.float64(void_thr)], device=_DEV)
    if single_void and not correction_only and mc.get("void_p_cond") is not None:
        from .void_bubble_cond import add_bubble_cond_jump
        wp.launch(add_bubble_cond_jump, dim=nf, inputs=[
            mc["left"], mc["right"], mc["phi_c"], mc["void_p_cond"],
            mc["jump_f"], wp.float64(void_thr)], device=_DEV)
    t_face_jump_s = time.perf_counter() - _tfj

    t1 = time.perf_counter()
    lev0 = proj.levels[0]
    n0 = int(lev0["n"])
    proj.skip_submean = bool(open_top_p or single_void)
    if single_void:
        wp.launch(_mg_void_face_prep_kernel, dim=nf,
                  inputs=[mc["blocked"], mc["u_f"], mc["phi_c"], mc["drag_f"], mc["area"], mc["dist"],
                          mc["left"], mc["right"], mc["rho_eff_f"], mc["w_f"],
                          wp.float64(float(rho_l)), wp.float64(float(dt)),
                          wp.float64(void_thr), int(has_drag), int(nf)], device=_DEV)
    else:
        wp.launch(_mg_face_prep_kernel, dim=nf,
                  inputs=[mc["rho_f"], mc["drag_f"], mc["area"], mc["dist"],
                          mc["rho_eff_f"], mc["w_f"], wp.float64(float(dt)),
                          int(has_drag), int(nf)], device=_DEV)
    wp.launch(_mg_gather_face_f64, dim=lev0["ncx"],
              inputs=[mc["w_f"], mc["idx_x"], proj.outer_cx, int(lev0["ncx"])], device=_DEV)
    wp.launch(_mg_gather_face_f64, dim=lev0["ncy"],
              inputs=[mc["w_f"], mc["idx_y"], proj.outer_cy, int(lev0["ncy"])], device=_DEV)
    wp.launch(_mg_gather_face_f64, dim=lev0["ncz"],
              inputs=[mc["w_f"], mc["idx_z"], proj.outer_cz, int(lev0["ncz"])], device=_DEV)
    wp.launch(_mg_build_rhs_diag_kernel, dim=n0,
              inputs=[mc["u_f"], mc["jump_f"], mc["w_f"], mc["area"],
                      mc["idx_x"], mc["idx_y"], mc["idx_z"],
                      proj.outer_diag, proj.b, wp.float64(1.0 / float(dt)),
                      nx, ny, nz], device=_DEV)
    area_top = float(hx * hy)
    if open_top_p and (not single_void):
        wp.launch(_fs_open_top_rhs_ctop_kernel, dim=nx * ny,
                  inputs=[mc["uz_top"], mc["rho_c"], proj.outer_ctop, proj.outer_diag,
                          proj.b, wp.float64(area_top), wp.float64(hz),
                          wp.float64(1.0 / float(dt)), nx, ny, nz], device=_DEV)
    void_s_div_w = mc.get("void_s_div") if (single_void and not correction_only) else None
    if single_void:
        # Inject void_s_div BEFORE decoupling void/solid-blocked rows so decoupled
        # rows stay strictly b=0, s_div=0 and never corrupt pressure or div_linf.
        if void_s_div_w is not None:
            wp.launch(_mg_add_div_sink_rhs_kernel, dim=n0,
                      inputs=[proj.b, void_s_div_w, wp.float64(vol / float(dt)), n0], device=_DEV)
        # Exact symmetric Dirichlet p=0 elimination: metal diag keeps +w_f, offdiag=0, void row=I
        wp.launch(_mg_void_zero_offdiag_kernel, dim=lev0["ncx"],
                  inputs=[mc["phi_c"], proj.outer_cx, wp.float64(void_thr), 0, nx, ny, nz], device=_DEV)
        wp.launch(_mg_void_zero_offdiag_kernel, dim=lev0["ncy"],
                  inputs=[mc["phi_c"], proj.outer_cy, wp.float64(void_thr), 1, nx, ny, nz], device=_DEV)
        wp.launch(_mg_void_zero_offdiag_kernel, dim=lev0["ncz"],
                  inputs=[mc["phi_c"], proj.outer_cz, wp.float64(void_thr), 2, nx, ny, nz], device=_DEV)
        void_diag_scale = float(hx) / float(rho_l)
        if void_s_div_w is not None:
            wp.launch(_mg_void_diag_rhs_sink_kernel, dim=n0,
                      inputs=[mc["phi_c"], proj.outer_diag, proj.b, proj.x, void_s_div_w,
                              wp.float64(void_diag_scale), wp.float64(void_thr), n0], device=_DEV)
        else:
            wp.launch(_mg_void_diag_rhs_kernel, dim=n0,
                      inputs=[mc["phi_c"], proj.outer_diag, proj.b, proj.x,
                              wp.float64(void_diag_scale), wp.float64(void_thr), n0], device=_DEV)
    if s_div_w is not None:
        wp.launch(_mg_add_div_sink_rhs_kernel, dim=n0,
                  inputs=[proj.b, s_div_w, wp.float64(vol / float(dt)), n0], device=_DEV)
    proj._build_mg_levels_from_outer(galerkin=single_void)

    if (not open_top_p) and (not single_void):
        wp.launch(_sum_reduce_p1_f64, dim=_RED_THREADS,
                  inputs=[proj.b, proj.red_buf, n0, _RED_THREADS], device=_DEV)
        wp.launch(_reduce_p2_f64, dim=1,
                  inputs=[proj.red_buf, proj.sum, _RED_THREADS], device=_DEV)
        wp.launch(_mg_scale_mean_kernel, dim=1,
                  inputs=[proj.sum, proj.mean, wp.float64(1.0 / float(n0))], device=_DEV)
        wp.launch(_mg_submean_f64, dim=n0, inputs=[proj.b, proj.mean, n0], device=_DEV)
    proj._dot_f64(proj.b, proj.b, proj.b0_sq, n0)
    wp.launch(_mg_sqrt_scalar_kernel, dim=1, inputs=[proj.b0_sq, proj.b0], device=_DEV)

    if not p_init_resident:
        last_p = getattr(proj, "_last_p_host", None)
        if p_init is None:
            wp.launch(_mg_zero_x_f64, dim=n0, inputs=[proj.x, n0], device=_DEV)
        elif last_p is not None and p_init is last_p:
            pass
        else:
            x0 = np.ascontiguousarray(p_init, dtype=np.float64).ravel()
            wp.copy(proj.x, wp.from_numpy(x0, device="cpu"), count=n0)
            if not open_top_p:
                wp.launch(_sum_reduce_p1_f64, dim=_RED_THREADS,
                          inputs=[proj.x, proj.red_buf, n0, _RED_THREADS], device=_DEV)
                wp.launch(_reduce_p2_f64, dim=1,
                          inputs=[proj.red_buf, proj.sum, _RED_THREADS], device=_DEV)
                wp.launch(_mg_scale_mean_kernel, dim=1,
                          inputs=[proj.sum, proj.mean, wp.float64(1.0 / float(n0))], device=_DEV)
                wp.launch(_mg_submean_f64, dim=n0, inputs=[proj.x, proj.mean, n0], device=_DEV)

    wp.launch(_apply7_kernel, dim=n0,
              inputs=[proj.x, proj.outer_cx, proj.outer_cy, proj.outer_cz,
                      proj.outer_diag, proj.ap, nx, ny, nz], device=_DEV)
    wp.launch(_r_init_f64_kernel, dim=n0, inputs=[proj.r, proj.b, proj.ap, n0], device=_DEV)
    proj.precondition()
    if proj.fp32:
        proj._dot_f64_f32(proj.r, proj.z, proj.rz, n0)
        wp.launch(_copy_f32_to_f64_kernel, dim=n0, inputs=[proj.p, proj.z, n0], device=_DEV)
    else:
        proj._dot_f64(proj.r, proj.z, proj.rz, n0)
        wp.launch(_mg_copy_f64_kernel, dim=n0, inputs=[proj.p, proj.z, n0], device=_DEV)
    b0 = float(proj.b0.numpy()[0])
    t_h2d = time.perf_counter() - t1

    t2 = time.perf_counter()
    if proj.graph is None and proj.graph_ok:
        try:
            proj.graph = proj.capture()
        except Exception:
            proj.graph_ok = False
    iters = 0
    res = 0.0
    if not np.isfinite(b0) or b0 < 0:
        raise FloatingPointError("Invalid pressure RHS norm")
    if b0 == 0.0:
        proj.x.zero_()
    else:
        # Convert the divergence budget into an absolute L2 residual bound.
        # The measured post-projection Linf divergence remains a separate gate.
        tol = projection_rtol
        if single_void:
            # Floor at 1e-13 so high-recoil steps never ask FP64 PCG for sub-epsilon residuals.
            tol = min(tol, max(1.0e-13, 0.5e-5 * vol / (float(dt) * b0)))
        while iters < maxiter:
            count = min(proj.block, maxiter - iters)
            if proj.graph is not None and proj.graph_ok and count == proj.block:
                wp.capture_launch(proj.graph)
            else:
                for _ in range(count):
                    proj.iteration()
            iters += count
            res = float(proj.res.numpy()[0])
            if not np.isfinite(res) or res < 0:
                raise FloatingPointError(f"Invalid pressure residual at iteration {iters}")
            if res <= tol:
                break
        if res > tol:
            raise RuntimeError(f"Pressure PCG failed after {iters} iterations, residual={res:.3e}, tol={tol:.3e}")
    t_cg = time.perf_counter() - t2

    t3 = time.perf_counter()
    if (not open_top_p) and (not single_void):
        wp.launch(_sum_reduce_p1_f64, dim=_RED_THREADS,
                  inputs=[proj.x, proj.red_buf, n0, _RED_THREADS], device=_DEV)
        wp.launch(_reduce_p2_f64, dim=1,
                  inputs=[proj.red_buf, proj.sum, _RED_THREADS], device=_DEV)
        wp.launch(_mg_scale_mean_kernel, dim=1,
                  inputs=[proj.sum, proj.mean, wp.float64(1.0 / float(n0))], device=_DEV)
        wp.launch(_mg_submean_f64, dim=n0, inputs=[proj.x, proj.mean, n0], device=_DEV)
    wp.launch(_mg_update_u_kernel, dim=nf,
              inputs=[mc["u_f"], proj.x, mc["jump_f"], mc["rho_eff_f"],
                      mc["dist"], mc["left"], mc["right"],
                      wp.float64(float(dt)), int(nf)], device=_DEV)
    if single_void:
        wp.launch(_mg_void_zero_u_kernel, dim=nf,
                  inputs=[mc["blocked"], mc["phi_c"], mc["u_f"], mc["left"], mc["right"],
                          wp.float64(void_thr), int(nf)], device=_DEV)
    if open_top_p and (not single_void):
        wp.launch(_fs_open_top_update_uz_kernel, dim=nx * ny,
                  inputs=[mc["uz_top"], proj.x, mc["rho_c"],
                          wp.float64(float(dt)), wp.float64(hz), nx, ny, nz], device=_DEV)
        wp.launch(_mg_div_linf_opentop_p1_kernel, dim=_RED_THREADS,
                  inputs=[mc["u_f"], mc["uz_top"], mc["area"], mc["volume"],
                          mc["idx_x"], mc["idx_y"], mc["idx_z"],
                          proj.red_buf, wp.float64(area_top), nx, ny, nz, _RED_THREADS], device=_DEV)
    elif single_void:
        # QA Fix #3: Measure incompressibility strictly over metal cells (phi >= void_thr)
        if void_s_div_w is not None:
            wp.launch(_mg_div_linf_metal_sink_p1_kernel, dim=_RED_THREADS,
                      inputs=[mc["phi_c"], mc["u_f"], void_s_div_w, mc["area"], mc["volume"],
                              mc["idx_x"], mc["idx_y"], mc["idx_z"],
                              proj.red_buf, wp.float64(void_thr), nx, ny, nz, _RED_THREADS], device=_DEV)
        else:
            wp.launch(_mg_div_linf_metal_p1_kernel, dim=_RED_THREADS,
                      inputs=[mc["phi_c"], mc["u_f"], mc["area"], mc["volume"],
                              mc["idx_x"], mc["idx_y"], mc["idx_z"],
                              proj.red_buf, wp.float64(void_thr), nx, ny, nz, _RED_THREADS], device=_DEV)
    else:
        wp.launch(_mg_div_linf_p1_kernel, dim=_RED_THREADS,
                  inputs=[mc["u_f"], mc["area"], mc["volume"],
                          mc["idx_x"], mc["idx_y"], mc["idx_z"],
                          proj.red_buf, nx, ny, nz, _RED_THREADS], device=_DEV)
    wp.launch(_reduce_max_p2_f64, dim=1,
              inputs=[proj.red_buf, proj.div_max, _RED_THREADS], device=_DEV)
    return _tp, t_viscous_s, t_face_jump_s, t_h2d, t_cg, t3, iters, res


def free_surface_step_warp_fused(
    mesh, phi, kappa, velocity, dt, geom,
    rho_l: float, rho_g: float, mu: float, sigma: float,
    extra_force=None, do_viscous: bool = True,
    mu_gas: float = 1.8e-5, projection_rtol: float = 1e-10,
    drag_face=None, free_top: bool = False,
    gravity_z: float = 0.0, symmetry=None,
    p_recoil=None, capillary_theta: float = 0.5,
    p_init=None, warp_graph_block: int = 4,
    mg_precision: str = "fp64",
    forces_backend: str = "warp",
    viscous_rtol: float = 1e-7,
    maxiter: int = 4000,
    open_top_p: bool = False,
    release_keyhole_damping: bool = False,
    mu_liquid_field=None,
):
    """Fused device-resident Warp free-surface step (forcing -> viscous -> face_jump -> MG-PCG).

    Eliminates CPU pack_faces/unpack_faces, face_jump D2H/H2D roundtrips,
    double drag_face upload, viscous->projection velocity roundtrip, and
    warm-start p_init H2D upload across consecutive steps.
    """
    nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
    shape = (nx, ny, nz)
    n_cells = nx * ny * nz

    proj, mc = get_fused_mg_state(
        mesh, geom, mg_precision=mg_precision,
        warp_graph_block=warp_graph_block, open_top_p=open_top_p,
    )
    nf = mc["n_faces"]

    # 1. Upload step inputs ONCE (contiguous slices, no CPU pack_faces)
    phi_arr = np.ascontiguousarray(phi, dtype=np.float64).ravel()
    kap_arr = np.ascontiguousarray(kappa, dtype=np.float64).ravel()
    wp.copy(mc["phi_c"], wp.from_numpy(phi_arr, device="cpu"), count=n_cells)
    wp.copy(mc["kappa_c"], wp.from_numpy(kap_arr, device="cpu"), count=n_cells)
    if p_recoil is None:
        wp.launch(_mg_zero_x_f64, dim=n_cells, inputs=[mc["prec_c"], n_cells], device=_DEV)
    else:
        prec_arr = np.ascontiguousarray(p_recoil, dtype=np.float64).ravel()
        wp.copy(mc["prec_c"], wp.from_numpy(prec_arr, device="cpu"), count=n_cells)

    ux_int_h = np.ascontiguousarray(velocity[0][1:-1, :, :], dtype=np.float64).ravel()
    uy_int_h = np.ascontiguousarray(velocity[1][:, 1:-1, :], dtype=np.float64).ravel()
    uz_int_h = np.ascontiguousarray(velocity[2][:, :, 1:-1], dtype=np.float64).ravel()
    wp.copy(mc["ux_int"], wp.from_numpy(ux_int_h, device="cpu"), count=ux_int_h.size)
    wp.copy(mc["uy_int"], wp.from_numpy(uy_int_h, device="cpu"), count=uy_int_h.size)
    wp.copy(mc["uz_int"], wp.from_numpy(uz_int_h, device="cpu"), count=uz_int_h.size)

    wp.launch(_fs_pack_axis_kernel, dim=ux_int_h.size,
              inputs=[mc["ux_int"], mc["idx_x"], mc["u_f"], wp.float64(0.0), ux_int_h.size], device=_DEV)
    wp.launch(_fs_pack_axis_kernel, dim=uy_int_h.size,
              inputs=[mc["uy_int"], mc["idx_y"], mc["u_f"], wp.float64(0.0), uy_int_h.size], device=_DEV)
    gz_dt = float(dt) * float(gravity_z) if gravity_z else 0.0
    wp.launch(_fs_pack_axis_kernel, dim=uz_int_h.size,
              inputs=[mc["uz_int"], mc["idx_z"], mc["u_f"], wp.float64(gz_dt), uz_int_h.size], device=_DEV)

    has_extra = 0
    if extra_force is not None:
        has_extra = 1
        ef_arr = np.ascontiguousarray(extra_force, dtype=np.float64).ravel()
        wp.copy(mc["extra_f"], wp.from_numpy(ef_arr, device="cpu"), count=nf)

    has_drag = 0
    if drag_face is not None:
        has_drag = 1
        df_arr = np.ascontiguousarray(drag_face, dtype=np.float64).ravel()
        wp.copy(mc["drag_f"], wp.from_numpy(df_arr, device="cpu"), count=nf)

    # Compute rho_f and apply explicit extra_force on GPU
    wp.launch(_fs_face_rho_force_kernel, dim=nf,
              inputs=[mc["phi_c"], mc["left"], mc["right"], mc["extra_f"],
                      mc["u_f"], mc["rho_f"],
                      wp.float64(float(rho_l)), wp.float64(float(rho_g)),
                      wp.float64(float(dt)), int(has_extra), int(nf)], device=_DEV)

    has_cap = 0
    _prec_for_damp = mc["prec_c"]
    if do_viscous:
        if sigma > 0.0 and capillary_theta > 0.0:
            has_cap = 1
            p3 = phi_arr.reshape(shape)
            if str(forces_backend).lower() == "warp":
                from .forces_warp import WARP_AVAILABLE as FW_AVAILABLE, hysing_mu_cap_warp
                if FW_AVAILABLE:
                    mu_cap_h = np.ascontiguousarray(
                        hysing_mu_cap_warp(mesh, p3, capillary_theta, dt, sigma), dtype=np.float64).ravel()
                else:
                    from .operators import cell_gradient
                    gP = cell_gradient(mesh, phi_arr)
                    grad_mag = np.sqrt((gP * gP).sum(axis=1))
                    mu_cap_h = np.where((phi_arr >= 0.05) & (grad_mag > 1e-6),
                                        capillary_theta * dt * sigma * grad_mag, 0.0)
            else:
                from .operators import cell_gradient
                gP = cell_gradient(mesh, phi_arr)
                grad_mag = np.sqrt((gP * gP).sum(axis=1))
                mu_cap_h = np.where((phi_arr >= 0.05) & (grad_mag > 1e-6),
                                    capillary_theta * dt * sigma * grad_mag, 0.0)
            wp.copy(mc["mu_cap_c"], wp.from_numpy(mu_cap_h, device="cpu"), count=n_cells)

        _csf_p = globals().pop("_CSF_KEYHOLE_P_REC", None)
        if p_recoil is None and release_keyhole_damping and _csf_p is not None:
            wp.copy(mc["prec_damp_c"], wp.from_numpy(np.ascontiguousarray(_csf_p, dtype=np.float64).ravel(), device="cpu"), count=n_cells)
            _prec_for_damp = mc["prec_damp_c"]

    if open_top_p:
        uz_top_h = np.ascontiguousarray(velocity[2][:, :, -1], dtype=np.float64).ravel()
        if gravity_z:
            uz_top_h = uz_top_h + gz_dt
        wp.copy(mc["uz_top"], wp.from_numpy(uz_top_h, device="cpu"), count=nx * ny)

    has_mu_field = 0
    if mu_liquid_field is not None:
        has_mu_field = 1
        ml_arr = np.ascontiguousarray(mu_liquid_field, dtype=np.float64).ravel()
        wp.copy(mc["mu_liq_c"], wp.from_numpy(ml_arr, device="cpu"), count=n_cells)

    _tp, t_viscous_s, t_face_jump_s, t_h2d, t_cg, t3, iters, res = run_fused_visc_mg_device(
        proj, mc, geom, dt, rho_l, rho_g, mu, sigma,
        mu_gas=mu_gas, projection_rtol=projection_rtol,
        do_viscous=do_viscous, has_drag=has_drag, has_cap=has_cap,
        free_top=free_top, symmetry=symmetry,
        viscous_rtol=viscous_rtol, maxiter=maxiter,
        open_top_p=open_top_p, release_keyhole_damping=release_keyhole_damping,
        prec_damp_w=_prec_for_damp, p_init=p_init, p_init_resident=False,
        has_mu_field=has_mu_field,
    )

    wp.launch(_fs_unpack_axis_kernel, dim=ux_int_h.size,
              inputs=[mc["u_f"], mc["idx_x"], mc["ux_int"], ux_int_h.size], device=_DEV)
    wp.launch(_fs_unpack_axis_kernel, dim=uy_int_h.size,
              inputs=[mc["u_f"], mc["idx_y"], mc["uy_int"], uy_int_h.size], device=_DEV)
    wp.launch(_fs_unpack_axis_kernel, dim=uz_int_h.size,
              inputs=[mc["u_f"], mc["idx_z"], mc["uz_int"], uz_int_h.size], device=_DEV)

    div_linf = float(proj.div_max.numpy()[0])
    p = proj.x.numpy().copy()
    proj._last_p_host = p

    ux_out = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy_out = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz_out = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    ux_out[1:-1, :, :] = mc["ux_int"].numpy().reshape((nx - 1, ny, nz))
    uy_out[:, 1:-1, :] = mc["uy_int"].numpy().reshape((nx, ny - 1, nz))
    uz_out[:, :, 1:-1] = mc["uz_int"].numpy().reshape((nx, ny, nz - 1))
    if open_top_p:
        uz_out[:, :, -1] = mc["uz_top"].numpy().reshape((nx, ny))
    t_d2h = time.perf_counter() - t3
    t_projection_s = time.perf_counter() - _tp

    info = {
        "cg_iterations": iters,
        "cg_relative_residual": res,
        "refine_iterations": 0,
        "div_linf": div_linf,
        "t_viscous_s": t_viscous_s,
        "t_face_jump_s": t_face_jump_s,
        "t_projection_s": t_projection_s,
        "t_assembly_s": 0.0,
        "t_h2d_s": t_h2d,
        "t_cg_s": t_cg,
        "t_d2h_s": t_d2h,
        "t_copy_s": t_h2d + t_d2h,
        "t_refine_s": 0.0,
        "mg_levels": len(proj.levels),
        "mg_precision": str(mg_precision),
        "mg_graph": bool(proj.graph is not None),
        "fused_gpu_fs": True,
        "open_top_p": bool(open_top_p),
        "release_keyhole_damping": bool(release_keyhole_damping),
    }
    return (ux_out, uy_out, uz_out), p, info
