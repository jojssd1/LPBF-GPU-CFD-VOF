"""Face-based finite-volume operators on a conforming mesh.

Conventions
-----------
* u_f is the face-normal velocity [m/s], positive along FaceMesh.normal
  (left -> right).
* divergence returns the per-cell volume flux per unit volume [1/s].
* the Laplacian matrix A is symmetric with w_f = area_f / dist_f, so that
  (A p)_c = sum_f w_f (p_N - p_c) ~= V_c * laplacian(p).
* boundary faces are closed walls (u = 0) unless a caller supplies values.

Every operator is a sum over faces, so conservation is exact on any conforming
mesh, uniform or 2:1 composite.
"""
from __future__ import annotations

import numpy as np

from .faces import FaceMesh


def divergence(mesh: FaceMesh, u_face: np.ndarray) -> np.ndarray:
    """(1/V) sum_f s_cf A_f u_f  for every cell."""
    flux = np.asarray(u_face, dtype=float) * mesh.area
    out = (np.bincount(mesh.left, weights=flux, minlength=mesh.n_cells)
           - np.bincount(mesh.right, weights=flux, minlength=mesh.n_cells))
    return out / mesh.volume


def gradient(mesh: FaceMesh, p: np.ndarray) -> np.ndarray:
    """(p_R - p_L) / d_f  on every internal face."""
    p = np.asarray(p, dtype=float)
    return (p[mesh.right] - p[mesh.left]) / mesh.dist


def cell_gradient(mesh: FaceMesh, phi: np.ndarray, phi_face: np.ndarray | None = None,
                  phi_wall: np.ndarray | None = None) -> np.ndarray:
    """Green-Gauss cell gradient  grad(phi)_c = (1/V) sum_f phi_f A_f n_f.

    phi_face defaults to the arithmetic mean of the two cell values; phi_wall
    defaults to the adjacent cell value (zero-gradient wall).  A caller that
    knows the wall value (e.g. a free surface where alpha = 0 or 1) should pass
    phi_wall explicitly.
    """
    phi = np.asarray(phi, dtype=float)
    if phi_face is None:
        phi_face = 0.5 * (phi[mesh.left] + phi[mesh.right])
    phi_face = np.asarray(phi_face, dtype=float)
    if phi_wall is None:
        phi_wall = phi[mesh.bc_cell]
    acc = np.zeros((mesh.n_cells, 3))
    contrib = mesh.area[:, None] * mesh.normal * phi_face[:, None]
    np.add.at(acc, mesh.left, contrib)
    np.add.at(acc, mesh.right, -contrib)
    wall = mesh.bc_area[:, None] * mesh.bc_normal * np.asarray(phi_wall, dtype=float)[:, None]
    np.add.at(acc, mesh.bc_cell, wall)
    return acc / mesh.volume[:, None]


def laplacian_weights(mesh: FaceMesh, mobility: np.ndarray | None = None) -> np.ndarray:
    w = mesh.area / mesh.dist
    if mobility is not None:
        m = np.asarray(mobility, dtype=float)
        if m.shape != w.shape:
            raise ValueError("mobility must be a face array")
        w = w * m
    return w


def laplacian(mesh: FaceMesh, mobility: np.ndarray | None = None):
    """Sparse symmetric positive-semidefinite operator (nullspace = constants)."""
    import scipy.sparse as sp

    w = laplacian_weights(mesh, mobility)
    n = mesh.n_cells
    rows = np.concatenate([mesh.left, mesh.right])
    cols = np.concatenate([mesh.right, mesh.left])
    data = np.concatenate([-w, -w])
    diag = np.bincount(mesh.left, weights=w, minlength=n) + \
        np.bincount(mesh.right, weights=w, minlength=n)
    A = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    return (A + sp.diags(diag)).tocsr()


def pcg(A, b: np.ndarray, rtol: float = 1e-12, maxiter: int = 4000, precond=None):
    """Preconditioned CG with explicit true-residual checks.

    precond is a callable r -> z; it defaults to Jacobi.  A multigrid V-cycle
    can be passed instead, which is the whole point of keeping it pluggable.
    """
    b = np.asarray(b, dtype=float)
    d = A.diagonal()
    d = np.where(np.abs(d) < 1e-300, 1.0, d)
    apply_precond = (lambda r: r / d) if precond is None else precond
    x = np.zeros_like(b)
    r = b.copy()
    z = apply_precond(r)
    p = z.copy()
    rz = float(r @ z)
    b0 = float(np.linalg.norm(b))
    if b0 == 0.0:
        return x, 0, 0.0
    hist = []
    for k in range(maxiter):
        q = A @ p
        pq = float(p @ q)
        if pq <= 0.0:
            break
        al = rz / pq
        x += al * p
        r -= al * q
        rn = float(np.linalg.norm(r)) / b0
        hist.append(rn)
        if rn <= rtol:
            return x, k + 1, rn
        z = apply_precond(r)
        rz2 = float(r @ z)
        if rz2 <= 0.0:
            break
        p = z + (rz2 / rz) * p
        rz = rz2
    rn = float(np.linalg.norm(b - A @ x)) / b0
    return x, maxiter, rn


def project(mesh: FaceMesh, u_face: np.ndarray, dt: float,
            mobility: np.ndarray | None = None, rtol: float = 1e-12):
    """Discrete projection onto the divergence-free space (closed walls).

    A p = V * div(u*)/dt ;  u <- u - dt * (p_R - p_L)/d_f
    """
    u = np.asarray(u_face, dtype=float).copy()
    div_star = divergence(mesh, u)
    # (A p)_c = sum_f w (p_c - p_N) = -V * laplacian(p), and div(u - dt G p) = 0
    # gives A p = -V div(u*)/dt.
    b = -mesh.volume * div_star / dt
    b = b - b.mean()
    A = laplacian(mesh, mobility)
    p, iters, rel = pcg(A, b, rtol=rtol)
    p -= p.mean()
    u -= dt * gradient(mesh, p)
    div = divergence(mesh, u)
    return u, p, {"pcg_iterations": iters, "pcg_relative_residual": rel,
                  "div_star_linf": float(np.abs(div_star).max()),
                  "div_linf": float(np.abs(div).max()),
                  "div_l1_volume": float(np.abs(div * mesh.volume).sum())}


def advect_upwind(mesh: FaceMesh, alpha: np.ndarray, u_face: np.ndarray, dt: float):
    """Explicit conservative donor-cell transport of a bounded scalar."""
    a = np.asarray(alpha, dtype=float)
    flux = np.asarray(u_face, dtype=float) * mesh.area
    pos = flux > 0.0
    neg = ~pos
    out = (np.bincount(mesh.left[pos], weights=flux[pos], minlength=mesh.n_cells)
           + np.bincount(mesh.right[neg], weights=-flux[neg], minlength=mesh.n_cells))
    inflow = (np.bincount(mesh.right[pos], weights=flux[pos] * a[mesh.left[pos]],
                          minlength=mesh.n_cells)
              + np.bincount(mesh.left[neg], weights=-flux[neg] * a[mesh.right[neg]],
                            minlength=mesh.n_cells))
    a_new = a + dt * (inflow - a * out) / mesh.volume
    return a_new, {"alpha_min": float(a_new.min()), "alpha_max": float(a_new.max()),
                   "sum_alpha_before": float(a.sum()), "sum_alpha_after": float(a_new.sum())}
