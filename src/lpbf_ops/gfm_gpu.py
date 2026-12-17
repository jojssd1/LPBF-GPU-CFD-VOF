"""GPU variable-density projection with the capillary jump (cuPy sparse CG).

The sparse operator is assembled on the CPU with the same code the CPU path
uses (the assembly is vectorised numpy and takes milliseconds), then moved to
the device; the conjugate-gradient solve, which dominates the step, runs on the
GPU.  Keeping one assembly routine is what makes the CPU/GPU parity check the
only thing that can differ.
"""
from __future__ import annotations

import numpy as np

from .operators import divergence, gradient, laplacian


def gfm_project_gpu(mesh, u_face, dt, rho_face, jump, rtol: float = 1e-10,
                    maxiter: int = 4000, drag_face=None):
    """GPU counterpart of gfm.gfm_project (closed box, no volume source)."""
    import cupy as cp
    import cupyx.scipy.sparse as csp
    from cupyx.scipy.sparse.linalg import cg

    u = np.asarray(u_face, dtype=float).copy()
    j = np.asarray(jump, dtype=float)
    rho_eff = np.asarray(rho_face, dtype=float)
    if drag_face is not None:
        rho_eff = rho_eff + dt * np.asarray(drag_face, dtype=float)
    w = mesh.area / mesh.dist / rho_eff

    div_star = divergence(mesh, u)
    n = mesh.n_cells
    cell_jump = (np.bincount(mesh.left, weights=w * j, minlength=n)
                 - np.bincount(mesh.right, weights=w * j, minlength=n))
    b = -mesh.volume * div_star / dt - cell_jump
    b = b - b.mean()

    A = laplacian(mesh, mobility=1.0 / rho_eff)
    A_g = csp.csr_matrix(A)
    # Without a preconditioner the 1/rho operator (100:1 contrast) needs
    # thousands of iterations and does not converge at all; Jacobi brings the
    # count back to the CPU range.
    import scipy.sparse as sp
    diag = A.diagonal()
    M_g = csp.csr_matrix(sp.diags(1.0 / np.where(diag > 0.0, diag, 1.0)))
    x, info = cg(A_g, cp.asarray(b), rtol=rtol, atol=0.0, maxiter=maxiter, M=M_g)
    p = cp.asnumpy(x)
    p = p - p.mean()

    u = u - dt * gradient(mesh, p) / rho_eff + dt * j / (rho_eff * mesh.dist)
    return u, p, {"cg_info": int(info), "div_linf": float(np.abs(divergence(mesh, u)).max())}


def available() -> bool:
    try:
        import cupy as cp
        from cupyx.scipy.sparse.linalg import cg  # noqa: F401
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False
