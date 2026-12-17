"""GPU viscous predictor: same discrete operator as the CPU version.

The operator is still a seven-point stencil, so the pressure kernels are reused:
the six coupling coefficients live in three face arrays and everything else
(wall Dirichlet terms, Darcy drag, the mass term) sits on the diagonal.
"""
from __future__ import annotations

import numpy as np

from .faces import FaceMesh
from .viscous import component_lattice, uniform_geometry


def sparse_cg_solve(matrix, rhs, rtol: float = 1e-13, maxiter: int = 20000):
    """Solve the assembled sparse system on the device.

    The matrix is the one the CPU path builds, so parity is guaranteed by
    construction; only the conjugate-gradient iterations move.  Jacobi is
    mandatory: the variable-mu operator has a 100:1 contrast between the liquid
    and the gas, and the unpreconditioned solver does not converge at all.
    """
    import cupy as cp
    import cupyx.scipy.sparse as csp
    import scipy.sparse as sp
    from cupyx.scipy.sparse.linalg import cg

    A = csp.csr_matrix(matrix)
    diagonal = matrix.diagonal()
    M = csp.csr_matrix(sp.diags(1.0 / np.where(diagonal > 0.0, diagonal, 1.0)))
    x, info = cg(A, cp.asarray(rhs), rtol=rtol, atol=0.0, maxiter=maxiter, M=M)
    if info != 0:
        raise RuntimeError("GPU CG did not converge (info=%d)" % int(info))
    return cp.asnumpy(x)


def component_operator(mesh: FaceMesh, axis: int, geom: dict, rho: float, mu: float,
                       dt: float, free_top: bool = False, symmetry=None, drag=None):
    """Coupling arrays and diagonal for one MAC component (matches mac_viscous_matrix)."""
    shape = (geom["nx"], geom["ny"], geom["nz"])
    dims = tuple(d - (1 if k == axis else 0) for k, d in enumerate(shape))
    h = (geom["dx"], geom["dy"], geom["dz"])
    volume = geom["volume"]
    c = [mu * (volume / h[j]) / h[j] for j in range(3)]

    cond = []
    for j in range(3):
        shp = list(dims)
        shp[j] += 1
        cond.append(np.full(shp, c[j], dtype=float))

    # a cell couples to its +1 neighbour unless it is the last, and to its -1
    # neighbour unless it is the first: 2c inside, 1c at either end
    diag = np.zeros(dims, dtype=float)
    for j in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[j] = slice(0, -1)        # cells 0 .. n-2 own a +1 neighbour
        hi[j] = slice(1, None)      # cells 1 .. n-1 own a -1 neighbour
        diag[tuple(lo)] += c[j]
        diag[tuple(hi)] += c[j]

    sym_axis, sym_side = (None, 0) if symmetry is None else (int(symmetry[0]), int(symmetry[1]))
    for j in range(3):
        if j != axis and j == sym_axis:
            if sym_side < 0:
                continue
        coefficient = c[j] * (1.0 if j == axis else 2.0)
        lo = [slice(None)] * 3
        lo[j] = 0
        diag[tuple(lo)] += coefficient
        if sym_side > 0 and j == sym_axis and j != axis:
            continue
        if not (free_top and j == 2 and j != axis):
            hi = [slice(None)] * 3
            hi[j] = -1
            diag[tuple(hi)] += coefficient

    if drag is not None:
        extra = np.asarray(drag, dtype=float)
        if extra.shape != dims:
            raise ValueError("drag must have the component shape %s" % (dims,))
        diag += extra * volume

    diag += rho * volume / dt
    return tuple(cond), diag


def viscous_predict_gpu(mesh: FaceMesh, velocities, dt: float, rho: float, mu: float,
                        body_force=None, free_top: bool = False, symmetry=None,
                        top_shear=None, drag_face=None, rtol: float = 1e-12,
                        use_mg: bool = False):
    """One implicit viscous step on the device; returns the three MAC arrays.

    use_mg defaults to False on purpose: the mass term makes the operator
    diagonally dominant, so Jacobi-CG converges in ~12 iterations and building a
    multigrid hierarchy per component per step costs far more than it saves.
    """
    import cupy as cp

    from .mg_gpu import GpuMG, pcg_gpu

    geom = uniform_geometry(mesh)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    volume = geom["volume"]
    result, info = [], {"iterations": [], "relative_residual": []}
    for axis, velocity in enumerate(velocities):
        component = np.asarray(velocity, dtype=float)
        expected = list(shape)
        expected[axis] += 1
        if component.shape != tuple(expected):
            raise ValueError("component %d must have shape %s" % (axis, tuple(expected)))
        free = free_top or (top_shear is not None and axis < 2)
        drag = None
        if drag_face is not None:
            drag = np.asarray(drag_face, dtype=float)
            if drag.size == mesh.n_faces:
                dims = tuple(d - (1 if k == axis else 0) for k, d in enumerate(shape))
                drag = drag[component_lattice(mesh, axis, geom).ravel()].reshape(dims)
        cond, diag = component_operator(mesh, axis, geom, rho, mu, dt, free, symmetry, drag)

        interior = np.arange(1, shape[axis])
        dims = tuple(d - (1 if k == axis else 0) for k, d in enumerate(shape))
        previous = np.take(component, interior, axis=axis)
        rhs = rho * volume / dt * previous.ravel()
        if body_force is not None:
            force = np.take(np.asarray(body_force[axis], dtype=float), interior, axis=axis)
            rhs = rhs + volume * force.ravel()
        if top_shear is not None and axis < 2:
            tau = np.asarray(top_shear[axis], dtype=float)
            rhs = rhs.reshape(dims)
            rhs[:, :, -1] += tau * (geom["dx"] * geom["dy"])
            rhs = rhs.ravel()

        precond = GpuMG(cond, dims, diag0=diag) if use_mg else None
        solved, iterations, residual = pcg_gpu(cond, dims, rhs, rtol=rtol,
                                               precond=precond, diag0=diag)
        cp.cuda.Stream.null.synchronize()
        out = component.copy()
        np.moveaxis(out, axis, 0)[interior] = np.moveaxis(solved.reshape(dims), axis, 0)
        result.append(out)
        info["iterations"].append(int(iterations))
        info["relative_residual"].append(float(residual))
    return tuple(result), info
