"""Structured geometric multigrid for the cell-centred pressure operator.

The pressure system is A p = b with A = -V D(m G), assembled from six face
conductances per cell.  This module keeps that operator in array form, builds a
2:1 hierarchy by re-discretising the averaged conductances and exposes a V-cycle
as a preconditioner for pcg.

Used as a preconditioner, MG cannot change the answer: the outer CG still
enforces the true residual, so a poor hierarchy only costs iterations.
"""
from __future__ import annotations

import numpy as np

from .viscous import component_lattice


def face_conductance(mesh, weight, geom: dict):
    """Six-face conductances w = area/dist * mobility, zero on the walls."""
    dims = (geom["nx"], geom["ny"], geom["nz"])
    weight = np.asarray(weight, dtype=float)
    out = []
    for axis in range(3):
        shape = list(dims)
        shape[axis] += 1
        array = np.zeros(shape)
        lattice = component_lattice(mesh, axis, geom)
        value = mesh.area[lattice] / mesh.dist[lattice] * weight[lattice]
        sl = [slice(None)] * 3
        sl[axis] = slice(1, -1)
        array[tuple(sl)] = value.reshape([d - (1 if k == axis else 0)
                                          for k, d in enumerate(dims)])
        out.append(array)
    return tuple(out)


def apply_operator(p, cond):
    """(A p)_c = sum_f w_f (p_c - p_f); walls carry zero conductance."""
    cx, cy, cz = cond
    diag = (cx[:-1] + cx[1:]) + (cy[:, :-1] + cy[:, 1:]) + (cz[:, :, :-1] + cz[:, :, 1:])
    out = diag * p
    out[1:, :, :] -= cx[1:-1, :, :] * p[:-1, :, :]
    out[:-1, :, :] -= cx[1:-1, :, :] * p[1:, :, :]
    out[:, 1:, :] -= cy[:, 1:-1, :] * p[:, :-1, :]
    out[:, :-1, :] -= cy[:, 1:-1, :] * p[:, 1:, :]
    out[:, :, 1:] -= cz[:, :, 1:-1] * p[:, :, :-1]
    out[:, :, :-1] -= cz[:, :, 1:-1] * p[:, :, 1:]
    return out, diag


def _coarsen(cond, dims):
    cx, cy, cz = cond
    nx2, ny2, nz2 = dims[0] // 2, dims[1] // 2, dims[2] // 2
    cx2 = cx[0::2].reshape(nx2 + 1, ny2, 2, nz2, 2).mean(axis=(2, 4))
    cy2 = cy[:, 0::2].reshape(nx2, 2, ny2 + 1, nz2, 2).mean(axis=(1, 4))
    cz2 = cz[:, :, 0::2].reshape(nx2, 2, ny2, 2, nz2 + 1).mean(axis=(1, 3))
    return (cx2, cy2, cz2), (nx2, ny2, nz2)


def _restrict(r, dims):
    nx2, ny2, nz2 = dims[0] // 2, dims[1] // 2, dims[2] // 2
    return r.reshape(nx2, 2, ny2, 2, nz2, 2).mean(axis=(1, 3, 5))


def _prolong(e):
    return e.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)


def _assemble_sparse(cond, dims):
    """Sparse coarsest operator (a dense solve blows up for wide coarse grids)."""
    import scipy.sparse as sp

    n = int(np.prod(dims))
    ids = np.arange(n).reshape(dims)
    diag = ((cond[0][:-1] + cond[0][1:]).ravel() + (cond[1][:, :-1] + cond[1][:, 1:]).ravel()
            + (cond[2][:, :, :-1] + cond[2][:, :, 1:]).ravel())
    rows, cols, data = [np.arange(n)], [np.arange(n)], [diag]
    for axis in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        a = ids[tuple(lo)].ravel()
        b = ids[tuple(hi)].ravel()
        w = cond[axis][tuple([slice(1, -1) if k == axis else slice(None) for k in range(3)])].ravel()
        rows += [a, b]
        cols += [b, a]
        data += [-w, -w]
    return sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(n, n)).tocsc()


class StructuredMG:
    """V-cycle for the variable-coefficient pressure operator."""

    def __init__(self, cond, dims, sweeps=(2, 2), omega: float = 0.7, min_size: int = 4):
        self.levels = []
        current, current_dims = cond, tuple(int(d) for d in dims)
        while True:
            _, diag = apply_operator(np.zeros(current_dims), current)
            self.levels.append({"cond": current, "dims": current_dims, "diag": diag})
            if min(current_dims) <= min_size or any(d % 2 for d in current_dims):
                break
            current, current_dims = _coarsen(current, current_dims)
        coarsest = self.levels[-1]
        coarsest["dense"] = _assemble_sparse(coarsest["cond"], coarsest["dims"])
        self.pre, self.post = sweeps
        self.omega = float(omega)
        self.iterations = 0

    def _smooth(self, level, x, b, sweeps):
        cond, diag = level["cond"], level["diag"]
        for _ in range(sweeps):
            residual = b - apply_operator(x, cond)[0]
            x += self.omega * residual / diag
        return x

    def _vcycle(self, index, b):
        level = self.levels[index]
        if index == len(self.levels) - 1:
            import scipy.sparse.linalg as spla
            return spla.spsolve(level["dense"], b.ravel()).reshape(level["dims"])
        x = np.zeros_like(b)
        x = self._smooth(level, x, b, self.pre)
        residual = b - apply_operator(x, level["cond"])[0]
        coarse = self._vcycle(index + 1, _restrict(residual, level["dims"]))
        x = x + _prolong(coarse)
        x = self._smooth(level, x, b, self.post)
        return x

    def __call__(self, r):
        self.iterations += 1
        return self._vcycle(0, np.asarray(r, dtype=float).reshape(self.levels[0]["dims"])).ravel()
