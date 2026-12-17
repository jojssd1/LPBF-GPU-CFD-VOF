"""Quasi-static free-surface morphology from the normal stress balance.

The surface shape h(x, y) satisfies the linearised Young-Laplace balance

    -sigma * laplacian(h) = p - p_ref       inside the liquid surface region
    (the assembled matrix is the SPD "-laplacian", h < 0 is a depression)

with h = 0 on its boundary (the pool edge, where the surface is flat).  For this
case the driving pressure is the hydrodynamic one: the recoil term is inactive
because p_sat(T) stays far below p_atm.
"""
from __future__ import annotations

import numpy as np


def capillary_height(pressure, mask, sigma: float, dx: float, dy: float,
                     p_ref: float | None = None):
    """Solve sigma*laplacian(h) = p - p_ref on the masked cells, h = 0 outside."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    p = np.asarray(pressure, dtype=float)
    m = np.asarray(mask, dtype=bool)
    if p.shape != m.shape or p.ndim != 2:
        raise ValueError("pressure and mask must be 2-D and the same shape")
    if sigma <= 0.0 or dx <= 0.0 or dy <= 0.0:
        raise ValueError("sigma and spacings must be positive")
    if not np.any(m):
        return np.zeros_like(p), {"h_min": 0.0, "h_max": 0.0, "n_cells": 0}

    if p_ref is None:
        # ambient reference: mean pressure of the cells just outside the mask
        edge = np.zeros_like(m)
        edge[1:, :] |= m[:-1, :]; edge[:-1, :] |= m[1:, :]
        edge[:, 1:] |= m[:, :-1]; edge[:, :-1] |= m[:, 1:]
        edge &= ~m
        p_ref = float(p[edge].mean()) if np.any(edge) else float(p[m].mean())

    ids = -np.ones(p.shape, dtype=np.int64)
    ids[m] = np.arange(int(m.sum()))
    n = int(m.sum())
    rows, cols, data = [], [], []
    rhs = np.zeros(n)
    diag = np.zeros(n)
    flat_ids = ids.ravel()
    shape = p.shape
    for axis, spacing in ((0, dy), (1, dx)):
        for step in (-1, 1):
            shifted = np.roll(ids, step, axis=axis)
            neighbour = np.roll(m, step, axis=axis)
            # roll wraps around; drop the wrapped line explicitly
            sl = [slice(None)] * 2
            sl[axis] = slice(0, 1) if step == 1 else slice(-1, None)
            shifted[tuple(sl)] = -1
            neighbour[tuple(sl)] = False
            c = sigma / (spacing * spacing)
            here = ids[m]
            there = shifted[m]
            diag += c
            inside = there >= 0
            rows.append(here[inside]); cols.append(there[inside])
            data.append(-c * np.ones(int(inside.sum())))
    # the assembled operator is the SPD "-laplacian", so sigma*(-lap) h = p - p_ref
    rhs[:] = -(p[m] - p_ref)
    matrix = sp.coo_matrix(
        (np.concatenate([diag] + data), (np.concatenate([np.arange(n)] + rows),
                                         np.concatenate([np.arange(n)] + cols))),
        shape=(n, n)).tocsc()
    h_flat, info = spla.cg(matrix, rhs, rtol=1e-12, maxiter=4000)
    if info != 0:
        raise RuntimeError("capillary solve did not converge (%d)" % info)
    h = np.zeros(p.shape)
    h[m] = h_flat
    grad = np.zeros_like(h)
    gy, gx = np.gradient(h, dy, dx)
    slope = float(np.max(np.hypot(gx, gy)))
    return h, {"h_min": float(h.min()), "h_max": float(h.max()),
               "n_cells": n, "p_ref": float(p_ref),
               "p_max": float(p[m].max()), "max_slope": slope,
               "linearisation_ok": bool(slope < 0.4)}
