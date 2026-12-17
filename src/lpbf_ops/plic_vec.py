"""Vectorised PLIC kernels: the whole field in a handful of numpy operations.

The scalar plic_volume integrates a piecewise-quadratic in x by splitting at
breakpoints, which cannot be vectorised directly because every cell has its own
breakpoints.  Rewriting the same integral with u = alpha - nx*x gives

    V = (1/nx) * ( F(alpha) - F(alpha - nx) ),      F'(u) = area2d(ny, nz, u),

so the only ingredient is the ANTIDERIVATIVE of the 2D area, which is a piecewise
cubic with five branches.  Each branch is evaluated for every element and selected
by np.where, so the result is exact (no quadrature) and fully vectorised.
"""
from __future__ import annotations

import numpy as np


def area2d_many(a, b, c):
    """area2d for arrays: area of {(x,y) in [0,1]^2 : a x + b y <= c}."""
    a = np.abs(np.asarray(a, dtype=float))
    b = np.abs(np.asarray(b, dtype=float))
    c = np.asarray(c, dtype=float)
    ab = a*b
    safe = np.maximum(ab, 1e-300)
    m = np.minimum(a, b)
    M = np.maximum(a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        tri = c*c/(2.0*safe)
        hexa = (c - 0.5*m)/np.maximum(M, 1e-300)
        comp = 1.0 - (a + b - c)**2/(2.0*safe)
    out = np.where(c <= 0.0, 0.0,
          np.where(c >= a + b, 1.0,
          np.where(c <= m, tri,
          np.where(c >= M, comp, hexa))))
    # degenerate axes: fall back to the 1-D clip
    one_d = (a < 1e-15) | (b < 1e-15)
    if np.any(one_d):
        den = np.where(a < 1e-15, b, a)
        out = np.where(one_d, np.clip(c/np.maximum(den, 1e-300), 0.0, 1.0), out)
    both_zero = (a < 1e-15) & (b < 1e-15)
    if np.any(both_zero):
        out = np.where(both_zero, (c > 0.0).astype(float), out)
    return out


def antideriv2d(a, b, c):
    """F(c) = integral_0^c area2d(a, b, u) du, piecewise cubic, vectorised."""
    a = np.abs(np.asarray(a, dtype=float))
    b = np.abs(np.asarray(b, dtype=float))
    c = np.asarray(c, dtype=float)
    ab = np.maximum(a*b, 1e-300)
    m = np.minimum(a, b)
    M = np.maximum(a, b)
    one_d = (a < 1e-15) | (b < 1e-15)
    a_s = np.where(one_d, np.maximum(a, b), a)
    b_s = np.where(one_d, 1.0, b)
    ab = np.where(one_d, a_s, ab)
    m = np.where(one_d, 0.0, m)
    M = np.where(one_d, a_s, M)
    cc = np.clip(c, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        F_m = m**3/(6.0*ab)
        F_M = F_m + ((M - 0.5*m)**2 - (0.5*m)**2)/(2.0*M)
        F_tot = F_M + m - m**3/(6.0*ab)
        v0 = cc**3/(6.0*ab)
        v1 = F_m + ((cc - 0.5*m)**2 - (0.5*m)**2)/(2.0*M)
        v2 = F_M + (cc - M) - (m**3 - (m + M - cc)**3)/(6.0*ab)
        v3 = F_tot + (cc - (m + M))
    out = np.where(cc <= m, v0,
          np.where(cc <= M, v1,
          np.where(cc <= m + M, v2, v3)))
    out = np.where(c <= 0.0, 0.0, out)
    # Doubly degenerate case (rank-1 normal, i.e. an AXIS-ALIGNED interface).
    # area2d(0,0,u) is the step 1{u>0}, so F(c) = max(c,0) exactly and
    # V = clip(alpha/nx, 0, 1).  Without this override the one_d branch above
    # sets ab = 0 and F_m = m^3/(6*ab) = 0/0 = NaN, which made EVERY axis-aligned
    # normal return NaN.  That is the most common configuration in practice, and
    # the 400-random-normal test never produced an exact zero, so it was missed.
    both_zero = (np.asarray(a) < 1e-15) & (np.asarray(b) < 1e-15)
    out = np.where(both_zero, np.maximum(np.asarray(c), 0.0), out)
    return out


def plic_volume_many(n, alpha):
    """Vectorised plic_volume: n is (..., 3), alpha is (...), both broadcast."""
    n = np.asarray(n, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    nrm = np.sqrt((n*n).sum(axis=-1))
    safe = np.maximum(nrm, 1e-300)
    u = n/safe[..., None]
    a = alpha/nrm + np.sum(np.abs(np.where(u < 0.0, u, 0.0)), axis=-1)
    w = np.abs(u)
    k = np.argmax(w, axis=-1)
    order = np.argsort(-w, axis=-1)
    ws = np.take_along_axis(w, order, axis=-1)
    nx = ws[..., 0]; ny = ws[..., 1]; nz = ws[..., 2]
    hi = alpha_max = ws.sum(axis=-1)
    return np.where(nrm < 1e-30,
                    (a > 0.0).astype(float),
                    (antideriv2d(ny, nz, a) - antideriv2d(ny, nz, a - nx))/nx)


def plic_dvolume_many(n, alpha):
    """Vectorised dV/dalpha = (area2d(alpha) - area2d(alpha - nx))/nx/|n|."""
    n = np.asarray(n, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    nrm = np.sqrt((n*n).sum(axis=-1))
    safe = np.maximum(nrm, 1e-300)
    u = n/safe[..., None]
    a = alpha/nrm + np.sum(np.abs(np.where(u < 0.0, u, 0.0)), axis=-1)
    w = np.abs(u)
    order = np.argsort(-w, axis=-1)
    ws = np.take_along_axis(w, order, axis=-1)
    nx = ws[..., 0]; ny = ws[..., 1]; nz = ws[..., 2]
    d = (area2d_many(ny, nz, a) - area2d_many(ny, nz, a - nx))/nx
    return d/nrm


def plic_alpha_many(n, phi, iters=56):
    """Vectorised inverse of plic_volume: one bisection vectorised over the field.

    Newton was tried first: it is 20x faster per call but STALLS at the kinks of
    V (measured max residual 1.5e-4), and the bisection polish needed to repair
    that costs back all of the gain.  A vectorised bisection is simpler, exact to
    5.6e-16, and still 80x faster than the per-cell scalar solve it replaces.
    """
    n = np.asarray(n, dtype=float)
    phi = np.clip(np.asarray(phi, dtype=float), 0.0, 1.0)
    lo = -np.sum(np.abs(np.where(n < 0.0, n, 0.0)), axis=-1)
    hi = np.sum(np.abs(np.where(n > 0.0, n, 0.0)), axis=-1)
    lo0, hi0 = lo.copy(), hi.copy()
    for _ in range(int(iters)):
        mid = 0.5*(lo + hi)
        v = plic_volume_many(n, mid)
        go = v < phi
        lo = np.where(go, mid, lo)
        hi = np.where(go, hi, mid)
    a = 0.5*(lo + hi)
    return np.where(phi <= 0.0, lo0, np.where(phi >= 1.0, hi0, a))
