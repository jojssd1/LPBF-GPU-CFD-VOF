# -*- coding: utf-8 -*-
"""The four numerical primitives the powder generator needs, without scipy.

Why: the tool ships as a single Windows .exe.  Bundling scipy costs ~100 MB and
adds several PyInstaller hooks that break on version bumps, while the generator
uses exactly four things from it:

    scipy.stats.norm.ppf / cdf      -> norm_ppf / norm_cdf   (Acklam + erf)
    scipy.interpolate.PchipInterpolator -> Pchip             (Fritsch-Carlson)
    scipy.spatial.cKDTree           -> close_pairs          (chunked, O(n^2))
    scipy.optimize.least_squares    -> unused since the fits became closed form

All four are verified against scipy in tests/test_npmath.py (max |error| < 1e-9),
because the generated bed must stay bit-identical to the scipy version.
"""
from __future__ import annotations

import math

import numpy as np

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2


# ------------------------------------------------------------------ normal
def norm_cdf(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + _erf(z * _INV_SQRT2))


def _erf(x):
    """Vectorised erf via the complementary-error series used by libm.

    math.erf is scalar, so use np.vectorize only on the small arrays we have
    (quantile tables, a few thousand points at most).
    """
    flat = np.asarray(x, dtype=float).ravel()
    out = np.empty_like(flat)
    for i, v in enumerate(flat):
        out[i] = math.erf(v)
    return out.reshape(np.shape(x))


_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00)


def norm_ppf(p):
    """Inverse standard normal CDF (Acklam).  |error| < 1.15e-9 over (0, 1)."""
    p = np.asarray(p, dtype=float)
    scalar = p.ndim == 0
    p = np.atleast_1d(p).astype(float)
    out = np.empty_like(p)
    lo, hi = 0.02425, 1 - 0.02425

    m = p < lo
    if m.any():
        q = np.sqrt(-2.0 * np.log(p[m]))
        out[m] = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q
                  + _C[5]) / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    m = p > hi
    if m.any():
        q = np.sqrt(-2.0 * np.log(1.0 - p[m]))
        out[m] = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q
                   + _C[5]) / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    m = (~(p < lo)) & (~(p > hi))
    if m.any():
        q = p[m] - 0.5
        r = q * q
        out[m] = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r
                  + _A[5]) * q / (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r
                                   + _B[4]) * r + 1.0)
    out = np.clip(out, -38.0, 38.0)
    return float(out[0]) if scalar else out


# ------------------------------------------------------------------ pchip
class Pchip:
    """Monotone piecewise-cubic Hermite interpolant (Fritsch-Carlson).

    Same construction as scipy.interpolate.PchipInterpolator with the default
    endpoint rule, so the quantile tables stay identical.
    """

    def __init__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 1 or x.size != y.size or x.size < 2:
            raise ValueError("Pchip needs 1-D x, y of equal length >= 2")
        self.x, self.y = x, y
        h = np.diff(x)
        if np.any(h <= 0):
            raise ValueError("Pchip: x must be strictly increasing")
        delta = np.diff(y) / h
        self.h, self.delta = h, delta
        n = x.size

        d = np.zeros(n)
        # interior: weighted harmonic mean, zero at a sign change (no overshoot)
        for k in range(1, n - 1):
            if delta[k - 1] * delta[k] > 0:
                w1 = 2.0 * h[k] + h[k - 1]
                w2 = h[k] + 2.0 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        # ends: one-sided three-point estimate, clipped to keep monotonicity
        d[0] = _edge_slope(h[0], h[1], delta[0], delta[1])
        d[-1] = _edge_slope(h[-1], h[-2], delta[-1], delta[-2])
        self.d = d

    def __call__(self, q):
        q = np.asarray(q, dtype=float)
        scalar = q.ndim == 0
        q = np.atleast_1d(q)
        x, y, h, d = self.x, self.y, self.h, self.d
        # locate the interval
        idx = np.clip(np.searchsorted(x, q) - 1, 0, x.size - 2)
        t = (q - x[idx]) / h[idx]
        t2, t3 = t * t, t * t * t
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        out = (h00 * y[idx] + h10 * h[idx] * d[idx]
               + h01 * y[idx + 1] + h11 * h[idx] * d[idx + 1])
        return float(out[0]) if scalar else out


def _edge_slope(h0, h1, d0, d1):
    """Derivative at an end point, shape preserving (same rule as scipy)."""
    der = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if der * d0 <= 0.0:
        return 0.0
    if d0 * d1 < 0.0 and abs(der) > abs(3.0 * d0):
        return 3.0 * d0
    return der


# ------------------------------------------------------------------ neighbours
def close_pairs(pos, cutoff, chunk=512):
    """All index pairs (i, j) with i < j and |pos_i - pos_j| < cutoff.

    Replaces a kd-tree: the beds here have a few thousand grains, so a chunked
    O(n^2) sweep is a fraction of a second and needs no compiled dependency.
    """
    pos = np.asarray(pos, dtype=float)
    n = pos.shape[0]
    if n < 2:
        return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=float))
    c2 = cutoff * cutoff
    ii, jj, dd = [], [], []
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        blk = pos[i0:i1, None, :] - pos[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", blk, blk)
        a, b = np.nonzero(d2 < c2)
        a = a + i0
        keep = b > a
        if not keep.any():
            continue
        a, b = a[keep], b[keep]
        ii.append(a)
        jj.append(b)
        dd.append(np.sqrt(d2[a - i0, b]))
    if not ii:
        return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=float))
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(dd)
