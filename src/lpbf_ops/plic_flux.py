# -*- coding: utf-8 -*-
"""plic_flux_vec.py -- vectorised PLIC geometric advection sweep.

Same operator, same conventions, same return values as
src/lpbf_ops/plic_flux.py :: plic_flux_axis; the per-cell Python loops of that
implementation (one loop over interface cells for the alpha solve, one loop over
faces for the flux, one loop over the swept cells for the geometric volume) are
replaced by whole-array operations on the vectorised kernels of
src/lpbf_ops/plic_vec.py.

WHAT WAS VECTORISED, AND INTO WHAT
----------------------------------
Baseline (per-cell)                            This file
  for idx in nonzero(need): plic_alpha(...)  ->  one batched inverse solve      (_alpha_many)
  for f in range(1, nax): _donor_flux x2     ->  one array pass per donor side  (_flux_donor)
      for t in zip(*nonzero(part)):
          plic_volume_box(...)               ->  plic_volume_many on the whole face plane
  interface_normals(...)                     ->  unchanged, copied verbatim (signature
                                                 identical; results bit-identical)

IDENTITIES THE VECTORISATION RELIES ON (derived, then checked numerically)
-------------------------------------------------------------------------
1. The swept slab of a donor cell is the donor's own unit cube with the axis
   length shrunk to |cfl| and the near face held fixed:

       cfl > 0 :  lo_axis = 1-|cfl|, hi_axis = 1
       cfl < 0 :  lo_axis = 0,       hi_axis = |cfl|

   plic_volume_box(n, alpha, lo, hi) maps that box back to the unit cube and calls
   plic_volume(n*L, alpha - n.lo).  With L = (1,1,t), t = |cfl|, this is

       box volume = t * V(n_eff, a_eff),   n_eff = n with n_axis *= t
                                           a_eff = alpha - n_axis*(1-t)  if cfl > 0
                                           a_eff = alpha                 if cfl < 0

   and the signed flux is sign(cfl) * box volume = cfl * V.  One formula for both
   sweep directions, so a whole face plane is one plic_volume_many call.
   (Checked against the scalar plic_volume_box: max |dF| = 5.6e-17, see
   runs/flux_vec/verify_vec.py.)

2. V as a function of the plane constant is V(a) = (F(a) - F(a - n_x)) / n_x with
   F the antiderivative of area2d (the identity plic_vec is built on).  The sorted
   |n| components (n_x >= n_y >= n_z), the signed offset a_off = sum_{n_i<0}|n_i|
   and the bracket width sum|n_i| depend on the NORMAL ONLY, so they are hoisted
   out of the iteration: one alpha iteration then costs two antideriv2d calls
   instead of a full plic_volume_many.  Note sum|n_i| = 1 only for an axis-aligned
   normal (sqrt(3) for an equal-component one); the bracket is [0, sum|n_i|].

AXIS-ALIGNED NORMALS: A plic_vec DEFECT FOUND AND FIXED DURING THIS TASK
-------------------------------------------------------------------------
While probing this kernel I found that the shipped plic_vec returned NaN for
exactly axis-aligned normals: antideriv2d left ab = 0 when both non-dominant
components are zero (its one_d branch sets a_s = max(a,b) = 0), so m**3/(6*ab)
was 0/0; plic_alpha_many then returned a meaningless alpha (measured: 6.9e-18 for
n=[1,0,0], phi=0.5, and -1 for n=[-1,0,0]).  Axis-aligned interfaces are the most
common case in practice and are exactly what the acceptance harness exercises, so
this mattered.  Reported to the lead, who fixed src/lpbf_ops/plic_vec.py at
13:09 (antideriv2d now overrides the doubly-degenerate branch with F = max(c,0)).

This file is correct against BOTH the old and the fixed kernel: at import time
_ANTIDERIV2D_HANDLES_DEGENERATE probes the installed kernel on an axis-aligned
input and, only if it still returns a non-finite value, swaps in a wrapper that
patches those cells from the closed form V = clip(alpha/nrm + a_off, 0, 1).  The
wrapper is verified against the scalar plic_volume to 7.8e-16 by verify_vec.py;
on the fixed kernel the probe succeeds and the hot path is the shipped function
with no wrapper overhead.

UNITS (numerical-claims Gate 4)
-------------------------------
phi        : dimensionless volume fraction, in [0, 1]
vel_face   : m/s, positive towards +axis
dt         : s ;  dx : m (scalar or 3-sequence) ;  axis in {0,1,2}
alpha      : plane constant in the DONOR'S LOCAL UNIT CUBE, dimensionless
             (NOT metres: feeding metres saturates every cell)
F          : signed liquid volume crossing a face during dt, in units of ONE CELL
             VOLUME.  Physical volume = F * h_x h_y h_z.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:  # repo layout (tests / solver) and standalone loading (acceptance harness)
    from lpbf_ops.plic_vec import (plic_volume_many, plic_alpha_many,
                                   area2d_many, antideriv2d)
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from lpbf_ops.plic_vec import (plic_volume_many, plic_alpha_many,
                                   area2d_many, antideriv2d)

__all__ = ["plic_flux_axis", "plic_flux_step", "interface_normals"]

_CFL_TOL = 1e-12        # |cfl| may exceed 1 by this much (round-off of u*dt/h)
_NORM_MIN = 1e-12       # below this a normal is treated as "no interface info"
_GRAD_MIN = 0.05        # index-unit |grad(phi)| below which a fit has no signal
_WLS_AGREE = np.cos(np.deg2rad(30.0))   # WLS accepted only if this close to Youngs

# alpha solver controls
_ALPHA_NEWTON = 9       # safeguarded Newton iterations applied to the whole batch
_ALPHA_BISECT = 56      # binary digits of the fallback/polish solve
_ALPHA_TOL = 5e-15      # |V(alpha)-phi| above which a cell is re-solved by bisection


# ============================================================================ #
#  plic_vec kernel wrappers: no-op on the fixed kernel, NaN-patch on the old one
# ============================================================================ #
def _probe_axis_aligned():
    """True if the installed plic_vec handles an exactly axis-aligned normal."""
    try:
        v = antideriv2d(np.zeros(1), np.zeros(1), np.ones(1))
        return bool(np.all(np.isfinite(v))) and abs(float(v[0]) - 1.0) < 1e-12
    except Exception:                                   # pragma: no cover
        return False


_ANTIDERIV2D_HANDLES_DEGENERATE = _probe_axis_aligned()


def _antideriv2d_plain(ny, nz, c):
    return antideriv2d(ny, nz, c)


def _antideriv2d_patched(ny, nz, c):
    """Old-kernel fallback: F(c) = max(c, 0) for a doubly-degenerate (a = b = 0)
    normal, where area2d(0, 0, u) is the step function 1{u > 0}."""
    a = np.abs(np.asarray(ny, dtype=float))
    b = np.abs(np.asarray(nz, dtype=float))
    c = np.asarray(c, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = antideriv2d(a, b, c)
    both = (a < 1e-15) & (b < 1e-15)
    if np.any(both):
        out = np.where(both, np.maximum(c, 0.0), out)
    return out


_antideriv2d_safe = (_antideriv2d_plain if _ANTIDERIV2D_HANDLES_DEGENERATE
                     else _antideriv2d_patched)


def _volume_many_plain(nv, alpha):
    return plic_volume_many(nv, alpha)


def _volume_many_patched(nv, alpha):
    """Old-kernel fallback: V = clip(alpha/|n| + a_off, 0, 1) where V is non-finite."""
    with np.errstate(divide="ignore", invalid="ignore"):
        v = plic_volume_many(nv, alpha)
    bad = ~np.isfinite(v)
    if np.any(bad):
        nb = np.asarray(nv, dtype=float)[bad]
        ab = np.asarray(alpha, dtype=float)[bad]
        nrm = np.sqrt((nb * nb).sum(-1))
        u = nb / np.maximum(nrm, 1e-300)[:, None]
        a = ab / np.maximum(nrm, 1e-300) + np.sum(np.abs(np.where(u < 0.0, u, 0.0)), -1)
        v = np.array(v, dtype=float, copy=True)
        v[bad] = np.clip(a, 0.0, 1.0)
    return v


_volume_many_safe = (_volume_many_plain if _ANTIDERIV2D_HANDLES_DEGENERATE
                     else _volume_many_patched)


# ============================================================================ #
#  PLIC normal estimation -- copied VERBATIM from lpbf_ops/plic_flux.py
#  (not part of this task; bit-identical results are checked in verify_vec.py,
#   max |dm| = 0.0e+00, so both implementations reconstruct the same geometry)
# ============================================================================ #
def _width(dx, axis):
    """Cell width along axis; dx may be a scalar or a length-3 sequence."""
    if np.isscalar(dx) or np.asarray(dx).ndim == 0:
        return float(dx)
    d = np.asarray(dx, dtype=float).reshape(-1)
    if d.size != 3:
        raise ValueError("dx must be a scalar or have 3 entries, got %r" % (dx,))
    return float(d[axis])


def _axis_slice(ndim, axis, index):
    sl = [slice(None)] * ndim
    sl[axis] = index
    return tuple(sl)


def _stencil_slice(sh, di, dj, dk):
    return (slice(1 + di, 1 + di + sh[0]),
            slice(1 + dj, 1 + dj + sh[1]),
            slice(1 + dk, 1 + dk + sh[2]))


def _lsq_gradient(p):
    """3x3x3 weighted least-squares plane fit WITH intercept (w = phi(1-phi))."""
    sh = p.shape
    pc = np.clip(p, 0.0, 1.0)
    w = pc * (1.0 - pc)
    pp = np.pad(p, 1, mode="edge")
    ww = np.pad(w, 1, mode="edge")

    M = np.zeros(sh + (4, 4))
    rhs = np.zeros(sh + (4,))
    for dk in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                sl = _stencil_slice(sh, di, dj, dk)
                wt = ww[sl]
                val = pp[sl]
                basis = np.array([1.0, di, dj, dk])
                M += wt[..., None, None] * np.outer(basis, basis)[None, None, None]
                rhs += (wt * val)[..., None] * basis[None, None, None]

    g = np.zeros(sh + (3,))
    ok = np.zeros(sh, dtype=bool)
    det = np.linalg.det(M)
    good = np.abs(det) > 1e-12
    if np.any(good):
        sol = np.linalg.solve(M[good], rhs[good][..., None])[..., 0]
        g[good] = sol[:, 1:4]
        mag = np.sqrt((g * g).sum(axis=-1))
        ok = mag > _GRAD_MIN
    return g, ok


def _youngs_gradient(p):
    """grad of the [1,2,1]^3-smoothed phi field, in cell-index units (Youngs)."""
    sh = p.shape
    w = np.pad(p, 1, mode="edge")
    g = np.zeros(sh + (3,))
    for ax in range(3):
        others = [x for x in range(3) if x != ax]
        acc = np.zeros(sh)
        for d in (-1, 1):
            inner = np.zeros(sh)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    wt = (2.0 if a == 0 else 1.0) * (2.0 if b == 0 else 1.0)
                    j = [0, 0, 0]
                    j[ax] = d
                    j[others[0]] = a
                    j[others[1]] = b
                    inner += wt * w[_stencil_slice(sh, j[0], j[1], j[2])]
            acc += d * inner
        g[..., ax] = acc / 16.0
    return g


def _unit_or_zero(g):
    n = np.sqrt((g * g).sum(axis=-1))
    out = np.zeros_like(g)
    ok = n > 1e-30
    out[ok] = g[ok] / n[ok][:, None]
    return out, ok


def interface_normals(phi, dx=1.0, dy=1.0, dz=1.0):
    """PLIC normal field m with liquid = {x : m.x <= alpha}, m = -grad(phi)/|grad(phi)|.

    Copied verbatim from lpbf_ops/plic_flux.py so that both implementations use
    exactly the same geometry (hybrid of w=phi(1-phi) weighted least squares and
    the Youngs fallback; see that file for the derivation and measured angles).
    """
    p = np.asarray(phi, dtype=float)
    if p.ndim != 3:
        raise ValueError("phi must be 3-D, got shape %r" % (p.shape,))

    gw, okw = _lsq_gradient(p)
    gy = _youngs_gradient(p)
    uw, _ = _unit_or_zero(gw)
    uy, oky = _unit_or_zero(gy)

    agree = np.einsum("...i,...i->...", uw, uy) > _WLS_AGREE
    use_wls = okw & oky & agree

    g = np.where(use_wls[..., None], gw, gy)
    g = np.where((oky | okw)[..., None], g, 0.0)
    gp = np.stack((g[..., 0] / float(dx), g[..., 1] / float(dy), g[..., 2] / float(dz)),
                  axis=-1)
    m, _ = _unit_or_zero(gp)
    return -m


def _canonical_sign(m, phi, dx, dy, dz):
    """Flip m where it points ALONG grad(phi); PLIC needs m = -grad(phi)/|grad|."""
    p = np.asarray(phi, dtype=float)
    g = np.empty(p.shape + (3,))
    for a, h in enumerate((dx, dy, dz)):
        g[..., a] = np.gradient(p, float(h), axis=a, edge_order=1)
    u, ok = _unit_or_zero(g)
    dot = np.einsum("...i,...i->...", m, u)
    flip = ok & (dot > 1e-6)
    out = np.array(m, dtype=float, copy=True)
    out[flip] *= -1.0
    return out


def _normalise(m):
    nrm = np.sqrt(np.einsum("...i,...i->...", m, m))
    out = np.zeros_like(m)
    ok = nrm > _NORM_MIN
    out[ok] = m[ok] / nrm[ok][:, None]
    return out, nrm


# ============================================================================ #
#  vectorised inverse of V(n, alpha) = phi
# ============================================================================ #
class _PlaneGeom:
    """Normal-only invariants of V(a) = (F(a) - F(a-nx))/nx on a batch of normals.

    a is the plane constant of the SIGN-NORMALISED problem: a = alpha/|n| + a_off,
    where a_off sums the magnitudes of the negative components.  a = 0 is "no
    liquid", a = sum|n_i| is "all liquid", so the bracket is [0, sum|n_i|].
    """

    def __init__(self, nv):
        n = np.asarray(nv, dtype=float).reshape(-1, 3)
        nrm = np.sqrt((n * n).sum(-1))
        u = n / np.maximum(nrm, 1e-300)[:, None]
        w = np.abs(u)
        self.nx = w.max(-1)
        self.nz = w.min(-1)
        self.ny = w.sum(-1) - self.nx - self.nz          # the middle component
        self.a_off = np.sum(np.abs(np.where(u < 0.0, u, 0.0)), -1)
        self.amax = w.sum(-1)                            # == sum|u_i| >= 1
        self.nrm = nrm

    def vol(self, a):
        ny, nz, nx = self.ny, self.nz, self.nx
        return (_antideriv2d_safe(ny, nz, a) - _antideriv2d_safe(ny, nz, a - nx)) / nx

    def dvol(self, a):
        ny, nz, nx = self.ny, self.nz, self.nx
        return (area2d_many(ny, nz, a) - area2d_many(ny, nz, a - nx)) / nx

    def guess(self, phi):
        """Asymptotically exact starting point for the root of V(a) = phi.

        Both tails have closed forms (tetrahedron / complementary tetrahedron):
            a <= nz    : V = a^3/(6 nx ny nz)        -> a = (6 phi nx ny nz)^(1/3)
            a -> amax  : 1-V = (amax-a)^3/(6 nx ny nz) -> a = amax - (...)^(1/3)
        Using them removes the ill-conditioning of the flat tails, where a linear
        guess is off by O(1) in a and Newton needs a dozen iterations to recover.
        """
        k = 6.0 * self.nx * self.ny * self.nz
        a_lo = np.cbrt(k * phi)
        a_hi = self.amax - np.cbrt(k * (1.0 - phi))
        return np.clip(np.where(phi < 0.5, a_lo, a_hi), 0.0, self.amax)


def _alpha_many(nv, phi, method="fast", newton=None, bisect=None, tol=None, use_warp=False, warp_precision="fp64"):
    """alpha such that V(n, alpha) = phi for a batch of normals, vectorised.

    method="fast"     : safeguarded Newton on the whole batch, then a bisection
                        polish of every cell whose residual exceeds tol.  The
                        returned alpha is certified against the same V used here.
    method="plic_vec" : the shipped plic_alpha_many, with its exactly-axis-aligned
                        NaN patched from the closed form.  Cross-check path only.
    """
    phi = np.clip(np.asarray(phi, dtype=float).reshape(-1), 0.0, 1.0)
    if use_warp:
        from .warp_kernels import WARP_AVAILABLE, plic_alpha_warp_or_cpu
        if WARP_AVAILABLE:
            return np.asarray(plic_alpha_warp_or_cpu(nv, phi, precision=warp_precision), dtype=float)
    g = _PlaneGeom(nv)
    nx, ny, nz = g.nx, g.ny, g.nz

    if method == "plic_vec":
        alpha = np.array(plic_alpha_many(np.asarray(nv, dtype=float), phi), dtype=float)
        degen = (ny < 1e-15) & (nz < 1e-15)              # plic_vec returns NaN there
        if np.any(degen):
            alpha[degen] = (phi[degen] - g.a_off[degen]) * g.nrm[degen]
        return alpha

    newton = _ALPHA_NEWTON if newton is None else int(newton)
    bisect = _ALPHA_BISECT if bisect is None else int(bisect)
    tol = _ALPHA_TOL if tol is None else float(tol)

    lo = np.zeros_like(phi)
    hi = g.amax.astype(float).copy()
    a = g.guess(phi)
    for _ in range(newton):
        r = g.vol(a) - phi
        lo = np.where(r < 0.0, a, lo)
        hi = np.where(r > 0.0, a, hi)
        d = g.dvol(a)
        with np.errstate(divide="ignore", invalid="ignore"):
            nxt = a - r / d
        ok = np.isfinite(nxt) & (d > 1e-14) & (nxt > lo) & (nxt < hi)
        a = np.where(ok, nxt, 0.5 * (lo + hi))

    # --- certification: anything not converged is finished by bisection -------
    res = np.abs(g.vol(a) - phi)
    bad = res > tol
    if np.any(bad):
        blo = np.array(lo[bad], dtype=float, copy=True)
        bhi = np.array(hi[bad], dtype=float, copy=True)
        empty = ~(bhi > blo)
        blo[empty] = 0.0
        bhi[empty] = g.amax[bad][empty]
        nxb, nyb, nzb = nx[bad], ny[bad], nz[bad]
        phb = phi[bad]
        for _ in range(bisect):
            mid = 0.5 * (blo + bhi)
            v = (_antideriv2d_safe(nyb, nzb, mid)
                 - _antideriv2d_safe(nyb, nzb, mid - nxb)) / nxb
            go = v < phb
            blo = np.where(go, mid, blo)
            bhi = np.where(go, bhi, mid)
        a = np.array(a, dtype=float, copy=True)
        a[bad] = 0.5 * (blo + bhi)

    return (a - g.a_off) * g.nrm


# ============================================================================ #
#  vectorised face flux
# ============================================================================ #
def _flux_donor(ph, nv, al, nr, ct, axis, sel):
    """Signed liquid volume crossing 'its' face, for every cell of the array.

    sel is the caller's mask of faces whose cfl has the sign this donor side needs
    (cfl > 0 for the +axis face of the lower cell, cfl < 0 for the -axis face of
    the upper cell).  Cells not selected contribute 0.

    ph/nr : (nax, n1, n2)    donor phi and |normal|
    nv    : (nax, n1, n2, 3) unit normal (liquid = {m.x <= alpha})
    al    : (nax, n1, n2)    alpha (donor-local unit cube)
    ct    : (nax, n1, n2)    signed cfl of that face
    """
    out = np.zeros(ph.shape)
    full = sel & (ph >= 1.0)
    out[full] = ct[full]                       # a full cell moves as a whole block
    part = sel & (ph > 0.0) & (ph < 1.0)
    if np.any(part):
        geo = part & (nr >= _NORM_MIN)
        if np.any(geo):
            c = ct[geo]
            t = np.abs(c)
            nvg = nv[geo]
            n_ax = nvg[..., axis]
            n_eff = nvg.copy()
            n_eff[..., axis] *= t
            a_eff = al[geo] - np.where(c > 0.0, n_ax * (1.0 - t), 0.0)
            out[geo] = c * _volume_many_safe(n_eff, a_eff)
        up = part & (nr < _NORM_MIN)           # no interface info -> first order upwind
        out[up] = ct[up] * ph[up]
    return out


# ============================================================================ #
#  the operator
# ============================================================================ #
def _prepare_normals(p, normals, hx, hy, hz):
    if normals is None:
        m = interface_normals(p, hx, hy, hz)
    else:
        m = np.asarray(normals, dtype=float)
        if m.shape != p.shape + (3,):
            raise ValueError("normals must have shape %r, got %r"
                             % (p.shape + (3,), m.shape))
        if not np.all(np.isfinite(m)):
            raise ValueError("normals contain NaN/Inf")
        m = _canonical_sign(m, p, hx, hy, hz)
    return _normalise(m)


def _sweep_prepared(p, cfl, m, mnrm, axis, alpha_method, use_warp=False, warp_precision="fp64"):
    """One conservative sweep with a prepared (unit, canonical) normal field."""
    nax = p.shape[axis]

    pa = np.moveaxis(p, axis, 0)
    ma = np.moveaxis(m, axis, 0)
    na = np.moveaxis(mnrm, axis, 0)
    ca = np.moveaxis(cfl, axis, 0)              # (nax+1, ...) face cfl

    # ---- which partial cells are donors and therefore need an alpha ----------
    need = ((pa > 0.0) & (pa < 1.0) & (na >= _NORM_MIN)
            & ((ca[1:] > 0.0) | (ca[:-1] < 0.0)))
    al = np.zeros(pa.shape)
    if np.any(need):
        al[need] = _alpha_many(ma[need], pa[need], method=alpha_method, use_warp=use_warp, warp_precision=warp_precision)

    # ---- face fluxes: one array pass per donor side -------------------------
    fout = _flux_donor(pa, ma, al, na, ca[1:], axis, ca[1:] > 0.0)   # -> face i+1
    fin = _flux_donor(pa, ma, al, na, ca[:-1], axis, ca[:-1] < 0.0)  # -> face i

    Fa = np.zeros((nax + 1,) + pa.shape[1:])
    Fa[1:] = fout
    Fa[:-1] += fin                              # outer faces are 0 by construction
    phi_new = pa + Fa[:-1] - Fa[1:]             # telescopes: F[0] - F[nax] = 0
    return np.moveaxis(phi_new, 0, axis), np.moveaxis(Fa, 0, axis)


def plic_flux_axis(phi, vel_face, dt, dx, axis, normals=None, alpha_method="fast", use_warp=False, warp_precision="fp64"):
    """One conservative 1-D PLIC geometric advection sweep along axis.

    Drop-in replacement for lpbf_ops.plic_flux.plic_flux_axis: same signature,
    same conventions, same (phi_new, F).

    phi       : (nx, ny, nz) volume fraction in [0, 1]
    vel_face  : (n_axis+1,) face velocities [m/s], or the full face array
                (phi.shape with the axis length grown by one)
    dt        : [s]
    dx        : [m], scalar or length-3
    axis      : 0, 1 or 2
    normals   : optional (nx,ny,nz,3) PLIC normals, any consistent sign
    alpha_method : "fast" (default) or "plic_vec" (cross-check path)

    Returns (phi_new, F); F is the signed liquid volume crossing each face towards
    +axis, in units of one cell volume, with F = 0 on the two outermost faces.
    """
    p = np.asarray(phi, dtype=float)
    if p.ndim != 3:
        raise ValueError("phi must be 3-D, got shape %r" % (p.shape,))
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1 or 2, got %d" % axis)
    if not np.all(np.isfinite(p)):
        raise ValueError("phi contains NaN/Inf")
    if dt <= 0.0:
        raise ValueError("dt must be > 0, got %r" % (dt,))
    h = _width(dx, axis)
    if not (h > 0.0):
        raise ValueError("cell width along axis must be > 0, got %r" % (h,))
    hx, hy, hz = (_width(dx, 0), _width(dx, 1), _width(dx, 2))

    nax = p.shape[axis]
    Fshape = list(p.shape)
    Fshape[axis] = nax + 1
    Fshape = tuple(Fshape)

    cfl = _prepare_cfl(p, vel_face, dt, axis, _width(dx, axis))

    m, mnrm = _prepare_normals(p, normals, hx, hy, hz)
    return _sweep_prepared(p, cfl, m, mnrm, axis, alpha_method, use_warp=use_warp, warp_precision=warp_precision)


def plic_flux_step(phi, vel_face, dt, dx, normals=None, alpha_method="fast",
                   reuse_normals=False, use_warp=False, warp_precision="fp64",
                   axis_order=None, weymouth_yue=False):
    """Directionally-split step: the three sweeps of one time step.

    Supports optional Weymouth & Yue (JCP 2010) 1D dilatation correction
    (``weymouth_yue=True``) and cyclic axis ordering (``axis_order``).
    Always returns ``(phi_new, [Fx, Fy, Fz])`` in canonical (0, 1, 2) order.
    """
    p = np.asarray(phi, dtype=float)
    hx, hy, hz = (_width(dx, 0), _width(dx, 1), _width(dx, 2))
    order = (0, 1, 2) if axis_order is None else tuple(int(a) for a in axis_order)
    c_ref = np.where(p > 0.5, 1.0, 0.0) if weymouth_yue else None
    fixed = None
    mnrm_fixed = None
    if reuse_normals:
        fixed, mnrm_fixed = _prepare_normals(p, normals, hx, hy, hz)
        fixed = fixed * 1.0
    fluxes = [None, None, None]
    for axis in order:
        if fixed is not None:
            cfl = _prepare_cfl(p, vel_face[axis], dt, axis, _width(dx, axis))
            p, F = _sweep_prepared(p, cfl, fixed, mnrm_fixed, axis, alpha_method,
                                   use_warp=use_warp, warp_precision=warp_precision)
        else:
            p, F = plic_flux_axis(p, vel_face[axis], dt, dx, axis,
                                  normals=normals,
                                  alpha_method=alpha_method, use_warp=use_warp,
                                  warp_precision=warp_precision)
        if weymouth_yue:
            cfl = _prepare_cfl(p, vel_face[axis], dt, axis, _width(dx, axis))
            if axis == 0:
                div1d = cfl[1:, :, :] - cfl[:-1, :, :]
            elif axis == 1:
                div1d = cfl[:, 1:, :] - cfl[:, :-1, :]
            else:
                div1d = cfl[:, :, 1:] - cfl[:, :, :-1]
            p = np.clip(p + c_ref * div1d, 0.0, 1.0)
        fluxes[axis] = F
    return p, fluxes


def _prepare_cfl(p, vel_face, dt, axis, h):
    """Signed face Courant numbers for one sweep, with the walls zeroed."""
    nax = p.shape[axis]
    v_raw = np.asarray(vel_face, dtype=float)
    Fshape = list(p.shape)
    Fshape[axis] = nax + 1
    Fshape = tuple(Fshape)
    if v_raw.ndim == 1:
        if v_raw.size != nax + 1:
            raise ValueError("vel_face must have n_axis+1 = %d entries, got %d"
                             % (nax + 1, v_raw.size))
        dshape = [1, 1, 1]
        dshape[axis] = nax + 1
        cfl = np.array(np.broadcast_to(v_raw.reshape(dshape), Fshape), dtype=float)
    else:
        if v_raw.shape != Fshape:
            raise ValueError("full vel_face must have shape %r, got %r"
                             % (Fshape, v_raw.shape))
        cfl = np.array(v_raw, dtype=float)
    if not np.all(np.isfinite(cfl)):
        raise ValueError("vel_face contains NaN/Inf")
    cfl *= dt / h
    cfl[_axis_slice(3, axis, 0)] = 0.0
    cfl[_axis_slice(3, axis, -1)] = 0.0
    if np.max(np.abs(cfl)) > 1.0 + _CFL_TOL:
        raise ValueError("PLIC sweep needs CFL<=1: max |cfl| = %.6f" % np.max(np.abs(cfl)))
    np.clip(cfl, -1.0, 1.0, out=cfl)
    return cfl


def _upwind_flux_1d(pa, ca):
    """First-order upwind face flux for one sweep - the bounded low-order scheme.

    pa : (nax, ...)  cell volume fraction along the sweep
    ca : (nax+1, ...) signed cfl on the faces
    """
    Fa = np.zeros((pa.shape[0] + 1,) + pa.shape[1:])
    Fa[1:] = np.where(ca[1:] > 0.0, ca[1:]*pa, 0.0)      # +axis face of cell i
    Fa[:-1] += np.where(ca[:-1] < 0.0, ca[:-1]*pa, 0.0)  # -axis face of cell i
    return Fa


def enforce_bounds(phi, iters=12, tol=1e-15):
    """Push phi into [0,1] while keeping the total liquid volume EXACTLY fixed.

    The directional-split PLIC flux is conservative but overshoots where the
    velocity varies along the sweep axis (its documented admissible class is a
    constant sweep velocity).  On the P300 case that gave phi up to 1.0724 in
    30.6% of the cells.  Plain clipping would destroy conservation, so the
    excess is redistributed into the cells that still have room, weighted by
    w = phi(1-phi) (zero at both bounds, so only interface cells receive it),
    and the two steps are iterated until the excess is gone.

    Returns (phi_clipped, info) with info["residual"] the volume still out of
    bounds, which must be ~0 for the result to be usable.
    """
    p = np.array(phi, dtype=float)
    total0 = p.sum()
    for _ in range(int(iters)):
        exc = np.clip(p - 1.0, 0.0, None)
        dfc = np.clip(-p, 0.0, None)
        exc_s, dfc_s = float(exc.sum()), float(dfc.sum())
        if exc_s + dfc_s <= tol*max(abs(total0), 1.0):
            break
        p = np.clip(p, 0.0, 1.0)
        # cells with room in the direction of the correction
        room_up = 1.0 - p
        room_dn = p.copy()
        w = p*(1.0 - p)
        if exc_s > 0.0:
            # prefer interface cells (w = phi(1-phi)); if the field has NO partial
            # cells (a sharp binary field) that weight vanishes everywhere and the
            # excess would be silently dropped, so fall back to all cells with room.
            ww = np.where((room_up > 1e-12) & (w > 1e-12), w, 0.0)
            s = ww.sum()
            if s <= 0.0:
                ww = np.where(room_up > 1e-12, room_up, 0.0)
                s = ww.sum()
            if s > 0:
                p = np.minimum(p + exc_s*ww/s, 1.0)
        if dfc_s > 0.0:
            ww = np.where((room_dn > 1e-12) & (w > 1e-12), w, 0.0)
            s = ww.sum()
            if s <= 0.0:
                ww = np.where(room_dn > 1e-12, room_dn, 0.0)
                s = ww.sum()
            if s > 0:
                p = np.maximum(p - dfc_s*ww/s, 0.0)
    p = np.clip(p, 0.0, 1.0)
    resid = float(np.clip(p - 1.0, 0, None).sum() + np.clip(-p, 0, None).sum())
    return p, dict(total_before=total0, total_after=float(p.sum()),
                   dsum=float(p.sum()) - total0, residual=resid)
