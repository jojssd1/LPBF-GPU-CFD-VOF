"""PLIC geometric reconstruction (piecewise-linear interface calculation).

Each interface cell holds a plane  n . x = alpha  with |n| = 1; the liquid is the
side n . x <= alpha, and alpha is chosen so the plane cuts the cell volume equal to
phi.  This is what Fluent (Geometric Reconstruction) and FLOW-3D (TruVOF) do, and
it is why their interface stays ONE cell wide: the flux comes from the reconstructed
geometry, not from a diffused field.

Foundation: V(n, alpha) = volume of {x in [0,1]^3 : n.x <= alpha}.
Computed exactly: a 2D half-plane area in two axes, integrated exactly along the
third by splitting at the (at most four) breakpoints, where the integrand is
piecewise quadratic and 3-point Gauss is exact.

Axis flip: for any n, make every component non-negative by x_i -> 1 - x_i where
n_i < 0; then  n.x <= alpha  becomes  sum|n_i| x_i <= alpha + sum_{n_i<0}|n_i|.
"""
from __future__ import annotations

import numpy as np


def area2d(a, b, c):
    """Area of {(x,y) in [0,1]^2 : a x + b y <= c}, for a, b >= 0."""
    a = float(abs(a)); b = float(abs(b)); c = float(c)
    if a < 1e-15 and b < 1e-15:
        return 1.0 if c >= 0.0 else 0.0
    if a < 1e-15:
        return float(np.clip(c/b, 0.0, 1.0))
    if b < 1e-15:
        return float(np.clip(c/a, 0.0, 1.0))
    if c <= 0.0:
        return 0.0
    if c >= a + b:
        return 1.0
    m, M = min(a, b), max(a, b)
    if c <= m:
        return c*c/(2.0*a*b)
    if c >= M:
        return 1.0 - (a + b - c)**2/(2.0*a*b)
    return (c - 0.5*m)/M


def _volume_x_dominant(nx, ny, nz, alpha):
    """V for nx >= max(ny, nz) >= 0 and 0 <= alpha <= nx."""
    # Breakpoints where the inner 2D constant c(x) = alpha - nx*x crosses a kink of
    # area2d.  c0 = 0 must ALWAYS be included: without it an axis-aligned normal
    # leaves a step at x = alpha/nx that the smooth quadrature misses (0.37 read
    # as 0.278).  The other kinks only exist when both slopes are non-zero.
    bp = [0.0, 1.0]
    kinks = [0.0]
    if ny > 1e-15 and nz > 1e-15:
        kinks += [min(ny, nz), max(ny, nz)]
    # the saturation kink at c = ny + nz exists for EVERY normal, including a 2D
    # one with a zero component: omitting it left a 5.2e-2 volume error there.
    kinks.append(ny + nz)
    for c0 in kinks:
        x = (alpha - c0)/nx
        if 0.0 < x < 1.0:
            bp.append(x)
    bp = np.unique(np.array(bp))
    tot = 0.0
    for lo, hi in zip(bp[:-1], bp[1:]):
        mid, half = 0.5*(lo + hi), 0.5*(hi - lo)
        acc = 0.0
        # 3-point Gauss on [-1,1]: nodes 0, +-sqrt(3/5) = +-0.7746 (an earlier
        # version wrote +-0.5*sqrt(3/5) and under-integrated by 13/16),
        # weights 8/9 and 5/9 each, halved here because we multiply by the
        # interval length rather than by half of it.
        for g, wgt in ((0.0, 8.0/18.0),
                       (-np.sqrt(3.0/5.0), 5.0/18.0),
                       (np.sqrt(3.0/5.0), 5.0/18.0)):
            acc += wgt * area2d(ny, nz, alpha - nx*(mid + half*g))
        # the weights (5/18, 8/18, 5/18) sum to 1, i.e. they already carry the
        # 1/2 of the [-1,1] -> [lo,hi] map, so multiply by the interval length.
        tot += (hi - lo)*acc
    return float(tot)


def plic_volume(n, alpha):
    """Volume of {x in [0,1]^3 : n.x <= alpha} for a normal n (any magnitude)."""
    n = np.asarray(n, dtype=float)
    nrm = np.sqrt((n*n).sum())
    if nrm < 1e-30:
        return 1.0 if alpha >= 0.0 else 0.0
    u = n/nrm
    a = float(alpha)/nrm
    a += float(np.sum(np.abs(u[u < 0.0])))
    w = np.abs(u)
    k = int(np.argmax(w))
    o = [k] + [i for i in range(3) if i != k]
    w = w[o]
    # alpha ranges over [0, sum|u_i|], which is 1 only for an axis-aligned normal
    # (it is 1.674 for an equal-component one).  Clipping to 1 saturated nothing.
    return _volume_x_dominant(w[0], w[1], w[2], float(np.clip(a, 0.0, float(np.sum(w)))))


def _darea2d(a, b, c):
    """d/dc of area2d, i.e. the chord length of the cut, for a, b >= 0."""
    a = float(abs(a)); b = float(abs(b)); c = float(c)
    if a < 1e-15 and b < 1e-15:
        return 0.0
    if a < 1e-15:
        return 1.0/b if 0.0 < c < b else 0.0
    if b < 1e-15:
        return 1.0/a if 0.0 < c < a else 0.0
    if c <= 0.0 or c >= a + b:
        return 0.0
    m, M = min(a, b), max(a, b)
    if c <= m:
        return c/(a*b)
    if c >= M:
        return (a + b - c)/(a*b)
    return 1.0/M


def _dvolume_x_dominant(nx, ny, nz, alpha):
    """dV/dalpha = cross-sectional area at the plane, x-dominant case."""
    if ny < 1e-15 and nz < 1e-15:
        # a doubly degenerate (1-D) cut: the cross-section is a unit square whose
        # AREA is a step function of alpha, so its derivative is a delta and
        # integrating d(area)/dalpha returns zero.  The true derivative is 1/nx.
        return 1.0/nx if 0.0 < alpha <= nx else 0.0
    bp = [0.0, 1.0]
    if ny > 1e-15 and nz > 1e-15:
        bp += [min(ny, nz), max(ny, nz)]
    bp += [ny + nz]
    xs = [(alpha - c0)/nx for c0 in (0.0, ny, nz, ny + nz)]
    for x in xs:
        if 0.0 < x < 1.0:
            bp.append(x)
    bp = np.unique(np.array(bp))
    tot = 0.0
    for lo, hi in zip(bp[:-1], bp[1:]):
        mid = 0.5*(lo + hi)
        tot += (hi - lo)*_darea2d(ny, nz, alpha - nx*mid)   # exactly linear in x
    return float(tot)


def plic_dvolume(n, alpha):
    """dV/dalpha for the full plic_volume, in the caller's (un-normalised) units."""
    n = np.asarray(n, dtype=float)
    nrm = np.sqrt((n*n).sum())
    if nrm < 1e-30:
        return 0.0
    u = n/nrm
    a = float(alpha)/nrm
    a += float(np.sum(np.abs(u[u < 0.0])))
    w = np.abs(u)
    k = int(np.argmax(w))
    o = [k] + [i for i in range(3) if i != k]
    w = w[o]
    return _dvolume_x_dominant(w[0], w[1], w[2], float(a))/nrm


def plic_alpha(n, phi, iters=24, lo=None, hi=None):
    """Plane constant alpha such that V(n, alpha) = phi.

    Both end brackets and the iteration are chosen from the geometry:

    * the admissible range is the SIGNED intercept range
      [ -sum|n_i<0| , +sum|n_i>0| ]  (alpha is an intercept, not a volume);
    * the solve is a bisection-SAFEGUARDED Newton iteration using the analytic
      derivative dV/dalpha = the cross-sectional area.  A plain bisection needs
      ~83 volume evaluations per call and dominated the flux cost (1.66 ms per
      interface cell); Newton converges in under ten.

    The acceptance is the residual |V(alpha) - phi| against the exact V.
    """
    n = np.asarray(n, dtype=float)
    if lo is None:
        lo = -float(np.abs(n[n < 0.0]).sum())
    if hi is None:
        hi = float(np.abs(n[n > 0.0]).sum())
    phi = float(np.clip(phi, 0.0, 1.0))
    if phi <= 0.0:
        return lo
    if phi >= 1.0:
        return hi
    width = hi - lo
    a = lo + phi*width                     # linear guess
    for _ in range(int(iters)):
        v = plic_volume(n, a)
        r = v - phi
        if abs(r) <= 1e-15:
            return a
        if r > 0.0:
            hi = a
        else:
            lo = a
        d = plic_dvolume(n, a)
        if d > 1e-300:
            nxt = a - r/d
        else:
            nxt = 0.5*(lo + hi)
        if not (lo < nxt < hi):
            nxt = 0.5*(lo + hi)
        if abs(nxt - a) <= 1e-17*width:
            a = nxt
            break
        a = nxt
    # The Newton loop stops after `iters`; near saturation dV/dalpha -> 0 and it
    # does not reach machine precision (measured: 68 of 20160 real donor cells had
    # |V(alpha)-phi| > 1e-12, worst 9.3e-6, while a 200-step bisection reference
    # reached 2.8e-16).  Finish with bisection ONLY when the residual is still too
    # large, so the average cost is unchanged.
    if abs(plic_volume(n, a) - phi) > 1e-11:
        for _ in range(200):
            mid = 0.5*(lo + hi)
            if plic_volume(n, mid) < phi:
                lo = mid
            else:
                hi = mid
        a = 0.5*(lo + hi)
    return a



def plic_normal(phi, dx=1.0, dy=1.0, dz=1.0):
    """Interface normal from a WEIGHTED LEAST-SQUARES plane fit WITH an intercept.

    Fit phi ~ a + b i + c j + d k over the 3x3x3 stencil, weight w = phi(1-phi).

    The fit is done in CELL-INDEX units and the slopes are divided by the cell
    width afterwards.  Fitting directly in metres mixed 1, h and h^2 in the same
    moment matrix: with h = 1e-6 the condition number is ~1e18 and the solve
    returned (0,0,0) even for a clean one-dimensional field.

    The weights are not symmetric about the centre cell, so the fit must carry an
    intercept; solving only for the slopes is not a least-squares estimate.
    """
    p = np.asarray(phi, dtype=float)
    w = p*(1.0 - p)
    pp = np.pad(w, 1, mode="edge")
    pq = np.pad(p, 1, mode="edge")
    sh = p.shape
    M = np.zeros(sh + (4, 4))
    rhs = np.zeros(sh + (4,))
    for kk in (-1.0, 0.0, 1.0):
        for jj in (-1.0, 0.0, 1.0):
            for ii in (-1.0, 0.0, 1.0):
                sl = (slice(1+int(kk), sh[0]+1+int(kk)),
                      slice(1+int(jj), sh[1]+1+int(jj)),
                      slice(1+int(ii), sh[2]+1+int(ii)))
                ww = pp[sl]
                vv = pq[sl]
                o = np.array([kk, jj, ii])          # axis 0 <-> kk
                basis = np.concatenate(([1.0], o))
                bb = np.outer(basis, basis)
                for a in range(4):
                    # the normal-equations row is w*basis[a]*basis[:]; leaving out
                    # the basis[a] factor built a matrix that is not the normal
                    # equations at all (the solve then came back as zeros).
                    M[..., a, :] += ww[..., None]*bb[a][None, :]
                    rhs[..., a] += ww*basis[a]*vv
    det = np.linalg.det(M)
    good = np.abs(det) > 1e-12
    out = np.zeros(sh + (3,))
    if np.any(good):
        sol = np.zeros(sh + (4,))
        sol[good] = np.linalg.solve(M[good], rhs[good][..., None])[..., 0]
        # CONVENTION: return the PLIC PLANE normal, i.e. the n in
        #     liquid = { n.x <= alpha },
        # which is MINUS the phi gradient (phi rises across the interface from gas
        # to liquid).  The least-squares fit gives +grad(phi); returning it directly
        # made every flux computed with it wrong by a sign (measured: F = 0.300
        # where the true value is 0.000).
        g = -np.stack([sol[..., 1]/dx, sol[..., 2]/dy, sol[..., 3]/dz], axis=-1)
        nrm = np.sqrt((g*g).sum(axis=-1))
        np.divide(g, nrm[..., None], out=out, where=(nrm > 1e-30)[..., None])
    return out



def plic_volume_box(n, alpha, lo, hi):
    """Volume of {n.x <= alpha} intersected with the box [lo, hi], in cell units.

    Change of variable x_i = lo_i + (hi_i - lo_i) s_i maps the box to the unit cube
    and the plane to (n*L).s <= alpha - n.lo, so one call to plic_volume suffices.
    This is the geometric core of the PLIC flux: the volume that crosses a face in
    one time step is exactly this integral over the swept slab.
    """
    n = np.asarray(n, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    L = hi - lo
    if np.any(L <= 0.0):
        return 0.0
    n_eff = n*L
    a_eff = float(alpha - n @ lo)
    return float(np.prod(L)) * plic_volume(n_eff, a_eff)


def plic_flux_axis(phi, vel_face, dt, dx, axis, normals=None):
    """One conservative 1D sweep of PLIC geometric advection along `axis`.

    vel_face has one entry per face along that axis (size n_axis + 1), in m/s.
    Returns (phi_new, flux) with flux in cell-volume units; the update is

        phi_new = phi - (F[1:] - F[:-1])

    so the sum telescopes and the total volume is conserved exactly, whatever the
    geometry.  CFL must be <= 1 (upwinding assumption).
    """
    p = np.asarray(phi, dtype=float)
    sh = p.shape
    nax = sh[axis]
    if normals is None:
        normals = plic_normal(p)
    h = dx if np.isscalar(dx) else dx[axis]
    flux = np.zeros(nax + 1)
    idx = [0, 0, 0]
    for f in range(1, nax):
        u = float(vel_face[f])
        if u == 0.0:
            continue
        cfl = u*dt/h
        if abs(cfl) > 1.0:
            raise ValueError("PLIC sweep needs CFL <= 1, got %.3f" % cfl)
        if u > 0.0:
            d = f - 1
            lo = [0.0, 0.0, 0.0]
            hi = [1.0, 1.0, 1.0]
            lo[axis] = 1.0 - cfl
            hi[axis] = 1.0
        else:
            d = f
            lo = [0.0, 0.0, 0.0]
            hi = [1.0, 1.0, 1.0]
            lo[axis] = 0.0
            hi[axis] = -cfl
        idx[axis] = d
        ph = float(p[tuple(idx)])
        if ph <= 0.0:
            continue
        if ph >= 1.0:
            flux[f] = cfl          # a full donor cell crosses entirely
            continue
        nv = np.asarray(normals[tuple(idx)], dtype=float)
        if not np.any(nv):
            flux[f] = cfl*ph
            continue
        alpha = plic_alpha(nv, ph)
        # plic_volume_box returns a POSITIVE volume; the flux must carry the
        # direction of the sweep, otherwise a leftward sweep ADDS volume
        # (measured phi range -0.4 .. 1.4 before this sign was applied).
        flux[f] = np.sign(cfl)*plic_volume_box(nv, alpha, lo, hi)
    F = np.zeros(nax + 1)
    F[1:-1] = flux[1:-1]
    # the divergence is taken along the sweep axis, in cell-volume units
    upd = np.zeros(sh)
    sl_hi = [slice(None)]*3
    sl_lo = [slice(None)]*3
    sl_hi[axis] = slice(1, None)
    sl_lo[axis] = slice(0, -1)
    upd[tuple(sl_hi)] = F[1:]
    upd[tuple(sl_lo)] = upd[tuple(sl_lo)] - F[:-1]
    return p - upd, F
