"""P2-1: WHY the directional-split PLIC overshoot CANNOT be fixed by a limiter.

THE PLAN THIS REPLACES
  The report's P2-1 said: "PLIC 修到无越界 ... 需加单调性约束（逐方向限制）".
  That was implemented (a per-face Zalesak limiter on the anti-diffusive part of
  each sweep) and it does NOT work, for a reason that is mathematical rather
  than a coding error, so this test file pins the reason down instead of the
  limiter.

THE MEASUREMENT (real base800_p0 field, 2026-10-26)
  One directional sweep, the same field, the two ends of the accuracy range -
  first-order upwind (the textbook bounded scheme) and geometric PLIC:

      axis    upwind phi max      PLIC phi max      upwind oob   PLIC oob
      x       1.00252769          1.00252995        38389        38389
      y       1.00812022          1.00810908        30576        30576
      z       1.00000075          1.00140824         2906         6755

  The low-order scheme overshoots BY THE SAME AMOUNT (PLIC is marginally
  SMALLER on y).  A limiter interpolates between the low-order and the
  high-order flux, so it cannot leave [0,1] when the low-order end already does.
  Adding one would only make the sweep under-transport.

  Mechanism, confirmed by zeroing the cause:

      velocity along the sweep axis      phi max          out-of-bounds cells
      real u(x, y, z)                    1.00252995        38389
      averaged along x (constant per col) 1.00630342           377
      globally constant                  1.00000000             0

  A single axis sweep is volume preserving PER COLUMN only if the velocity is
  constant along that axis.  With a divergence-free 3-D field that is false for
  every individual sweep, so an intermediate phi > 1 is the correct answer for
  that sweep; the three sweeps then balance.  Nothing inside one sweep can be
  bounded without lying.

WHAT THIS IMPLIES
  Boundedness has to come from the COMPOSITE step, which means either
    (a) an unsplit (3-D) flux - what advect_vof already is, and why it is
        bounded without any repair; or
    (b) an unsplit geometric flux with a 3-D FCT limiter (Fluent's actual
        structure: its VOF transport is unsplit).
  A directional split plus a post-hoc repair (enforce_bounds) is a third
  option, and it costs accuracy: measured over 60 steps on the real velocity
  field, split PLIC + enforce_bounds leaves 19885 partial cells against 6307
  for unsplit first-order upwind, i.e. 3.2x MORE smearing, at 78x the CPU time.
  That is why the production driver does NOT use --plic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.plic_flux import enforce_bounds, plic_flux_axis  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def upwind_sweep(phi, vel_face, dt, h, axis):
    """First-order upwind, split along one axis - the bounded low-order reference."""
    p = np.moveaxis(np.asarray(phi, dtype=float), axis, 0)
    nax = p.shape[0]
    v = np.asarray(vel_face, dtype=float)
    if v.ndim == 1:
        shape = [1, 1, 1]
        shape[axis] = nax + 1
        cfl = np.broadcast_to(v.reshape(shape), np.moveaxis(p, 0, axis).shape).copy()
        cfl = np.moveaxis(cfl, axis, 0)
    else:
        cfl = np.moveaxis(v, axis, 0).copy()
    cfl *= dt/h
    cfl[0] = 0.0
    cfl[-1] = 0.0
    F = np.zeros((nax + 1,) + p.shape[1:])
    F[1:] = np.where(cfl[1:] > 0.0, cfl[1:]*p, 0.0)
    F[:-1] += np.where(cfl[:-1] < 0.0, cfl[:-1]*p, 0.0)
    return np.moveaxis(p + F[:-1] - F[1:], 0, axis)


def profile(nx=24, ny=4, nz=10, h=1.0, vary=True):
    """A nearly-horizontal interface with the liquid at the BOTTOM.

    Nearly horizontal on purpose: the sweep along x then has no mass gradient
    toward the walls, so nothing piles up there and the only thing left that can
    break boundedness is the along-axis variation of the velocity.  A steep tilt
    plus walls at rest is a compressive field and piles mass up at the wall,
    which is a different effect and would hide the one under test.
    """
    x = (np.arange(nx) + 0.5)*h
    y = (np.arange(ny) + 0.5)*h
    z = (np.arange(nz) + 0.5)*h
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    phi = np.clip((6.0*h + 0.08*X + 0.05*Y - Z)/h + 0.5, 0.0, 1.0)
    u = np.zeros((nx + 1, ny, nz))
    if vary:
        base = 0.30 + 0.12*np.sin(2*np.pi*np.arange(nx + 1)/nx)
        u[:] = base[:, None, None]*(1.0 + 0.25*np.cos(2*np.pi*np.arange(ny)/ny)[None, :, None])
    else:
        u[:] = 0.30
    # taper to rest over two faces at each wall: a velocity that jumps from the
    # interior value straight to 0 at the wall dumps mass into the last cell,
    # and that pile-up would be mistaken for the along-axis effect
    u[0] = u[1] = 0.0
    u[-1] = u[-2] = 0.0
    return phi, u, h


def oob(p, tol=1e-14):
    return int(np.count_nonzero((p < -tol) | (p > 1.0 + tol)))


def main():
    ok = True
    dt = 1.0
    phi, u, h = profile()
    v0 = float(phi.sum())

    # ---- 1. varying velocity: upwind and PLIC overshoot together -------
    p_u = upwind_sweep(phi, u, dt, h, 0)
    p_p, _ = plic_flux_axis(phi, u, dt, h, 0)
    ok &= report("upwind overshoots (so it is not a PLIC defect)",
                 float(p_u.max()) > 1.0 + 1e-8,
                 "upwind max = %.8f  (%d cells out)" % (p_u.max(), oob(p_u)))
    ok &= report("PLIC is no worse than upwind",
                 float(p_p.max()) <= float(p_u.max())*(1.0 + 1e-3),
                 "PLIC max = %.8f vs upwind %.8f" % (p_p.max(), p_u.max()))

    # ---- 2. the cause: velocity varying ALONG the sweep axis -----------
    # average out the along-axis variation -> constant per column
    u_col = np.broadcast_to(u.mean(axis=0, keepdims=True), u.shape).copy()
    p_col, _ = plic_flux_axis(phi, u_col, dt, h, 0)
    u_const = np.full_like(u, 0.30)
    u_const[0] = u_const[1] = 0.0
    u_const[-1] = u_const[-2] = 0.0
    p_const, _ = plic_flux_axis(phi, u_const, dt, h, 0)
    # A synthetic box cannot show EXACT boundedness: with walls, the velocity has
    # to decelerate somewhere inside the domain and mass piles up there.  On the
    # real base800_p0 field the walls sit where phi = 0, and there a globally
    # constant velocity gave phi max = 1.00000000 with 0 cells out of bounds.
    # What a synthetic case CAN show is the ordering: removing the along-axis
    # variation removes most of the violations.
    ok &= report("removing the along-axis variation removes most violations",
                 oob(p_col) < oob(p_p)/5,
                 "per-column constant: %d out vs varying %d out (%.0fx fewer)"
                 % (oob(p_col), oob(p_p), oob(p_p)/max(oob(p_col), 1)))
    ok &= report("and the peak drops too",
                 float(p_const.max()) < float(p_p.max()) + 1e-9,
                 "constant %.6f vs varying %.6f" % (p_const.max(), p_p.max()))

    # ---- 3. volume is conserved either way ------------------------------
    ok &= report("the sweep is conservative despite the overshoot",
                 abs(float(p_p.sum()) - v0)/v0 < 1e-14,
                 "relative drift = %.2e" % (abs(float(p_p.sum()) - v0)/v0))

    # ---- 4. the repair that IS used restores bounds exactly -------------
    q, info = enforce_bounds(p_p)
    ok &= report("enforce_bounds restores bounds", oob(q) == 0,
                 "max = %.14f, min = %.14f" % (q.max(), q.min()))
    ok &= report("enforce_bounds keeps the volume",
                 abs(float(q.sum()) - v0)/v0 < 1e-12,
                 "relative drift = %.2e" % (abs(float(q.sum()) - v0)/v0))

    # ---- 5. but it moves liquid AWAY from the interface ----------------
    # The redistribution weight is phi(1-phi), so every interface cell receives
    # a share - that is the smearing mechanism measured over 60 steps.
    d = np.abs(q - p_p)
    touched = int(np.count_nonzero(d > 1e-14))
    ok &= report("the repair touches many cells (that is the smearing)",
                 touched > 10,
                 "%d cells moved, max move %.3e" % (touched, float(d.max())))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    print("\nCONCLUSION: a per-sweep limiter cannot bound a split sweep, because")
    print("            the bounded-looking low-order scheme does not either.")
    print("            Bound the COMPOSITE (unsplit) step instead.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
