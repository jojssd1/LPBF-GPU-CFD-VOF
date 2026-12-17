"""Closed-end thin film: what this path does and does NOT guarantee.

The periodic solver (film_step_periodic) is what P-A4 uses; this one exists to
exercise the closed-end operator.  Its LIMITATION is measured, not hidden:

  * the edge-padded curvature leaves a boundary layer whose amplitude does not
    decay like the bulk, so a 200-step extrapolation is meaningless here;
  * the implicit solve has an O(1e-9) relative volume floor because the operator
    entries are O(1/dx^4); a 1e-10 target would be below the arithmetic floor.

So the checks are: the bulk eigenvalue, the one-step decay, conservation at the
floor, and that a non-uniform source gives a bounded relief.  The saturation and
machine-precision conservation claims belong to test_film_periodic.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.film import film_step, volume, capillary_matrix  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(54) + detail)
    return ok


def main():
    ok = True
    sigma, mu = 1.52, 4.03e-3
    dx, n, h0 = 2e-6, 128, 40e-6
    D = sigma*h0**3/(3.0*mu)
    k = 2*np.pi/(n*dx)
    x = (np.arange(n)+0.5)*dx
    mode = np.cos(k*(x - x.mean()))

    L = capillary_matrix(n, dx)
    sel = mode > 0.94
    gain = (L @ mode)[sel].mean()/(k**4*mode[sel].mean())
    ok &= report("bulk eigenvalue on the mode", abs(abs(gain)-1.0) < 2e-3 and gain < 0,
                 "gain = %+.5f (want -1.00000)" % gain)
    resid = np.abs(L @ np.ones(n)).max()
    ok &= report("constant is in the null space",
                 resid/np.abs(L).sum(axis=1).max() < 1e-12, "resid/scale = %.1e" % (resid/np.abs(L).sum(axis=1).max()))

    amp0, dt = 1e-7, 5e-8
    h = h0 + amp0*mode
    h1 = film_step(h, np.zeros(n), mu, sigma, dt, dx)
    ratio = float((h1 - h1.mean())[sel].mean()/amp0)
    theory = 1.0/(1.0 + dt*D*k**4)
    err = abs(ratio - theory)/theory
    ok &= report("one-step decay matches the implicit factor", err < 0.02,
                 "%.4f vs %.4f (%.2f%%)" % (ratio, theory, 100*err))

    v0 = volume(h, dx)
    for _ in range(50):
        h = film_step(h, np.zeros(n), mu, sigma, dt, dx)
    dv = abs(volume(h, dx)-v0)/v0
    ok &= report("volume at the solve round-off floor (1/dx^4 entries)", dv < 2e-9,
                 "dV/V = %.2e" % dv)

    h = np.full(n, h0)
    tau = 3900.0*np.exp(-((x-x.mean())/(8e-6))**2)
    rel = []
    for i in range(600):
        h = film_step(h, tau, mu, sigma, dt, dx)
        if i % 150 == 149:
            rel.append((h.max()-h.min())*1e6)
    ok &= report("a non-uniform source gives a bounded relief",
                 0.01 < rel[-1] < h0*1e6, "%.3f um vs depth %.0f um" % (rel[-1], h0*1e6))
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
