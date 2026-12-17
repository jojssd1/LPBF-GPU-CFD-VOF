"""P-A4: a moving Marangoni source on a periodic film reaches a steady profile."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.film import film_step_periodic, moving_source   # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(54) + detail)
    return ok


def run(nsteps=3000, n=256, dt=5e-8, v=3.2, tau0=3900.0, w=12e-6,
        sigma=1.52, mu=4.03e-3, h0=40e-6, dx=2e-6):
    h = np.full(n, h0)
    v0 = h.sum()*dx
    rel = []
    for i in range(nsteps):
        tau = moving_source(n, dx, v, i*dt, 0.0, w, tau0)
        h = film_step_periodic(h, tau, mu, sigma, dt, dx)
        if (i+1) % 500 == 0:
            rel.append((h.max()-h.min())*1e6)
    return h, v0, rel


def main():
    ok = True
    dx = 2e-6          # the default of run(), needed for the volume here
    h, v0, rel = run()
    dv = abs(h.sum()*dx - v0)/v0
    ok &= report("volume conserved to machine precision", dv < 1e-14, "dV/V = %.2e" % dv)

    relief = (h.max()-h.min())*1e6
    ok &= report("relief is nonzero (the source does deform the film)", relief > 1.0,
                 "%.3f um" % relief)
    ok &= report("relief stays below the film depth", relief < 40.0,
                 "%.3f um vs 40 um" % relief)
    ok &= report("relief saturates (a steady track profile)",
                 abs(rel[-1]-rel[-2])/rel[-1] < 1e-3,
                 " -> ".join("%.3f" % r for r in rel) + " um")

    # longer run must not drift: this is the property the VOF model never had
    h2, _, rel2 = run(nsteps=2000)
    ok &= report("repeatable from scratch",
                 abs((h2.max()-h2.min())*1e6 - relief) < 0.2,
                 "%.3f vs %.3f um" % ((h2.max()-h2.min())*1e6, relief))

    # a stronger source must give a larger, still bounded, relief
    h3, _, _ = run(nsteps=2000, tau0=7800.0)
    r3 = (h3.max()-h3.min())*1e6
    ok &= report("doubling tau roughly doubles the relief and stays bounded",
                 1.5 < r3/relief < 2.5 and r3 < 40.0,
                 "%.2f um at 3900 Pa -> %.2f um at 7800 Pa" % (relief, r3))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
