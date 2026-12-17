"""P-A5: grid and time-step convergence of the thin-film track profile.

Gate notes:
  Gate 2  the moving-source profile has no analytic solution, so the criterion is
          SELF-convergence (the three runs must approach a common value), not
          agreement with an external number;
  Gate 5  the domain length (512 um), the physical time, dt and every parameter are
          identical across the three grids - only dx changes;
  Gate 6  the metric is the bulk relief (rms of h - mean), not a single-cell
          extremum that a boundary or a spike could set;
  Gate 1  a nonzero measured order is required, otherwise "resolution independent"
          could mean the answer is trivial.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.film import film_step_periodic, moving_source   # noqa: E402

L = 512e-6
sigma, mu, h0 = 1.52, 4.03e-3, 40e-6
v, tau0, w = 3.2, 3900.0, 12e-6


def run(dx, dt, nsteps):
    n = int(round(L/dx))
    h = np.full(n, h0)
    v0 = float(h.sum()*dx)
    for i in range(nsteps):
        tau = moving_source(n, dx, v, i*dt, 0.0, w, tau0)
        h = film_step_periodic(h, tau, mu, sigma, dt, dx)
    d = h - h.mean()
    return {"dx": dx, "n": n, "dt": dt, "steps": nsteps,
            "rms": float(np.sqrt((d*d).mean())*1e6),
            "ptp": float((h.max()-h.min())*1e6),
            "dv": abs(h.sum()*dx - v0)/v0}


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(54) + detail)
    return ok


def main():
    ok = True
    T_END, dt = 300e-6, 5e-8
    nsteps = int(round(T_END/dt))
    print("domain %.0f um, end time %.0f us, dt %.0f ns, %d steps"
          % (L*1e6, T_END*1e6, dt*1e9, nsteps))
    print()
    print("%6s %6s %10s %10s %10s" % ("dx um", "n", "rms um", "ptp um", "dV/V"))
    rows = []
    for dx in (4e-6, 2e-6, 1e-6):
        r = run(dx, dt, nsteps)
        rows.append(r)
        print("%6.1f %6d %10.4f %10.4f %10.2e" % (dx*1e6, r["n"], r["rms"], r["ptp"], r["dv"]))

    r4, r2, r1 = rows
    ok &= report("volume conserved on every grid", max(r["dv"] for r in rows) < 1e-13,
                 "max dV/V = %.2e" % max(r["dv"] for r in rows))

    d42 = abs(r2["rms"]-r4["rms"])/r1["rms"]
    d21 = abs(r1["rms"]-r2["rms"])/r1["rms"]
    ok &= report("the differences shrink with refinement", d21 < d42,
                 "4->2 um %.3f%%, 2->1 um %.3f%%" % (100*d42, 100*d21))
    ok &= report("finest two differ by < 10%", d21 < 0.10, "%.3f%%" % (100*d21))

    if d42 > 1e-12 and d21 > 1e-12:
        p = np.log2(d42/d21)
        ok &= report("measured order of convergence >= 0.8", p >= 0.8, "p = %.2f" % p)
        if p > 0.1:
            f_ex = r1["rms"] + (r1["rms"]-r2["rms"])/(2**p - 1)
            ok &= report("Richardson extrapolation is sane", abs(f_ex-r1["rms"])/r1["rms"] < 0.2,
                         "extrapolated %.4f um vs finest %.4f um" % (f_ex, r1["rms"]))

    print()
    print("time-step study at dx = 2 um:")
    print("%8s %10s %10s" % ("dt ns", "rms um", "vs dt=50ns"))
    base = run(2e-6, 5e-8, int(round(T_END/5e-8)))
    for dtv in (2e-7, 1e-7, 5e-8, 2.5e-8):
        r = run(2e-6, dtv, int(round(T_END/dtv)))
        rel = abs(r["rms"]-base["rms"])/base["rms"]
        print("%8.0f %10.4f %10.3f%%" % (dtv*1e9, r["rms"], 100*rel))
        if dtv == 2.5e-8:
            ok &= report("halving dt changes the relief by < 2%", rel < 0.02, "%.3f%%" % (100*rel))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
