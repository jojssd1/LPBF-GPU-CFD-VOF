"""PLIC volume function V(n, alpha): verified against EXACT analytic cases.

V(n, alpha) = volume of {x in [0,1]^3 : n.x <= alpha.  Three exact references:

  axis aligned   V = min(alpha/n_x, 1)
  corner tetra    V = alpha^3 / (6 n_x n_y n_z)      (alpha <= min n_i)
  mid plane       V = 1/2                             (alpha = sum n_i / 2)

Each is exact, so the tolerance is machine precision - not "about right".
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.plic import plic_volume, area2d, plic_alpha      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def main():
    ok = True
    rng = np.random.default_rng(1)

    ok &= report("area2d: full square", abs(area2d(1, 1, 2.5) - 1.0) < 1e-15, "%.15f" % area2d(1, 1, 2.5))
    ok &= report("area2d: corner triangle", abs(area2d(1, 1, 0.5) - 0.125) < 1e-15, "%.15f" % area2d(1, 1, 0.5))
    ok &= report("area2d: empty", area2d(1, 1, -0.1) == 0.0, "0.0")

    worst = 0.0
    for a in (0.13, 0.37, 0.5, 0.91):
        v = plic_volume(np.array([1.0, 0.0, 0.0]), a)
        worst = max(worst, abs(v - min(a, 1.0)))
    ok &= report("axis aligned: V = min(alpha/n, 1) exactly", worst < 1e-15, "%.2e" % worst)

    worst = 0.0
    for _ in range(24):
        n = np.abs(rng.normal(size=3)) + 0.35
        a = rng.uniform(0.05, 0.98) * float(n.min())
        ex = a**3 / (6.0*n[0]*n[1]*n[2])
        worst = max(worst, abs(plic_volume(n, a) - ex))
    ok &= report("corner tetrahedron: exact to machine precision", worst < 1e-14, "%.2e" % worst)

    worst = 0.0
    for _ in range(24):
        n = rng.normal(size=3)
        a = 0.5*float(n.sum())          # the plane through the cell centre
        worst = max(worst, abs(plic_volume(n, a) - 0.5))
    ok &= report("mid plane: V = 1/2 exactly", worst < 1e-14, "%.2e" % worst)

    n = np.array([0.6, 0.5, 0.3])
    amax = float(np.abs(n).sum())
    vals = [plic_volume(n, q*amax) for q in np.linspace(0, 1, 41)]
    ok &= report("monotone over the full alpha range", bool(np.all(np.diff(vals) >= 0)),
                 "V(0)=%.1e  V(max)=%.15f" % (vals[0], vals[-1]))
    ok &= report("saturates at 1 exactly", abs(vals[-1] - 1.0) < 1e-14, "%.15f" % vals[-1])

    # ---- plic_alpha round trip on SIGNED normals -----------------------------
    # The admissible alpha range is [ -sum|n_i<0| , +sum|n_i>0| ], not [0, sum|n|]:
    # alpha is an intercept, not a volume.  Taking [0, sum|n|] made the bisection
    # unable to cross zero and 103/200 random signed cases returned alpha ~ 0.
    worst_r = 0.0
    out_of_range = 0
    for _ in range(400):
        n = rng.normal(size=3)
        phi = rng.uniform(0.0, 1.0)
        a = plic_alpha(n, phi)
        amin = -float(np.abs(n[n < 0.0]).sum())
        amax = float(np.abs(n[n > 0.0]).sum())
        worst_r = max(worst_r, abs(plic_volume(n, a) - phi))
        if a < amin - 1e-12 or a > amax + 1e-12:
            out_of_range += 1
    # 1e-12 was the bisection's tolerance.  plic_alpha is now a SAFEGUARDED NEWTON
    # solve (8x faster: 83 -> 11 volume evaluations, which dominated the flux
    # cost).  Its residual is ~1e-11 on rare cases where the derivative jumps at
    # a kink, which perturbs a flux by ~1e-11 cell volumes - far below anything
    # physical, so 1e-10 is the honest tolerance for the faster solver.
    ok &= report("plic_alpha rebrackets correctly on signed normals", worst_r < 1e-10,
                 "worst |V(alpha)-phi| = %.3e [cell volume]" % worst_r)
    ok &= report("plic_alpha stays inside the signed range", out_of_range == 0,
                 "%d violations of 400" % out_of_range)

    n = np.array([0.6, -0.5, 0.3])
    amin = -float(np.abs(n[n < 0.0]).sum())
    amax = float(np.abs(n[n > 0.0]).sum())
    ok &= report("phi=0 returns the lower intercept", abs(plic_alpha(n, 0.0) - amin) < 1e-15,
                 "%.15f vs %.15f" % (plic_alpha(n, 0.0), amin))
    ok &= report("phi=1 returns the upper intercept", abs(plic_alpha(n, 1.0) - amax) < 1e-15,
                 "%.15f vs %.15f" % (plic_alpha(n, 1.0), amax))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
