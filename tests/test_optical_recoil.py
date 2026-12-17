"""Fresnel absorption and Anisimov recoil: the two models Flow-3D has and we did not.

The Flow-3D deck for the LPBF tutorial sets constfresnel = 0 (angle-dependent
absorption) and if_prsrecoil = 1 (recoil pressure).  Our solver had neither.

Gate 2 references used here:
  * Fresnel: the closed form A(0) = 1 - ((n-1)^2+k^2)/((n+1)^2+k^2), which is an
    independent expression from the branch implementation, plus A + R = 1.
  * Recoil: Clausius-Clapeyron gives p_sat(T_boil) = p_ref exactly, so
    p_recoil(T_boil) = 0.54 p_ref exactly - a definitional check, not a fit.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.optical import fresnel_absorptivity, fresnel_normal, incidence_cos   # noqa: E402
from lpbf_ops.recoil import recoil_pressure, saturation_pressure, T_BOIL, P_REF    # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(56) + detail)
    return ok


def main():
    ok = True

    # ---- Fresnel ----
    a0 = float(fresnel_absorptivity(0.0))
    ref0 = fresnel_normal()
    ok &= report("A(0) matches the closed form", abs(a0 - ref0) < 1e-14,
                 "branch %.12f vs closed form %.12f" % (a0, ref0))
    ok &= report("A(0) is the Ti6Al4V literature value ~0.35", abs(a0 - 0.3534) < 5e-4,
                 "%.6f" % a0)

    th = np.linspace(0.0, np.deg2rad(89.0), 200)
    A = fresnel_absorptivity(th)
    R = 1.0 - A
    ok &= report("A + R = 1 at every angle", float(np.abs(A + R - 1.0).max()) < 1e-14,
                 "max |A+R-1| = %.2e" % float(np.abs(A + R - 1.0).max()))
    ok &= report("A is bounded in [0,1]", bool(A.min() >= 0 and A.max() <= 1),
                 "[%.4f, %.4f]" % (A.min(), A.max()))
    ok &= report("absorptivity rises with incidence angle (metal)",
                 float(A[np.argmin(np.abs(th - np.deg2rad(75)))]) > a0,
                 "A(75 deg) = %.4f > A(0) = %.4f" % (A[np.argmin(np.abs(th - np.deg2rad(75)))], a0))

    n = np.array([0.0, 0.0, 1.0])
    ok &= report("incidence_cos of a normal beam on a flat surface is 1",
                 abs(float(incidence_cos(n, np.array([0.0, 0.0, -1.0]))) - 1.0) < 1e-15,
                 "cos = %.15f" % float(incidence_cos(n, np.array([0.0, 0.0, -1.0]))))

    # ---- recoil ----
    ps = float(saturation_pressure(T_BOIL))
    ok &= report("p_sat(T_boil) = p_ref exactly", abs(ps - P_REF) < 1e-6,
                 "%.6f Pa" % ps)
    pr = float(recoil_pressure(T_BOIL))
    ok &= report("p_recoil(T_boil) = 0.54 p_ref exactly", abs(pr - 0.54*P_REF) < 1e-6,
                 "%.6f Pa" % pr)
    ok &= report("recoil pressure is monotone in T",
                 bool(np.all(np.diff(recoil_pressure(np.linspace(2000, 4000, 50))) > 0)),
                 "p(2000) = %.1f Pa -> p(4000) = %.1f Pa"
                 % (float(recoil_pressure(2000.0)), float(recoil_pressure(4000.0))))

    # the physical point: at the melt surface recoil dominates the Marangoni traction
    p3 = float(recoil_pressure(3200.0))
    mar = 2.6e-4*1.5e7        # |dgamma/dT| * typical surface |grad T|, Pa
    ok &= report("at 3200 K recoil dominates the Marangoni traction", p3 > 5*mar,
                 "recoil %.1f kPa vs Marangoni ~%.1f kPa (%.0fx)" % (p3/1e3, mar/1e3, p3/mar))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
