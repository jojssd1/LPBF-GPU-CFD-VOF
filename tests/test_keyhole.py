"""Recoil closure: the boiling point, the Laplace balance and a synthetic keyhole."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.keyhole import (SaturationPressure, cap_curvature,      # noqa: E402
                              effective_surface_temperature, is_keyhole_regime,
                              net_recoil, required_curvature, wall_temperature)

CARD = ROOT / "data" / "tc4_evaporation_diagnostic_v1.json"
SIGMA = 1.52


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    ok = True
    psat = SaturationPressure(CARD)
    T_b = psat.boiling_temperature()

    ok &= report("boiling point closes p_sat = p_amb",
                 abs(float(psat(T_b)) / psat.p_amb - 1.0) < 1e-6,
                 "T_b = %.1f K, p_sat/p_amb = %.6f" % (T_b, float(psat(T_b)) / psat.p_amb))

    ok &= report("p_sat is monotone in T",
                 bool(np.all(np.diff(psat(np.linspace(2000, 5000, 200))) > 0)),
                 "increasing over 2000..5000 K")

    # the 0.54 Knudsen factor means the net push only turns positive above T_b
    net_b = float(net_recoil(T_b, psat))
    ok &= report("net recoil at T_b equals -0.46 p_amb",
                 abs(net_b + 0.46 * psat.p_amb) < 1e-6 * psat.p_amb,
                 "net(T_b) = %.3e Pa" % net_b)
    zero = wall_temperature(0.0 + 1e-12, psat, SIGMA)
    ok &= report("net recoil crosses zero just above T_b",
                 T_b < zero < T_b + 400.0,
                 "zero at %.1f K (T_b = %.1f K)" % (zero, T_b))

    a = 20e-6
    ok &= report("hemisphere curvature is 2/a", abs(cap_curvature(a, a) - 2.0 / a) / (2.0 / a) < 1e-12,
                 "kappa = %.4e 1/m" % cap_curvature(a, a))

    kappa = 8.0e4
    T_wall = wall_temperature(kappa, psat, SIGMA)
    back = float(required_curvature(net_recoil(T_wall, psat), SIGMA))
    ok &= report("sigma*kappa = net_recoil(T_wall)", abs(back - kappa) / kappa < 1e-6,
                 "T_wall = %.1f K, kappa back = %.4e" % (T_wall, back))

    ok &= report("stronger curvature needs a hotter wall",
                 wall_temperature(2.0e5, psat, SIGMA) > T_wall,
                 "%.1f K vs %.1f K" % (wall_temperature(2.0e5, psat, SIGMA), T_wall))

    # synthetic: a hemispherical-ish cavity whose wall is at 3776 K must close
    depth, half = 22.5e-6, 25.0e-6
    kap = cap_curvature(half, depth)
    Tw = wall_temperature(kap, psat, SIGMA)
    ok &= report("synthetic keyhole closes near 3776 K", abs(Tw - 3776.0) < 5.0,
                 "depth 22.5 um, width 50 um -> T_wall = %.1f K" % Tw)

    hot = np.array([3000.0, 3400.0, 5139.0])
    capped = effective_surface_temperature(hot, psat)
    ok &= report("surface temperature is capped at T_b",
                 abs(float(capped.max()) - T_b) < 1e-9 and float(capped[0]) == 3000.0,
                 "5139 K -> %.0f K" % capped.max())

    gate, why = is_keyhole_regime(0.46, T_b, psat, SIGMA, 45.8e-6)
    ok &= report("D/W 0.46 rejects the keyhole", gate is False, why)
    gate2, why2 = is_keyhole_regime(1.2, 3400.0, psat, SIGMA, 45.8e-6)
    ok &= report("deep aspect + cold wall still rejects", gate2 is False, why2)
    gate3, why3 = is_keyhole_regime(1.2, 4000.0, psat, SIGMA, 45.8e-6)
    ok &= report("deep aspect + hot wall admits", gate3 is True, why3)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
