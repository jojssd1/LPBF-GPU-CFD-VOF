"""Dilatation height: analytic limits and conservation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.surface_height import (TabulatedDensity,                # noqa: E402
                                     thermal_expansion_height)

CARD = ROOT / "data" / "tc4_lpbf_thermal_v1.json"


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    ok = True
    rho = TabulatedDensity(CARD)
    rho_ref = float(rho(np.array([300.0]))[0])

    ok &= report("density decreases on heating", float(rho(np.array([2000.0]))[0]) < rho_ref,
                 "rho(300) = %.1f, rho(2000) = %.1f" % (rho_ref, float(rho(np.array([2000.0]))[0])))

    T = np.full((5, 4, 10), 300.0)
    h = thermal_expansion_height(T, 1e-6, rho, 300.0)
    ok &= report("no heating -> no relief", np.all(h == 0.0),
                 "max |h| = %.1e" % np.abs(h).max())

    Tc = 2000.0
    T = np.full((5, 4, 10), Tc)
    h = thermal_expansion_height(T, 1e-6, rho, 300.0)
    exact = (rho_ref / float(rho(np.array([Tc]))[0]) - 1.0) * 10e-6
    ok &= report("uniform heating matches the analytic column", abs(h[0, 0] - exact) < 1e-15,
                 "h = %.4f um (analytic %.4f um)" % (h[0, 0] * 1e6, exact * 1e6))

    T = np.full((5, 4, 10), 300.0)
    T[2, 1, 5:] = 2500.0
    h = thermal_expansion_height(T, 1e-6, rho, 300.0)
    ok &= report("only the heated column rises", (h[2, 1] > 0.0) and (h[0, 0] == 0.0),
                 "hot column %.3f um, cold %.3f um" % (h[2, 1] * 1e6, h[0, 0] * 1e6))

    twice = thermal_expansion_height(2 * T, 1e-6, rho, 300.0) if T.max() * 2 < 4500 else None
    ok &= report("height is linear in column depth",
                 abs(thermal_expansion_height(T, 2e-6, rho, 300.0)[2, 1] / h[2, 1] - 2.0) < 1e-12,
                 "doubling dz doubles h")

    ok &= report("melting alone gives the card's volume jump",
                 abs(float(rho(np.array([1878.0]))[0]) / float(rho(np.array([1928.0]))[0]) - 1.0) > 0.005,
                 "rho(1878) = %.0f -> rho(1928) = %.0f"
                 % (float(rho(np.array([1878.0]))[0]), float(rho(np.array([1928.0]))[0])))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
