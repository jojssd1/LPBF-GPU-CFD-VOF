"""Analytic check: a uniform pressure over a disc gives a paraboloid."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.surface import capillary_height  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def main():
    ok = True
    n = 81
    h = 1.0e-6
    x = (np.arange(n) - n // 2) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    R = 30 * h
    disc = X ** 2 + Y ** 2 <= R ** 2
    p0, sigma = 4000.0, 1.52
    pressure = np.where(disc, p0, 0.0)

    z, info = capillary_height(pressure, disc, sigma, h, h, p_ref=0.0)
    analytic = -p0 * R * R / (4.0 * sigma)
    rel = abs(info["h_min"] - analytic) / abs(analytic)
    ok &= report("capillary depth matches -p R^2/(4 sigma)", rel < 0.03,
                 "numeric %.3f um vs analytic %.3f um (%.1f%%)"
                 % (info["h_min"] * 1e6, analytic * 1e6, rel * 100))

    ok &= report("surface is flat outside the pool", np.all(z[~disc] == 0.0), "zeros outside")

    flat, _ = capillary_height(np.zeros((n, n)), disc, sigma, h, h, p_ref=0.0)
    ok &= report("no pressure -> no depression", np.all(flat == 0.0), "exactly zero")

    z2, info2 = capillary_height(pressure * 4.0, disc, sigma, h, h, p_ref=0.0)
    ok &= report("depth scales with pressure", abs(info2["h_min"] / info["h_min"] - 4.0) < 1e-6,
                 "ratio = %.6f (linear)" % (info2["h_min"] / info["h_min"]))

    ok &= report("slope reported for the linearisation", 0.0 < info["max_slope"] < 0.4,
                 "max slope = %.3f" % info["max_slope"])

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
