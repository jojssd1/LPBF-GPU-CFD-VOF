"""Height-function curvature against the analytic sphere.

The primary case uses a one-cell smooth interface, which is what an advected VOF
actually looks like.  A stair-stepped (binary) sphere is the pessimistic bound:
its column height is quantised to whole cells, so gentle curvature is swamped by
quantisation noise.  Reporting both keeps the method honest.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.curvature import (capillary_pressure, curvature_from_height,   # noqa: E402
                                curvature_lsq, surface_height)


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def sphere(n, R, width=1.0):
    """VOF sphere with a one-cell smooth interface."""
    x = np.arange(n) + 0.5 - n / 2.0
    y = np.arange(n) + 0.5 - n / 2.0
    z = np.arange(n) + 0.5
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    d = np.sqrt(X * X + Y * Y + Z * Z) - R
    return np.clip(0.5 - d / width, 0.0, 1.0)


def binary_sphere(n, R):
    x = np.arange(n) + 0.5 - n / 2.0
    y = np.arange(n) + 0.5 - n / 2.0
    z = np.arange(n) + 0.5
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return ((X * X + Y * Y + Z * Z) < R * R).astype(float)


def apex_mean(k, n):
    a = n // 2
    return float(k[a - 1:a + 1, a - 1:a + 1].mean())


def main():
    ok = True
    n, R = 64, 16.0
    analytic = 2.0 / R
    fl = sphere(n, R)

    k3 = apex_mean(curvature_from_height(fl, 1, 1, 1), n)
    kl = apex_mean(curvature_lsq(fl, 1, 1, 1), n)
    e3 = abs(k3 - analytic) / analytic
    el = abs(kl - analytic) / analytic
    ok &= report("smooth interface, 3-point", e3 < 0.08,
                 "kappa %.5f vs %.5f (%.1f%%)" % (k3, analytic, 100 * e3))
    ok &= report("smooth interface, least squares", el < 0.05,
                 "kappa %.5f vs %.5f (%.1f%%)" % (kl, analytic, 100 * el))

    # quantisation bound: reported, not asserted
    kb = apex_mean(curvature_lsq(binary_sphere(n, R), 1, 1, 1), n)
    print("     note: binary (stair-stepped) interface gives %.0f%% - quantisation,"
          " not a method error" % (100 * abs(kb - analytic) / analytic))

    # accuracy must improve with radius
    errs = []
    for RR in (8.0, 16.0, 32.0):
        nn = int(4 * RR)
        errs.append(abs(apex_mean(curvature_lsq(sphere(nn, RR), 1, 1, 1), nn) - 2.0 / RR)
                    / (2.0 / RR))
    ok &= report("error shrinks with radius", errs[2] < 0.8 * errs[0],
                 "%.1f%% -> %.1f%% -> %.1f%%" % tuple(100 * e for e in errs))

    flat = np.zeros((20, 20, 10)); flat[:, :, :5] = 1.0
    kf = curvature_from_height(flat, 1, 1, 1)
    ok &= report("flat surface has no curvature", np.abs(kf[1:-1, 1:-1]).max() < 1e-12,
                 "max |kappa| = %.1e" % np.abs(kf[1:-1, 1:-1]).max())

    k2 = apex_mean(curvature_lsq(sphere(n, 8.0), 1, 1, 1), n)
    ok &= report("smaller sphere is more curved", k2 > 1.5 * kl,
                 "kappa(R=8) = %.4f vs kappa(R=16) = %.4f" % (k2, kl))

    H = surface_height(fl, 1.0)
    a = n // 2
    ok &= report("height is the column integral", abs(H[a, a] - R) < 1.5,
                 "H(0,0) = %.2f vs R = %.0f" % (H[a, a], R))

    p1 = capillary_pressure(fl, 1, 1, 1, 1.52)[a, a]
    p2 = capillary_pressure(fl, 1, 1, 1, 3.04)[a, a]
    ok &= report("pressure scales with sigma", abs(p2 / p1 - 2.0) < 1e-12,
                 "ratio %.6f" % (p2 / p1))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
