"""Height-field curvature: analytic on a circle, zero on a plane, O(dx^2)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.height import curvature_height, gradient_height, advance_height, volume  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def main():
    ok = True
    dx = dy = 1e-6
    nx = ny = 64
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")

    flat = np.full((nx, ny), 100e-6)
    k0 = curvature_height(flat, dx, dy)
    ok &= report("a plane has exactly zero curvature", np.abs(k0).max() < 1e-6,
                 "max |kappa| = %.2e" % np.abs(k0).max())

    gx, gy = gradient_height(flat, dx, dy)
    ok &= report("a plane has zero gradient", np.abs(gx).max() < 1e-9, "%.1e" % np.abs(gx).max())

    # a circular cylinder of radius R along y: h(x) = zc + sqrt(R^2 - (x-xc)^2)
    R = 16e-6
    xc, zc = 32 * dx, 100e-6 - R
    arg = R*R - (X - xc)**2
    arc = zc + np.sqrt(np.maximum(arg, 0.0))
    keep = (np.abs(X - xc) < 0.6 * R) & (arg > 0)
    k = curvature_height(arc, dx, dy)
    kk = k[keep]
    err = np.abs(kk - 1.0/R) / (1.0/R)
    ok &= report("circle R=16um: curvature within 1%", err.max() < 0.01,
                 "max rel err = %.2f%%, mean = %.2f%%" % (100*err.max(), 100*err.mean()))

    h = np.full((nx, ny), 100e-6)
    h[:, :] += 1e-6*np.sin(2*np.pi*X/(8*dx))
    v0 = volume(h, dx, dy)
    us = np.zeros_like(h); vs = np.zeros_like(h); ws = np.zeros_like(h)
    h2 = advance_height(h, us, vs, ws, 1e-7, dx, dy)
    ok &= report("no velocity -> height unchanged", np.abs(h2 - h).max() < 1e-18,
                 "max |dh| = %.1e" % np.abs(h2 - h).max())

    u = np.full((nx, ny), 1.0); v = np.zeros_like(u); w = np.zeros_like(u)
    h3 = advance_height(h, u, v, w, 1e-9, dx, dy)
    v3 = volume(h3, dx, dy)
    ok &= report("uniform translation conserves volume", abs(v3 - v0)/v0 < 1e-10,
                 "dV/V = %.2e" % (abs(v3 - v0)/v0))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
