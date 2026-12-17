"""Gradient smoothing [1,2,1]/4: exact for linear fields, gain 0 at Nyquist.

Kernel symbol: H(theta) = cos^2(theta/2), so the response per pass is

    1-cell (Nyquist) mode  -> gain 0.000   (annihilated, not merely damped)
    2-cell mode            -> gain 0.500
    4-cell mode            -> gain 0.854

Edges are padded with mode="edge" (Neumann), so the outermost `passes` cells
are NOT exact for a linear field: the first version of this test measured the
whole array and failed for that reason alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.step import _smooth_vec3      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(58) + detail)
    return ok


def interior(a, n):
    return a[n:a.shape[0]-n, n:a.shape[1]-n, n:a.shape[2]-n]


def gain_for(period, passes, nx=65, ny=5, nz=5):
    # a PURE sinusoid: a square wave is not a single Fourier mode, so its
    # peak stays at the plateau value and does not measure a gain at all.
    prof = np.cos(2.0*np.pi*np.arange(nx)/period)
    g = np.zeros((nx, ny, nz, 3))
    g[:, :, :, 0] = prof[:, None, None]
    o = _smooth_vec3(g, passes)
    m = 2*passes + period
    return np.abs(o[m:nx-m, :, :, 0]).max()


def main():
    ok = True
    nx, ny, nz = 13, 9, 11
    f = np.zeros((nx, ny, nz, 3))
    f[:, :, :, 0] = 2.0*np.arange(nx)[:, None, None] + 3.0
    f[:, :, :, 1] = 5.0

    p = 2
    out = _smooth_vec3(f, p)
    d = np.abs(interior(out, p) - interior(f, p)).max()
    ok &= report("linear field preserved in the interior", d < 1e-12, "max |df| = %.1e" % d)
    ok &= report("constant stays constant", abs(out[:, :, :, 1] - 5.0).max() < 1e-12, "5.0")

    g1 = gain_for(2, 1)
    ok &= report("Nyquist (1-cell) mode is annihilated", g1 < 1e-12, "gain = %.3f" % g1)
    g2 = gain_for(4, 1)
    ok &= report("2-cell mode gain after 1 pass", abs(g2 - 0.5) < 0.02, "%.3f (0.500)" % g2)
    g2b = gain_for(4, 2)
    ok &= report("2-cell mode gain after 2 passes", abs(g2b - 0.25) < 0.02, "%.3f (0.250)" % g2b)
    g2c = gain_for(4, 3)
    ok &= report("2-cell mode gain after 3 passes", abs(g2c - 0.125) < 0.02, "%.3f (0.125)" % g2c)
    g4 = gain_for(4, 1)
    ok &= report("4-cell mode gain after 1 pass", abs(g4 - 0.5) < 0.02, "%.3f (0.500)" % g4)
    g8 = gain_for(8, 1)
    ok &= report("8-cell mode gain after 1 pass", abs(g8 - 0.854) < 0.02, "%.3f (0.854)" % g8)

    ok &= report("zero passes is a no-op", np.abs(_smooth_vec3(f, 0) - f).max() == 0.0, "exact")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
