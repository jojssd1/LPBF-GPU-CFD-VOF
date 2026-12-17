"""PLIC geometric advection (lpbf_ops.plic_flux): conservation, boundedness, sharpness.

The first version of this test used two wrong criteria that the implementer caught:
  * a uniform velocity in a CLOSED domain drains the inlet cell, which legitimately
    enters the 0.02<phi<0.98 band, so "the band widened" was the exact solution;
  * comparing against np.roll of the initial field ignores that the analytic
    solution of a CFL=1 sweep in a closed domain is a shift plus an emptied tail.
Both are fixed: the band is measured on the interior and every comparison is made
against the analytic solution of the same discrete problem.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.plic import plic_volume          # noqa: E402
from lpbf_ops.plic_flux import plic_flux_axis  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(56) + detail)
    return ok


def plane_field(n, shape, alpha0):
    p = np.zeros(shape)
    xs = [np.arange(s) + 0.5 for s in shape]
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                p[i, j, k] = plic_volume(n, alpha0 - (n[0]*xs[0][i] + n[1]*xs[1][j] + n[2]*xs[2][k]))
    return p


def sl3(axis, v):
    s = [slice(None)]*3
    s[axis] = v
    return tuple(s)


def main():
    ok = True
    dx, dt = 1e-6, 1e-9
    for axis in (0, 2):
        sh = (10, 6, 10)
        n = np.zeros(3); n[axis] = 1.0
        p0 = plane_field(n, sh, 5.0)
        v = np.full(sh[axis] + 1, 0.35*dx/dt)
        v[0] = 0.0; v[-1] = 0.0
        p1, F = plic_flux_axis(p0, v, dt, dx, axis)
        dv = abs(p1.sum() - p0.sum())/p0.sum()
        ok &= report("axis %d volume conserved" % axis, dv < 1e-14, "dV/V = %.2e" % dv)
        rng = (float(p1.min()), float(p1.max()))
        ok &= report("axis %d phi stays in [0,1]" % axis,
                     rng[0] >= -1e-12 and rng[1] <= 1 + 1e-12, "[%.2e, %.2e]" % rng)
        q0 = p0[sl3(axis, slice(1, -1))]
        q1 = p1[sl3(axis, slice(1, -1))]
        b0 = int(((q0 > 0.02) & (q0 < 0.98)).sum())
        b1 = int(((q1 > 0.02) & (q1 < 0.98)).sum())
        ok &= report("axis %d interior band does not widen" % axis, b1 <= b0*1.25 + 2,
                     "%d -> %d cells" % (b0, b1))

    sh = (12, 6, 12)
    p0 = plane_field(np.array([1.0, 0.0, 0.0]), sh, 6.0)
    v = np.full(sh[0] + 1, 1.0*dx/dt); v[0] = 0.0; v[-1] = 0.0
    p1, _ = plic_flux_axis(p0, v, dt, dx, 0)
    exact = np.zeros_like(p0)
    exact[1:, :, :] = p0[:-1, :, :]
    err = float(np.abs(p1[1:-1] - exact[1:-1]).max())
    ok &= report("CFL=1 axis-aligned shift is exact", err < 1e-12, "max err = %.2e" % err)

    nn = np.array([0.6, 0.0, 0.8])
    sh = (20, 6, 20)
    p0 = plane_field(nn, sh, 0.6*10.0 + 0.8*10.0)
    v = np.full(sh[0] + 1, 1.0*dx/dt); v[0] = 0.0; v[-1] = 0.0
    p = p0.copy()
    ns = 6
    for _ in range(ns):
        p, _ = plic_flux_axis(p, v, dt, dx, 0)
    ref = np.zeros_like(p0)
    ref[ns:, :, :] = p0[:-ns, :, :]
    e = float(np.abs(p[2:18] - ref[2:18]).sum())
    ok &= report("slanted interface, %d CFL=1 sweeps" % ns, e < 1e-10, "L1 = %.2e" % e)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
