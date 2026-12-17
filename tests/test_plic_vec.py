"""Vectorised PLIC kernels must agree with the scalar ones to machine precision."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.plic import plic_volume, plic_alpha          # noqa: E402
from lpbf_ops.plic_vec import (plic_volume_many, plic_alpha_many,      # noqa: E402
                               area2d_many, plic_dvolume_many)
from lpbf_ops.plic import area2d as area2d_scalar          # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(56) + detail)
    return ok


def main():
    ok = True
    rng = np.random.default_rng(0)

    a = rng.uniform(0, 1, 200); b = rng.uniform(0, 1, 200)
    c = rng.uniform(-0.5, 2.5, 200)
    ref = np.array([area2d_scalar(a[i], b[i], c[i]) for i in range(200)])
    err = float(np.abs(area2d_many(a, b, c) - ref).max())
    ok &= report("vectorised area2d matches scalar", err < 1e-15, "max diff = %.2e" % err)

    # ---- degenerate but MOST COMMON configuration: exact axis-aligned normals.
    # A random normal never has an exact zero, so this was missed, and the
    # doubly degenerate branch of antideriv2d divided 0/0 and returned NaN for
    # every axis-aligned interface (caught by the GPU teammate).
    axis_n = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                       [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    axis_a = np.array([0.5, 0.3, 0.7, 0.5, 0.7])
    ref = np.array([plic_volume(axis_n[i], axis_a[i]) for i in range(len(axis_n))])
    got = plic_volume_many(axis_n, axis_a)
    ok &= report("axis-aligned normals are finite and exact",
                 bool(np.all(np.isfinite(got))) and float(np.abs(got - ref).max()) < 1e-15,
                 "max diff = %.2e" % (float(np.abs(got - ref).max()) if np.all(np.isfinite(got)) else float("nan")))

    N = 400
    ns = rng.normal(size=(N, 3))
    amin = -np.abs(np.where(ns < 0, ns, 0)).sum(axis=1)
    amax = np.abs(np.where(ns > 0, ns, 0)).sum(axis=1)
    alpha = amin + rng.uniform(0, 1, N)*(amax - amin)
    ref = np.array([plic_volume(ns[i], alpha[i]) for i in range(N)])
    err = float(np.abs(plic_volume_many(ns, alpha) - ref).max())
    ok &= report("vectorised plic_volume matches scalar", err < 1e-14, "max diff = %.2e" % err)

    # alpha on the degenerate normals too: the flux reconstructs axis-aligned
    # interfaces constantly, and plic_alpha_many used to return ~0 there.
    phi_ax = np.array([0.1, 0.5, 0.9, 0.5, 0.9])
    ref_ax = np.array([plic_alpha(axis_n[i], phi_ax[i]) for i in range(len(axis_n))])
    got_ax = plic_alpha_many(axis_n, phi_ax)
    ok &= report("axis-aligned plic_alpha is correct",
                 float(np.abs(got_ax - ref_ax).max()) < 1e-12,
                 "max diff = %.2e" % float(np.abs(got_ax - ref_ax).max()))

    phi = rng.uniform(0.0, 1.0, N)
    ref = np.array([plic_alpha(ns[i], phi[i]) for i in range(N)])
    av = plic_alpha_many(ns, phi)
    da = float(np.abs(av - ref).max())
    res = float(np.abs(plic_volume_many(ns, av) - phi).max())
    ok &= report("vectorised plic_alpha agrees with the scalar solve", da < 1e-6,
                 "max |alpha diff| = %.2e" % da)
    ok &= report("vectorised plic_alpha residual", res < 1e-15,
                 "max |V(alpha)-phi| = %.3e [cell volume]" % res)

    # the derivative must match a central difference of the vectorised volume
    dv = plic_dvolume_many(ns, alpha)
    h = 1e-7*np.abs(ns).sum(axis=1)
    num = (plic_volume_many(ns, alpha + h) - plic_volume_many(ns, alpha - h))/(2*h)
    sel = np.abs(num) > 1e-6
    rel = float(np.abs(dv[sel] - num[sel]).max()/np.abs(num[sel]).max())
    ok &= report("vectorised dV/dalpha matches a central difference", rel < 1e-4,
                 "max relative diff = %.2e over %d cells" % (rel, int(sel.sum())))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
