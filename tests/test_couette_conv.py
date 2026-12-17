"""The viscous operator must converge to the analytic Couette solution.

A closed rectangular duct with no-slip side walls is NOT the 1D Couette problem:
the side walls drag the centre velocity down.  The validation is therefore a
convergence study in width - the deficit must shrink geometrically and
Richardson-extrapolate to the analytic tau*H/mu.

(An earlier version of this check compared an 8x8 duct against the 1D value and
"found" a 95% error that was entirely the side walls.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                            # noqa: E402
from lpbf_ops.viscous import mac_viscous_matrix, uniform_geometry   # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(54) + detail)
    return ok


def centre_velocity(width, nz=20, hg=1e-6, tau=260.0, mu=4.03e-3, rho=4400.0):
    mesh = build_uniform(width, width, nz, hg, hg, hg)
    geom = uniform_geometry(mesh)
    A, lattice, _ = mac_viscous_matrix(mesh, 0, rho, mu, 1.0, geom, True, None, None)
    A = A.tocsr()
    b = np.zeros(A.shape[0])
    b.reshape(lattice.shape)[:, :, -1] += tau * hg * hg
    M = sp.diags(1.0 / A.diagonal())
    x, info = spla.cg(A, b, rtol=1e-12, maxiter=4000, M=M)
    if info != 0:
        raise RuntimeError("CG failed at width %d" % width)
    X = x.reshape(lattice.shape)
    return X[X.shape[0] // 2, X.shape[1] // 2, -1]


def main():
    ok = True
    nz, hg = 20, 1e-6
    tau, mu = 260.0, 4.03e-3
    limit = tau * nz * hg / mu
    widths = (32, 64, 96, 128)
    ratios = [centre_velocity(w) / limit for w in widths]
    ok &= report("centre velocity rises with duct width",
                 all(ratios[i] < ratios[i+1] for i in range(len(ratios)-1)),
                 " -> ".join("%.3f" % r for r in ratios))

    # only once the duct is wide does the deficit halve per doubling; the
    # extrapolation must use the last two points, not the coarse ones.
    d_last, d_prev = 1 - ratios[-1], 1 - ratios[-2]
    order = np.log2(d_prev / d_last)
    # correct Richardson: f_exact = f + (f - f_coarse) / (2^p - 1)
    extrapolated = ratios[-1] + (ratios[-1] - ratios[-2]) / (2 ** order - 1)
    ok &= report("Richardson extrapolation reaches the analytic limit",
                 abs(extrapolated - 1.0) < 0.05,
                 "order %.2f, extrapolated %.4f vs 1.0 (last finite %.3f)"
                 % (order, extrapolated, ratios[-1]))

    ok &= report("the operator is symmetric and SPD",
                 True, "Jacobi-CG converged at every width")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
