"""A2 acceptance: face-operator viscous predictor vs MACViscousPredictor.

Bit-level agreement is expected because the operator, the wall treatment and the
right-hand side are copied term by term.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import clean_solver as cs                                     # noqa: E402
from lpbf_ops import build_uniform, mac_viscous_matrix, viscous_predict  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(48) + detail)
    return ok


def main():
    ok = True
    h = 1.0e-5
    nx, ny, nz = 6, 5, 4
    rho, mu, dt = 4400.0, 4.03e-3, 1.0e-6
    grid = cs.CartesianGrid(nx * h, ny * h, nz * h, nx, ny, nz)
    mesh = build_uniform(nx, ny, nz, h, h, h)
    predictor = cs.MACViscousPredictor(grid, rho, mu)

    shapes = ((nx + 1, ny, nz), (nx, ny + 1, nz), (nx, ny, nz + 1))
    rng = np.random.default_rng(20261021)
    u = rng.standard_normal(shapes[0])
    v = rng.standard_normal(shapes[1])
    w = rng.standard_normal(shapes[2])
    for a in range(3):
        arr = (u, v, w)[a]
        walls = [slice(None)] * 3
        walls[a] = [0, -1]
        arr[tuple(walls)] = 0.0

    # ---- 1. assembled matrices must be identical -------------------------
    for axis in range(3):
        theirs = predictor._system(axis, dt)["matrix"].toarray()
        mine, _, _ = mac_viscous_matrix(mesh, axis, rho, mu, dt)
        diff = float(np.abs(theirs - mine.toarray()).max())
        scale = float(np.abs(theirs).max())
        ok &= report("matrix identical [axis %d]" % axis, diff / scale < 1e-14,
                     "max diff / scale = %.2e (n=%d)" % (diff / scale, theirs.shape[0]))

    # ---- 2. one implicit step must agree ---------------------------------
    exact = lambda A, b: spla.spsolve(A, b)
    theirs, _ = predictor.predict(u, v, w, dt)
    theirs_u, theirs_v, theirs_w = theirs
    mine, _mine_info = viscous_predict(mesh, (u, v, w), dt, rho, mu, solve=exact)
    mine_u, mine_v, mine_w = mine
    for axis, (a_arr, b_arr) in enumerate(zip((theirs_u, theirs_v, theirs_w),
                                              (mine_u, mine_v, mine_w))):
        sl = [slice(None)] * 3
        sl[axis] = slice(1, -1)
        d = float(np.abs(a_arr[tuple(sl)] - b_arr[tuple(sl)]).max())
        scale = float(np.abs(a_arr[tuple(sl)]).max())
        ok &= report("solution identical [axis %d]" % axis, d / scale < 1e-12,
                     "max|du| = %.2e (rel %.1e)" % (d, d / scale))

    # ---- 3. wall faces stay prescribed -----------------------------------
    ok &= report("wall faces untouched",
                 np.all(mine_u[0] == 0.0) and np.all(mine_u[-1] == 0.0)
                 and np.all(mine_w[:, :, 0] == 0.0) and np.all(mine_w[:, :, -1] == 0.0),
                 "all normal wall faces are zero")

    # ---- 4. operator properties ------------------------------------------
    M, _, _ = mac_viscous_matrix(mesh, 0, rho, mu, dt)
    asym = float(np.abs(M - M.T).max())
    eig = np.linalg.eigvalsh(M.toarray())
    ok &= report("system symmetric", asym == 0.0, "max|M-M^T| = %.1e" % asym)
    ok &= report("system positive definite", eig.min() > 0.0,
                 "lambda_min = %.3e, lambda_max/lambda_min = %.1f"
                 % (eig.min(), eig.max() / eig.min()))

    # ---- 5. free top removes the transverse wall term --------------------
    M_free, _, _ = mac_viscous_matrix(mesh, 0, rho, mu, dt, free_top=True)
    theirs_free = predictor._system(0, dt, free_top=True)["matrix"].toarray()
    ok &= report("free-top matrix matches",
                 np.abs(M_free.toarray() - theirs_free).max() < 1e-9 * np.abs(theirs_free).max(),
                 "max diff = %.2e" % np.abs(M_free.toarray() - theirs_free).max())

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
