"""A3 acceptance: Marangoni shear on the flow box must match the solver.

The traction is applied as a Neumann flux on the free surface, which is exactly
how clean_solver.MACViscousPredictor consumes top_shear, so the whole step can
be compared to roundoff.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import clean_solver as cs                                       # noqa: E402
from lpbf_ops import build_uniform, viscous_predict             # noqa: E402
from lpbf_ops.marangoni import marangoni_shear, top_force       # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    ok = True
    h = 1.0e-5
    nx, ny, nz = 8, 6, 4
    rho, mu, dt = 4400.0, 4.03e-3, 1.0e-6
    dgamma = -2.6e-4                     # N/(m K), the material card value
    grid = cs.CartesianGrid(nx * h, ny * h, nz * h, nx, ny, nz)
    mesh = build_uniform(nx, ny, nz, h, h, h)

    rng = np.random.default_rng(11)
    T = 2000.0 + 300.0 * rng.standard_normal((nx, ny, nz))
    tau_x, tau_y = marangoni_shear(T, h, h, dgamma)
    ref_x, ref_y = cs.marangoni_surface_shear(grid, T, dgamma)
    d = max(float(np.abs(tau_x - ref_x).max()), float(np.abs(tau_y - ref_y).max()))
    scale = max(float(np.abs(ref_x).max()), float(np.abs(ref_y).max()))
    ok &= report("shear identical to clean_solver", d / scale < 1e-14,
                 "max diff / scale = %.1e, shapes %s %s" % (d / scale, tau_x.shape, tau_y.shape))

    # activation: min of the two adjacent top cells multiplies the shear
    fl = rng.uniform(0.3, 1.0, (nx, ny, nz))
    ours = marangoni_shear(T, h, h, dgamma, activation=fl)
    act_top = fl[:, :, -1]
    manual_x = -2.6e-4 * (T[1:, :, -1] - T[:-1, :, -1]) / h * np.minimum(act_top[:-1, :], act_top[1:, :])
    d2 = float(np.abs(ours[0] - manual_x).max()) / max(float(np.abs(manual_x).max()), 1e-300)
    ok &= report("activation multiplies min adjacent f_l", d2 < 1e-14, "rel diff = %.1e" % d2)

    # uniform temperature -> no Marangoni force
    zx, zy = marangoni_shear(np.full((nx, ny, nz), 2100.0), h, h, dgamma)
    ok &= report("uniform T gives zero shear", np.all(zx == 0.0) and np.all(zy == 0.0),
                 "exactly zero")

    # net force of a linear field: analytic
    xx = (np.arange(nx) + .5) * h
    Tlin = np.zeros((nx, ny, nz))
    Tlin += 1.0e6 * xx[:, None, None]
    tx, ty = marangoni_shear(Tlin, h, h, dgamma)
    f = top_force(tx, ty, h, h)
    analytic = dgamma * 1.0e6 * ((nx - 1) * h) * (ny * h)   # tau * wetted area
    ok &= report("net tangential force is analytic",
                 abs(f["fx_N"] - analytic) / abs(analytic) < 1e-14,
                 "F = %.4e N (analytic %.4e N)" % (f["fx_N"], analytic))
    ok &= report("shear has no normal component", np.all(ty == 0.0),
                 "tx only, ty = 0 for a pure x gradient")

    # full step with traction, against the solver predictor
    shapes = ((nx + 1, ny, nz), (nx, ny + 1, nz), (nx, ny, nz + 1))
    u = rng.standard_normal(shapes[0]); v = rng.standard_normal(shapes[1])
    w = rng.standard_normal(shapes[2])
    for a in range(3):
        arr = (u, v, w)[a]
        walls = [slice(None)] * 3
        walls[a] = [0, -1]
        arr[tuple(walls)] = 0.0
    predictor = cs.MACViscousPredictor(grid, rho, mu)
    theirs, _ = predictor.predict(u, v, w, dt, top_shear=(tau_x, tau_y))
    mine, _ = viscous_predict(mesh, (u, v, w), dt, rho, mu, solve=spla.spsolve,
                              top_shear=(tau_x, tau_y))
    for a in range(3):
        sl = [slice(None)] * 3
        sl[a] = slice(1, -1)
        diff = float(np.abs(theirs[a][tuple(sl)] - mine[a][tuple(sl)]).max())
        scl = max(float(np.abs(theirs[a][tuple(sl)]).max()), 1e-300)
        ok &= report("one step with traction identical [axis %d]" % a, diff / scl < 1e-12,
                     "max|du| = %.2e (rel %.1e)" % (diff, diff / scl))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
