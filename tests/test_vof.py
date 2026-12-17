"""VOF transport: conservation, boundedness, sharpness."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.vof import advect_vof, interface_normal, vof_volume   # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def uniform(shape, u):
    nx, ny, nz = shape
    return (np.full((nx + 1, ny, nz), float(u)),
            np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1)))


def main():
    ok = True

    # 1. uniform field + uniform flow, periodic: nothing may change
    f = np.full((24, 5, 5), 0.3)
    uf, vf, wf = uniform(f.shape, 1.0)
    g = f
    for _ in range(50):
        g = advect_vof(g, uf, vf, wf, 0.01, 1, 1, 1, boundary="periodic")
    ok &= report("uniform field preserved", np.abs(g - 0.3).max() < 1e-12,
                 "max |dphi| = %.1e" % np.abs(g - 0.3).max())

    # 2. volume conservation, periodic advection of a block
    f = np.zeros((40, 8, 8)); f[10:25, 2:6, 2:6] = 1.0
    v0 = vof_volume(f, 1, 1, 1)
    uf, vf, wf = uniform(f.shape, 2.0)
    g = f
    for _ in range(200):
        g = advect_vof(g, uf, vf, wf, 0.005, 1, 1, 1, boundary="periodic")
    e = abs(vof_volume(g, 1, 1, 1) - v0) / v0
    ok &= report("volume conserved (periodic)", e < 1e-10, "rel err %.2e" % e)

    # 3. a closed box must conserve too (no flux through the walls)
    f = np.zeros((30, 10, 10)); f[10:20, 3:7, 3:7] = 1.0
    v0 = vof_volume(f, 1, 1, 1)
    # discrete stream function -> exactly divergence-free face field, zero on walls
    nx, ny = 30, 10
    Xn = np.arange(nx + 1) / nx * np.pi
    Yn = np.arange(ny + 1) / ny * np.pi
    psi = np.sin(Xn)[:, None] * np.sin(Yn)[None, :] * 0.5      # (nx+1, ny+1)
    uf = np.zeros((nx + 1, ny, 10))
    vf = np.zeros((nx, ny + 1, 10))
    # unit grid spacing: the raw difference IS the derivative
    uf[:, :, :] = (psi[:, 1:] - psi[:, :-1])[:, :, None]
    vf[:, :, :] = (-(psi[1:, :] - psi[:-1, :]))[:, :, None]
    g = f
    for _ in range(100):
        g = advect_vof(g, uf, vf, np.zeros((30, 10, 11)), 0.004, 1, 1, 1, boundary="wall")
    e = abs(vof_volume(g, 1, 1, 1) - v0) / v0
    # float64 roundoff only: 100 steps of a flux difference
    ok &= report("volume conserved (closed box)", e < 1e-8, "rel err %.2e" % e)
    ok &= report("bounded in [0,1]", g.min() >= -1e-12 and g.max() <= 1 + 1e-12,
                 "range %.3f .. %.3f" % (g.min(), g.max()))

    # 4. compression sharpens without changing the volume
    f0 = np.zeros((60, 3, 3)); f0[:30] = 1.0
    uf, vf, wf = uniform(f0.shape, 1.0)
    def width(f):
        p = f[:, 1, 1]
        return int(((p > 0.05) & (p < 0.95)).sum())
    plain = f0.copy(); sharp = f0.copy()
    for _ in range(60):
        plain = advect_vof(plain, uf, vf, wf, 0.02, 1, 1, 1, 0.0, "periodic")
        sharp = advect_vof(sharp, uf, vf, wf, 0.02, 1, 1, 1, 1.0, "periodic")
    ok &= report("compression sharpens the front", width(sharp) < width(plain),
                 "width %d -> %d cells" % (width(plain), width(sharp)))
    v_ref = vof_volume(f0, 1, 1, 1)
    e_s = abs(vof_volume(sharp, 1, 1, 1) - v_ref) / v_ref
    ok &= report("compression keeps the volume", e_s < 1e-10, "rel err %.2e" % e_s)

    # 5. normal points out of the liquid
    f = np.zeros((10, 10, 10)); f[:5] = 1.0
    n, _ = interface_normal(f, 1, 1, 1)
    # convention: n = grad(phi)/|grad(phi)| points INTO the liquid
    ok &= report("normal points into the liquid", float(n[0][5, 5, 5]) < -0.5,
                 "n_x = %.2f" % float(n[0][5, 5, 5]))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
