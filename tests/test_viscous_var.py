"""Variable rho/mu: uniform arrays must reproduce the scalar operator exactly."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                                # noqa: E402
from lpbf_ops.viscous import (mac_viscous_matrix, uniform_geometry,     # noqa: E402
                              viscous_predict)


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def main():
    ok = True
    nx, ny, nz, h = 8, 6, 5, 1.0
    mesh = build_uniform(nx, ny, nz, h, h, h)
    geom = uniform_geometry(mesh)
    rho, mu, dt = 4400.0, 4.03e-3, 1e-5

    for axis in range(3):
        M0, lat0, _ = mac_viscous_matrix(mesh, axis, rho, mu, dt, geom)
        M1, lat1, _ = mac_viscous_matrix(mesh, axis, np.full((nx, ny, nz), rho),
                                         np.full((nx, ny, nz), mu), dt, geom)
        d = abs(M0 - M1).max()
        ok &= report("uniform array == scalar, axis %d" % axis, d < 1e-12 * abs(M0).max(),
                     "max |dM| = %.2e" % d)

    # a liquid/gas split: exchange across the interface must be weaker
    phi = np.zeros((nx, ny, nz))
    phi[:, :, : nz // 2] = 1.0
    mu2 = 4.03e-3 * phi + 1.8e-5 * (1.0 - phi)
    rho2 = 4400.0 * phi + 44.0 * (1.0 - phi)
    M_uniform, _, _ = mac_viscous_matrix(mesh, 2, rho, mu, dt, geom)
    M_split, _, _ = mac_viscous_matrix(mesh, 2, rho2, mu2, dt, geom)
    ok &= report("split has weaker interface coupling",
                 M_split[nz // 2 - 1, nz // 2] > M_uniform[nz // 2 - 1, nz // 2] * 0.5,
                 "off-diag %.3e vs %.3e" % (M_split[nz // 2 - 1, nz // 2],
                                            M_uniform[nz // 2 - 1, nz // 2]))

    # viscous_predict must accept the arrays and damp, not amplify
    comp = [np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1))]
    comp[0][:] = 1.0
    comp[0][0] = 0.0
    comp[0][-1] = 0.0
    pred, info = viscous_predict(mesh, tuple(comp), dt, rho2, mu2, rtol=1e-12)
    ok &= report("array coefficients decay the velocity", np.abs(pred[0]).max() <= 1.0 + 1e-12,
                 "|u|max = %.6f" % np.abs(pred[0]).max())

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
