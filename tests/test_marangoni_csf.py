"""Tangential Marangoni force: direction, projection and integrated stress."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                                   # noqa: E402
from lpbf_ops.step import FlowParameters, marangoni_csf_faces              # noqa: E402
from lpbf_ops.viscous import uniform_geometry                              # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def setup(nx=16, ny=4, nz=12, h=1.0):
    mesh = build_uniform(nx, ny, nz, h, h, h)
    geom = uniform_geometry(mesh)
    z = (np.arange(nz) + 0.5) * h
    H = nz * h * 0.6
    phi = np.clip(np.where(z[None, None, :] < H, 1.0, 0.5 - (z[None, None, :] - H) / h), 0.0, 1.0)
    phi = np.broadcast_to(phi, (nx, ny, nz)).copy()
    return mesh, geom, phi, z, H


def main():
    ok = True
    nx, ny, nz, h = 16, 4, 12, 1.0
    mesh, geom, phi, z, H = setup(nx, ny, nz, h)
    dgdT = -2.6e-4
    params = FlowParameters(rho=4400.0, mu=4.03e-3, dgamma_dT=dgdT, mushy_C=0.0)

    # 1. temperature gradient purely across the interface -> no shear
    x = (np.arange(nx) + 0.5) * h
    T_cross = np.broadcast_to((300.0 + 50.0 * (np.arange(nz)[None, None, :] - 3.0))[..., :],
                              (nx, ny, nz)).copy()
    f_cross = marangoni_csf_faces(mesh, T_cross, phi.ravel(), params, geom)
    mag = max(np.abs(a).max() for a in f_cross)
    ok &= report("grad(T) parallel to n gives no shear", mag < 1e-6,
                 "max |f| = %.3e" % mag)

    # 2. temperature gradient along x -> force along x only
    T_along = np.broadcast_to((300.0 + 1.0e6 * x)[:, None, None], (nx, ny, nz)).copy()
    f = marangoni_csf_faces(mesh, T_along, phi.ravel(), params, geom)
    fy, fz = np.abs(f[1]).max(), np.abs(f[2]).max()
    fx = np.abs(f[0]).max()
    ok &= report("grad(T) along x gives an x force only", fy < 1e-12 and fz < 1e-12 and fx > 0,
                 "|fx| %.3e, |fy| %.1e, |fz| %.1e" % (fx, fy, fz))

    # 3. sign: dgamma/dT < 0 means the force points to the cold side (against grad T)
    i = int(np.argmax(np.abs(f[0])))
    ijk = np.unravel_index(i, f[0].shape)
    ok &= report("force points against grad(T)", f[0][ijk] < 0, "fx = %.3e" % f[0][ijk])

    # 4. the column integral of the force must equal the surface stress tau = dgamma/dT * G
    G = 1.0e6
    tau = abs(dgdT) * G
    kz = int(H / h)
    # integrate f_x over z for one column, using the MAC spacing
    col = f[0][8, 1, :] * h
    # magnitude is the surface stress; the sign (against grad T) is checked above
    ok &= report("column integral = surface stress", abs(abs(col.sum()) - tau) / tau < 0.05,
                 "|%.3f| vs %.3f Pa" % (abs(col.sum()), tau))

    # 5. no temperature gradient -> no force
    T0 = np.full(phi.size, 300.0)
    f0 = marangoni_csf_faces(mesh, T0, phi.ravel(), params, geom)
    ok &= report("uniform T gives no force",
                 max(np.abs(a).max() for a in f0) < 1e-12,
                 "max |f| = %.1e" % max(np.abs(a).max() for a in f0))

    # 6. dgamma_dT = 0 switches the force off
    p0 = FlowParameters(rho=4400.0, mu=4.03e-3, dgamma_dT=0.0, mushy_C=0.0)
    f1 = marangoni_csf_faces(mesh, T_along, phi.ravel(), p0, geom)
    ok &= report("dgamma_dT = 0 gives no force", max(np.abs(a).max() for a in f1) == 0.0,
                 "max |f| = %.1e" % max(np.abs(a).max() for a in f1))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
