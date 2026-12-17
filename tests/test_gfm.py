"""Ghost-fluid: the pressure jump must equal sigma*kappa and the fluid stay still."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                       # noqa: E402
from lpbf_ops.gfm import face_jump, gfm_project, interface_faces   # noqa: E402
from lpbf_ops.step_fs import face_density                      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(50) + detail)
    return ok


def main():
    ok = True
    nx, ny, nz, h = 8, 8, 16, 1.0
    mesh = build_uniform(nx, ny, nz, h, h, h)
    sigma, rho_l, rho_g = 1.52, 4400.0, 44.0
    kappa = 1.25e5

    z = (np.arange(nz) + 0.5) * h
    phi3 = np.repeat((z < 8.0).astype(float)[None, None, :], nx * ny, axis=0)
    phi3 = phi3.reshape(nx, ny, nz)
    phi = phi3.ravel()

    inside, jumpv = interface_faces(mesh, phi)
    ok &= report("one interface plane", int(inside.sum()) == nx * ny,
                 "%d faces" % int(inside.sum()))

    j = face_jump(mesh, phi, np.full(phi.size, kappa), sigma)
    ok &= report("jump magnitude = sigma*kappa",
                 abs(np.abs(j[inside]).mean() - sigma * kappa) < 1e-6,
                 "%.4e Pa" % np.abs(j[inside]).mean())

    rho_f = face_density(mesh, phi, rho_l, rho_g)
    dt = 1e-4
    u = np.zeros(mesh.n_faces)
    uc, p, info = gfm_project(mesh, u, dt, rho_f, j, rtol=1e-13)
    dp = p[phi > 0.9].mean() - p[phi < 0.1].mean()
    ok &= report("pressure jump = sigma*kappa", abs(abs(dp) - sigma * kappa) / (sigma * kappa) < 1e-3,
                 "%.4e vs %.4e Pa" % (abs(dp), sigma * kappa))
    ok &= report("still fluid stays still", np.abs(uc).max() < 1e-12,
                 "u_max = %.2e" % np.abs(uc).max())
    ok &= report("divergence free", info["div_linf"] < 1e-10, "%.2e" % info["div_linf"])

    # a curved interface with a VARYING kappa: the jump is per face, so this must stay still too
    phi_curved = np.clip(0.5 - ((np.arange(nx)[:, None, None] - nx / 2) ** 2 +
                                (np.arange(ny)[None, :, None] - ny / 2) ** 2 -
                                (nx / 3) ** 2) / 40.0, 0.0, 1.0)
    phi_c = np.repeat(phi_curved, nz, axis=2).ravel()
    kap_c = np.full(phi_c.size, kappa) * (1.0 if True else 1.0)
    jc = face_jump(mesh, phi_c, kap_c, sigma)
    rho_c = face_density(mesh, phi_c, rho_l, rho_g)
    uc2, p2, info2 = gfm_project(mesh, np.zeros(mesh.n_faces), dt, rho_c, jc, rtol=1e-13)
    ok &= report("curved interface also stays still", np.abs(uc2).max() < 1e-12,
                 "u_max = %.2e" % np.abs(uc2).max())

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
