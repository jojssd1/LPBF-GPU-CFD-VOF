"""Free-surface step: face density and the variable-density projection."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                              # noqa: E402
from lpbf_ops.operators import divergence                              # noqa: E402
from lpbf_ops.step_fs import face_density, variable_density_project    # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(48) + detail)
    return ok


def main():
    ok = True
    n, h = 12, 1.0
    mesh = build_uniform(n, n, n, h, h, h)
    x = (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    phi = (Z < n * h / 2).astype(float).ravel()

    rho_l, rho_g = 4400.0, 44.0
    rf = face_density(mesh, phi, rho_l, rho_g)
    ok &= report("face density: liquid where phi=1",
                 abs(np.median(rf[rf > 2000]) - rho_l) < 1e-9, "= %.1f" % np.median(rf[rf > 2000]))
    ok &= report("face density: gas where phi=0", rf.min() >= rho_g - 1e-12,
                 "min = %.2f" % rf.min())

    rng = np.random.default_rng(1)
    u = rng.standard_normal(mesh.n_faces)
    # the projection preserves wall-normal velocity, it does not create it:
    # start from a field that is already closed at the walls.
    from lpbf_ops.step import pack_faces, unpack_faces
    from lpbf_ops.viscous import uniform_geometry
    gm = uniform_geometry(mesh)
    comps = list(unpack_faces(mesh, u, gm))
    for axis in range(3):
        comps[axis][0] = 0.0
        comps[axis][-1] = 0.0
    u = pack_faces(mesh, tuple(comps), gm)
    dt = 1e-3
    before = np.abs(divergence(mesh, u)).max()
    uc, p, info = variable_density_project(mesh, u, dt, rf, rtol=1e-13)
    after = np.abs(divergence(mesh, uc)).max()
    ok &= report("projection removes the divergence", after < 1e-6 * before,
                 "%.2e -> %.2e" % (before, after))

    # with a uniform density it must reduce to the standard projection
    u0, _, _ = variable_density_project(mesh, u, dt, np.full(mesh.n_faces, rho_l), rtol=1e-13)
    from lpbf_ops.operators import project
    u1, _, _ = project(mesh, u, dt, rtol=1e-13)
    ok &= report("constant density matches project()",
                 np.abs(u0 - u1).max() < 1e-9, "max |du| = %.2e" % np.abs(u0 - u1).max())

    # the variable-density projection must also converge, not just iterate
    ok &= report("pcg converged", info["pcg_relative_residual"] < 1e-9,
                 "relres %.2e after %d iters" % (info["pcg_relative_residual"],
                                                 info["pcg_iterations"]))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
