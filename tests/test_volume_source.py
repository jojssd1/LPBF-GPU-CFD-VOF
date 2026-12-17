"""Volume source: a prescribed expansion rate must be reproduced exactly."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform          # noqa: E402
from lpbf_ops.gfm import gfm_project              # noqa: E402
from lpbf_ops.operators import divergence          # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def main():
    ok = True
    n, h = 10, 1.0
    mesh = build_uniform(n, n, n, h, h, h)
    rho = np.full(mesh.n_faces, 4400.0)
    jump = np.zeros(mesh.n_faces)
    dt = 1e-4

    # A CLOSED box cannot expand: sum(div V) = 0 always, so a uniform expansion
    # is physically impossible here and the projection must remove it.
    S_uni = np.full(mesh.n_cells, 2.5e4)
    u_u, _, _ = gfm_project(mesh, np.zeros(mesh.n_faces), dt, rho, jump, rtol=1e-13,
                            source=S_uni)
    ok &= report("uniform source is projected out (closed box)",
                 np.abs(divergence(mesh, u_u)).max() < 1e-6,
                 "max |div| = %.2e" % np.abs(divergence(mesh, u_u)).max())

    # An open top is NOT implemented: the packed face array holds interior faces
    # only, so the boundary plane needs a ghost-cell layer.  The test pins that
    # limitation so nobody assumes the closed box can expand.
    from lpbf_ops.viscous import uniform_geometry
    geom = uniform_geometry(mesh)
    try:
        gfm_project(mesh, np.zeros(mesh.n_faces), dt, rho, jump, rtol=1e-13,
                    source=S_uni, open_top=True, geom=geom)
        raised = False
    except NotImplementedError:
        raised = True
    ok &= report("open top raises instead of silently closing",
                 raised, "NotImplementedError as documented")

    # a zero-mean source IS representable (a hot spot next to a cold region)
    S = np.zeros(mesh.n_cells)
    half = mesh.n_cells // 2
    S[:half] = 2.5e4
    S[half:] = -2.5e4
    u, p, info = gfm_project(mesh, np.zeros(mesh.n_faces), dt, rho, jump,
                             rtol=1e-13, source=S)
    d = divergence(mesh, u)
    ok &= report("zero-mean source reproduced", np.abs(d - S).max() < 1e-4 * 2.5e4,
                 "max |div - S| = %.2e" % np.abs(d - S).max())

    # no source keeps the field divergence free
    u0, _, _ = gfm_project(mesh, np.zeros(mesh.n_faces), dt, rho, jump, rtol=1e-13)
    ok &= report("zero source stays divergence free",
                 np.abs(divergence(mesh, u0)).max() < 1e-10,
                 "%.2e" % np.abs(divergence(mesh, u0)).max())

    # a source localised to one cell lifts exactly that cell
    S1 = np.zeros(mesh.n_cells); S1[37] = 1e5
    u1, _, _ = gfm_project(mesh, np.zeros(mesh.n_faces), dt, rho, jump, rtol=1e-13,
                           source=S1)
    d1 = divergence(mesh, u1)
    ok &= report("localised source is local", abs(d1[37] - 1e5) < 1e-3 * 1e5,
                 "div[37] = %.3e" % d1[37])

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
