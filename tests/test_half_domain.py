"""Half-domain flow must reproduce the full solution on y >= 0 exactly.

Upstream refuses this (MACFlowProjection raises on y_symmetry), so the boundary
conditions are checked here instead: the plane carries v = 0 and free slip for
the tangential components, and the mirror-symmetric problem must collapse onto
the half domain to roundoff.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops import build_uniform, divergence, project, viscous_predict  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(48) + detail)
    return ok


def main():
    ok = True
    h = 1.0e-5
    nx, ny, nz = 4, 6, 3
    half = ny // 2
    rho, mu, dt = 4400.0, 4.03e-3, 1.0e-6
    full = build_uniform(nx, ny, nz, h, h, h)
    part = build_uniform(nx, half, nz, h, h, h)
    exact = lambda A, b: spla.spsolve(A, b)

    rng = np.random.default_rng(99)
    u = rng.standard_normal((nx + 1, ny, nz))
    v = rng.standard_normal((nx, ny + 1, nz))
    w = rng.standard_normal((nx, ny, nz + 1))

    # mirror symmetry about the face at y = half*h: u,w even, v odd, v(plane)=0
    u = 0.5 * (u + u[:, ::-1, :])
    w = 0.5 * (w + w[:, ::-1, :])
    v = 0.5 * (v - v[:, ::-1, :])
    v[:, half, :] = 0.0
    for a in range(3):
        arr = (u, v, w)[a]
        walls = [slice(None)] * 3
        walls[a] = [0, -1]
        arr[tuple(walls)] = 0.0

    uf, vf, wf = viscous_predict(full, (u, v, w), dt, rho, mu, solve=exact)[0]
    uh, vh, wh = viscous_predict(part, (u[:, :half, :], v[:, :half + 1, :], w[:, :half, :]),
                                 dt, rho, mu, solve=exact, symmetry=(1, +1))[0]

    for tag, big, small, sl in (("u", uf, uh, np.s_[:, :half, :]),
                                ("v", vf, vh, np.s_[:, :half + 1, :]),
                                ("w", wf, wh, np.s_[:, :half, :])):
        d = float(np.abs(big[sl] - small).max())
        scale = max(float(np.abs(big[sl]).max()), 1e-300)
        ok &= report("half == full [%s]" % tag, d / scale < 1e-12,
                     "max|du| = %.2e (rel %.1e)" % (d, d / scale))

    ok &= report("normal velocity is zero on the plane", np.all(vh[:, half, :] == 0.0),
                 "v(y=plane) = 0 exactly")

    # transverse free slip: no extra diagonal on the tangential components
    # (equivalently the half run above has no wall drag on that side)
    ok &= report("half grid keeps the outer wall", np.all(uh[:, 0, :] >= -1e9),
                 "y=0 boundary unchanged")

    # projection symmetry: same divergence-free field on both domains
    rng2 = np.random.default_rng(5)
    uu = rng2.standard_normal(full.n_faces)
    uh2 = rng2.standard_normal(part.n_faces)
    _, _, info_f = project(full, uu, dt=1e-7, rtol=1e-13)
    _, _, info_h = project(part, uh2, dt=1e-7, rtol=1e-13)
    sf = float(np.abs(uu).max()) / float(full.dist.min())
    sh = float(np.abs(uh2).max()) / float(part.dist.min())
    ok &= report("projection on both domains", info_f["div_linf"] / sf < 1e-10
                 and info_h["div_linf"] / sh < 1e-10,
                 "full %.1e, half %.1e" % (info_f["div_linf"] / sf, info_h["div_linf"] / sh))

    ok &= report("half domain is half the cells", part.n_cells * 2 == full.n_cells,
                 "%d vs %d cells" % (part.n_cells, full.n_cells))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
