"""A5-prep: the geometric multigrid preconditioner must be correct.

MG is only a preconditioner here, so the outer CG still enforces the true
residual; what this file checks is that the answer does not change and that the
iteration count really drops.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops import build_uniform                            # noqa: E402
from lpbf_ops.mg import (StructuredMG, apply_operator,        # noqa: E402
                         face_conductance)
from lpbf_ops.operators import laplacian, pcg                 # noqa: E402
from lpbf_ops.viscous import uniform_geometry                 # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def main():
    ok = True
    mesh = build_uniform(24, 12, 12, 5e-6, 5e-6, 5e-6)
    geom = uniform_geometry(mesh)
    dims = (geom["nx"], geom["ny"], geom["nz"])
    weight = np.ones(mesh.n_faces)
    matrix = laplacian(mesh, weight)
    cond = face_conductance(mesh, weight, geom)

    rng = np.random.default_rng(8)
    b = rng.standard_normal(mesh.n_cells)
    b -= b.mean()

    # matrix-free operator agrees with the assembled matrix
    p = rng.standard_normal(dims)
    mf = apply_operator(p, cond)[0].ravel()
    ref = matrix @ p.ravel()
    rel_mf = float(np.abs(mf - ref).max()) / float(np.abs(ref).max())
    ok &= report("matrix-free == sparse operator", rel_mf < 1e-14,
                 "relative diff = %.1e" % rel_mf)

    x0, it0, r0 = pcg(matrix, b, rtol=1e-12, maxiter=4000)
    mg = StructuredMG(cond, dims)
    x1, it1, r1 = pcg(matrix, b, rtol=1e-12, maxiter=4000, precond=mg)
    ok &= report("MG-PCG reaches the same tolerance", r1 <= 1e-12,
                 "residual %.1e in %d iterations" % (r1, it1))

    demean = lambda v: v - v.mean()
    rel = float(np.abs(demean(x1) - demean(x0)).max()) / float(np.abs(demean(x0)).max())
    ok &= report("MG solution == Jacobi solution (gauge removed)", rel < 1e-9,
                 "relative diff = %.1e" % rel)

    ok &= report("MG needs far fewer iterations", it1 < it0 / 2,
                 "%d vs %d (%.1fx)" % (it1, it0, it0 / max(it1, 1)))

    # one V-cycle must reduce the residual on its own
    noise = rng.standard_normal(dims)
    r = b.reshape(dims)
    before = float(np.linalg.norm(r))
    z = mg(r.ravel()).reshape(dims)
    after = float(np.linalg.norm(r - apply_operator(z, cond)[0]))
    ok &= report("a single V-cycle reduces the residual", after < before,
                 "%.3e -> %.3e (factor %.2f)" % (before, after, before / max(after, 1e-300)))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
