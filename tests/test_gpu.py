"""GPU pressure solve must reproduce the CPU answer; skipped without CUDA."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops import build_uniform                       # noqa: E402
from lpbf_ops.mg import face_conductance                 # noqa: E402
from lpbf_ops.operators import laplacian, pcg            # noqa: E402
from lpbf_ops.viscous import uniform_geometry            # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def main():
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:                       # pragma: no cover
        print("SKIP gpu tests: %s" % type(exc).__name__)
        return 0

    ok = True
    mesh = build_uniform(24, 12, 12, 5e-6, 5e-6, 5e-6)
    geom = uniform_geometry(mesh)
    dims = (geom["nx"], geom["ny"], geom["nz"])
    weight = np.ones(mesh.n_faces)
    cond = face_conductance(mesh, weight, geom)
    matrix = laplacian(mesh, weight)
    rng = np.random.default_rng(4)
    b = rng.standard_normal(mesh.n_cells)
    b -= b.mean()

    from lpbf_ops.mg_gpu import GpuMG, GpuPressureSolver, pcg_gpu
    x_cpu, it_cpu, r_cpu = pcg(matrix, b, rtol=1e-12, maxiter=4000)
    mg = GpuMG(cond, dims)
    x_gpu, it_gpu, r_gpu = pcg_gpu(cond, dims, b, rtol=1e-12, maxiter=4000, precond=mg)
    cp.cuda.Stream.null.synchronize()

    ok &= report("GPU solve reaches tolerance", r_gpu <= 1e-12,
                 "residual %.1e in %d iterations" % (r_gpu, it_gpu))
    demean = lambda v: v - v.mean()
    rel = float(np.abs(demean(x_gpu) - demean(x_cpu)).max()) / float(np.abs(demean(x_cpu)).max())
    ok &= report("GPU == CPU solution (gauge removed)", rel < 1e-9,
                 "relative diff = %.1e" % rel)

    solver = GpuPressureSolver(mesh, geom)
    p1, i1, _ = solver.solve(b, weight, rtol=1e-11)
    p2, i2, _ = solver.solve(b, weight, rtol=1e-11)
    ok &= report("hierarchy is cached between solves", solver.rebuilds == 1,
                 "%d rebuild(s) for 2 solves" % solver.rebuilds)
    rel2 = float(np.abs(demean(p2) - demean(p1)).max()) / float(np.abs(demean(p1)).max())
    ok &= report("repeated solve is stable", rel2 < 1e-10, "relative change = %.1e" % rel2)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
