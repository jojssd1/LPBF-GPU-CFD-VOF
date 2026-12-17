"""GPU viscous predictor must reproduce the CPU one; skipped without CUDA."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops import build_uniform                          # noqa: E402
from lpbf_ops.viscous import mac_viscous_matrix, uniform_geometry, viscous_predict  # noqa: E402
from lpbf_ops.viscous_gpu import component_operator, viscous_predict_gpu  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def main():
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:                    # pragma: no cover
        print("SKIP gpu viscous tests: %s" % type(exc).__name__)
        return 0

    ok = True
    mesh = build_uniform(20, 10, 8, 5e-6, 5e-6, 5e-6)
    geom = uniform_geometry(mesh)
    dims = (geom["nx"], geom["ny"], geom["nz"])
    rho, mu, dt = 4400.0, 4.03e-3, 1.0e-6

    # 1. diagonal must match the assembled matrix, including walls and drag
    drag = 1.0e6 * np.ones(mesh.n_faces)
    for axis in range(3):
        dims_c = tuple(d - (1 if k == axis else 0) for k, d in enumerate(dims))
        drag_c = np.full(dims_c, 1.0e6)
        cond, diag = component_operator(mesh, axis, geom, rho, mu, dt, drag=drag_c)
        A, _, _ = mac_viscous_matrix(mesh, axis, rho, mu, dt, geom, drag=drag_c)
        err = float(np.abs(diag.ravel() - A.diagonal()).max()) / float(np.abs(A.diagonal()).max())
        ok &= report("diagonal matches mac_viscous_matrix [%d]" % axis, err < 1e-14,
                     "relative diff = %.1e" % err)

    # 2. a full step must agree with the CPU predictor
    rng = np.random.default_rng(6)
    shapes = ((dims[0] + 1, dims[1], dims[2]), (dims[0], dims[1] + 1, dims[2]),
              (dims[0], dims[1], dims[2] + 1))
    vel = []
    for a in range(3):
        arr = rng.standard_normal(shapes[a])
        walls = [slice(None)] * 3
        walls[a] = [0, -1]
        arr[tuple(walls)] = 0.0
        vel.append(arr)
    tau = (rng.standard_normal((dims[0] - 1, dims[1])) * 1e3,
           rng.standard_normal((dims[0], dims[1] - 1)) * 1e3)
    beta = 0.5e8 * np.ones(mesh.n_faces)

    cpu, i_cpu = viscous_predict(mesh, vel, dt, rho, mu, top_shear=tau, drag_face=beta)
    gpu, i_gpu = viscous_predict_gpu(mesh, vel, dt, rho, mu, top_shear=tau, drag_face=beta)
    cp.cuda.Stream.null.synchronize()
    worst = max(float(np.abs(a - b).max()) for a, b in zip(cpu, gpu))
    scale = max(float(np.abs(a).max()) for a in cpu)
    ok &= report("GPU step == CPU step", worst / scale < 1e-10,
                 "relative diff = %.1e" % (worst / scale))
    ok &= report("GPU solve converged", max(i_gpu["relative_residual"]) < 1e-10,
                 "iterations %s, residual %.1e"
                 % (i_gpu["iterations"], max(i_gpu["relative_residual"])))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
