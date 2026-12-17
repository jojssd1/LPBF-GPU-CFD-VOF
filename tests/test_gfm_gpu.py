"""GPU variable-density projection: parity, convergence and speed."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                          # noqa: E402
from lpbf_ops.gfm import face_jump, gfm_project                    # noqa: E402
from lpbf_ops.gfm_gpu import available, gfm_project_gpu            # noqa: E402
from lpbf_ops.step_fs import face_density                          # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(50) + detail)
    return ok


def main():
    ok = True
    if not available():
        print("SKIP cupy/GPU not available")
        return 0

    nx, ny, nz = 60, 12, 40
    h, dy = 5e-6, 10e-6
    mesh = build_uniform(nx, ny, nz, h, dy, h)
    phi3 = np.zeros((nx, ny, nz)); phi3[:, :, : nz // 2] = 1.0
    phi = phi3.ravel()
    rf = face_density(mesh, phi, 4400.0, 44.0)
    rng = np.random.default_rng(0)
    u0 = 0.01 * rng.standard_normal(mesh.n_faces)
    dt = 0.2e-6

    kap = np.full(nx * ny * nz, 5.0e3)
    j = face_jump(mesh, phi, kap, 1.52)

    u1, p1, i1 = gfm_project(mesh, u0, dt, rf, j, rtol=1e-10)
    u2, p2, i2 = gfm_project_gpu(mesh, u0, dt, rf, j, rtol=1e-10)

    ok &= report("velocity parity", np.abs(u1 - u2).max() < 1e-10,
                 "max |du| = %.2e" % np.abs(u1 - u2).max())
    ok &= report("pressure parity", np.abs(p1 - p2).max() < 1e-6,
                 "max |dp| = %.2e" % np.abs(p1 - p2).max())
    rel = abs(i1["div_linf"] - i2["div_linf"]) / max(i1["div_linf"], 1e-30)
    # the divergence is a small difference of large face fluxes: two solvers
    # that both converge to rtol=1e-10 differ in its 5th digit
    ok &= report("divergence agrees", rel < 1e-3,
                 "%.4e vs %.4e (rel %.1e)" % (i1["div_linf"], i2["div_linf"], rel))
    ok &= report("GPU CG converged", i2["cg_info"] == 0, "info = %d" % i2["cg_info"])

    # speed on the production grid
    nx, ny, nz = 120, 20, 88
    mesh = build_uniform(nx, ny, nz, h, dy, h)
    phi3 = np.zeros((nx, ny, nz)); phi3[:, :, :80] = 1.0
    phi = phi3.ravel()
    rf = face_density(mesh, phi, 4400.0, 44.0)
    u0 = 0.01 * rng.standard_normal(mesh.n_faces)
    j = face_jump(mesh, phi, np.full(nx * ny * nz, 5.0e3), 1.52)
    t0 = time.perf_counter(); gfm_project(mesh, u0, dt, rf, j, rtol=1e-10); t_cpu = time.perf_counter() - t0
    t0 = time.perf_counter(); gfm_project_gpu(mesh, u0, dt, rf, j, rtol=1e-10); t_gpu = time.perf_counter() - t0
    ok &= report("GPU projection is faster", t_cpu / t_gpu > 1.5,
                 "%.0f ms vs %.0f ms (%.1fx)" % (t_cpu * 1e3, t_gpu * 1e3, t_cpu / t_gpu))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
