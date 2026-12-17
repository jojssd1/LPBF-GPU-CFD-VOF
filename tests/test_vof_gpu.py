"""GPU VOF transport: parity with the CPU operator and the speedup."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.vof import advect_vof, vof_volume                     # noqa: E402
from lpbf_ops.vof_gpu import advect_vof_gpu, available              # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(50) + detail)
    return ok


def fields(nx=60, ny=8, nz=40, seed=0):
    rng = np.random.default_rng(seed)
    f = np.zeros((nx, ny, nz))
    f[:, :, : nz // 2] = 1.0
    f += 0.01 * rng.standard_normal(f.shape)
    f = np.clip(f, 0.0, 1.0)
    u = 0.5 * rng.standard_normal((nx + 1, ny, nz))
    v = 0.5 * rng.standard_normal((nx, ny + 1, nz))
    w = 0.5 * rng.standard_normal((nx, ny, nz + 1))
    u[0] = u[-1] = 0.0
    v[:, 0] = v[:, -1] = 0.0
    w[:, :, 0] = w[:, :, -1] = 0.0
    return f, u, v, w


def main():
    ok = True
    if not available():
        print("SKIP cupy/GPU not available")
        return 0

    f, u, v, w = fields()
    h, dt = 5e-6, 0.1e-6

    a = advect_vof(f, u, v, w, dt, h, h, h, compression=0.5)
    b = advect_vof_gpu(f, u, v, w, dt, h, h, h, compression=0.5)
    ok &= report("parity with the CPU operator", np.abs(a - b).max() < 1e-12,
                 "max |d| = %.2e" % np.abs(a - b).max())

    ok &= report("bounded on the GPU path", b.min() >= 0.0 and b.max() <= 1.0,
                 "%.3f .. %.3f" % (b.min(), b.max()))

    # conservation needs a solenoidal field: build one from a discrete stream
    # function (a random velocity field compresses by construction).
    nx, ny, nz = 40, 8, 24
    nn = np.arange(nx + 1)[:, None] * np.arange(ny + 1)[None, :] * 0.0 + np.sin(
        np.arange(nx + 1)[:, None] / nx * np.pi) * np.sin(np.arange(ny + 1)[None, :] / ny * np.pi) * 0.5
    uf = np.zeros((nx + 1, ny, nz)); vf = np.zeros((nx, ny + 1, nz))
    uf[:, :, :] = (nn[:, 1:] - nn[:, :-1])[:, :, None]
    vf[:, :, :] = (-(nn[1:, :] - nn[:-1, :]))[:, :, None]
    fs = np.zeros((nx, ny, nz)); fs[:, :, : nz // 2] = 1.0
    w0 = vof_volume(fs, h, h, h)
    gs = advect_vof_gpu(fs, uf, vf, np.zeros((nx, ny, nz + 1)), dt, h, h, h, compression=0.0)
    w1 = vof_volume(gs, h, h, h)
    ok &= report("volume conserved on the GPU path", abs(w1 - w0) / w0 < 1e-12,
                 "rel %.2e" % (abs(w1 - w0) / w0))

    # no compression must match too
    a0 = advect_vof(f, u, v, w, dt, h, h, h, compression=0.0)
    b0 = advect_vof_gpu(f, u, v, w, dt, h, h, h, compression=0.0)
    ok &= report("parity without compression", np.abs(a0 - b0).max() < 1e-12,
                 "max |d| = %.2e" % np.abs(a0 - b0).max())

    # speed on the production grid: the launch overhead dominates a small box,
    # so the comparison has to use the size the solver actually runs.
    big = fields(nx=120, ny=20, nz=88, seed=1)
    fb, ub, vb, wb = big
    advect_vof_gpu(fb, ub, vb, wb, dt, h, h, h, 0.5)
    t0 = time.perf_counter()
    for _ in range(10):
        advect_vof_gpu(fb, ub, vb, wb, dt, h, h, h, 0.5)
    t_gpu = (time.perf_counter() - t0) / 10
    t0 = time.perf_counter()
    for _ in range(2):
        advect_vof(fb, ub, vb, wb, dt, h, h, h, 0.5)
    t_cpu = (time.perf_counter() - t0) / 2
    ok &= report("GPU is faster than the CPU", t_cpu / t_gpu > 2.0,
                 "%.1f ms vs %.1f ms (%.1fx)" % (t_cpu * 1e3, t_gpu * 1e3, t_cpu / t_gpu))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
