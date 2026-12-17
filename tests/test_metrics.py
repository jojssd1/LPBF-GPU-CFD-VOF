"""Acceptance tests for the envelope pool metric."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.metrics import pool_envelope_um  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(40) + detail)
    return ok


def grid(nx, ny, nz, dx, dy, dz):
    x = (np.arange(nx) + .5) * dx
    y = (np.arange(ny) + .5) * dy
    z = (np.arange(nz) + .5) * dz
    C = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    return C


def main():
    ok = True
    dx = dy = dz = 5e-6
    C = grid(40, 20, 20, dx, dy, dz)          # 200 x 100 x 100 um
    top = C[:, 2].max()

    # block: y in [0, 15] um (symmetry), z in [top-12 um, top]
    block = (C[:, 1] <= 15e-6 + 1e-12) & (C[:, 2] >= top - 12e-6 - 1e-12)
    T = np.where(block, 2000.0, 300.0)
    r = pool_envelope_um(T, C, 1878.15, y_symmetry=True)
    # cell centres sit at (j + 0.5) * dy, so the widest melted centre is y = 12.5 um
    ok &= report("W = 2 * half width", abs(r["W_um"] - 25.0) < 1e-9, f"W = {r['W_um']:.6f} um")
    ok &= report("D = top - lowest melted centre", abs(r["D_um"] - 10.0) < 1e-9,
                 f"D = {r['D_um']:.6f} um")

    # without symmetry the metric reports the melted y-extent, not twice the half width
    r2 = pool_envelope_um(T, C, 1878.15, y_symmetry=False)
    ok &= report("no symmetry uses the extent", abs(r2["W_um"] - 10.0) < 1e-9,
                 f"W = {r2['W_um']:.3f} um")

    # nothing melted
    r3 = pool_envelope_um(np.full(C.shape[0], 300.0), C, 1878.15)
    ok &= report("empty pool", r3["W_um"] == 0.0 and r3["D_um"] == 0.0 and r3["n_cells_ever_melted"] == 0,
                 "zeros returned")

    # deeper melt -> larger D
    T2 = T.copy()
    T2[C[:, 2] >= top - 25e-6] = 2000.0
    r4 = pool_envelope_um(T2, C, 1878.15)
    ok &= report("D tracks the melted extent", r4["D_um"] > r["D_um"] + 5.0,
                 f"D = {r4['D_um']:.2f} um vs {r['D_um']:.2f} um")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
