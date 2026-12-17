"""Acceptance tests for lpbf_ops.diag.pool_diag.

WHY THIS FILE EXISTS
  pool_diag had a real bug (it reported D_um = 0.0 on every production run
  because np.where(liq.any(axis=2))[0] returns x indices, then those were
  filtered by nzf) and NO test covered it, which is how it survived 80 rounds
  of acceptance reporting.  The first test below is the regression: the pool
  sits far enough along x that the old code kept nothing.

CONVENTIONS UNDER TEST (see the module docstring of diag.py)
  D_um      melted z extent
  D_top_um  depth from the top of the metal grid (= metrics.pool_envelope_um)
  W_um      full width, 2*max|y|      (= metrics.pool_envelope_um)
  W_half_um max|y|                    (W_um == 2*W_half_um)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.diag import pool_diag          # noqa: E402
from lpbf_ops.metrics import pool_envelope_um  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(42) + detail)
    return ok


def build(nx=200, ny=20, nz=20, ngas=8, x0=30, x1=40, y1=10, z0=5, z1=19):
    """A pool block with a known geometry, sitting away from the origin in x.

    x0..x1 is where the melt lives along x.  The default x0 = 30 is the point
    of the regression test: the old code filtered x indices by nzf = 28 and
    therefore kept nothing for any x0 >= 28.
    """
    nzf = nz + ngas
    T3 = np.full((nx, ny, nzf), 300.0)
    phi3 = np.zeros((nx, ny, nzf))
    phi3[:, :, :nz] = 1.0                    # metal below, gas above
    T3[x0:x1 + 1, :y1 + 1, z0:z1 + 1] = 2000.0
    return T3, phi3, nz, nzf, (x0, x1, y1, z0, z1)


def main():
    ok = True
    d = 5e-6
    T3, phi3, nz, nzf, (x0, x1, y1, z0, z1) = build()
    z_top = (nz - 0.5)*d
    r = pool_diag(T3, phi3, d, dy=d, z_top=z_top)

    zc = (np.arange(nzf) + 0.5)*d
    D_expect = (zc[z1] - zc[z0])*1e6
    W_half_expect = (y1 + 0.5)*d*1e6

    # 1. THE REGRESSION: the old code returned 0.0 here
    ok &= report("D_um nonzero for pool at x>=nzf", r["D_um"] > 0.0,
                 f"D = {r['D_um']:.1f} um (old code gave 0.0)")
    ok &= report("D_um = melted z extent", abs(r["D_um"] - D_expect) < 1e-6,
                 f"{r['D_um']:.1f} vs expected {D_expect:.1f} um")
    ok &= report("D_top_um = from metal grid top", abs(r["D_top_um"] - D_expect) < 1e-6,
                 f"{r['D_top_um']:.1f} vs expected {D_expect:.1f} um")

    # 2. W: full width is twice the half width, and both match max|y|
    ok &= report("W_um = 2 * W_half_um", abs(r["W_um"] - 2*r["W_half_um"]) < 1e-9,
                 f"W = {r['W_um']:.1f}, half = {r['W_half_um']:.1f} um")
    ok &= report("W_half_um = max|y| of melted", abs(r["W_half_um"] - W_half_expect) < 1e-6,
                 f"{r['W_half_um']:.1f} vs expected {W_half_expect:.1f} um")

    # 3. cross-check against metrics.pool_envelope_um on the same field
    nx, ny, nzf = phi3.shape
    dx = dy = dz = d
    x = (np.arange(nx) + .5)*dx
    y = (np.arange(ny) + .5)*dy
    z = (np.arange(nz) + .5)*dz
    C = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    T_metal = T3[:, :, :nz].reshape(-1)
    e = pool_envelope_um(T_metal, C, 1878.15, y_symmetry=True)
    ok &= report("W agrees with pool_envelope_um",
                 abs(r["W_um"] - e["W_um"]) < 0.01*e["W_um"],
                 f"diag {r['W_um']:.1f} vs envelope {e['W_um']:.1f} um")
    ok &= report("D_top agrees with pool_envelope_um",
                 abs(r["D_top_um"] - e["D_um"]) < 0.01*e["D_um"],
                 f"diag {r['D_top_um']:.1f} vs envelope {e['D_um']:.1f} um")

    # 4. empty pool -> every field zero, including the new ones
    T0 = np.full_like(T3, 300.0)
    r0 = pool_diag(T0, phi3, d, dy=d, z_top=z_top)
    ok &= report("empty pool returns zeros",
                 all(v == 0.0 for v in r0.values()),
                 str(sorted(r0.keys())))

    # 5. dy != dz must scale W, not D
    T3b, phi3b, nzb, nzfb, (x0b, x1b, y1b, z0b, z1b) = build()
    rb = pool_diag(T3b, phi3b, d, dy=2.0*d, z_top=(nzb - 0.5)*d)
    ok &= report("W scales with dy", abs(rb["W_um"] - 2*r["W_um"]) < 1e-6,
                 f"dy=2dz -> W = {rb['W_um']:.1f} vs {r['W_um']:.1f} um")
    ok &= report("D does not scale with dy", abs(rb["D_um"] - r["D_um"]) < 1e-6,
                 f"D = {rb['D_um']:.1f} um")

    # 6. dipping surface: D_um (melted extent) and D_top_um must diverge
    T3c, phi3c, nzc, nzfc, (x0c, x1c, y1c, z0c, z1c) = build(z1=15)  # melt stops 4 cells below the top
    rc = pool_diag(T3c, phi3c, d, dy=d, z_top=(nzc - 0.5)*d)
    ok &= report("dipping surface separates the two D",
                 rc["D_top_um"] > rc["D_um"] + 10.0,
                 f"D_top = {rc['D_top_um']:.1f} vs D = {rc['D_um']:.1f} um")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
