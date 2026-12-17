"""Operator checks on clean_solver's real StaticTwoLevelAMRGrid.

This is the bridge test: it feeds the upstream leaf grid (not a stand-in) into
lpbf_ops.from_leaf and re-runs the conservation / symmetry / projection checks
that already pass on a synthetic composite mesh.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import clean_solver as cs                                   # noqa: E402
from lpbf_ops import (build_uniform, divergence, from_leaf,  # noqa: E402
                      gradient, laplacian, project)


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    ok = True
    base = cs.CartesianGrid(400e-6, 200e-6, 200e-6, 20, 10, 10)   # 20 um background
    patch = ((7, 13), (3, 7), (3, 7))
    leaf = cs.StaticTwoLevelAMRGrid(base, patch=patch)
    mesh = from_leaf(leaf)

    ok &= report("cell count matches the leaf grid", mesh.n_cells == leaf.n_cells,
                 f"{leaf.n_cells} cells ({int((leaf.stride == 1).sum())} fine)")
    vol = float((mesh.volume).sum())
    ok &= report("total volume preserved", abs(vol - base.lx * base.ly * base.lz) / vol < 1e-14,
                 f"rel err = {abs(vol - base.lx*base.ly*base.lz)/vol:.2e}")

    rng = np.random.default_rng(7)
    u = rng.standard_normal(mesh.n_faces) * 0.3
    d = divergence(mesh, u)
    resid = abs(float((d * mesh.volume).sum())) / abs(float((u * mesh.area).sum()))
    ok &= report("divergence conservation (real AMR)", resid < 1e-14, f"rel = {resid:.2e}")

    A = laplacian(mesh)
    asym = abs(float(np.abs(A - A.T).max()))
    const = float(np.abs(A @ np.ones(mesh.n_cells)).max())
    ok &= report("laplacian symmetric (real AMR)", asym == 0.0, f"max|A-A^T| = {asym:.1e}")
    ok &= report("laplacian nullspace (real AMR)", const < 1e-12, f"max|A*1| = {const:.2e}")

    u_new, p, info = project(mesh, u, dt=1e-7, rtol=1e-12)
    scale = float(np.abs(u).max()) / float(mesh.dist.min())
    ok &= report("projection divergence-free (real AMR)",
                 info["div_linf"] / scale < 1e-10,
                 f"div_linf/scale = {info['div_linf']/scale:.2e} (pcg {info['pcg_iterations']})")

    # coarse-fine faces carry a tangential centre offset: quantify the modelling
    # error of the two-point conductance at those faces
    cf = leaf.stride[mesh.left] != leaf.stride[mesh.right]
    if np.any(cf):
        dc = mesh.center[mesh.right[cf]] - mesh.center[mesh.left[cf]]
        nhat = mesh.normal[cf]
        normal_dist = np.abs((dc * nhat).sum(axis=1))
        tangential = np.linalg.norm(dc - (dc * nhat).sum(axis=1)[:, None] * nhat, axis=1)
        ok &= report("coarse-fine faces found", int(cf.sum()) > 0,
                     f"{int(cf.sum())} faces, normal {normal_dist.mean()*1e6:.2f} um, "
                     f"max tangential offset {tangential.max()*1e6:.2f} um")
        ok &= report("two-point weight uses |cR-cL|",
                     np.allclose(mesh.dist[cf], np.hypot(normal_dist, tangential), rtol=0, atol=1e-18),
                     f"dist/|dc| max dev = {np.abs(mesh.dist[cf]/np.linalg.norm(dc,axis=1)-1).max():.1e}")
    else:
        ok &= report("coarse-fine faces found", False, "none detected")

    # uniform backend must still agree with build_uniform on a no-refinement leaf
    flat_leaf = cs.StaticTwoLevelAMRGrid(base)
    flat_mesh = from_leaf(flat_leaf)
    uni = build_uniform(base.nx, base.ny, base.nz, base.dx, base.dy, base.dz)
    pv = rng.standard_normal(uni.n_cells)
    d1 = float(np.abs(laplacian(uni) @ pv - laplacian(flat_mesh) @ pv).max())
    ok &= report("no-patch AMR == uniform laplacian", d1 < 1e-12, f"max|dA p| = {d1:.1e}")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
