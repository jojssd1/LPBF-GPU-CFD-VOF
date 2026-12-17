"""The refined block must behave as a plain uniform flow domain."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import clean_solver as cs                                          # noqa: E402
from lpbf_ops import divergence, from_leaf, project               # noqa: E402
from lpbf_ops.flow_box import (boundary_cells, box_boundary_is_solid,  # noqa: E402
                               extract_flow_box)


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    ok = True
    base = cs.CartesianGrid(400e-6, 200e-6, 200e-6, 20, 10, 10)
    patch = ((7, 13), (3, 7), (3, 7))
    leaf = cs.StaticTwoLevelAMRGrid(base, patch=patch)
    box = extract_flow_box(leaf)
    s = box.summary()
    n_fine = int((leaf.stride == 1).sum())

    ok &= report("box holds every refined cell", box.n_cells == n_fine,
                 "%d cells, dims %s, spacing %s um"
                 % (box.n_cells, s["dims"], tuple(round(v, 3) for v in s["spacing_um"])))
    ok &= report("box spacing equals the finest spacing",
                 np.allclose(box.spacing, leaf.finest_spacing, rtol=0, atol=0),
                 "spacing = %s" % (tuple(round(v * 1e6, 4) for v in box.spacing),))
    ok &= report("box is contiguous", int(box.fine_mask.sum()) == box.n_cells,
                 "fine leaf cells = box cells")

    f = lambda c: 1.5 * c[:, 0] - 2.0 * c[:, 1] + 0.25 * c[:, 2]
    leaf_field = f(np.asarray(leaf.centers))
    in_box = box.to_box(leaf_field)
    box_centers = np.stack(np.meshgrid(
        (np.arange(box.dims[0]) + .5) * box.spacing[0],
        (np.arange(box.dims[1]) + .5) * box.spacing[1],
        (np.arange(box.dims[2]) + .5) * box.spacing[2], indexing="ij"), axis=-1).reshape(-1, 3)
    err = float(np.abs(in_box.ravel() - f(box_centers + box.origin)).max())
    ok &= report("gather maps the right cells", err < 1e-18, "max err = %.1e" % err)

    back = box.to_leaf(in_box, fill=-1.0)
    ok &= report("scatter restores the leaf field",
                 float(np.abs(back[box.fine_mask] - leaf_field[box.fine_mask]).max()) == 0.0
                 and np.all(back[~box.fine_mask] == -1.0),
                 "round trip exact, coarse cells filled")

    rng = np.random.default_rng(3)
    u = rng.standard_normal(box.mesh.n_faces)
    d = divergence(box.mesh, u)
    resid = abs(float((d * box.mesh.volume).sum())) / abs(float((u * box.mesh.area).sum()))
    ok &= report("divergence conservation on the box", resid < 1e-14, "rel = %.1e" % resid)
    _, _, info = project(box.mesh, u, dt=1e-7, rtol=1e-12)
    scale = float(np.abs(u).max()) / float(box.mesh.dist.min())
    ok &= report("projection divergence-free on the box",
                 info["div_linf"] / scale < 1e-10,
                 "div_linf/scale = %.1e" % (info["div_linf"] / scale))

    T_leaf = np.full(leaf.n_cells, 300.0)
    T_leaf[box.leaf_ids] = 2500.0
    cold = box_boundary_is_solid(box.mesh, box.to_box(T_leaf), 1878.15)
    ok &= report("guard rejects a liquid boundary", not cold["passed"],
                 "boundary max = %.0f K" % cold["boundary_max_K"])
    T_box = box.to_box(T_leaf)
    T_box[boundary_cells(box.mesh)] = 1700.0
    hot = box_boundary_is_solid(box.mesh, T_box, 1878.15)
    ok &= report("guard accepts a solid boundary", hot["passed"],
                 "boundary max = %.0f K < 1878 K" % hot["boundary_max_K"])

    mesh = from_leaf(leaf)
    ok &= report("thermal composite mesh unchanged", mesh.n_cells == leaf.n_cells,
                 "%d cells" % mesh.n_cells)
    ok &= report("full box reports no symmetry plane", box.symmetry is None,
                 "symmetry = %s" % (box.symmetry,))

    # half-domain leaf: the box must carry the mirror plane forward
    hbase = cs.CartesianGrid(400e-6, 200e-6, 200e-6, 20, 10, 10, y_symmetry=True)
    hleaf = cs.StaticTwoLevelAMRGrid(hbase, patch=patch)
    hbox = extract_flow_box(hleaf)
    ok &= report("half box inherits the mirror plane", hbox.symmetry == (1, -1),
                 "symmetry = %s, dims %s" % (hbox.symmetry, hbox.summary()["dims"]))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
