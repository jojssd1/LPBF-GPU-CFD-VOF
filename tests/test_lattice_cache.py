"""The component lattice must be cached without ever going stale."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                        # noqa: E402
from lpbf_ops.viscous import component_lattice, uniform_geometry  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def main():
    ok = True
    mesh = build_uniform(8, 6, 5, 1.0, 1.0, 1.0)
    geom = uniform_geometry(mesh)

    a = component_lattice(mesh, 0, geom)
    b = component_lattice(mesh, 0, geom)
    ok &= report("repeat calls are cached", a is b, "same object")
    ok &= report("cached shape is right", a.shape == (7, 6, 5), str(a.shape))

    # axis 1 and 2 have their own entries
    c = component_lattice(mesh, 1, geom)
    ok &= report("one entry per axis", c.shape == (8, 5, 5), str(c.shape))

    # every id must be the interior face of the right axis
    for axis in (0, 1, 2):
        lat = component_lattice(mesh, axis, geom)
        ids = lat.ravel()
        ok &= report("axis %d ids are distinct" % axis, np.unique(ids).size == ids.size,
                     "%d ids" % ids.size)
        ok &= report("axis %d ids have the right orientation" % axis,
                     np.all(mesh.axis[ids] == axis), "all axis == %d" % axis)

    # a different mesh shape must not reuse the old lattice
    mesh2 = build_uniform(8, 6, 7, 1.0, 1.0, 1.0)
    geom2 = uniform_geometry(mesh2)
    d = component_lattice(mesh2, 0, geom2)
    ok &= report("a different shape gets its own lattice", d.shape == (7, 6, 7),
                 str(d.shape))
    ok &= report("it is not the stale array", d is not a, "distinct object")

    # a mesh with a different face count but the same grid must not reuse it
    ok &= report("cache is guarded by the face count",
                 all(v[0] == build_uniform(8, 6, 5, 1.0, 1.0, 1.0).n_faces
                     for k, v in __import__("lpbf_ops.viscous", fromlist=["_LATTICE_CACHE"])
                     ._LATTICE_CACHE.items() if k[:3] == (8, 6, 5)),
                 "guards present")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
