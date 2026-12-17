"""Flow box: solve momentum and projection inside the refined block only.

The composite mesh has T-shaped dual cells at coarse-fine faces, so a face-based
viscous operator there is only first order.  Instead of inventing that geometry,
make the refine box large enough that it contains the entire liquid region.  Then

* the flow lives on a UNIFORM fine lattice (a subset of the leaves),
* the coarse-fine interface sits in solid metal, where u = 0 anyway,
* closed walls on the box faces are therefore exact, not an approximation,
* the uniform operators of operators.py and viscous.py apply unchanged.

The only thing that must be enforced is that the box boundary stays solid; if
liquid ever touches it the wall condition would be wrong, so it is checked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .faces import FaceMesh, build_uniform


@dataclass
class FlowBox:
    mesh: FaceMesh                 # uniform mesh over the refined block
    dims: tuple                    # (nx, ny, nz) of that block
    spacing: tuple                 # (dx, dy, dz), equal to leaf.finest_spacing
    origin: np.ndarray             # lower corner of the block
    leaf_ids: np.ndarray           # (n_box,) leaf cell id, box C order
    fine_mask: np.ndarray          # (n_leaf,) bool, True inside the block
    symmetry: tuple = None         # (axis, side) of a mirror plane, side = -1 low

    @property
    def n_cells(self) -> int:
        return int(self.leaf_ids.size)

    def to_box(self, field):
        """Leaf field -> box field (box C order)."""
        array = np.asarray(field)
        if array.shape[0] != self.fine_mask.size:
            raise ValueError("field must be defined on the leaf cells")
        return array[self.leaf_ids]

    def to_leaf(self, box_field, fill=0.0):
        """Box field -> leaf field, filling the coarse cells with the given value."""
        array = np.asarray(box_field).ravel()
        if array.size != self.n_cells:
            raise ValueError("box field has the wrong length")
        out = np.full(self.fine_mask.size, fill, dtype=array.dtype)
        out[self.leaf_ids] = array
        return out

    def summary(self) -> dict:
        return {"dims": tuple(int(v) for v in self.dims),
                "symmetry": self.symmetry,
                "spacing_um": tuple(float(v) * 1e6 for v in self.spacing),
                "n_cells": self.n_cells,
                "n_leaf": int(self.fine_mask.size),
                "extent_um": tuple(float(v) * 1e6 for v in
                                   (self.dims[0] * self.spacing[0],
                                    self.dims[1] * self.spacing[1],
                                    self.dims[2] * self.spacing[2]))}


def extract_flow_box(leaf) -> FlowBox:
    """Recover the uniform refined block from a StaticTwoLevelAMRGrid leaf."""
    fine = np.where(np.asarray(leaf.stride) == 1)[0]
    if fine.size == 0:
        raise ValueError("the leaf grid has no refined cells; use build_uniform")
    spacing = np.asarray(leaf.finest_spacing, dtype=float)
    centers = np.asarray(leaf.centers, dtype=float)[fine]
    axes = [np.unique(np.round(centers[:, a], 15)) for a in range(3)]
    dims = tuple(len(a) for a in axes)
    if int(np.prod(dims)) != fine.size:
        raise ValueError("refined cells do not form a complete box")
    for a, values in enumerate(axes):
        if not np.allclose(np.diff(values), spacing[a], rtol=0, atol=1e-12 * spacing[a]):
            raise ValueError("refined block is not uniformly spaced on axis %d" % a)
    index = np.rint((centers - np.array([a[0] for a in axes])) / spacing).astype(np.int64)
    position = np.full(dims, -1, dtype=np.int64)
    position[index[:, 0], index[:, 1], index[:, 2]] = np.arange(fine.size)
    if np.any(position < 0):
        raise ValueError("refined region is not a filled box")
    leaf_ids = fine[position].ravel()
    mesh = build_uniform(dims[0], dims[1], dims[2], spacing[0], spacing[1], spacing[2])
    mask = np.zeros(int(leaf.n_cells), dtype=bool)
    mask[fine] = True
    origin = np.array([a[0] for a in axes]) - spacing / 2.0
    symmetry = (1, -1) if bool(getattr(leaf, "y_symmetry", False)) else None
    return FlowBox(mesh=mesh, dims=dims, spacing=tuple(float(v) for v in spacing),
                   origin=origin, leaf_ids=leaf_ids, fine_mask=mask,
                   symmetry=symmetry)


def boundary_cells(mesh: FaceMesh) -> np.ndarray:
    """Cell ids that own at least one boundary face."""
    return np.unique(np.asarray(mesh.bc_cell, dtype=np.int64))


def box_boundary_is_solid(mesh: FaceMesh, temperature, iso_K: float,
                          margin_K: float = 0.0):
    """Every box boundary cell must be below the solidus (i.e. solid)."""
    T = np.asarray(temperature, dtype=float).ravel()
    if T.size != mesh.n_cells:
        raise ValueError("temperature must be defined on the box cells")
    ids = boundary_cells(mesh)
    hottest = float(T[ids].max()) if ids.size else -np.inf
    return {"passed": bool(hottest < float(iso_K) - margin_K),
            "boundary_max_K": hottest,
            "iso_K": float(iso_K),
            "n_boundary_cells": int(ids.size)}
