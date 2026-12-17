"""Face-based mesh abstraction shared by the uniform and composite (2:1) grids.

Every internal face belongs to exactly two cells.  A composite 2:1 leaf grid is
therefore an ordinary conforming mesh; the only difference from a uniform mesh
is that face areas and cell-to-cell distances vary.

The composite adapter is duck-typed on the attribute names already produced by
clean_solver.StaticTwoLevelAMRGrid:
    face_left, face_right, face_axis, face_area, face_centers,
    boundary_cells, boundary_axis, boundary_side, boundary_area, boundary_centers,
    volumes, centers, n_cells
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FaceMesh:
    n_cells: int
    volume: np.ndarray      # (n,)
    center: np.ndarray      # (n,3)
    left: np.ndarray        # (m,)  normal points left -> right
    right: np.ndarray       # (m,)
    area: np.ndarray        # (m,)
    dist: np.ndarray        # (m,) |center[right] - center[left]|
    normal: np.ndarray      # (m,3) unit, left -> right
    bc_cell: np.ndarray     # (b,)
    bc_area: np.ndarray     # (b,)
    bc_normal: np.ndarray   # (b,3) outward unit normal
    tag: str = "uniform"

    @property
    def n_faces(self) -> int:
        return int(self.left.size)

    @property
    def axis(self) -> np.ndarray:
        """Dominant axis of each internal face normal (0, 1 or 2)."""
        return np.abs(self.normal).argmax(axis=1)

    @property
    def spacing(self) -> np.ndarray:
        """Per-face distance between the two cell centres along its normal."""
        n = self.normal
        delta = self.center[self.right] - self.center[self.left]
        return np.abs((delta * n).sum(axis=1))

    def summary(self) -> dict:
        return {
            "tag": self.tag,
            "n_cells": int(self.n_cells),
            "n_internal_faces": self.n_faces,
            "n_boundary_faces": int(self.bc_cell.size),
            "volume_total": float(self.volume.sum()),
            "dist_min": float(self.dist.min()),
            "dist_max": float(self.dist.max()),
            "area_min": float(self.area.min()),
            "area_max": float(self.area.max()),
        }


def build_uniform(nx: int, ny: int, nz: int, dx: float = 1.0, dy: float = 1.0,
                  dz: float = 1.0) -> FaceMesh:
    """Axis-aligned uniform hexahedral mesh with closed walls."""
    n = nx * ny * nz
    idx = np.arange(n).reshape(nx, ny, nz)
    left, right, area, dist, normal = [], [], [], [], []

    # x faces
    m = (nx - 1) * ny * nz
    if m:
        a = idx[:-1].ravel()
        b = idx[1:].ravel()
        left.append(a); right.append(b)
        area.append(np.full(m, dy * dz)); dist.append(np.full(m, dx))
        nrm = np.zeros((m, 3)); nrm[:, 0] = 1.0; normal.append(nrm)
    # y faces
    m = nx * (ny - 1) * nz
    if m:
        a = idx[:, :-1].ravel()
        b = idx[:, 1:].ravel()
        left.append(a); right.append(b)
        area.append(np.full(m, dx * dz)); dist.append(np.full(m, dy))
        nrm = np.zeros((m, 3)); nrm[:, 1] = 1.0; normal.append(nrm)
    # z faces
    m = nx * ny * (nz - 1)
    if m:
        a = idx[:, :, :-1].ravel()
        b = idx[:, :, 1:].ravel()
        left.append(a); right.append(b)
        area.append(np.full(m, dx * dy)); dist.append(np.full(m, dz))
        nrm = np.zeros((m, 3)); nrm[:, 2] = 1.0; normal.append(nrm)

    centers = np.stack(np.meshgrid((np.arange(nx) + .5) * dx,
                                   (np.arange(ny) + .5) * dy,
                                   (np.arange(nz) + .5) * dz,
                                   indexing="ij"), axis=-1).reshape(-1, 3)
    volume = np.full(n, dx * dy * dz)

    # closed walls
    bcell, barea, bnormal = [], [], []
    for axis, (na, nb) in enumerate(((nx, ny), (ny, nz), (nz, nx))):
        pass
    for axis in range(3):
        for side, sel in ((-1, _first_plane(idx, axis)), (1, _last_plane(idx, axis))):
            cells = sel.ravel()
            nrm = np.zeros((cells.size, 3))
            nrm[:, axis] = -1.0 if side < 0 else 1.0
            bcell.append(cells)
            bnormal.append(nrm)
            other = [dy * dz, dx * dz, dx * dy][axis]
            barea.append(np.full(cells.size, other))

    return FaceMesh(
        n_cells=n, volume=volume, center=centers,
        left=np.concatenate(left), right=np.concatenate(right),
        area=np.concatenate(area), dist=np.concatenate(dist),
        normal=np.concatenate(normal),
        bc_cell=np.concatenate(bcell), bc_area=np.concatenate(barea),
        bc_normal=np.concatenate(bnormal), tag="uniform",
    )


def _first_plane(idx: np.ndarray, axis: int) -> np.ndarray:
    return np.take(idx, 0, axis=axis)


def _last_plane(idx: np.ndarray, axis: int) -> np.ndarray:
    return np.take(idx, -1, axis=axis)


def from_leaf(leaf) -> FaceMesh:
    """Adapt a clean_solver.StaticTwoLevelAMRGrid (composite 2:1) to FaceMesh."""
    left = np.asarray(leaf.face_left, dtype=np.int64)
    right = np.asarray(leaf.face_right, dtype=np.int64)
    axis = np.asarray(leaf.face_axis, dtype=np.int64)
    area = np.asarray(leaf.face_area, dtype=float)
    centers = np.asarray(leaf.centers, dtype=float)
    normal = np.zeros((axis.size, 3))
    normal[np.arange(axis.size), axis] = 1.0
    dist = np.linalg.norm(centers[right] - centers[left], axis=1)

    bc_cell = np.asarray(leaf.boundary_cells, dtype=np.int64)
    bc_axis = np.asarray(leaf.boundary_axis, dtype=np.int64)
    bc_side = np.asarray(leaf.boundary_side, dtype=np.int64)
    bc_normal = np.zeros((bc_cell.size, 3))
    bc_normal[np.arange(bc_cell.size), bc_axis] = bc_side
    return FaceMesh(
        n_cells=int(leaf.n_cells),
        volume=np.asarray(leaf.volumes, dtype=float),
        center=centers,
        left=left, right=right, area=area, dist=dist, normal=normal,
        bc_cell=bc_cell,
        bc_area=np.asarray(leaf.boundary_area, dtype=float),
        bc_normal=bc_normal, tag="composite",
    )
