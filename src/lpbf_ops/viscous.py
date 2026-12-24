"""Implicit viscous predictor on MAC velocity faces (face-operator form).

Discretisation copied from clean_solver.MACViscousPredictor so the two can be
compared term by term:

    (rho*V/dt + beta*V) u* - mu*V*laplacian(u*) = (rho*V/dt) u^n + V*f

* unknowns are the INTERIOR faces of one component; wall faces stay zero
* the dual cell of a face has volume V and six neighbours at spacing h_j
* a face at the low/high end of its own normal direction sees the wall face at
  distance h  -> diagonal contribution c_j
* a face at a transverse wall uses a no-slip ghost at h/2 -> 2*c_j
* the top (z-high) transverse contribution can be dropped for a free surface

Only a uniform mesh is supported here: the composite (AMR) dual cells need
their own coarse-fine geometry and are a separate step.
"""
from __future__ import annotations

import numpy as np

from .faces import FaceMesh


_GEOM_CACHE: dict = {}


def uniform_geometry(mesh: FaceMesh):
    """Infer (nx, ny, nz, dx, dy, dz, origin, volume) from a uniform FaceMesh (cached)."""
    key = (id(mesh), int(mesh.n_cells), int(mesh.n_faces))
    hit = _GEOM_CACHE.get(key)
    if hit is not None and hit[0] is mesh:
        return dict(hit[1])
    xs = np.unique(np.round(mesh.center[:, 0], 12))
    ys = np.unique(np.round(mesh.center[:, 1], 12))
    zs = np.unique(np.round(mesh.center[:, 2], 12))
    if len(xs) * len(ys) * len(zs) != mesh.n_cells:
        raise ValueError("mesh is not a structured uniform lattice")
    dx = float(xs[1] - xs[0]) if len(xs) > 1 else 1.0
    dy = float(ys[1] - ys[0]) if len(ys) > 1 else 1.0
    dz = float(zs[1] - zs[0]) if len(zs) > 1 else 1.0
    volume = float(mesh.volume[0])
    if not np.allclose(mesh.volume, volume, rtol=0, atol=1e-18 * volume):
        raise NotImplementedError("composite/AMR dual cells are not implemented yet (step A2b)")
    if not np.isclose(volume, dx * dy * dz, rtol=1e-12):
        raise ValueError("cell volume does not match the inferred spacing")
    res = {"nx": len(xs), "ny": len(ys), "nz": len(zs), "dx": dx, "dy": dy,
           "dz": dz, "volume": volume,
           "origin": np.array((xs[0] - dx / 2.0, ys[0] - dy / 2.0, zs[0] - dz / 2.0))}
    if len(_GEOM_CACHE) > 16:
        _GEOM_CACHE.clear()
    _GEOM_CACHE[key] = (mesh, res)
    return dict(res)


_LATTICE_CACHE: dict = {}


def component_lattice(mesh: FaceMesh, axis: int, geom: dict) -> np.ndarray:
    """Face ids of the interior faces of one axis, in component-grid C order.

    The mapping depends only on the uniform grid shape, but a solver step asks
    for it a dozen times (packing, every matrix assembly, every RHS) and each
    build is a lexsort over every face in the mesh - hundreds of thousands of
    elements.  Caching it turned out to matter far more than any GPU port.
    """
    key = (int(geom["nx"]), int(geom["ny"]), int(geom["nz"]), int(axis))
    hit = _LATTICE_CACHE.get(key)
    if hit is not None and hit[0] == mesh.n_faces:
        return hit[1]
    result = _build_lattice(mesh, axis, geom)
    _LATTICE_CACHE[key] = (mesh.n_faces, result)
    return result


def _build_lattice(mesh: FaceMesh, axis: int, geom: dict) -> np.ndarray:
    n = (geom["nx"], geom["ny"], geom["nz"])
    dims = [n[0], n[1], n[2]]
    dims[axis] -= 1
    ids = np.where(mesh.axis == int(axis))[0]
    if ids.size != int(np.prod(dims)):
        raise ValueError("unexpected number of faces for this component")
    face_center = 0.5 * (mesh.center[mesh.left] + mesh.center[mesh.right])
    c = face_center[ids]
    order = np.lexsort((c[:, 2], c[:, 1], c[:, 0]))     # primary x, then y, then z
    return ids[order].reshape(tuple(dims))


def _face_average(field, axis: int, geom: dict):
    """Cell field -> the component's own MAC face lattice (arithmetic mean)."""
    m = np.asarray(field, dtype=float)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    if m.shape != shape:
        raise ValueError("variable coefficient must be a cell field %s" % (shape,))
    pad = [(0, 0)] * 3
    pad[axis] = (1, 1)
    p = np.pad(m, pad, mode="edge")
    a = np.take(p, range(0, shape[axis] + 1), axis=axis)
    b = np.take(p, range(1, shape[axis] + 2), axis=axis)
    return 0.5 * (a + b)


def _interior(face_field, axis: int):
    """The interior of a face lattice: same shape as the unknown lattice."""
    sl = tuple(slice(1, -1) if k == axis else slice(None) for k in range(3))
    return face_field[sl]


def mac_viscous_matrix(mesh: FaceMesh, axis: int, rho, mu, dt: float,
                       geom: dict = None, free_top: bool = False, symmetry=None,
                       drag=None):
    """Sparse SPD system for one velocity component over its interior faces."""
    import scipy.sparse as sp

    if dt <= 0.0:
        raise ValueError("dt must be positive")
    geom = uniform_geometry(mesh) if geom is None else geom
    lattice = component_lattice(mesh, axis, geom)
    dims = lattice.shape
    h = (geom["dx"], geom["dy"], geom["dz"])
    volume = geom["volume"]
    n_unknown = int(np.prod(dims))
    ids = np.arange(n_unknown).reshape(dims)

    rho_arr = np.asarray(rho, dtype=float) if np.ndim(rho) else None
    mu_arr = np.asarray(mu, dtype=float) if np.ndim(mu) else None
    if rho_arr is not None:
        rho_int = _interior(_face_average(rho_arr, axis, geom), axis)
        diag = (rho_int * volume / dt).ravel().astype(float)
    else:
        diag = np.full(n_unknown, float(rho) * volume / dt, dtype=float)
    rows, cols, data = [], [], []

    for j in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[j], hi[j] = slice(None, -1), slice(1, None)
        a = ids[tuple(lo)].ravel()
        b = ids[tuple(hi)].ravel()
        if mu_arr is None:
            c = float(mu) * (volume / h[j]) / h[j]
            diag[a] += c
            diag[b] += c
            data += [np.full(a.size, -c), np.full(b.size, -c)]
        else:
            mint = _interior(_face_average(mu_arr, axis, geom), axis)
            cface = (volume / h[j] ** 2) * 0.5 * (mint[tuple(lo)] + mint[tuple(hi)])
            diag[a] += cface.ravel()
            diag[b] += cface.ravel()
            data += [-cface.ravel(), -cface.ravel()]
        rows += [a, b]
        cols += [b, a]

    sym_axis, sym_side = (None, 0) if symmetry is None else (int(symmetry[0]), int(symmetry[1]))
    for j in range(3):
        # free-slip plane: the transverse ghost mirrors (+u) instead of (-u), so the
        # half-cell term disappears.  The normal component keeps its Dirichlet term
        # because the normal velocity on a symmetry plane is exactly zero.
        skip_lo = (j != axis and j == sym_axis and sym_side < 0)
        if mu_arr is None:
            coefficient = float(mu) * (volume / h[j]) / h[j]
            coefficient *= 1.0 if j == axis else 2.0
            if not skip_lo:
                lo = [slice(None)] * 3
                lo[j] = 0
                diag[ids[tuple(lo)].ravel()] += coefficient
        else:
            mint = _interior(_face_average(mu_arr, axis, geom), axis)
            if not skip_lo:
                lo = [slice(None)] * 3
                lo[j] = 0
                coefficient = ((volume / h[j] ** 2) * mint[tuple(lo)]
                               * (1.0 if j == axis else 2.0)).ravel()
                diag[ids[tuple(lo)].ravel()] += coefficient
        if sym_side > 0 and j == sym_axis and j != axis:
            continue                                        # high side is free slip
        if not (free_top and j == 2 and j != axis):
            hi = [slice(None)] * 3
            hi[j] = -1
            if mu_arr is None:
                diag[ids[tuple(hi)].ravel()] += coefficient
            else:
                coefficient_hi = ((volume / h[j] ** 2) * mint[tuple(hi)]
                                  * (1.0 if j == axis else 2.0)).ravel()
                diag[ids[tuple(hi)].ravel()] += coefficient_hi

    if drag is not None:
        # Darcy drag: beta_f * V added to the diagonal, exactly as upstream
        extra = np.asarray(drag, dtype=float)
        if extra.shape != dims:
            raise ValueError("drag must have the component shape %s" % (dims,))
        diag += extra.ravel() * volume

    rows = np.concatenate([np.arange(n_unknown)] + rows)
    cols = np.concatenate([np.arange(n_unknown)] + cols)
    data = np.concatenate([diag] + data)
    matrix = sp.coo_matrix((data, (rows, cols)), shape=(n_unknown, n_unknown)).tocsr()
    return matrix, lattice, geom


def viscous_predict(mesh: FaceMesh, velocities, dt: float, rho: float, mu: float,
                    body_force=None, free_top: bool = False, solve=None,
                    rtol: float = 1e-13, symmetry=None, top_shear=None,
                    drag_face=None):
    """Advance the three MAC components by one implicit viscous step."""
    from .operators import pcg

    geom = uniform_geometry(mesh)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    result = []
    info = {"dt": float(dt), "iterations": [], "relative_residual": []}
    for axis, velocity in enumerate(velocities):
        component = np.asarray(velocity, dtype=float)
        expected = list(shape)
        expected[axis] += 1
        if component.shape != tuple(expected):
            raise ValueError("component %d must have shape %s" % (axis, tuple(expected)))
        free = free_top or (top_shear is not None and axis < 2)
        drag = None if drag_face is None else np.asarray(drag_face, dtype=float)
        if drag is not None and drag.size == mesh.n_faces:
            drag = drag[component_lattice(mesh, axis, geom).ravel()].reshape(
                tuple(d - (1 if k == axis else 0) for k, d in enumerate(shape)))
        matrix, lattice, geom = mac_viscous_matrix(mesh, axis, rho, mu, dt, geom, free,
                                                  symmetry, drag)
        interior = np.arange(1, shape[axis])          # faces 1 .. n_axis-1 (walls excluded)
        dims = tuple(d - (1 if k == axis else 0) for k, d in enumerate(shape))
        previous = np.take(component, interior, axis=axis)
        if np.ndim(rho):
            rho_unknown = _interior(_face_average(np.asarray(rho, dtype=float), axis, geom),
                                    axis).ravel()
            rhs = rho_unknown * geom["volume"] / dt * previous.ravel()
        else:
            rhs = rho * geom["volume"] / dt * previous.ravel()
        if body_force is not None:
            force = np.take(np.asarray(body_force[axis], dtype=float), interior, axis=axis)
            rhs = rhs + geom["volume"] * force.ravel()
        if top_shear is not None and axis < 2:
            # Neumann flux on the free surface: tau * A added to the top faces
            tau = np.asarray(top_shear[axis], dtype=float)
            top_shape = tuple(dims[k] for k in range(3) if k != 2)
            if tau.shape != top_shape:
                raise ValueError("top_shear[%d] must have the top-plane shape %s"
                                 % (axis, top_shape))
            area = geom["dx"] * geom["dy"]
            rhs = rhs.reshape(dims)
            rhs[:, :, -1] += tau * area
            rhs = rhs.ravel()
        if solve is None:
            solved, iterations, residual = pcg(matrix, rhs, rtol=rtol, maxiter=20000)
        else:
            solved = solve(matrix, rhs)
            iterations = 0
            residual = float(np.linalg.norm(rhs - matrix @ solved)
                             / max(np.linalg.norm(rhs), 1e-300))
        out = component.copy()
        np.moveaxis(out, axis, 0)[interior] = np.moveaxis(solved.reshape(dims), axis, 0)
        result.append(out)
        info["iterations"].append(int(iterations))
        info["relative_residual"].append(float(residual))
    return tuple(result), info
