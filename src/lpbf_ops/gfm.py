"""Ghost-fluid capillary pressure jump.

CSF puts the surface tension in as a body force, which the projection can only
cancel when the force happens to be a gradient.  On a wave the curvature changes
sign, grad(sigma*kappa) is rotational, and 60% of the force survives - a purely
numerical wave driver.

The ghost-fluid formulation removes the problem at its source: the interface is
a pressure discontinuity [p] = sigma*kappa, and that jump is written into the
pressure equation itself.  The discrete gradient across an interface face is

    (p_R - p_L - s * sigma * kappa_f) / d_f ,   s = sign(phi_R - phi_L)

so the equilibrium holds face by face no matter how kappa varies between faces.

Derivation (A p)_c = sum_f w_f (p_c - p_N), w_f = A_f / (rho_f d_f):

    (A p)_c = -V div(u*) / dt - sum_f w_f s_f sigma kappa_f
    u_new   = u* - dt grad(p)/rho_f + dt s sigma kappa_f / (rho_f d_f)
"""
from __future__ import annotations

import numpy as np

from .operators import divergence, gradient, laplacian, pcg


def interface_faces(mesh, phi, threshold: float = 0.02):
    """Faces across which the volume fraction changes: the interface band."""
    p = np.asarray(phi, dtype=float)
    jump = np.abs(p[mesh.right] - p[mesh.left])
    return jump > threshold, jump


def _open_top_terms(mesh, geom, rho_cell):
    """Dirichlet p = 0 on the top boundary plane.

    A closed box cannot expand: sum(div V) = 0 whatever the source.  The metal
    does expand when it is heated, so the gas above has to be able to escape -
    without an open boundary the thermal-expansion bulge is structurally
    impossible, not merely hard to resolve.
    """
    from .viscous import component_lattice
    lat = component_lattice(mesh, 2, geom)
    idx = lat[:, :, -1].ravel()
    cells = mesh.left[idx]
    rho_face = np.asarray(rho_cell, dtype=float)[cells]
    w = mesh.area[idx] / (rho_face * mesh.dist[idx])
    return idx, cells, w


def face_jump(mesh, phi, kappa_cell, sigma: float, weighted: bool = True,
              p_recoil=None):
    """Balanced-force pressure jump (sigma*kappa + P_recoil) [Pa].

    weighted=True scales the jump by the volume-fraction difference across the
    face.  A face that the interface only grazes (phi goes 1.0 -> 0.7) carries
    only 30% of the interface area, so it must carry only 30% of the jump.
    Treating every "interface" face as fully crossed inflated the pressure by
    1.7x on a wave and left a residual that compounded every step.

    p_recoil is a cell-centred recoil pressure. On a face it is averaged with
    LIQUID phi weights so a hot gas plume cannot contaminate the interface jump.
    """
    p = np.asarray(phi, dtype=float)
    inside, _ = interface_faces(mesh, p)
    # Hard gate for pure-gas / trace-residual faces only. Do NOT scale the
    # retained jump by rho_f/rho_l: sigma*kappa is a Laplace pressure and must
    # stay intact on the physical interface for the balanced-force property.
    phi_f = 0.5 * (p[mesh.left] + p[mesh.right])
    phi_max = np.maximum(p[mesh.left], p[mesh.right])
    keep = inside & (phi_f >= 0.005) & (phi_max >= 0.01)
    if p_recoil is not None:
        rec = np.asarray(p_recoil, dtype=float)
        pl = p[mesh.left]
        pr_cell = p[mesh.right]
        pf = (rec[mesh.left] * pl + rec[mesh.right] * pr_cell) / np.maximum(pl + pr_cell, 1e-12)
    else:
        pf = 0.0
    k = np.asarray(kappa_cell, dtype=float)
    kf = 0.5 * (k[mesh.right] + k[mesh.left])
    dphi = p[mesh.right] - p[mesh.left]
    weight = dphi if weighted else np.sign(dphi)
    return np.where(keep, (sigma * kf + pf) * weight, 0.0)


def gfm_project(mesh, u_face, dt, rho_face, jump, rtol: float = 1e-10, source=None,
                open_top: bool = False, geom=None, drag_face=None):
    """Project with the capillary jump baked into the pressure equation.

    source is an optional cell-centred target divergence [1/s].  The thermal
    expansion of the metal is exactly such a volume source (div u = beta DT/Dt):
    without it an incompressible VOF can never reproduce the surface bulge, no
    matter how long it is run.
    """
    u = np.asarray(u_face, dtype=float).copy()
    j = np.asarray(jump, dtype=float)
    rho_eff = np.asarray(rho_face, dtype=float)
    if drag_face is not None:
        rho_eff = rho_eff + dt * np.asarray(drag_face, dtype=float)
    w = mesh.area / mesh.dist / rho_eff

    div_star = divergence(mesh, u)
    if source is not None:
        div_star = div_star - np.asarray(source, dtype=float)
    n = mesh.n_cells
    cell_jump = (np.bincount(mesh.left, weights=w * j, minlength=n)
                 - np.bincount(mesh.right, weights=w * j, minlength=n))
    b = -mesh.volume * div_star / dt - cell_jump
    if not open_top:
        # a closed box needs the compatibility condition sum(b) = 0; with a
        # Dirichlet boundary the system is nonsingular and the mean must NOT be
        # removed or the solution is shifted by a constant.
        b = b - b.mean()

    A = laplacian(mesh, mobility=1.0 / rho_eff)
    if open_top:
        # The packed face array only holds INTERIOR faces: component_lattice has
        # n_axis-1 entries along the axis, so the top boundary faces do not exist
        # in it and cannot be given a Dirichlet pressure without a ghost-cell
        # layer.  Fail loudly instead of silently returning a closed box.
        raise NotImplementedError(
            "open_top needs a ghost-cell layer above the top plane; the current "
            "FaceMesh packs interior faces only")

    p, iters, rel = pcg(A, b, rtol=rtol)
    p = p - p.mean()

    u = u - dt * gradient(mesh, p) / rho_eff + dt * j / (rho_eff * mesh.dist)
    return u, p, {"pcg_iterations": iters, "pcg_relative_residual": rel,
                  "div_linf": float(np.abs(divergence(mesh, u)).max())}


def rho_cell_from_faces(mesh, rho_face):
    """Face density back to cells (arithmetic, for the boundary terms)."""
    n = mesh.n_cells
    num = (np.bincount(mesh.left, weights=rho_face, minlength=n)
           + np.bincount(mesh.right, weights=rho_face, minlength=n))
    cnt = (np.bincount(mesh.left, minlength=n)
           + np.bincount(mesh.right, minlength=n))
    return num / np.maximum(cnt, 1)
