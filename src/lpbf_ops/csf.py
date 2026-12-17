"""Continuum surface force (CSF) for a VOF free surface.

The force is written on the faces with the *same* stencil the projection uses
for the pressure gradient:

    f_f = sigma * kappa_f * (phi_R - phi_L) / d_f

Because gradient() is (p_R - p_L)/d_f, a constant sigma*kappa gives
f_f = grad(sigma*kappa*phi) exactly, and the projection cancels it - that is the
balanced-force formulation (Francois et al. 2006).  Any residual motion in a
static droplet comes from the curvature field, not from the force discretisation.
"""
from __future__ import annotations

import numpy as np

from .operators import gradient


def curvature_on_faces(mesh, kappa_cell):
    """Average the cell curvature onto the faces."""
    k = np.asarray(kappa_cell, dtype=float)
    return 0.5 * (k[mesh.right] + k[mesh.left])


def csf_force(mesh, phi, kappa_cell, sigma: float):
    """Face-centred surface-tension force density [N/m^3]: sigma kappa grad(phi)."""
    gphi = gradient(mesh, np.asarray(phi, dtype=float))        # (phi_R - phi_L)/d_f
    return sigma * curvature_on_faces(mesh, kappa_cell) * gphi


def csf_acceleration(mesh, phi, kappa_cell, sigma: float, rho: float):
    """Face-centred surface-tension acceleration f/rho [m/s^2]."""
    return csf_force(mesh, phi, kappa_cell, sigma) / rho


def laplace_pressure(sigma: float, radius: float) -> float:
    """Young-Laplace pressure inside a droplet of the given radius."""
    return 2.0 * sigma / radius


def spurious_current_ratio(u_max: float, sigma: float, mu: float, length: float) -> float:
    """u_max / (sigma/mu): the standard dimensionless measure of parasitic flow.

    A static droplet in a balanced-force scheme sits far below 1e-2.
    """
    return u_max / (sigma / mu) * length
