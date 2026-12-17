"""Marangoni surface shear on the top plane of the flow box.

Mirrors clean_solver.marangoni_surface_shear / liquid_top_traction so the flow
box applies exactly the calibrated traction:

    tau = dgamma_dT * grad_s(T)        [Pa],  tangential only
    activated by min(liquid fraction of the two adjacent top cells)**exponent

The arrays are collocated with the INTERIOR top faces: (nx-1, ny) for tau_x and
(nx, ny-1) for tau_y, which is what the viscous predictor expects as a Neumann
flux on the free surface.
"""
from __future__ import annotations

import numpy as np


def marangoni_shear(temperature, dx: float, dy: float, dgamma_dT: float,
                    activation=None):
    """(tau_x, tau_y) on the top interior faces, in Pa."""
    T = np.asarray(temperature, dtype=float)
    if T.ndim != 3:
        raise ValueError("temperature must be a 3-D cell field")
    if not np.isfinite(dgamma_dT):
        raise ValueError("dgamma_dT must be finite")
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("spacing must be positive")
    if not np.all(np.isfinite(T)):
        raise ValueError("temperature must be finite")
    top = T[:, :, -1]
    tau_x = dgamma_dT * (top[1:, :] - top[:-1, :]) / dx
    tau_y = dgamma_dT * (top[:, 1:] - top[:, :-1]) / dy
    if activation is not None:
        act = np.asarray(activation, dtype=float)
        if act.shape != T.shape:
            raise ValueError("activation must match the temperature shape")
        a_top = act[:, :, -1]
        tau_x = tau_x * np.minimum(a_top[:-1, :], a_top[1:, :])
        tau_y = tau_y * np.minimum(a_top[:, :-1], a_top[:, 1:])
    return tau_x, tau_y


def top_force(tau_x, tau_y, dx: float, dy: float) -> dict:
    """Net tangential force on the free surface [N] and its balance audit."""
    area_x = dy * dx          # one top face of an x-component face
    area_y = dx * dy
    fx = float(np.sum(tau_x) * area_x)
    fy = float(np.sum(tau_y) * area_y)
    return {"fx_N": fx, "fy_N": fy, "n_faces_x": int(np.size(tau_x)),
            "n_faces_y": int(np.size(tau_y))}
