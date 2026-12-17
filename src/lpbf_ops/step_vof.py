"""P1 scaffolding: transport the VOF field with the flow step's face velocities.

At this stage the interface is passive - it is advected, not coupled - so the
operators can be checked against the thermal field before surface tension and
Marangoni enter the momentum equation.
"""
from __future__ import annotations

import numpy as np

from .vof import advect_vof, vof_volume


def pin_solid(phi3, liquid_fraction, n_metal):
    """Fill solid cells with metal: there is no void below the solidus.

    The VOF interface has no physical meaning inside solid metal - the cell is
    occupied, not empty - so the interface must not recede into it.  Without
    this the Marangoni flow digs the surface below the pool bottom: a P300 run
    reached -41.5 um of dip in a 40 um deep pool after 188 steps.
    """
    solid = (np.asarray(liquid_fraction) < 0.5)
    solid[:, :, n_metal:] = False
    out = np.array(phi3, dtype=float, copy=True)
    out[solid] = 1.0
    return out


def freeze_solid_columns(phi3, phi3_prev, liquid_fraction, n_metal,
                         solid_fl: float = 0.5, interface_phi: float = 0.3):
    """Keep a VOF column unchanged where its surface cell is solid.

    WHY THIS EXISTS (measured on base800_hnorm, 2026-10-27)
      The free-surface step applies the Darcy drag in the implicit viscous
      solve and then runs the GFM pressure projection.  The projection has no
      drag in it, so it re-injects velocity at the interface every step.  On a
      SOLID surface that velocity advects phi even though there is no liquid
      free surface to move.  The never-melted entry x < 100 um (T_peak max
      814 K, solidus 1877 K) went from H = 100.000 um at t = 25 us to a
      +/-3 um, 4-cell checkerboard at t = 800 us.  The same churn keeps
      modifying the surface of the solidified track, so the final morphology
      is not the morphology the track had when it froze.

      Freezing the column where the surface cell is solid preserves the
      surface as it was at solidification.  It does NOT touch momentum or
      heat: only the VOF update of that column is discarded.  When a later
      pass re-melts the column (surface liquid fraction > solid_fl) it starts
      advecting again from the frozen profile, which is the correct initial
      condition.

    WHICH CELL IS THE SURFACE
      The topmost METAL cell with phi > interface_phi, read off phi3_prev
      (the state BEFORE the update).  Using "the cell with phi > 0.5" would
      mis-classify a surface that has swelled one cell into the gas (the
      first cell with phi > 0.5 is then gas, whose liquid fraction is zero by
      construction) as solid.  The top metal cell keeps phi = 1 while the
      interface swells above it, so this criterion stays liquid.  It also
      handles a surface that has sunk below the top metal cell: the topmost
      metal cell with phi > 0.3 is then the real surface.  Reading PREV, not
      the new phi, is deliberate: a step that spuriously pushes the surface
      below the threshold cannot unmask a column that was already solid.

    phi3_prev is the column state BEFORE the VOF update; frozen columns are
    restored to it exactly.
    """
    p = np.asarray(phi3, dtype=float)
    prev = np.asarray(phi3_prev, dtype=float)
    fl = np.asarray(liquid_fraction, dtype=float)
    if p.shape != prev.shape or p.shape != fl.shape:
        raise ValueError("phi3, phi3_prev and liquid_fraction must have the "
                         "same shape")
    n = int(n_metal)
    if n < 1 or n > p.shape[2]:
        raise ValueError("n_metal must be in [1, nz]")

    metal = prev[:, :, :n] > float(interface_phi)
    has_metal = metal.any(axis=2)
    # index of the topmost True on the reversed z axis
    iz = n - 1 - np.argmax(metal[:, :, ::-1], axis=2)
    surf_fl = np.take_along_axis(fl[:, :, :n], iz[:, :, None], axis=2)[:, :, 0]
    frozen = (~has_metal) | (surf_fl < float(solid_fl))
    out = p.copy()
    out[frozen] = prev[frozen]
    return out


def cell_to_face(u, v, w, walls: bool = True):
    """Average cell-centred velocities onto the MAC faces (walls add zero faces)."""
    nx, ny, nz = u.shape
    uf = np.zeros((nx + 1, ny, nz))
    vf = np.zeros((nx, ny + 1, nz))
    wf = np.zeros((nx, ny, nz + 1))
    uf[1:-1] = 0.5 * (u[:-1] + u[1:])
    vf[:, 1:-1] = 0.5 * (v[:, :-1] + v[:, 1:])
    wf[:, :, 1:-1] = 0.5 * (w[:, :, :-1] + w[:, :, 1:])
    if not walls:
        uf[0] = u[0]; uf[-1] = u[-1]
        vf[:, 0] = v[:, 0]; vf[:, -1] = v[:, -1]
        wf[:, :, 0] = w[:, :, 0]; wf[:, :, -1] = w[:, :, -1]
    return uf, vf, wf


def face_divergence(uf, vf, wf, dx, dy, dz):
    return ((uf[1:] - uf[:-1]) / dx +
            (vf[:, 1:] - vf[:, :-1]) / dy +
            (wf[:, :, 1:] - wf[:, :, :-1]) / dz)


def vof_step(phi, uf, vf, wf, dt, dx, dy, dz, compression: float = 0.5,
             max_co=None):
    """One passive VOF step (walls, no in/outflow).

    max_co, when set, sub-cycles the VOF equation so the interface Courant
    number stays at or below it (Fluent's multiphase panel default is 0.25).
    See vof.advect_vof for what that changes.
    """
    return advect_vof(phi, uf, vf, wf, dt, dx, dy, dz,
                      compression=compression, boundary="wall", max_co=max_co)


def interface_from_temperature(T, solidus: float, width: float):
    """A one-cell thick indicator from the temperature field."""
    return np.clip((T - solidus) / width + 0.5, 0.0, 1.0)
