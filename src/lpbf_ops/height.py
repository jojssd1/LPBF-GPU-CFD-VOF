"""Height-field free surface: analytic curvature and kinematical advance.

The VOF interface is a two-cell diffuse band, so its curvature fails exactly where
the surface is steep: a P300 run reached kappa = 5e4 1/m (radius 20 um) on a 5 um
grid, i.e. kappa*h = 0.25, and the capillary response became grid dependent.

A single-valued height field has no such limit:

    kappa = -div( grad h / sqrt(1 + |grad h|^2) )

is exact for any slope, the volume is int(h) by construction, and the surface has
no smeared band to reconstruct.
"""
from __future__ import annotations

import numpy as np


def _pad(f, n=1):
    return np.pad(f, n, mode="edge")


def gradient_height(h, dx, dy):
    """(dh/dx, dh/dy) by central differences, edge padded."""
    hp = _pad(np.asarray(h, dtype=float))
    gx = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx)
    gy = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dy)
    return gx, gy


def curvature_height(h, dx, dy):
    """Mean curvature kappa = -div( grad h / sqrt(1 + |grad h|^2) ).

    Positive where the surface is convex upward (a dome), matching the
    convention p_liquid - p_gas = +sigma*kappa.
    """
    gx, gy = gradient_height(h, dx, dy)
    s = np.sqrt(1.0 + gx * gx + gy * gy)
    nx, ny = gx / s, gy / s
    nx = _pad(nx); ny = _pad(ny)
    dnx = (nx[2:, 1:-1] - nx[:-2, 1:-1]) / (2.0 * dx)
    dny = (ny[1:-1, 2:] - ny[1:-1, :-2]) / (2.0 * dy)
    return -(dnx + dny)


def advance_height(h, ubar, vbar, w_s, dt, dx, dy):
    """One explicit step of dh/dt + div(ubar*h) = w_s, in FLUX form.

    The flux difference telescopes, so int(h) changes only through the domain
    boundary; a non-flux (advective) form leaks volume at the edges because the
    edge-padded gradient there is zero.  ubar/vbar are the DEPTH-AVERAGED
    velocities of column, w_s the vertical velocity at the surface.
    """
    h = np.asarray(h, dtype=float)
    u = np.asarray(ubar, dtype=float)
    v = np.asarray(vbar, dtype=float)
    fx = np.zeros((h.shape[0] + 1, h.shape[1]))
    fy = np.zeros((h.shape[0], h.shape[1] + 1))

    # x faces: upwind, zero flux where the domain is closed
    uf = 0.5 * (u[1:, :] + u[:-1, :])
    f_faces = np.where(uf > 0.0, uf * h[:-1, :], uf * h[1:, :])
    fx[1:-1, :] = f_faces
    vf = 0.5 * (v[:, 1:] + v[:, :-1])
    g_faces = np.where(vf > 0.0, vf * h[:, :-1], vf * h[:, 1:])
    fy[:, 1:-1] = g_faces

    div = (fx[1:, :] - fx[:-1, :]) / dx + (fy[:, 1:] - fy[:, :-1]) / dy
    return h - dt * div + dt * np.asarray(w_s, dtype=float)


def volume(h, dx, dy):
    return float(np.asarray(h, dtype=float).sum()) * dx * dy


def interface_mask(h, z_centers):
    """Boolean mask of the cells the surface passes through.

    z_centers is a 1-D array of cell-centre heights; a column is "surface" where
    h lies between the centre of this cell and the next one up.
    """
    h = np.asarray(h, dtype=float)
    z = np.asarray(z_centers, dtype=float)
    dz = z[1] - z[0]
    k = np.clip(np.searchsorted(z, h) - 1, 0, len(z) - 2)
    frac = np.clip((h - z[k]) / dz, 0.0, 1.0)
    m = np.zeros((h.shape[0], h.shape[1], len(z)), dtype=bool)
    ii, jj = np.meshgrid(np.arange(h.shape[0]), np.arange(h.shape[1]), indexing="ij")
    m[ii, jj, k] = True
    return m, frac, k


def channel_marangoni(nz, h, tau, mu):
    """Steady shear-driven channel: no-slip wall, surface traction tau, zero net flux.

    A closed pool cannot have a net flux, and the return flow removes three quarters
    of the open-channel surface velocity.  The exact solution is

        u(z) = (3 tau / (4 mu h)) z^2 - (tau / (2 mu)) z
        u_s  = tau h / (4 mu),   tau_wall = -tau / 2,   dp/dx = 3 tau / (2 h)

    Comparing u_s against tau*h/mu (the open-channel value) would have looked like a
    75% model error.

    Returns (u on the faces, dp/dx, dz).
    """
    dz = h / nz
    n = nz + 2
    A = np.zeros((n, n))
    b = np.zeros(n)
    A[0, 0] = 1.0
    for j in range(1, nz):
        A[j, j-1] += mu / dz**2
        A[j, j] += -2.0 * mu / dz**2
        A[j, j+1] += mu / dz**2
        A[j, n-1] = -1.0
    A[nz, nz-1] = -mu / dz
    A[nz, nz] = mu / dz
    b[nz] = tau
    A[n-1, 0] = 0.5 * dz
    A[n-1, 1:nz] = dz
    A[n-1, nz] = 0.5 * dz
    sol = np.linalg.solve(A, b)
    # unknowns are [u_0 .. u_nz, dp/dx]; the gradient is the LAST entry
    return sol[:nz+1], sol[nz+1], dz
