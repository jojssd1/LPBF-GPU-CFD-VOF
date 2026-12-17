"""Conservative VOF transport with interface compression (unsplit).

    d(phi)/dt + div(u phi) + div(F_c) = 0

The update is a single three-dimensional flux divergence, never dimensionally
split.  That matters: with a split scheme each one-dimensional sweep sees a
non-zero 1D divergence even when the 3D field is solenoidal, and the resulting
local blows-up get removed by the [0, 1] clip - which silently destroys volume.
With one 3D divergence and a solenoidal u the update is a convex combination,
so it is bounded without clipping.

F_c = c |u| n phi (1 - phi) sharpens the interface; its magnitude is scaled by
a single factor so the total update stays in [0, 1].  A single factor keeps
every face flux single valued, hence exactly conservative.

Boundaries: "wall" (no flux through the box, the LPBF plate) or "periodic".
"""
from __future__ import annotations

import numpy as np


def vof_volume(fl, dx: float, dy: float, dz: float) -> float:
    return float(np.sum(fl)) * dx * dy * dz


def interface_normal(fl, dx: float, dy: float, dz: float):
    """Unit normal n = grad(phi)/|grad(phi)|, shape (3, nx, ny, nz); points into the liquid."""
    gx = np.zeros_like(fl, dtype=float)
    gy = np.zeros_like(fl, dtype=float)
    gz = np.zeros_like(fl, dtype=float)
    gx[1:-1] = (fl[2:] - fl[:-2]) / (2.0 * dx)
    gy[:, 1:-1] = (fl[:, 2:] - fl[:, :-2]) / (2.0 * dy)
    gz[:, :, 1:-1] = (fl[:, :, 2:] - fl[:, :, :-2]) / (2.0 * dz)
    mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    safe = np.where(mag > 1e-14, mag, 1.0)
    return np.stack([gx / safe, gy / safe, gz / safe]), mag


def _advective_flux(f, u, axis, boundary):
    """Face flux u * phi_upwind along one axis (arrays are n+1 long on that axis)."""
    ff = np.moveaxis(f, axis, 0)
    uu = np.moveaxis(u, axis, 0)
    up = np.empty_like(uu)
    up[1:-1] = np.where(uu[1:-1] > 0.0, ff[:-1], ff[1:])
    up[0] = ff[0]
    up[-1] = ff[-1]
    flux = uu * up
    if boundary == "periodic":
        flux[0] = flux[-1]
    else:
        flux[0] = np.where(uu[0] < 0.0, flux[0], 0.0)
        flux[-1] = np.where(uu[-1] > 0.0, flux[-1], 0.0)
    return np.moveaxis(flux, 0, axis)


def _compressive_flux(f, u, axis, normal, compression, boundary):
    ff = np.moveaxis(f, axis, 0)
    uu = np.moveaxis(u, axis, 0)
    nn = np.moveaxis(normal, axis, 0)
    up = np.empty_like(uu)
    up[1:-1] = np.where(uu[1:-1] > 0.0, ff[:-1], ff[1:])
    up[0] = ff[0]
    up[-1] = ff[-1]
    nf = np.zeros_like(uu)
    nf[1:-1] = 0.5 * (nn[1:] + nn[:-1])
    flux = compression * np.abs(uu) * nf * up * (1.0 - up)
    if boundary == "periodic":
        flux[0] = flux[-1]
    else:
        flux[0] = 0.0
        flux[-1] = 0.0
    return np.moveaxis(flux, 0, axis)


def _div(fx, fy, fz, dx, dy, dz):
    return ((fx[1:] - fx[:-1]) / dx +
            (fy[:, 1:] - fy[:, :-1]) / dy +
            (fz[:, :, 1:] - fz[:, :, :-1]) / dz)


def interface_courant(uf, vf, wf, dt, dx, dy, dz):
    """Per-axis interface Courant numbers |u_i| dt / h_i, and their maximum.

    This is the number Fluent's multiphase panel calls 库朗数 and keeps at or
    below 0.25 by sub-cycling the VOF equation.  We have no sub-cycling unless
    max_co is asked for, so this is also the diagnostic that says how far
    outside that envelope a step ran.
    """
    cx = float(np.abs(uf).max()) * float(dt) / float(dx)
    cy = float(np.abs(vf).max()) * float(dt) / float(dy)
    cz = float(np.abs(wf).max()) * float(dt) / float(dz)
    return {"x": cx, "y": cy, "z": cz, "max": max(cx, cy, cz)}


def vof_substeps(uf, vf, wf, dt, dx, dy, dz, max_co):
    """How many sub-steps the VOF equation needs to keep Co <= max_co.

    1 means "no sub-cycling needed".  max_co <= 0 or None disables it.
    """
    if not max_co or max_co <= 0:
        return 1
    co = interface_courant(uf, vf, wf, dt, dx, dy, dz)["max"]
    return int(np.ceil(co / float(max_co))) if co > float(max_co) else 1


def advect_vof(fl, uf, vf, wf, dt, dx, dy, dz, compression=0.0, boundary="wall",
               max_co=None):
    """One explicit conservative VOF step.

    max_co, when set, splits this into `vof_substeps` equal sub-steps so the
    per-axis interface Courant number never exceeds it.  The velocity is held
    FIXED across the sub-steps (the same thing Fluent's "子时间步长算法" does:
    it sub-cycles the VOF equation, not the momentum solve).

    WHAT IT ACTUALLY BUYES - measured, and the first draft of this docstring
    had it backwards:

      * BOUNDEDNESS / VOLUME.  Upwind is a convex combination only when
        Co <= 1.  Above that the step overshoots and the final clip destroys
        volume.  Measured on a random field at Co = 2: the single step loses
        2.33e-03 of the volume (1278 cells clipped), sub-cycling keeps it at
        1.79e-16 (0 cells clipped).  THAT is the point of the sub-cycling.

      * NOT SHARPNESS.  A first-order upwind flux has truncation viscosity
        |u|h/2*(1-Co), so splitting into N sub-steps gives (1-Co/N) > (1-Co):
        sub-cycling smears the interface MORE, not less.  Measured: total
        variation of a 2-cell slab goes 128 -> 74 when the step is split into
        8 sub-steps at Co = 2.  The interface band widens from 2 to 6 cells.

    So this is a stability/correctness guard for high-Co steps, not an
    accuracy upgrade.  On a run whose interface Courant number is already at
    or below max_co it is a strict no-op (vof_substeps returns 1).

    max_co defaults to None = the old single-step behaviour, so every existing
    caller and test is unaffected.
    """
    if max_co and max_co > 0:
        n = vof_substeps(uf, vf, wf, dt, dx, dy, dz, max_co)
        if n > 1:
            out = np.asarray(fl, dtype=float)
            sub = float(dt) / n
            for _ in range(n):
                out = advect_vof(out, uf, vf, wf, sub, dx, dy, dz,
                                 compression=compression, boundary=boundary)
            return np.clip(out, 0.0, 1.0)

    f = np.asarray(fl, dtype=float)
    nx, ny, nz = f.shape
    if uf.shape != (nx + 1, ny, nz) or vf.shape != (nx, ny + 1, nz) or wf.shape != (nx, ny, nz + 1):
        raise ValueError("face velocity shapes must be MAC")

    phi_a = f - dt * _div(_advective_flux(f, uf, 0, boundary),
                          _advective_flux(f, vf, 1, boundary),
                          _advective_flux(f, wf, 2, boundary),
                          dx, dy, dz)

    if compression <= 0.0:
        return np.clip(phi_a, 0.0, 1.0)

    n, _ = interface_normal(f, dx, dy, dz)
    d_comp = -dt * _div(_compressive_flux(f, uf, 0, n[0], compression, boundary),
                        _compressive_flux(f, vf, 1, n[1], compression, boundary),
                        _compressive_flux(f, wf, 2, n[2], compression, boundary),
                        dx, dy, dz)
    tiny = 1e-12
    up_lim = np.where(d_comp > tiny, (1.0 - phi_a) / np.maximum(d_comp, tiny), 1.0)
    lo_lim = np.where(d_comp < -tiny, phi_a / np.maximum(-d_comp, tiny), 1.0)
    lam = float(np.clip(min(up_lim.min(), lo_lim.min()), 0.0, 1.0))
    return np.clip(phi_a + lam * d_comp, 0.0, 1.0)


def sharpen_vof(phi, dx, dy, dz, c=0.10, passes=1):
    """Conservative anti-diffusion of the interface, in FLUX form.

        phi_tau + div[ c*dx * phi(1-phi) * n ] = 0,   n = grad(phi)/|grad(phi)|

    The divergence telescopes and the boundary faces carry no flux, so sum(phi)
    is conserved to round-off: the band is compressed by MOVING volume inside it,
    not by deleting it.  Clipping phi to 0/1 would shrink the band and destroy the
    volume too - which is why every check reports both numbers.

    c is CFL-like: one pass changes phi by O(c), so c <= 0.2 is stable.
    """
    p = np.asarray(phi, dtype=float).copy()
    for _ in range(max(1, int(passes))):
        pp = np.pad(p, 1, mode="edge")
        gx = (pp[2:, 1:-1, 1:-1] - pp[:-2, 1:-1, 1:-1]) / (2.0*dx)
        gy = (pp[1:-1, 2:, 1:-1] - pp[1:-1, :-2, 1:-1]) / (2.0*dy)
        gz = (pp[1:-1, 1:-1, 2:] - pp[1:-1, 1:-1, :-2]) / (2.0*dz)
        mag = np.sqrt(gx*gx + gy*gy + gz*gz)
        good = mag > 1e-30
        comp = []
        for g in (gx, gy, gz):
            v = np.zeros_like(g)
            np.divide(g, mag, out=v, where=good)
            comp.append(v)
        w = p * (1.0 - p)
        for axis, (nv, d, cc) in enumerate(zip(comp, (dx, dy, dz), (dx, dx, dx))):
            if p.shape[axis] < 3:
                continue          # a degenerate axis has no interiour faces
            f = w * nv
            face = 0.5 * (np.take(f, np.arange(f.shape[axis]-1), axis=axis)
                          + np.take(f, np.arange(1, f.shape[axis]), axis=axis))
            dd = np.zeros_like(p)
            n = p.shape[axis]
            # Full telescoping divergence: the two outer faces carry no flux, so
            # every cell including the boundary ones gets its share and sum(dd)=0
            # exactly.  Leaving the boundary cells out leaked 5e-5 of the volume.
            def sl(a, v):
                s = [slice(None)]*3
                s[a] = v
                return tuple(s)
            dd[sl(axis, slice(0, 1))] = np.take(face, [0], axis=axis) / d
            dd[sl(axis, slice(1, n-1))] = (
                np.take(face, np.arange(1, n-1), axis=axis)
                - np.take(face, np.arange(0, n-2), axis=axis)) / d
            dd[sl(axis, slice(n-1, n))] = -np.take(face, [face.shape[axis]-1], axis=axis) / d
            p = p - c * cc * dd
    return p
