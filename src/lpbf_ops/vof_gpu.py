"""GPU VOF transport (cuPy), same semantice as the CPU operator.

The scheme is the unsplit three-dimensional flux divergence of vof.py.  It is
vectorised with cuPy array operations rather than a hand written kernel: the
algorithm is a handful of element-wise passes over two face sweeps, which maps
onto the GPU without any control flow, and staying with array operations keeps
the CPU and GPU paths identical line for line - that is what makes the parity
check meaningful.

The normalisation of the compressive flux (one scalar per sweep) needs a global
reduction, which is the only serial point in the operator.
"""
from __future__ import annotations

import numpy as np

from .vof import interface_normal, vof_substeps  # CPU reference / shared sub-cycle rule


def _xp(a):
    import cupy as cp
    return cp.asarray(a)


def advect_vof_gpu(fl, uf, vf, wf, dt, dx, dy, dz, compression=0.0, boundary="wall",
                   max_co=None):
    """GPU counterpart of vof.advect_vof (same signature, cupy in / numpy out).

    max_co uses the SAME sub-cycle rule as the CPU path (vof.vof_substeps), so
    the CPU/GPU parity check stays meaningful with sub-cycling on.
    """
    import cupy as cp

    if max_co and max_co > 0:
        n = vof_substeps(uf, vf, wf, dt, dx, dy, dz, max_co)
        if n > 1:
            out = np.asarray(fl, dtype=float)
            sub = float(dt)/n
            for _ in range(n):
                out = advect_vof_gpu(out, uf, vf, wf, sub, dx, dy, dz,
                                     compression=compression, boundary=boundary)
            return np.clip(out, 0.0, 1.0)

    f = cp.asarray(fl, dtype=cp.float64)
    u = cp.asarray(uf, dtype=cp.float64)
    v = cp.asarray(vf, dtype=cp.float64)
    w = cp.asarray(wf, dtype=cp.float64)
    nx, ny, nz = f.shape

    def adv_flux(f, u, axis):
        uu = cp.moveaxis(u, axis, 0)
        ff = cp.moveaxis(f, axis, 0)
        up = cp.empty_like(uu)
        up[1:-1] = cp.where(uu[1:-1] > 0.0, ff[:-1], ff[1:])
        up[0] = ff[0]
        up[-1] = ff[-1]
        flux = uu * up
        if boundary == "periodic":
            flux[0] = flux[-1]
        else:
            flux[0] = cp.where(uu[0] < 0.0, flux[0], 0.0)
            flux[-1] = cp.where(uu[-1] > 0.0, flux[-1], 0.0)
        return cp.moveaxis(flux, 0, axis)

    def div(fx, fy, fz):
        return ((fx[1:] - fx[:-1]) / dx + (fy[:, 1:] - fy[:, :-1]) / dy
                + (fz[:, :, 1:] - fz[:, :, :-1]) / dz)

    phi_a = f - dt * div(adv_flux(f, u, 0), adv_flux(f, v, 1), adv_flux(f, w, 2))

    if compression <= 0.0:
        return cp.asnumpy(cp.clip(phi_a, 0.0, 1.0))

    gx = cp.zeros_like(f); gy = cp.zeros_like(f); gz = cp.zeros_like(f)
    gx[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx)
    gy[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2.0 * dy)
    gz[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * dz)
    mag = cp.sqrt(gx * gx + gy * gy + gz * gz)
    safe = cp.where(mag > 1e-14, mag, 1.0)
    n = [gx / safe, gy / safe, gz / safe]

    def comp_flux(f, u, axis):
        uu = cp.moveaxis(u, axis, 0)
        ff = cp.moveaxis(f, axis, 0)
        nn = cp.moveaxis(n[axis], axis, 0)
        up = cp.empty_like(uu)
        up[1:-1] = cp.where(uu[1:-1] > 0.0, ff[:-1], ff[1:])
        up[0] = ff[0]
        up[-1] = ff[-1]
        nf = cp.zeros_like(uu)
        nf[1:-1] = 0.5 * (nn[1:] + nn[:-1])
        flux = compression * cp.abs(uu) * nf * up * (1.0 - up)
        if boundary == "periodic":
            flux[0] = flux[-1]
        else:
            flux[0] = 0.0
            flux[-1] = 0.0
        return cp.moveaxis(flux, 0, axis)

    d_comp = -dt * div(comp_flux(f, u, 0), comp_flux(f, v, 1), comp_flux(f, w, 2))
    tiny = 1e-12
    up_lim = cp.where(d_comp > tiny, (1.0 - phi_a) / cp.maximum(d_comp, tiny), 1.0)
    lo_lim = cp.where(d_comp < -tiny, phi_a / cp.maximum(-d_comp, tiny), 1.0)
    lam = float(cp.clip(cp.minimum(up_lim.min(), lo_lim.min()), 0.0, 1.0).get())
    return cp.asnumpy(cp.clip(phi_a + lam * d_comp, 0.0, 1.0))


def available() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False
