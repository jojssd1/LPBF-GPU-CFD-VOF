"""Hysing (2006) tangential-split implicit surface tension.

WHY THIS AND NOT POPINET
    Popinet linearises kappa(phi), which needs dkappa/dphi.  That Jacobian has a
    positive part covering 23% of the interface band (concentrated in 14 of 480
    columns, where kappa spikes), and clamping it away costs 50% of its magnitude,
    so the modified operator is indefinite.  Hysing never differentiates kappa:

        f = sigma * kappa * n * delta = sigma * delta * dt/ds
        => f_impl = sigma * delta * dt * d^2u/ds^2          (linearised)

    i.e. the implicitly treated term is a SURFACE LAPLACIAN OF THE VELOCITY, and
    the only input is the interface geometry.

FORMULATION
        (1 - c * Lap_s) u^{n+1} = u*
        c = sigma * dt^2 / (rho * ds)

    with sqrt(c) ~ the cell size, so it damps k ~ 1/dx and leaves the resolved
    modes almost untouched.  Lap_s is SPD-negative, so (1 - c Lap_s) is SPD: the
    existing PCG solves it with no new machinery.
"""
from __future__ import annotations
import numpy as np


def helmholtz_coefficient(sigma, dt, rho, ds):
    """c = sigma dt^2 / (rho ds)  [m^2]; sqrt(c) is the damping length."""
    return sigma*dt*dt/(rho*ds)


def damp_factor(c, k):
    """Amplification of a mode k under (1 - c Lap):  1/(1 + c k^2)."""
    return 1.0/(1.0 + c*k*k)


def apply_implicit_capillary(u_face_components, phi3, sigma, dt, rho_l, rho_g, h, dy,
                             n_pcg=60, rtol=1e-10):
    """One Helmholtz pass on the interface NORMAL velocity.

    u_face_components is (ux, uy, uz) MAC arrays.  Only the z component (the normal
    for a gentle free surface) is smoothed; the operator is diagonal in the bulk so
    the bulk velocity is untouched.

    Returns the corrected component tuple and the c used.
    """
    ux, uy, uz = (np.array(c, dtype=float) for c in u_face_components)
    nx, ny, nz1 = uz.shape
    c = helmholtz_coefficient(sigma, dt, rho_l, h)
    # interface mask per column: is there partial volume anywhere in the column?
    band = ((phi3 > 0.02) & (phi3 < 0.98)).any(axis=2)          # (nx, ny)
    if not band.any():
        return (ux, uy, uz), c
    # The interface is NOT the top of the grid: find, per column, the z-FACE where
    # phi crosses 0.5.  Damping a fixed top index (nz-2) misses the interface
    # entirely - that bug made the first Hysing run alter nothing.
    above = phi3 > 0.5                                  # (nx, ny, nzf)
    first_gas = np.argmax(~above, axis=2)               # first k with phi <= 0.5
    kif = np.clip(first_gas, 1, above.shape[2] - 1)     # the face between k-1 and k
    ii = np.arange(nx)[:, None]
    jj = np.arange(ny)[None, :]
    un = uz[:, :, kif[..., None]].reshape(nx, ny) if False else uz[ii, jj, kif].copy()
    u0 = un.copy()
    b = u0.copy()
    # Jacobi-preconditioned CG on (I - c L) un = b over the band columns
    def lap(v):
        out = np.zeros_like(v)
        out[1:-1, 1:-1] = ((v[2:, 1:-1] + v[:-2, 1:-1] + v[1:-1, 2:] + v[1:-1, :-2]
                            - 4.0*v[1:-1, 1:-1])/(h*h))
        return out
    x = u0.copy()
    r = b - (x - c*lap(x))
    p = r.copy()
    rs = float((r*r)[band].sum())
    bnorm = float((b*b)[band].sum())**0.5 or 1.0
    for _ in range(n_pcg):
        Ap = p - c*lap(p)
        pAp = float((p*Ap)[band].sum())
        if abs(pAp) < 1e-300:
            break
        al = rs/pAp
        x = x + al*p
        r = r - al*Ap
        rs_new = float((r*r)[band].sum())
        if rs_new**0.5/bnorm < rtol:
            break
        p = r + (rs_new/rs)*p
        rs = rs_new
    uz = uz.copy()
    uz[ii, jj, kif] = x
    return (ux, uy, uz), c


def _selftest():
    ok = True
    sigma, rho, h = 1.52, 4400.0, 5e-6
    print("%-10s %12s %12s %14s %14s" % ("dt[us]", "c [m^2]", "sqrt(c) um", "damp@1/dx", "damp@phys"))
    for dt in (0.5e-6, 0.25e-6, 0.125e-6, 0.02e-6):
        c = helmholtz_coefficient(sigma, dt, rho, h)
        k_grid = np.pi/h
        k_phys = 2*np.pi/160e-6
        dg, dp = damp_factor(c, k_grid), damp_factor(c, k_phys)
        print("%-10.3f %12.4e %12.4f %14.4f %14.4f" %
              (dt*1e6, c, np.sqrt(c)*1e6, dg, dp))
        # H3: the PHYSICAL mode must stay above 0.9 at the working dt
        if dt == 0.5e-6:
            ok &= dp > 0.90
            ok &= dg < 0.60
    # H2: as dt -> 0 the correction vanishes
    c_small = helmholtz_coefficient(sigma, 1e-9, rho, h)
    print()
    # H2: the damping length must collapse well below a cell as dt -> 0
    print("H2 (dt=1 ns): c = %.3e, sqrt(c) = %.2e m = %.4f cell  => %s"
          % (c_small, np.sqrt(c_small), np.sqrt(c_small)/h,
             "PASS" if np.sqrt(c_small) < h/10 else "FAIL"))
    ok &= np.sqrt(c_small) < h/10
    print("H3 (physical mode > 0.90) and grid mode < 0.60 at dt=0.5 us:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(_selftest())
