"""Capillary response: a static bump must oscillate and decay.

This is the check that decides whether the capillary force actually reaches the
flow.  A 2 um bump with a 100 um wavelength has sigma*kappa ~ 600 Pa, far above
any driving stress in the LPBF cases, so it has to move.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.curvature import curvature_lsq, smooth_kappa       # noqa: E402
from lpbf_ops.faces import build_uniform                          # noqa: E402
from lpbf_ops.step_fs import free_surface_step                    # noqa: E402
from lpbf_ops.step_vof import vof_step                            # noqa: E402
from lpbf_ops.viscous import uniform_geometry                     # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(50) + detail)
    return ok


def main():
    ok = True
    nx, ny, nz = 80, 8, 48
    h, dy, H = 2e-6, 2e-6, 32e-6
    A0, lam = 2e-6, 100e-6
    sigma, rho_l, mu = 1.52, 4400.0, 4.03e-3
    dt, steps = 0.03e-6, 900
    k = 2 * np.pi / lam
    T_theory = 2 * np.pi / np.sqrt(sigma * k ** 3 / rho_l)

    mesh = build_uniform(nx, ny, nz, h, dy, h)
    geom = uniform_geometry(mesh)
    x = (np.arange(nx) + 0.5) * h
    eta = A0 * np.cos(k * x)
    z = (np.arange(nz) + 0.5) * h
    phi3 = np.clip(0.5 - (z[None, None, :] - (H + eta)[:, None, None]) / h, 0.0, 1.0)
    phi3 = np.broadcast_to(phi3, (nx, ny, nz)).copy()
    phi = phi3.ravel()
    V0 = phi.sum()
    vel = tuple(np.zeros(s) for s in ((nx + 1, ny, nz), (nx, ny + 1, nz), (nx, ny, nz + 1)))

    ts, As = [], []
    for n in range(steps):
        kap3 = np.repeat(smooth_kappa(curvature_lsq(phi3, h, dy, h), 1)[:, :, None],
                         nz, axis=2).ravel()
        vel, p3, info = free_surface_step(mesh, phi, kap3, vel, dt, geom, rho_l, 44.0, mu, sigma)
        phi = vof_step(phi3, vel[0], vel[1], vel[2], dt, h, dy, h, compression=0.5).ravel()
        phi3 = phi.reshape(nx, ny, nz)
        if (n + 1) % 15 == 0:
            hgt = phi3.sum(axis=2)[:, 0] * h - H
            F = np.abs(np.fft.rfft(hgt)) / nx * 2
            ts.append((n + 1) * dt)
            As.append(F[1])

    ts, As = np.array(ts), np.array(As)
    ok &= report("the bump moves at all", As.min() < 0.5 * A0 * 1e0,
                 "A: %.2f -> min %.2f um" % (As[0] * 1e6, As.min() * 1e6))

    # first minimum then first maximum give half a period
    i_min = int(np.argmin(As))
    if i_min < len(As) - 2:
        seg = As[i_min:]
        i_max = i_min + int(np.argmax(seg))
        T_meas = 2 * (ts[i_max] - ts[i_min])
        err = abs(T_meas - T_theory) / T_theory
        ok &= report("oscillation period", err < 0.45,
                     "%.1f us vs theory %.1f us (%.0f%%)" % (T_meas * 1e6, T_theory * 1e6,
                                                              100 * err))
    else:
        ok &= report("oscillation period", False, "no minimum found")

    ok &= report("volume conserved", abs(phi.sum() / V0 - 1.0) < 1e-9,
                 "V/V0 = %.9f" % (phi.sum() / V0))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
