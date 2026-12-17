"""Static droplet with a curvature computed from a real phi field.

The goal's P2 acceptance asks for exactly this: a non-uniform kappa taken from
the curvature module, not the trivial constant-kappa case (where sigma*kappa*grad
phi is an exact gradient and the projection cancels it by construction).

The interface is a tanh profile 3 cells wide.  A one-cell step makes the
divergence-of-normal estimator overpredict kappa by 4.6x; with the smooth
profile it is accurate to 1.3%.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.curvature import curvature_from_normal_divergence   # noqa: E402
from lpbf_ops.faces import build_uniform                            # noqa: E402
from lpbf_ops.step_fs import free_surface_step                      # noqa: E402
from lpbf_ops.step_vof import vof_step                              # noqa: E402
from lpbf_ops.viscous import uniform_geometry                       # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def main():
    ok = True
    n, R, hg = 40, 10.0, 1e-6
    sig, rho_l, rho_g, mu = 1.52, 4400.0, 44.0, 4.03e-3
    Rphys = R * hg
    mesh = build_uniform(n, n, n, hg, hg, hg)
    geom = uniform_geometry(mesh)
    x = (np.arange(n) + 0.5 - n / 2.0) * hg
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt(X * X + Y * Y + Z * Z)
    phi3 = 0.5 * (1.0 - np.tanh((r - Rphys) / (1.5 * hg)))

    kap = curvature_from_normal_divergence(phi3, hg, hg, hg, smooth=2)
    core = np.abs(r - Rphys) < 2 * hg
    ratio = kap[core].mean() / (2.0 / Rphys)
    ok &= report("curvature from a real phi field", abs(ratio - 1.0) < 0.03,
                 "kappa %.3e vs 2/R %.3e (%.1f%%)"
                 % (kap[core].mean(), 2.0 / Rphys, 100 * abs(ratio - 1)))

    dt = 0.3 * np.sqrt(rho_l * hg ** 3 / (2 * np.pi * sig))
    phi = phi3.ravel()
    V0 = phi.sum()
    p3 = phi3.copy()
    vel = tuple(np.zeros(s) for s in ((n + 1, n, n), (n, n + 1, n), (n, n, n + 1)))

    def radius(f):
        m = f > 0.5
        return (3 * m.sum() * hg ** 3 / (4 * np.pi)) ** (1.0 / 3.0) if m.any() else np.nan

    r0 = radius(p3)
    for i in range(200):
        kp = curvature_from_normal_divergence(p3, hg, hg, hg, smooth=2).ravel()
        # This is a pure balanced-force test at a Brackbill-safe dt: opt out of
        # the new default Hysing capillary viscosity so dt*sigma*k is not damped.
        vel, pp, info = free_surface_step(mesh, phi, kp, vel, dt, geom, rho_l, rho_g, mu, sig,
                                          capillary_theta=0.0)
        phi = vof_step(p3, vel[0], vel[1], vel[2], dt, hg, hg, hg, compression=0.5).ravel()
        p3 = phi.reshape(n, n, n)

    dp = pp.max() - pp.min()
    dp_ref = 2 * sig / Rphys
    ok &= report("Laplace pressure within 5%", abs(dp - dp_ref) / dp_ref < 0.05,
                 "%.1f vs %.1f kPa (%.1f%%)" % (dp / 1e3, dp_ref / 1e3,
                                                100 * abs(dp - dp_ref) / dp_ref))

    umax = max(np.abs(a).max() for a in vel)
    ok &= report("spurious current is small", umax * mu / sig < 0.05,
                 "u_max %.2f m/s, u mu/sigma = %.3f" % (umax, umax * mu / sig))

    ok &= report("the droplet does not drift", abs(radius(p3) - r0) / r0 < 0.01,
                 "R %.3f -> %.3f um" % (r0 * 1e6, radius(p3) * 1e6))
    ok &= report("volume conserved", abs(phi.sum() / V0 - 1.0) < 1e-12,
                 "drift %.1e" % abs(phi.sum() / V0 - 1.0))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
