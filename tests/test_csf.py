"""CSF surface force: the balanced-force identity and the Laplace pressure."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.csf import (csf_acceleration, csf_force, curvature_on_faces,   # noqa: E402
                          laplace_pressure, spurious_current_ratio)
from lpbf_ops.faces import build_uniform                                       # noqa: E402
from lpbf_ops.operators import divergence, gradient, project                   # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    ok = True
    n, h = 16, 1.0
    mesh = build_uniform(n, n, n, h, h, h)
    rng = np.random.default_rng(0)
    phi = rng.random(n ** 3)
    sigma = 1.52
    kappa = 1.25e5

    # 1. constant kappa: the force IS the gradient of sigma*kappa*phi, exactly.
    #    That is what makes the pressure projection cancel it at rest.
    f = csf_force(mesh, phi, np.full(phi.size, kappa), sigma)
    g = gradient(mesh, sigma * kappa * phi)
    err = np.abs(f - g).max() / max(np.abs(g).max(), 1e-30)
    ok &= report("balanced force = grad(sigma kappa phi)", err < 1e-14,
                 "relative %.1e" % err)

    # 2. acceleration is the force over rho
    rho = 4400.0
    a = csf_acceleration(mesh, phi, np.full(phi.size, kappa), sigma, rho)
    ok &= report("acceleration = force / rho", np.abs(a - f / rho).max() < 1e-18,
                 "max diff %.1e" % np.abs(a - f / rho).max())

    # 3. no force where phi is uniform
    flat = np.full(phi.size, 0.5)
    f0 = csf_force(mesh, flat, np.full(phi.size, kappa), sigma)
    ok &= report("no force in a uniform field", np.abs(f0).max() == 0.0,
                 "max |f| = %.1e" % np.abs(f0).max())

    # 4. a constant kappa field is exactly balanced by p = sigma*kappa:
    #    the projection must leave a still fluid still.
    u = np.zeros(mesh.n_faces)
    dt = 1e-7
    for _ in range(20):
        u = u + dt * a
        u, p, _ = project(mesh, u, dt, rtol=1e-13)
    umax = np.abs(u).max()
    ok &= report("still fluid stays still", umax < 1e-9 * sigma / rho,
                 "u_max = %.2e m/s" % umax)

    # 5. curvature on faces averages the two neighbours
    kc = np.arange(phi.size, dtype=float)
    kf = curvature_on_faces(mesh, kc)
    ok &= report("face curvature is the neighbour mean",
                 np.abs(kf - 0.5 * (kc[mesh.left] + kc[mesh.right])).max() == 0.0,
                 "exact")

    # 6. Laplace pressure and the spurious-current scale
    ok &= report("laplace pressure 2 sigma / R",
                 abs(laplace_pressure(1.52, 16e-6) - 190000.0) < 1.0,
                 "%.1f kPa" % (laplace_pressure(1.52, 16e-6) / 1e3))
    r = spurious_current_ratio(1e-6, 1.52, 4.03e-3, 1e-6)
    ok &= report("spurious current ratio formula", abs(r - 1e-6 / (1.52 / 4.03e-3) * 1e-6) < 1e-20,
                 "%.2e" % r)

    # 7. the force must vanish when sigma is zero
    fz = csf_force(mesh, phi, np.full(phi.size, kappa), 0.0)
    ok &= report("zero sigma gives zero force", np.abs(fz).max() == 0.0,
                 "max |f| = %.1e" % np.abs(fz).max())

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
