"""Flow boundary conditions must match the thermal grid's symmetry (P0-2).

THE DEFECT THIS LOCKS
  runs/single_track.py builds the thermal grid with y_symmetry=True (clean_solver
  documents "symmetry plane is ymin"), but the free-surface path never told the
  viscous step about it.  The mirror plane therefore behaved as a NO-SLIP WALL,
  which kills the tangential surface velocity there - the very velocity the
  Marangoni traction drives.  The top of the gas layer was a wall too, and at
  nu_gas = 4.1e-7 m^2/s the 800 us diffusion length (26 um) is not small next to
  a 40 um gas layer.

  Measured on a 6x6x5 box with mu = 1 (a stress test that makes the effect
  obvious, not the production magnitudes):
      symmetry plane treated as a wall  -> 47.3% of the tangential velocity lost
      top treated as a wall             ->  a further 9.3% lost

  The tests assert the DIRECTION and the fact that the effect is real, not the
  exact percentages (those depend on mu, dt and the box).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops import build_uniform                    # noqa: E402
from lpbf_ops.viscous import viscous_predict          # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def setup(nx=6, ny=6, nz=5, h=1.0, mu=1.0, dt=1.0):
    mesh = build_uniform(nx, ny, nz, h, h, h)

    def ux_uniform(val=1.0):
        ux = np.full((nx + 1, ny, nz), val)
        ux[0] = 0.0
        ux[-1] = 0.0                     # no-slip at the x walls is correct
        return ux

    uy = np.zeros((nx, ny + 1, nz))
    uz = np.zeros((nx, ny, nz + 1))
    rho = np.ones((nx, ny, nz))
    return mesh, (ux_uniform(), uy, uz), dt, rho, mu


def run(symmetry, free_top):
    mesh, vel, dt, rho, mu = setup()
    pred, _ = viscous_predict(mesh, vel, dt, rho, mu, rtol=1e-12,
                              symmetry=symmetry, free_top=free_top)
    return np.asarray(pred[0])


def main():
    ok = True
    ux_wall = run(None, False)                # the old behaviour
    ux_sym = run((1, -1), False)              # mirror plane, wall top
    ux_free = run((1, -1), True)              # mirror plane, free top

    # y = 0 is the mirror plane; sample the tangential velocity there
    y0_wall = float(ux_wall[2, 0, 1:-1].mean())
    y0_sym = float(ux_sym[2, 0, 1:-1].mean())
    y0_free = float(ux_free[2, 0, 1:-1].mean())

    ok &= report("mirror plane keeps tangential flow", y0_sym > 1.2*y0_wall,
                 "sym %.4f vs wall %.4f  (+%.0f%%)"
                 % (y0_sym, y0_wall, 100*(y0_sym/y0_wall - 1)))
    ok &= report("free top keeps more than a wall top", y0_free > y0_sym,
                 "free %.4f vs wall-top %.4f  (+%.1f%%)"
                 % (y0_free, y0_sym, 100*(y0_free/y0_sym - 1)))

    # the x walls must stay no-slip in every configuration
    ok &= report("x walls stay no-slip",
                 bool(np.all(ux_sym[0] == 0.0) and np.all(ux_sym[-1] == 0.0)),
                 "ux[0] and ux[-1] identically zero")

    # normal velocity on the mirror plane: a symmetry plane has u_normal = 0 at
    # the plane, and the viscous step must keep the normal component's Dirichlet
    # term even when the tangential one is released (viscous.py keeps the
    # j == axis branch).  uy at j=0 is a boundary face and stays zero.
    mesh, vel, dt, rho, mu = setup()
    pred, _ = viscous_predict(mesh, vel, dt, rho, mu, rtol=1e-12,
                              symmetry=(1, -1), free_top=True)
    uy = np.asarray(pred[1])
    ok &= report("normal velocity stays zero on the mirror plane",
                 float(np.abs(uy[:, 0, :]).max()) == 0.0,
                 "max|uy(:,0,:)| = %.1e" % float(np.abs(uy[:, 0, :]).max()))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
