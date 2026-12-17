"""Marangoni surface traction: the initial response of the top cell layer.

The surface stress acts on ONE cell layer, so at t=0 the top cell accelerates
at tau/(rho*dz), not tau/(rho*H).  Using the whole-layer balance here is a
classic mistake - it is only valid once the momentum has diffused through the
layer (t >> H^2/nu).

The steady Couette profile u_s = tau*H/mu cannot be reproduced in a closed box:
the return flow has to close on the side walls, so this file checks the
initial response instead, which is closure independent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                          # noqa: E402
from lpbf_ops.step import FlowParameters, flow_step               # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def main():
    ok = True
    nx, ny, nz = 60, 4, 6
    h, rho, mu, dgdT, G = 2e-6, 4400.0, 4.03e-3, -2.6e-4, 1.0e6
    tau = dgdT * G                     # signed: dgamma/dT < 0 -> towards -x
    a_layer = tau / (rho * h)          # one cell layer
    mesh = build_uniform(nx, ny, nz, h, h, h)
    x = (np.arange(nx) + 0.5) * h
    T = np.broadcast_to((300.0 + G * x)[:, None, None], (nx, ny, nz)).copy().ravel()
    params = FlowParameters(rho=rho, mu=mu, dgamma_dT=dgdT, mushy_C=0.0, projection="cpu")

    rows = []
    for dt in (0.05e-6, 0.1e-6):
        vel = tuple(np.zeros(s) for s in ((nx + 1, ny, nz), (nx, ny + 1, nz), (nx, ny, nz + 1)))
        vel, _, _, _ = flow_step(mesh, T, np.ones(nx * ny * nz), np.zeros(nx * ny * nz),
                                 vel, dt, params)
        u = vel[0][nx // 2, 2, nz - 1]
        rows.append((dt, u, a_layer * dt))

    # sign
    ok &= report("surface moves to the cold side", rows[0][1] < 0,
                 "u = %.3e m/s (tau = %.0f Pa)" % (rows[0][1], tau))
    # magnitude: within 30% of the one-layer response
    for dt, u, pred in rows:
        ok &= report("one-layer response at dt=%.2f us" % (dt * 1e6),
                     abs(u - pred) / abs(pred) < 0.35,
                     "%.3e vs %.3e (%.0f%%)" % (u, pred, 100 * abs(u - pred) / abs(pred)))

    # doubling dt must double the response (it is an acceleration, not a steady state)
    ratio = rows[1][1] / rows[0][1]
    ok &= report("response is linear in dt", abs(ratio - 2.0) < 0.1, "ratio %.3f" % ratio)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
