# -*- coding: utf-8 -*-
"""CPU vs Warp FP64 parity for matrix-free implicit viscous predictor."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.viscous import viscous_predict
from lpbf_ops.viscous_warp import WARP_AVAILABLE, viscous_predict_warp


def test_viscous_warp_parity():
    if not WARP_AVAILABLE:
        return
    nx, ny, nz = 10, 8, 6
    dx = dy = dz = 5e-6
    dt = 1e-7
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    rng = np.random.default_rng(123)
    phi = rng.uniform(0.0, 1.0, (nx, ny, nz))
    rho = 4405.0 * phi + 44.05 * (1.0 - phi)
    mu = 4.03e-3 * phi + 1.8e-5 * (1.0 - phi)
    drag_face = rng.uniform(0.0, 1e8, mesh.n_faces)
    u0 = (
        rng.normal(0.0, 0.5, (nx + 1, ny, nz)),
        rng.normal(0.0, 0.5, (nx, ny + 1, nz)),
        rng.normal(0.0, 0.5, (nx, ny, nz + 1)),
    )
    # Zero wall faces to match MAC convention
    u0[0][0, :, :] = 0.0; u0[0][-1, :, :] = 0.0
    u0[1][:, 0, :] = 0.0; u0[1][:, -1, :] = 0.0
    u0[2][:, :, 0] = 0.0; u0[2][:, :, -1] = 0.0

    for free_top in (False, True):
        for sym in (None, (1, -1)):
            uc, _ = viscous_predict(mesh, u0, dt, rho, mu, rtol=1e-12,
                                    drag_face=drag_face, free_top=free_top, symmetry=sym)
            ug, _ = viscous_predict_warp(mesh, u0, dt, rho, mu, rtol=1e-12,
                                         drag_face=drag_face, free_top=free_top, symmetry=sym)
            for ax in range(3):
                scale = max(float(np.max(np.abs(uc[ax]))), 1e-30)
                rel = float(np.max(np.abs(uc[ax] - ug[ax]))) / scale
                assert rel < 1e-11, (free_top, sym, ax, rel)


def main() -> int:
    if WARP_AVAILABLE:
        test_viscous_warp_parity()
    print("WARP VISCOUS PARITY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
