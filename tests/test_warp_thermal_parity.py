# -*- coding: utf-8 -*-
"""CPU vs Warp FP64 parity for thermal conduction substepping and upwind enthalpy advection."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.operators import advect_upwind, laplacian
from lpbf_ops.step import pack_faces
from lpbf_ops.viscous import uniform_geometry
from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.thermal_warp import (WARP_AVAILABLE, advect_upwind_warp,
                                   thermal_conduction_warp)


def test_thermal_warp_parity():
    if not WARP_AVAILABLE:
        return
    nx, ny, nz = 10, 8, 6
    dx = dy = dz = 5e-6
    dt = 1e-7
    cell_vol = dx * dy * dz
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    geom = uniform_geometry(mesh)
    mat = TC4MaterialCard()
    rng = np.random.default_rng(55)
    T3 = 300.0 + 2500.0 * rng.uniform(0.0, 1.0, (nx, ny, nz))
    phi3 = rng.uniform(0.1, 1.0, (nx, ny, nz))
    H3 = mat.enthalpy_from_temperature(T3)
    k_cell = mat.conductivity(T3) * np.clip(phi3, 0.02, 1.0)
    q_laser = rng.uniform(0.0, 1e14, (nx, ny, nz)).ravel()
    n_sub = 3
    dt_c = dt / n_sub

    # CPU reference conduction
    k_flat = k_cell.ravel()
    k_face = 2.0 * k_flat[mesh.left] * k_flat[mesh.right] / np.maximum(
        k_flat[mesh.left] + k_flat[mesh.right], 1e-30)
    L_mat = laplacian(mesh, mobility=k_face)
    for bot_T in (None, 300.0):
        Hc = H3.ravel().copy()
        Tc = T3.ravel().copy()
        for _ in range(n_sub):
            qc = -(L_mat @ Tc) / cell_vol
            if bot_T is not None:
                qb = np.zeros((nx, ny, nz), dtype=float)
                qb[:, :, 0] = 2.0 * k_cell[:, :, 0] * (bot_T - Tc.reshape(nx, ny, nz)[:, :, 0]) / (dz * dz)
                qc = qc + qb.ravel()
            Hc = Hc + dt_c * (qc + q_laser)
            if n_sub > 1:
                Tc = mat.temperature_from_enthalpy(Hc)
        Hg = thermal_conduction_warp(T3, H3, k_cell, q_laser, dx, dy, dz, dt, n_sub,
                                     mat._H_grid, mat._T_grid, bottom_temperature_K=bot_T)
        rel = float(np.max(np.abs(Hc - Hg))) / max(float(np.max(np.abs(Hc))), 1e-30)
        assert rel < 1e-12, (bot_T, rel)

    # Upwind advection parity
    u = (
        rng.normal(0.0, 0.4, (nx + 1, ny, nz)),
        rng.normal(0.0, 0.4, (nx, ny + 1, nz)),
        rng.normal(0.0, 0.4, (nx, ny, nz + 1)),
    )
    u[0][0, :, :] = 0.0; u[0][-1, :, :] = 0.0
    u[1][:, 0, :] = 0.0; u[1][:, -1, :] = 0.0
    u[2][:, :, 0] = 0.0; u[2][:, :, -1] = 0.0
    u_flat = pack_faces(mesh, u, geom)
    Hc2 = H3.ravel().copy()
    for _ in range(2):
        Hc2, _ = advect_upwind(mesh, Hc2, u_flat, dt / 2.0)
    Hg2 = advect_upwind_warp(H3.ravel(), u, (nx, ny, nz), dx, dy, dz, dt, 2)
    rel2 = float(np.max(np.abs(Hc2 - Hg2))) / max(float(np.max(np.abs(Hc2))), 1e-30)
    assert rel2 < 1e-12, rel2


def main() -> int:
    if WARP_AVAILABLE:
        test_thermal_warp_parity()
    print("WARP THERMAL PARITY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
