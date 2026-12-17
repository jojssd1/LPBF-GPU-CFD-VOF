#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for the 3 coupled-solver fixes:
1. Darcy drag mobility inside GFM & variable-density pressure projection.
2. Pure-gas face gating preventing 1/rho_gas parasitic amplification of smoothed CSF forces.
3. Fourier-number substepping preventing explicit 3-D thermal conduction blow-up.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import (CoupledLPBFConfig, TC4MaterialCard,
                                   coupled_free_surface_step)
from lpbf_ops.faces import build_uniform
from lpbf_ops.gfm import gfm_project
from lpbf_ops.raytrace_laser import RayTraceLaserParameters


def test_darcy_drag_blocks_solid_projection():
    nx, ny, nz = 8, 6, 6
    dx = 5e-6
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    rho_f = np.full(mesh.n_faces, 4405.0)
    u_star = np.zeros(mesh.n_faces)
    # Apply a strong pressure jump in the upper half while lower half is solid
    fc_z = 0.5 * (mesh.center[mesh.left, 2] + mesh.center[mesh.right, 2])
    drag_f = np.where(fc_z < 3.0 * dx, 1.0e14, 0.0)
    jump = np.where(np.abs(fc_z - 3.5 * dx) < 0.1 * dx, 1.0e5, 0.0)

    u_nodrag, _, _ = gfm_project(mesh, u_star, 1e-7, rho_f, jump, rtol=1e-12)
    u_drag, _, info = gfm_project(mesh, u_star, 1e-7, rho_f, jump, rtol=1e-12, drag_face=drag_f)

    solid_faces = drag_f > 0.0
    max_nodrag = float(np.abs(u_nodrag[solid_faces]).max())
    max_drag = float(np.abs(u_drag[solid_faces]).max())
    assert max_drag < 2e-3 * max_nodrag, f"Expected >1000x solid damping, got {max_drag} vs {max_nodrag}"
    assert info["div_linf"] * dx / max(max_nodrag, 1e-12) < 1e-10, f"Divergence not small: {info['div_linf']}"
    print(f"PASS darcy drag in GFM projection                    solid u: {max_nodrag:.3e} -> {max_drag:.3e}")


def test_gas_gate_and_solid_damping_in_coupled_step():
    mat = TC4MaterialCard(ROOT / "data" / "tc4_lpbf_thermal_v1.json")
    nx, ny, nz = 24, 16, 16
    dx = 5e-6
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    n_metal = 12
    phi = np.zeros((nx, ny, nz))
    phi[:, :, :n_metal] = 1.0
    T = np.full((nx, ny, nz), 300.0)
    u = (np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1)))
    cfg = CoupledLPBFConfig(n_metal_layers=n_metal)
    laser = RayTraceLaserParameters(power_w=300.0, r0_m=40e-6, ry_m=40e-6)

    for step in range(1, 46):
        phi, T, fl, u, p, diag = coupled_free_surface_step(
            mesh, phi, T, u, 1e-7, mat, cfg, laser, (0.3 * nx * dx + 3.2 * (step - 1) * 1e-7, 0.5 * ny * dx)
        )

    assert diag["liquid_cells"] > 0
    assert diag["u_gas_max_m_s"] < 5.0 * max(diag["u_pool_max_m_s"], 1e-3), (
        f"Parasitic gas velocity too high: u_gas={diag['u_gas_max_m_s']}, u_pool={diag['u_pool_max_m_s']}"
    )
    assert "vof_net_relative_drift" in diag and "cond_substeps" in diag
    ux_c = 0.5 * (u[0][:-1] + u[0][1:])
    uy_c = 0.5 * (u[1][:, :-1] + u[1][:, 1:])
    uz_c = 0.5 * (u[2][:, :, :-1] + u[2][:, :, 1:])
    umag = np.sqrt(ux_c**2 + uy_c**2 + uz_c**2)
    solid_mask = (fl < 0.05) & (phi > 0.95)
    u_solid = float(umag[solid_mask].max())
    assert u_solid < 1e-4, f"Solid velocity leakage too high: {u_solid}"
    print(f"PASS coupled melt-pool gas/solid bounds              u_pool={diag['u_pool_max_m_s']:.3f}, u_gas={diag['u_gas_max_m_s']:.3f}, u_solid={u_solid:.2e}")


def test_fine_grid_conduction_stability():
    mat = TC4MaterialCard(ROOT / "data" / "tc4_lpbf_thermal_v1.json")
    mesh = build_uniform(12, 10, 10, 2.0e-6, 2.0e-6, 2.0e-6)
    phi = np.zeros((12, 10, 10))
    phi[:, :, :7] = 1.0
    T = np.full((12, 10, 10), 300.0)
    u = (np.zeros((13, 10, 10)), np.zeros((12, 11, 10)), np.zeros((12, 10, 11)))
    cfg = CoupledLPBFConfig(n_metal_layers=7)
    laser = RayTraceLaserParameters(power_w=300.0, r0_m=20e-6, ry_m=20e-6)

    for _ in range(15):
        phi, T, fl, u, p, diag = coupled_free_surface_step(
            mesh, phi, T, u, 3.0e-7, mat, cfg, laser, (0.5 * 12 * 2e-6, 0.5 * 10 * 2e-6)
        )
    assert diag["cond_substeps"] > 1
    assert diag["T_min_K"] >= 299.9, f"Explicit conduction undershoot: T_min={diag['T_min_K']}"
    print(f"PASS fine-grid Fo-guarded conduction                 T_min={diag['T_min_K']:.1f} K, cond_sub={diag['cond_substeps']}")


if __name__ == "__main__":
    test_darcy_drag_blocks_solid_projection()
    test_gas_gate_and_solid_damping_in_coupled_step()
    test_fine_grid_conduction_stability()
    print("\nALL PASS")
