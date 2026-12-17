#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verification test for LPBF_TOP_SPATTER_OUTFLOW=2."""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np

for cand in [Path.cwd() / "src", Path(__file__).resolve().parents[1] / "src"]:
    if (cand / "lpbf_ops").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard, coupled_free_surface_step
from lpbf_ops.faces import build_uniform


def test_top_spatter_outflow():
    nx, ny, nz = 12, 4, 20
    n_metal = 12
    dx = dy = dz = 3.0e-6
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    mat = TC4MaterialCard()

    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :n_metal] = 1.0
    # Place a trapped hot spatter droplet at top boundary k = nz - 1
    phi[6, 1, nz - 1] = 1.0
    T = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T[:, :, :n_metal] = 1500.0
    T[6, 1, nz - 1] = 4500.0
    u = (
        np.zeros((nx + 1, ny, nz), dtype=np.float64),
        np.zeros((nx, ny + 1, nz), dtype=np.float64),
        np.zeros((nx, ny, nz + 1), dtype=np.float64),
    )

    cfg = CoupledLPBFConfig(
        n_metal_layers=n_metal,
        use_warp=False,
        forces_backend="cpu",
        viscous_backend="cpu",
        vof_backend="cpu",
        thermal_backend="cpu",
        projection="cpu",
        enable_marangoni=False,
        enable_recoil=False,
        enable_evaporation=False,
    )

    os.environ["LPBF_TOP_SPATTER_OUTFLOW"] = "2"
    os.environ["LPBF_TWO_FLUID_ENTHALPY"] = "1"
    phi_out, T_out, fl_out, _, _, _ = coupled_free_surface_step(
        mesh, phi, T, u, dt=5e-8, material=mat, flow_cfg=cfg,
        laser_params=None, beam_xy=(18e-6, 6e-6),
    )
    assert float(phi_out[:, :, -2:].max()) == 0.0, "Top 2 layers should be cleared"
    assert float(T_out[:, :, -2:].max()) == 300.0, "Top 2 layers should be ambient 300 K"
    assert float(phi_out[:, :, :n_metal].min()) == 1.0, "Substrate must be untouched"
    print("[TEST PASS] LPBF_TOP_SPATTER_OUTFLOW=2 cleared top trapped droplet cleanly while preserving substrate!")


if __name__ == "__main__":
    test_top_spatter_outflow()
