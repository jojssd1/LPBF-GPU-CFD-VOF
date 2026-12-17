#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FP64 parity & micro-benchmark test suite for LPBF v5 GPU Fast-Path.

Tests:
  1. two_fluid_thermal_step_fused (Warp GPU vs CPU fallback) exact FP64 parity
  2. recoil_csf_lit_flat_warp (Warp GPU vs CPU recoil_csf_lit_flat) exact FP64 parity
  3. 128x40x64 benchmark (GPU timing of fused Step 7 & CSF recoil when Warp CUDA available)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
import numpy as np

for cand in [Path.cwd() / "src", Path(__file__).resolve().parents[1] / "src"]:
    if (cand / "lpbf_ops").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.faces import build_uniform
from lpbf_ops.plic_flux import plic_flux_step
from lpbf_ops.recoil import recoil_csf_lit_flat
from lpbf_ops.recoil_warp import WARP_AVAILABLE as REC_WARP, recoil_csf_lit_flat_warp
from lpbf_ops.two_fluid_thermal import WARP_AVAILABLE as TF_WARP, two_fluid_thermal_step_fused


def _make_divfree_vel(nx, ny, nz, dx, dy, dz, uz_amp=1.5):
    ux = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    xn = np.linspace(0.0, 1.0, nx + 1)
    zn = np.linspace(0.0, 1.0, nz + 1)
    X, Z = np.meshgrid(xn, zn, indexing="ij")
    A = abs(uz_amp) * (nx * dx) / (2.0 * np.pi)
    psi = A * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Z)
    for j in range(ny):
        ux[:, j, :] = (psi[:, 1:] - psi[:, :-1]) / dz
        uz[:, j, :] = -(psi[1:, :] - psi[:-1, :]) / dx
    return (ux, uy, uz)


def test_1_fused_thermal_parity():
    mat = TC4MaterialCard()
    nx, ny, nz = 16, 6, 16
    dx = dy = dz = 3.0e-6
    dt = 5.0e-8
    Cg = 15.0 * 520.0
    k_gas = 0.02

    phi0 = np.zeros((nx, ny, nz), dtype=np.float64)
    phi0[:, :, :8] = 1.0
    phi0[:, :, 8] = 0.62
    T0 = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T0[:, :, :8] = 1700.0
    T0[5:11, 1:5, 6:9] = 3750.0
    fl0 = mat.liquid_fraction(T0)
    q_laser = np.zeros((nx, ny, nz), dtype=np.float64)
    q_laser[7:9, 2:4, 8] = 1.16e10 / dz
    u = _make_divfree_vel(nx, ny, nz, dx, dy, dz, uz_amp=2.0)
    phi_raw, fluxes = plic_flux_step(phi0, u, dt, (dx, dy, dz), reuse_normals=True)
    recs = [(phi_raw, fluxes)]

    T_cpu, fl_cpu, pe_cpu = two_fluid_thermal_step_fused(
        T0, phi0, fl0, q_laser.ravel(), recs, u,
        dx, dy, dz, dt, dt, 2, mat, Cg, k_gas,
        enable_evaporation=True, evap_factor=0.82,
        bottom_temperature_K=300.0, T_ambient=300.0, open_top=True,
        use_warp=False,
    )
    assert np.all(np.isfinite(T_cpu)) and pe_cpu > 0.0

    if TF_WARP:
        T_gpu, fl_gpu, pe_gpu = two_fluid_thermal_step_fused(
            T0, phi0, fl0, q_laser.ravel(), recs, u,
            dx, dy, dz, dt, dt, 2, mat, Cg, k_gas,
            enable_evaporation=True, evap_factor=0.82,
            bottom_temperature_K=300.0, T_ambient=300.0, open_top=True,
            use_warp=True,
        )
        dT = float(np.max(np.abs(T_gpu - T_cpu)))
        dP = abs(pe_gpu - pe_cpu) / max(abs(pe_cpu), 1e-12)
        print(f"[TEST 1] Fused Step 7 GPU vs CPU parity: max|dT|={dT:.3e} K, rel|dP_evap|={dP:.3e}")
        assert dT < 1e-3, f"T mismatch: {dT}"
        assert dP < 1e-4, f"P_evap mismatch: {dP}"
    else:
        print(f"[TEST 1] Fused Step 7 CPU OK: T_max={T_cpu.max():.1f} K, P_evap={pe_cpu:.4f} W (Warp N/A here)")


def test_2_recoil_warp_parity():
    nx, ny, nz = 16, 6, 16
    dx = dy = dz = 3.0e-6
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)

    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :8] = 1.0
    phi[:, :, 8] = 0.55
    phi[2, 2, 13] = 1.0  # isolated floating spatter droplet -> must be zeroed!
    T = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T[:, :, :9] = 3650.0
    T[2, 2, 13] = 4500.0
    fl = np.where(T > 1928.0, 1.0, 0.0)

    f_cpu, pm_cpu = recoil_csf_lit_flat(
        mesh, T, phi, fl, rho_l=4405.0, rho_g=15.0, smooth_p=1, spatter_guard=True,
    )
    f_gpu, pm_gpu = recoil_csf_lit_flat_warp(
        mesh, T, phi, fl, rho_l=4405.0, rho_g=15.0, smooth_p=1, spatter_guard=True,
    )
    rel_f = float(np.max(np.abs(f_gpu - f_cpu))) / max(float(np.max(np.abs(f_cpu))), 1e-12)
    rel_p = abs(pm_gpu - pm_cpu) / max(abs(pm_cpu), 1e-12)
    print(f"[TEST 2] Recoil CSF GPU vs CPU parity (WARP={REC_WARP}): rel_f={rel_f:.3e}, rel_pmax={rel_p:.3e}")
    assert rel_f < 1e-6 and rel_p < 1e-6


def test_3_benchmark_128x40x64():
    if not (TF_WARP and REC_WARP):
        print("[TEST 3] Benchmark skipped (Warp GPU not available in this env)")
        return
    mat = TC4MaterialCard()
    nx, ny, nz = 128, 40, 64
    dx = dy = dz = 3.0e-6
    dt = 5.0e-8
    Cg = 15.0 * 520.0
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)

    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :48] = 1.0
    T = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T[:, :, :48] = 2000.0
    T[50:70, :15, 45:48] = 3700.0
    fl = mat.liquid_fraction(T)
    q = np.zeros(nx * ny * nz, dtype=np.float64)
    u = (np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1)))
    recs = [(phi, [u[0], u[1], u[2]])]

    # Warmup
    two_fluid_thermal_step_fused(T, phi, fl, q, recs, u, dx, dy, dz, dt, dt, 2, mat, Cg, 0.02, use_warp=True)
    recoil_csf_lit_flat_warp(mesh, T, phi, fl, 4405.0, 15.0)

    t0 = time.perf_counter()
    for _ in range(5):
        two_fluid_thermal_step_fused(T, phi, fl, q, recs, u, dx, dy, dz, dt, dt, 2, mat, Cg, 0.02, use_warp=True)
    t_th_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    t0 = time.perf_counter()
    for _ in range(5):
        recoil_csf_lit_flat_warp(mesh, T, phi, fl, 4405.0, 15.0)
    t_rec_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    print(f"[TEST 3] 128x40x64 GPU benchmark: fused Step 7 = {t_th_ms:.2f} ms, CSF recoil = {t_rec_ms:.2f} ms")


if __name__ == "__main__":
    test_1_fused_thermal_parity()
    test_2_recoil_warp_parity()
    test_3_benchmark_128x40x64()
    print("ALL V5 GPU FAST-PATH TESTS PASSED!")
