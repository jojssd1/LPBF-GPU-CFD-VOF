#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verification tests for the upgraded Warp acceleration layer:
1. FP64 and FP32 precision switching on PLIC alpha & 7-point stencil.
2. Red-Black Gauss-Seidel / SOR 7-point multigrid smoother convergence.
3. WarpFieldState container round-trip in FP64 and FP32.
4. End-to-end coupled_free_surface_step with use_warp=True (FP64 & FP32).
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
from lpbf_ops.mg import apply_operator, face_conductance
from lpbf_ops.plic_vec import plic_volume_many
from lpbf_ops.raytrace_laser import RayTraceLaserParameters
from lpbf_ops.viscous import uniform_geometry
from lpbf_ops.warp_kernels import (WarpFieldState, mg_apply7_warp_or_cpu,
                                   mg_rb_smooth7_warp_or_cpu,
                                   plic_alpha_warp_or_cpu)


def test_plic_and_stencil_fp64_fp32():
    rng = np.random.default_rng(7)
    n = rng.standard_normal((128, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n[0] = [1.0, 0.0, 0.0]
    phi = rng.uniform(1e-3, 1.0 - 1e-3, size=128)

    al64 = plic_alpha_warp_or_cpu(n, phi, precision="fp64")
    al32 = plic_alpha_warp_or_cpu(n, phi, precision="fp32")
    assert al64.dtype == np.float64 and al32.dtype == np.float32
    err64 = float(np.abs(plic_volume_many(n, al64) - phi).max())
    err32 = float(np.abs(plic_volume_many(n, al32.astype(np.float64)) - phi).max())
    assert err64 < 1e-14, f"FP64 PLIC err={err64}"
    assert err32 < 1e-5, f"FP32 PLIC err={err32}"
    print(f"PASS PLIC alpha FP64/FP32 switching                  err64={err64:.2e}, err32={err32:.2e}")

    mesh = build_uniform(8, 6, 6, 5e-6, 5e-6, 5e-6)
    geom = uniform_geometry(mesh)
    w = rng.uniform(0.1, 10.0, size=mesh.n_faces)
    cond = face_conductance(mesh, w, geom)
    p = rng.standard_normal((8, 6, 6))
    ref, _ = apply_operator(p, cond)
    o64, _ = mg_apply7_warp_or_cpu(p, cond, 8, 6, 6, precision="fp64")
    o32, _ = mg_apply7_warp_or_cpu(p, cond, 8, 6, 6, precision="fp32")
    assert o64.dtype == np.float64 and o32.dtype == np.float32
    s_err64 = float(np.abs(o64 - ref).max()) / float(np.abs(ref).max())
    s_err32 = float(np.abs(o32.astype(np.float64) - ref).max()) / float(np.abs(ref).max())
    assert s_err64 < 1e-14 and s_err32 < 1e-5
    print(f"PASS 7-pt stencil FP64/FP32 switching                rel64={s_err64:.2e}, rel32={s_err32:.2e}")


def test_red_black_mg_smoother():
    rng = np.random.default_rng(11)
    nx, ny, nz = 8, 8, 8
    mesh = build_uniform(nx, ny, nz, 1.0, 1.0, 1.0)
    geom = uniform_geometry(mesh)
    # 100:1 variable mobility contrast
    fc_z = 0.5 * (mesh.center[mesh.left, 2] + mesh.center[mesh.right, 2])
    mob = np.where(fc_z < 4.0, 1.0, 100.0)
    cond = face_conductance(mesh, mob, geom)

    x_true = rng.standard_normal((nx, ny, nz))
    x_true -= x_true.mean()
    b, _ = apply_operator(x_true, cond)

    for prec, target_ratio in (("fp64", 1e-3), ("fp32", 1e-3)):
        x = np.zeros((nx, ny, nz), dtype=np.float64)
        r0 = float(np.linalg.norm(b - apply_operator(x, cond)[0]))
        x1 = mg_rb_smooth7_warp_or_cpu(x, b, cond, nx, ny, nz, sweeps=2, omega=1.0, precision=prec)
        r1 = float(np.linalg.norm(b - apply_operator(x1.astype(np.float64), cond)[0]))
        x2 = mg_rb_smooth7_warp_or_cpu(x1, b, cond, nx, ny, nz, sweeps=40, omega=1.2, precision=prec)
        r2 = float(np.linalg.norm(b - apply_operator(x2.astype(np.float64), cond)[0]))
        assert r1 < r0, f"RB smoother failed to reduce residual in {prec}: {r1} vs {r0}"
        assert r2 / r0 < target_ratio, f"RB smoother convergence too slow in {prec}: {r2/r0}"
        print(f"PASS RB-GS 7-pt smoother ({prec})                      res ratio: 1.0 -> {r1/r0:.2e} -> {r2/r0:.2e}")


def test_resident_state_and_coupled_warp_pipeline():
    mat = TC4MaterialCard(ROOT / "data" / "tc4_lpbf_thermal_v1.json")
    nx, ny, nz = 12, 10, 10
    dx = 5e-6
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    phi0 = np.zeros((nx, ny, nz))
    phi0[:, :, :6] = 1.0
    T0 = np.full((nx, ny, nz), 300.0)
    H0 = mat.enthalpy_from_temperature(T0)
    p0 = np.zeros((nx, ny, nz))

    st32 = WarpFieldState.from_numpy(phi0, T0, H0, p0, precision="fp32")
    phi_rt, T_rt, _, _ = st32.to_numpy()
    assert phi_rt.dtype == np.float32 and np.allclose(T_rt, 300.0, atol=1e-3)

    u0 = (np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1)))
    laser = RayTraceLaserParameters(power_w=250.0, r0_m=20e-6, rays_per_axis=10)
    for prec in ("fp64", "fp32"):
        cfg = CoupledLPBFConfig(
            n_metal_layers=6,
            laser_mode="raytrace",
            use_warp=True,
            warp_precision=prec,
        )
        phi1, T1, fl1, u1, p1, d1 = coupled_free_surface_step(
            mesh, phi0, T0, u0, 1e-7, mat, cfg, laser, (0.5 * nx * dx, 0.5 * ny * dx)
        )
        assert np.all(np.isfinite(T1)) and d1["laser"]["absorbed_power_W"] > 0.0
        assert d1["vof_adv_relative_drift"] < 1e-12
        print(f"PASS coupled_step with use_warp=True ({prec})          T_max={d1['T_max_K']:.1f}K, P_abs={d1['laser']['absorbed_power_W']:.1f}W")


if __name__ == "__main__":
    test_plic_and_stencil_fp64_fp32()
    test_red_black_mg_smoother()
    test_resident_state_and_coupled_warp_pipeline()
    print("\nALL PASS")
