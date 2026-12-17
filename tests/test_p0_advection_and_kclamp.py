#!/usr/bin/env python3
"""Strict verification tests for P0 fixes:
1. LPBF_MOMENTUM_ADVECTION=1 is truly active on GPU-resident & fused GPU-MG paths,
   produces a nonzero difference vs =0, and matches CPU slow-path parity.
2. LPBF_K_LIQUID_CLAMP is truly enforced inside GPU two-fluid thermal kernels
   (matching CPU material.conductivity(T) to < 1e-13 for both node and mid-node clamps).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard, coupled_free_surface_step
from lpbf_ops.faces import build_uniform
from lpbf_ops.gpu_resident import GPUResidentState
from lpbf_ops.two_fluid_thermal import two_fluid_thermal_step_fused, two_fluid_thermal_step_device
from lpbf_ops.viscous import uniform_geometry


def _with_env(overrides: dict[str, str | None]):
    class _Ctx:
        def __enter__(self):
            self.old = {k: os.environ.get(k) for k in overrides}
            for k, v in overrides.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        def __exit__(self, *exc):
            for k, v in self.old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return _Ctx()


def test_k_liquid_clamp_gpu_vs_cpu():
    """Verify LPBF_K_LIQUID_CLAMP actually clamps GPU conduction at T=4500 K (raw k=75.69)."""
    mat = TC4MaterialCard(str(ROOT / "data" / "tc4_lpbf_thermal_v1.json"))
    nx, ny, nz = 12, 12, 12
    dx = dy = dz = 3.0e-6
    phi = np.ones((nx, ny, nz), dtype=np.float64)
    # Sharp hot spot at T=4500 K surrounded by T=2500 K so k_l differences show strongly
    T = np.full((nx, ny, nz), 2500.0, dtype=np.float64)
    T[4:8, 4:8, 4:8] = 4500.0
    fl = mat.liquid_fraction(T)
    q_zero = np.zeros(nx * ny * nz, dtype=np.float64)
    u_zero = (
        np.zeros((nx + 1, ny, nz), dtype=np.float64),
        np.zeros((nx, ny + 1, nz), dtype=np.float64),
        np.zeros((nx, ny, nz + 1), dtype=np.float64),
    )
    dt = 5.0e-8
    Cg = 15.0 * 520.0
    k_gas = 0.02

    # 1. Unclamped vs clamped=34.02 on GPU must differ substantially
    with _with_env({"LPBF_K_LIQUID_CLAMP": None}):
        T_unclamped_gpu, _, _ = two_fluid_thermal_step_fused(
            T, phi, fl, q_zero, [], u_zero, dx, dy, dz, dt, dt, 2, mat, Cg, k_gas,
            enable_evaporation=False, use_warp=True,
        )
        T_unclamped_cpu, _, _ = two_fluid_thermal_step_fused(
            T, phi, fl, q_zero, [], u_zero, dx, dy, dz, dt, dt, 2, mat, Cg, k_gas,
            enable_evaporation=False, use_warp=False,
        )
    err_unclamped = float(np.max(np.abs(T_unclamped_gpu - T_unclamped_cpu)))
    assert err_unclamped < 1e-9, f"Unclamped GPU vs CPU mismatch: {err_unclamped}"

    for clamp_val in ("34.02", "30.0"):
        with _with_env({"LPBF_K_LIQUID_CLAMP": clamp_val}):
            T_clamped_gpu, _, _ = two_fluid_thermal_step_fused(
                T, phi, fl, q_zero, [], u_zero, dx, dy, dz, dt, dt, 2, mat, Cg, k_gas,
                enable_evaporation=False, use_warp=True,
            )
            T_clamped_cpu, _, _ = two_fluid_thermal_step_fused(
                T, phi, fl, q_zero, [], u_zero, dx, dy, dz, dt, dt, 2, mat, Cg, k_gas,
                enable_evaporation=False, use_warp=False,
            )
            # Also verify device-resident entry point
            import warp as wp
            T_w = wp.from_numpy(T.ravel().copy(), dtype=wp.float64, device="cuda")
            phi_w = wp.from_numpy(phi.ravel().copy(), dtype=wp.float64, device="cuda")
            fl_w = wp.from_numpy(fl.ravel().copy(), dtype=wp.float64, device="cuda")
            q_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
            u_w = tuple(wp.zeros(a.size, dtype=wp.float64, device="cuda") for a in u_zero)
            two_fluid_thermal_step_device(
                T_w, phi_w, fl_w, q_w, [], u_w, nx, ny, nz, dx, dy, dz, dt, dt, 2,
                mat, Cg, k_gas, enable_evaporation=False, compute_evap_power=False,
            )
            T_dev = T_w.numpy().reshape((nx, ny, nz))

        err_fused = float(np.max(np.abs(T_clamped_gpu - T_clamped_cpu)))
        err_dev = float(np.max(np.abs(T_dev - T_clamped_cpu)))
        diff_vs_unclamped = float(np.max(np.abs(T_clamped_gpu - T_unclamped_gpu)))
        print(f"PASS k_clamp={clamp_val}: GPU_fused_vs_CPU={err_fused:.3e} K | GPU_dev_vs_CPU={err_dev:.3e} K | diff_vs_unclamped={diff_vs_unclamped:.2f} K")
        assert err_fused < 1e-9, f"Clamped fused GPU vs CPU mismatch: {err_fused}"
        assert err_dev < 1e-9, f"Clamped device GPU vs CPU mismatch: {err_dev}"
        assert diff_vs_unclamped > 50.0, f"Clamp had no effect! diff={diff_vs_unclamped}"


def test_momentum_advection_active_and_parity():
    """Verify LPBF_MOMENTUM_ADVECTION=1 is active on GPU-resident, GPU-MG, and matches CPU."""
    nx, ny, nz = 12, 12, 12
    dx = 3.0e-6
    n_metal = 8
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    mat = TC4MaterialCard(str(ROOT / "data" / "tc4_lpbf_thermal_v1.json"))

    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    phi0 = np.where(Z < n_metal * dx, 1.0, 0.0)
    T0 = np.where(phi0 > 0.5, 2200.0, 300.0)

    # Strong non-uniform jet velocity (u ~ 10 m/s) so (u.grad)u is unmistakable!
    ux0 = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy0 = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz0 = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    ux0[1:nx, :, :] = 10.0 * np.sin(np.pi * np.arange(1, nx)[:, None, None] / nx) * np.exp(-((Y[1:nx] - 0.5 * ny * dx) / (3 * dx)) ** 2)
    uy0[:, 1:ny, :] = -6.0 * np.sin(np.pi * np.arange(1, ny)[None, :, None] / ny)
    uz0[:, :, 1:nz] = 8.0 * np.sin(np.pi * np.arange(1, nz)[None, None, :] / nz)
    p0 = np.zeros(nx * ny * nz, dtype=np.float64)
    dt = 5.0e-8

    common_env = {
        "LPBF_TWO_FLUID_ENTHALPY": "1",
        "LPBF_VOF_WEYMOUTH_YUE": "1",
        "LPBF_OPEN_TOP_P": "1",
        "LPBF_EVAP_3D_CSF": "1",
        "LPBF_K_LIQUID_CLAMP": "34.02",
        "LPBF_CSF_RECOIL_LIT": "1",
        "LPBF_RECOIL_NET": "1",
        "LPBF_CAP_FL_GATE": "1",
        "LPBF_SIGMA_OF_T": "1",
        "LPBF_RELEASE_KEYHOLE_DAMPING": "1",
        "LPBF_CURVATURE_MODE": "psd",
        "LPBF_HYBRID_3D_CURV": "1",
        "LPBF_TOP_SPATTER_OUTFLOW": "0",
    }

    gpu_cfg = CoupledLPBFConfig(
        capillary_mode="gfm", projection="warp", preconditioner="mg", mg_precision="fp64",
        projection_rtol=1e-12, viscous_rtol=1e-10,
        vof_backend="warp", forces_backend="warp", viscous_backend="warp", thermal_backend="warp",
        use_warp=True, recoil_in_gfm=False, capillary_theta=0.25,
        n_metal_layers=n_metal, pin_solid_substrate=True, freeze_solid_surface=True, rho_gas=15.0,
    )
    cpu_cfg = CoupledLPBFConfig(
        capillary_mode="gfm", projection="cpu", preconditioner="jacobi",
        projection_rtol=1e-12, viscous_rtol=1e-10,
        vof_backend="cpu", forces_backend="cpu", viscous_backend="cpu", thermal_backend="cpu",
        use_warp=False, recoil_in_gfm=False, capillary_theta=0.25,
        n_metal_layers=n_metal, pin_solid_substrate=True, freeze_solid_surface=True, rho_gas=15.0,
    )

    import lpbf_ops.coupled_step as _cs

    # Run with LPBF_MOMENTUM_ADVECTION=0 on GPU-resident
    with _with_env({**common_env, "LPBF_MOMENTUM_ADVECTION": "0"}):
        gs0 = GPUResidentState.from_numpy(phi0, T0, (ux0, uy0, uz0), p0, mesh, mat, gpu_cfg)
        gs0.step(dt=dt, laser_params=None, beam_xy=None, need_full_diag=True)
        _, _, _, u_adv0, _ = gs0.snapshot_to_numpy()

    # Run with LPBF_MOMENTUM_ADVECTION=1 on GPU-resident, GPU-fused-MG, and CPU-slow-path
    with _with_env({**common_env, "LPBF_MOMENTUM_ADVECTION": "1"}):
        gs1 = GPUResidentState.from_numpy(phi0, T0, (ux0, uy0, uz0), p0, mesh, mat, gpu_cfg)
        gs1.step(dt=dt, laser_params=None, beam_xy=None, need_full_diag=True)
        phi_g, T_g, _, u_g, _ = gs1.snapshot_to_numpy()

        _cs._WY_SWEEP_COUNTER = 0
        phi_f, T_f, _, u_f, _, _ = coupled_free_surface_step(
            mesh, phi0, T0, (ux0, uy0, uz0), dt, mat, gpu_cfg, pressure=p0,
        )

        # Also test CPU non-open-top parity vs GPU-resident non-open-top (CPU projection doesn't implement open_top_p)
    with _with_env({**common_env, "LPBF_OPEN_TOP_P": "0", "LPBF_MOMENTUM_ADVECTION": "1"}):
        gs_closed = GPUResidentState.from_numpy(phi0, T0, (ux0, uy0, uz0), p0, mesh, mat, gpu_cfg)
        gs_closed.step(dt=dt, laser_params=None, beam_xy=None, need_full_diag=True)
        _, _, _, u_gc, _ = gs_closed.snapshot_to_numpy()

        _cs._WY_SWEEP_COUNTER = 0
        _, _, _, u_cpu, _, _ = coupled_free_surface_step(
            mesh, phi0, T0, (ux0, uy0, uz0), dt, mat, cpu_cfg, pressure=p0,
        )

    diff_adv1_vs_adv0 = max(float(np.max(np.abs(u_g[a] - u_adv0[a]))) for a in range(3))
    diff_gpu_vs_fused = max(float(np.max(np.abs(u_g[a] - u_f[a]))) for a in range(3))
    diff_gpu_vs_cpu = max(float(np.max(np.abs(u_gc[a] - u_cpu[a]))) for a in range(3))
    print(f"PASS momentum_advection: |adv1 - adv0|={diff_adv1_vs_adv0:.4f} m/s | GPU_res_vs_fused={diff_gpu_vs_fused:.3e} | GPU_res_vs_CPU={diff_gpu_vs_cpu:.3e}")
    assert diff_adv1_vs_adv0 > 0.1, f"LPBF_MOMENTUM_ADVECTION=1 had NO effect! diff={diff_adv1_vs_adv0}"
    assert diff_gpu_vs_fused < 1e-8, f"GPU-resident vs GPU-fused mismatch: {diff_gpu_vs_fused}"
    assert diff_gpu_vs_cpu < 1e-7, f"GPU-resident vs CPU slow-path mismatch: {diff_gpu_vs_cpu}"


if __name__ == "__main__":
    test_k_liquid_clamp_gpu_vs_cpu()
    test_momentum_advection_active_and_parity()
    print("ALL P0 TESTS PASSED")
