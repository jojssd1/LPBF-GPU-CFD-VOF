#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit & parity tests for temperature-dependent liquid viscosity mu_l(T) (LPBF_MU_OF_T=1)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard, coupled_free_surface_step
from lpbf_ops.faces import build_uniform
from lpbf_ops.viscous import uniform_geometry
from lpbf_ops.step_fs import free_surface_step
from lpbf_ops.gfm_warp import WARP_AVAILABLE as GFM_WARP_AVAILABLE, eval_mu_of_T_device
from lpbf_ops.gpu_resident import GPUResidentState, can_use_gpu_resident
from lpbf_ops.raytrace_laser import RayTraceLaserParameters


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-30)
    return float(np.max(np.abs(a - b))) / denom


def test_material_card_mu_table_and_fallback():
    mat = TC4MaterialCard(str(ROOT / "data" / "tc4_lpbf_thermal_v1.json"))
    assert mat.mu_T_nodes is not None and len(mat.mu_T_nodes) == 12
    # Exact endpoint hold + interior nodes
    T_probe = np.array([300.0, 1878.15, 1928.15, 2100.0, 3500.0, 4500.0, 6000.0])
    mu_probe = mat.viscosity(T_probe)
    expected = np.array([0.00439, 0.00439, 0.00403, 0.5 * (0.00360 + 0.00273), 0.00098, 0.00066, 0.00066])
    assert _rel_err(mu_probe, expected) < 1e-14, (mu_probe, expected)
    # Monotone non-increasing across [1878, 4500] K
    T_dense = np.linspace(1878.15, 4500.0, 500)
    assert np.all(np.diff(mat.viscosity(T_dense)) <= 1e-15)

    # IN625 card has no mu_liquid table -> clean fallback
    in625_path = ROOT / "data" / "in625_amb2018_v1.json"
    if in625_path.exists():
        mat_in = TC4MaterialCard(str(in625_path))
        assert mat_in.mu_T_nodes is None
        fb = mat_in.viscosity(T_probe, fallback_mu=0.0053)
        assert np.allclose(fb, 0.0053, rtol=0.0, atol=1e-15)
    print("[PASS] test_material_card_mu_table_and_fallback (12 TC4 nodes + IN625 fallback)")


def test_gpu_eval_mu_of_T_parity():
    if not GFM_WARP_AVAILABLE:
        print("[SKIP] test_gpu_eval_mu_of_T_parity (Warp unavailable)")
        return
    import warp as wp
    dev = "cuda" if wp.is_cuda_available() else "cpu"
    mat = TC4MaterialCard(str(ROOT / "data" / "tc4_lpbf_thermal_v1.json"))
    rng = np.random.default_rng(42)
    T_test = np.concatenate([
        mat.mu_T_nodes,
        np.array([293.15, 1000.0, 5200.0, 6000.0]),
        rng.uniform(300.0, 6000.0, size=5000),
    ])
    mu_cpu = mat.viscosity(T_test)
    T_w = wp.from_numpy(np.ascontiguousarray(T_test, dtype=np.float64), device=dev)
    muT_w = wp.from_numpy(np.ascontiguousarray(mat.mu_T_nodes, dtype=np.float64), device=dev)
    muV_w = wp.from_numpy(np.ascontiguousarray(mat.mu_nodes, dtype=np.float64), device=dev)
    out_w = wp.zeros(len(T_test), dtype=wp.float64, device=dev)
    eval_mu_of_T_device(T_w, muT_w, muV_w, len(mat.mu_T_nodes), out_w, len(T_test), mu_min=0.0)
    mu_gpu = out_w.numpy()
    err = _rel_err(mu_cpu, mu_gpu)
    assert err < 1e-15, f"GPU mu(T) parity err={err}"

    # Also test LPBF_MU_MIN clamp parity
    os.environ["LPBF_MU_MIN"] = "0.001"
    try:
        mu_cpu_c = mat.viscosity(T_test)
        eval_mu_of_T_device(T_w, muT_w, muV_w, len(mat.mu_T_nodes), out_w, len(T_test), mu_min=0.001)
        err_c = _rel_err(mu_cpu_c, out_w.numpy())
        assert err_c < 1e-15 and float(out_w.numpy().min()) >= 0.001 - 1e-15
    finally:
        os.environ.pop("LPBF_MU_MIN", None)
    print(f"[PASS] test_gpu_eval_mu_of_T_parity (5016 pts, rel_err={err:.2e}, clamp_err={err_c:.2e})")


def test_viscous_decay_hot_vs_cold():
    """Hot Ti64 (4000 K, 0.79 mPa*s) decays ~5x less than cold liquid (1930 K, 4.02 mPa*s)
    on a divergence-free closed-box vortex, and mu_liquid_field matches scalar mu to <1e-13."""
    nx, ny, nz = 16, 8, 16
    dx = 3.0e-6
    Lx, Lz = nx * dx, nz * dx
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    geom = uniform_geometry(mesh)
    mat = TC4MaterialCard(str(ROOT / "data" / "tc4_lpbf_thermal_v1.json"))

    phi = np.ones((nx, ny, nz), dtype=float)
    kappa = np.zeros(nx * ny * nz, dtype=float)
    # Divergence-free closed-box vortex: psi = (L/pi)*sin(pi*x/L)*sin(pi*z/L)
    xf = np.arange(nx + 1) * dx
    xc = (np.arange(nx) + 0.5) * dx
    zf = np.arange(nz + 1) * dx
    zc = (np.arange(nz) + 0.5) * dx
    ux = np.broadcast_to(
        (np.sin(np.pi * xf / Lx)[:, None, None] * np.cos(np.pi * zc / Lz)[None, None, :]),
        (nx + 1, ny, nz),
    ).copy()
    uy = np.zeros((nx, ny + 1, nz), dtype=float)
    uz = np.broadcast_to(
        (-np.cos(np.pi * xc / Lx)[:, None, None] * np.sin(np.pi * zf / Lz)[None, None, :]),
        (nx, ny, nz + 1),
    ).copy()
    dt = 5.0e-5  # viscous diffusion time ~ L^2 / (2 pi^2 nu) ~ 1.3e-4 s (cold) vs 6.5e-4 s (hot)

    mu_cold = mat.viscosity(np.full((nx, ny, nz), 1930.0))
    mu_hot = mat.viscosity(np.full((nx, ny, nz), 4000.0))
    mu_cold_s = float(mu_cold.flat[0])
    mu_hot_s = float(mu_hot.flat[0])

    kw = dict(
        rho_l=4405.0, rho_g=15.0, sigma=0.0, do_viscous=True, mu_gas=1.8e-5,
        projection="warp", preconditioner="mg", mg_precision="fp64",
        viscous_backend="warp", viscous_rtol=1e-12, projection_rtol=1e-12,
        capillary_theta=0.0,
    )
    u_cold, _, _ = free_surface_step(
        mesh, phi.ravel(), kappa, (ux.copy(), uy.copy(), uz.copy()), dt, geom,
        mu=0.0045, mu_liquid_field=mu_cold, **kw,
    )
    u_cold_ref, _, _ = free_surface_step(
        mesh, phi.ravel(), kappa, (ux.copy(), uy.copy(), uz.copy()), dt, geom,
        mu=mu_cold_s, mu_liquid_field=None, **kw,
    )
    u_hot, _, _ = free_surface_step(
        mesh, phi.ravel(), kappa, (ux.copy(), uy.copy(), uz.copy()), dt, geom,
        mu=0.0045, mu_liquid_field=mu_hot, **kw,
    )
    u_hot_ref, _, _ = free_surface_step(
        mesh, phi.ravel(), kappa, (ux.copy(), uy.copy(), uz.copy()), dt, geom,
        mu=mu_hot_s, mu_liquid_field=None, **kw,
    )
    err_c = max(_rel_err(u_cold[a], u_cold_ref[a]) for a in range(3))
    err_h = max(_rel_err(u_hot[a], u_hot_ref[a]) for a in range(3))
    assert max(err_c, err_h) < 1e-12, (err_c, err_h)

    ke0 = float(np.sum(ux ** 2) + np.sum(uz ** 2))
    ke_cold = float(np.sum(u_cold[0] ** 2) + np.sum(u_cold[2] ** 2))
    ke_hot = float(np.sum(u_hot[0] ** 2) + np.sum(u_hot[2] ** 2))
    assert ke_hot > 1.3 * ke_cold and ke_cold < ke0, (ke_hot / ke0, ke_cold / ke0)
    print(f"[PASS] test_viscous_decay_hot_vs_cold (KE_hot/KE0={ke_hot/ke0:.3f} vs KE_cold/KE0={ke_cold/ke0:.3f}, field==scalar={max(err_c, err_h):.2e})")


def test_coupled_gpu_resident_parity_mu_of_t():
    """3-step coupled_free_surface_step vs GPUResidentState parity with LPBF_MU_OF_T=1 + P1-B."""
    if not GFM_WARP_AVAILABLE:
        print("[SKIP] test_coupled_gpu_resident_parity_mu_of_t (Warp unavailable)")
        return
    import lpbf_ops.coupled_step as _cs

    base_env = {
        "LPBF_TWO_FLUID_ENTHALPY": "1",
        "LPBF_VOF_WEYMOUTH_YUE": "1",
        "LPBF_MOMENTUM_ADVECTION": "1",
        "LPBF_SIGMA_OF_T": "1",
        "LPBF_OPEN_TOP_P": "1",
        "LPBF_TOP_SPATTER_OUTFLOW": "2",
        "LPBF_SPATTER_GUARD": "1",
        "LPBF_EVAP_3D_CSF": "1",
        "LPBF_CELL_ALIGNED_RAYS": "1",
        "LPBF_RAY_SUBCELL": "2",
        "LPBF_DESPIKE_POWER": "1",
        "LPBF_RAY_SMOOTH_PASSES": "0",
        "LPBF_T_MAX_K": "6000.0",
        "LPBF_CP_GAS": "520.0",
        "LPBF_K_GAS": "0.02",
        "LPBF_RELEASE_KEYHOLE_DAMPING": "1",
        "LPBF_EVAP_MODEL": "tc4_3comp",
        "LPBF_K_LIQUID_CLAMP": "34.02",
        "LPBF_RECOIL_NET": "1",
        "LPBF_CAP_FL_GATE": "1",
        "LPBF_MARANGONI_3D": "1",
        "LPBF_CSF_RECOIL_LIT": "1",
        "LPBF_RECOIL_IFACE_WEIGHT": "1",
        "LPBF_HYBRID_3D_CURV": "1",
        "LPBF_CURVATURE_MODE": "psd",
        "LPBF_MU_OF_T": "1",
    }
    old_env = {k: os.environ.get(k) for k in base_env}
    try:
        os.environ.update(base_env)
        for half_y in (True, False):
            nx, ny, nz = (24, 12, 24) if half_y else (20, 20, 24)
            n_metal = 16
            dx = 3.0e-6
            mesh = build_uniform(nx, ny, nz, dx, dx, dx)
            material = TC4MaterialCard(str(ROOT / "data" / "tc4_lpbf_thermal_v1.json"))
            flow_cfg = CoupledLPBFConfig(
                capillary_mode="gfm", projection="warp", preconditioner="mg",
                mg_precision="fp64", projection_rtol=1e-12, viscous_rtol=1e-9,
                vof_backend="warp", forces_backend="warp", viscous_backend="warp",
                thermal_backend="warp", use_warp=True, recoil_in_gfm=False,
                capillary_theta=0.25, symmetry=((1, -1) if half_y else None),
                n_metal_layers=n_metal, pin_solid_substrate=True,
                freeze_solid_surface=True, rho_gas=15.0, mu_liquid=0.0045,
            )
            assert can_use_gpu_resident(flow_cfg)
            bx = 0.45 * nx * dx
            by = 0.0 if half_y else 0.50 * ny * dx
            laser_params = RayTraceLaserParameters(
                power_w=120.0, r0_m=35.0e-6, ry_m=35.0e-6,
                wavelength_nm=1064.0, max_bounces=8, rays_per_axis=16,
                beam_dir=(0.0, 0.0, -1.0), beer_lambert_ell_m=0.0,
                y_symmetry=half_y, n_refract=3.5, k_extinct=4.4, k_extinct_solid=5.15,
            )
            x = (np.arange(nx) + 0.5) * dx
            y = (np.arange(ny) + 0.5) * dx
            z = (np.arange(nz) + 0.5) * dx
            X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
            r2 = (X - bx) ** 2 + (Y - by) ** 2
            z_surf = n_metal * dx - (2.5 * dx) * np.exp(-r2 / ((20.0e-6) ** 2))
            phi0 = np.clip((z_surf - Z) / dx + 0.5, 0.0, 1.0)
            phi0[:, :, :2] = 1.0
            T0 = 300.0 + 3600.0 * np.exp(-r2 / ((30.0e-6) ** 2) - np.maximum(z_surf - Z, 0.0) ** 2 / ((6.0 * dx) ** 2)) * (Z <= z_surf + 1.5 * dx)
            T0 = np.maximum(T0, 300.0)
            ux0 = np.zeros((nx + 1, ny, nz), dtype=float)
            uy0 = np.zeros((nx, ny + 1, nz), dtype=float)
            uz0 = np.zeros((nx, ny, nz + 1), dtype=float)
            p0 = np.zeros(nx * ny * nz, dtype=float)
            dt = 5.0e-8

            _cs._WY_SWEEP_COUNTER = 0
            phi_ref, T_ref, u_ref, p_ref = phi0.copy(), T0.copy(), (ux0.copy(), uy0.copy(), uz0.copy()), p0.copy()
            for s in range(1, 4):
                phi_ref, T_ref, fl_ref, u_ref, p_ref, _ = coupled_free_surface_step(
                    mesh=mesh, phi=phi_ref, temperature=T_ref, velocity=u_ref, dt=dt,
                    material=material, flow_cfg=flow_cfg, laser_params=laser_params,
                    beam_xy=(bx + s * 0.5 * dt, by), pressure=p_ref,
                )

            gpu_state = GPUResidentState.from_numpy(phi0, T0, (ux0, uy0, uz0), p0, mesh, material, flow_cfg)
            for s in range(1, 4):
                gpu_state.step(dt=dt, laser_params=laser_params, beam_xy=(bx + s * 0.5 * dt, by), need_full_diag=(s == 3))
            phi_gpu, T_gpu, fl_gpu, u_gpu, p_gpu = gpu_state.snapshot_to_numpy()

            errs = {
                "phi": _rel_err(phi_ref, phi_gpu),
                "T": _rel_err(T_ref, T_gpu),
                "fl": _rel_err(fl_ref, fl_gpu),
                "ux": _rel_err(u_ref[0], u_gpu[0]),
                "uy": _rel_err(u_ref[1], u_gpu[1]),
                "uz": _rel_err(u_ref[2], u_gpu[2]),
                "p": _rel_err(p_ref, p_gpu),
            }
            worst = max(errs.values())
            assert worst < 1e-6, f"half_y={half_y} coupled mu(T) parity failed: {errs}"

            # Confirm mu(T) genuinely changes hot-pool velocity vs constant mu=4.5 mPa*s
            os.environ["LPBF_MU_OF_T"] = "0"
            gpu_const = GPUResidentState.from_numpy(phi0, T0, (ux0, uy0, uz0), p0, mesh, material, flow_cfg)
            for s in range(1, 4):
                gpu_const.step(dt=dt, laser_params=laser_params, beam_xy=(bx + s * 0.5 * dt, by), need_full_diag=(s == 3))
            _, _, _, u_const, _ = gpu_const.snapshot_to_numpy()
            os.environ["LPBF_MU_OF_T"] = "1"
            u_diff = _rel_err(u_gpu[0], u_const[0])
            assert u_diff > 1e-2, f"Expected mu(T) to measurably alter velocity vs constant mu, got {u_diff}"
            print(f"[PASS] test_coupled_gpu_resident_parity_mu_of_t (half_y={half_y}, parity={worst:.2e}, delta_vs_const_mu={u_diff:.2%})")
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main() -> int:
    test_material_card_mu_table_and_fallback()
    test_gpu_eval_mu_of_T_parity()
    test_viscous_decay_hot_vs_cold()
    test_coupled_gpu_resident_parity_mu_of_t()
    print("ALL_MU_OF_T_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
