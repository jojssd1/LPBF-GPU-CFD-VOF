#!/usr/bin/env python3
"""Parity test: legacy coupled_free_surface_step vs GPUResidentState."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard, coupled_free_surface_step
from lpbf_ops.faces import build_uniform
from lpbf_ops.gpu_resident import GPUResidentState, can_use_gpu_resident
from lpbf_ops.raytrace_laser import RayTraceLaserParameters
from lpbf_ops.warp_kernels import WARP_AVAILABLE


def _make_hot_dimple_ic(nx: int, ny: int, nz: int, n_metal: int, dx: float, bx: float, by: float):
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    r2 = (X - bx) ** 2 + (Y - by) ** 2
    r_pool = 30.0e-6
    z_surf = n_metal * dx - (1.8 * dx) * np.exp(-r2 / (0.65 * r_pool) ** 2)
    phi = np.clip((z_surf - Z) / dx + 0.5, 0.0, 1.0)
    phi[:, :, :2] = 1.0
    T = 300.0 + 3150.0 * np.exp(-r2 / (r_pool ** 2) - np.maximum(z_surf - Z, 0.0) ** 2 / ((6.0 * dx) ** 2)) * (Z <= z_surf + 1.5 * dx)
    T = np.maximum(T, 300.0)
    # Seed modest non-zero initial velocity & pressure so step 1 projection/viscous aren't trivial zeros
    ux = np.zeros((nx + 1, ny, nz), dtype=float)
    uy = np.zeros((nx, ny + 1, nz), dtype=float)
    uz = np.zeros((nx, ny, nz + 1), dtype=float)
    ux[1:nx, :, :] = 0.05 * np.sin(2.0 * np.pi * X[1:nx, :, :] / (nx * dx)) * (phi[1:nx, :, :] > 0.1)
    uy[:, 1:ny, :] = -0.04 * np.sin(2.0 * np.pi * Y[:, 1:ny, :] / max(ny * dx, 1e-9)) * (phi[:, 1:ny, :] > 0.1)
    p = np.zeros(nx * ny * nz, dtype=float)
    return phi, T, (ux, uy, uz), p


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1.0)
    return float(np.max(np.abs(a - b))) / denom


def run_case(name: str, *, half_y: bool, recoil_in_gfm: bool, env_overrides: dict[str, str], n_steps: int = 5):
    old_env = {k: os.environ.get(k) for k in env_overrides}
    try:
        os.environ.update(env_overrides)
        nx, ny, nz = (24, 12, 24) if half_y else (20, 20, 24)
        n_metal = 16
        dx = 3.0e-6
        mesh = build_uniform(nx, ny, nz, dx, dx, dx)
        card_path = str(ROOT / "data" / "tc4_lpbf_thermal_v1.json")
        material = TC4MaterialCard(card_path)
        flow_cfg = CoupledLPBFConfig(
            capillary_mode="gfm",
            projection="warp",
            preconditioner="mg",
            mg_precision="fp64",
            projection_rtol=1e-12,
            viscous_rtol=1e-9,
            vof_backend="warp",
            forces_backend="warp",
            viscous_backend="warp",
            thermal_backend="warp",
            use_warp=True,
            recoil_in_gfm=recoil_in_gfm,
            capillary_theta=0.25,
            symmetry=((1, -1) if half_y else None),
            n_metal_layers=n_metal,
            pin_solid_substrate=True,
            freeze_solid_surface=True,
            rho_gas=15.0,
        )
        assert can_use_gpu_resident(flow_cfg), f"can_use_gpu_resident returned False for {name}"
        bx = 0.45 * nx * dx
        by = 0.0 if half_y else 0.50 * ny * dx
        laser_params = RayTraceLaserParameters(
            power_w=120.0,
            r0_m=35.0e-6,
            ry_m=35.0e-6,
            wavelength_nm=1064.0,
            max_bounces=8,
            rays_per_axis=16,
            beam_dir=(0.0, 0.0, -1.0),
            beer_lambert_ell_m=0.0,
            y_symmetry=half_y,
            n_refract=3.5,
            k_extinct=4.4,
            k_extinct_solid=5.15,
        )

        phi0, T0, u0, p0 = _make_hot_dimple_ic(nx, ny, nz, n_metal, dx, bx, by)
        dt = 5.0e-8

        # Legacy reference run
        import lpbf_ops.coupled_step as _cs
        _cs._WY_SWEEP_COUNTER = 0
        phi_ref = phi0.copy()
        T_ref = T0.copy()
        u_ref = tuple(arr.copy() for arr in u0)
        p_ref = p0.copy()
        # Count only metal at the instant the peak occurs.
        T_peak_ref = np.where(phi0 > 0.5, T0, 0.0)
        diag_ref_list = []
        for s in range(1, n_steps + 1):
            phi_ref, T_ref, fl_ref, u_ref, p_ref, d_ref = coupled_free_surface_step(
                mesh=mesh,
                phi=phi_ref,
                temperature=T_ref,
                velocity=u_ref,
                dt=dt,
                material=material,
                flow_cfg=flow_cfg,
                laser_params=laser_params,
                beam_xy=(bx + s * 0.5 * dt, by),
                pressure=p_ref,
            )
            np.maximum(T_peak_ref, T_ref, out=T_peak_ref, where=phi_ref > 0.5)
            diag_ref_list.append(d_ref)

        # GPU-resident run (lazy diagnostics on intermediate steps!)
        gpu_state = GPUResidentState.from_numpy(phi0, T0, u0, p0, mesh, material, flow_cfg)
        diag_gpu_list = []
        for s in range(1, n_steps + 1):
            need_full = (s == 1 or s == n_steps)
            d_gpu = gpu_state.step(
                dt=dt,
                laser_params=laser_params,
                beam_xy=(bx + s * 0.5 * dt, by),
                need_full_diag=need_full,
            )
            diag_gpu_list.append(d_gpu)
        phi_gpu, T_gpu, fl_gpu, u_gpu, p_gpu = gpu_state.snapshot_to_numpy()
        T_peak_gpu = gpu_state.T_peak_to_numpy()

        errs = {
            "phi_rel": _rel_err(phi_ref, phi_gpu),
            "T_rel": _rel_err(T_ref, T_gpu),
            "T_peak_rel": _rel_err(T_peak_ref, T_peak_gpu),
            "fl_rel": _rel_err(fl_ref, fl_gpu),
            "ux_rel": _rel_err(u_ref[0], u_gpu[0]),
            "uy_rel": _rel_err(u_ref[1], u_gpu[1]),
            "uz_rel": _rel_err(u_ref[2], u_gpu[2]),
            "p_rel": _rel_err(p_ref, p_gpu),
        }
        diag_keys = [
            "T_max_K", "u_max_m_s", "div_linf", "vof_adv_relative_drift",
            "evaporative_cooling_W", "capillary_force_max_N_m3_csf_equiv",
            "capillary_jump_max_Pa", "marangoni_force_max_N_m3",
            "recoil_force_max_N_m3", "liquid_cells",
        ]
        for s_idx in (0, n_steps - 1):
            dr, dg = diag_ref_list[s_idx], diag_gpu_list[s_idx]
            for k in diag_keys:
                vr, vg = float(dr[k]), float(dg[k])
                errs[f"s{s_idx+1}_{k}_rel"] = abs(vr - vg) / max(abs(vr), abs(vg), 1.0)
            pr = float(dr["laser"]["absorbed_power_W"])
            pg = float(dg["laser"]["absorbed_power_W"])
            errs[f"s{s_idx+1}_P_abs_rel"] = abs(pr - pg) / max(abs(pr), abs(pg), 1.0)

        max_err = max(errs.values())
        print(f"[PARITY:{name}] max_rel_err={max_err:.3e} | liquid_cells={diag_gpu_list[-1]['liquid_cells']} | u_max={diag_gpu_list[-1]['u_max_m_s']:.4f} | T_max={diag_gpu_list[-1]['T_max_K']:.2f}")
        for k, v in sorted(errs.items()):
            if v > 1e-12:
                print(f"   {k} = {v:.3e}")
        assert max_err < 1e-5, f"{name} exceeded tolerance: {errs}"
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main() -> int:
    import warp as wp
    wp.init()
    dev = wp.get_device()
    print(f"Warp {wp.__version__} | device={dev} | cuda={wp.is_cuda_available()} | WARP_AVAILABLE={WARP_AVAILABLE}")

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
    }
    run_case(
        "D15_halfY_CSF_recoil",
        half_y=True,
        recoil_in_gfm=False,
        env_overrides={
            **base_env,
            "LPBF_EVAP_MODEL": "tc4_3comp",
            "LPBF_K_LIQUID_CLAMP": "34.02",
            "LPBF_CSF_RECOIL_LIT": "1",
            "LPBF_RECOIL_NET": "1",
            "LPBF_CAP_FL_GATE": "1",
        },
        n_steps=5,
    )
    run_case(
        "FullY_GFM_recoil",
        half_y=False,
        recoil_in_gfm=True,
        env_overrides={
            **base_env,
            "LPBF_EVAP_MODEL": "single",
            "LPBF_CSF_RECOIL_LIT": "0",
            "LPBF_CAP_FL_GATE": "0",
        },
        n_steps=5,
    )
    print("ALL PARITY CHECKS PASSED")
    return 0


def test_gpu_resident_parity():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
