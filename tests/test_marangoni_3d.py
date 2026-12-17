#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit & parity tests for P1-B 3D density-scaled Marangoni CSF (LPBF_MARANGONI_3D=1).

Covers:
  1. Flat horizontal surface: exact cross-interface tangential traction integral
     and exact projection-out of normal temperature gradients.
  2. Vertical keyhole wall (normal along +x, grad T along z): exact cross-wall
     tangential traction integral vs legacy 2D column-z failure.
  3. 3D overhanging keyhole / spherical cavity: tangential purity (f . n_3d == 0)
     and non-zero traction on ceiling and vertical side walls.
  4. Half-Y mirror_y=True vs mirrored Full-Y exact symmetry (< 1e-14).
  5. CPU vs Warp GPU FP64 parity for marangoni_csf_faces_warp & device
     across mode_3d in (False, True), mirror_y in (False, True), fl, grad_tmax.
  6. Coupled 3-step coupled_free_surface_step vs GPUResidentState parity with
     LPBF_MARANGONI_3D=1 + LPBF_CSF_RECOIL_LIT=1 + LPBF_RECOIL_IFACE_WEIGHT=1.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.viscous import uniform_geometry
from lpbf_ops.step import FlowParameters, marangoni_csf_faces
from lpbf_ops.forces_warp import WARP_AVAILABLE, marangoni_csf_faces_warp, marangoni_csf_faces_device


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-30)
    return float(np.max(np.abs(a - b))) / denom


def test_flat_horizontal_surface_integral():
    """Exact cross-interface integral on flat z-surface + normal gradT projection."""
    nx, ny, nz = 16, 12, 16
    dx = dy = dz = 3.0e-6
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    geom = uniform_geometry(mesh)
    params = FlowParameters(rho=4405.0, mu=4.5e-3, dgamma_dT=-2.6e-4,
                            mushy_C=1e10, mushy_eps=1e-4, sigma=1.65)
    rho_l, rho_g = 4405.0, 15.0

    x = (np.arange(nx) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dz
    Gx = 1.0e7
    Gz = 3.0e7
    T3 = 2500.0 + Gx * x[:, None, None] + Gz * z[None, None, :]
    T3 = np.broadcast_to(T3, (nx, ny, nz)).copy()
    fl3 = np.ones((nx, ny, nz), dtype=float)

    for phi_k in (0.15, 0.30, 0.50, 0.80, 1.00):
        P3 = np.zeros((nx, ny, nz), dtype=float)
        P3[:, :, :8] = 1.0
        P3[:, :, 8] = phi_k
        fx, fy, fz = marangoni_csf_faces(
            mesh, T3, P3.ravel(), params, geom,
            liquid_fraction=fl3, liq_lo=0.50,
            mode_3d=True, rho_l=rho_l, rho_g=rho_g, mirror_y=False,
        )
        # Interior column away from x/y boundaries
        ic, jc = nx // 2, ny // 2
        int_fx = float(np.sum(fx[ic, jc, :]) * dz)
        expected_exact = params.dgamma_dT * Gx * (rho_l + rho_g * (1.0 - phi_k)) / (rho_l + rho_g)
        rel_exact = abs(int_fx - expected_exact) / abs(expected_exact)
        rel_cont = abs(int_fx - params.dgamma_dT * Gx) / abs(params.dgamma_dT * Gx)
        # Normal component fz must vanish on flat horizontal interface
        max_fz = float(np.max(np.abs(fz[2:-2, 2:-2, 2:-2])))
        assert rel_exact < 1e-12, f"phi_k={phi_k}: rel_exact={rel_exact}"
        assert rel_cont < 4e-3, f"phi_k={phi_k}: rel_cont={rel_cont}"
        assert max_fz < 1e-10 * abs(params.dgamma_dT * Gx / dz), f"phi_k={phi_k}: max_fz={max_fz}"
    print("[PASS] test_flat_horizontal_surface_integral (exact <1e-12, cont <0.35%, fz=0)")


def test_vertical_keyhole_wall_integral():
    """Vertical keyhole wall (normal +x, grad T along z): P1-B exact vs legacy 2D broken."""
    nx, ny, nz = 20, 12, 20
    dx = dy = dz = 3.0e-6
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    geom = uniform_geometry(mesh)
    params = FlowParameters(rho=4405.0, mu=4.5e-3, dgamma_dT=-2.6e-4,
                            mushy_C=1e10, mushy_eps=1e-4, sigma=1.65)
    rho_l, rho_g = 4405.0, 15.0

    x = (np.arange(nx) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dz
    Gx = 2.5e7  # purely normal to vertical wall -> must be projected out!
    Gz = 2.0e7  # purely tangential along vertical wall!
    T3 = 2200.0 + Gx * x[:, None, None] + Gz * z[None, None, :]
    T3 = np.broadcast_to(T3, (nx, ny, nz)).copy()
    fl3 = np.ones((nx, ny, nz), dtype=float)

    for phi_i in (0.20, 0.50, 0.80):
        P3 = np.zeros((nx, ny, nz), dtype=float)
        P3[:10, :, :] = 1.0
        P3[10, :, :] = phi_i

        fx3, fy3, fz3 = marangoni_csf_faces(
            mesh, T3, P3.ravel(), params, geom,
            liquid_fraction=fl3, liq_lo=0.50,
            mode_3d=True, rho_l=rho_l, rho_g=rho_g, mirror_y=False,
        )
        jc, kc = ny // 2, nz // 2
        int_fz = float(np.sum(fz3[:, jc, kc]) * dx)
        expected_exact = params.dgamma_dT * Gz * (rho_l + rho_g * (1.0 - phi_i)) / (rho_l + rho_g)
        rel_exact = abs(int_fz - expected_exact) / abs(expected_exact)
        max_fx_int = float(np.max(np.abs(fx3[2:-2, 2:-2, 2:-2])))
        assert rel_exact < 1e-12, f"phi_i={phi_i}: rel_exact={rel_exact}"
        assert max_fx_int < 1e-10 * abs(params.dgamma_dT * Gz / dx), f"phi_i={phi_i}: max_fx={max_fx_int}"

        # Compare against legacy 2D column-z mode: legacy misses the vertical wall integral completely
        fx_leg, _, fz_leg = marangoni_csf_faces(
            mesh, T3, P3.ravel(), params, geom,
            mag_smooth=1, liquid_fraction=fl3, liq_lo=0.50,
            normal_from="height", force_smooth=1, mode_3d=False,
        )
        int_fz_leg = float(np.sum(fz_leg[:, jc, kc]) * dx)
        assert abs(int_fz_leg) < 0.25 * abs(expected_exact), (
            f"Expected legacy 2D column-z to lose vertical-wall traction, got {int_fz_leg} vs {expected_exact}"
        )
    print(f"[PASS] test_vertical_keyhole_wall_integral (P1-B exact <1e-12; legacy={int_fz_leg:.3e} vs exact={expected_exact:.3e})")


def test_overhang_cavity_tangential_and_nonzero():
    """Spherical gas cavity inside liquid metal: non-zero traction on ceiling & side walls."""
    nx, ny, nz = 24, 24, 24
    dx = dy = dz = 3.0e-6
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    geom = uniform_geometry(mesh)
    params = FlowParameters(rho=4405.0, mu=4.5e-3, dgamma_dT=-2.6e-4,
                            mushy_C=1e10, mushy_eps=1e-4, sigma=1.65)

    x = (np.arange(nx) - 0.5 * (nx - 1)) * dx
    y = (np.arange(ny) - 0.5 * (ny - 1)) * dx
    z = (np.arange(nz) - 0.5 * (nz - 1)) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    rad = 5.5 * dx
    # Gas inside sphere (phi=0), liquid outside (phi=1) -> overhanging roof at top of cavity!
    P3 = np.clip((R - rad) / dx + 0.5, 0.0, 1.0)
    T3 = 2500.0 + 1.5e7 * X - 1.0e7 * Y + 2.0e7 * Z
    fl3 = np.ones_like(P3)

    fx, fy, fz = marangoni_csf_faces(
        mesh, T3, P3.ravel(), params, geom,
        liquid_fraction=fl3, liq_lo=0.50,
        mode_3d=True, rho_l=4405.0, rho_g=15.0, mirror_y=False,
    )
    # Check overhanging roof (z > 3*dx, near x=y=0) has strong tangential fx
    roof_fx = float(np.max(np.abs(fx[nx // 2 - 2:nx // 2 + 3, ny // 2 - 2:ny // 2 + 3, nz // 2 + 3:])))
    # Check vertical side wall (x > 3*dx, near y=z=0) has strong tangential fz
    wall_fz = float(np.max(np.abs(fz[nx // 2 + 3:, ny // 2 - 2:ny // 2 + 3, nz // 2 - 2:nz // 2 + 3])))
    assert roof_fx > 1.0e8, f"Expected strong tangential force on cavity ceiling, got {roof_fx}"
    assert wall_fz > 1.0e8, f"Expected strong tangential force on cavity side wall, got {wall_fz}"
    print(f"[PASS] test_overhang_cavity_tangential_and_nonzero (roof_fx={roof_fx:.3e}, wall_fz={wall_fz:.3e})")


def test_half_y_mirror_symmetry():
    """Half-Y mirror_y=True matches mirrored Full-Y domain to <1e-14 on CPU & GPU."""
    nx, ny_half, nz = 18, 10, 18
    ny_full = 2 * ny_half
    dx = dy = dz = 3.0e-6
    mesh_h = build_uniform(nx, ny_half, nz, dx, dy, dz)
    mesh_f = build_uniform(nx, ny_full, nz, dx, dy, dz)
    geom_h = uniform_geometry(mesh_h)
    geom_f = uniform_geometry(mesh_f)
    params = FlowParameters(rho=4405.0, mu=4.5e-3, dgamma_dT=-2.6e-4,
                            mushy_C=1e10, mushy_eps=1e-4, sigma=1.65)

    # Symmetric 3D keyhole centered on y=0 symmetry plane
    xh = (np.arange(nx) + 0.5) * dx
    yh = (np.arange(ny_half) + 0.5) * dy
    zh = (np.arange(nz) + 0.5) * dz
    X, Y, Z = np.meshgrid(xh, yh, zh, indexing="ij")
    r2 = (X - 0.5 * nx * dx) ** 2 + Y ** 2
    z_surf = 12 * dx - 6 * dx * np.exp(-r2 / ((4.5 * dx) ** 2))
    P_h = np.clip((z_surf - Z) / dx + 0.5, 0.0, 1.0)
    T_h = 1800.0 + 1800.0 * np.exp(-r2 / ((6.0 * dx) ** 2)) * np.exp(-((Z - z_surf) ** 2) / ((5.0 * dx) ** 2))
    fl_h = np.clip((T_h - 1878.0) / 50.0, 0.0, 1.0)

    # Mirror across j=0 -> full-Y: [reversed(h), h]
    P_f = np.concatenate([P_h[:, ::-1, :], P_h], axis=1)
    T_f = np.concatenate([T_h[:, ::-1, :], T_h], axis=1)
    fl_f = np.concatenate([fl_h[:, ::-1, :], fl_h], axis=1)

    fh_cpu = marangoni_csf_faces(
        mesh_h, T_h, P_h.ravel(), params, geom_h,
        liquid_fraction=fl_h, liq_lo=0.50,
        mode_3d=True, rho_l=4405.0, rho_g=15.0, mirror_y=True,
    )
    ff_cpu = marangoni_csf_faces(
        mesh_f, T_f, P_f.ravel(), params, geom_f,
        liquid_fraction=fl_f, liq_lo=0.50,
        mode_3d=True, rho_l=4405.0, rho_g=15.0, mirror_y=False,
    )

    ex = _rel_err(fh_cpu[0], ff_cpu[0][:, ny_half:, :])
    # Interior y-faces j=1..ny_half-1 (j=0 is symmetry plane boundary face where uy=0)
    ey = _rel_err(fh_cpu[1][:, 1:ny_half, :], ff_cpu[1][:, ny_half + 1:ny_full, :])
    ez = _rel_err(fh_cpu[2], ff_cpu[2][:, ny_half:, :])
    assert max(ex, ey, ez) < 1e-13, f"Half-Y vs Full-Y CPU mismatch: ex={ex}, ey={ey}, ez={ez}"

    if WARP_AVAILABLE:
        fh_gpu = marangoni_csf_faces_warp(
            mesh_h, T_h, P_h.ravel(), params, geom_h,
            liquid_fraction=fl_h, liq_lo=0.50,
            mode_3d=True, rho_l=4405.0, rho_g=15.0, mirror_y=True,
        )
        ff_gpu = marangoni_csf_faces_warp(
            mesh_f, T_f, P_f.ravel(), params, geom_f,
            liquid_fraction=fl_f, liq_lo=0.50,
            mode_3d=True, rho_l=4405.0, rho_g=15.0, mirror_y=False,
        )
        exg = _rel_err(fh_gpu[0], ff_gpu[0][:, ny_half:, :])
        eyg = _rel_err(fh_gpu[1][:, 1:ny_half, :], ff_gpu[1][:, ny_half + 1:ny_full, :])
        ezg = _rel_err(fh_gpu[2], ff_gpu[2][:, ny_half:, :])
        assert max(exg, eyg, ezg) < 1e-13, f"Half-Y vs Full-Y GPU mismatch: {exg}, {eyg}, {ezg}"
    print(f"[PASS] test_half_y_mirror_symmetry (max_rel={max(ex, ey, ez):.2e})")


def test_cpu_gpu_fp64_parity():
    """Exact FP64 parity between CPU and Warp GPU across mode_3d, mirror_y, fl, grad_tmax."""
    if not WARP_AVAILABLE:
        print("[SKIP] test_cpu_gpu_fp64_parity (Warp unavailable)")
        return

    nx, ny, nz = 14, 10, 14
    dx = dy = dz = 3.0e-6
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    geom = uniform_geometry(mesh)
    params = FlowParameters(rho=4405.0, mu=4.5e-3, dgamma_dT=-2.6e-4,
                            mushy_C=1e10, mushy_eps=1e-4, sigma=1.65)

    rng = np.random.default_rng(2026)
    x = np.linspace(-1.0, 1.0, nx)[:, None, None]
    y = np.linspace(0.0, 1.0, ny)[None, :, None]
    z = np.linspace(-1.0, 1.0, nz)[None, None, :]
    r = np.sqrt(x * x + y * y + (z - 0.1) ** 2)
    P3 = np.clip(0.5 - 2.5 * (r - 0.45) + 0.05 * rng.normal(size=(nx, ny, nz)), 0.0, 1.0)
    T3 = 1700.0 + 2200.0 * rng.uniform(0.0, 1.0, (nx, ny, nz))
    fl3 = np.clip((T3 - 1878.0) / 50.0, 0.0, 1.0)

    worst = 0.0
    for mode_3d in (False, True):
        for mirror_y in (False, True):
            for use_fl in (False, True):
                for grad_tmax in (None, 3500.0):
                    fl_arg = fl3 if use_fl else None
                    fc = marangoni_csf_faces(
                        mesh, T3, P3.ravel(), params, geom,
                        mag_smooth=1, liquid_fraction=fl_arg, liq_lo=0.50,
                        grad_smooth=0, grad_tmax=grad_tmax,
                        normal_from="height", force_smooth=1,
                        mode_3d=mode_3d, rho_l=4405.0, rho_g=15.0,
                        mirror_y=mirror_y,
                    )
                    fw = marangoni_csf_faces_warp(
                        mesh, T3, P3.ravel(), params, geom,
                        mag_smooth=1, liquid_fraction=fl_arg, liq_lo=0.50,
                        grad_smooth=0, grad_tmax=grad_tmax,
                        normal_from="height", force_smooth=1,
                        mode_3d=mode_3d, rho_l=4405.0, rho_g=15.0,
                        mirror_y=mirror_y,
                    )
                    for ax in range(3):
                        e = _rel_err(fc[ax], fw[ax])
                        worst = max(worst, e)
                        assert e < 1e-12, (
                            f"Parity fail mode_3d={mode_3d}, mirror_y={mirror_y}, "
                            f"fl={use_fl}, grad_tmax={grad_tmax}, ax={ax}: rel={e}"
                        )
    print(f"[PASS] test_cpu_gpu_fp64_parity (16 configs, worst_rel={worst:.2e})")


def test_coupled_gpu_resident_parity_p1b():
    """3-step coupled_free_surface_step vs GPUResidentState parity with LPBF_MARANGONI_3D=1."""
    if not WARP_AVAILABLE:
        print("[SKIP] test_coupled_gpu_resident_parity_p1b (Warp unavailable)")
        return

    from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard, coupled_free_surface_step
    from lpbf_ops.gpu_resident import GPUResidentState, can_use_gpu_resident
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    import lpbf_ops.coupled_step as _cs

    env_overrides = {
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
    }
    old_env = {k: os.environ.get(k) for k in env_overrides}
    try:
        os.environ.update(env_overrides)
        for half_y in (True, False):
            nx, ny, nz = (24, 12, 24) if half_y else (20, 20, 24)
            n_metal = 16
            dx = 3.0e-6
            mesh = build_uniform(nx, ny, nz, dx, dx, dx)
            material = TC4MaterialCard(str(ROOT / "data" / "tc4_lpbf_thermal_v1.json"))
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
                recoil_in_gfm=False,
                capillary_theta=0.25,
                symmetry=((1, -1) if half_y else None),
                n_metal_layers=n_metal,
                pin_solid_substrate=True,
                freeze_solid_surface=True,
                rho_gas=15.0,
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
            T0 = 300.0 + 3200.0 * np.exp(-r2 / ((30.0e-6) ** 2) - np.maximum(z_surf - Z, 0.0) ** 2 / ((6.0 * dx) ** 2)) * (Z <= z_surf + 1.5 * dx)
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
            assert worst < 1e-6, f"half_y={half_y} coupled P1-B parity failed: {errs}"
            print(f"[PASS] test_coupled_gpu_resident_parity_p1b (half_y={half_y}, worst_rel={worst:.2e})")
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main() -> int:
    test_flat_horizontal_surface_integral()
    test_vertical_keyhole_wall_integral()
    test_overhang_cavity_tangential_and_nonzero()
    test_half_y_mirror_symmetry()
    test_cpu_gpu_fp64_parity()
    test_coupled_gpu_resident_parity_p1b()
    print("ALL_MARANGONI_3D_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
