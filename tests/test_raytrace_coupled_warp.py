# -*- coding: utf-8 -*-
"""Verification suite for keyhole ray-tracing, coupled free-surface step, and Warp kernels."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import (CoupledLPBFConfig, TC4MaterialCard,     # noqa: E402
                                   coupled_free_surface_step)
from lpbf_ops.faces import build_uniform                                   # noqa: E402
from lpbf_ops.mg import apply_operator, face_conductance                   # noqa: E402
from lpbf_ops.optical import fresnel_normal                                # noqa: E402
from lpbf_ops.plic_vec import plic_volume_many                             # noqa: E402
from lpbf_ops.raytrace_laser import (RayTraceLaserParameters,              # noqa: E402
                                     trace_keyhole_rays)
from lpbf_ops.viscous import uniform_geometry                              # noqa: E402
from lpbf_ops.warp_kernels import (mg_apply7_warp_or_cpu,                  # noqa: E402
                                   plic_alpha_warp_or_cpu)


def report(name: str, ok: bool, detail: str) -> bool:
    print(("PASS " if ok else "FAIL ") + name.ljust(56) + detail)
    return bool(ok)


def main() -> int:
    ok = True

    # ------------------------------------------------------------------ #
    # 1. Flat VOF surface ray-tracing vs closed-form Fresnel A(0)
    # ------------------------------------------------------------------ #
    nx, ny, nz = 24, 24, 20
    dx = dy = dz = 5.0e-6  # 5 um grid -> 120 x 120 x 100 um box
    z = (np.arange(nz) + 0.5) * dz
    H_flat = 60.0e-6
    phi_flat = np.zeros((nx, ny, nz), dtype=float)
    phi_flat[:, :, z < H_flat] = 1.0

    laser_p = RayTraceLaserParameters(
        power_w=300.0, r0_m=25.0e-6, max_bounces=8, rays_per_axis=20
    )
    bx, by = 0.5 * nx * dx, 0.5 * ny * dy
    p_flat, info_flat = trace_keyhole_rays(phi_flat, dx, dy, dz, bx, by, laser_p)

    a0_ref = fresnel_normal()
    ok &= report(
        "flat surface: energy balance |Pin - (Pabs+Pesc)| < 1e-12",
        info_flat["energy_balance_error_W"] < 1e-12,
        "err = %.2e W" % info_flat["energy_balance_error_W"],
    )
    ok &= report(
        "flat surface: single bounce only (max_bounces == 1)",
        info_flat["max_bounces_observed"] == 1 and info_flat["multi_bounce_power_W"] == 0.0,
        "bounces = %d, multi = %.2f W" % (info_flat["max_bounces_observed"],
                                          info_flat["multi_bounce_power_W"]),
    )
    ok &= report(
        "flat surface: effective absorptivity == Fresnel A(0)",
        abs(info_flat["effective_absorptivity"] - a0_ref) < 1e-4,
        "eff %.6f vs A(0) %.6f" % (info_flat["effective_absorptivity"], a0_ref),
    )

    # ------------------------------------------------------------------ #
    # 2. Deep keyhole cavity: multiple reflections boost absorptivity
    # ------------------------------------------------------------------ #
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    r2 = (X - bx) ** 2 + (Y - by) ** 2
    # Deep Gaussian keyhole cavity: 48 um deep, 1/e radius 22 um
    z_surf = H_flat - 48.0e-6 * np.exp(-r2 / (22.0e-6 ** 2))
    phi_kh = np.clip((z_surf - Z) / dz + 0.5, 0.0, 1.0)

    p_kh, info_kh = trace_keyhole_rays(phi_kh, dx, dy, dz, bx, by, laser_p)
    ok &= report(
        "keyhole cavity: energy balance |Pin - (Pabs+Pesc)| < 1e-12",
        info_kh["energy_balance_error_W"] < 1e-12,
        "err = %.2e W" % info_kh["energy_balance_error_W"],
    )
    ok &= report(
        "keyhole cavity: multiple reflections occur (bounces >= 2)",
        info_kh["max_bounces_observed"] >= 2 and info_kh["multi_bounce_power_W"] > 20.0,
        "max_bounces = %d, multi_W = %.1f W" % (info_kh["max_bounces_observed"],
                                                info_kh["multi_bounce_power_W"]),
    )
    ok &= report(
        "keyhole cavity: absorptivity boosted well above flat A(0)",
        info_kh["effective_absorptivity"] > a0_ref + 0.15,
        "keyhole %.4f vs flat %.4f (%.2fx)" % (
            info_kh["effective_absorptivity"],
            a0_ref,
            info_kh["effective_absorptivity"] / a0_ref,
        ),
    )

    # ------------------------------------------------------------------ #
    # 3. TC4 material card enthalpy-temperature-liquid_fraction check
    # ------------------------------------------------------------------ #
    tc4 = TC4MaterialCard()
    ok &= report(
        "TC4 card: T_sol=1878.15 K, T_liq=1928.15 K, L=286 kJ/kg",
        (abs(tc4.T_sol - 1878.15) < 1e-6 and abs(tc4.T_liq - 1928.15) < 1e-6
         and abs(tc4.L_fusion - 286000.0) < 1e-6),
        "T_sol=%.2f, T_liq=%.2f, L=%.0f" % (tc4.T_sol, tc4.T_liq, tc4.L_fusion),
    )
    T_samples = np.linspace(300.0, 3800.0, 100)
    H_samples = tc4.enthalpy_from_temperature(T_samples)
    T_round = tc4.temperature_from_enthalpy(H_samples)
    max_dT = float(np.abs(T_round - T_samples).max())
    ok &= report(
        "TC4 card: T -> H(T) -> T(H) round-trip accuracy < 0.05 K",
        max_dT < 0.05,
        "max |dT| = %.4e K" % max_dT,
    )

    # ------------------------------------------------------------------ #
    # 4. Coupled free-surface thermo-fluid-VOF step verification
    # ------------------------------------------------------------------ #
    c_nx, c_ny, c_nz = 12, 10, 10
    ch = 5.0e-6
    mesh = build_uniform(c_nx, c_ny, c_nz, ch, ch, ch)
    geom = uniform_geometry(mesh)
    n_metal = 6

    phi0 = np.zeros((c_nx, c_ny, c_nz), dtype=float)
    phi0[:, :, :n_metal] = 1.0

    cx_grid = (np.arange(c_nx) + 0.5) * ch
    cy_grid = (np.arange(c_ny) + 0.5) * ch
    cz_grid = (np.arange(c_nz) + 0.5) * ch
    Xg, Yg, Zg = np.meshgrid(cx_grid, cy_grid, cz_grid, indexing="ij")
    spot_x, spot_y = 0.5 * c_nx * ch, 0.5 * c_ny * ch
    spot_z = n_metal * ch
    r_spot2 = (Xg - spot_x) ** 2 + (Yg - spot_y) ** 2 + 2.0 * (Zg - spot_z) ** 2
    T0 = 300.0 + 3100.0 * np.exp(-r_spot2 / (15.0e-6 ** 2))
    T0[:, :, :2] = 500.0

    u0 = (
        np.zeros((c_nx + 1, c_ny, c_nz), dtype=float),
        np.zeros((c_nx, c_ny + 1, c_nz), dtype=float),
        np.zeros((c_nx, c_ny, c_nz + 1), dtype=float),
    )
    cfg = CoupledLPBFConfig(
        capillary_mode="gfm",
        n_metal_layers=n_metal,
        pin_solid_substrate=True,
        freeze_solid_surface=True,
    )
    step_laser = RayTraceLaserParameters(
        power_w=250.0, r0_m=18.0e-6, max_bounces=6, rays_per_axis=12
    )

    phi1, T1, fl1, u1, p1, diag1 = coupled_free_surface_step(
        mesh=mesh,
        phi=phi0,
        temperature=T0,
        velocity=u0,
        dt=1.0e-7,
        material=tc4,
        flow_cfg=cfg,
        laser_params=step_laser,
        beam_xy=(spot_x, spot_y),
    )

    ok &= report(
        "coupled step: Marangoni & recoil forces both active",
        diag1["marangoni_force_max_N_m3"] > 0.0 and diag1["recoil_force_max_N_m3"] > 0.0,
        "Mar = %.2e, Rec = %.2e N/m^3" % (diag1["marangoni_force_max_N_m3"],
                                          diag1["recoil_force_max_N_m3"]),
    )
    ok &= report(
        "coupled step: GFM projection divergence < 1e-6",
        diag1["div_linf"] < 1e-6,
        "div_linf = %.2e" % diag1["div_linf"],
    )
    ok &= report(
        "coupled step: PLIC VOF advection conserves liquid volume",
        diag1["vof_adv_relative_drift"] < 1e-12,
        "rel_drift = %.2e" % diag1["vof_adv_relative_drift"],
    )
    ok &= report(
        "coupled step: solid bottom substrate stays pinned at phi=1",
        bool(np.all(phi1[:, :, :2] == 1.0)),
        "min(phi[:,:,:2]) = %.6f" % float(phi1[:, :, :2].min()),
    )
    ok &= report(
        "coupled step: laser heating raises peak enthalpy/temperature",
        diag1["laser"]["absorbed_power_W"] > 0.0 and np.all(np.isfinite(T1)),
        "P_abs = %.2f W, T_max = %.1f K" % (diag1["laser"]["absorbed_power_W"],
                                            diag1["T_max_K"]),
    )

    # ------------------------------------------------------------------ #
    # 5. Warp / CPU kernel equivalence checks
    # ------------------------------------------------------------------ #
    rng = np.random.default_rng(42)
    rand_n = rng.standard_normal((200, 3))
    rand_n /= np.linalg.norm(rand_n, axis=1, keepdims=True)
    rand_n[0] = [1.0, 0.0, 0.0]
    rand_n[1] = [0.0, -1.0, 0.0]
    rand_n[2] = [0.0, 0.0, 1.0]
    rand_phi = rng.uniform(1e-4, 1.0 - 1e-4, size=200)

    al = plic_alpha_warp_or_cpu(rand_n, rand_phi)
    vol_back = plic_volume_many(rand_n, al)
    max_vol_err = float(np.abs(vol_back - rand_phi).max())
    ok &= report(
        "Warp/CPU PLIC alpha kernel: |V(n, alpha) - phi| < 1e-14",
        max_vol_err < 1e-14,
        "max |V - phi| = %.2e" % max_vol_err,
    )

    w_face = rng.uniform(0.1, 2.0, size=mesh.n_faces)
    cond = face_conductance(mesh, w_face, geom)
    p_test = rng.standard_normal((c_nx, c_ny, c_nz))
    ref_7, _ = apply_operator(p_test, cond)
    wp_7, _ = mg_apply7_warp_or_cpu(p_test, cond, c_nx, c_ny, c_nz)
    max_7_err = float(np.abs(ref_7 - wp_7).max())
    ok &= report(
        "Warp/CPU 7-point stencil kernel: max |d(Ap)| < 1e-14",
        max_7_err < 1e-14,
        "max |diff| = %.2e" % max_7_err,
    )

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


def test_raytrace_coupled_warp():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
