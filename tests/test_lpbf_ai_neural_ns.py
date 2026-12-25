# -*- coding: utf-8 -*-
"""Unit & physics-theorem tests for Neural-NS v3.0 (MimeticDualManifoldNS)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ai import (
    MimeticDualManifoldNS,
    build_local_ns_features_torch,
    build_universal_ns_cond,
    compute_edge_free_masks,
    mac_divergence_3d,
    mimetic_curl_mac_3d,
)


def test_mimetic_curl_exact_divergence_solid_blocking_and_thin_film():
    """Verify exact discrete Stokes theorem on a keyhole with a 1-cell liquid bottom film."""
    torch.manual_seed(0)
    B, Nx, Ny, Nz = 1, 16, 10, 18
    solid = torch.zeros((B, 1, Nx, Ny, Nz), dtype=torch.float64)
    # Solid substrate for z < 6, except melt pool pocket at x in [5, 11), y in [0, 5), z in [5, 10)
    solid[:, :, :, :, :6] = 1.0
    # Carve a 1-cell-thick liquid bottom film at z = 5 with void above at z = 6..17!
    solid[:, :, 5:11, 0:5, 5] = 0.0

    Ax = torch.randn((B, 1, Nx, Ny + 1, Nz + 1), dtype=torch.float64)
    Ay = torch.randn((B, 1, Nx + 1, Ny, Nz + 1), dtype=torch.float64)
    Az = torch.randn((B, 1, Nx + 1, Ny + 1, Nz), dtype=torch.float64)

    ux, uy, uz, u_cell = mimetic_curl_mac_3d(Ax, Ay, Az, solid, half_y=True)

    # 1. Exact machine-zero MAC divergence in EVERY cell
    div = mac_divergence_3d(ux, uy, uz)
    assert float(div.abs().max()) < 1e-14, f"Non-zero MAC divergence: {div.abs().max()}"

    # 2. Exact zero normal velocity on y=0 mirror symmetry plane
    assert float(uy[:, :, :, 0, :].abs().max()) == 0.0

    # 3. Exact zero velocity on EVERY face touching ANY solid cell
    s = solid > 0.5
    solid_x = s[:, :, :-1, :, :] | s[:, :, 1:, :, :]
    solid_y = s[:, :, :, :-1, :] | s[:, :, :, 1:, :]
    solid_z = s[:, :, :, :, :-1] | s[:, :, :, :, 1:]
    assert float(ux[:, :, 1:-1, :, :][solid_x].abs().max()) == 0.0
    assert float(uy[:, :, :, 1:-1, :][solid_y].abs().max()) == 0.0
    assert float(uz[:, :, :, :, 1:-1][solid_z].abs().max()) == 0.0

    # 4. 1-cell-thick liquid film at z=5 MUST still allow nonzero tangential ux & top free-surface uz!
    ux_film = ux[:, :, 6:10, 0:4, 5]
    uz_top = uz[:, :, 6:10, 0:4, 6]
    uz_bot = uz[:, :, 6:10, 0:4, 5]  # touches solid z=4
    assert float(uz_bot.abs().max()) == 0.0, "Bottom face into solid must be strictly zero"
    assert float(ux_film.abs().max()) > 0.1, "1-cell liquid film must allow tangential squeezing flow!"
    assert float(uz_top.abs().max()) > 0.1, "Free surface above 1-cell liquid film must allow normal motion!"


def test_neural_ns_exact_translation_invariance_and_laser_blindness():
    """Verify MimeticDualManifoldNS is strictly coordinate-free & translation-equivariant in z."""
    torch.manual_seed(42)
    B, Nx, Ny, Nz = 1, 20, 10, 28

    def make_scene(z_shift: int):
        phi = torch.zeros((B, 1, Nx, Ny, Nz), dtype=torch.float32)
        T = torch.full((B, 1, Nx, Ny, Nz), 300.0, dtype=torch.float32)
        u = torch.zeros((B, 3, Nx, Ny, Nz), dtype=torch.float32)
        z_surf = 12 + z_shift
        phi[:, :, :, :, :z_surf] = 1.0
        # Hot keyhole cavity at x=10, y=0..2, z=z_surf-4..z_surf
        phi[:, :, 8:12, 0:3, z_surf - 3 : z_surf] = 0.0
        T[:, :, 6:14, 0:5, z_surf - 6 : z_surf] = 2400.0
        T[:, :, 8:12, 0:3, z_surf - 4 : z_surf - 2] = 4200.0
        u[:, 2, 8:12, 0:3, z_surf - 4 : z_surf - 2] = -3.0
        from lpbf_ai import phi_to_narrow_sdf
        sdf = torch.from_numpy(phi_to_narrow_sdf(phi[0, 0].numpy(), band_cells=6.0))[None, None]
        return phi, sdf, T, u

    phi_a, sdf_a, T_a, u_a = make_scene(z_shift=0)
    phi_b, sdf_b, T_b, u_b = make_scene(z_shift=5)

    fa, sa, _ = build_local_ns_features_torch(
        phi_a, sdf_a, T_a, u_a, dx=4e-6, T_sol=1878.0, T_liq=1928.0,
        T_boil=3560.0, L_vap=1.05e7, M_mol=0.047867, rho_l=4420.0, half_y=True,
    )
    fb, sb, _ = build_local_ns_features_torch(
        phi_b, sdf_b, T_b, u_b, dx=4e-6, T_sol=1878.0, T_liq=1928.0,
        T_boil=3560.0, L_vap=1.05e7, M_mol=0.047867, rho_l=4420.0, half_y=True,
    )
    # Interior shifted features must match identically (proving ZERO z-coordinate leakage!)
    diff_feat = (fa[:, :, :, :, 2:20] - fb[:, :, :, :, 7:25]).abs().max().item()
    assert diff_feat < 1e-5, f"Coordinate leakage detected in local NS features: {diff_feat}"

    # Model output on shifted scene must also be translation-equivariant!
    model = MimeticDualManifoldNS(in_ch=21, cond_in=3, local_ch=16, dim=32, depth=2, heads=2, n_slices_s=8, n_slices_v=8).eval()
    cond = torch.from_numpy(build_universal_ns_cond(0.5e-6, 4e-6, 4420.0)[None])
    with torch.no_grad():
        out_a = model(fa, cond, sa)
        out_b = model(fb, cond, sb)

    assert float(mac_divergence_3d(out_a["ux_mac"], out_a["uy_mac"], out_a["uz_mac"]).abs().max()) < 1e-5
    # Active melt pool velocity must be identical under z-shift!
    u_diff = (out_a["u_cell"][:, :, 6:14, 0:5, 6:13] - out_b["u_cell"][:, :, 6:14, 0:5, 11:18]).abs().max().item()
    u_scale = float(out_a["u_cell"][:, :, 6:14, 0:5, 6:13].abs().max().item()) + 1e-6
    assert u_diff / u_scale < 1e-4, f"Model broke z-translation equivariance: rel_diff={u_diff/u_scale:.3e}"


def test_mimetic_curl_representability_on_real_keyhole_snapshot():
    """Verify MimeticCurlMAC can represent a real Bayat P170 deep-keyhole CFD velocity field."""
    snap_dir = ROOT / "runs" / "local_optikin_10us" / "snapshots_0p5us"
    snaps = sorted(snap_dir.glob("*.npz")) if snap_dir.exists() else []
    if len(snaps) < 2:
        pytest.skip("Local 10 us snapshot dataset not present")
    snap_path = snaps[-2]
    d = np.load(snap_path)
    phi = d["phi"].astype(np.float32)
    T = d["T"].astype(np.float32)
    u = d["u"].astype(np.float32)  # (3, Nx, Ny, Nz)
    n_metal = int(d["n_metal"])
    # Crop active melt-pool window around beam
    bx_idx = int(round(float(d["beam_x_m"]) / float(d["dx"])))
    x0, x1 = max(0, bx_idx - 20), min(phi.shape[0], bx_idx + 20)
    z0, z1 = max(0, n_metal - 24), min(phi.shape[2], n_metal + 20)
    phi_w = torch.from_numpy(phi[x0:x1, :, z0:z1][None, None])
    T_w = torch.from_numpy(T[x0:x1, :, z0:z1][None, None])
    u_gt = torch.from_numpy(u[:, x0:x1, :, z0:z1][None])

    fl = torch.clamp((T_w - 1878.0) / (1928.0 - 1878.0), 0.0, 1.0)
    solid = ((phi_w >= 0.05) & (fl < 0.25)).float()
    liq = ((phi_w >= 0.05) & (fl >= 0.25)).float()
    assert liq.sum().item() > 50

    _, _, Nx, Ny, Nz = phi_w.shape
    Ax = torch.zeros((1, 1, Nx, Ny + 1, Nz + 1), requires_grad=True)
    Ay = torch.zeros((1, 1, Nx + 1, Ny, Nz + 1), requires_grad=True)
    Az = torch.zeros((1, 1, Nx + 1, Ny + 1, Nz), requires_grad=True)
    opt = torch.optim.Adam([Ax, Ay, Az], lr=0.4)
    for _ in range(180):
        opt.zero_grad()
        ux, uy, uz, u_c = mimetic_curl_mac_3d(Ax, Ay, Az, solid, half_y=True)
        loss = (((u_c - u_gt) ** 2) * liq).sum() / liq.sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        ux, uy, uz, u_c = mimetic_curl_mac_3d(Ax, Ay, Az, solid, half_y=True)
        div_max = float(mac_divergence_3d(ux, uy, uz).abs().max())
        m = liq.expand_as(u_gt) > 0.5
        a, b = u_c[m], u_gt[m]
        cos_sim = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-8))
        rel_l2 = float((a - b).norm() / (b.norm() + 1e-8))

    assert div_max < 1e-5, f"Non-zero MAC divergence: {div_max}"
    assert cos_sim > 0.96, f"Mimetic curl failed to represent real keyhole flow: cos={cos_sim:.4f}, rel_l2={rel_l2:.4f}"


def test_embed_window_mac_velocity_preserves_exact_global_divergence():
    """Verify embedding window MAC velocity into full 3D domain preserves exact div_MAC == 0 everywhere."""
    from lpbf_ai import WindowSpec
    from lpbf_ai.neural_ns import embed_window_mac_velocity

    torch.manual_seed(7)
    spec = WindowSpec(nx_back=12, nx_front=12, ny=10, nz_below=16, nz_above=8)
    wx, wy, wz = spec.shape
    solid = torch.zeros((1, 1, wx, wy, wz), dtype=torch.float64)
    solid[:, :, :, :, :10] = 1.0
    solid[:, :, 8:16, 0:5, 8:14] = 0.0
    Ax = torch.randn((1, 1, wx, wy + 1, wz + 1), dtype=torch.float64)
    Ay = torch.randn((1, 1, wx + 1, wy, wz + 1), dtype=torch.float64)
    Az = torch.randn((1, 1, wx + 1, wy + 1, wz), dtype=torch.float64)
    ux_w, uy_w, uz_w, _ = mimetic_curl_mac_3d(Ax, Ay, Az, solid, half_y=True)

    full_shape = (40, 10, 40)
    ux_f, uy_f, uz_f = embed_window_mac_velocity(
        ux_w[0, 0].numpy(), uy_w[0, 0].numpy(), uz_w[0, 0].numpy(),
        full_shape=full_shape, n_metal=24, beam_x_m=20 * 4e-6, dx=4e-6, spec=spec,
    )
    assert ux_f.shape == (41, 10, 40)
    assert uy_f.shape == (40, 11, 40)
    assert uz_f.shape == (40, 10, 41)
    div_full = mac_divergence_3d(
        torch.from_numpy(ux_f[None, None]),
        torch.from_numpy(uy_f[None, None]),
        torch.from_numpy(uz_f[None, None]),
    )
    assert float(div_full.abs().max()) < 1e-13, f"Global embedded MAC div non-zero: {div_full.abs().max()}"


def test_gpu_narrow_sdf_matches_zero_level_set():
    """Verify separable GPU narrow-band Euclidean SDF matches scipy phi_to_narrow_sdf to <1e-4."""
    from lpbf_ai import gpu_narrow_sdf_torch, phi_to_narrow_sdf

    phi = torch.zeros((1, 1, 18, 12, 18), dtype=torch.float32)
    phi[:, :, :, :, :9] = 1.0
    phi[:, :, 6:12, 0:5, 6:9] = 0.0
    phi[:, :, 8:10, 0:2, 5] = 0.35
    sdf_gpu = gpu_narrow_sdf_torch(phi, band=6.0)[0, 0].numpy()
    sdf_cpu = phi_to_narrow_sdf(phi[0, 0].numpy(), band_cells=6.0)
    max_diff = float(np.abs(sdf_gpu - sdf_cpu).max())
    assert max_diff < 1e-4, f"GPU narrow EDT drifted from scipy EDT: max_diff={max_diff:.3e}"


def test_fast_fp32_transport_conservation_and_t_max_stability():
    """Verify FastWarpTransportEngine conserves metal mass & prevents gas/sliver T_max spikes."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FastWarpTransportEngine test")
    snap_dir = ROOT / "runs" / "local_optikin_10us" / "snapshots_0p5us"
    card = ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json"
    snaps = sorted(snap_dir.glob("*.npz")) if snap_dir.exists() else []
    if len(snaps) < 19 or not card.exists():
        pytest.skip("Local 10 us snapshot dataset not present")

    os.environ.update({
        "LPBF_SINGLE_PHASE_VOID": "1",
        "LPBF_VOID_BASELINE": "plic",
        "LPBF_CELL_ALIGNED_RAYS": "1",
        "LPBF_RAY_SUBCELL": "2",
        "LPBF_RAY_SMOOTH_PASSES": "0",
    })
    from lpbf_ops.coupled_step import TC4MaterialCard
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    from lpbf_ai import FastWarpTransportEngine

    d = np.load(snaps[18])
    phi0 = d["phi"].astype(np.float32)
    T0 = d["T"].astype(np.float32)
    u0 = d["u"].astype(np.float32)
    mat = TC4MaterialCard(card)
    lp = RayTraceLaserParameters(
        power_w=float(d["power_w"]), r0_m=float(d["r0_m"]),
        max_bounces=16, rays_per_axis=24, beer_lambert_ell_m=2.0e-6,
        y_symmetry=bool(d["half_y"]),
    )
    eng = FastWarpTransportEngine(
        shape=phi0.shape, dx=float(d["dx"]), n_metal=int(d["n_metal"]),
        material=mat, laser_params=lp, half_y=bool(d["half_y"]),
        T_boil=float(d["T_boil"]), L_vap=float(d["L_vap"]),
        M_mol=float(d["M_mol"]), evap_factor=float(d["evap_factor"]),
    )
    eng.sync_from_numpy(phi0, T0, u0, np.zeros_like(phi0, dtype=bool))
    info = eng.advance_substage(0.25e-6, (float(d["beam_x_m"]), float(d["beam_y_m"])), float(d["power_w"]))
    phi1, T1, _, _ = eng.read_state_numpy()
    dv = abs(float(phi1.sum()) - float(phi0.sum())) / max(float(phi0.sum()), 1.0)
    assert dv < 5e-4, f"FastWarpTransportEngine volume drift too high: {dv:.3e}"
    assert float(T1.max()) < 5600.0, f"FastWarpTransportEngine T_max spike: {T1.max():.1f} K"
    assert 0.3 <= info["eta_eff"] <= 0.90, f"Unexpected eta_eff: {info['eta_eff']:.4f}"


