"""Unit, physics-invariant, and end-to-end integration tests for OS-GeoTransolver (Scheme A)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.raytrace_laser import RayTraceLaserParameters
from lpbf_ai import (
    DualManifoldTransolver3D,
    EnthalpyConverterTorch,
    ExactThermalStrangStep,
    HybridSingleTrackSolver,
    OSGeoTransolver3D,
    OSGeoTransolverLoss,
    OptiKinTransolver3D,
    StrangOptiKinTransolver3D,
    UNet3DBaseline,
    WindowSpec,
    build_condition_vector_np,
    build_window_features_np,
    compute_dilated_cold_mask_np,
    compute_surface_geometry_and_forces_torch,
    compute_surface_geometry_torch,
    extract_moving_window_np,
    helmholtz_velocity_3d,
    phi_to_narrow_sdf,
    scatter_moving_window_np,
    sdf_to_phi_torch,
    semi_lagrangian_advect_3d,
    volume_conserving_shift_sdf,
)
from lpbf_ai.physics_losses import discrete_divergence_3d


def test_narrow_sdf_roundtrip_and_volume_conservation():
    """Scheme A narrow-band SDF round-trip & exact narrow-band volume conservation shift."""
    phi = np.zeros((16, 12, 20), dtype=np.float32)
    phi[:, :, :12] = 1.0
    # Carve a keyhole-like depression in the center
    phi[6:10, 0:4, 6:12] = 0.0
    sdf = phi_to_narrow_sdf(phi, band_cells=4.0)

    assert sdf.shape == phi.shape
    assert float(sdf.min()) >= -4.0 - 1e-6
    assert float(sdf.max()) <= 4.0 + 1e-6
    # Sign consistency: positive inside metal, negative in void
    assert (sdf[phi > 0.5] > 0.0).all()
    assert (sdf[phi < 0.5] < 0.0).all()

    # Perturb SDF globally by +0.35 cells and recover exact volume via bisection shift
    sdf_t = torch.from_numpy(sdf[None, None]) + 0.35
    mobile = torch.ones_like(sdf_t)
    target_vol = torch.tensor(float(phi.sum()), dtype=torch.float32).view(1, 1, 1, 1, 1)
    sdf_fixed = volume_conserving_shift_sdf(sdf_t, target_vol, mobile, sharpness=3.0, band_cells=4.0, n_iters=18)
    phi_fixed = sdf_to_phi_torch(sdf_fixed, sharpness=3.0)
    rel_err = abs(float(phi_fixed.sum().item()) - float(phi.sum())) / float(phi.sum())
    assert rel_err < 2.0e-4, f"Volume conservation drift too high: {rel_err:.3e}"


def test_enthalpy_converter_exact_parity_and_high_temp_monotonicity():
    """EnthalpyConverterTorch matches TC4MaterialCard across solid/mushy/liquid and stays monotone to 6500 K."""
    mat = TC4MaterialCard(ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json")
    conv = EnthalpyConverterTorch(mat, T_amb=300.0, device="cpu")

    T_probe = torch.tensor([300.0, 1000.0, mat.T_sol - 5.0, 0.5 * (mat.T_sol + mat.T_liq),
                            mat.T_liq + 5.0, 3000.0, 4200.0, 5800.0, 6500.0], dtype=torch.float32)
    H_norm = conv.temp_to_H_norm(T_probe)
    # Strictly increasing even above 4500 K!
    assert (H_norm[1:] > H_norm[:-1]).all()
    # Exact round-trip inversion within < 0.5 K across the entire range including latent heat plateau
    T_rec = conv.H_norm_to_temp(H_norm)
    max_err_K = float((T_rec - T_probe).abs().max().item())
    assert max_err_K < 0.5, f"Enthalpy round-trip error {max_err_K:.3f} K exceeds 0.5 K"


def test_zero_global_x_translation_equivariance():
    """Verify OS-GeoTransolver is strictly invariant to global x-coordinate shift (zero-global-x law)."""
    mat = TC4MaterialCard()
    spec = WindowSpec(nx_back=8, nx_front=8, ny=8, nz_below=12, nz_above=4)
    dx = 4.0e-6

    # Build two global grids where the exact same melt-pool & laser spot are shifted by +20 cells in x
    nx, ny, nz, n_metal = 60, 8, 20, 12
    phi_a = np.zeros((nx, ny, nz), dtype=np.float32)
    phi_a[:, :, :n_metal] = 1.0
    T_a = np.full((nx, ny, nz), 300.0, dtype=np.float32)
    u_a = np.zeros((3, nx, ny, nz), dtype=np.float32)
    q_a = np.zeros((nx, ny, nz), dtype=np.float32)
    pw_a = np.zeros((nx, ny, nz), dtype=np.float32)

    # Put localized feature around ix = 16
    phi_a[15:18, 0:2, 9:12] = 0.0
    T_a[14:19, 0:3, 8:12] = 2800.0
    q_a[16, 0, 8] = 1.0e14
    bx_a = 16.0 * dx

    shift = 20
    phi_b = np.roll(phi_a, shift, axis=0)
    T_b = np.roll(T_a, shift, axis=0)
    u_b = np.roll(u_a, shift, axis=1)
    q_b = np.roll(q_a, shift, axis=0)
    pw_b = np.roll(pw_a, shift, axis=0)
    bx_b = (16.0 + shift) * dx

    def _extract_feats(phi, T, u, q, pw, bx):
        phi_w = extract_moving_window_np(phi, n_metal, bx, dx, spec, pad_below=1.0, pad_above=0.0)
        T_w = extract_moving_window_np(T, n_metal, bx, dx, spec, pad_below=300.0, pad_above=300.0, pad_side=300.0)
        u_w = extract_moving_window_np(u, n_metal, bx, dx, spec)
        q_w = extract_moving_window_np(q, n_metal, bx, dx, spec)
        pw_w = extract_moving_window_np(pw, n_metal, bx, dx, spec)
        sdf_w = phi_to_narrow_sdf(phi_w, band_cells=spec.sdf_band_cells)
        return build_window_features_np(
            phi_w, sdf_w, T_w, u_w, q_w, pw_w, n_metal, bx, dx,
            r0_m=25.0e-6, speed_m_s=0.5, dt_macro_s=4.0e-6, material=mat, spec=spec,
        )

    fa = _extract_feats(phi_a, T_a, u_a, q_a, pw_a, bx_a)
    fb = _extract_feats(phi_b, T_b, u_b, q_b, pw_b, bx_b)
    assert np.allclose(fa, fb, atol=1e-6, rtol=1e-6), "Features leaked global x coordinate!"

    torch.manual_seed(0)
    model = OSGeoTransolver3D(in_ch=16, cond_in=6, stem_ch=16, dim=32, depth=2, heads=4, n_slices=16).eval()
    cond = torch.from_numpy(build_condition_vector_np(170.0, 0.5, 25e-6, 4e-6, dx, material=mat)[None])
    with torch.no_grad():
        oa = model(torch.from_numpy(fa[None]), cond)
        ob = model(torch.from_numpy(fb[None]), cond)
    assert torch.allclose(oa["sdf_next"], ob["sdf_next"], atol=1e-6)
    assert torch.allclose(oa["H_norm_next"], ob["H_norm_next"], atol=1e-6)
    assert torch.allclose(oa["u_norm_next"], ob["u_norm_next"], atol=1e-6)


def test_model_and_loss_backward_and_zero_divergence():
    """Verify forward/backward finite gradients for OSGeoTransolver3D & UNet3DBaseline, and exact div(u)=0."""
    # Exact divergence-free linear flow: u_x = +x, u_y = +y, u_z = -2z -> du_x/dx + du_y/dy + du_z/dz = 0
    wx, wy, wz = 12, 8, 12
    ix = torch.arange(wx, dtype=torch.float32).view(1, 1, wx, 1, 1).expand(1, 1, wx, wy, wz)
    iy = (torch.arange(wy, dtype=torch.float32) + 0.5).view(1, 1, 1, wy, 1).expand(1, 1, wx, wy, wz)
    iz = torch.arange(wz, dtype=torch.float32).view(1, 1, 1, 1, wz).expand(1, 1, wx, wy, wz)
    u_divfree = torch.cat([ix, iy, -2.0 * iz], dim=1)
    div = discrete_divergence_3d(u_divfree, half_y=True)
    # Interior (including half-y mirror j=0 because u_y(0) = +0.5 -> u_y(-1) = -0.5 -> (1.5 - (-0.5))/2 = 1.0!)
    assert float(div[:, :, 1:-1, :-1, 1:-1].abs().max().item()) < 1e-5

    x = torch.randn(2, 16, 16, 8, 16)
    x[:, 0:1] = torch.sigmoid(x[:, 1:2] * 3.0)
    x[:, 1:2] = x[:, 1:2].clamp(-1.0, 1.0)
    cond = torch.randn(2, 6)
    fmask = torch.zeros(2, 1, 16, 8, 16)
    fmask[:, :, :, :, :4] = 1.0

    tgt = {
        "sdf_gt": (x[:, 1:2] * 4.0).clamp(-4.0, 4.0),
        "phi_gt": x[:, 0:1],
        "H_norm_gt": x[:, 9:10].clamp(min=0.0),
        "fl_gt": torch.ones_like(x[:, 0:1]),
        "u_norm_gt": x[:, 10:13],
    }
    loss_fn = OSGeoTransolverLoss(half_y=True)

    for model in (
        OSGeoTransolver3D(in_ch=16, cond_in=6, stem_ch=16, dim=32, depth=2, heads=4, n_slices=16),
        OptiKinTransolver3D(in_ch=16, cond_in=6, stem_ch=16, dim=32, depth=2, heads=4, n_slices=16, half_y=True),
        UNet3DBaseline(in_ch=16, cond_in=6, base_ch=16),
    ):
        pred = model(x, cond, enforce_volume=False, freeze_cold_mask=fmask)
        # Exact preservation of phi on frozen cells
        assert torch.allclose(pred["phi_next"][fmask > 0.5], x[:, 0:1][fmask > 0.5], atol=1e-6)
        loss, metrics = loss_fn(pred, tgt, freeze_cold_mask=fmask)
        assert torch.isfinite(loss)
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)


def test_semi_lagrangian_advect_3d_exact_shift():
    """Pillar 1B: semi_lagrangian_advect_3d is exact on linear SDF planes and preserves high-CFL centroids."""
    wx, wy, wz = 20, 20, 20
    ix = torch.arange(wx, dtype=torch.float32).view(1, 1, wx, 1, 1).expand(1, 1, wx, wy, wz)
    iy = torch.arange(wy, dtype=torch.float32).view(1, 1, 1, wy, 1).expand(1, 1, wx, wy, wz)
    iz = torch.arange(wz, dtype=torch.float32).view(1, 1, 1, 1, wz).expand(1, 1, wx, wy, wz)
    disp = torch.zeros(1, 3, wx, wy, wz)
    disp[:, 0] = 2.5
    disp[:, 1] = 1.5
    disp[:, 2] = -3.0

    # 1. Exact machine-precision shift on a linear 3D signed-distance plane
    sdf_lin = 0.6 * ix - 0.3 * iy + 0.7 * iz
    adv_lin = semi_lagrangian_advect_3d(sdf_lin, disp, half_y=True)
    exp_lin = 0.6 * (ix - 2.5) - 0.3 * (iy - 1.5) + 0.7 * (iz + 3.0)
    err_lin = float((adv_lin[:, :, 4:-4, 3:-3, 4:-4] - exp_lin[:, :, 4:-4, 3:-3, 4:-4]).abs().max().item())
    assert err_lin < 1.0e-5, f"Linear SDF semi-Lagrangian shift not exact: {err_lin:.3e}"

    # 2. High-CFL Gaussian centroid shift check (interior)
    blob = torch.exp(-((ix - 8.0) ** 2 + (iy - 8.0) ** 2 + (iz - 12.0) ** 2) / 6.0)
    adv = semi_lagrangian_advect_3d(blob, disp, half_y=False)
    w = adv[0, 0]
    cx = float((w * ix[0, 0]).sum() / w.sum())
    cy = float((w * iy[0, 0]).sum() / w.sum())
    cz = float((w * iz[0, 0]).sum() / w.sum())
    assert abs(cx - 10.5) < 0.01 and abs(cy - 9.5) < 0.01 and abs(cz - 9.0) < 0.01


def test_helmholtz_velocity_exact_machine_zero_divergence():
    """Pillar 3A: curl_h(psi) satisfies discrete_divergence_3d == 0 to FP32 precision including j=0."""
    torch.manual_seed(7)
    wx, wy, wz = 16, 10, 16
    psi = torch.randn(2, 3, wx, wy, wz)
    chi = torch.randn(2, 1, wx, wy, wz)
    sdf = torch.full((2, 1, wx, wy, wz), 4.0)  # bulk liquid everywhere
    _, u_sol = helmholtz_velocity_3d(psi, chi, sdf, half_y=True)
    div = discrete_divergence_3d(u_sol, half_y=True)
    # Interior (2:-2 away from replicate boundary pads, INCLUDING j=0 mirror centerline!)
    max_div = float(div[:, :, 2:-2, :-2, 2:-2].abs().max().item())
    assert max_div < 1.0e-5, f"Curl-Helmholtz solenoidal divergence non-zero: {max_div:.3e}"


def test_dilated_cold_mask_unlocks_keyhole_tip():
    """Dilated cold mask keeps substrate 4 cells ahead of keyhole tip mobile while freezing far field."""
    sub = np.ones((24, 12, 24), dtype=bool)
    pw = np.zeros((24, 12, 24), dtype=np.float32)
    T = np.full((24, 12, 24), 300.0, dtype=np.float32)
    q = np.zeros((24, 12, 24), dtype=np.float32)
    q[12, 0, 16] = 1.0e15
    cold = compute_dilated_cold_mask_np(sub, pw, T, q, T_sol=1878.0, dilate_cells=4)
    # 3 cells below heated tip must be UNLOCKED (cold == 0)
    assert cold[12, 0, 13] == 0.0
    # Far substrate corner must stay FROZEN (cold == 1)
    assert cold[0, 11, 0] == 1.0


def test_strang_thermal_stability_and_strang_optikin_backward():
    """Breakthrough 1: ExactThermalStrangStep stays unconditionally stable under intense boiling
    and StrangOptiKinTransolver3D trains end-to-end through Stage C."""
    mat = TC4MaterialCard(ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json")
    strang = ExactThermalStrangStep(mat, dx=4.0e-6, half_y=True, device="cpu")

    phi = torch.zeros(1, 1, 12, 8, 12)
    phi[:, :, :, :, :6] = 1.0
    T0 = torch.full((1, 1, 12, 8, 12), 300.0)
    H0 = strang.enthalpy.temp_to_H_norm(T0)
    q = torch.zeros(1, 1, 12, 8, 12)
    q[:, :, 5:7, 0:2, 5] = 3.0e16  # extreme laser intensity (~keyhole boiling)
    H1, T1, fl1 = strang(phi, H0, q, dt_s=0.5e-6)
    assert torch.isfinite(H1).all() and torch.isfinite(T1).all()
    # Must heat strongly into boiling regime while HK thermostat prevents unphysical blowup (>6500 K)
    assert 2000.0 < float(T1.max().item()) < 6500.0
    # Pure void above metal must stay cleanly at ambient
    assert float(T1[:, :, :, :, 7:].max().item()) < 305.0

    # End-to-end Stage B + Stage C differentiability check
    model = StrangOptiKinTransolver3D(in_ch=17, cond_in=6, stem_ch=16, dim=32, depth=2, heads=4, n_slices=16)
    x17 = torch.randn(1, 17, 12, 8, 12)
    x17[:, 0:1] = phi
    x17[:, 1:2] = (2.0 * phi - 1.0)
    x17[:, 9:10] = H1.detach()
    x17[:, 16:17] = (H1 - H0).detach()
    cond = torch.randn(1, 6)
    pred = model(x17, cond, strang_thermal=strang, q_next_vol=q, dt_half_s=0.25e-6)
    loss = pred["sdf_next"].mean() + pred["H_norm_next"].mean() + pred["u_norm_next"].mean()
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(np.isfinite(g) for g in grads)


def test_dual_manifold_surface_geometry_batch_invariance_and_backward():
    """Breakthrough 2: verify exact normal/Marangoni geometry, exact padded batch invariance
    under variable sparse token counts, and end-to-end Strang backward pass."""
    # 1. Surface geometry check: flat z=6 interface with x-temperature gradient T = 0.5*x + 0.3*z
    wx, wy, wz = 12, 8, 12
    ix = torch.arange(wx, dtype=torch.float32).view(1, 1, wx, 1, 1).expand(1, 1, wx, wy, wz)
    iz = torch.arange(wz, dtype=torch.float32).view(1, 1, 1, 1, wz).expand(1, 1, wx, wy, wz)
    sdf = 6.0 - iz  # positive below z=6 (metal), negative above (gas) -> outward normal = (0, 0, +1)
    T_norm = 0.5 * ix + 0.3 * iz
    geo = compute_surface_geometry_torch(sdf, T_norm, half_y=True)
    # Interior outward normal = (0, 0, +1), curvature = 0, tangential |grad_Gamma T| = |dT/dx| = 0.5 (ignores dT/dz=0.3!)
    assert float((geo[:, 0:1, 2:-2, 1:-1, 2:-2]).abs().max().item()) < 1e-5
    assert float((geo[:, 2:3, 2:-2, 1:-1, 2:-2] - 1.0).abs().max().item()) < 1e-5
    assert float((geo[:, 3:4, 2:-2, 1:-1, 2:-2]).abs().max().item()) < 1e-5
    assert float((geo[:, 4:5, 2:-2, 1:-1, 2:-2] - 0.5).abs().max().item()) < 1e-4

    # 1b. Exact 3D directional surface-force vectors check (Lever 1A):
    #     On flat substrate z=6 (n = (0,0,+1)), recoil must push DOWN (-z), Marangoni must sweep -x (hot->cold)!
    x_force = torch.zeros(1, 17, wx, wy, wz)
    x_force[:, 2:3] = 1.0          # liquid fl = 1
    x_force[:, 6:7] = 2.0          # p_rec_ch = 2.0
    x_force[:, 8:9] = T_norm       # dT/dx = +0.5 -> Marangoni (-x)
    gf = compute_surface_geometry_and_forces_torch(x_force, sdf, half_y=True)
    # f_rec_z == -2.0 (pushes downward into metal!)
    assert float((gf[:, 7:8, 2:-2, 1:-1, 2:-2] + 2.0).abs().max().item()) < 1e-5
    # f_mar_x == -tanh(0.25) < 0 (sweeps from hot +x to cold -x!)
    assert float((gf[:, 11:12, 2:-2, 1:-1, 2:-2] + float(np.tanh(0.25))).abs().max().item()) < 1e-4

    # 1c. Exact Epoch-0 Kinematic Velocity-Interface Hard Coupling check (Lever 1B):
    model_zero = DualManifoldTransolver3D(
        in_ch=17, cond_in=6, local_ch=16, dim=32, depth=2, heads=4, n_slices_s=8, n_slices_v=12, half_y=True
    ).eval()
    x_kin = torch.zeros(1, 17, wx, wy, wz)
    x_kin[:, 1:2] = (sdf / 4.0).clamp(-1.0, 1.0)
    x_kin[:, 0:1] = torch.sigmoid(3.0 * sdf)
    x_kin[:, 12:13] = -10.0  # downward u_norm_z = -10
    cond_kin = torch.zeros(1, 6)
    cond_kin[:, 2] = 0.10    # step_adv = v_ref * dt / dx = 0.10 -> u_kin_z = -1.0 cell!
    with torch.no_grad():
        ok_zero = model_zero(x_kin, cond_kin)
    assert float((ok_zero["u_kin_cells"][:, 2:3, 2:-2, 1:-1, 2:-2] + 1.0).abs().max().item()) < 1e-5

    # 2. Exact batch invariance when sample 0 has FEWER active tokens than sample 1 (padding isolation)
    torch.manual_seed(11)
    model = DualManifoldTransolver3D(
        in_ch=17, cond_in=6, local_ch=16, dim=32, depth=2, heads=4, n_slices_s=8, n_slices_v=12, half_y=True
    )
    # Give non-zero head weights so output actually depends on cross-manifold attention!
    torch.nn.init.normal_(model.head_s.weight, std=0.05)
    torch.nn.init.normal_(model.head_v.weight, std=0.05)
    model.eval()

    x2 = torch.randn(2, 17, wx, wy, wz)
    x2[:, 0:1] = torch.sigmoid(x2[:, 1:2] * 3.0)
    x2[:, 1:2] = x2[:, 1:2].clamp(-1.0, 1.0)
    cond2 = torch.randn(2, 6)
    fmask2 = torch.ones(2, 1, wx, wy, wz)
    fmask2[0, :, 4:8, 0:3, 4:8] = 0.0   # sample 0: 48 active tokens
    fmask2[1, :, 2:10, 0:6, 2:10] = 0.0 # sample 1: 384 active tokens (8x larger!)

    with torch.no_grad():
        out_batched = model(x2, cond2, freeze_cold_mask=fmask2)
        out_solo = model(x2[0:1], cond2[0:1], freeze_cold_mask=fmask2[0:1])
    assert torch.allclose(out_batched["sdf_next"][0:1], out_solo["sdf_next"], atol=1e-5)
    assert torch.allclose(out_batched["H_norm_next"][0:1], out_solo["H_norm_next"], atol=1e-5)
    assert torch.allclose(out_batched["u_norm_next"][0:1], out_solo["u_norm_next"], atol=1e-5)

    # 3. End-to-end training backward with Strang Stage C
    model.train()
    mat = TC4MaterialCard(ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json")
    strang = ExactThermalStrangStep(mat, dx=4.0e-6, half_y=True, device="cpu")
    q = torch.zeros(2, 1, wx, wy, wz)
    q[:, :, 5:7, 0:2, 5:7] = 1.0e15
    pred = model(x2, cond2, freeze_cold_mask=fmask2, strang_thermal=strang, q_next_vol=q, dt_half_s=0.25e-6)
    assert pred["n_volume_tokens"] < wx * wy * wz
    loss = pred["sdf_next"].mean() + pred["H_norm_next"].mean() + pred["u_norm_next"].mean()
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(np.isfinite(g) for g in grads)


def test_pr_ahs_live_ai_to_warp_cfd_bidirectional_handoff(monkeypatch):
    """Breakthrough 3 (PR-AHS): verify live AI -> Warp GPUResidentState CFD escalation -> AI return
    preserves volume, finite temperature/velocity, and seamlessly hands off state in VRAM."""
    from lpbf_ops.warp_kernels import WARP_AVAILABLE
    if not (WARP_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("CUDA + Warp required for live PR-AHS GPU escalation test")

    monkeypatch.setenv("LPBF_GPU_RESIDENT", "1")
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    monkeypatch.setenv("LPBF_VOID_BASELINE", "plic")
    monkeypatch.setenv("LPBF_VOID_PHI_THR", "0.05")
    monkeypatch.setenv("LPBF_TWO_FLUID_ENTHALPY", "1")
    monkeypatch.setenv("LPBF_VOF_WEYMOUTH_YUE", "1")
    monkeypatch.setenv("LPBF_SOLID_BLOCK_FL", "0.25")
    monkeypatch.setenv("LPBF_POWDER_FREEZE_MODE", "1")
    monkeypatch.setenv("LPBF_NO_SUBSTRATE_REFILL", "1")
    monkeypatch.setenv("LPBF_MOMENTUM_ADVECTION", "1")
    monkeypatch.setenv("LPBF_CELL_ALIGNED_RAYS", "1")
    monkeypatch.setenv("LPBF_RAY_SUBCELL", "2")
    monkeypatch.setenv("LPBF_RAY_SMOOTH_PASSES", "0")

    mat = TC4MaterialCard(ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json")
    spec = WindowSpec(nx_back=8, nx_front=8, ny=12, nz_below=12, nz_above=8)
    model = DualManifoldTransolver3D(
        in_ch=17, cond_in=6, local_ch=16, dim=32, depth=2, heads=4, n_slices_s=8, n_slices_v=12, half_y=True
    ).eval()
    lp = RayTraceLaserParameters(power_w=170.0, r0_m=25e-6, max_bounces=8, rays_per_axis=12, beer_lambert_ell_m=2e-6, y_symmetry=True)

    # Set tight esc_eps_E=0.0 on step 1 to force escalation, then relax on step 2 to verify AI return!
    solver = HybridSingleTrackSolver(
        model=model, material=mat, window_spec=spec, laser_params=lp,
        dx=5.0e-6, n_metal=12, half_y=True, enable_cfd_escalation=True,
        esc_eps_E=-1.0, device="cuda",
    )
    nx, ny, nz, n_metal = 24, 12, 20, 12
    phi = np.zeros((nx, ny, nz), dtype=np.float32)
    phi[:, :, :n_metal] = 1.0
    T = np.full((nx, ny, nz), 300.0, dtype=np.float32)
    u = np.zeros((3, nx, ny, nz), dtype=np.float32)
    unmelted = np.zeros((nx, ny, nz), dtype=bool)
    vol0 = float(phi.sum())

    # Step 1: Forces PR-AHS escalation to exact GPU Warp GPUResidentState CFD!
    phi1, T1, u1, unm1, d1 = solver.step(
        phi, T, u, unmelted, beam_x_m=60e-6, beam_y_m=0.0, power_w=170.0, speed_m_s=0.5, dt_macro_s=0.2e-6
    )
    assert d1["mode"] == "CFD_ESCALATED"
    assert d1["n_cfd_substeps"] >= 3
    assert np.isfinite(T1).all() and float(T1.max()) > 1000.0
    assert abs(float(phi1.sum()) - vol0) / vol0 < 1e-6

    # Step 2: Relax threshold so control hands cleanly BACK to DualManifold AI reusing CFD's cached q_laser!
    solver.esc_eps_E = 10.0
    solver.esc_delta_eta = 10.0
    solver.esc_throat_cells = -1.0
    solver.esc_t_max_K = 10000.0
    phi2, T2, u2, unm2, d2 = solver.step(
        phi1, T1, u1, unm1, beam_x_m=60.1e-6, beam_y_m=0.0, power_w=170.0, speed_m_s=0.5, dt_macro_s=0.2e-6
    )
    assert d2["mode"] == "AI"
    assert np.isfinite(T2).all() and np.isfinite(phi2).all()
    assert abs(float(phi2.sum()) - vol0) / vol0 < 2e-3


def test_end_to_end_cfd_snapshots_train_and_hybrid_rollout(tmp_path: Path):
    """Full end-to-end smoke test:
      1. Generate real GPU/Warp CFD snapshots with `run_coupled_case.py --ai-snapshot-dir`
      2. Train `OSGeoTransolver3D` for 3 epochs via `train_os_geotransolver_single_track.py`
      3. Run closed-loop 3-stage `HybridSingleTrackSolver` blind rollout (real Stage-1 PLIC raytrace
         + Stage-2 OS-GeoTransolver + Stage-3 far-field conduction) and verify conservation & outputs!
    """
    snap_dir = tmp_path / "snaps"
    out_dir = tmp_path / "ai_out"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["LPBF_GPU_RESIDENT"] = "1"
    env["LPBF_SINGLE_PHASE_VOID"] = "1"
    env["LPBF_VOID_BASELINE"] = "plic"
    env["LPBF_VOID_PHI_THR"] = "0.05"
    env["LPBF_TWO_FLUID_ENTHALPY"] = "1"
    env["LPBF_VOF_WEYMOUTH_YUE"] = "1"
    env["LPBF_SOLID_BLOCK_FL"] = "0.25"

    # Step 1: Run a tiny 16x8x16 real Warp CFD case generating 5 snapshots (0, 0.2, 0.4, 0.6, 0.8 us)
    cmd_cfd = [
        sys.executable, str(ROOT / "run_coupled_case.py"),
        "--config", str(ROOT / "configs" / "BAYAT2019_TC4_P170_V500_TABLE1.json"),
        "--card", str(ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json"),
        "--physics-from-config",
        "--nx", "24", "--ny", "12", "--nz", "20", "--n-metal", "12", "--dx-um", "5.0", "--half-y",
        "--no-freeze-solid",
        "--laser-mode", "raytrace", "--rays-per-axis", "8", "--max-bounces", "8", "--raytrace-ell-um", "2.0",
        "--capillary", "gfm", "--capillary-theta", "0.25",
        "--projection", "warp", "--precond", "mg", "--warp-precision", "fp64", "--mg-precision", "fp64",
        "--warp-fields", "--gpu-resident",
        "--steps", "8", "--dt", "1.0e-7",
        "--ai-snapshot-dir", str(snap_dir), "--ai-snapshot-us", "0.2",
    ]
    res_cfd = subprocess.run(cmd_cfd, env=env, capture_output=True, text=True, timeout=180)
    assert res_cfd.returncode == 0, f"CFD snapshot generation failed:\n{res_cfd.stdout}\n{res_cfd.stderr}"
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_snapshots"] >= 4, f"Expected >=4 snapshots, got {manifest['n_snapshots']}"

    # Step 2 + 3: Train 3 epochs on t <= 0.4 us and blind-rollout on t > 0.4 us
    cmd_ai = [
        sys.executable, str(ROOT / "scripts" / "train_os_geotransolver_single_track.py"),
        "--dataset-dir", str(snap_dir),
        "--card", str(ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json"),
        "--out-dir", str(out_dir),
        "--train-end-us", "0.4",
        "--ablation", "os_geotransolver",
        "--wx-back", "12", "--wx-front", "8", "--wy", "12", "--wz-below", "12", "--wz-above", "8",
        "--stem-ch", "16", "--dim", "32", "--depth", "2", "--heads", "4", "--n-slices", "16",
        "--epochs", "3", "--batch-size", "2", "--pushforward-epoch", "2",
    ]
    res_ai = subprocess.run(cmd_ai, env=env, capture_output=True, text=True, timeout=180)
    assert res_ai.returncode == 0, f"OS-GeoTransolver train+rollout failed:\n{res_ai.stdout}\n{res_ai.stderr}"

    metrics_file = out_dir / "metrics_os_geotransolver.json"
    ckpt_file = out_dir / "checkpoint_os_geotransolver.pt"
    assert metrics_file.exists() and ckpt_file.exists()
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    br = data["summary"]["blind_rollout"]
    assert br["n_steps"] >= 2
    assert np.isfinite(br["final_metal_T_RMSE_K"])
    assert br["max_abs_dV_V"] < 1.0e-2, f"Excessive blind rollout volume drift: {br['max_abs_dV_V']:.3e}"
