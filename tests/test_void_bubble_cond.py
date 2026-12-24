"""Unit tests for single-phase void enclosed cold-bubble condensation pressure."""
import numpy as np
import pytest

from test_single_phase_void import gpu, single, device


def test_bubble_cond_separates_open_and_enclosed(gpu):
    from lpbf_ops.void_bubble_cond import VoidBubbleCondensation, add_bubble_cond_jump
    wp = gpu
    nx, ny, nz = 12, 8, 12
    phi = np.ones((nx, ny, nz), dtype=np.float64)
    # Open cavity connected to top (k == nz-1)
    phi[3:5, 2:4, 7:nz] = 0.0
    # Enclosed cold bubble deep inside liquid
    phi[7:9, 3:5, 2:4] = 0.0
    # Temperature below T_boil (cold)
    T = np.full((nx, ny, nz), 2200.0, dtype=np.float64)

    cond = VoidBubbleCondensation(nx, ny, nz, half_y=False)
    p_cond_w = cond.update(device(wp, phi), device(wp, T), void_thr=0.05, T_boil=3315.0, T_liq=1928.0)
    p_cond = p_cond_w.numpy().reshape((nx, ny, nz))
    open_mask = cond.open_a.numpy().reshape((nx, ny, nz))

    # Open cavity stays open_mask=1 and p_cond=0
    assert np.all(open_mask[3:5, 2:4, 7:nz] == 1)
    assert np.all(p_cond[3:5, 2:4, 7:nz] == 0.0)
    # Enclosed bubble is open_mask=0 and negative gauge pressure
    assert np.all(open_mask[7:9, 3:5, 2:4] == 0)
    expected = -101325.0 * (3315.0 - 2200.0) / (3315.0 - 1928.0)
    np.testing.assert_allclose(p_cond[7:9, 3:5, 2:4], expected, rtol=1e-12)
    # Active metal cells stay p_cond=0
    assert np.all(p_cond[phi >= 0.05] == 0.0)

    # Check hot enclosed bubble stays p_cond=0
    T_hot = np.full((nx, ny, nz), 3600.0, dtype=np.float64)
    p_hot = cond.update(device(wp, phi), device(wp, T_hot), void_thr=0.05, T_boil=3315.0, T_liq=1928.0)
    assert np.all(p_hot.numpy() == 0.0)

    # Check jump sign matches recoil_jump opposite convention:
    # l metal -> r void: jump += -p_cond[r] = +|p_cond|
    # l void -> r metal: jump += +p_cond[l] = -|p_cond|
    left = wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device="cuda")
    right = wp.array(np.array([1, 0], dtype=np.int32), dtype=wp.int32, device="cuda")
    p_small = device(wp, np.array([1.0, 0.0], dtype=np.float64))
    pc_small = device(wp, np.array([0.0, -50000.0], dtype=np.float64))
    jump = wp.zeros(2, dtype=wp.float64, device="cuda")
    wp.launch(add_bubble_cond_jump, dim=2, inputs=[left, right, p_small, pc_small, jump, wp.float64(0.05)], device="cuda")
    np.testing.assert_allclose(jump.numpy(), np.array([50000.0, -50000.0]), atol=1e-12)


def test_zombie_bubble_sink_targets_enclosed_liquid_microbubbles_only(gpu, monkeypatch):
    from lpbf_ops.void_bubble_cond import VoidBubbleCondensation
    wp = gpu
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_MAX_CELLS", "20")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_TAU_US", "1.0")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_STRIDE", "1")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_ZOMBIE", "1")

    nx, ny, nz = 16, 12, 16
    phi = np.ones((nx, ny, nz), dtype=np.float64)
    # 1. Open keyhole connected to top (with transitional wall phi=0.20)
    phi[2:4, 4:6, 8:nz] = 0.0
    phi[4, 4:6, 8:nz] = 0.20
    # 2. Enclosed liquid zombie micro-bubble (0.05 <= phi < 0.5, 2 cells)
    phi[9:11, 5, 5] = 0.15
    # 3. Enclosed SOLID zombie micro-bubble (fl = 0)
    phi[13, 5, 5] = 0.15
    # 4. Enclosed LARGE macro-pore (> 20 cells: 3x3x3 = 27 cells)
    phi[6:9, 7:10, 2:5] = 0.20

    T = np.full((nx, ny, nz), 2400.0, dtype=np.float64)
    fl = np.ones((nx, ny, nz), dtype=np.float64)
    # Freeze around the solid bubble
    T[12:15, 4:7, 4:7] = 1200.0
    fl[12:15, 4:7, 4:7] = 0.0

    cond = VoidBubbleCondensation(nx, ny, nz, half_y=False)
    cond.update(
        device(wp, phi), device(wp, T), void_thr=0.05, T_boil=3315.0, T_liq=1928.0,
        fl=device(wp, fl), dt=2.5e-8,
    )
    s_div = cond.s_div.numpy().reshape((nx, ny, nz))

    # Open keyhole and its transitional wall must stay untouched
    assert np.all(s_div[2:5, 4:6, 8:nz] == 0.0)
    # Solid frozen zombie bubble must stay untouched
    assert s_div[13, 5, 5] == 0.0
    # Macro-pore (>20 cells) must stay untouched
    assert np.all(s_div[6:9, 7:10, 2:5] == 0.0)
    # Enclosed liquid micro-bubble gets bounded negative divergence sink
    assert np.all(s_div[9:11, 5, 5] < -1.0e3)
    assert np.all(-s_div[9:11, 5, 5] * 2.5e-8 <= 0.15 * (1.0 - 0.15) + 1e-12)


def test_recoil_jump_active_area_weighting_no_dilution_and_sliver_guard(gpu):
    from lpbf_ops.void_stress import recoil_jump
    wp = gpu
    # 3 cells: [0]=cold bulk metal (phi=1, area=0, P=0),
    #          [1]=boiling surface cell (phi=0.15, area=1/dx, P=2.0 MPa),
    #          [2]=overheated subthreshold sliver (phi=0.01 < 0.05, area=1/dx, P=9.0 MPa)
    left = wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device="cuda")
    right = wp.array(np.array([1, 2], dtype=np.int32), dtype=wp.int32, device="cuda")
    phi = device(wp, np.array([1.0, 0.15, 0.01], dtype=np.float64))
    prec = device(wp, np.array([0.0, 2.0e6, 9.0e6], dtype=np.float64))
    area = device(wp, np.array([0.0, 2.5e5, 2.5e5], dtype=np.float64))
    jump = wp.zeros(2, dtype=wp.float64, device="cuda")

    wp.launch(recoil_jump, dim=2, inputs=[left, right, phi, prec, area, jump, wp.float64(0.05)], device="cuda")
    j = jump.numpy()
    # Exact full 2.0 MPa telescoping jump preserved, zero leakage from 9.0 MPa sliver!
    np.testing.assert_allclose(j, np.array([-0.85 * 2.0e6, -0.15 * 2.0e6]), rtol=1e-12)
    np.testing.assert_allclose(-j.sum(), 2.0e6, rtol=1e-12)


def test_nonlinear_deep_keyhole_curvature_parity_and_magnitude(gpu):
    from lpbf_ops.curvature import curvature_psd_hybrid
    from lpbf_ops.forces_warp import curvature_device
    wp = gpu
    dx = dy = dz = 4.0e-6
    nx, ny, nz = 24, 16, 40
    ii, jj, kk = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )
    # Deep narrow keyhole: depth=24 cells (96 um), radius=5 cells (20 um)
    r2 = ((ii - 12.0) / 5.0) ** 2 + ((jj + 0.5) / 5.0) ** 2
    z_surf = 32.0 - 24.0 * np.exp(-0.5 * r2)
    phi = np.clip(z_surf - kk, 0.0, 1.0)

    k_cpu = curvature_psd_hybrid(phi, dx, dy, dz, pre=1, post=2, mirror_y=True, mode="nonlinear")
    phi_w = device(wp, phi.ravel())
    k_nl_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
    k_psd_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
    curvature_device(phi_w, k_nl_w, dx, dy, dz, nx, ny, nz, passes=2, mode="nonlinear", mirror_y=True, hybrid_3d=True)
    curvature_device(phi_w, k_psd_w, dx, dy, dz, nx, ny, nz, passes=2, mode="psd", mirror_y=True, hybrid_3d=True)
    k_nl = k_nl_w.numpy().reshape(nx, ny, nz)
    k_psd = k_psd_w.numpy().reshape(nx, ny, nz)

    # CPU/GPU parity
    rel = float(np.max(np.abs(k_cpu - k_nl))) / max(1.0, float(np.max(np.abs(k_cpu))))
    assert rel < 1e-12, f"nonlinear curvature CPU/GPU mismatch: rel={rel:.3e}"
    # Linear PSD saturates to -1/dx (250000) on deep keyhole bottom; nonlinear stays physical (~150000)
    bot_slice = (slice(10, 15), slice(0, 3), slice(7, 12))
    assert float(np.mean(np.abs(k_nl[bot_slice]))) < 0.65 * float(np.mean(np.abs(k_psd[bot_slice])))


def test_zombie_bubble_collapse_preserves_machine_precision_volume(gpu, monkeypatch):
    """End-to-end 15-step coupled test: enclosed zombie micro-bubble collapses past phi>=0.5
    while global metal volume stays conserved to machine precision (|dV/V| < 1e-13)."""
    from dataclasses import replace
    from test_single_phase_void import build_state
    wp = gpu
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    monkeypatch.setenv("LPBF_VOID_BASELINE", "plic")
    monkeypatch.setenv("LPBF_VOID_PHI_THR", "0.05")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND", "1")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_ZOMBIE", "1")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_MAX_CELLS", "20")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_STRIDE", "1")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_HEAL_THR", "0.50")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_TAU_US", "0.5")
    monkeypatch.setenv("LPBF_CURVATURE_MODE", "nonlinear")

    state = build_state(hot=True)
    state.flow_cfg = replace(state.flow_cfg, enable_evaporation=False, enable_recoil=False, enable_marangoni=False)
    nx, ny, nz = state.shape
    phi = state.phi.numpy().reshape(nx, ny, nz).copy()
    # Inject a 2x2x2 enclosed zombie micro-bubble inside liquid metal
    ic, jc, kc = nx // 2, ny // 2, max(2, nz // 3)
    phi[ic:ic + 2, jc:jc + 2, kc:kc + 2] = 0.20
    wp.copy(state.phi, device(wp, phi.ravel()))
    T = np.full((nx, ny, nz), 2400.0, dtype=np.float64)
    wp.copy(state.T, device(wp, T.ravel()))
    fl = np.ones((nx, ny, nz), dtype=np.float64)
    wp.copy(state.fl, device(wp, fl.ravel()))
    if hasattr(state, "_volume"):
        delattr(state, "_volume")

    max_dv = 0.0
    max_div = 0.0
    for _ in range(15):
        diag = state.step(3.0e-8, need_full_diag=True)
        max_dv = max(max_dv, abs(float(diag["vof_adv_relative_drift"])))
        max_div = max(max_div, float(diag["div_linf"]))

    p_end = state.phi.numpy().reshape(nx, ny, nz)
    assert float(p_end[ic:ic + 2, jc:jc + 2, kc:kc + 2].mean()) > 0.45
    assert max_dv < 1.0e-13, f"Volume drift too large: {max_dv:.3e}"
    assert max_div < 1.0e-6, f"Divergence residual too large: {max_div:.3e}"


