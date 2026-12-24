"""Regression tests for airborne spatter free-flight & mushy solid-face blocking threshold."""
from dataclasses import replace
import numpy as np
import pytest

from test_single_phase_void import gpu, single, device, build_state


def test_airborne_cooled_spatter_flies_freely_while_cold_powder_stays_frozen(gpu, monkeypatch):
    """Detached airborne spatter that cools below T_sol (fl=0) must NOT freeze in mid-air:
    it must retain velocity (anchored=0, beta=0, blocked=0) and exit cleanly at the top,
    while undisturbed cold powder particles remain completely frozen (u=0)."""
    wp = gpu
    monkeypatch.setenv("LPBF_POWDER_FREEZE_MODE", "1")
    monkeypatch.setenv("LPBF_NO_SUBSTRATE_REFILL", "1")
    monkeypatch.setenv("LPBF_MOMENTUM_ADVECTION", "1")
    monkeypatch.setenv("LPBF_TOP_SPATTER_OUTFLOW", "2")

    state = build_state(hot=False)
    state.flow_cfg = replace(
        state.flow_cfg,
        n_metal_layers=8,
        mushy_C=1.0e6,
        mushy_eps=1.0e-3,
        freeze_solid_surface=False,
        pin_solid_substrate=True,
        gravity_z=-9.81,
        enable_evaporation=False,
        enable_recoil=False,
        enable_marangoni=False,
    )
    nx, ny, nz = state.shape  # (24, 12, 24)
    p_arr = np.zeros((nx, ny, nz), dtype=np.float64)
    T_arr = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    fl_arr = np.zeros((nx, ny, nz), dtype=np.float64)
    uz_arr = np.zeros((nx, ny, nz + 1), dtype=np.float64)

    p_arr[:, :, :8] = 1.0                # solid substrate
    p_arr[3:6, 4:7, 9:12] = 0.85         # undisturbed cold powder grain (T=300K, fl=0)

    # Step 1: initial empty sky at x=[14..17], k=[13..16] -> _unmelted_powder is 0 there!
    wp.copy(state.phi, device(wp, p_arr))
    wp.copy(state.T, device(wp, T_arr))
    wp.copy(state.fl, device(wp, fl_arr))
    wp.copy(state.uz, device(wp, uz_arr))
    if hasattr(state, "_volume"):
        delattr(state, "_volume")
    state.step(dt=2.0e-8)

    # Now inject a detached, already-cooled solid spatter droplet (fl=0, T=1500 K) flying upward at +2.5 m/s
    p_arr[14:17, 4:7, 13:16] = 0.90
    T_arr[14:17, 4:7, 13:16] = 1500.0
    uz_arr[14:17, 4:7, 13:17] = 2.5
    wp.copy(state.phi, device(wp, p_arr))
    wp.copy(state.T, device(wp, T_arr))
    wp.copy(state.fl, device(wp, fl_arr))
    wp.copy(state.uz, device(wp, uz_arr))
    if hasattr(state, "_volume"):
        delattr(state, "_volume")

    # Advance 15 steps (dt=100ns -> 1.5us -> ~3.75um upward displacement = >1.2 cells)
    z_centers = []
    for _ in range(15):
        out = state.step(dt=1.0e-7)
        assert out["vof_adv_relative_drift"] < 1e-13
        assert abs(out["balance"]["volume_residual_m3"]) / max(out["vof_volume_Before_m3"], 1e-30) < 1e-12
        phi_now, _, _, u_now, _ = state.snapshot_to_numpy()
        # Cold powder must remain 100% frozen
        np.testing.assert_allclose(phi_now[3:6, 4:7, 9:12], 0.85, atol=1e-14)
        assert float(np.max(np.abs(u_now[2][3:6, 4:7, 9:13]))) == 0.0
        # Track spatter droplet centroid in x=[12..19], k>=11
        sub = phi_now[12:20, 2:9, 11:]
        if sub.sum() > 0.1:
            ks = np.arange(11, nz)[None, None, :]
            z_centers.append(float((sub * ks).sum() / sub.sum()))

    # Verify droplet moved substantially upward instead of freezing at k=14.0!
    assert len(z_centers) >= 10
    assert z_centers[-1] > z_centers[0] + 0.9, f"Cooled spatter froze in mid-air: z_centers={z_centers}"
    # Verify anchored mask is 0 on the flying droplet and 1 on the undisturbed powder
    anc = state._anchored.numpy().reshape(state.shape)
    assert np.all(anc[3:6, 4:7, 9:12] == 1)
    assert np.all(anc[14:17, 4:7, 15:18] == 0)


def test_ghost_mist_trail_does_not_reanchor_cooled_spatter_above_melted_track(gpu, monkeypatch):
    """Once initial powder melts, unmelted_powder decays permanently to 0, and a phi=0.052
    mist trail between the solidified bead and a floating droplet must NOT bridge the
    phi>=0.5 flood-fill to re-anchor the droplet."""
    wp = gpu
    monkeypatch.setenv("LPBF_POWDER_FREEZE_MODE", "1")
    state = build_state(hot=False)
    state.flow_cfg = replace(state.flow_cfg, n_metal_layers=8)
    nx, ny, nz = state.shape

    # t=0: substrate k<8 + initial powder k=8..13 at x=12, y=6
    p0 = np.zeros((nx, ny, nz), dtype=np.float64)
    p0[:, :, :8] = 1.0
    p0[10:15, 4:8, 8:14] = 0.80
    fl0 = np.zeros((nx, ny, nz), dtype=np.float64)
    wp.copy(state.phi, device(wp, p0))
    wp.copy(state.fl, device(wp, fl0))
    state._update_anchored_solid(n_metal=8, powder_freeze=True, fl_block_thr=0.05)
    assert state._unmelted_powder.numpy().reshape(state.shape)[12, 6, 13] == 1

    # Simulate laser melting k=8..13 (fl -> 1.0) so unmelted_powder decays to 0
    fl_hot = np.zeros((nx, ny, nz), dtype=np.float64)
    fl_hot[10:15, 4:8, 8:14] = 1.0
    wp.copy(state.fl, device(wp, fl_hot))
    state._update_anchored_solid(n_metal=8, powder_freeze=True, fl_block_thr=0.05)
    assert state._unmelted_powder.numpy().reshape(state.shape)[12, 6, 13] == 0

    # Now solidify everything (fl=0) with:
    # - solidified bead at k=8..10 (phi=0.90)
    # - ghost mist trail at k=11..13 (phi=0.052)
    # - detached cooled droplet at k=14..15 (phi=0.88)
    p1 = np.zeros((nx, ny, nz), dtype=np.float64)
    p1[:, :, :8] = 1.0
    p1[12, 6, 8:11] = 0.90
    p1[12, 6, 11:14] = 0.052
    p1[12, 6, 14:16] = 0.88
    wp.copy(state.phi, device(wp, p1))
    wp.copy(state.fl, device(wp, np.zeros((nx, ny, nz), dtype=np.float64)))
    state._update_anchored_solid(n_metal=8, powder_freeze=True, fl_block_thr=0.05)

    anc = state._anchored.numpy().reshape(state.shape)
    assert anc[12, 6, 10] == 1  # solidified bead core
    assert anc[12, 6, 11] == 1  # 1-cell bead interface halo
    assert anc[12, 6, 12] == 0  # mist cell 2 hops away
    assert anc[12, 6, 13] == 0  # mist cell 3 hops away
    assert anc[12, 6, 14] == 0  # floating cooled droplet MUST NOT be anchored!
    assert anc[12, 6, 15] == 0


def test_mushy_zone_not_hard_blocked_until_fl_below_0p05(gpu):
    """_block_solid_faces with default fl_thr=0.05 must NOT hard-zero mushy cells
    (e.g. fl=0.25), while still hard-blocking fully solid cells (fl=0.02, fl=0.0)
    and never blocking unanchored airborne cells (anchored=0)."""
    from lpbf_ops.gpu_resident import _block_solid_faces

    wp = gpu
    left = wp.from_numpy(np.array([0, 2, 4, 6], dtype=np.int32), device="cuda")
    right = wp.from_numpy(np.array([2, 4, 6, 8], dtype=np.int32), device="cuda")
    # Cell 0: anchored solid (fl=0.02 < 0.05) -> BLOCK
    # Cell 2: anchored mushy (fl=0.25 >= 0.05) -> DO NOT BLOCK
    # Cell 4: anchored liquid (fl=0.90) -> DO NOT BLOCK
    # Cell 6: UNANCHORED cold spatter (anchored=0, fl=0.0) -> DO NOT BLOCK
    # Cell 8: void (phi=0.0)
    phi = device(wp, [0.8, 0.0, 0.8, 0.0, 0.8, 0.0, 0.8, 0.0, 0.0, 0.0])
    fl = device(wp, [0.02, 0.0, 0.25, 0.0, 0.90, 0.0, 0.0, 0.0, 0.0, 0.0])
    anchored = wp.from_numpy(np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0], dtype=np.int32), device="cuda")
    blocked = wp.zeros(4, dtype=wp.int32, device="cuda")
    u = device(wp, [1.0, 2.0, 3.0, 4.0])

    wp.launch(_block_solid_faces, 4, inputs=[
        phi, fl, anchored, left, right, blocked, u, 2, 2, wp.float64(0.05), wp.float64(0.05)
    ], device="cuda")
    np.testing.assert_array_equal(blocked.numpy(), [1, 0, 0, 0])
    np.testing.assert_array_equal(u.numpy(), [0.0, 2.0, 3.0, 4.0])


def test_invalid_solid_block_fl_rejected(gpu, monkeypatch):
    monkeypatch.setenv("LPBF_SOLID_BLOCK_FL", "0.8")
    state = build_state(hot=False)
    with pytest.raises(ValueError, match="LPBF_SOLID_BLOCK_FL"):
        state.step(dt=1e-8)
