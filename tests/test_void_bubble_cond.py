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
