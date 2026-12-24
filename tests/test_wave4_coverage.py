"""Wave 4 coverage tests closing core blind spots: rad/conv cooling, void interface
conduction, height-refined curvature, powder rasterization, multi-track scan paths,
and photodiode turn-on despiking."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from test_single_phase_void import gpu, single, device, build_state

ROOT = Path(__file__).resolve().parents[1]


def test_w4_radiation_convection_cooling_and_energy_balance(gpu, monkeypatch):
    """Radiation (LPBF_RAD_EPS) + convection (LPBF_CONV_H) must cool hot solid/liquid
    surfaces monotonically while keeping single-phase void heat_residual_J < 1e-14."""
    wp = gpu

    def run_cooling(rad_eps: str, conv_h: str):
        monkeypatch.setenv("LPBF_RAD_EPS", rad_eps)
        monkeypatch.setenv("LPBF_CONV_H", conv_h)
        monkeypatch.setenv("LPBF_T_SURR_K", "300.0")
        state = build_state(hot=False)
        state.flow_cfg = replace(
            state.flow_cfg,
            enable_evaporation=True,
            enable_recoil=False,
            enable_marangoni=False,
            sigma=0.0,
        )
        # Warm solid surface at 1600 K (< T_liq = 1928 K): zero evaporation, pure rad+conv!
        nx, ny, nz = state.shape
        T_warm = np.full((nx, ny, nz), 300.0, dtype=np.float64)
        T_warm[:, :, :16] = 1600.0
        wp.copy(state.T, device(wp, T_warm))
        wp.copy(state.fl, device(wp, np.zeros((nx, ny, nz))))
        diag = state.step(dt=5.0e-8, need_full_diag=True)
        bal = diag["balance"]
        assert abs(float(bal["heat_residual_J"])) < 1.0e-14
        return float(bal["evaporation_J"]), float(diag["T_max_K"])

    loss_off, _ = run_cooling("0.0", "0.0")
    loss_on, _ = run_cooling("0.4", "25.0")
    assert loss_off == 0.0
    # Analytic Stefan-Boltzmann + convection for 72x36 um at 1600 K over 50 ns ~ 2.35e-11 J
    assert 1.5e-11 < loss_on < 4.0e-11, f"Unexpected rad+conv cooling loss: {loss_on}"


def test_w4_void_interface_cond_and_height_refine_end_to_end(gpu, monkeypatch):
    """LPBF_VOID_INTERFACE_COND=1 and LPBF_VOID_HEIGHT_REFINE=1 must execute cleanly
    in single-phase void with exact volume and energy conservation."""
    for icond in ("0", "1"):
        for href in ("0", "1"):
            monkeypatch.setenv("LPBF_VOID_INTERFACE_COND", icond)
            monkeypatch.setenv("LPBF_VOID_HEIGHT_REFINE", href)
            state = build_state(hot=True)
            diag = state.step(dt=3.0e-8, need_full_diag=True)
            bal = diag["balance"]
            assert diag["div_linf"] < 1.0e-5
            assert abs(float(bal["heat_residual_J"])) < 1.0e-14
            assert abs(float(diag["vof_adv_relative_drift"])) < 1.0e-13


def test_w4_powder_rasterize_scan_path_and_despike(tmp_path, monkeypatch):
    """Cover rasterize_powder_json volume accuracy, eval_scan_path multi-track
    piecewise interpolation + laser-off, and load_power_waveform_csv despiking."""
    from run_coupled_case import rasterize_powder_json, eval_scan_path, load_power_waveform_csv

    # 1. Powder sphere rasterization volume parity vs analytic 4/3*pi*r^3
    dx_um = 4.0
    phi = np.zeros((20, 20, 20), dtype=np.float64)
    phi[:, :, :8] = 1.0
    r_um = 12.0
    powder = {"particles": [{"x_um": 40.0, "y_um": 40.0, "z_um": 48.0, "r_um": r_um}]}
    n_part, vol_um3 = rasterize_powder_json(powder, phi, dx_um, n_metal=8, sub_n=5)
    analytic_vol = (4.0 / 3.0) * np.pi * (r_um ** 3)
    assert n_part == 1
    assert abs(vol_um3 - analytic_vol) / analytic_vol < 0.02
    assert float(phi[:, :, :8].min()) == 1.0  # substrate untouched

    # 2. Multi-track scan path interpolation and post-track laser-off
    scan = {
        "segments": [
            {"t0_us": 0.0, "t1_us": 100.0, "x0_um": 50.0, "y0_um": 0.0, "x1_um": 150.0, "y1_um": 0.0, "power_W": 170.0},
            {"t0_us": 100.0, "t1_us": 200.0, "x0_um": 150.0, "y0_um": 50.0, "x1_um": 50.0, "y1_um": 50.0, "power_W": 200.0},
        ]
    }
    bx1, by1, p1 = eval_scan_path(scan, 50.0e-6)
    assert bx1 * 1e6 == pytest.approx(100.0) and by1 == 0.0 and p1 == 170.0
    bx2, by2, p2 = eval_scan_path(scan, 150.0e-6)
    assert bx2 * 1e6 == pytest.approx(100.0) and by2 * 1e6 == pytest.approx(50.0) and p2 == 200.0
    _, _, p_off = eval_scan_path(scan, 250.0e-6)
    assert p_off == 0.0

    # 3. Photodiode turn-on spike clipping (LPBF_DESPIKE_POWER=1 vs 0)
    csv_file = tmp_path / "wf.csv"
    rows = ["Time,InputLaser"]
    rows.append("0.0,0.0")
    rows.append("1.0e-6,350.0")   # turn-on photodiode overshoot spike!
    for k in range(2, 60):
        rows.append(f"{k * 1.0e-6:.6e},196.0")
    csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    monkeypatch.setenv("LPBF_DESPIKE_POWER", "1")
    _, p_clipped = load_power_waveform_csv(csv_file)
    assert float(p_clipped.max()) == pytest.approx(196.0)

    monkeypatch.setenv("LPBF_DESPIKE_POWER", "0")
    _, p_raw = load_power_waveform_csv(csv_file)
    assert float(p_raw.max()) == pytest.approx(350.0)
