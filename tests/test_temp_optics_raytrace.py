# -*- coding: utf-8 -*-
"""Unit tests for temperature-dependent Fresnel optics and plume attenuation."""
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.raytrace_laser import RayTraceLaserParameters, trace_keyhole_rays
from lpbf_ops.warp_kernels import WARP_AVAILABLE, trace_keyhole_rays_device


def _flat_pool():
    dx = dy = dz = 3.0e-6
    nx, ny, nz = 24, 24, 24
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :12] = 1.0
    fl = phi.copy()
    params = RayTraceLaserParameters(
        power_w=200.0,
        r0_m=30.0e-6,
        rays_per_axis=16,
        max_bounces=8,
        y_symmetry=False,
    )
    bx, by = 0.5 * nx * dx, 0.5 * ny * dy
    return phi, fl, dx, dy, dz, bx, by, params


def test_temp_optics_cpu_and_gpu():
    phi, fl, dx, dy, dz, bx, by, params = _flat_pool()
    nx, ny, nz = phi.shape
    T_cold = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T_hot = np.full((nx, ny, nz), 3560.0, dtype=np.float64)

    env_backup = {k: os.environ.get(k) for k in ("LPBF_OPT_TEMP_DRUDE", "LPBF_PLUME_ATTEN_M")}
    try:
        # 1. Default OFF: bit-exact with temp=None
        os.environ["LPBF_OPT_TEMP_DRUDE"] = "0"
        os.environ["LPBF_PLUME_ATTEN_M"] = "0.0"
        p0, i0 = trace_keyhole_rays(phi, dx, dy, dz, bx, by, params, liquid_fraction=fl, temp=None)
        p1, i1 = trace_keyhole_rays(phi, dx, dy, dz, bx, by, params, liquid_fraction=fl, temp=T_hot)
        assert np.max(np.abs(p0 - p1)) == 0.0
        assert abs(i0["effective_absorptivity"] - i1["effective_absorptivity"]) == 0.0

        # 2. LPBF_OPT_TEMP_DRUDE=1: cold ~0.296, hot ~0.478
        os.environ["LPBF_OPT_TEMP_DRUDE"] = "1"
        p_c, i_c = trace_keyhole_rays(phi, dx, dy, dz, bx, by, params, liquid_fraction=fl, temp=T_cold)
        p_h, i_h = trace_keyhole_rays(phi, dx, dy, dz, bx, by, params, liquid_fraction=fl, temp=T_hot)
        eta_c = i_c["effective_absorptivity"]
        eta_h = i_h["effective_absorptivity"]
        assert 0.28 < eta_c < 0.32, f"cold eta expected ~0.296, got {eta_c}"
        assert 0.46 < eta_h < 0.50, f"hot eta expected ~0.478, got {eta_h}"
        assert i_c["energy_balance_error_W"] < 1e-12
        assert i_h["energy_balance_error_W"] < 1e-12

        # 3. Plume attenuation > 0 with hot gas: deposits onto metal hit cell, NOT pure gas
        os.environ["LPBF_PLUME_ATTEN_M"] = "2500.0"
        p_pl, i_pl = trace_keyhole_rays(phi, dx, dy, dz, bx, by, params, liquid_fraction=fl, temp=T_hot)
        assert i_pl["effective_absorptivity"] > eta_h + 0.02
        assert i_pl["energy_balance_error_W"] < 1e-12
        assert float(np.max(p_pl[:, :, 12:])) == 0.0, "plume power leaked into pure gas cells"

        if WARP_AVAILABLE:
            import warp as wp
            dev = wp.get_device()
            phi_w = wp.array(phi.reshape(-1), dtype=wp.float64, device=dev)
            fl_w = wp.array(fl.reshape(-1), dtype=wp.float64, device=dev)
            q_w = wp.zeros(phi.size, dtype=wp.float64, device=dev)
            tc_w = wp.array(T_cold.reshape(-1), dtype=wp.float64, device=dev)
            th_w = wp.array(T_hot.reshape(-1), dtype=wp.float64, device=dev)

            os.environ["LPBF_PLUME_ATTEN_M"] = "0.0"
            ig_c = trace_keyhole_rays_device(phi_w, fl_w, q_w, nx, ny, nz, dx, dy, dz, bx, by, params, temp_1d_w=tc_w)
            ig_h = trace_keyhole_rays_device(phi_w, fl_w, q_w, nx, ny, nz, dx, dy, dz, bx, by, params, temp_1d_w=th_w)
            assert abs(ig_c["effective_absorptivity"] - eta_c) < 1e-3, f"GPU cold {ig_c['effective_absorptivity']} vs CPU {eta_c}"
            assert abs(ig_h["effective_absorptivity"] - eta_h) < 1e-3, f"GPU hot {ig_h['effective_absorptivity']} vs CPU {eta_h}"
            assert ig_c["energy_balance_error_W"] < 1e-12
            assert ig_h["energy_balance_error_W"] < 1e-12

            os.environ["LPBF_PLUME_ATTEN_M"] = "2500.0"
            ig_pl = trace_keyhole_rays_device(phi_w, fl_w, q_w, nx, ny, nz, dx, dy, dz, bx, by, params, temp_1d_w=th_w)
            assert ig_pl["effective_absorptivity"] > ig_h["effective_absorptivity"] + 0.02
            assert ig_pl["energy_balance_error_W"] < 1e-12
    finally:
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    test_temp_optics_cpu_and_gpu()
    print("PASS: test_temp_optics_cpu_and_gpu")
