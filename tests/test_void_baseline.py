"""Regression checks for the 2280832 single-phase NIST profile."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lpbf_ops.void_mode import void_baseline


def test_profile_is_explicit_and_single_phase_only(monkeypatch):
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    monkeypatch.delenv("LPBF_VOID_BASELINE", raising=False)
    assert not void_baseline()
    monkeypatch.setenv("LPBF_VOID_BASELINE", "2280832")
    assert void_baseline()
    monkeypatch.setenv("LPBF_VOID_BASELINE", "typo")
    with pytest.raises(ValueError, match="LPBF_VOID_BASELINE"):
        void_baseline()
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "0")
    assert not void_baseline()


def test_baseline_heat_in_backing_metal(monkeypatch):
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    from lpbf_ops import warp_kernels as wk
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    monkeypatch.setenv("LPBF_VOID_BASELINE", "2280832")
    monkeypatch.setenv("LPBF_CELL_ALIGNED_RAYS", "1")
    monkeypatch.setenv("LPBF_PLUME_ATTEN_M", "5000")
    monkeypatch.setenv("LPBF_OPT_TEMP_DRUDE", "0")
    monkeypatch.setenv("LPBF_RAY_SMOOTH_PASSES", "0")
    h = 3.e-6
    phi = np.zeros((10, 6, 12))
    phi[:, :, :5] = 1.
    phi[:, :, 4] = .999998995
    phi[:, :, 5] = .000887743
    p = wp.from_numpy(phi.ravel(), device="cuda")
    q = wp.zeros_like(p)
    t = wp.from_numpy(np.full(phi.size, 2500.), device="cuda")
    laser = RayTraceLaserParameters(50., 3*h, y_symmetry=True, beer_lambert_ell_m=2.e-6)
    for samples in (2, 12, 2):
        monkeypatch.setenv("LPBF_RAY_SUBCELL", str(samples))
        info = wk.trace_keyhole_rays_device(p, None, q, *phi.shape, h, h, h,
                                           5*h, 0., laser, temp_1d_w=t, precision="fp64")
        source = q.numpy().reshape(phi.shape)
        assert source[:, :, 4].sum() > 0 and source[:, :, 5:].sum() == 0.
        assert info["plume_scale"] == info["plume_escape_power_W"] == 0.
        assert info["energy_balance_error_W"] < 1.e-11
        assert source.sum()*h**3 == pytest.approx(info["absorbed_power_W"], abs=1.e-11, rel=0)
