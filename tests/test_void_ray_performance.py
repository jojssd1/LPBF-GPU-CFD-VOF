"""Equivalence checks for grouped Gaussian rays and compacted PLIC passes."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lpbf_ops.raytrace_laser import RayTraceLaserParameters, build_gaussian_rays


@pytest.mark.parametrize("m,extent", [(1, 2.), (12, 2.), (4, 5.)])
def test_grouping_only_permutes_samples(monkeypatch, m, extent):
    monkeypatch.setenv("LPBF_CELL_ALIGNED_RAYS", "1")
    laser = RayTraceLaserParameters(180., 2.4, 1.2, beam_dir=(.1, .2, -1.),
                                   cutoff_radius_factor=extent)
    args = (laser, 1.35, 4.4, 8., 12., 5., .75, .5, m)
    x, d, p, total = build_gaussian_rays(*args)
    gx, gd, gp, gtotal = build_gaussian_rays(*args, group_cells=True)
    # Stable sort by incident cell, preserving subcell order.
    cell = (x[:, 0] // .75) * 10 + x[:, 1] // .5
    order = np.argsort(cell, kind="stable")
    assert total == gtotal and total > 0
    for orig, grouped in ((x, gx), (d, gd), (p, gp)):
        np.testing.assert_array_equal(orig[order], grouped)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_queue_and_buffer_reuse(monkeypatch, precision):
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    from lpbf_ops import warp_kernels as wk

    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    monkeypatch.setenv("LPBF_PLUME_ATTEN_M", "0")
    monkeypatch.setenv("LPBF_CELL_ALIGNED_RAYS", "1")
    monkeypatch.setattr(wk, "_COMPACT_MIN_LIVE", 1)
    # Isolate the cache and force the tail pass after a single split.
    monkeypatch.setattr(wk, "_COMPACT_PASSES", 1)
    monkeypatch.setattr(wk.trace_keyhole_rays_warp_or_cpu, "_grid_cache", {}, raising=False)
    monkeypatch.setattr(wk.trace_keyhole_rays_warp_or_cpu, "_ray_cache", {}, raising=False)
    h = 3.e-6
    phi = np.zeros((10, 6, 12))
    phi[:, :, :3] = 1.
    for m, film, limit in [(2, .003, 3), (5, .001, 9), (3, .002, 20), (2, .003, 3)]:
        phi[:, :, 8] = film
        monkeypatch.setenv("LPBF_RAY_SUBCELL", str(m))
        laser = RayTraceLaserParameters(50., 3*h, y_symmetry=True, max_bounces=limit,
                                       beam_dir=(.1, -.1, -1.), beer_lambert_ell_m=2.e-6)
        p = wp.from_numpy(phi.ravel(), device="cuda")
        q = wp.zeros_like(p)

        def trace(threshold):
            monkeypatch.setattr(wk, "_COMPACT_MIN_RAYS", threshold)
            info = wk.trace_keyhole_rays_device(p, None, q, *phi.shape, h, h, h,
                                                5*h, 0., laser, precision=precision)
            return q.numpy().copy().reshape(phi.shape), info

        ref, direct = trace(10**9)
        actual, queued = trace(1)
        assert actual[:, :, :3].sum() > 0 and actual[:, :, 8].sum() > 0
        np.testing.assert_array_equal(ref, actual)
        assert direct["multi_bounce_power_W"] > 0
        assert queued["plume_escape_power_W"] == 0
        for name in direct:
            assert queued[name] == pytest.approx(direct[name], abs=1.e-11, rel=1.e-13)
        cache = wk.trace_keyhole_rays_warp_or_cpu._ray_cache
        assert len(cache) == 1
        buf = next(iter(cache.values()))
        if m == 5:
            large = buf["pow"]
        if limit == 20:
            assert buf["pow"] is large and buf["pending"].shape[0] >= 3*(limit+1)


def test_tail_pass_does_not_truncate_reflections(monkeypatch):
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    from lpbf_ops import warp_kernels as wk, raytrace_laser as optics

    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    monkeypatch.setattr(wk, "_COMPACT_MIN_RAYS", 1)
    monkeypatch.setattr(wk, "_COMPACT_MIN_LIVE", 1)

    def horizontal(*args, **kwargs):
        return np.array([[3.5, 3.5, 3.5]]), np.array([[1., 0., 0.]]), np.ones(1), 1.

    monkeypatch.setattr(optics, "build_gaussian_rays", horizontal)
    phi = np.zeros((7, 7, 7))
    phi[[0, -1], :, :] = 1.
    p = wp.from_numpy(phi.ravel(), device="cuda")
    q = wp.zeros_like(p)
    beam = RayTraceLaserParameters(1., 1., max_bounces=20, min_power_fraction=1.e-12)
    info = wk.trace_keyhole_rays_device(p, None, q, *phi.shape, 1., 1., 1., 3., 3., beam)
    assert info["max_bounces_observed"] == 20
    assert info["cutoff_power_W"] > 0 and info["escaped_power_W"] == 0
    assert info["energy_balance_error_W"] < 1.e-13
