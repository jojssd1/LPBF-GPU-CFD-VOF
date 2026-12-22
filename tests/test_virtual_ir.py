"""Acceptance & parity tests for the offline Virtual IR Camera (Section 7)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.virtual_ir.camera import (
    apply_normalized_psf,
    image_radiance,
    integrate_exposure_radiance,
)
from lpbf_ops.virtual_ir.config import (
    CameraConfig,
    EmissivityConfig,
    RayTraceConfig,
    SpectralConfig,
)
from lpbf_ops.virtual_ir.interface import build_interface_geometry
from lpbf_ops.virtual_ir.inversion import extract_tam_series, invert_camera_image
from lpbf_ops.virtual_ir.io_vtk import read_pvd_collection, read_vtk_structured_points
from lpbf_ops.virtual_ir.radiometry import (
    band_integrated_radiance,
    invert_radiance_to_temperature,
    planck_spectral_radiance,
)
from lpbf_ops.virtual_ir.raytrace import WARP_AVAILABLE, trace_cpu, trace_cuda
from lpbf_ops.virtual_ir.synthetic import (
    analytic_hotspot_tam_s,
    make_conical_cavity,
    make_cylindrical_cavity,
    make_flat_plate,
    make_moving_hotspot_radiance,
    make_tilted_plane,
    make_two_wall_vgroove,
)


def _spec():
    return SpectralConfig(mode="monochromatic", wavelength_nm=850.0)


def test_flat_plate_direct_radiance_and_no_self_reflection():
    geom = make_flat_plate(nx=16, ny=16, nz=16, T_metal=2200.0, T_gas=300.0, sub_frac=10.4)
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="fixed", eps_fixed=0.35, angular_law="isotropic")
    ray_cfg = RayTraceConfig(max_bounces=16, env_temperature_K=0.0)
    res = trace_cpu(geom, spec, eps_cfg, ray_cfg)

    expected = 0.35 * planck_spectral_radiance(2200.0, 850.0e-9)
    assert np.all(res.hit_mask)
    rel_err = np.max(np.abs(res.direct_L - expected)) / expected
    assert rel_err <= 1.0e-3
    assert np.max(np.abs(res.reflected_L)) == 0.0
    assert np.max(np.abs(res.env_L)) == 0.0


def test_blackbody_has_zero_reflection_even_in_cavity():
    geom = make_cylindrical_cavity(nx=24, ny=24, nz=24, radius_m=30e-6, depth_m=72e-6, isothermal=False)
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="fixed", eps_fixed=1.0, angular_law="isotropic")
    ray_cfg = RayTraceConfig(max_bounces=16, env_temperature_K=0.0)
    res = trace_cpu(geom, spec, eps_cfg, ray_cfg)
    assert np.max(np.abs(res.reflected_L)) == 0.0
    assert np.max(np.abs(res.remaining_weight)) == 0.0


def test_isothermal_cavity_equilibrium():
    T_eq = 2400.0
    geom = make_conical_cavity(nx=24, ny=24, nz=26, top_radius_m=36e-6, depth_m=90e-6, T_wall=T_eq, T_bottom=T_eq)
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="fixed", eps_fixed=0.40, angular_law="isotropic")
    ray_cfg = RayTraceConfig(max_bounces=24, min_weight=1e-6, env_temperature_K=T_eq)
    res = trace_cpu(geom, spec, eps_cfg, ray_cfg)
    b_eq = planck_spectral_radiance(T_eq, 850.0e-9)
    # Include residual weight * b_eq check -> strict radiative equilibrium!
    rel_err = np.max(np.abs(res.total_L + res.remaining_weight * b_eq - b_eq)) / b_eq
    assert rel_err <= 1.0e-2
    assert np.max(res.remaining_weight) < 1e-4


def test_tilted_plane_position_normal_and_gas_independence():
    dx = 6.0e-6
    geom_cold, z0 = make_tilted_plane(nx=28, ny=12, nz=24, dx=dx, tilt_deg=30.0, T_metal=2200.0, T_gas=300.0)
    geom_hot, _ = make_tilted_plane(nx=28, ny=12, nz=24, dx=dx, tilt_deg=30.0, T_metal=2200.0, T_gas=5000.0)
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="fixed", eps_fixed=0.35, angular_law="isotropic")
    ray_cfg = RayTraceConfig(max_bounces=0, env_temperature_K=300.0)

    r_cold = trace_cpu(geom_cold, spec, eps_cfg, ray_cfg)
    r_hot = trace_cpu(geom_hot, spec, eps_cfg, ray_cfg)

    # Pure gas temperature jump (+4700 K) MUST NOT contaminate metal-side interface T
    dT = np.max(np.abs(r_hot.hit_T_K[r_cold.hit_mask] - r_cold.hit_T_K[r_cold.hit_mask]))
    assert dT <= 1.0

    # Check interior plane height accuracy <= 0.5 * dx and outward normal angle
    nx = r_cold.shape_xy[0]
    xs = (np.arange(nx) + 0.5) * dx
    z_analytic = z0 + math.tan(math.radians(30.0)) * (xs - 0.5 * nx * dx)
    mid = slice(4, nx - 4)
    z_err_cells = np.abs(r_cold.hit_pos_m[mid, 6, 2] - z_analytic[mid]) / dx
    assert np.median(z_err_cells) <= 0.5
    cos_exp = math.cos(math.radians(30.0))
    assert np.abs(np.median(r_cold.hit_cos_theta[mid, 6]) - cos_exp) < 0.08


def test_two_wall_vgroove_geometric_series():
    geom = make_two_wall_vgroove(nx=32, ny=8, nz=24, dx=6.0e-6, T_metal=2500.0)
    spec = _spec()
    eps = 0.30
    eps_cfg = EmissivityConfig(mode="fixed", eps_fixed=eps, angular_law="isotropic")
    res = trace_cpu(geom, spec, eps_cfg, RayTraceConfig(max_bounces=8, env_temperature_K=0.0))
    b_val = planck_spectral_radiance(2500.0, 850.0e-9)
    # In a 90-deg V-groove, nadir rays undergo exactly 2 hits (direct + 1 bounce) -> eps + (1-eps)*eps
    expected_2hit = (eps + (1.0 - eps) * eps) * b_val
    mid_sl = (slice(10, 22), 4)
    vals = res.total_L[mid_sl]
    # Ignore exact apex singularity pixel where ray hits both walls within 1 voxel
    ok = np.abs(vals - expected_2hit) / expected_2hit < 0.05
    assert np.sum(ok) >= 8


def test_cpu_vs_cuda_parity_and_diffuse_convergence():
    if not WARP_AVAILABLE:
        pytest.skip("Warp not installed")
    import warp as wp
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")

    geom = make_conical_cavity(nx=24, ny=24, nz=24, top_radius_m=36e-6, depth_m=84e-6)
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="phase", eps_solid=0.35, eps_liquid=0.25, angular_law="schlick")
    ray_cfg = RayTraceConfig(max_bounces=8, env_temperature_K=300.0)

    r_cpu = trace_cpu(geom, spec, eps_cfg, ray_cfg)
    r_gpu = trace_cuda(geom, spec, eps_cfg, ray_cfg, device="cuda:0")
    rel_l2 = float(np.linalg.norm(r_cpu.total_L - r_gpu.total_L) / max(np.linalg.norm(r_cpu.total_L), 1e-30))
    assert rel_l2 <= 0.01

    # Diffuse MC noise should shrink from spp=8 to spp=32
    d8a = trace_cuda(geom, spec, eps_cfg, RayTraceConfig(max_bounces=6, reflection_model="diffuse", diffuse_samples=8, seed=1), device="cuda:0")
    d8b = trace_cuda(geom, spec, eps_cfg, RayTraceConfig(max_bounces=6, reflection_model="diffuse", diffuse_samples=8, seed=2), device="cuda:0")
    d32a = trace_cuda(geom, spec, eps_cfg, RayTraceConfig(max_bounces=6, reflection_model="diffuse", diffuse_samples=32, seed=1), device="cuda:0")
    d32b = trace_cuda(geom, spec, eps_cfg, RayTraceConfig(max_bounces=6, reflection_model="diffuse", diffuse_samples=32, seed=2), device="cuda:0")
    err8 = float(np.linalg.norm(d8a.total_L - d8b.total_L))
    err32 = float(np.linalg.norm(d32a.total_L - d32b.total_L))
    assert err32 < err8


def test_phi_hit_min_passes_through_low_phi_wisp():
    # Cold 1% VOF wisp hovering above a hot flat plate: phi_hit_min=1e-9 hits the wisp,
    # phi_hit_min=0.05 passes cleanly through to the real 2000 K surface on CPU & CUDA.
    from lpbf_ops.virtual_ir.raytrace import trace_scene
    nx, ny, nz = 12, 12, 16
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :6] = 1.0
    phi[5, 5, 12] = 0.01  # 1% gas-borne wisp
    T = np.full((nx, ny, nz), 2000.0, dtype=np.float64)
    T[5, 5, 12] = 450.0   # cold wisp
    geom = build_interface_geometry(phi, None, T, 6e-6, 6e-6, 6e-6)
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="fixed", eps_fixed=0.35)
    for dev in ("cpu", "cuda:0"):
        tr_raw = trace_scene(geom, spec, eps_cfg, RayTraceConfig(max_bounces=0, phi_hit_min=1e-9), device=dev)
        tr_flt = trace_scene(geom, spec, eps_cfg, RayTraceConfig(max_bounces=0, phi_hit_min=0.05), device=dev)
        assert tr_raw.hit_T_K[5, 5] < 600.0
        assert abs(tr_flt.hit_T_K[5, 5] - 2000.0) < 1e-6


def test_vectorized_plic_normal_and_alpha_parity():
    from lpbf_ops.plic import plic_alpha, plic_normal
    from lpbf_ops.virtual_ir.interface import _plic_alpha_vec, _plic_normal_mixed

    rng = np.random.default_rng(1234)
    # 1. Exact parity on 300 random 3D normals + 1D/2D/diagonal degenerate normals
    n_rand = rng.normal(size=(300, 3))
    n_deg = np.array([
        [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0],
        [0.6, 0.8, 0.0], [0.0, -0.5, 0.8660254], [-0.70710678, 0.0, 0.70710678],
        [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [0.5, 0.5, 0.0], [0.2, 0.3, 0.9],
    ], dtype=np.float64)
    normals = np.vstack([n_rand, n_deg])
    phis = np.concatenate([rng.uniform(1e-5, 1.0 - 1e-5, size=300), np.array([0.01, 0.1, 0.25, 0.37, 0.5, 0.63, 0.75, 0.9, 0.99, 0.42])])
    a_vec = _plic_alpha_vec(normals, phis)
    a_ref = np.array([plic_alpha(normals[i], float(phis[i])) for i in range(len(phis))], dtype=np.float64)
    np.testing.assert_allclose(a_vec, a_ref, atol=1e-11, rtol=1e-11)

    # 2. Exact parity of _plic_normal_mixed vs plic_normal on a tilted 3D plane
    x, y, z = np.meshgrid(np.arange(10), np.arange(10), np.arange(10), indexing="ij")
    s = 0.55 * (x - 5.0) + 0.31 * (y - 5.0) + 0.77 * (z - 5.0)
    phi = np.clip(0.5 - s / 2.2, 0.0, 1.0)
    mask = (phi > 1e-9) & (phi < 1.0 - 1e-9)
    n_fast = _plic_normal_mixed(phi, mask, 6e-6, 6e-6, 6e-6)
    n_ref = plic_normal(phi, dx=6e-6, dy=6e-6, dz=6e-6)
    np.testing.assert_allclose(n_fast[mask], n_ref[mask], atol=1e-12, rtol=1e-12)


def test_gpu_context_matches_cpu_geom_and_cuda_trace():
    from lpbf_ops.virtual_ir.gpu_context import VirtualIRGPUContext
    geom = make_conical_cavity(nx=32, ny=32, nz=28)
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="phase", eps_solid=0.35, eps_liquid=0.25, angular_law="schlick")
    ray_cfg = RayTraceConfig(max_bounces=8, phi_hit_min=0.5, env_temperature_K=300.0)
    ref = trace_cuda(geom, spec, eps_cfg, ray_cfg, device="cuda:0")
    ctx = VirtualIRGPUContext(device="cuda:0")
    T_raw = np.where(np.isfinite(geom.T_metal), geom.T_metal, 300.0)
    ctx.upload_frame(geom.phi, geom.fl, T_raw, geom.dx, geom.dy, geom.dz, spec)
    got = ctx.trace(spec, eps_cfg, ray_cfg)
    rel_l2 = float(np.linalg.norm(got.total_L - ref.total_L) / max(np.linalg.norm(ref.total_L), 1e-30))
    assert rel_l2 < 1e-9
    np.testing.assert_array_equal(got.hit_mask, ref.hit_mask)


def test_camera_psf_floor_saturation_and_inversion():
    spec = _spec()
    eps_cfg = EmissivityConfig(mode="fixed", eps_fixed=0.35)
    cam = CameraConfig(
        pixel_pitch_um=10.0, psf_sigma_um=12.0, enable_psf=True,
        exposure_us=20.0, enable_exposure=True, gain_mode="fixed",
        gain_dl_per_radiance_s=1.0e-5, floor_zero_dl=100.0, saturation_dl=4095.0,
    )
    # 1. Uniform radiance interior preserved by normalized PSF
    uni = np.full((64, 64), 1.0e12, dtype=np.float64)
    out_u = apply_normalized_psf(uni, 6e-6, 6e-6, 12e-6)
    np.testing.assert_allclose(out_u[10:-10, 10:-10], uni[10:-10, 10:-10], rtol=1e-12)

    # 2. Point source diffuses (peak drops, sum conserved)
    pt = np.zeros((64, 64), dtype=np.float64)
    pt[32, 32] = 1.0e14
    out_p = apply_normalized_psf(pt, 6e-6, 6e-6, 12e-6)
    assert out_p[32, 32] < pt[32, 32]
    np.testing.assert_allclose(out_p.sum(), pt.sum(), rtol=1e-6)

    # 3. Floor zeroing + 4095 saturation clip + NaN inversion on saturated pixels
    rad = np.full((32, 32), 1.0e12, dtype=np.float64)
    rad[:8, :] = 1.0e6    # way below 100 DL floor
    rad[24:, :] = 1.0e16  # way above 4095 DL saturation
    img = image_radiance(rad, 10e-6, 10e-6, cam, spec, eps_cfg)
    assert np.all(img.dl_post_clip[:8, :] == 0.0)
    assert np.all(img.saturation_mask[24:, :])
    assert np.all(img.dl_post_clip[24:, :] == 4095.0)
    inv = invert_camera_image(img, spec, eps_cfg, exposure_s=20e-6)
    assert np.all(np.isnan(inv["T_app_K"][img.saturation_mask]))
    assert np.all(np.isfinite(inv["T_lower_bound_K"][img.saturation_mask]))

    # 4. Scalar-eps broadcasting + saturated hole does not split melt-pool length
    from lpbf_ops.virtual_ir.inversion import extract_surface_pool_dimensions
    from lpbf_ops.virtual_ir.radiometry import invert_radiance_to_temperature
    L_2d = np.full((10, 5), 1.0e12, dtype=np.float64)
    T_bc = invert_radiance_to_temperature(L_2d, 0.35, spec)
    assert T_bc.shape == (10, 5) and np.all(np.isfinite(T_bc))
    T_pool = np.full((20, 9), 1500.0, dtype=np.float64)
    T_pool[5:15, 3:6] = 2200.0
    sat_hole = np.zeros_like(T_pool, dtype=bool)
    T_pool[9:11, 4] = np.nan
    sat_hole[9:11, 4] = True
    dm_broken = extract_surface_pool_dimensions(T_pool, 10e-6, 10e-6, 1928.15, beam_xy_m=(100e-6, 45e-6))
    dm_fixed = extract_surface_pool_dimensions(T_pool, 10e-6, 10e-6, 1928.15, beam_xy_m=(100e-6, 45e-6), above_thr_mask=sat_hole)
    assert dm_fixed["length_um"] > dm_broken["length_um"] + 30.0
    assert dm_fixed["length_um"] > 90.0


def test_exposure_blur_analytic_tam_and_unrecoverable_window():
    r0 = 40e-6
    v = 1.23
    T_bg, T_pk, T_thr = 300.0, 2800.0, 1928.15
    # Dense sampling for analytical TAM & exposure integration
    ts_dense = np.linspace(0.0, 200e-6, 201)
    T_center = np.array([make_moving_hotspot_radiance(nx=128, ny=40, v_m_s=v, t_s=t, x0_m=150e-6, r0_m=r0, T_bg_K=T_bg, T_peak_K=T_pk)[45, 20] for t in ts_dense])
    tam_num = extract_tam_series(ts_dense, T_center, T_thr, max_reliable_dt_s=10e-6)
    tam_exact_us = analytic_hotspot_tam_s(r0, v, T_bg, T_pk, T_thr) * 1e6
    assert abs(tam_num["tam_us"] - tam_exact_us) < 1.5
    assert tam_num["reliable"] is True

    # Exposure window blur: integrated peak < instantaneous peak
    rads = [make_moving_hotspot_radiance(t_s=t) for t in (0.0, 10e-6, 20e-6)]
    r_int, status_ok = integrate_exposure_radiance(rads, [0.0, 10e-6, 20e-6], 20e-6, 20e-6)
    assert status_ok == "ok"
    assert r_int.max() < rads[0].max()

    # Intentionally sparse unrecoverable exposure window -> MUST flag insufficient_cfd_sampling
    _, status_bad = integrate_exposure_radiance(rads[:2], [0.0, 150e-6], 20e-6, 150e-6)
    assert status_bad == "insufficient_cfd_sampling"


def test_pvd_non_uniform_and_vtk_c_vs_f_order(tmp_path):
    nx, ny, nz = 4, 3, 2
    phi = np.arange(nx * ny * nz, dtype=np.float64).reshape(nx, ny, nz) / (nx * ny * nz)
    T = 300.0 + 100.0 * phi
    for order, comment in (("C", "LPBF snapshot"), ("F", "LPBF snapshot order=F")):
        fp = tmp_path / f"frame_{order}.vtk"
        lines = [
            "# vtk DataFile Version 3.0",
            comment,
            "ASCII",
            "DATASET STRUCTURED_POINTS",
            f"DIMENSIONS {nx} {ny} {nz}",
            "ORIGIN 3e-6 3e-6 3e-6",
            "SPACING 6e-6 6e-6 6e-6",
            f"POINT_DATA {nx*ny*nz}",
            "SCALARS phi float 1",
            "LOOKUP_TABLE default",
            *[f"{v:.10g}" for v in phi.ravel(order=order)],
            "SCALARS temperature_K float 1",
            "LOOKUP_TABLE default",
            *[f"{v:.10g}" for v in T.ravel(order=order)],
        ]
        fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        snap = read_vtk_structured_points(fp)
        assert snap.order == order
        np.testing.assert_allclose(snap.fields["phi"], phi, atol=1e-9)
        np.testing.assert_allclose(snap.fields["temperature_K"], T, atol=1e-8)

    # Non-uniform PVD timestamps
    pvd = tmp_path / "case.pvd"
    pvd.write_text(
        '<?xml version="1.0"?><VTKFile type="Collection" version="0.1"><Collection>'
        '<DataSet timestep="0.0" file="frame_C.vtk"/>'
        '<DataSet timestep="3.467e-5" file="frame_F.vtk"/>'
        '</Collection></VTKFile>',
        encoding="utf-8",
    )
    frs = read_pvd_collection(pvd)
    assert len(frs) == 2 and frs[1].timestep_s == pytest.approx(3.467e-5)

    # Reject VTI mixing
    pvd_bad = tmp_path / "bad.pvd"
    pvd_bad.write_text(
        '<?xml version="1.0"?><VTKFile type="Collection" version="0.1"><Collection>'
        '<DataSet timestep="0" file="frame_0.vti"/>'
        '</Collection></VTKFile>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        read_pvd_collection(pvd_bad)
