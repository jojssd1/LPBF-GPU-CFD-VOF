"""Small single-phase regression cases. Run with python -m pytest tests/test_single_phase_void.py."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from lpbf_ops.void_mode import check_void_options, void_threshold
from lpbf_ops.metrics import surface_trend
from run_coupled_case import build_cell_centers, instant_pool_metrics_um, write_paraview_vtk


@pytest.fixture
def single(monkeypatch):
    for name in ("SINGLE_PHASE_VOID", "TWO_FLUID_ENTHALPY", "VOF_WEYMOUTH_YUE",
                 "MOMENTUM_ADVECTION", "CAP_FL_GATE", "EVAP_3D_CSF", "MARANGONI_3D",
                 "HYBRID_3D_CURV"):
        monkeypatch.setenv("LPBF_" + name, "1")
    for name in ("OPEN_TOP_P", "VAPOR_COND_TAU_US", "TOP_SPATTER_OUTFLOW", "NO_SUBSTRATE_REFILL"):
        monkeypatch.setenv("LPBF_" + name, "0")
    monkeypatch.setenv("LPBF_VOID_PHI_THR", "0.05")


@pytest.fixture
def gpu(single):
    wp = pytest.importorskip("warp")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA required for resident Warp tests")
    return wp


def test_options(single, monkeypatch):
    for flags in ((False, False, False), (True, True, False), (True, False, True)):
        with pytest.raises(ValueError):
            check_void_options(*flags)
    monkeypatch.setenv("LPBF_VOID_PHI_THR", "0.2")
    assert void_threshold() == 0.2
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "typo")
    with pytest.raises(ValueError, match="SINGLE_PHASE_VOID"):
        void_threshold()
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    for value in ("nan", "0", "0.51"):
        monkeypatch.setenv("LPBF_VOID_PHI_THR", value)
        with pytest.raises(ValueError):
            void_threshold()


def test_connected_depth_and_real_time():
    phi = np.ones((8, 6, 10))
    phi[:, :, 7:] = 0
    phi[3, 2, 2] = 0
    def depth():
        return instant_pool_metrics_um(phi, phi * 300, 1e-6, 1e-6, 1e-6, 7, 1928)[0]
    assert depth() == 0
    phi[3, 2, 5:7] = 0
    assert depth() == pytest.approx(2)
    phi[3, 2, 3:5] = 0
    assert depth() == pytest.approx(5)
    result = surface_trend([phi, phi.sum(axis=2)], [1, 3], 1e-6, 1e-6, times_s=[1e-6, 2.25e-6])
    assert result["points"][-1]["t_us"] == pytest.approx(2.25)


@pytest.mark.parametrize("half", [True, False])
def test_peak_and_instant_width(half):
    from lpbf_ops.metrics import pool_envelope_um
    shape = (8, 6, 10)
    d = 3e-6
    phi = np.ones(shape)
    T = np.full(shape, 300.)
    T[4, 0:3, 5:7] = 2200.
    centers = build_cell_centers(*shape, d, d, d)
    _, depth, width = instant_pool_metrics_um(phi, T, d, d, d, 7, 1928, half)
    envelope = pool_envelope_um(T, centers, 1928, half, 7*d, cell_width_m=d)
    assert envelope["W_um"] == pytest.approx(width)
    assert envelope["D_um"] == pytest.approx(depth)


def test_new_and_old_vtk(tmp_path, single):
    from tools.convert_vtk_for_paraview import parse_solver_vtk
    from tools.audit_flow3d_benchmark import load_legacy_vtk_structured_points
    from tools.diagnose_raytrace_vtk import read_lpbf_vtk as diagnostic
    from tools.plot_meltpool_morphology import read_lpbf_vtk as morphology
    import importlib.util
    spec = importlib.util.spec_from_file_location("root_plot", ROOT / "plot_meltpool_morphology.py")
    root = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root)
    shape = (3, 4, 5)
    x, y, z = np.indices(shape)
    phi = 100*x + 10*y + z
    u = (np.indices((4, 4, 5))[0], np.indices((3, 5, 5))[1], np.indices((3, 4, 6))[2])
    expected = np.stack((x, y, z), axis=-1) + 0.5
    f = tmp_path / "frame.vtk"
    write_paraview_vtk(f, build_cell_centers(*shape, 1, 1, 1), phi, phi+2300, phi.ravel(), u,
                       phi, SimpleNamespace(T_liq=1928), *shape, 1)
    lines = f.read_text().splitlines()
    i = lines.index("LOOKUP_TABLE default") + 1
    assert list(map(float, lines[i:i+4])) == [0, 100, 200, 10]
    for legacy in (False, True):
        if legacy:
            lines[1] = "LPBF coupled VOF-CFD snapshot"
            for i, line in enumerate(lines):
                if line.startswith(("LOOKUP_TABLE", "VECTORS")):
                    raw = lines[i+1:i+1+phi.size]
                    lines[i+1:i+1+phi.size] = np.array(raw).reshape(shape, order="F").ravel().tolist()
            f.write_text("\n".join(lines) + "\n")
        _, _, fields, velocity = parse_solver_vtk(f)
        np.testing.assert_array_equal(fields["pressure_Pa"], phi)
        np.testing.assert_array_equal(fields["melted"], phi > 0.5)
        np.testing.assert_array_equal(velocity, expected)
        np.testing.assert_array_equal(load_legacy_vtk_structured_points(f)["scalars"]["phi"], phi)
        for reader in (diagnostic, morphology, root.read_lpbf_vtk):
            fields = reader(f)["fields"]
            np.testing.assert_array_equal(fields["phi"], phi)
            if reader is not diagnostic:
                np.testing.assert_array_equal(fields["velocity_m_s"], expected)


def device(wp, values):
    return wp.from_numpy(np.asarray(values, dtype=np.float64).ravel(), device="cuda")


def test_uniform_gas_transport(gpu):
    from lpbf_ops.two_fluid_thermal import _tf_advect_consistent_kernel, _void_heat_correction
    wp = gpu
    hg = device(wp, [10, 10])
    e = wp.zeros_like(hg)
    exchange = wp.zeros_like(hg)
    vel = [device(wp, [0, 0.2, 0]), device(wp, np.zeros(4)), device(wp, np.zeros(4))]
    dt = [wp.float64(1.0)] * 3
    wp.launch(_tf_advect_consistent_kernel, 2, inputs=[
        hg, hg, hg, *vel, *[wp.zeros_like(v) for v in vel], e, *dt, wp.float64(10.0), 0, 2, 1, 1], device="cuda")
    np.testing.assert_allclose(e.numpy(), [8, 12])
    wp.launch(_void_heat_correction, 2, inputs=[e, hg, *vel, exchange, *dt, 1, 1], device="cuda")
    np.testing.assert_allclose(e.numpy(), [10, 10], rtol=0, atol=1e-14)
    np.testing.assert_allclose(exchange.numpy(), [2, -2])


def test_tangential_free_slip(gpu):
    from lpbf_ops.viscous_warp import _visc_diag_rhs_kernel, _visc_matvec_kernel
    wp = gpu
    # Interior metal face in a plane bordering a full void layer.
    metal = np.ones((3, 3, 3))
    metal[:, :, -1] = 0
    u = device(wp, metal)
    rho = device(wp, np.ones(27))
    diag, inv, rhs, out, drag = [wp.zeros_like(u) for _ in range(5)]
    unit = wp.float64(1.0)
    wp.launch(_visc_diag_rhs_kernel, 27, inputs=[rho, u, drag, u, diag, inv, rhs, 0, 3, 3, 3,
              unit, unit, unit, unit, unit, 1, -1, 0, 0], device="cuda")
    wp.launch(_visc_matvec_kernel, 27, inputs=[u, u, diag, out, 3, 3, 3, unit, unit, unit], device="cuda")
    assert out.numpy()[13] == 1
    assert out.numpy()[14] == 0


def test_shared_solid_face(gpu):
    from lpbf_ops.gpu_resident import _block_solid_faces
    # Three faces between adjacent columns at the same z. Only the first
    # contains cold metal. The third is a cold gas to hot metal interface.
    wp = gpu
    left = wp.from_numpy(np.array([0, 2, 4], dtype=np.int32), device="cuda")
    right = wp.from_numpy(np.array([2, 4, 6], dtype=np.int32), device="cuda")
    blocked = wp.zeros(3, dtype=wp.int32, device="cuda")
    phi = device(wp, [0.4, 0, 1, 0, 0, 0, 1, 0])
    fl = device(wp, [0, 0, 1, 0, 0, 0, 1, 0])
    anchored = wp.from_numpy(np.ones(8, dtype=np.int32), device="cuda")
    for a, b in [(left, right), (right, left)]:
        u = device(wp, [1, 2, 3])
        wp.launch(_block_solid_faces, 3, inputs=[phi, fl, anchored, a, b, blocked, u, 2, 1,
                                                wp.float64(0.05), wp.float64(0.05)], device="cuda")
        np.testing.assert_array_equal(blocked.numpy(), [1, 0, 0])
        np.testing.assert_array_equal(u.numpy(), [0, 2, 3])


def test_momentum_subcycle(gpu):
    from lpbf_ops.momentum_advect_warp import advect_momentum_mac_device
    faces = [device(gpu, np.full(80, 0.35)) for _ in range(3)]
    assert advect_momentum_mac_device(*faces, 1, 1, 1, 1, 4, 4, 4) == 3
    for arr in faces:
        assert max(abs(arr.numpy())) <= 0.35 + 1e-14


def test_pressure_guards_and_coarse_operator(gpu):
    from lpbf_ops import gfm_warp as g
    wp = gpu
    with pytest.raises(ValueError):
        g._MGPCGProjector((4, 4, 4), "fp64", 0)
    for kernel in (g._residual_f32_kernel, g._residual_f64_kernel):
        for value in (np.nan, np.inf, -1):
            out = device(wp, [0])
            wp.launch(kernel, 1, inputs=[device(wp, [value]), device(wp, [1]), out], device="cuda")
            assert out.numpy()[0] < 0
    for dtype in (np.float64, np.float32):
        edges = wp.from_numpy(np.ones(4, dtype=dtype), device="cuda")
        diag = wp.from_numpy(np.full(8, 3.25, dtype=dtype), device="cuda")
        out = wp.zeros(1, dtype=diag.dtype, device="cuda")
        wp.launch(g._galerkin_diag, 1, inputs=[edges, edges, edges, diag, out, 2, 2], device="cuda")
        assert out.numpy()[0] == 2.0


def build_state(hot=False):
    from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard
    from lpbf_ops.gpu_resident import GPUResidentState
    from lpbf_ops.faces import build_uniform
    from test_gpu_resident_parity import _make_hot_dimple_ic
    shape = (24, 12, 24)
    dx = 3e-6
    mesh = build_uniform(*shape, dx, dx, dx)
    card = TC4MaterialCard(str(ROOT / "data/tc4_lpbf_thermal_v1.json"))
    cfg = CoupledLPBFConfig(projection="warp", preconditioner="mg", mg_precision="fp64",
             viscous_rtol=1e-9, vof_backend="warp", forces_backend="warp", viscous_backend="warp",
             thermal_backend="warp", use_warp=True, symmetry=(1, -1), warp_graph_block=4,
             n_metal_layers=16, rho_gas=15.0, capillary_theta=0.25, laser_mode="raytrace",
             enable_recoil=hot, enable_marangoni=hot, enable_evaporation=hot,
             gravity_z=0, sigma=1.52 if hot else 0, bottom_temperature_K=300)
    phi, T, u, p = _make_hot_dimple_ic(*shape, 16, dx, 0.45 * shape[0] * dx, 0.0)
    if not hot:
        for v in u:
            v.fill(0)
        phi.fill(0)
        phi[:, :, :16] = 1
        phi[4, 4, 4] = 0
        phi[6, 6, -1] = 0.75
        T.fill(300)
        T[:, :, 0] = 320
        T[6, 6, -1] = 700
        T[6, 6, -4] = 2400
        p[:] = np.arange(p.size)
    return GPUResidentState.from_numpy(phi, T, u, p, mesh, card, cfg)


def test_zero_rhs_cavity_and_top_exit(gpu, monkeypatch):
    monkeypatch.setenv("LPBF_TOP_SPATTER_OUTFLOW", "2")
    state = build_state()
    for dt in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="dt"):
            state.step(dt=dt)
    diag = state.step(dt=2e-8)
    phi, T, _, u, p = state.snapshot_to_numpy()
    b = diag["balance"]
    assert np.max(abs(p)) == 0 and all(np.max(abs(v)) == 0 for v in u)
    assert phi[4, 4, 4] == 0 and phi[6, 6, -1] == 0 and T[6, 6, -1] == 300
    assert state.T_peak_to_numpy()[6, 6, -4] == 0
    assert diag["liquid_cells"] == diag["melted_metal_cells"] == 0
    assert b["exit_m3"] == pytest.approx(0.75 * state.cell_vol, abs=1e-28)
    assert abs(b["volume_residual_m3"]) < 1e-26
    assert b["exit_J"] > 0 and b["bottom_J"] < 0 and b["evaporation_J"] == 0
    assert abs(b["heat_residual_J"]) < 1e-15
    print("cavity and exit", b)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_void_optics_ignores_hot_void_but_keeps_metal_response(gpu, monkeypatch, precision):
    from lpbf_ops.optical import read_temp_optics_config, fresnel_normal
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    from lpbf_ops.warp_kernels import trace_keyhole_rays_device

    for key, value in {"PLUME_ATTEN_M": "5000", "PLUME_T_MIN": "1500",
                       "OPT_TEMP_DRUDE": "1", "OPT_T_SOLID": "3200", "OPT_T_HOT": "4200",
                       "OPT_N_SOLID": "3.5", "OPT_N_HOT": "3.5",
                       "OPT_K_SOLID": "5.2", "OPT_K_HOT": "3.0"}.items():
        monkeypatch.setenv("LPBF_" + key, value)
    assert read_temp_optics_config()["plume_atten"] == 0
    p = np.zeros((16, 16, 24))
    p[:, :, :4] = 1.0
    phi = device(gpu, p)
    out = gpu.zeros_like(phi)
    h = 3e-6
    beam = RayTraceLaserParameters(1., 3*h, max_bounces=8)
    tol = 4e-6 if precision == "fp32" else 1e-12

    def trace(metal, void, x=8*h):
        temp = device(gpu, np.where(p > 0, metal, void))
        d = trace_keyhole_rays_device(phi, None, out, *p.shape, h, h, h, x, 8*h, beam,
                                      precision=precision, temp_1d_w=temp, plume_scale=1.)
        assert d["plume_escape_power_W"] == d["plume_scale"] == 0
        assert d["effective_absorptivity"] == d["apparent_absorptivity"]
        assert d["energy_balance_error_W"] < tol
        q = out.numpy().reshape(p.shape).copy()
        assert not np.any(q[p == 0])
        return d["effective_absorptivity"], q

    cold, q = trace(300., 300.)
    hot_void, q2 = trace(300., 6000.)
    np.testing.assert_array_equal(q, q2)
    assert cold == hot_void == pytest.approx(fresnel_normal(3.5, 5.2), abs=tol)
    assert trace(4300., 6000.)[0] == pytest.approx(fresnel_normal(3.5, 3.0), abs=tol)
    zero, empty = trace(4300., 6000., x=-100*h)
    assert zero == 0 and not np.any(empty)


def test_output_interval_independence(gpu, monkeypatch):
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    for key, value in {"PLUME_ATTEN_M": "5000", "PLUME_PEVAP_LO": "0.01",
                       "PLUME_PEVAP_HI": "0.8", "PLUME_T_MIN": "1500",
                       "OPT_TEMP_DRUDE": "1"}.items():
        monkeypatch.setenv("LPBF_" + key, value)
    laser = RayTraceLaserParameters(power_w=120., r0_m=35e-6, ry_m=35e-6, max_bounces=8,
                                   y_symmetry=True, k_extinct_solid=5.15)
    def run(every):
        state = build_state(hot=True)
        trace = []
        for i in range(1, 6):
            d = state.step(dt=5e-8, laser_params=laser, beam_xy=(32.4e-6 + i * 25e-9, 0.0),
                           need_full_diag=i % every == 0)
            if i % every == 0:
                state.snapshot_to_numpy()
            assert d["div_linf"] < 1e-5
            assert abs(d["balance"]["heat_residual_J"]) < 1e-14
            assert abs(d["balance"]["volume_residual_m3"]) < 1e-25
            trace.append((d["laser"]["absorbed_power_W"], d["laser"]["plume_escape_power_W"],
                          d["evaporative_cooling_W"], d["laser"]["plume_scale"]))
            assert d["laser"]["n_rays"] > 0
        phi, T, fl, u, p = state.snapshot_to_numpy()
        return np.array(trace), phi, T, fl, *u, p
    dense = run(1)
    sparse = run(4)
    print("absorbed, plume, evaporation (W), plume scale", dense[0])
    # A stale job script must never trigger optical loss from the void temperature.
    np.testing.assert_array_equal(dense[0][:, [1, 3]], 0.0)
    assert dense[0][:, 2].max() > 0.8 and np.ptp(dense[0][:, 2]) > 0
    monkeypatch.setenv("LPBF_PLUME_ATTEN_M", "0")
    baseline = run(1)
    for a, b, c in zip(dense, sparse, baseline):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(a, c, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("solver", ["pressure", "viscous"])
def test_reject_unconverged_step(gpu, monkeypatch, solver):
    from lpbf_ops import gpu_resident, viscous_warp
    module, func = ((gpu_resident, "run_fused_visc_mg_device") if solver == "pressure"
                    else (viscous_warp, "viscous_predict_warp_device"))
    original = getattr(module, func)
    def limited(*args, **kwargs):
        kwargs["maxiter"] = 1
        kwargs["projection_rtol" if solver == "pressure" else "rtol"] = 1e-15
        return original(*args, **kwargs)
    monkeypatch.setattr(module, func, limited)
    with pytest.raises(RuntimeError, match=solver.capitalize() + " PCG failed"):
        build_state(hot=True).step(dt=5e-8)
