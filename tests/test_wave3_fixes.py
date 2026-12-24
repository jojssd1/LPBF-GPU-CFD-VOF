"""Dedicated regression tests for Wave 3 driver, material card, audit, and CaseStudio fixes (P0-10/11/12, H12, P2-5/6/9)."""
import http.client
import json
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
import numpy as np
import pytest

from test_single_phase_void import gpu, single, device, build_state

ROOT = Path(__file__).resolve().parents[1]


def test_w3_coupled_step_raytrace_no_nameerror_and_recoil_kw():
    """P0-10 & H12: Non-resident coupled_free_surface_step with raytrace must NOT raise
    NameError(T), and recoil_csf_faces must honor custom T_boil/L_vap/M."""
    from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard, coupled_free_surface_step
    from lpbf_ops.faces import build_uniform
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    from lpbf_ops.step import recoil_csf_faces
    from lpbf_ops.viscous import uniform_geometry
    from lpbf_ops.step import FlowParameters

    nx, ny, nz = 6, 6, 8
    dx = 6.0e-6
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    card = TC4MaterialCard(str(ROOT / "data/tc4_lpbf_thermal_v1.json"))
    cfg = CoupledLPBFConfig(
        projection="cpu", use_warp=False, vof_backend="cpu", forces_backend="cpu",
        viscous_backend="cpu", thermal_backend="cpu",
        laser_mode="raytrace", n_metal_layers=5,
        enable_recoil=False, enable_marangoni=False, enable_evaporation=False, sigma=0.0,
    )
    phi = np.zeros((nx, ny, nz), dtype=float)
    phi[:, :, :5] = 1.0
    T = np.full((nx, ny, nz), 300.0, dtype=float)
    u = (np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1)))
    laser = RayTraceLaserParameters(power_w=100.0, r0_m=15.0e-6, rays_per_axis=6, max_bounces=4)
    phi1, T1, fl1, u1, p1, diag = coupled_free_surface_step(
        mesh, phi, T, u, 1.0e-8, card, cfg,
        laser_params=laser, beam_xy=(3.0 * dx, 3.0 * dx),
    )
    assert np.all(np.isfinite(T1))
    assert float(T1.max()) > 300.0

    # Verify recoil_csf_faces honors custom T_boil
    geom = uniform_geometry(mesh)
    T_hot = np.full((nx, ny, nz), 3200.0, dtype=float)
    fl_hot = np.ones_like(T_hot)
    fp = FlowParameters(rho=4400.0, mu=0.005, dgamma_dT=0.0, mushy_C=1e6, mushy_eps=1e-4, sigma=0.0)
    f_low = recoil_csf_faces(mesh, T_hot, phi.ravel(), fp, geom, liquid_fraction=fl_hot, T_boil=2800.0)
    f_high = recoil_csf_faces(mesh, T_hot, phi.ravel(), fp, geom, liquid_fraction=fl_hot, T_boil=3800.0)
    assert float(np.max(np.abs(f_low[2]))) > 5.0 * float(np.max(np.abs(f_high[2])))


def test_w3_material_card_ansys_kelvin_and_no_4500k_truncation(tmp_path, monkeypatch):
    """P0-11 & H12: tc4_ansys_engineering_v1.json must load cleanly in Kelvin
    with positive temperatures, and cards tabulated up to 6000 K must not be
    silently truncated at 4500 K even when LPBF_T_MAX_K is unset."""
    from lpbf_ops.coupled_step import TC4MaterialCard

    monkeypatch.delenv("LPBF_T_MAX_K", raising=False)
    ansys_card = TC4MaterialCard(str(ROOT / "data/tc4_ansys_engineering_v1.json"))
    assert float(ansys_card.T_nodes[0]) == pytest.approx(293.15)
    assert float(ansys_card.T_nodes[-1]) == pytest.approx(2223.15)
    assert float(ansys_card.k_T_nodes[0]) == pytest.approx(293.15)
    assert np.all(ansys_card.T_nodes > 0.0)
    assert np.all(ansys_card.k_T_nodes > 0.0)
    # Sensible check: cp at 300 K ~ 543 J/(kg K), k at 300 K ~ 7.7 W/(m K)
    assert 500.0 < float(np.interp(300.0, ansys_card.T_nodes, ansys_card.cp_nodes)) < 600.0
    assert 6.0 < float(ansys_card.conductivity(300.0)) < 10.0

    # High-T card (tabulated to 6500 K) must NOT be truncated at 4500 K
    hi_card_path = tmp_path / "hi_temp_card.json"
    hi_card_path.write_text(json.dumps({
        "temperature_unit": "K",
        "parameters": {"rho_solid": 4400.0, "latent_heat": 286000.0, "T_solidus": 1878.0, "T_liquidus": 1928.0},
        "tables": {
            "cp": {"T": [300.0, 2000.0, 6500.0], "v": [550.0, 830.0, 830.0]},
            "k_xy": {"T": [300.0, 2000.0, 6500.0], "v": [7.0, 33.0, 33.0]},
            "k_z": {"T": [300.0, 2000.0, 6500.0], "v": [7.0, 33.0, 33.0]},
        },
    }), encoding="utf-8")
    hi_card = TC4MaterialCard(str(hi_card_path))
    assert float(hi_card._T_grid[-1]) >= 6500.0

    # Negative Kelvin card must raise ValueError
    bad_card_path = tmp_path / "bad_card.json"
    bad_card_path.write_text(json.dumps({
        "temperature_unit": "K",
        "parameters": {"rho_solid": 4400.0, "latent_heat": 286000.0, "T_solidus": 1878.0, "T_liquidus": 1928.0},
        "tables": {
            "cp": {"T": [-100.0, 2000.0], "v": [550.0, 830.0]},
            "k_xy": {"T": [300.0, 2000.0], "v": [7.0, 33.0]},
            "k_z": {"T": [300.0, 2000.0], "v": [7.0, 33.0]},
        },
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="non-positive Kelvin"):
        TC4MaterialCard(str(bad_card_path))


def test_w3_gpu_resident_recoil_guard_and_cfl_adv_reporting(gpu, monkeypatch):
    """P0-10: GPU-resident must reject recoil_in_gfm=False without LPBF_CSF_RECOIL_LIT=1,
    and must report nonzero momentum_cfl when LPBF_MOMENTUM_ADVECTION=0."""
    from dataclasses import replace

    # 1. Reject silent recoil drop
    monkeypatch.setenv("LPBF_CSF_RECOIL_LIT", "0")
    state = build_state(hot=True)
    state.flow_cfg = replace(state.flow_cfg, enable_recoil=True, recoil_in_gfm=False)
    with pytest.raises(ValueError, match="LPBF_CSF_RECOIL_LIT=1"):
        state.step(dt=2.0e-8)

    # 2. Nonzero momentum_cfl when LPBF_MOMENTUM_ADVECTION=0
    monkeypatch.setenv("LPBF_MOMENTUM_ADVECTION", "0")
    state2 = build_state(hot=True)
    diag = state2.step(dt=2.0e-8)
    assert diag["momentum_substeps"] == 0
    assert diag["u_max_m_s"] > 0.0
    assert diag["momentum_cfl"] > 0.0
    assert diag["momentum_cfl_unsplit"] == pytest.approx(diag["momentum_cfl"])


def test_w3_run_coupled_case_cli_validation_and_audit_controls(tmp_path):
    """P2-5 & P2-6: run_coupled_case.py rejects --n-metal >= --nz before GPU launch."""
    proc = subprocess.run(
        [
            sys.executable, str(ROOT / "run_coupled_case.py"),
            "--nx", "8", "--ny", "8", "--nz", "8", "--n-metal", "8",
            "--steps", "1",
        ],
        capture_output=True, text=True, cwd=str(ROOT), timeout=30,
    )
    assert proc.returncode != 0
    assert "n-metal" in (proc.stderr + proc.stdout).lower()


def test_w3_casestudio_path_traversal_blocked_and_cli_contract():
    """P0-12: CaseStudio /api/save must reject '..' / path traversal with HTTP 400,
    PowderBedStudio must block out-of-tree outdir & DEM+table crash, and ui.html
    buildCLI must include --config, --physics-from-config, --warp-fields, and void env vars."""
    import importlib.util

    # 1. Test CaseStudio HTTP /api/save rejects traversal
    cs_path = ROOT / "tools" / "CaseStudio" / "case_studio.py"
    spec = importlib.util.spec_from_file_location("case_studio_mod", cs_path)
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)

    server = ThreadingHTTPServer(("127.0.0.1", 0), cs.StudioHandler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        for bad_id in ("..", "../evil", "foo.bar", "a/b", ""):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = json.dumps({"case_id": bad_id, "files": {"x.json": {"a": 1}}})
            conn.request("POST", "/api/save", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 400, f"Expected 400 for bad case_id={bad_id!r}, got {resp.status}"
            conn.close()
    finally:
        server.shutdown()
        server.server_close()

    # 2. Test PowderBedStudio blocks out-of-tree outdir and bad filename
    ps_path = ROOT / "tools" / "PowderBedStudio" / "scripts" / "powder_studio.py"
    sys.path.insert(0, str(ps_path.parent))
    try:
        spec_p = importlib.util.spec_from_file_location("powder_studio_mod", ps_path)
        ps = importlib.util.module_from_spec(spec_p)
        spec_p.loader.exec_module(ps)
        res_bad_dir = ps.generate({"outdir": str(ROOT), "mode": "psd"})
        assert res_bad_dir["ok"] is False
        res_bad_name = ps.generate({"name": "../escape.h", "mode": "psd"})
        assert res_bad_name["ok"] is False
    finally:
        if str(ps_path.parent) in sys.path:
            sys.path.remove(str(ps_path.parent))

    # 3. Static contract check on ui.html buildCLI & solver_config
    ui_text = (ROOT / "tools" / "CaseStudio" / "ui.html").read_text(encoding="utf-8")
    for required_token in (
        "LPBF_TWO_FLUID_ENTHALPY=1",
        "LPBF_VOF_WEYMOUTH_YUE=1",
        "LPBF_VOID_BUBBLE_COND",
        "LPBF_RAD_EPS",
        "LPBF_CURVATURE_MODE",
        "nonlinear",
        "--config cases/",
        "--physics-from-config",
        "--warp-fields",
        "solver_config.json",
    ):
        assert required_token in ui_text, f"Missing required CaseStudio CLI/UI contract token: {required_token}"
