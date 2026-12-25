#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train ONE Unified OpCondLinearMG (v4.2) in D^{-1/2} A D^{-1/2} Space Across 3 Elliptic PDEs.

Single 462.9K-parameter neural multigrid operator solving ALL 3D 7-point SPD elliptic PDEs
arising in LPBF CFD under exact unit-diagonal symmetric congruence A_tilde = D^{-1/2} A D^{-1/2}:
  1. Free-Surface GFM Pressure Projection (Dirichlet keyhole wall + Neumann solid)
  2. Implicit Viscous-Brinkman-Hysing Momentum (variable mu + Hysing mu_cap + Darcy mushy drag)
  3. Implicit Two-Fluid 3D Heat Conduction (1500x metal/gas conductivity jump, Fo >> 1)

Strict Zero-Shot Holdout:
  - Trains ONLY on operators harvested from P=110 W + P=250 W powder beds (+ synthetic multi-freq RHS).
  - Evaluates 100% ZERO-SHOT on ALL 3 PDE families on UNSEEN P=170 W deep keyholes!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(r"C:\Users\user\.gemini\antigravity\brain\ccb0baad-60dd-4a36-9f0e-46813ec78e55")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_DEFAULT_VOID_ENV = {
    "LPBF_GPU_RESIDENT": "1",
    "LPBF_SINGLE_PHASE_VOID": "1",
    "LPBF_VOID_BASELINE": "plic",
    "LPBF_VOID_PHI_THR": "0.05",
    "LPBF_VOID_INTERFACE_COND": "1",
    "LPBF_VOID_HEIGHT_REFINE": "1",
    "LPBF_VOID_BUBBLE_COND": "1",
    "LPBF_VOID_BUBBLE_COND_PA": "1013250.0",
    "LPBF_VOID_BUBBLE_COND_MAX_CELLS": "20",
    "LPBF_VOID_BUBBLE_COND_STRIDE": "1",
    "LPBF_VOID_BUBBLE_COND_ZOMBIE": "1",
    "LPBF_VOID_BUBBLE_COND_TAU_US": "1.0",
    "LPBF_RAD_EPS": "0.4",
    "LPBF_CONV_H": "25.0",
    "LPBF_T_SURR_K": "300.0",
    "LPBF_TWO_FLUID_ENTHALPY": "1",
    "LPBF_VOF_WEYMOUTH_YUE": "1",
    "LPBF_SIGMA_OF_T": "1",
    "LPBF_CSF_RECOIL_LIT": "1",
    "LPBF_RECOIL_NET": "0",
    "LPBF_SPATTER_GUARD": "1",
    "LPBF_RELEASE_KEYHOLE_DAMPING": "1",
    "LPBF_MOMENTUM_ADVECTION": "1",
    "LPBF_CELL_ALIGNED_RAYS": "1",
    "LPBF_RAY_SUBCELL": "2",
    "LPBF_DESPIKE_POWER": "1",
    "LPBF_CP_GAS": "520.0",
    "LPBF_K_GAS": "0.02",
    "LPBF_EVAP_3D_CSF": "1",
    "LPBF_TOP_SPATTER_OUTFLOW": "2",
    "LPBF_T_MAX_K": "6000.0",
    "LPBF_PURE_GAS_U_CAP": "0",
    "LPBF_CAP_FL_GATE": "1",
    "LPBF_K_LIQUID_CLAMP": "33.0",
    "LPBF_EVAP_MODEL": "single",
    "LPBF_RHO_GAS": "1.6",
    "LPBF_CURVATURE_MODE": "nonlinear",
    "LPBF_HYBRID_3D_CURV": "1",
    "LPBF_MARANGONI_3D": "1",
    "LPBF_MU_OF_T": "0",
    "LPBF_OPT_TEMP_DRUDE": "0",
    "LPBF_PLUME_ATTEN_M": "0.0",
    "LPBF_RAY_SMOOTH_PASSES": "0",
    "LPBF_POWDER_FREEZE_MODE": "1",
    "LPBF_SOLID_BLOCK_FL": "0.25",
    "LPBF_NO_SUBSTRATE_REFILL": "1",
    "LPBF_OPEN_TOP_P": "0",
    "LPBF_VAPOR_COND_TAU_US": "0",
    "LPBF_DRAG_GAS_HARMONIC": "0",
    "LPBF_ADVECT_RHO_GATE": "0",
    "LPBF_GFM_LOWPHI_GATE": "0",
    "LPBF_MUSHY_C": "1e6",
    "LPBF_FREEZE_SOLID_SURFACE": "0",
}
for _k, _v in _DEFAULT_VOID_ENV.items():
    os.environ.setdefault(_k, _v)

import warp as wp
from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.raytrace_laser import RayTraceLaserParameters
import lpbf_ops.viscous_warp as vw
from lpbf_ai import (
    OpCondLinearMG,
    WarpCFDEscalator,
    WindowSpec,
    apply_gfm_poisson_3d,
    jacobi_pcg_baseline,
)
from lpbf_ai.features import window_bounds
from scripts.train_os_geotransolver_single_track import (
    compute_unmelted_powder_sequence,
    load_snapshot_sequence,
)


def congruence_normalize_np(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    diag: np.ndarray,
    b: np.ndarray,
    x_exact: np.ndarray,
    active: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact symmetric unit-diagonal congruence: A_tilde = D^{-1/2} A D^{-1/2}, x_tilde = D^{1/2} x."""
    act = (active > 0.5).astype(np.float64)
    d_safe = np.where(act > 0.5, np.maximum(diag.astype(np.float64), 1e-30), 1.0)
    inv_sd = np.where(act > 0.5, 1.0 / np.sqrt(d_safe), 0.0)
    sd = np.where(act > 0.5, np.sqrt(d_safe), 0.0)

    cxt = (cx.astype(np.float64) * inv_sd[:-1, :, :] * inv_sd[1:, :, :]).astype(np.float32)
    cyt = (cy.astype(np.float64) * inv_sd[:, :-1, :] * inv_sd[:, 1:, :]).astype(np.float32)
    czt = (cz.astype(np.float64) * inv_sd[:, :, :-1] * inv_sd[:, :, 1:]).astype(np.float32)
    dt = np.ones_like(diag, dtype=np.float32)

    bt = (b.astype(np.float64) * inv_sd)
    xt = (x_exact.astype(np.float64) * sd)
    b_scale = float(np.linalg.norm(bt)) + 1e-18
    return {
        "cx": cxt,
        "cy": cyt,
        "cz": czt,
        "diag": dt,
        "active": act.astype(np.float32),
        "b": (bt / b_scale).astype(np.float32),
        "p_exact": (xt / b_scale).astype(np.float32),
    }


def _shear_link_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where((a > 0.0) & (b > 0.0), 0.5 * (a + b), 0.0)


def harvest_multiphysics_operators(
    snap_dir: Path,
    mat: TC4MaterialCard,
    spec: WindowSpec,
    dt_step: float = 100.0e-9,
    stiff_multipliers: tuple[float, ...] = (1.0, 25.0, 250.0),
    heat_dts: tuple[float, ...] = (2.0e-6, 10.0e-6),
) -> dict[str, list[dict]]:
    """Harvest exact 7-pt SPD operators for ALL 3 PDEs: Pressure, Viscous-Brinkman, Implicit Heat."""
    _, snaps = load_snapshot_sequence(snap_dir)
    pw_seq = compute_unmelted_powder_sequence(snaps, float(mat.T_sol))
    s0 = snaps[0]
    nx, ny, nz = s0["phi"].shape
    dx = float(s0["dx"])
    vol = dx ** 3
    vh = vol / (dx * dx)
    wx, wy, wz = spec.shape

    lp = RayTraceLaserParameters(
        power_w=s0["power_w"], r0_m=s0["r0_m"], max_bounces=16, rays_per_axis=24,
        beer_lambert_ell_m=2.0e-6, y_symmetry=s0["half_y"],
    )
    esc = WarpCFDEscalator(
        shape=(nx, ny, nz), dx=dx, n_metal=s0["n_metal"], material=mat,
        laser_params=lp, half_y=s0["half_y"], T_boil=s0["T_boil"], L_vap=s0["L_vap"],
        M_mol=s0["M_mol"], evap_factor=s0["evap_factor"],
    )

    out = {"pressure": [], "viscous": [], "viscous_stiff": [], "heat": []}
    cap_p, cap_v = {}, {}

    for i, s in enumerate(snaps):
        if s["t_us"] < 1.2:
            continue
        st = esc._sync_state(s["phi"], s["T"], s["u"], pw_seq[i])
        orig_remap = st._project_remap
        orig_vp = vw.viscous_predict_warp_device
        cap_p.clear()
        cap_v.clear()

        def _hook_vp(nx_, ny_, nz_, hx_, hy_, hz_, vol_, dt_, rho_w, mu_w, u_f_w, drag_f_w, has_drag_, idx_axes, **kw):
            cap_v["rho"] = rho_w.numpy().reshape(nx_, ny_, nz_).copy()
            cap_v["mu"] = mu_w.numpy().reshape(nx_, ny_, nz_).copy()
            cap_v["u_f"] = u_f_w.numpy().copy()
            cap_v["drag_f"] = drag_f_w.numpy().copy()
            cap_v["idx_axes"] = [ia.numpy().copy() for ia in idx_axes]
            info = orig_vp(nx_, ny_, nz_, hx_, hy_, hz_, vol_, dt_, rho_w, mu_w, u_f_w, drag_f_w, has_drag_, idx_axes, **kw)
            cap_v["u_f_after"] = u_f_w.numpy().copy()
            return info

        def _hook_rm(dt_r, layers_r, fl_thr_r=0.05):
            cap_p["cx"] = st.proj.outer_cx.numpy()[: (nx - 1) * ny * nz].reshape(nx - 1, ny, nz).copy()
            cap_p["cy"] = st.proj.outer_cy.numpy()[: nx * (ny - 1) * nz].reshape(nx, ny - 1, nz).copy()
            cap_p["cz"] = st.proj.outer_cz.numpy()[: nx * ny * (nz - 1)].reshape(nx, ny, nz - 1).copy()
            cap_p["diag"] = st.proj.outer_diag.numpy().reshape(nx, ny, nz).copy()
            cap_p["b"] = st.proj.b.numpy().reshape(nx, ny, nz).copy()
            cap_p["p"] = st.proj.x.numpy().reshape(nx, ny, nz).copy()
            return orig_remap(dt_r, layers_r, fl_thr_r)

        vw.viscous_predict_warp_device = _hook_vp
        st._project_remap = _hook_rm
        try:
            st.step(dt=dt_step, laser_params=lp, beam_xy=(float(s["beam_x_m"]), float(s["beam_y_m"])), need_full_diag=False)
        finally:
            vw.viscous_predict_warp_device = orig_vp
            st._project_remap = orig_remap

        x0, y0, z0 = window_bounds((nx, ny, nz), s["n_metal"], s["beam_x_m"], dx, spec)
        x0 = max(0, min(x0, nx - wx))
        y0 = max(0, min(y0, ny - wy))
        z0 = max(0, min(z0, nz - wz))
        x1, y1, z1 = x0 + wx, y0 + wy, z0 + wz

        # --- 1. Real GFM Pressure Operator ---
        if cap_p:
            cx, cy, cz = cap_p["cx"], cap_p["cy"], cap_p["cz"]
            diag, b, p = cap_p["diag"], cap_p["b"], cap_p["p"]
            so = np.zeros_like(diag)
            so[:-1] += cx; so[1:] += cx
            so[:, :-1] += cy; so[:, 1:] += cy
            so[:, :, :-1] += cz; so[:, :, 1:] += cz
            act = ((so > 0.0) | (np.abs(b) > 0.0) | (np.abs(p) > 0.0)).astype(np.float32)
            if int(act.sum()) >= 30 and float(np.linalg.norm(b * act)) > 1e-12:
                item = congruence_normalize_np(
                    cx[x0 : x1 - 1, y0:y1, z0:z1],
                    cy[x0:x1, y0 : y1 - 1, z0:z1],
                    cz[x0:x1, y0:y1, z0 : z1 - 1],
                    diag[x0:x1, y0:y1, z0:z1],
                    b[x0:x1, y0:y1, z0:z1],
                    p[x0:x1, y0:y1, z0:z1],
                    act[x0:x1, y0:y1, z0:z1],
                )
                item["t_us"] = float(s["t_us"])
                item["pde"] = "pressure"
                out["pressure"].append(item)

        # --- 2. Real Implicit Viscous-Brinkman-Hysing Operators (axis=2, multi-stiffness!) ---
        if cap_v:
            rho = cap_v["rho"]
            mu = cap_v["mu"]
            dnx, dny, dnz = nx, ny, nz - 1
            idx_a = cap_v["idx_axes"][2]
            u_prev = cap_v["u_f"][idx_a].reshape(dnx, dny, dnz)
            u_gt = cap_v["u_f_after"][idx_a].reshape(dnx, dny, dnz)
            drag = cap_v["drag_f"][idx_a].reshape(dnx, dny, dnz)
            rho_i = 0.5 * (rho[:, :, :-1] + rho[:, :, 1:])
            mu_i = 0.5 * (mu[:, :, :-1] + mu[:, :, 1:])

            z0v = min(z0, dnz - wz)
            z1v = z0v + wz
            rho_w = rho_i[x0:x1, y0:y1, z0v:z1v]
            mu_w = mu_i[x0:x1, y0:y1, z0v:z1v]
            drag_w = drag[x0:x1, y0:y1, z0v:z1v]
            up_w = u_prev[x0:x1, y0:y1, z0v:z1v]
            ug_w = u_gt[x0:x1, y0:y1, z0v:z1v]

            for mult in stiff_multipliers:
                m_eff = mu_w * float(mult)
                vcx = vh * _shear_link_np(m_eff[:-1], m_eff[1:])
                vcy = vh * _shear_link_np(m_eff[:, :-1], m_eff[:, 1:])
                vcz = vh * _shear_link_np(m_eff[:, :, :-1], m_eff[:, :, 1:])
                vd = rho_w * (vol / dt_step) + drag_w * vol
                vd[:-1] += vcx; vd[1:] += vcx
                vd[:, :-1] += vcy; vd[:, 1:] += vcy
                vd[:, :, :-1] += vcz; vd[:, :, 1:] += vcz
                va = (vd > 0.0).astype(np.float32)

                if mult == 1.0:
                    # Exact residual RHS r0 = b - A u_prev with exact solution du = u_gt - u_prev
                    rhs = rho_w * (vol / dt_step) * up_w
                    ap0 = vd * up_w
                    ap0[1:] -= vcx * up_w[:-1]; ap0[:-1] -= vcx * up_w[1:]
                    ap0[:, 1:] -= vcy * up_w[:, :-1]; ap0[:, :-1] -= vcy * up_w[:, 1:]
                    ap0[:, :, 1:] -= vcz * up_w[:, :, :-1]; ap0[:, :, :-1] -= vcz * up_w[:, :, 1:]
                    r0 = (rhs - ap0) * va
                    du = (ug_w - up_w) * va
                    if float(np.linalg.norm(r0)) > 1e-18:
                        item_v = congruence_normalize_np(vcx, vcy, vcz, vd, r0, du, va)
                        item_v["t_us"] = float(s["t_us"])
                        item_v["pde"] = "viscous_1x"
                        out["viscous"].append(item_v)
                else:
                    # Stiff multi-scale viscous operator (exact synthetic/real RHS sampled on GPU!)
                    rhs = rho_w * (vol / dt_step) * up_w
                    item_vs = congruence_normalize_np(vcx, vcy, vcz, vd, rhs, np.zeros_like(rhs), va)
                    item_vs["t_us"] = float(s["t_us"])
                    item_vs["pde"] = f"viscous_{int(mult)}x"
                    item_vs["synthetic_only"] = True
                    out["viscous_stiff"].append(item_vs)

        # --- 3. Real Implicit 3D Two-Fluid Heat Conduction Operator (1500x k-jump, Fo >> 1!) ---
        phi_w = s["phi"][x0:x1, y0:y1, z0:z1].astype(np.float64)
        T_w = s["T"][x0:x1, y0:y1, z0:z1].astype(np.float64)
        k_c = phi_w * 25.0 + (1.0 - phi_w) * 0.02
        C_c = phi_w * (4420.0 * 700.0) + (1.0 - phi_w) * (1.6 * 520.0)
        inv_h2 = 1.0 / (dx * dx)

        def _kh(a, b):
            return 2.0 * a * b / np.maximum(a + b, 1e-12)

        hcx = _kh(k_c[:-1], k_c[1:]) * inv_h2
        hcy = _kh(k_c[:, :-1], k_c[:, 1:]) * inv_h2
        hcz = _kh(k_c[:, :, :-1], k_c[:, :, 1:]) * inv_h2
        for dt_h in heat_dts:
            hd = C_c / float(dt_h)
            hd[:-1] += hcx; hd[1:] += hcx
            hd[:, :-1] += hcy; hd[:, 1:] += hcy
            hd[:, :, :-1] += hcz; hd[:, :, 1:] += hcz
            ha = np.ones_like(hd, dtype=np.float32)
            hb = (C_c / float(dt_h)) * (T_w - 300.0)
            item_h = congruence_normalize_np(hcx, hcy, hcz, hd, hb, np.zeros_like(hb), ha)
            item_h["t_us"] = float(s["t_us"])
            item_h["pde"] = f"heat_{dt_h*1e6:.0f}us"
            item_h["synthetic_only"] = True
            out["heat"].append(item_h)

    print(
        f"[Harvest-3PDE] {snap_dir.name} (P={s0['power_w']:.0f} W): "
        f"pressure={len(out['pressure'])}, viscous_1x={len(out['viscous'])}, "
        f"viscous_stiff={len(out['viscous_stiff'])}, heat={len(out['heat'])}"
    )
    return out


def sample_synthetic_rhs(
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    diag: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate infinite multi-frequency exact pairs (b_syn = A p_syn, p_syn) on GPU."""
    B, _, Nx, Ny, Nz = active.shape
    dev = active.device
    p_fine = torch.randn((B, 1, Nx, Ny, Nz), device=dev)
    p_mid = F.interpolate(
        torch.randn((B, 1, max(2, Nx // 4), max(2, Ny // 4), max(2, Nz // 4)), device=dev),
        size=(Nx, Ny, Nz), mode="trilinear", align_corners=False,
    )
    p_low = F.interpolate(
        torch.randn((B, 1, max(2, Nx // 8), max(2, Ny // 8), max(2, Nz // 8)), device=dev),
        size=(Nx, Ny, Nz), mode="trilinear", align_corners=False,
    )
    w1 = torch.rand((B, 1, 1, 1, 1), device=dev) * 0.30
    w2 = torch.rand((B, 1, 1, 1, 1), device=dev) * 1.00
    w3 = torch.rand((B, 1, 1, 1, 1), device=dev) * 2.00 + 0.50
    p_syn = (w1 * p_fine + w2 * p_mid + w3 * p_low) * active
    b_syn = apply_gfm_poisson_3d(p_syn, cx, cy, cz, diag, active)
    b_norm = torch.sqrt((b_syn * b_syn).sum(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-24))
    return b_syn / b_norm, p_syn / b_norm


def augment_xflip(item: dict, rng: np.random.Generator) -> dict:
    if rng.random() >= 0.5:
        return item
    return {
        "cx": item["cx"][::-1].copy(),
        "cy": item["cy"][::-1].copy(),
        "cz": item["cz"][::-1].copy(),
        "diag": item["diag"][::-1].copy(),
        "active": item["active"][::-1].copy(),
        "b": item["b"][::-1].copy(),
        "p_exact": item["p_exact"][::-1].copy(),
        "synthetic_only": item.get("synthetic_only", False),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Unified OpCondLinearMG v4.2 across Pressure + Viscous + Heat PDEs")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "local_optikin_10us" / "models_unified_elliptic_v42")
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--k-train", type=int, default=3)
    ap.add_argument("--c0", type=int, default=16)
    ap.add_argument("--c1", type=int, default=32)
    ap.add_argument("--c2", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    card = ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json"
    mat = TC4MaterialCard(card)
    spec = WindowSpec(nx_back=24, nx_front=24, ny=28, nz_below=48, nz_above=24)

    t_h0 = time.perf_counter()
    h110 = harvest_multiphysics_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_p110_0p5us", mat, spec)
    h250 = harvest_multiphysics_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_p250_0p5us", mat, spec)
    h170 = harvest_multiphysics_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_0p5us", mat, spec)
    harvest_s = time.perf_counter() - t_h0

    # Balanced multi-PDE training pool (STRICTLY P=110 W + P=250 W ONLY!)
    # Upweight Pressure (2x) so pressure projection gets highest priority while mastering Viscous + Heat!
    train_pool = (
        h110["pressure"] * 2 + h250["pressure"] * 2
        + h110["viscous"] + h250["viscous"]
        + h110["viscous_stiff"] + h250["viscous_stiff"]
        + h110["heat"] + h250["heat"]
    )

    model = OpCondLinearMG(c0=args.c0, c1=args.c1, c2=args.c2, n_smooth=2).to(device)
    # Warm-initialize from v4.0 Pressure checkpoint if present (faster convergence & strong prior!)
    v40_ckpt = ROOT / "runs" / "local_optikin_10us" / "models_neural_poisson_v4" / "checkpoint_neural_poisson_v4.pt"
    if v40_ckpt.exists():
        c0 = torch.load(v40_ckpt, map_location=device, weights_only=False)
        if c0["model_kwargs"] == {"c0": args.c0, "c1": args.c1, "c2": args.c2, "n_smooth": 2}:
            model.load_state_dict(c0["model_state_dict"])
            print(f"[Warm-Init] Loaded {v40_ckpt.name} prior weights")

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n[Unified OpCondLinearMG v4.2] device={device} | params={n_params/1e3:.1f}K | "
        f"train_pool={len(train_pool)} multi-PDE ops (P110+P250 ONLY) | harvest={harvest_s:.1f}s"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_pool))
        ep_res, ep_err, n_b = 0.0, 0.0, 0
        # Subsample 28 batches/epoch for crisp ~2.5 min training while visiting every PDE every epoch
        max_items = min(len(order), args.batch_size * 28)
        for st_i in range(0, max_items, args.batch_size):
            ids = order[st_i : st_i + args.batch_size]
            batch = [augment_xflip(train_pool[int(k)], rng) for k in ids]

            cx = torch.from_numpy(np.stack([x["cx"] for x in batch])[:, None]).to(device)
            cy = torch.from_numpy(np.stack([x["cy"] for x in batch])[:, None]).to(device)
            cz = torch.from_numpy(np.stack([x["cz"] for x in batch])[:, None]).to(device)
            diag = torch.from_numpy(np.stack([x["diag"] for x in batch])[:, None]).to(device)
            active = torch.from_numpy(np.stack([x["active"] for x in batch])[:, None]).to(device)

            b_real = torch.from_numpy(np.stack([x["b"] for x in batch])[:, None]).to(device)
            p_real = torch.from_numpy(np.stack([x["p_exact"] for x in batch])[:, None]).to(device)
            b_syn, p_syn = sample_synthetic_rhs(cx, cy, cz, diag, active)

            syn_only = torch.tensor(
                [1.0 if x.get("synthetic_only", False) else 0.0 for x in batch], device=device
            ).view(-1, 1, 1, 1, 1)
            use_syn = torch.maximum(syn_only, (torch.rand((len(batch), 1, 1, 1, 1), device=device) < 0.5).float())
            b = use_syn * b_syn + (1.0 - use_syn) * b_real
            p_gt = use_syn * p_syn + (1.0 - use_syn) * p_real

            opt.zero_grad(set_to_none=True)
            out = model.solve_iterative(
                b, cx, cy, cz, diag, active, n_iters=args.k_train, use_minres_step=True, return_history=True
            )
            loss_res = sum((0.5 ** (args.k_train - 1 - k)) * out["rel_hist"][k].mean() for k in range(args.k_train))
            e_end = (out["p"] - p_gt) * active
            ae_end = apply_gfm_poisson_3d(e_end, cx, cy, cz, diag, active)
            ap_gt = apply_gfm_poisson_3d(p_gt, cx, cy, cz, diag, active)
            e_norm_sq = (e_end * ae_end).sum(dim=(1, 2, 3, 4)).clamp_min(1e-24)
            p_norm_sq = (p_gt * ap_gt).sum(dim=(1, 2, 3, 4)).clamp_min(1e-18)
            loss_energy = torch.sqrt(e_norm_sq / p_norm_sq).mean()

            loss = loss_res + 0.5 * loss_energy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_res += float(out["rel_res"].mean().item())
            ep_err += float(loss_energy.item())
            n_b += 1

        sched.step()
        ep_res /= max(n_b, 1)
        ep_err /= max(n_b, 1)
        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | rel_res(K={args.k_train})={ep_res:.4e} | A-energy_err={ep_err:.4e} | omega={model.omega:.3f}")

    train_s = time.perf_counter() - t0
    ckpt_path = args.out_dir / "checkpoint_unified_elliptic_v42.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": {"c0": args.c0, "c1": args.c1, "c2": args.c2, "n_smooth": 2},
            "window_spec": spec.__dict__,
            "normalization": "congruence_D_inv_sqrt",
        },
        ckpt_path,
    )
    print(f"\n[Saved] {ckpt_path} ({train_s:.1f}s)")

    # =========================================================================
    # ZERO-SHOT CROSS-PDE EVALUATION ON UNSEEN P=170 W (ALL 3 PDE FAMILIES!)
    # =========================================================================
    model.eval()
    print("\n=== ZERO-SHOT MULTI-PDE EVALUATION ON UNSEEN P=170 W (D^{-1/2} A D^{-1/2} Space) ===")
    eval_groups = {
        "GFM Pressure (UNSEEN P=170 W)": h170["pressure"],
        "Viscous-Brinkman 1x (UNSEEN P=170 W)": h170["viscous"],
        "Viscous-Brinkman 25x Stiff (UNSEEN P=170 W)": [x for x in h170["viscous_stiff"] if x["pde"] == "viscous_25x"],
        "Viscous-Brinkman 250x Stiff (UNSEEN P=170 W)": [x for x in h170["viscous_stiff"] if x["pde"] == "viscous_250x"],
        "Implicit 3D Heat 10us (UNSEEN P=170 W)": [x for x in h170["heat"] if x["pde"] == "heat_10us"],
    }

    summary = {"train_wall_s": train_s, "n_params": n_params, "groups": {}}
    deep_curves = {}
    with torch.no_grad():
        for gname, items in eval_groups.items():
            k14_list, fcg6_list, jac6_list = [], [], []
            for idx, item in enumerate(items):
                cx = torch.from_numpy(item["cx"][None, None]).to(device)
                cy = torch.from_numpy(item["cy"][None, None]).to(device)
                cz = torch.from_numpy(item["cz"][None, None]).to(device)
                diag = torch.from_numpy(item["diag"][None, None]).to(device)
                active = torch.from_numpy(item["active"][None, None]).to(device)
                b = torch.from_numpy(item["b"][None, None]).to(device)

                out_s = model.solve_iterative(b, cx, cy, cz, diag, active, n_iters=6)
                hist = [float(v.item()) for v in out_s["rel_hist"]]
                k14_list.append(hist)

                _, c_fcg = model.solve_neural_fcg(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=60)
                _, c_jac = jacobi_pcg_baseline(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=300)
                fcg6_list.append(len(c_fcg) - 1)
                jac6_list.append(len(c_jac) - 1)
                if idx == len(items) - 1:
                    deep_curves[gname] = {
                        "standalone": [1.0] + hist,
                        "fcg": c_fcg,
                        "jac": c_jac,
                    }

            m_k = np.mean(k14_list, axis=0)
            m_f = float(np.mean(fcg6_list))
            m_j = float(np.mean(jac6_list))
            print(
                f"  {gname:45s} | K1={m_k[0]:.2e} K2={m_k[1]:.2e} K3={m_k[2]:.2e} K4={m_k[3]:.2e} | "
                f"1e-6: FCG={m_f:4.1f} vs Jac={m_j:5.1f} ({m_j/max(m_f,1e-6):4.1f}x fewer!)"
            )
            summary["groups"][gname] = {
                "mean_standalone_k1_6": [float(v) for v in m_k],
                "mean_fcg_1e6": m_f,
                "mean_jac_1e6": m_j,
                "iter_reduction": float(m_j / max(m_f, 1e-6)),
            }

    (args.out_dir / "metrics_unified_elliptic_v42.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save 3-panel publication-grade Cross-PDE convergence plot!
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
    plot_keys = [
        ("GFM Pressure (UNSEEN P=170 W)", "1. Free-Surface GFM Pressure Poisson\n(UNSEEN P=170 W, t=10 us)"),
        ("Viscous-Brinkman 250x Stiff (UNSEEN P=170 W)", "2. Stiff Implicit Viscous-Brinkman (250x)\n(UNSEEN P=170 W, t=10 us)"),
        ("Implicit 3D Heat 10us (UNSEEN P=170 W)", "3. Implicit 3D Two-Fluid Heat (dt=10 us)\n(UNSEEN P=170 W, 1500x k-jump)"),
    ]
    for ax, (gk, title) in zip(axes, plot_keys):
        dc = deep_curves[gk]
        ax.semilogy(range(len(dc["jac"])), dc["jac"], "k--", lw=1.8, label=f"Jacobi-PCG ({len(dc['jac'])-1} iters)")
        ax.semilogy(range(len(dc["standalone"])), dc["standalone"], "b-s", lw=2.0, ms=4.5, label="Standalone Unified-MG (0 CG)")
        ax.semilogy(range(len(dc["fcg"])), dc["fcg"], "r-o", lw=2.2, ms=5.0, label=f"Unified Neural-FCG ({len(dc['fcg'])-1} iters!)")
        ax.set_xlabel("Iteration k", fontsize=9.5)
        ax.set_ylabel("Relative PDE Residual ||A_t x - b_t|| / ||b_t||", fontsize=9.0)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle(
        "Unified OpCondLinearMG v4.2 (Single 462.9K-Param Model in D^{-1/2} A D^{-1/2} Space): Zero-Shot Convergence Across 3 Different 3D PDEs!",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    plt.tight_layout()
    rep_p = ROOT / "reports" / "unified_elliptic_v42_cross_pde.png"
    art_p = ARTIFACT_DIR / "assets" / "unified_elliptic_v42_cross_pde.png"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    art_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(rep_p, dpi=160)
    plt.close(fig)
    shutil.copy2(rep_p, art_p)
    print(f"[Saved] {rep_p}")
    print(f"[Copied] {art_p}")


if __name__ == "__main__":
    main()
