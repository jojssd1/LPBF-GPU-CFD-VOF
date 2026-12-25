#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train & zero-shot evaluate OpCondLinearMG (Neural-Poisson v4.0) on real LPBF GFM matrices.

Trains ONLY on P=110 W (shallow bowls) + P=250 W (deep chimneys) real GFM Poisson operators
combined with infinite self-supervised random-frequency PDE residual pairs (b = A p_syn),
holding out P=170 W (ALL 21 frames) 100% UNSEEN for zero-shot verification!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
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

from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.raytrace_laser import RayTraceLaserParameters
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


def extract_window_operator(
    cx_full: np.ndarray,
    cy_full: np.ndarray,
    cz_full: np.ndarray,
    diag_full: np.ndarray,
    b_full: np.ndarray,
    p_full: np.ndarray,
    active_full: np.ndarray,
    n_metal: int,
    beam_x_m: float,
    dx: float,
    spec: WindowSpec,
) -> dict[str, np.ndarray]:
    """Crop the active melt-pool window `(Wx, Wy, Wz)` out of the full 3D GFM operator."""
    nx, ny, nz = diag_full.shape
    wx, wy, wz = spec.shape
    x0, y0, z0 = window_bounds((nx, ny, nz), n_metal, beam_x_m, dx, spec)
    x0 = max(0, min(x0, nx - wx))
    y0 = max(0, min(y0, ny - wy))
    z0 = max(0, min(z0, nz - wz))
    x1, y1, z1 = x0 + wx, y0 + wy, z0 + wz

    cx = cx_full[x0 : x1 - 1, y0:y1, z0:z1].astype(np.float32)
    cy = cy_full[x0:x1, y0 : y1 - 1, z0:z1].astype(np.float32)
    cz = cz_full[x0:x1, y0:y1, z0 : z1 - 1].astype(np.float32)
    diag = diag_full[x0:x1, y0:y1, z0:z1].astype(np.float32)
    b = b_full[x0:x1, y0:y1, z0:z1].astype(np.float32)
    p = p_full[x0:x1, y0:y1, z0:z1].astype(np.float32)
    active = active_full[x0:x1, y0:y1, z0:z1].astype(np.float32)

    # Normalize matrix scale by max active diagonal (operator becomes dimensionless O(1)!)
    d_scale = float(diag[active > 0.5].max()) if (active > 0.5).any() else 1.0
    cx = cx / d_scale
    cy = cy / d_scale
    cz = cz / d_scale
    diag = np.where(active > 0.5, diag / d_scale, 1.0).astype(np.float32)
    b = (b / d_scale) * active
    p = p * active
    # Also normalize RHS & p by exact b L2 norm for clean numerical conditioning (exact scale invariance!)
    b_scale = float(np.linalg.norm(b)) + 1e-12
    return {
        "cx": cx,
        "cy": cy,
        "cz": cz,
        "diag": diag,
        "active": active,
        "b": (b / b_scale).astype(np.float32),
        "p_exact": (p / b_scale).astype(np.float32),
        "d_scale": d_scale,
        "b_scale": b_scale,
    }


def harvest_gfm_operators(
    snap_dir: Path,
    mat: TC4MaterialCard,
    spec: WindowSpec,
    dt_step: float = 100.0e-9,
    min_active_cells: int = 30,
) -> list[dict]:
    """Assemble real GFM SPD Poisson operators directly from certified GPUResidentState."""
    _, snaps = load_snapshot_sequence(snap_dir)
    pw_seq = compute_unmelted_powder_sequence(snaps, float(mat.T_sol))
    s0 = snaps[0]
    nx, ny, nz = s0["phi"].shape
    lp = RayTraceLaserParameters(
        power_w=s0["power_w"], r0_m=s0["r0_m"], max_bounces=16, rays_per_axis=24,
        beer_lambert_ell_m=2.0e-6, y_symmetry=s0["half_y"],
    )
    esc = WarpCFDEscalator(
        shape=(nx, ny, nz), dx=s0["dx"], n_metal=s0["n_metal"], material=mat,
        laser_params=lp, half_y=s0["half_y"], T_boil=s0["T_boil"], L_vap=s0["L_vap"],
        M_mol=s0["M_mol"], evap_factor=s0["evap_factor"],
    )

    samples = []
    max_parity_err = 0.0
    captured = {}

    for i, s in enumerate(snaps):
        if s["t_us"] < 1.2:
            continue
        st = esc._sync_state(s["phi"], s["T"], s["u"], pw_seq[i])
        # Capture the EXACT physical GFM Poisson system (recoil + capillary + div(u*))
        # right before post-advection `_project_remap` overwrites `st.proj.{b, outer_diag}`!
        orig_remap = st._project_remap
        captured.clear()

        def _capture_before_remap(dt_r, layers_r, fl_thr_r=0.05):
            captured["cx"] = st.proj.outer_cx.numpy()[: (nx - 1) * ny * nz].reshape(nx - 1, ny, nz).copy()
            captured["cy"] = st.proj.outer_cy.numpy()[: nx * (ny - 1) * nz].reshape(nx, ny - 1, nz).copy()
            captured["cz"] = st.proj.outer_cz.numpy()[: nx * ny * (nz - 1)].reshape(nx, ny, nz - 1).copy()
            captured["diag"] = st.proj.outer_diag.numpy().reshape(nx, ny, nz).copy()
            captured["b"] = st.proj.b.numpy().reshape(nx, ny, nz).copy()
            captured["p"] = st.proj.x.numpy().reshape(nx, ny, nz).copy()
            return orig_remap(dt_r, layers_r, fl_thr_r)

        st._project_remap = _capture_before_remap
        try:
            st.step(dt=dt_step, laser_params=lp, beam_xy=(float(s["beam_x_m"]), float(s["beam_y_m"])), need_full_diag=False)
        finally:
            st._project_remap = orig_remap

        if captured:
            cx, cy, cz = captured["cx"], captured["cy"], captured["cz"]
            diag, b, p = captured["diag"], captured["b"], captured["p"]
        else:
            cx = st.proj.outer_cx.numpy()[: (nx - 1) * ny * nz].reshape(nx - 1, ny, nz)
            cy = st.proj.outer_cy.numpy()[: nx * (ny - 1) * nz].reshape(nx, ny - 1, nz)
            cz = st.proj.outer_cz.numpy()[: nx * ny * (nz - 1)].reshape(nx, ny, nz - 1)
            diag = st.proj.outer_diag.numpy().reshape(nx, ny, nz)
            b = st.proj.b.numpy().reshape(nx, ny, nz)
            p = st.proj.x.numpy().reshape(nx, ny, nz)

        # Active liquid rows: rows with non-zero coupling OR non-zero RHS/solution
        sum_off = np.zeros_like(diag)
        sum_off[:-1, :, :] += cx; sum_off[1:, :, :] += cx
        sum_off[:, :-1, :] += cy; sum_off[:, 1:, :] += cy
        sum_off[:, :, :-1] += cz; sum_off[:, :, 1:] += cz
        active = ((sum_off > 0.0) | (np.abs(b) > 0.0) | (np.abs(p) > 0.0)).astype(np.float32)
        n_act = int(active.sum())
        if n_act < min_active_cells or float(np.linalg.norm(b * active)) < 1e-12:
            continue

        item = extract_window_operator(
            cx, cy, cz, diag, b, p, active, s["n_metal"], s["beam_x_m"], s["dx"], spec,
        )
        # Verify exact 7-point parity against Warp's exact solution!
        with torch.no_grad():
            pt = torch.from_numpy(item["p_exact"][None, None])
            bt = torch.from_numpy(item["b"][None, None])
            cxt = torch.from_numpy(item["cx"][None, None])
            cyt = torch.from_numpy(item["cy"][None, None])
            czt = torch.from_numpy(item["cz"][None, None])
            dt_t = torch.from_numpy(item["diag"][None, None])
            at = torch.from_numpy(item["active"][None, None])
            res_rel = float((apply_gfm_poisson_3d(pt, cxt, cyt, czt, dt_t, at) - bt).norm() / bt.norm())
            max_parity_err = max(max_parity_err, res_rel)

        item["t_us"] = float(s["t_us"])
        item["power_w"] = float(s["power_w"])
        item["n_active"] = n_act
        samples.append(item)

    print(
        f"[Harvest] {snap_dir.name}: {len(samples)} real GFM systems (P={s0['power_w']:.0f} W) | "
        f"active cells=[{min(x['n_active'] for x in samples)}..{max(x['n_active'] for x in samples)}] | "
        f"PyTorch vs Warp exact operator parity={max_parity_err:.2e}"
    )
    return samples


def sample_synthetic_rhs(
    cx: torch.Tensor,
    cy: torch.Tensor,
    cz: torch.Tensor,
    diag: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate infinite multi-frequency synthetic exact pairs `(b_syn = A p_syn, p_syn)` on GPU!"""
    B, _, Nx, Ny, Nz = active.shape
    dev = active.device

    # Mixture of smooth global harmonic modes + mid-scale smoothed noise + sharp surface spikes
    p_fine = torch.randn((B, 1, Nx, Ny, Nz), device=dev)
    p_mid = F.interpolate(
        torch.randn((B, 1, max(2, Nx // 4), max(2, Ny // 4), max(2, Nz // 4)), device=dev),
        size=(Nx, Ny, Nz), mode="trilinear", align_corners=False,
    )
    p_low = F.interpolate(
        torch.randn((B, 1, max(2, Nx // 8), max(2, Ny // 8), max(2, Nz // 8)), device=dev),
        size=(Nx, Ny, Nz), mode="trilinear", align_corners=False,
    )
    # Random per-sample frequency mixing weights
    w1 = torch.rand((B, 1, 1, 1, 1), device=dev) * 0.25
    w2 = torch.rand((B, 1, 1, 1, 1), device=dev) * 1.0
    w3 = torch.rand((B, 1, 1, 1, 1), device=dev) * 2.0 + 0.5
    p_syn = (w1 * p_fine + w2 * p_mid + w3 * p_low) * active
    b_syn = apply_gfm_poisson_3d(p_syn, cx, cy, cz, diag, active)
    b_norm = torch.sqrt((b_syn * b_syn).sum(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-24))
    return b_syn / b_norm, p_syn / b_norm


def augment_operator_np(item: dict, rng: np.random.Generator) -> dict:
    """Exact x-flip symmetry of the 7-point SPD GFM operator."""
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
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train OpCondLinearMG (Neural-Poisson v4.0)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "local_optikin_10us" / "models_neural_poisson_v4")
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--k-train", type=int, default=3, help="Unrolled residual iterations during training")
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

    # TRAIN ONLY ON P=110 W + P=250 W; HOLD OUT P=170 W 100% UNSEEN!
    t_h0 = time.perf_counter()
    train_110 = harvest_gfm_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_p110_0p5us", mat, spec)
    train_250 = harvest_gfm_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_p250_0p5us", mat, spec)
    val_170 = harvest_gfm_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_0p5us", mat, spec)
    train_set = train_110 + train_250
    harvest_s = time.perf_counter() - t_h0

    model = OpCondLinearMG(c0=args.c0, c1=args.c1, c2=args.c2, n_smooth=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n[Neural-Poisson v4.0] device={device} | params={n_params/1e3:.1f}K | "
        f"train={len(train_set)} GFM ops (P110+P250) | UNSEEN zero-shot val={len(val_170)} GFM ops (P170!) | "
        f"harvest={harvest_s:.1f}s"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    t0 = time.perf_counter()
    train_log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_set))
        ep_res, ep_err, n_b = 0.0, 0.0, 0
        for st_i in range(0, len(train_set), args.batch_size):
            ids = order[st_i : st_i + args.batch_size]
            batch = [augment_operator_np(train_set[int(k)], rng) for k in ids]

            cx = torch.from_numpy(np.stack([x["cx"] for x in batch])[:, None]).to(device)
            cy = torch.from_numpy(np.stack([x["cy"] for x in batch])[:, None]).to(device)
            cz = torch.from_numpy(np.stack([x["cz"] for x in batch])[:, None]).to(device)
            diag = torch.from_numpy(np.stack([x["diag"] for x in batch])[:, None]).to(device)
            active = torch.from_numpy(np.stack([x["active"] for x in batch])[:, None]).to(device)

            # Mix 50% real LPBF RHS + 50% infinite multi-frequency self-supervised synthetic RHS!
            b_real = torch.from_numpy(np.stack([x["b"] for x in batch])[:, None]).to(device)
            p_real = torch.from_numpy(np.stack([x["p_exact"] for x in batch])[:, None]).to(device)
            b_syn, p_syn = sample_synthetic_rhs(cx, cy, cz, diag, active)

            use_syn = (torch.rand((len(batch), 1, 1, 1, 1), device=device) < 0.5).float()
            b = use_syn * b_syn + (1.0 - use_syn) * b_real
            p_gt = use_syn * p_syn + (1.0 - use_syn) * p_real

            opt.zero_grad(set_to_none=True)
            # Run in FP32 for exact residual accuracy & crisp spectral convergence!
            out = model.solve_iterative(
                b, cx, cy, cz, diag, active,
                n_iters=args.k_train, use_minres_step=True, return_history=True,
            )
            # Weighted multi-step PDE residual loss + exact A-energy solution error!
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
        train_log.append({"epoch": epoch, "rel_res_K": ep_res, "energy_err": ep_err, "omega": model.omega})
        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | rel_res(K={args.k_train})={ep_res:.4e} | A-energy_err={ep_err:.4e} | omega={model.omega:.3f}")

    train_s = time.perf_counter() - t0
    ckpt_path = args.out_dir / "checkpoint_neural_poisson_v4.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": {"c0": args.c0, "c1": args.c1, "c2": args.c2, "n_smooth": 2},
            "window_spec": spec.__dict__,
        },
        ckpt_path,
    )
    print(f"\n[Saved] {ckpt_path} ({train_s:.1f}s)")

    # --- ZERO-SHOT EVALUATION ON ALL UNSEEN P=170 W REAL KEYHOLE GFM MATRICES ---
    model.eval()
    print(f"\n=== ZERO-SHOT EVALUATION ON UNSEEN P=170 W ({len(val_170)} Real GFM Keyhole Operators) ===")
    iter_res_all = []
    fcg_iters_1e4, fcg_iters_1e6, jac_iters_1e4, jac_iters_1e6 = [], [], [], []
    sol_err_k4 = []
    ms_k4 = []

    with torch.no_grad():
        for idx, item in enumerate(val_170):
            cx = torch.from_numpy(item["cx"][None, None]).to(device)
            cy = torch.from_numpy(item["cy"][None, None]).to(device)
            cz = torch.from_numpy(item["cz"][None, None]).to(device)
            diag = torch.from_numpy(item["diag"][None, None]).to(device)
            active = torch.from_numpy(item["active"][None, None]).to(device)
            b = torch.from_numpy(item["b"][None, None]).to(device)
            p_gt = torch.from_numpy(item["p_exact"][None, None]).to(device)

            # Warmup once
            if idx == 0:
                _ = model.solve_iterative(b, cx, cy, cz, diag, active, n_iters=4)
                torch.cuda.synchronize()

            torch.cuda.synchronize()
            ts = time.perf_counter()
            out = model.solve_iterative(b, cx, cy, cz, diag, active, n_iters=8, return_history=True)
            torch.cuda.synchronize()
            ms_k4.append((time.perf_counter() - ts) * 1e3 * (4.0 / 8.0))

            hist = [float(v.item()) for v in out["rel_hist"]]
            iter_res_all.append(hist)
            p4 = out["p_hist"][3]
            err4 = float((p4 - p_gt).norm() / p_gt.norm().clamp_min(1e-12))
            sol_err_k4.append(err4)

            _, c_fcg = model.solve_neural_fcg(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=40)
            _, c_jac = jacobi_pcg_baseline(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=300)

            i4_f = next((k for k, v in enumerate(c_fcg) if v <= 1e-4), len(c_fcg) - 1)
            i6_f = next((k for k, v in enumerate(c_fcg) if v <= 1e-6), len(c_fcg) - 1)
            i4_j = next((k for k, v in enumerate(c_jac) if v <= 1e-4), len(c_jac) - 1)
            i6_j = next((k for k, v in enumerate(c_jac) if v <= 1e-6), len(c_jac) - 1)
            fcg_iters_1e4.append(i4_f); fcg_iters_1e6.append(i6_f)
            jac_iters_1e4.append(i4_j); jac_iters_1e6.append(i6_j)

    mean_res = np.mean(iter_res_all, axis=0)
    print(f"Standalone OpCondLinearMG mean rel_res (k=1..8): {[round(float(x), 5) for x in mean_res]}")
    print(f"Standalone K=4 mean ||p - p_exact||/||p_exact|| : {np.mean(sol_err_k4):.4f} (median {np.median(sol_err_k4):.4f}) | ~{np.mean(ms_k4):.2f} ms/solve")
    print(f"Lossless PCG iters to 1e-4: Neural-FCG={np.mean(fcg_iters_1e4):.1f} vs Jacobi-PCG={np.mean(jac_iters_1e4):.1f} ({np.mean(jac_iters_1e4)/max(np.mean(fcg_iters_1e4),1e-6):.1f}x fewer iters!)")
    print(f"Lossless PCG iters to 1e-6: Neural-FCG={np.mean(fcg_iters_1e6):.1f} vs Jacobi-PCG={np.mean(jac_iters_1e6):.1f} ({np.mean(jac_iters_1e6)/max(np.mean(fcg_iters_1e6),1e-6):.1f}x fewer iters!)")

    # Save summary & convergence plot on the deepest unseen P=170 W frame (t=10.0 us)
    deep = val_170[-1]
    with torch.no_grad():
        cx = torch.from_numpy(deep["cx"][None, None]).to(device)
        cy = torch.from_numpy(deep["cy"][None, None]).to(device)
        cz = torch.from_numpy(deep["cz"][None, None]).to(device)
        diag = torch.from_numpy(deep["diag"][None, None]).to(device)
        active = torch.from_numpy(deep["active"][None, None]).to(device)
        b = torch.from_numpy(deep["b"][None, None]).to(device)
        p_gt = torch.from_numpy(deep["p_exact"][None, None]).to(device)
        out_s = model.solve_iterative(b, cx, cy, cz, diag, active, n_iters=12)
        _, c_fcg_deep = model.solve_neural_fcg(b, cx, cy, cz, diag, active, rtol=1e-7, max_iters=30)
        _, c_jac_deep = jacobi_pcg_baseline(b, cx, cy, cz, diag, active, rtol=1e-7, max_iters=250)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)
    ax = axes[0]
    ax.semilogy(range(len(c_jac_deep)), c_jac_deep, "k--", lw=1.8, label=f"Jacobi-PCG ({len(c_jac_deep)-1} iters)")
    ax.semilogy(range(1, 13), [float(v.item()) for v in out_s["rel_hist"]], "b-s", lw=2.0, ms=4.5, label="Standalone OpCond-NeuralMG")
    ax.semilogy(range(len(c_fcg_deep)), c_fcg_deep, "r-o", lw=2.3, ms=5.5, label=f"Neural-FCG ({len(c_fcg_deep)-1} iters!)")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Exact Relative PDE Residual ||A p - b|| / ||b||")
    ax.set_title(f"ZERO-SHOT Convergence on Unseen P=170 W Deep Keyhole (t={deep['t_us']:.1f} us)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    t_vals = [x["t_us"] for x in val_170]
    ax.plot(t_vals, jac_iters_1e6, "ks--", lw=1.8, label=f"Jacobi-PCG (mean {np.mean(jac_iters_1e6):.1f})")
    ax.plot(t_vals, fcg_iters_1e6, "ro-", lw=2.2, label=f"Neural-FCG (mean {np.mean(fcg_iters_1e6):.1f})")
    ax.set_xlabel("Unseen P=170 W Trajectory Time [us]")
    ax.set_ylabel("Iterations to Exact rtol = 1e-6")
    ax.set_title(f"Lossless Preconditioner Speedup Across Unseen P=170 W ({np.mean(jac_iters_1e6)/max(np.mean(fcg_iters_1e6),1e-6):.1f}x fewer iters)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig_p1 = args.out_dir / "neural_poisson_v4_zeroshot_p170.png"
    fig_p2 = ROOT / "reports" / "neural_poisson_v4_zeroshot_p170.png"
    fig_p3 = Path(r"C:\Users\user\.gemini\antigravity\brain\ccb0baad-60dd-4a36-9f0e-46813ec78e55\assets\neural_poisson_v4_zeroshot_p170.png")
    for fp in (fig_p1, fig_p2, fig_p3):
        fig.savefig(fp, dpi=150)
    plt.close(fig)

    summary = {
        "train_wall_s": train_s,
        "n_params": n_params,
        "n_train_ops": len(train_set),
        "n_val_ops_p170": len(val_170),
        "mean_standalone_rel_res_k1_8": [float(x) for x in mean_res],
        "mean_k4_sol_rel_err": float(np.mean(sol_err_k4)),
        "mean_k4_ms": float(np.mean(ms_k4)),
        "mean_fcg_iters_1e4": float(np.mean(fcg_iters_1e4)),
        "mean_jac_iters_1e4": float(np.mean(jac_iters_1e4)),
        "mean_fcg_iters_1e6": float(np.mean(fcg_iters_1e6)),
        "mean_jac_iters_1e6": float(np.mean(jac_iters_1e6)),
    }
    (args.out_dir / "metrics_neural_poisson_v4.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Saved figure] {fig_p3}")


if __name__ == "__main__":
    main()
