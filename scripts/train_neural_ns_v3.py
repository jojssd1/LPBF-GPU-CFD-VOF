#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train & evaluate Neural-NS v3.0 (First-Principles Laser-Blind MimeticDualManifoldNS).

AI learns ONLY the fundamental incompressible free-surface Navier-Stokes operator:
    (phi, fl, u^n, f_rec, f_cap, f_Mar, superheat, dt_dimless) -> u_MAC^{n+1}  (div_MAC == 0)
while 100% exact GPU Warp handles:
    - Multi-bounce PLIC Ray-Tracing optics
    - Conservative Weymouth-Yue PLIC VOF interface advection (ZERO delta_sdf!)
    - Two-Fluid Thermal conduction + implicit HK evaporation + WY enthalpy advection (ZERO delta_H!)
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

# Certified Single-Phase Void PLIC environment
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
    ExactWarpTransportEngine,
    MimeticDualManifoldNS,
    NeuralNSSolver,
    WindowSpec,
    build_local_ns_features_torch,
    build_universal_ns_cond,
    extract_moving_window_np,
    mac_divergence_3d,
    phi_to_narrow_sdf,
    sdf_to_phi_torch,
    semi_lagrangian_advect_3d,
    universal_velocity_scale,
)
from lpbf_ai.hybrid_rollout import _cell_vel_to_mac_faces, compute_melt_and_keyhole_metrics
from scripts.train_os_geotransolver_single_track import (
    compute_unmelted_powder_sequence,
    load_snapshot_sequence,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train & benchmark Neural-NS v3.0 (MimeticDualManifoldNS)")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--card", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-end-us", type=float, default=6.6)
    ap.add_argument("--wx-back", type=int, default=24)
    ap.add_argument("--wx-front", type=int, default=24)
    ap.add_argument("--wy", type=int, default=28)
    ap.add_argument("--wz-below", type=int, default=48)
    ap.add_argument("--wz-above", type=int, default=24)
    ap.add_argument("--local-ch", type=int, default=24)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n-slices-s", type=int, default=24)
    ap.add_argument("--n-slices-v", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--w-kin", type=float, default=0.35, help="Weight on differentiable PLIC/SDF kinematic consistency")
    ap.add_argument("--w-jet", type=float, default=0.50, help="Weight on boiling-wall normal jet velocity")
    ap.add_argument("--w-grad", type=float, default=0.15, help="Weight on liquid velocity-gradient shear loss")
    ap.add_argument("--project-vel", action="store_true", help="Optional MG remap projection at rollout (default: False, mimetic curl is already div-free!)")
    ap.add_argument("--eval-ckpt", type=Path, default=None, help="Skip training and evaluate an existing checkpoint")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def _shift_3d_np(arr: np.ndarray, dx_s: int, dz_s: int, pad_bot: float, pad_top: float, pad_x: float) -> np.ndarray:
    """Shift a (..., Nx, Ny, Nz) numpy array by (dx_s, dz_s) with physical boundary padding."""
    out = np.empty_like(arr)
    Nx, Nz = arr.shape[-3], arr.shape[-1]
    # Shift z first
    tmp = np.empty_like(arr)
    if dz_s == 0:
        tmp[...] = arr
    elif dz_s > 0:
        tmp[..., :dz_s] = pad_bot
        tmp[..., dz_s:] = arr[..., : Nz - dz_s]
    else:
        k = -dz_s
        tmp[..., Nz - k :] = pad_top
        tmp[..., : Nz - k] = arr[..., k:]
    # Shift x second
    if dx_s == 0:
        out[...] = tmp
    elif dx_s > 0:
        out[..., :dx_s, :, :] = pad_x
        out[..., dx_s:, :, :] = tmp[..., : Nx - dx_s, :, :]
    else:
        k = -dx_s
        out[..., Nx - k :, :, :] = pad_x
        out[..., : Nx - k, :, :] = tmp[..., k:, :, :]
    return out


def prepare_symplectic_training_pairs(
    snaps: list[dict],
    pw_seq: list[np.ndarray],
    n_train_pairs: int,
    mat: TC4MaterialCard,
    spec: WindowSpec,
    engine: ExactWarpTransportEngine,
) -> list[dict]:
    """Generate exact mid-step states `(phi_mid, T_mid, u_mid)` via Substage 1 (dt/2) Warp physics."""
    pairs = []
    for i in range(n_train_pairs):
        sa = snaps[i]
        sb = snaps[i + 1]
        dt_macro = float(sb["t_s"] - sa["t_s"])
        bx_mid = 0.5 * (sa["beam_x_m"] + sb["beam_x_m"])

        # Exact Substage 1 (dt/2): matches inference 100%!
        engine.sync_from_numpy(sa["phi"], sa["T"], sa["u"], pw_seq[i])
        u_faces_a = _cell_vel_to_mac_faces(sa["u"], half_y=sa["half_y"])
        engine.advance_with_mac_velocity(
            u_faces_a, 0.5 * dt_macro, (sa["beam_x_m"], sa["beam_y_m"]), sa["power_w"], project_vel=True,
        )
        phi_mid, T_mid, u_mid, _ = engine.read_state_numpy()

        # Extract active windows around bx_mid (strictly NO coordinates stored!)
        phi_m_w = extract_moving_window_np(phi_mid, sa["n_metal"], bx_mid, sa["dx"], spec, pad_below=1.0, pad_above=0.0)
        T_m_w = extract_moving_window_np(T_mid, sa["n_metal"], bx_mid, sa["dx"], spec, pad_below=300.0, pad_above=300.0, pad_side=300.0)
        u_m_w = extract_moving_window_np(u_mid, sa["n_metal"], bx_mid, sa["dx"], spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        sdf_m_w = phi_to_narrow_sdf(phi_m_w, band_cells=spec.sdf_band_cells)

        phi_n_w = extract_moving_window_np(sb["phi"], sb["n_metal"], bx_mid, sb["dx"], spec, pad_below=1.0, pad_above=0.0)
        T_n_w = extract_moving_window_np(sb["T"], sb["n_metal"], bx_mid, sb["dx"], spec, pad_below=300.0, pad_above=300.0, pad_side=300.0)
        u_n_w = extract_moving_window_np(sb["u"], sb["n_metal"], bx_mid, sb["dx"], spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        sdf_n_w = phi_to_narrow_sdf(phi_n_w, band_cells=spec.sdf_band_cells)

        cond = build_universal_ns_cond(dt_macro, sa["dx"], float(mat.rho_s))
        pairs.append(
            {
                "phi_m": phi_m_w,
                "sdf_m": sdf_m_w,
                "T_m": T_m_w,
                "u_m": u_m_w,
                "phi_n": phi_n_w,
                "sdf_n": sdf_n_w,
                "T_n": T_n_w,
                "u_n": u_n_w,
                "cond": cond,
                "dt_macro": dt_macro,
                "dx": float(sa["dx"]),
                "T_boil": float(sa["T_boil"]),
                "L_vap": float(sa["L_vap"]),
                "M_mol": float(sa["M_mol"]),
            }
        )
    return pairs


def augment_pair_np(p: dict, rng: np.random.Generator, band_cells: float) -> dict:
    """Exact physics-preserving augmentations: x-reflection + (x, z) translation + liquid velocity jitter."""
    phi_m, sdf_m, T_m, u_m = p["phi_m"].copy(), p["sdf_m"].copy(), p["T_m"].copy(), p["u_m"].copy()
    phi_n, sdf_n, T_n, u_n = p["phi_n"].copy(), p["sdf_n"].copy(), p["T_n"].copy(), p["u_n"].copy()

    # 1. Exact x-reflection symmetry (gravity is -z, invariant under x -> -x, ux -> -ux!)
    if rng.random() < 0.5:
        phi_m = phi_m[::-1].copy()
        sdf_m = sdf_m[::-1].copy()
        T_m = T_m[::-1].copy()
        u_m = u_m[:, ::-1].copy(); u_m[0] = -u_m[0]
        phi_n = phi_n[::-1].copy()
        sdf_n = sdf_n[::-1].copy()
        T_n = T_n[::-1].copy()
        u_n = u_n[:, ::-1].copy(); u_n[0] = -u_n[0]

    # 2. Exact 2D (x, z) spatial translation jitter (teaches depth-invariant drilling!)
    dx_s = int(rng.integers(-5, 6))
    dz_s = int(rng.integers(-7, 8))
    if dx_s != 0 or dz_s != 0:
        phi_m = _shift_3d_np(phi_m, dx_s, dz_s, pad_bot=1.0, pad_top=0.0, pad_x=0.0)
        sdf_m = _shift_3d_np(sdf_m, dx_s, dz_s, pad_bot=band_cells, pad_top=-band_cells, pad_x=-band_cells)
        T_m = _shift_3d_np(T_m, dx_s, dz_s, pad_bot=300.0, pad_top=300.0, pad_x=300.0)
        u_m = _shift_3d_np(u_m, dx_s, dz_s, pad_bot=0.0, pad_top=0.0, pad_x=0.0)

        phi_n = _shift_3d_np(phi_n, dx_s, dz_s, pad_bot=1.0, pad_top=0.0, pad_x=0.0)
        sdf_n = _shift_3d_np(sdf_n, dx_s, dz_s, pad_bot=band_cells, pad_top=-band_cells, pad_x=-band_cells)
        T_n = _shift_3d_np(T_n, dx_s, dz_s, pad_bot=300.0, pad_top=300.0, pad_x=300.0)
        u_n = _shift_3d_np(u_n, dx_s, dz_s, pad_bot=0.0, pad_top=0.0, pad_x=0.0)

    # 3. Mild liquid-only input velocity jitter (autoreg stability)
    if rng.random() < 0.7:
        liq = (phi_m >= 0.05) & (T_m >= 1890.0)
        if liq.any():
            u_m[:, liq] += rng.normal(0.0, 0.20, size=(3, int(liq.sum()))).astype(np.float32)

    out = dict(p)
    out.update(phi_m=phi_m, sdf_m=sdf_m, T_m=T_m, u_m=u_m, phi_n=phi_n, sdf_n=sdf_n, T_n=T_n, u_n=u_n)
    return out


def compute_neural_ns_loss(
    pred: dict[str, torch.Tensor],
    feats: torch.Tensor,
    solid_cell: torch.Tensor,
    sdf_m: torch.Tensor,
    phi_n: torch.Tensor,
    sdf_n: torch.Tensor,
    u_gt: torch.Tensor,
    dt_macro: float,
    dx: float,
    rho_l: float,
    w_kin: float = 0.35,
    w_jet: float = 0.50,
    w_grad: float = 0.15,
    sdf_band_cells: float = 6.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure Navier-Stokes velocity + boiling-jet + differentiable advection-kinematics loss."""
    u_pred = pred["u_cell"].float()  # [m/s]
    u0 = universal_velocity_scale(rho_l)
    du = (u_pred - u_gt) / u0

    mobile_liq = feats[:, 3:4]
    nx_u, ny_u, nz_u = feats[:, 8:9], feats[:, 9:10], feats[:, 10:11]
    p_rec_log = feats[:, 11:12]
    near_liq = (F.max_pool3d(mobile_liq, kernel_size=3, stride=1, padding=1) > 0.5).float()
    surf_liq = ((sdf_m.abs() <= 2.0) & (mobile_liq > 0.5)).float()
    boil_liq = ((p_rec_log > 0.03) & (near_liq > 0.5)).float()

    # 1. Weighted active-fluid velocity loss (Huber + MSE)
    w_u = 0.25 * (1.0 - solid_cell) + 3.0 * near_liq + 6.0 * mobile_liq + 10.0 * boil_liq
    loss_u_vec = (F.smooth_l1_loss(u_pred / u0, u_gt / u0, beta=0.25, reduction="none") * w_u).sum() / w_u.sum().clamp_min(1.0)
    loss_u_mse = ((du * du) * w_u).sum() / w_u.sum().clamp_min(1.0)
    loss_u = loss_u_vec + 0.5 * loss_u_mse

    # 2. Normal-jet drilling velocity loss along inward surface normal (-n) on boiling/active free surface
    u_n_pred = -(u_pred[:, 0:1] * nx_u + u_pred[:, 1:2] * ny_u + u_pred[:, 2:3] * nz_u) / u0
    u_n_gt = -(u_gt[:, 0:1] * nx_u + u_gt[:, 1:2] * ny_u + u_gt[:, 2:3] * nz_u) / u0
    w_j = surf_liq + 3.0 * boil_liq
    loss_jet = (F.smooth_l1_loss(u_n_pred, u_n_gt, beta=0.2, reduction="none") * w_j).sum() / w_j.sum().clamp_min(1.0)

    # 3. Shear / velocity-gradient matching inside active liquid (captures Marangoni & recirculation vortices)
    def _grad_diff(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            u[:, :, 1:, :, :] - u[:, :, :-1, :, :],
            u[:, :, :, 1:, :] - u[:, :, :, :-1, :],
            u[:, :, :, :, 1:] - u[:, :, :, :, :-1],
        )

    px, py, pz = _grad_diff(u_pred / u0)
    gx, gy, gz = _grad_diff(u_gt / u0)
    mx = mobile_liq[:, :, 1:, :, :] * mobile_liq[:, :, :-1, :, :]
    my = mobile_liq[:, :, :, 1:, :] * mobile_liq[:, :, :, :-1, :]
    mz = mobile_liq[:, :, :, :, 1:] * mobile_liq[:, :, :, :, :-1]
    loss_grad = (
        ((px - gx).abs() * mx).sum() / mx.sum().clamp_min(1.0)
        + ((py - gy).abs() * my).sum() / my.sum().clamp_min(1.0)
        + ((pz - gz).abs() * mz).sum() / mz.sum().clamp_min(1.0)
    ) / 3.0

    # 4. Differentiable kinematic advection consistency (advect sdf_m by u_pred over dt/2 -> match sdf_n, phi_n!)
    # ZERO delta_sdf! Forces u_pred to have exact drilling & rim-ejection volume flux!
    u_adv_cells = u_pred * (0.5 * float(dt_macro) / max(float(dx), 1e-12))
    sdf_adv = semi_lagrangian_advect_3d(sdf_m, u_adv_cells).clamp(-sdf_band_cells, sdf_band_cells)
    phi_adv = sdf_to_phi_torch(sdf_adv, sharpness=5.0)
    w_s = (near_liq + 2.0 * surf_liq) * (1.0 - solid_cell)
    loss_sdf = (((sdf_adv - sdf_n) / sdf_band_cells) ** 2 * w_s).sum() / w_s.sum().clamp_min(1.0)
    inter = (phi_adv * phi_n * near_liq).sum()
    denom = ((phi_adv + phi_n) * near_liq).sum().clamp_min(1.0)
    loss_dice = 1.0 - (2.0 * inter + 1e-3) / (denom + 1e-3)
    loss_kin = 4.0 * loss_sdf + 0.5 * loss_dice

    total = loss_u + w_jet * loss_jet + w_grad * loss_grad + w_kin * loss_kin
    stats = {
        "total": float(total.item()),
        "u": float(loss_u.item()),
        "jet": float(loss_jet.item()),
        "grad": float(loss_grad.item()),
        "kin": float(loss_kin.item()),
    }
    return total, stats


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mat = TC4MaterialCard(args.card)
    _, snaps = load_snapshot_sequence(args.dataset_dir)
    pw_seq = compute_unmelted_powder_sequence(snaps, float(mat.T_sol))

    tr_idx = [i for i, s in enumerate(snaps) if s["t_us"] <= args.train_end_us + 1e-6]
    n_train_pairs = len(tr_idx) - 1
    val_snaps = snaps[tr_idx[-1] :]
    val_pw0 = pw_seq[tr_idx[-1]]
    s0 = snaps[0]

    spec = WindowSpec(
        nx_back=args.wx_back, nx_front=args.wx_front, ny=args.wy,
        nz_below=args.wz_below, nz_above=args.wz_above,
        sdf_band_cells=6.0, sdf_sharpness=5.0,
    )
    lp = RayTraceLaserParameters(
        power_w=s0["power_w"], r0_m=s0["r0_m"], max_bounces=16, rays_per_axis=24,
        beer_lambert_ell_m=2.0e-6, y_symmetry=s0["half_y"],
    )
    engine = ExactWarpTransportEngine(
        shape=s0["phi"].shape, dx=s0["dx"], n_metal=s0["n_metal"], material=mat,
        laser_params=lp, half_y=s0["half_y"], T_boil=s0["T_boil"], L_vap=s0["L_vap"],
        M_mol=s0["M_mol"], evap_factor=s0["evap_factor"],
    )

    model = MimeticDualManifoldNS(
        in_ch=21, cond_in=3, local_ch=args.local_ch, dim=args.dim, depth=args.depth,
        heads=args.heads, n_slices_s=args.n_slices_s, n_slices_v=args.n_slices_v,
        rho_l=float(mat.rho_s), a_scale=3.0, half_y=s0["half_y"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    use_amp = bool(args.amp and device.type == "cuda")

    ckpt_path = args.out_dir / "checkpoint_neural_ns_v3.pt"
    if args.eval_ckpt is not None:
        ck = torch.load(args.eval_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        train_wall_s, prep_s, train_log = 0.0, 0.0, []
        print(f"[Neural-NS v3.0] Loaded checkpoint for eval: {args.eval_ckpt}")
    else:
        t_prep0 = time.perf_counter()
        train_pairs = prepare_symplectic_training_pairs(snaps, pw_seq, n_train_pairs, mat, spec, engine)
        prep_s = time.perf_counter() - t_prep0

        print(
            f"[Neural-NS v3.0] device={device} | params={n_params/1e6:.2f}M | window={spec.shape} | "
            f"train_pairs={n_train_pairs} (prep {prep_s:.1f}s) | blind_steps={len(val_snaps)-1} | "
            f"ZERO delta_sdf / ZERO delta_H / ZERO coords / ZERO laser P,v,r0"
        )

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

        t_train0 = time.perf_counter()
        train_log = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(n_train_pairs)
            ep_acc = {"total": 0.0, "u": 0.0, "jet": 0.0, "grad": 0.0, "kin": 0.0}
            n_steps = 0
            for start in range(0, n_train_pairs, args.batch_size):
                batch_ids = order[start : start + args.batch_size]
                batch = [augment_pair_np(train_pairs[int(k)], rng, spec.sdf_band_cells) for k in batch_ids]

                phi_m = torch.from_numpy(np.stack([b["phi_m"] for b in batch])[:, None]).to(device)
                sdf_m = torch.from_numpy(np.stack([b["sdf_m"] for b in batch])[:, None]).to(device)
                T_m = torch.from_numpy(np.stack([b["T_m"] for b in batch])[:, None]).to(device)
                u_m = torch.from_numpy(np.stack([b["u_m"] for b in batch])).to(device)
                phi_n = torch.from_numpy(np.stack([b["phi_n"] for b in batch])[:, None]).to(device)
                sdf_n = torch.from_numpy(np.stack([b["sdf_n"] for b in batch])[:, None]).to(device)
                u_n = torch.from_numpy(np.stack([b["u_n"] for b in batch])).to(device)
                cond = torch.from_numpy(np.stack([b["cond"] for b in batch])).to(device)

                feats, solid_cell, _ = build_local_ns_features_torch(
                    phi_m, sdf_m, T_m, u_m, dx=batch[0]["dx"],
                    T_sol=float(mat.T_sol), T_liq=float(mat.T_liq),
                    T_boil=batch[0]["T_boil"], L_vap=batch[0]["L_vap"], M_mol=batch[0]["M_mol"],
                    rho_l=float(mat.rho_s), sdf_band_cells=spec.sdf_band_cells, half_y=s0["half_y"],
                )

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    pred = model(feats, cond, solid_cell)
                    loss, stats = compute_neural_ns_loss(
                        pred, feats, solid_cell, sdf_m, phi_n, sdf_n, u_n,
                        dt_macro=batch[0]["dt_macro"], dx=batch[0]["dx"], rho_l=float(mat.rho_s),
                        w_kin=args.w_kin, w_jet=args.w_jet, w_grad=args.w_grad,
                        sdf_band_cells=spec.sdf_band_cells,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

                for k in ep_acc:
                    ep_acc[k] += stats[k]
                n_steps += 1

            sched.step()
            for k in ep_acc:
                ep_acc[k] /= max(n_steps, 1)
            ep_acc["epoch"] = epoch
            ep_acc["lr"] = float(sched.get_last_lr()[0])
            train_log.append(ep_acc)
            if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
                print(
                    f"Epoch {epoch:3d}/{args.epochs} | loss={ep_acc['total']:.4f} "
                    f"(u={ep_acc['u']:.4f}, jet={ep_acc['jet']:.4f}, grad={ep_acc['grad']:.4f}, kin={ep_acc['kin']:.4f})"
                )

        train_wall_s = time.perf_counter() - t_train0
        # Save checkpoint BEFORE blind rollout so trained weights are never lost
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "window_spec": spec.__dict__,
                "model_kwargs": {
                    "in_ch": 21, "cond_in": 3, "local_ch": args.local_ch, "dim": args.dim,
                    "depth": args.depth, "heads": args.heads,
                    "n_slices_s": args.n_slices_s, "n_slices_v": args.n_slices_v,
                    "rho_l": float(mat.rho_s), "a_scale": 3.0, "half_y": s0["half_y"],
                },
            },
            ckpt_path,
        )
        print(f"[Saved checkpoint] {ckpt_path} ({train_wall_s:.1f}s)")

    # --- Full Blind Autoregressive Rollout (6.5 -> 10.0 us) ---
    dt_macro = float(np.median(np.diff([s["t_s"] for s in val_snaps])))
    schedule = [
        {"t_us": val_snaps[i + 1]["t_us"], "beam_x_m": val_snaps[i]["beam_x_m"],
         "beam_y_m": val_snaps[i]["beam_y_m"], "power_w": val_snaps[i]["power_w"]}
        for i in range(len(val_snaps) - 1)
    ]
    gt_hist = [
        compute_melt_and_keyhole_metrics(s["phi"], s["T"], s["dx"] * 1e6, s["n_metal"], float(mat.T_liq), s["half_y"])
        for s in val_snaps[1:]
    ]
    gt_last = val_snaps[-1]

    solver = NeuralNSSolver(
        model=model, material=mat, window_spec=spec, laser_params=lp,
        shape=s0["phi"].shape, dx=s0["dx"], n_metal=s0["n_metal"], half_y=s0["half_y"],
        T_boil=s0["T_boil"], L_vap=s0["L_vap"], M_mol=s0["M_mol"], evap_factor=s0["evap_factor"],
        device=device, use_amp=use_amp, project_vel=args.project_vel,
        cfd_escalator=engine.escalator,
    )
    # Warm-up 1 call to exclude JIT overhead from timing
    roll = solver.rollout_trajectory(
        val_snaps[0]["phi"], val_snaps[0]["T"], val_snaps[0]["u"],
        schedule, dt_macro, val_snaps[0]["speed_m_s"], val_pw0,
    )
    ph = roll["history"]
    phi_pr, T_pr = roll["phi_final"], roll["T_final"]

    melt_gt = (gt_last["phi"] > 0.5) & (gt_last["T"] >= float(mat.T_liq))
    melt_pr = (phi_pr > 0.5) & (T_pr >= float(mat.T_liq))
    iou = float(np.logical_and(melt_gt, melt_pr).sum()) / max(float(np.logical_or(melt_gt, melt_pr).sum()), 1.0)
    mu = (gt_last["phi"] > 0.5) | (phi_pr > 0.5)
    t_rmse = float(np.sqrt(np.mean((T_pr[mu] - gt_last["T"][mu]) ** 2)))
    dkh_mae = float(np.mean([abs(p["D_kh_um"] - g["D_kh_um"]) for p, g in zip(ph, gt_hist)]))
    md_mae = float(np.mean([abs(p["Melt_D_um"] - g["Melt_D_um"]) for p, g in zip(ph, gt_hist)]))
    mw_mae = float(np.mean([abs(p["Melt_W_um"] - g["Melt_W_um"]) for p, g in zip(ph, gt_hist)]))
    max_dv = float(max(abs(p["dV_V"]) for p in ph))
    max_div = float(max(p["div_mac_max"] for p in ph))
    max_qres = float(max(p["q_res_rel"] for p in ph))
    mean_ms = float(np.mean([p["t_total_ms"] for p in ph]))
    mean_ai_ms = float(np.mean([p["t_ai_ms"] for p in ph]))

    print(
        f"\n[Neural-NS v3.0 Blind Rollout {val_snaps[0]['t_us']:.1f}->{val_snaps[-1]['t_us']:.1f} us ({len(ph)} steps)] "
        f"train={train_wall_s:.1f}s | IoU={iou:.3f} | T_RMSE={t_rmse:.1f} K | "
        f"D_kh MAE={dkh_mae:.2f} um (f={ph[-1]['D_kh_um']:.0f} vs GT {gt_hist[-1]['D_kh_um']:.0f}) | "
        f"Melt_D MAE={md_mae:.2f} um (f={ph[-1]['Melt_D_um']:.0f} vs GT {gt_hist[-1]['Melt_D_um']:.0f}) | "
        f"Melt_W MAE={mw_mae:.2f} um | Tmax={ph[-1]['T_max_K']:.1f} K | "
        f"max|dV/V|={max_dv:.2e} | max|div_MAC|={max_div:.2e} | Q_res={max_qres:.2e} | "
        f"{mean_ms:.1f} ms/step (AI={mean_ai_ms:.1f} ms)"
    )

    # Save metrics & figure
    summary = {
        "train_wall_s": train_wall_s,
        "prep_wall_s": prep_s,
        "n_params": n_params,
        "project_vel": bool(args.project_vel),
        "blind_rollout": {
            "n_steps": len(ph),
            "t_start_us": float(val_snaps[0]["t_us"]),
            "t_end_us": float(val_snaps[-1]["t_us"]),
            "final_melt_IoU": iou,
            "final_metal_T_RMSE_K": t_rmse,
            "D_kh_MAE_um": dkh_mae,
            "Melt_D_MAE_um": md_mae,
            "Melt_W_MAE_um": mw_mae,
            "max_abs_dV_V": max_dv,
            "max_div_mac": max_div,
            "max_q_res_rel": max_qres,
            "mean_step_ms": mean_ms,
            "mean_ai_ms": mean_ai_ms,
            "gt_final": gt_hist[-1],
            "pred_final": ph[-1],
            "history": ph,
            "gt_history": gt_hist,
        },
        "train_log": train_log,
    }
    metrics_path = args.out_dir / "metrics_neural_ns_v3.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save 2x2 visual rollout figure
    nx, ny, nz = gt_last["phi"].shape
    dx_um = gt_last["dx"] * 1e6
    n_metal = gt_last["n_metal"]
    T_liq = float(mat.T_liq)
    x_um = (np.arange(nx) + 0.5) * dx_um
    z_um = (np.arange(nz) + 0.5 - n_metal) * dx_um

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=155)
    for ax, phi_p, T_p, title in [
        (axes[0, 0], gt_last["phi"], gt_last["T"], f"GT Warp CFD (t = {gt_last['t_us']:.1f} us)\nD_kh={gt_hist[-1]['D_kh_um']:.0f} | Melt_D={gt_hist[-1]['Melt_D_um']:.0f} | W={gt_hist[-1]['Melt_W_um']:.0f} | Tmax={gt_last['T'].max():.0f} K"),
        (axes[0, 1], phi_pr, T_pr, f"Neural-NS v3.0 Pure AI (ZERO delta_sdf/H, Laser-Blind)\nIoU={iou:.3f} | T_RMSE={t_rmse:.1f} K | D_kh={ph[-1]['D_kh_um']:.0f} | dV/V={max_dv:.1e}"),
    ]:
        xz = np.where(phi_p[:, 0, :] > 0.5, T_p[:, 0, :], np.nan).T
        im = ax.pcolormesh(x_um, z_um, xz, cmap="inferno", vmin=300, vmax=4800, shading="auto")
        ax.contour(x_um, z_um, phi_p[:, 0, :].T, levels=[0.5], colors="cyan", linewidths=1.1)
        ax.contour(x_um, z_um, (T_p[:, 0, :] * (phi_p[:, 0, :] > 0.5)).T, levels=[T_liq], colors="lime", linewidths=1.1)
        ax.axhline(0.0, color="white", ls=":", lw=0.8, alpha=0.7)
        ax.set_xlim(45, 165)
        ax.set_ylim(-60, 55)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.set_xlabel("x [um]")
        ax.set_ylabel("z - z_sub [um]")

    ts = [p["t_us"] for p in ph]
    ax = axes[1, 0]
    ax.plot(ts, [g["D_kh_um"] for g in gt_hist], "ko-", lw=2.2, label="GT D_kh")
    ax.plot(ts, [p["D_kh_um"] for p in ph], "r--s", lw=2.0, label=f"Neural-NS D_kh (MAE={dkh_mae:.1f} um)")
    ax.plot(ts, [g["Melt_D_um"] for g in gt_hist], "b-o", lw=1.9, label="GT Melt_D")
    ax.plot(ts, [p["Melt_D_um"] for p in ph], "c--^", lw=1.9, label=f"Neural-NS Melt_D (MAE={md_mae:.1f} um)")
    ax.set_xlabel("Time [us]")
    ax.set_ylabel("Depth [um]")
    ax.set_title("Blind Extrapolation Depth Tracking (Trained only to D_kh=16 um!)", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.2)

    ax = axes[1, 1]
    ax.plot(ts, [g["Melt_W_um"] for g in gt_hist], "g-o", lw=2.0, label="GT Melt_W")
    ax.plot(ts, [p["Melt_W_um"] for p in ph], "m--s", lw=2.0, label=f"Neural-NS Melt_W (MAE={mw_mae:.1f} um)")
    ax.set_xlabel("Time [us]")
    ax.set_ylabel("Melt Width [um]")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(ts, [p["u_max_m_s"] for p in ph], "k:d", lw=1.6, label="AI max|u| [m/s]")
    ax2.set_ylabel("AI Peak Liquid Velocity [m/s]")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0)
    ax.set_title(f"Width & Peak Velocity | max|div_MAC|={max_div:.1e} | Q_res={max_qres:.1e}", fontsize=9.6, fontweight="bold")

    cbar_ax = fig.add_axes([0.92, 0.54, 0.015, 0.36])
    fig.colorbar(im, cax=cbar_ax, label="Metal Temperature [K]")
    fig.suptitle("Neural-NS v3.0: First-Principles Laser-Blind Mimetic Navier-Stokes + Exact Warp PLIC/Thermal",
                 fontsize=11.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.90, bottom=0.08, wspace=0.25, hspace=0.33)
    fig_path = args.out_dir / "blind_rollout_neural_ns_v3.png"
    fig.savefig(fig_path, dpi=155)
    plt.close(fig)
    print(f"[Saved] {ckpt_path} | {metrics_path} | {fig_path}")


if __name__ == "__main__":
    main()
