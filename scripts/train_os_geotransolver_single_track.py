#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train & blind-rollout evaluate OS-GeoTransolver (Scheme A) on single-track LPBF snapshots.

Supports:
  - Level-1 Temporal Blind Rollout on a single track:
      Train on snapshots with t <= --train-end-us (e.g. 0 -> 500 us),
      then run pure autoregressive 3-stage hybrid rollout (Stage 1 exact Warp PLIC
      ray tracing + Stage 2 OS-GeoTransolver + Stage 3 far-field conduction) on
      t > --train-end-us (e.g. 500 -> 800 us) and compare against ground-truth CFD!
  - Multi-track Level-2 training by passing multiple --dataset-dir directories.
  - Controlled ablations via --ablation {os_geotransolver, no_optics, unet3d}.
  - Noise-injected 2-step pushforward rollout training for multi-step stability.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.raytrace_laser import RayTraceLaserParameters
from lpbf_ai.features import (
    WindowSpec,
    build_condition_vector_np,
    build_window_features_np,
    extract_moving_window_np,
    material_enthalpy_unclamped,
    phi_to_narrow_sdf,
    sdf_to_phi_torch,
)
from lpbf_ai.transolver3d import OSGeoTransolver3D, UNet3DBaseline
from lpbf_ai.optikin import OptiKinTransolver3D, StrangOptiKinTransolver3D, compute_dilated_cold_mask_np
from lpbf_ai.dual_manifold import DualManifoldTransolver3D
from lpbf_ai.strang_physics import ExactThermalStrangStep
from lpbf_ai.physics_losses import OSGeoTransolverLoss
from lpbf_ai.hybrid_rollout import HybridSingleTrackSolver, compute_melt_and_keyhole_metrics


def load_snapshot_sequence(snap_dir: Path) -> tuple[dict, list[dict]]:
    """Load manifest.json and all snap_XXXXX.npz metadata/arrays from a snapshot folder."""
    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    snaps: list[dict] = []
    for entry in manifest["snapshots"]:
        fpath = snap_dir / entry["file"]
        with np.load(fpath) as z:
            snaps.append({
                "file": entry["file"],
                "step": int(z["step"]),
                "t_s": float(z["t_s"]),
                "t_us": float(z["t_s"]) * 1e6,
                "beam_x_m": float(z["beam_x_m"]),
                "beam_y_m": float(z["beam_y_m"]),
                "power_w": float(z["power_w"]),
                "dx": float(z["dx"]),
                "n_metal": int(z["n_metal"]),
                "half_y": bool(int(z["half_y"])),
                "r0_m": float(z["r0_m"]),
                "speed_m_s": float(z["speed_m_s"]),
                "T_sol": float(z["T_sol"]),
                "T_liq": float(z["T_liq"]),
                "T_boil": float(z["T_boil"]),
                "L_vap": float(z["L_vap"]),
                "M_mol": float(z["M_mol"]),
                "evap_factor": float(z["evap_factor"]),
                "phi": z["phi"].astype(np.float32),
                "T": z["T"].astype(np.float32),
                "u": z["u"].astype(np.float32),
                "q_laser": z["q_laser"].astype(np.float32),
            })
    return manifest, snaps


def compute_unmelted_powder_sequence(snaps: list[dict], T_sol: float) -> list[np.ndarray]:
    """Reconstruct monotonic unmelted-powder mask across snapshots matching GPU resident logic."""
    if not snaps:
        return []
    n_metal = snaps[0]["n_metal"]
    nx, ny, nz = snaps[0]["phi"].shape
    unmelted = np.zeros((nx, ny, nz), dtype=bool)
    if n_metal < nz:
        unmelted[:, :, n_metal:] = (snaps[0]["phi"][:, :, n_metal:] > 0.05) & (snaps[0]["T"][:, :, n_metal:] < T_sol)
    out = [unmelted.copy()]
    for s in snaps[1:]:
        unmelted = unmelted & (s["T"] < T_sol) & (s["phi"] > 0.05)
        out.append(unmelted.copy())
    return out


class SingleTrackWindowDataset(Dataset):
    """Pre-extracts beam-centered active windows for (t -> t+1) and optional (t -> t+1 -> t+2)
    pushforward pairs, with strictly zero global coordinates."""

    def __init__(
        self,
        sequences: list[tuple[list[dict], list[np.ndarray]]],
        material: TC4MaterialCard,
        spec: WindowSpec,
        use_optics: bool = True,
        strang_thermal: ExactThermalStrangStep | None = None,
        T_amb: float = 300.0,
        noise_std_sdf: float = 0.04,
        noise_std_H: float = 0.015,
        augment_noise: bool = True,
    ):
        self.material = material
        self.spec = spec
        self.use_optics = bool(use_optics)
        self.strang_thermal = strang_thermal
        self.T_amb = float(T_amb)
        self.noise_std_sdf = float(noise_std_sdf)
        self.noise_std_H = float(noise_std_H)
        self.augment_noise = bool(augment_noise)

        self.H_amb = float(material_enthalpy_unclamped(material, np.array([T_amb]))[0])
        self.H_liq = float(material_enthalpy_unclamped(material, np.array([material.T_liq]))[0])
        self.H_melt = max(self.H_liq - self.H_amb, 1.0e6)

        self.samples: list[dict] = []
        for snaps, pw_list in sequences:
            for idx in range(len(snaps) - 1):
                s0 = snaps[idx]
                s1 = snaps[idx + 1]
                dt_macro = max(s1["t_s"] - s0["t_s"], 1e-12)
                # Skip t=0 if q_laser was recorded as zero before step 1 (use s1's laser if available)
                q0 = s0["q_laser"]
                if idx == 0 and float(q0.max()) <= 0.0 and float(s1["q_laser"].max()) > 0.0:
                    q0 = s1["q_laser"]
                if not self.use_optics:
                    q0 = np.zeros_like(q0)

                item = self._pack_pair(s0, s1, pw_list[idx], q0, dt_macro)
                # Optional 2-step pushforward second target on the SAME window for clean differentiable pushforward
                if idx + 2 < len(snaps):
                    s2 = snaps[idx + 2]
                    dt2 = max(s2["t_s"] - s1["t_s"], 1e-12)
                    q1 = s1["q_laser"] if self.use_optics else np.zeros_like(s1["q_laser"])
                    item["has_step2"] = True
                    item["t2"] = self._pack_target_on_window(s2, s0["beam_x_m"], s0["n_metal"], s0["dx"], s0["speed_m_s"])
                    item["q1_w"] = extract_moving_window_np(q1, s0["n_metal"], s0["beam_x_m"], s0["dx"], spec)
                    item["cond2"] = build_condition_vector_np(
                        s1["power_w"], s1["speed_m_s"], s1["r0_m"], dt2, s1["dx"],
                        evap_factor=s1["evap_factor"], material=material,
                    )
                    item["dt2"] = dt2
                else:
                    item["has_step2"] = False
                self.samples.append(item)

    def _pack_target_on_window(
        self, s_tgt: dict, ref_beam_x_m: float, n_metal: int, dx: float, speed_m_s: float
    ) -> dict[str, np.ndarray]:
        phi_t = extract_moving_window_np(s_tgt["phi"], n_metal, ref_beam_x_m, dx, self.spec, pad_below=1.0, pad_above=0.0)
        T_t = extract_moving_window_np(s_tgt["T"], n_metal, ref_beam_x_m, dx, self.spec, pad_below=self.T_amb, pad_above=self.T_amb, pad_side=self.T_amb)
        u_t = extract_moving_window_np(s_tgt["u"], n_metal, ref_beam_x_m, dx, self.spec)
        sdf_t = phi_to_narrow_sdf(phi_t, band_cells=self.spec.sdf_band_cells)
        H_t = ((material_enthalpy_unclamped(self.material, T_t.astype(np.float64)) - self.H_amb) / self.H_melt).astype(np.float32)
        fl_t = np.clip((T_t - float(self.material.T_sol)) / max(float(self.material.T_liq) - float(self.material.T_sol), 1.0), 0.0, 1.0).astype(np.float32)
        v_ref = max(abs(float(speed_m_s)), 0.5)
        u_norm_t = np.clip(u_t / v_ref, -40.0, 40.0).astype(np.float32)
        return {
            "sdf_gt": sdf_t[None],
            "phi_gt": phi_t[None],
            "H_norm_gt": H_t[None],
            "fl_gt": fl_t[None],
            "u_norm_gt": u_norm_t,
        }

    def _pack_pair(
        self, s0: dict, s1: dict, pw0: np.ndarray, q0: np.ndarray, dt_macro: float
    ) -> dict:
        bx = s0["beam_x_m"]
        n_metal = s0["n_metal"]
        dx = s0["dx"]
        phi_w = extract_moving_window_np(s0["phi"], n_metal, bx, dx, self.spec, pad_below=1.0, pad_above=0.0)
        T_w = extract_moving_window_np(s0["T"], n_metal, bx, dx, self.spec, pad_below=self.T_amb, pad_above=self.T_amb, pad_side=self.T_amb)
        u_w = extract_moving_window_np(s0["u"], n_metal, bx, dx, self.spec)
        q_w = extract_moving_window_np(q0, n_metal, bx, dx, self.spec)
        pw_w = extract_moving_window_np(pw0.astype(np.float32), n_metal, bx, dx, self.spec)
        sdf_w = phi_to_narrow_sdf(phi_w, band_cells=self.spec.sdf_band_cells)
        q1_w = extract_moving_window_np(s1["q_laser"] if self.use_optics else np.zeros_like(s1["q_laser"]), n_metal, bx, dx, self.spec)

        if self.strang_thermal is not None:
            # Strang Stage A (dT/2): precompute exact GPU thermal half-step
            with torch.no_grad():
                dev_s = next(self.strang_thermal.buffers()).device
                phi_t = torch.from_numpy(phi_w[None, None]).to(dev_s)
                T_t = torch.from_numpy(T_w[None, None]).to(dev_s)
                H_in_t = self.strang_thermal.enthalpy.temp_to_H_norm(T_t)
                q_t = torch.from_numpy(q_w[None, None]).to(dev_s)
                H_half_t, T_half_t, _ = self.strang_thermal(phi_t, H_in_t, q_t, dt_s=0.5 * dt_macro)
                T_in_feat = T_half_t[0, 0].cpu().numpy().astype(np.float32)
                dH_half = (H_half_t - H_in_t)[0, 0].cpu().numpy().astype(np.float32)
            x16 = build_window_features_np(
                phi_w=phi_w, sdf_w=sdf_w, T_w=T_in_feat, u_w=u_w, q_laser_w=q_w,
                powder_mask_w=pw_w, n_metal=n_metal, beam_x_m=bx, dx=dx,
                r0_m=s0["r0_m"], speed_m_s=s0["speed_m_s"], dt_macro_s=dt_macro,
                material=self.material, spec=self.spec,
                T_boil=s0["T_boil"], L_vap=s0["L_vap"], M_mol=s0["M_mol"],
                evap_factor=s0["evap_factor"], T_amb=self.T_amb,
            )
            x = np.concatenate([x16, dH_half[None]], axis=0)
            T_for_mask = T_in_feat
        else:
            x = build_window_features_np(
                phi_w=phi_w, sdf_w=sdf_w, T_w=T_w, u_w=u_w, q_laser_w=q_w,
                powder_mask_w=pw_w, n_metal=n_metal, beam_x_m=bx, dx=dx,
                r0_m=s0["r0_m"], speed_m_s=s0["speed_m_s"], dt_macro_s=dt_macro,
                material=self.material, spec=self.spec,
                T_boil=s0["T_boil"], L_vap=s0["L_vap"], M_mol=s0["M_mol"],
                evap_factor=s0["evap_factor"], T_amb=self.T_amb,
            )
            T_for_mask = T_w

        cond = build_condition_vector_np(
            power_w=s0["power_w"], speed_m_s=s0["speed_m_s"], r0_m=s0["r0_m"],
            dt_macro_s=dt_macro, dx=dx, evap_factor=s0["evap_factor"], material=self.material,
        )
        sub_mask_w = x[4] > 0.5
        cold_mask = compute_dilated_cold_mask_np(
            sub_mask_w, pw_w, T_for_mask, q_w, float(self.material.T_sol), dilate_cells=4
        )[None]

        tgt1 = self._pack_target_on_window(s1, bx, n_metal, dx, s0["speed_m_s"])
        return {
            "x": x,
            "cond": cond,
            "freeze_mask": cold_mask,
            "q_post_w": q1_w[None],
            "t1": tgt1,
            "dt1": dt_macro,
            "H_melt": self.H_melt,
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        x = s["x"].copy()
        # Noise-injection rollout stabilization on active mobile region (matches lpbf-anyfield)
        if self.augment_noise and (self.noise_std_sdf > 0.0 or self.noise_std_H > 0.0):
            mobile = 1.0 - s["freeze_mask"][0]
            if self.noise_std_sdf > 0.0:
                eps_s = np.random.normal(0.0, self.noise_std_sdf, size=x[1].shape).astype(np.float32) * mobile
                x[1] = np.clip(x[1] + eps_s / self.spec.sdf_band_cells, -1.0, 1.0)
                x[0] = (1.0 / (1.0 + np.exp(-self.spec.sdf_sharpness * x[1] * self.spec.sdf_band_cells))).astype(np.float32)
                x[0] = np.where(s["freeze_mask"][0] > 0.5, s["x"][0], x[0])
            if self.noise_std_H > 0.0:
                eps_h = np.random.normal(0.0, self.noise_std_H, size=x[9].shape).astype(np.float32) * mobile
                x[9] = np.maximum(x[9] + eps_h, -0.1)

        out = {
            "x": torch.from_numpy(x),
            "cond": torch.from_numpy(s["cond"]),
            "freeze_mask": torch.from_numpy(s["freeze_mask"]),
            "q_post_w": torch.from_numpy(s["q_post_w"]),
            "dt1": torch.tensor(float(s["dt1"]), dtype=torch.float32),
            "t1_sdf": torch.from_numpy(s["t1"]["sdf_gt"]),
            "t1_phi": torch.from_numpy(s["t1"]["phi_gt"]),
            "t1_H": torch.from_numpy(s["t1"]["H_norm_gt"]),
            "t1_fl": torch.from_numpy(s["t1"]["fl_gt"]),
            "t1_u": torch.from_numpy(s["t1"]["u_norm_gt"]),
            "has_step2": torch.tensor(1 if s["has_step2"] else 0, dtype=torch.int64),
        }
        if s["has_step2"]:
            q1_dim = np.log1p(np.maximum(s["q1_w"].astype(np.float64), 0.0) * s["dt2"] / s["H_melt"]).astype(np.float32)
            out.update({
                "q1_ch": torch.from_numpy(q1_dim[None]),
                "cond2": torch.from_numpy(s["cond2"]),
                "t2_sdf": torch.from_numpy(s["t2"]["sdf_gt"]),
                "t2_phi": torch.from_numpy(s["t2"]["phi_gt"]),
                "t2_H": torch.from_numpy(s["t2"]["H_norm_gt"]),
                "t2_fl": torch.from_numpy(s["t2"]["fl_gt"]),
                "t2_u": torch.from_numpy(s["t2"]["u_norm_gt"]),
            })
        else:
            out.update({
                "q1_ch": torch.zeros_like(out["t1_phi"]),
                "cond2": out["cond"].clone(),
                "t2_sdf": out["t1_sdf"].clone(),
                "t2_phi": out["t1_phi"].clone(),
                "t2_H": out["t1_H"].clone(),
                "t2_fl": out["t1_fl"].clone(),
                "t2_u": out["t1_u"].clone(),
            })
        return out


def build_model(args, spec: WindowSpec, half_y: bool = True) -> torch.nn.Module:
    if args.ablation == "unet3d":
        return UNet3DBaseline(
            in_ch=16, cond_in=6, base_ch=args.stem_ch,
            sdf_band_cells=spec.sdf_band_cells, sdf_sharpness=spec.sdf_sharpness,
        )
    if args.ablation == "dual_manifold":
        return DualManifoldTransolver3D(
            in_ch=17, cond_in=6, local_ch=args.stem_ch,
            dim=args.dim, depth=args.depth, heads=args.heads,
            n_slices_s=max(8, args.n_slices // 2), n_slices_v=max(12, args.n_slices - args.n_slices // 2),
            sdf_band_cells=spec.sdf_band_cells, sdf_sharpness=spec.sdf_sharpness,
            half_y=half_y,
        )
    if args.ablation == "strang_optikin":
        return StrangOptiKinTransolver3D(
            in_ch=17, cond_in=6, stem_ch=args.stem_ch,
            dim=args.dim, depth=args.depth, heads=args.heads, n_slices=args.n_slices,
            sdf_band_cells=spec.sdf_band_cells, sdf_sharpness=spec.sdf_sharpness,
            half_y=half_y,
        )
    if args.ablation == "optikin":
        return OptiKinTransolver3D(
            in_ch=16, cond_in=6, stem_ch=args.stem_ch,
            dim=args.dim, depth=args.depth, heads=args.heads, n_slices=args.n_slices,
            sdf_band_cells=spec.sdf_band_cells, sdf_sharpness=spec.sdf_sharpness,
            half_y=half_y,
        )
    return OSGeoTransolver3D(
        in_ch=16, cond_in=6, stem_ch=args.stem_ch,
        dim=args.dim, depth=args.depth, heads=args.heads, n_slices=args.n_slices,
        sdf_band_cells=spec.sdf_band_cells, sdf_sharpness=spec.sdf_sharpness,
    )


def save_rollout_comparison_figure(
    out_png: Path,
    gt_snap: dict,
    pred_phi: np.ndarray,
    pred_T: np.ndarray,
    gt_hist: list[dict],
    pred_hist: list[dict],
    dx_um: float,
    n_metal: int,
    T_liq: float,
    title_prefix: str = "OS-GeoTransolver Blind Rollout",
) -> None:
    """Save 4-panel visual & quantitative GT vs AI blind rollout comparison PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    nx, ny, nz = pred_phi.shape
    x_um = (np.arange(nx) + 0.5) * dx_um
    z_um = (np.arange(nz) + 0.5 - n_metal) * dx_um

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=150)

    # Panel A: GT CFD X-Z centerline
    ax = axes[0, 0]
    gt_xz = np.where(gt_snap["phi"][:, 0, :] > 0.5, gt_snap["T"][:, 0, :], np.nan).T
    im = ax.pcolormesh(x_um, z_um, gt_xz, cmap="inferno", vmin=300, vmax=4500, shading="auto")
    ax.contour(x_um, z_um, gt_snap["phi"][:, 0, :].T, levels=[0.5], colors="cyan", linewidths=1.0)
    ax.contour(x_um, z_um, (gt_snap["T"][:, 0, :] * (gt_snap["phi"][:, 0, :] > 0.5)).T,
               levels=[T_liq], colors="lime", linewidths=1.0)
    ax.axhline(0.0, color="gray", ls=":", lw=0.8)
    ax.set_title(f"GT CFD X-Z (t = {gt_snap['t_us']:.1f} us)")
    ax.set_xlabel("x [um]")
    ax.set_ylabel("z - z_sub [um]")
    plt.colorbar(im, ax=ax, label="T [K]")

    # Panel B: AI Hybrid Rollout X-Z centerline
    ax = axes[0, 1]
    pr_xz = np.where(pred_phi[:, 0, :] > 0.5, pred_T[:, 0, :], np.nan).T
    im2 = ax.pcolormesh(x_um, z_um, pr_xz, cmap="inferno", vmin=300, vmax=4500, shading="auto")
    ax.contour(x_um, z_um, pred_phi[:, 0, :].T, levels=[0.5], colors="cyan", linewidths=1.0)
    ax.contour(x_um, z_um, (pred_T[:, 0, :] * (pred_phi[:, 0, :] > 0.5)).T,
               levels=[T_liq], colors="lime", linewidths=1.0)
    ax.axhline(0.0, color="gray", ls=":", lw=0.8)
    ax.set_title(f"{title_prefix} X-Z (t = {gt_snap['t_us']:.1f} us)")
    ax.set_xlabel("x [um]")
    ax.set_ylabel("z - z_sub [um]")
    plt.colorbar(im2, ax=ax, label="T [K]")

    # Panel C: Keyhole & Melt Depth time series
    ax = axes[1, 0]
    t_gt = [h["t_us"] for h in gt_hist]
    t_pr = [h["t_us"] for h in pred_hist]
    ax.plot(t_gt, [h["D_kh_um"] for h in gt_hist], "k-", lw=2.0, label="GT D_kh")
    ax.plot(t_pr, [h["D_kh_um"] for h in pred_hist], "r--", lw=2.0, label="AI D_kh")
    ax.plot(t_gt, [h["Melt_D_um"] for h in gt_hist], "b-", lw=1.6, alpha=0.8, label="GT Melt_D")
    ax.plot(t_pr, [h["Melt_D_um"] for h in pred_hist], "c--", lw=1.6, alpha=0.9, label="AI Melt_D")
    ax.set_xlabel("Time [us]")
    ax.set_ylabel("Depth [um]")
    ax.set_title("Blind Autoregressive Depth Tracking")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel D: Melt Width & Relative Volume Drift
    ax = axes[1, 1]
    ax.plot(t_gt, [h["Melt_W_um"] for h in gt_hist], "g-", lw=2.0, label="GT Melt_W [um]")
    ax.plot(t_pr, [h["Melt_W_um"] for h in pred_hist], "m--", lw=2.0, label="AI Melt_W [um]")
    ax.set_xlabel("Time [us]")
    ax.set_ylabel("Melt Width [um]")
    ax2 = ax.twinx()
    ax2.plot(t_pr, [abs(h["dV_V"]) * 100.0 for h in pred_hist], color="orange", lw=1.4, ls=":", label="AI |dV/V| [%]")
    ax2.set_ylabel("|dV/V| [%]")
    ax.set_title("Melt Width & Mass Conservation")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train & blind-test OS-GeoTransolver (Scheme A) for single-track LPBF.")
    ap.add_argument("--dataset-dir", nargs="+", required=True, help="One or more snapshot directories containing manifest.json")
    ap.add_argument("--card", default=str(ROOT / "data" / "bayat2019_benchmark" / "bayat2019_tc4_table1_card.json"),
                    help="Material card JSON path")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints, metrics, and figures")
    ap.add_argument("--train-end-us", type=float, default=500.0,
                    help="Level-1 temporal split: train on t <= train_end_us, blind rollout on t > train_end_us")
    ap.add_argument("--ablation", choices=("os_geotransolver", "optikin", "strang_optikin", "dual_manifold", "no_optics", "unet3d"), default="dual_manifold")
    ap.add_argument("--pc-midpoint", action="store_true",
                    help="Enable Pillar-2 PC-OS Predictor-Corrector midpoint optics integration during blind rollout")
    # Window geometry (multiples of 4)
    ap.add_argument("--wx-back", type=int, default=48)
    ap.add_argument("--wx-front", type=int, default=16)
    ap.add_argument("--wy", type=int, default=32)
    ap.add_argument("--wz-below", type=int, default=88)
    ap.add_argument("--wz-above", type=int, default=24)
    ap.add_argument("--sdf-sharpness", type=float, default=3.0,
                    help="Heaviside sigmoid sharpness gamma in phi = sigmoid(gamma * sdf); 5.0 recommended for PLIC crispness")
    # Model hyperparameters
    ap.add_argument("--stem-ch", type=int, default=32)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n-slices", type=int, default=64)
    # Training hyperparameters
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--pushforward-epoch", type=int, default=10,
                    help="Enable 2-step pushforward rollout loss starting at this epoch")
    ap.add_argument("--pushforward-weight", type=float, default=0.5)
    ap.add_argument("--amp", action="store_true", help="Enable mixed precision (bf16/fp16) on CUDA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    material = TC4MaterialCard(args.card)
    spec = WindowSpec(
        nx_back=args.wx_back, nx_front=args.wx_front,
        ny=args.wy, nz_below=args.wz_below, nz_above=args.wz_above,
        sdf_sharpness=args.sdf_sharpness,
    )
    use_optics = (args.ablation != "no_optics")

    train_seqs = []
    val_track_snaps = None
    val_track_pw = None
    for d_idx, d_str in enumerate(args.dataset_dir):
        _, snaps = load_snapshot_sequence(Path(d_str))
        pw_seq = compute_unmelted_powder_sequence(snaps, float(material.T_sol))
        if len(args.dataset_dir) == 1:
            # Level-1 single-track temporal blind split
            tr_idx = [i for i, s in enumerate(snaps) if s["t_us"] <= args.train_end_us + 1e-6]
            if len(tr_idx) < 2:
                raise ValueError(f"Need >= 2 snapshots with t <= {args.train_end_us} us, found {len(tr_idx)}")
            train_seqs.append(([snaps[i] for i in tr_idx], [pw_seq[i] for i in tr_idx]))
            val_start = tr_idx[-1]
            if val_start < len(snaps) - 1:
                val_track_snaps = snaps[val_start:]
                val_track_pw = pw_seq[val_start:]
        else:
            # Multi-track: hold out the last directory as blind test track
            if d_idx < len(args.dataset_dir) - 1:
                train_seqs.append((snaps, pw_seq))
            else:
                val_track_snaps = snaps
                val_track_pw = pw_seq

    s_ref = train_seqs[0][0][0]
    half_y = s_ref["half_y"]
    strang_thermal = (
        ExactThermalStrangStep(
            material, dx=s_ref["dx"], T_boil=s_ref["T_boil"], L_vap=s_ref["L_vap"],
            M_mol=s_ref["M_mol"], evap_factor=s_ref["evap_factor"],
            half_y=half_y, device=str(device),
        )
        if args.ablation in ("strang_optikin", "dual_manifold") else None
    )
    ds = SingleTrackWindowDataset(
        train_seqs, material, spec, use_optics=use_optics,
        strang_thermal=strang_thermal, augment_noise=True,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = build_model(args, spec, half_y=half_y).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = OSGeoTransolverLoss(half_y=half_y).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    print(
        f"[OS-GeoTransolver] ablation={args.ablation} | device={device} | params={n_params/1e6:.2f}M | "
        f"window={spec.shape} | train_pairs={len(ds)} | blind_steps={(len(val_track_snaps)-1) if val_track_snaps else 0}",
        flush=True,
    )

    t_train0 = time.perf_counter()
    train_log: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_metrics: dict[str, float] = {}
        n_batches = 0
        do_pf = (epoch >= args.pushforward_epoch and args.pushforward_weight > 0.0)

        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            cond = batch["cond"].to(device, non_blocking=True)
            fmask = batch["freeze_mask"].to(device, non_blocking=True)
            tgt1 = {
                "sdf_gt": batch["t1_sdf"].to(device, non_blocking=True),
                "phi_gt": batch["t1_phi"].to(device, non_blocking=True),
                "H_norm_gt": batch["t1_H"].to(device, non_blocking=True),
                "fl_gt": batch["t1_fl"].to(device, non_blocking=True),
                "u_norm_gt": batch["t1_u"].to(device, non_blocking=True),
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if strang_thermal is not None:
                    q_post = batch["q_post_w"].to(device, non_blocking=True)
                    dt_half = 0.5 * float(batch["dt1"].mean().item())
                    pred1 = model(
                        x, cond, enforce_volume=False, freeze_cold_mask=fmask,
                        strang_thermal=strang_thermal, q_next_vol=q_post, dt_half_s=dt_half,
                    )
                else:
                    pred1 = model(x, cond, enforce_volume=False, freeze_cold_mask=fmask)
                loss1, m1 = criterion(pred1, tgt1, freeze_cold_mask=fmask)
                loss = loss1

                # 2-step differentiable pushforward rollout training
                if do_pf and bool(batch["has_step2"].all().item()):
                    x2 = x.clone()
                    x2[:, 0:1] = pred1["phi_next"]
                    x2[:, 1:2] = pred1["sdf_next"] / spec.sdf_band_cells
                    x2[:, 5:6] = batch["q1_ch"].to(device, non_blocking=True)
                    x2[:, 10:13] = pred1["u_norm_next"]
                    cond2 = batch["cond2"].to(device, non_blocking=True)
                    tgt2 = {
                        "sdf_gt": batch["t2_sdf"].to(device, non_blocking=True),
                        "phi_gt": batch["t2_phi"].to(device, non_blocking=True),
                        "H_norm_gt": batch["t2_H"].to(device, non_blocking=True),
                        "fl_gt": batch["t2_fl"].to(device, non_blocking=True),
                        "u_norm_gt": batch["t2_u"].to(device, non_blocking=True),
                    }
                    if strang_thermal is not None:
                        q_post = batch["q_post_w"].to(device, non_blocking=True)
                        dt_half = 0.5 * float(batch["dt1"].mean().item())
                        H_h2, T_h2, fl_h2 = strang_thermal(pred1["phi_next"].detach(), pred1["H_norm_next"], q_post, dt_s=dt_half)
                        x2[:, 2:3] = fl_h2
                        x2[:, 8:9] = (T_h2 - 300.0) / max(float(material.T_liq) - 300.0, 1.0)
                        x2[:, 9:10] = H_h2
                        x2[:, 16:17] = H_h2 - pred1["H_norm_next"]
                        pred2 = model(
                            x2, cond2, enforce_volume=False, freeze_cold_mask=fmask,
                            strang_thermal=strang_thermal, q_next_vol=q_post, dt_half_s=dt_half,
                        )
                    else:
                        x2[:, 9:10] = pred1["H_norm_next"]
                        pred2 = model(x2, cond2, enforce_volume=False, freeze_cold_mask=fmask)
                    loss2, m2 = criterion(pred2, tgt2, freeze_cold_mask=fmask)
                    loss = loss1 + args.pushforward_weight * loss2
                    m1["pf_step2"] = m2["total"]

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            for k, v in m1.items():
                ep_metrics[k] = ep_metrics.get(k, 0.0) + v
            n_batches += 1

        scheduler.step()
        avg_m = {k: v / max(n_batches, 1) for k, v in ep_metrics.items()}
        avg_m["epoch"] = epoch
        avg_m["lr"] = float(scheduler.get_last_lr()[0])
        train_log.append(avg_m)
        if epoch == 1 or epoch == args.epochs or epoch % max(1, args.epochs // 10) == 0:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | loss={avg_m['total']:.4f} "
                f"(sdf={avg_m['sdf']:.4f}, dice={avg_m['dice']:.4f}, H={avg_m['H']:.4f}, "
                f"u={avg_m['u']:.4f}, div={avg_m['div']:.4f})",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_train0
    tag = f"{args.ablation}_pc" if args.pc_midpoint else args.ablation
    ckpt_path = out_dir / f"checkpoint_{tag}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "ablation": args.ablation,
        "pc_midpoint": bool(args.pc_midpoint),
        "window_spec": spec.__dict__,
        "model_kwargs": {
            "stem_ch": args.stem_ch, "dim": args.dim, "depth": args.depth,
            "heads": args.heads, "n_slices": args.n_slices, "half_y": half_y,
        },
        "train_wall_s": train_wall_s,
    }, ckpt_path)

    # Pure Autoregressive Blind Rollout Evaluation
    eval_summary: dict = {"train_wall_s": train_wall_s, "n_params": n_params, "ablation": args.ablation}
    if val_track_snaps is not None and len(val_track_snaps) >= 2:
        s0 = val_track_snaps[0]
        dt_macro = float(np.median(np.diff([s["t_s"] for s in val_track_snaps])))
        laser_params = RayTraceLaserParameters(
            power_w=max(s0["power_w"], 1.0),
            r0_m=s0["r0_m"],
            max_bounces=16,
            rays_per_axis=24,
            beer_lambert_ell_m=2.0e-6,
            y_symmetry=s0["half_y"],
        )
        hybrid = HybridSingleTrackSolver(
            model=model,
            material=material,
            window_spec=spec,
            laser_params=laser_params,
            dx=s0["dx"],
            n_metal=s0["n_metal"],
            half_y=s0["half_y"],
            T_boil=s0["T_boil"],
            L_vap=s0["L_vap"],
            M_mol=s0["M_mol"],
            evap_factor=s0["evap_factor"],
            use_optics=use_optics,
            enforce_volume=True,
            pc_midpoint=bool(args.pc_midpoint),
            device=str(device),
        )
        schedule = [
            {
                "t_us": val_track_snaps[i + 1]["t_us"],
                "beam_x_m": val_track_snaps[i]["beam_x_m"],
                "beam_y_m": val_track_snaps[i]["beam_y_m"],
                "power_w": val_track_snaps[i]["power_w"],
            }
            for i in range(len(val_track_snaps) - 1)
        ]
        res = hybrid.rollout_trajectory(
            phi0=s0["phi"], T0=s0["T"], u0=s0["u"],
            schedule=schedule, dt_macro_s=dt_macro, speed_m_s=s0["speed_m_s"],
            initial_unmelted_powder=val_track_pw[0],
            store_frames=False,
        )

        # Compute GT metrics along exact same rollout timestamps
        gt_hist = []
        for s in val_track_snaps[1:]:
            gm = compute_melt_and_keyhole_metrics(
                s["phi"], s["T"], dx_um=s["dx"] * 1e6, n_metal=s["n_metal"],
                T_liq=float(material.T_liq), half_y=s["half_y"],
            )
            gm["t_us"] = s["t_us"]
            gt_hist.append(gm)

        pred_hist = res["history"]
        gt_last = val_track_snaps[-1]
        phi_pr, T_pr = res["phi_final"], res["T_final"]

        # Final-frame IoU & temperature RMSE on active metal
        melt_gt = (gt_last["phi"] > 0.5) & (gt_last["T"] >= float(material.T_liq))
        melt_pr = (phi_pr > 0.5) & (T_pr >= float(material.T_liq))
        inter = float(np.logical_and(melt_gt, melt_pr).sum())
        union = float(np.logical_or(melt_gt, melt_pr).sum())
        melt_iou = inter / max(union, 1.0)

        metal_union = (gt_last["phi"] > 0.5) | (phi_pr > 0.5)
        T_rmse = float(np.sqrt(np.mean((T_pr[metal_union] - gt_last["T"][metal_union]) ** 2))) if metal_union.any() else 0.0
        dkh_mae = float(np.mean([abs(p["D_kh_um"] - g["D_kh_um"]) for p, g in zip(pred_hist, gt_hist)]))
        md_mae = float(np.mean([abs(p["Melt_D_um"] - g["Melt_D_um"]) for p, g in zip(pred_hist, gt_hist)]))
        mw_mae = float(np.mean([abs(p["Melt_W_um"] - g["Melt_W_um"]) for p, g in zip(pred_hist, gt_hist)]))
        max_dv = float(max(abs(p["dV_V"]) for p in pred_hist))
        mean_ms = float(np.mean([p["t_total_ms"] for p in pred_hist]))

        eval_summary["blind_rollout"] = {
            "n_steps": len(schedule),
            "t_start_us": s0["t_us"],
            "t_end_us": gt_last["t_us"],
            "D_kh_MAE_um": dkh_mae,
            "Melt_D_MAE_um": md_mae,
            "Melt_W_MAE_um": mw_mae,
            "final_melt_IoU": melt_iou,
            "final_metal_T_RMSE_K": T_rmse,
            "max_abs_dV_V": max_dv,
            "mean_step_ms": mean_ms,
            "gt_final": gt_hist[-1],
            "pred_final": pred_hist[-1],
        }
        print(
            f"[Blind Rollout {s0['t_us']:.1f}->{gt_last['t_us']:.1f} us ({len(schedule)} steps)] "
            f"D_kh MAE={dkh_mae:.2f} um | Melt_D MAE={md_mae:.2f} um | Melt_W MAE={mw_mae:.2f} um | "
            f"Melt IoU={melt_iou:.3f} | T_RMSE={T_rmse:.1f} K | max|dV/V|={max_dv:.2e} | {mean_ms:.1f} ms/macro-step",
            flush=True,
        )

        save_rollout_comparison_figure(
            out_dir / f"blind_rollout_{tag}.png",
            gt_snap=gt_last, pred_phi=phi_pr, pred_T=T_pr,
            gt_hist=gt_hist, pred_hist=pred_hist,
            dx_um=s0["dx"] * 1e6, n_metal=s0["n_metal"],
            T_liq=float(material.T_liq),
            title_prefix=f"{tag} Blind Rollout",
        )

    (out_dir / f"metrics_{tag}.json").write_text(
        json.dumps({"summary": eval_summary, "train_log": train_log}, indent=2),
        encoding="utf-8",
    )
    print(f"[Saved] checkpoint -> {ckpt_path} | metrics -> {out_dir / f'metrics_{tag}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
