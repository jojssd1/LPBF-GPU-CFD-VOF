#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train 4-Level Hybrid Exact-Galerkin + Operator-Conditioned Linear MG (v5.0).

Trains STRICTLY on coarse dx=4 um operators from P=110 W + P=250 W powder beds
(Pressure + Multi-Stiffness Viscous-Brinkman + Implicit 3D Heat + self-supervised
multi-aspect synthetic cavities).
ZERO P=170 W data, ZERO Bare-Plate data, and ZERO dx=2 um fine-grid data!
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

import scripts.train_unified_elliptic_v42 as T42
from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ai import (
    OpCondLinearMG,
    OpCondLinearMGv5,
    WindowSpec,
    apply_gfm_poisson_3d,
    jacobi_pcg_baseline,
)


def sample_random_multiscale_operator_batch(
    batch_size: int,
    shape: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate pure self-supervised high-aspect-ratio 3D SPD keyhole/channel operators on GPU.

    Exposes the 4-level Galerkin + Neural V-cycle to deep narrow cavities, long melt pools,
    and 10^4x variable-coefficient jumps WITHOUT ever touching any held-out dataset!
    """
    Nx, Ny, Nz = shape
    cx_l, cy_l, cz_l, d_l, a_l = [], [], [], [], []
    for _ in range(batch_size):
        act = torch.zeros((1, 1, Nx, Ny, Nz), device=device, dtype=torch.float32)
        # Random elongated 3D melt pool box (spans up to 75% of window to train long-range L3 modes!)
        lx = int(torch.randint(Nx // 3, int(Nx * 0.85), (1,)).item())
        ly = int(torch.randint(Ny // 3, int(Ny * 0.85), (1,)).item())
        lz = int(torch.randint(Nz // 4, int(Nz * 0.75), (1,)).item())
        x0 = int(torch.randint(1, max(2, Nx - lx - 1), (1,)).item())
        z0 = int(torch.randint(2, max(3, Nz - lz - 2), (1,)).item())
        act[:, :, x0 : x0 + lx, 0:ly, z0 : z0 + lz] = 1.0

        # Carve a random narrow deep keyhole cavity from the top of the melt pool
        kx = int(torch.randint(3, max(4, lx // 2), (1,)).item())
        ky = int(torch.randint(2, max(3, ly // 2 + 1), (1,)).item())
        kz = int(torch.randint(lz // 3, max(lz // 3 + 1, lz - 2), (1,)).item())
        kx0 = x0 + int(torch.randint(max(1, lx // 4), max(2, lx - kx), (1,)).item())
        act[:, :, kx0 : kx0 + kx, 0:ky, z0 + lz - kz : z0 + lz] = 0.0

        # Spatially varying positive diffusivity (1x to 100x smooth log-normal variation)
        k_lo = torch.randn((1, 1, max(2, Nx // 8), max(2, Ny // 8), max(2, Nz // 8)), device=device)
        k_field = torch.exp(1.2 * F.interpolate(k_lo, size=(Nx, Ny, Nz), mode="trilinear", align_corners=False)).clamp(0.05, 50.0)
        cx = (0.5 * (k_field[:, :, :-1] + k_field[:, :, 1:])) * act[:, :, :-1] * act[:, :, 1:]
        cy = (0.5 * (k_field[:, :, :, :-1] + k_field[:, :, :, 1:])) * act[:, :, :, :-1] * act[:, :, :, 1:]
        cz = (0.5 * (k_field[:, :, :, :, :-1] + k_field[:, :, :, :, 1:])) * act[:, :, :, :, :-1] * act[:, :, :, :, 1:]

        diag = torch.zeros_like(act)
        diag[:, :, :-1] += cx; diag[:, :, 1:] += cx
        diag[:, :, :, :-1] += cy; diag[:, :, :, 1:] += cy
        diag[:, :, :, :, :-1] += cz; diag[:, :, :, :, 1:] += cz

        # Free-surface Dirichlet coupling to void above melt pool + cavity walls!
        void = 1.0 - act
        void[:, :, :, :, :z0] = 0.0  # Neumann solid substrate below!
        nv = torch.zeros_like(act)
        nv[:, :, :-1] += void[:, :, 1:]; nv[:, :, 1:] += void[:, :, :-1]
        nv[:, :, :, :-1] += void[:, :, :, 1:]; nv[:, :, :, 1:] += void[:, :, :, :-1]
        nv[:, :, :, :, :-1] += void[:, :, :, :, 1:]; nv[:, :, :, :, 1:] += void[:, :, :, :, :-1]
        # Random extra Helmholtz reaction term (covers both pure Poisson and stiff Helmholtz/Heat!)
        helm = float(10.0 ** float(torch.empty(1).uniform_(-4.0, 0.2).item()))
        diag = diag + (nv * k_field + helm * k_field) * act
        diag = torch.where(act > 0.5, diag.clamp_min(1e-6), torch.ones_like(diag))

        # Exact D^{-1/2} A D^{-1/2} unit-diagonal congruence scaling
        inv_sd = torch.where(act > 0.5, diag.rsqrt(), torch.zeros_like(diag))
        cx_t = cx * inv_sd[:, :, :-1] * inv_sd[:, :, 1:]
        cy_t = cy * inv_sd[:, :, :, :-1] * inv_sd[:, :, :, 1:]
        cz_t = cz * inv_sd[:, :, :, :, :-1] * inv_sd[:, :, :, :, 1:]
        d_t = torch.ones_like(diag)
        cx_l.append(cx_t); cy_l.append(cy_t); cz_l.append(cz_t); d_l.append(d_t); a_l.append(act)

    return torch.cat(cx_l, 0), torch.cat(cy_l, 0), torch.cat(cz_l, 0), torch.cat(d_l, 0), torch.cat(a_l, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 4-level Hybrid Galerkin OpCondLinearMG v5.0")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "local_optikin_10us" / "models_unified_elliptic_v5")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--k-train", type=int, default=3)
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
    h110 = T42.harvest_multiphysics_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_p110_0p5us", mat, spec)
    h250 = T42.harvest_multiphysics_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_p250_0p5us", mat, spec)
    h170 = T42.harvest_multiphysics_operators(ROOT / "runs" / "local_optikin_10us" / "snapshots_0p5us", mat, spec)
    harvest_s = time.perf_counter() - t_h0

    train_pool = (
        h110["pressure"] * 2 + h250["pressure"] * 2
        + h110["viscous"] + h250["viscous"]
        + h110["viscous_stiff"] + h250["viscous_stiff"]
        + h110["heat"] + h250["heat"]
    )

    model_kwargs = {"c0": 16, "c1": 24, "c2": 36, "c3": 48, "n_smooth": 2, "n_coarse_iters": 10}
    model = OpCondLinearMGv5(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n[OpCondLinearMG v5.0 — 4-Level Hybrid Galerkin + Neural] device={device} | "
        f"params={n_params/1e3:.1f}K | train_pool={len(train_pool)} dx=4um ops (P110+P250 ONLY) | harvest={harvest_s:.1f}s"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_pool))
        ep_res, ep_err, n_b = 0.0, 0.0, 0
        max_items = min(len(order), args.batch_size * 24)
        for st_i in range(0, max_items, args.batch_size):
            # 20% pure self-supervised multi-aspect synthetic 3D cavity/channel operators!
            if rng.random() < 0.20:
                cx, cy, cz, diag, active = sample_random_multiscale_operator_batch(args.batch_size, spec.shape, device)
                b, p_gt = T42.sample_synthetic_rhs(cx, cy, cz, diag, active)
            else:
                ids = order[st_i : st_i + args.batch_size]
                batch = [T42.augment_xflip(train_pool[int(k)], rng) for k in ids]
                cx = torch.from_numpy(np.stack([x["cx"] for x in batch])[:, None]).to(device)
                cy = torch.from_numpy(np.stack([x["cy"] for x in batch])[:, None]).to(device)
                cz = torch.from_numpy(np.stack([x["cz"] for x in batch])[:, None]).to(device)
                diag = torch.from_numpy(np.stack([x["diag"] for x in batch])[:, None]).to(device)
                active = torch.from_numpy(np.stack([x["active"] for x in batch])[:, None]).to(device)

                b_real = torch.from_numpy(np.stack([x["b"] for x in batch])[:, None]).to(device)
                p_real = torch.from_numpy(np.stack([x["p_exact"] for x in batch])[:, None]).to(device)
                b_syn, p_syn = T42.sample_synthetic_rhs(cx, cy, cz, diag, active)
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
            print(
                f"Epoch {epoch:3d}/{args.epochs} | rel_res(K={args.k_train})={ep_res:.4e} | "
                f"A-energy_err={ep_err:.4e} | omega0={model.omega:.3f} | g_gain={float(model.galerkin_gain.item()):.3f}"
            )

    train_s = time.perf_counter() - t0
    ckpt_path = args.out_dir / "checkpoint_unified_elliptic_v5.pt"
    torch.save(
        {
            "arch": "OpCondLinearMGv5",
            "model_state_dict": model.state_dict(),
            "model_kwargs": model_kwargs,
            "window_spec": spec.__dict__,
            "normalization": "congruence_D_inv_sqrt",
        },
        ckpt_path,
    )
    print(f"\n[Saved] {ckpt_path} ({train_s:.1f}s)")

    # Zero-shot evaluation on UNSEEN P=170 W (dx=4 um) across ALL 3 PDE families!
    model.eval()
    print("\n=== ZERO-SHOT MULTI-PDE EVALUATION ON UNSEEN P=170 W (v5.0 4-Level Galerkin + Neural) ===")
    eval_groups = {
        "GFM Pressure (UNSEEN P=170 W)": h170["pressure"],
        "Viscous-Brinkman 1x (UNSEEN P=170 W)": h170["viscous"],
        "Viscous-Brinkman 25x Stiff (UNSEEN P=170 W)": [x for x in h170["viscous_stiff"] if x["pde"] == "viscous_25x"],
        "Viscous-Brinkman 250x Stiff (UNSEEN P=170 W)": [x for x in h170["viscous_stiff"] if x["pde"] == "viscous_250x"],
        "Implicit 3D Heat 10us (UNSEEN P=170 W)": [x for x in h170["heat"] if x["pde"] == "heat_10us"],
    }
    summary = {"train_wall_s": train_s, "n_params": n_params, "groups": {}}
    with torch.no_grad():
        for gname, items in eval_groups.items():
            k14_list, fcg6_list, jac6_list = [], [], []
            for item in items:
                cx = torch.from_numpy(item["cx"][None, None]).to(device)
                cy = torch.from_numpy(item["cy"][None, None]).to(device)
                cz = torch.from_numpy(item["cz"][None, None]).to(device)
                diag = torch.from_numpy(item["diag"][None, None]).to(device)
                active = torch.from_numpy(item["active"][None, None]).to(device)
                b = torch.from_numpy(item["b"][None, None]).to(device)

                out_s = model.solve_iterative(b, cx, cy, cz, diag, active, n_iters=6)
                k14_list.append([float(v.item()) for v in out_s["rel_hist"]])
                _, c_fcg = model.solve_neural_fcg(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=60)
                _, c_jac = jacobi_pcg_baseline(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=300)
                fcg6_list.append(len(c_fcg) - 1)
                jac6_list.append(len(c_jac) - 1)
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

    (args.out_dir / "metrics_unified_elliptic_v5.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
