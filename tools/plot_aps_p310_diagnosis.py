"""Diagnose Argonne APS Ti-6Al-4V bare-plate P310 V600 (Job 2278601):
1:1 aspect ratio, 4x sub-grid isosurface, rainbow Turbo temperature, and bare-plate closed-pore forensic breakdown.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

ROOT = Path(r"c:\Users\user\WorkBuddy\2026-11-28-03-00-24\vof3d_solver_gpu_resident_20261201")
sys.path.insert(0, str(ROOT / "tools"))
import audit_flow3d_benchmark as aud


def up4(a: np.ndarray) -> np.ndarray:
    return ndimage.zoom(a, 4, order=1)


def main() -> int:
    run_dir = ROOT / "runs/aps_hojjatzadeh2020_p310_6um"
    vtks = sorted((run_dir / "vtk").glob("frame_*.vtk"))
    f_mid, f_end = vtks[0], vtks[-1]
    d_mid = aud.load_legacy_vtk_structured_points(f_mid)
    d_end = aud.load_legacy_vtk_structured_points(f_end)

    dx = d_end["dx"] * 1e6  # 6.0 um
    nx, ny, nz = d_end["scalars"]["phi"].shape
    z_sub = 56 * dx  # 336 um
    xs = np.arange(nx) * dx
    ys = np.arange(ny) * dx
    zs = np.arange(nz) * dx - z_sub  # Z=0 is substrate top!

    # Closed pore forensic on final frame (half-y: j=0 is symmetry plane, NOT outer gas boundary!)
    p_end = d_end["scalars"]["phi"]
    T_end = d_end["scalars"]["temperature_K"]
    gas = p_end < 0.5
    lbl, _ = ndimage.label(gas)
    bd = (
        set(np.unique(lbl[:, :, -1]))
        | set(np.unique(lbl[:, :, 0]))
        | set(np.unique(lbl[0, :, :]))
        | set(np.unique(lbl[-1, :, :]))
        | set(np.unique(lbl[:, -1, :]))
    )
    cl = (lbl > 0) & (~np.isin(lbl, list(bd)))
    lc, nc = ndimage.label(cl)
    sizes = ndimage.sum(cl, lc, range(1, nc + 1)) if nc > 0 else np.array([])
    n_1cell = int((sizes == 1).sum())
    n_2_5 = int(((sizes >= 2) & (sizes <= 5)).sum())
    n_gt5 = int((sizes > 5).sum())
    v_1cell = float(sizes[sizes == 1].sum()) / max(float(sizes.sum()), 1.0) * 100.0
    v_2_5 = float(sizes[(sizes >= 2) & (sizes <= 5)].sum()) / max(float(sizes.sum()), 1.0) * 100.0
    v_gt5 = float(sizes[sizes > 5].sum()) / max(float(sizes.sum()), 1.0) * 100.0

    # Pore center locations (x, y, z)
    pores_info = []
    for idx in range(nc):
        sz = int(sizes[idx])
        c = np.argwhere(lc == idx + 1)
        pores_info.append({
            "cells": sz,
            "deq": (6.0 * sz * (dx ** 3) / np.pi) ** (1.0 / 3.0),
            "x": float(c[:, 0].mean() * dx),
            "y": float(c[:, 1].mean() * dx),
            "z": float(c[:, 2].mean() * dx - z_sub),
        })
    pores_info.sort(key=lambda r: r["cells"], reverse=True)
    print(f"APS P310 final pores: total={nc} ({int(cl.sum())} cells) | "
          f"1-cell={n_1cell} ({v_1cell:.1f}% vol), 2-5={n_2_5} ({v_2_5:.1f}% vol), >5={n_gt5} ({v_gt5:.1f}% vol)")
    for k, p in enumerate(pores_info[:6], 1):
        print(f"  #{k}: {p['cells']} cells, D_eq={p['deq']:.1f} um, pos=({p['x']:.0f}, {p['y']:.0f}, {p['z']:.0f}) um")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 11.5), dpi=160, facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.95], hspace=0.36, wspace=0.22)

    # Row 0: Mid-scan X-Z symmetry slice (j=0) — 1:1 physical aspect
    ax0 = fig.add_subplot(gs[0, :])
    pm = up4(d_mid["scalars"]["phi"][:, 0, :].T)
    Tm = up4(d_mid["scalars"]["temperature_K"][:, 0, :].T)
    xs4 = np.linspace(xs[0], xs[-1], pm.shape[1])
    zs4 = np.linspace(zs[0], zs[-1], pm.shape[0])
    ax0.set_facecolor("#eef2f7")
    im0 = ax0.imshow(np.ma.masked_where(pm < 0.5, Tm), origin="lower",
                     extent=[xs[0], xs[-1], zs[0], zs[-1]],
                     cmap="turbo", vmin=300, vmax=3500, aspect="equal", interpolation="bilinear")
    ax0.contour(xs4, zs4, pm, levels=[0.5], colors="black", linewidths=1.2)
    ax0.contour(xs4, zs4, Tm, levels=[1928.15], colors="white", linewidths=1.3, linestyles="-")
    ax0.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax0.set_xlim(40, 820); ax0.set_ylim(-240, 90)
    ax0.set_title(f"APS Ti-6Al-4V 裸板 ({f_mid.name}, 稳态匙孔中段) — 对称面 X-Z 纵剖面 (1:1 比例, 白线=T_liq 1928 K)",
                  fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("X [μm]"); ax0.set_ylabel("Z [μm]")
    plt.colorbar(im0, ax=ax0, fraction=0.02, pad=0.015, label="T [K]")

    # Row 1: Final solidified X-Z symmetry slice (j=0) + projected ALL pores (red circles)
    ax1 = fig.add_subplot(gs[1, :])
    pe = up4(p_end[:, 0, :].T)
    Te = up4(T_end[:, 0, :].T)
    ax1.set_facecolor("#eef2f7")
    im1 = ax1.imshow(np.ma.masked_where(pe < 0.5, Te), origin="lower",
                     extent=[xs[0], xs[-1], zs[0], zs[-1]],
                     cmap="turbo", vmin=300, vmax=2000, aspect="equal", interpolation="bilinear")
    ax1.contour(xs4, zs4, pe, levels=[0.5], colors="black", linewidths=1.2)
    ax1.axhline(0.0, color="gray", ls=":", lw=1.0)
    # Overlay X-Z projection of all closed pores (size-coded)
    for p in pores_info:
        if p["cells"] > 5:
            ax1.plot(p["x"], p["z"], "o", mfc="none", mec="red", ms=max(5, p["deq"] * 0.35), mew=1.8)
        else:
            ax1.plot(p["x"], p["z"], ".", color="cyan", ms=3.5, alpha=0.8)
    ax1.set_xlim(40, 820); ax1.set_ylim(-240, 90)
    ax1.set_title(f"APS 裸板终态 ({f_end.name}, t=1200 μs) — 对称面 X-Z + 全域闭孔投影 (红圈=>5格大气泡 {n_gt5}个, 青点=1~5格碎片 {n_1cell+n_2_5}个)",
                  fontsize=11.2, fontweight="bold")
    ax1.set_xlabel("X [μm]"); ax1.set_ylabel("Z [μm]")
    plt.colorbar(im1, ax=ax1, fraction=0.02, pad=0.015, label="T [K]")

    # Row 2 Left: Pore size breakdown bar chart
    ax2 = fig.add_subplot(gs[2, 0])
    cats = ["1 格碎片\n(D~7.4μm)", "2–5 格小穴\n(9–13μm)", ">5 格气泡\n(14–37μm)"]
    cnts = [n_1cell, n_2_5, n_gt5]
    vols = [v_1cell, v_2_5, v_gt5]
    x_pos = np.arange(3)
    b1 = ax2.bar(x_pos - 0.18, cnts, width=0.35, color="#3b82f6", label="孔隙个数")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x_pos + 0.18, vols, width=0.35, color="#ef4444", label="体积占比 [%]")
    ax2.set_xticks(x_pos); ax2.set_xticklabels(cats, fontsize=10)
    ax2.set_ylabel("闭孔数量 [个]", color="#3b82f6"); ax2_r.set_ylabel("总闭孔体积占比 [%]", color="#ef4444")
    ax2.set_title("裸板 168 个闭孔尺寸分解：小碎片 vs 真实气泡", fontsize=11, fontweight="bold")
    for rect, v in zip(b1, cnts):
        ax2.text(rect.get_x() + rect.get_width()/2, v + 2, str(v), ha="center", va="bottom", fontsize=9.5, color="#1d4ed8", fontweight="bold")
    for rect, v in zip(b2, vols):
        ax2_r.text(rect.get_x() + rect.get_width()/2, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, color="#b91c1c", fontweight="bold")
    ax2.set_ylim(0, max(cnts) * 1.25); ax2_r.set_ylim(0, 100)

    # Row 2 Right: Pore Z-depth & Y-offset scatter
    ax3 = fig.add_subplot(gs[2, 1])
    zs_p = [p["z"] for p in pores_info]
    ys_p = [p["y"] for p in pores_info]
    deqs_p = [p["deq"] for p in pores_info]
    sc = ax3.scatter(ys_p, zs_p, s=[max(12, d**2 * 0.25) for d in deqs_p],
                     c=deqs_p, cmap="turbo", edgecolors="black", lw=0.6, alpha=0.85)
    ax3.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax3.axhline(-154.3, color="blue", ls="--", lw=1.0, label="稳态平均熔深 (-154 μm)")
    ax3.set_xlabel("距对称面距离 Y [μm]"); ax3.set_ylabel("深度 Z [μm]")
    ax3.set_title("闭孔空间位置 (Y-Z)：检查是否集中在熔池底部或侧壁", fontsize=11, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=9)
    plt.colorbar(sc, ax=ax3, label="等效直径 D_eq [μm]")

    fig.suptitle("Job 2278601 — 阿贡 APS Ti-6Al-4V 裸板 (310 W, 600 mm/s, r0=50 μm) 匙孔与裸板闭孔诊断",
                 fontsize=13, fontweight="bold", y=0.985)
    out_png = ROOT / "reports/aps_p310_2278601_diagnosis.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved ->", out_png, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
