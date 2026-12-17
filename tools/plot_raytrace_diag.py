#!/usr/bin/env python3
"""Plot ray-tracing diagnostic figures:
  1. raytrace_trajectories_and_deposition.png:
       3 cols (v6_D122_k515 | v6_D122_t3200_plume | D70_k515_p1b_muT)
       Row 1: X-Z (y=0) keyhole cross-section + representative 3D ray trajectories (colored by remaining power)
       Row 2: X-Z (y-integrated) First-bounce laser deposition power density
       Row 3: X-Z (y-integrated) Multi-bounce laser deposition power density
  2. raytrace_energy_ledger_breakdown.png:
       Left: 100% incident energy stacked breakdown (b1/b2/b3/b4/b5+ absorbed vs escape-after-1/2/3+)
       Right: Spatial deposition zone breakdown (Outside / Front Wall / Bottom / Rear Wall)
"""
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, LogNorm

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
DIAG_DIR = ROOT / "runs" / "raytrace_diag"
OUT_DIR = ROOT / "reports"
ASSET_DIR = Path(r"C:\Users\user\.gemini\antigravity\brain\51961e2c-4386-445b-bb00-517ea4ebdb9c\assets")

CASE_ORDER = [
    ("v6_D122_k515", "真 122.5 μm · 常数 k=5.15\n(KH=61 μm, η=0.405, 平均反弹 1.50 次)"),
    ("v6_D122_t3200_plume", "真 122.5 μm · t3200 + 羽流\n(KH=89 μm, η=0.532, 平均反弹 1.75 次)"),
    ("D70_k515_p1b_muT", "窄光斑 D70 · 常数 k=5.15\n(KH=108 μm, η=0.633, 平均反弹 3.36 次)"),
]


def plot_fig_a(summary: dict):
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11.2), dpi=220)
    fig.patch.set_facecolor("white")

    cmap_ray = plt.get_cmap("plasma")
    norm_ray = Normalize(vmin=0.0, vmax=1.0)

    # Global vmax for deposition heatmaps (W per cell-column in X-Z, summed over y)
    vmax_dep = 0.0
    loaded = {}
    for key, _ in CASE_ORDER:
        d = np.load(DIAG_DIR / f"{key}_diag.npz")
        trajs = json.loads((DIAG_DIR / f"{key}_trajs.json").read_text(encoding="utf-8"))
        loaded[key] = (d, trajs)
        vmax_dep = max(vmax_dep, float(np.percentile(d["p_first_xz_ysum"][d["p_first_xz_ysum"] > 0], 99.2)))

    norm_dep = LogNorm(vmin=max(vmax_dep * 1e-3, 1e-4), vmax=vmax_dep * 1.15)
    cmap_dep = plt.get_cmap("inferno")

    for col, (key, title) in enumerate(CASE_ORDER):
        d, trajs = loaded[key]
        dx_um = float(d["dx"]) * 1e6
        dz_um = float(d["dz"]) * 1e6
        z0_um = float(d["z0_m"]) * 1e6
        bx_um = float(d["bx"]) * 1e6
        phi_xz = d["phi_xz"]
        nx, nz = phi_xz.shape
        x_um = (np.arange(nx) + 0.5) * dx_um
        z_rel = (np.arange(nz) + 0.5) * dz_um - z0_um
        X, Z = np.meshgrid(x_um, z_rel, indexing="ij")

        x_lo, x_hi = bx_um - 115.0, bx_um + 85.0
        z_lo, z_hi = -135.0, 48.0

        # ---- Row 0: Ray trajectories over keyhole geometry ----
        ax0 = axes[0, col]
        # Metal fill in soft slate, gas in clean light sky-gray
        ax0.contourf(X, Z, phi_xz, levels=[-0.1, 0.5, 1.1], colors=["#f1f5f9", "#334155"])
        ax0.contour(X, Z, phi_xz, levels=[0.5], colors=["#0f172a"], linewidths=1.3)
        ax0.axhline(0.0, color="#94a3b8", ls=":", lw=0.8)
        ax0.axvline(bx_um, color="#0284c7", ls="--", lw=0.8, alpha=0.65)

        segs = []
        vals = []
        for tr in trajs:
            pts = tr["pts"]
            for k in range(len(pts) - 1):
                x1, z1, p1, _ = pts[k]
                x2, z2, p2, _ = pts[k + 1]
                segs.append([(x1 * 1e6, z1 * 1e6 - z0_um), (x2 * 1e6, z2 * 1e6 - z0_um)])
                vals.append(p1)
        if segs:
            lc = LineCollection(segs, cmap=cmap_ray, norm=norm_ray, linewidths=0.95, alpha=0.88)
            lc.set_array(np.array(vals))
            ax0.add_collection(lc)

        st = summary[key]["baseline"]
        ax0.text(
            0.03, 0.06,
            f"1次反射逃逸: {st['esc_after_bounce_pct'][1]:.1f}% P_in\n"
            f"2次反射逃逸: {st['esc_after_bounce_pct'][2]:.1f}% P_in\n"
            f"腔内平均反弹: {st['spatial_partition']['cav_mean_bounces']:.2f} 次",
            transform=ax0.transAxes, fontsize=8.0, color="white",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0f172a", alpha=0.82, edgecolor="none"),
        )
        ax0.set_title(title, fontsize=10.2, fontweight="bold", color="#0f172a", pad=7)
        ax0.set_xlim(x_lo, x_hi)
        ax0.set_ylim(z_lo, z_hi)
        ax0.set_aspect("equal")

        # ---- Row 1: First-bounce deposition ----
        ax1 = axes[1, col]
        p1 = np.ma.masked_where(d["p_first_xz_ysum"] <= 1e-6, d["p_first_xz_ysum"])
        ax1.set_facecolor("#0f172a")
        ax1.contourf(X, Z, phi_xz, levels=[-0.1, 0.5, 1.1], colors=["#e2e8f0", "#1e293b"])
        im1 = ax1.pcolormesh(X, Z, p1, cmap=cmap_dep, norm=norm_dep, shading="auto")
        ax1.contour(X, Z, phi_xz, levels=[0.5], colors=["#38bdf8"], linewidths=1.0)
        ax1.axhline(0.0, color="#94a3b8", ls=":", lw=0.7)
        ax1.text(
            0.03, 0.06,
            f"首次吸收 $\\eta_1$ = {st['eta_first']*100:.1f}%",
            transform=ax1.transAxes, fontsize=8.4, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f172a", alpha=0.80, edgecolor="none"),
        )
        ax1.set_xlim(x_lo, x_hi)
        ax1.set_ylim(z_lo, z_hi)
        ax1.set_aspect("equal")

        # ---- Row 2: Multi-bounce deposition ----
        ax2 = axes[2, col]
        pm = np.ma.masked_where(d["p_multi_xz_ysum"] <= 1e-6, d["p_multi_xz_ysum"])
        ax2.contourf(X, Z, phi_xz, levels=[-0.1, 0.5, 1.1], colors=["#e2e8f0", "#1e293b"])
        im2 = ax2.pcolormesh(X, Z, pm, cmap=cmap_dep, norm=norm_dep, shading="auto")
        ax2.contour(X, Z, phi_xz, levels=[0.5], colors=["#38bdf8"], linewidths=1.0)
        ax2.axhline(0.0, color="#94a3b8", ls=":", lw=0.7)
        dzp = st["spatial_partition"]["dep_zone_pct_of_abs"]
        ax2.text(
            0.03, 0.06,
            f"多次吸收 $\\eta_{{2+}}$ = {st['eta_multi']*100:.1f}%\n后壁占比 = {dzp['rear_wall']:.1f}% | 孔底 = {dzp['bottom_15um']:.1f}%",
            transform=ax2.transAxes, fontsize=8.0, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#0f172a", alpha=0.80, edgecolor="none"),
        )
        ax2.set_xlim(x_lo, x_hi)
        ax2.set_ylim(z_lo, z_hi)
        ax2.set_aspect("equal")
        ax2.set_xlabel("扫描方向 x [μm]", fontsize=9.2, color="#1e293b")

        for ax in (ax0, ax1, ax2):
            ax.tick_params(labelsize=8.3, colors="#334155")

    axes[0, 0].set_ylabel("光线弹跳轨迹\n$z - z_0$ [μm]", fontsize=9.8, fontweight="bold", color="#0f172a")
    axes[1, 0].set_ylabel("首次反射沉积功率\n$z - z_0$ [μm]", fontsize=9.8, fontweight="bold", color="#0f172a")
    axes[2, 0].set_ylabel("多次反射沉积功率\n$z - z_0$ [μm]", fontsize=9.8, fontweight="bold", color="#0f172a")

    # Colorbars on right margin
    fig.subplots_adjust(left=0.06, right=0.91, top=0.90, bottom=0.06, wspace=0.14, hspace=0.22)
    cax0 = fig.add_axes([0.925, 0.65, 0.014, 0.23])
    sm0 = plt.cm.ScalarMappable(cmap=cmap_ray, norm=norm_ray)
    cb0 = fig.colorbar(sm0, cax=cax0)
    cb0.set_label("光线剩余功率比 $p_{\\mathrm{rem}} / p_0$", fontsize=8.8)
    cb0.ax.tick_params(labelsize=8.0)

    cax1 = fig.add_axes([0.925, 0.11, 0.014, 0.44])
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.set_label("X-Z 截面沉积功率 [W / cell] (对数色标)", fontsize=8.8)
    cb1.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "图 A：LPBF 锁孔激光光线弹跳轨迹与首次/多次反射空间能量沉积拆解（t = 300 μs 离线透视）",
        fontsize=13.0, fontweight="bold", color="#0f172a", y=0.965,
    )
    for out_p in (OUT_DIR / "raytrace_trajectories_and_deposition.png", ASSET_DIR / "raytrace_trajectories_and_deposition.png"):
        fig.savefig(out_p, dpi=220)
    plt.close(fig)


def plot_fig_b(summary: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=220)
    fig.patch.set_facecolor("white")

    labels = ["v6_D122_k515\n(浅宽 KH=61μm)", "v6_D122_t3200+羽流\n(较深宽 KH=89μm)", "D70_k515\n(深窄 KH=108μm)"]
    x = np.arange(len(labels))
    w = 0.52

    # ---- Left: 100% Incident Energy Ledger (Absorbed by bounce vs Escaped after bounce) ----
    b1 = [summary[k]["baseline"]["abs_by_bounce_pct"][0] for k, _ in CASE_ORDER]
    b2 = [summary[k]["baseline"]["abs_by_bounce_pct"][1] for k, _ in CASE_ORDER]
    b3 = [summary[k]["baseline"]["abs_by_bounce_pct"][2] for k, _ in CASE_ORDER]
    b4p = [
        summary[k]["baseline"]["abs_by_bounce_pct"][3] + summary[k]["baseline"]["abs_b5plus_pct"]
        for k, _ in CASE_ORDER
    ]
    e1 = [summary[k]["baseline"]["esc_after_bounce_pct"][1] for k, _ in CASE_ORDER]
    e2 = [summary[k]["baseline"]["esc_after_bounce_pct"][2] for k, _ in CASE_ORDER]
    e3p = [
        summary[k]["baseline"]["esc_after_bounce_pct"][3]
        + summary[k]["baseline"]["esc_after_bounce_pct"][4]
        + summary[k]["baseline"]["esc_after_b5plus_pct"]
        + summary[k]["baseline"]["esc_after_bounce_pct"][0]
        for k, _ in CASE_ORDER
    ]

    layers = [
        (b1, "第 1 次反射吸收 (b1)", "#1d4ed8"),
        (b2, "第 2 次反射吸收 (b2)", "#2563eb"),
        (b3, "第 3 次反射吸收 (b3)", "#38bdf8"),
        (b4p, "第 4+ 次反射吸收 (b4+)", "#0d9488"),
        (e1, "仅 1 次反射后逃逸", "#fca5a5"),
        (e2, "2 次反射后逃逸", "#fb923c"),
        (e3p, "3+ 次反射后逃逸", "#cbd5e1"),
    ]
    bottom = np.zeros(len(labels))
    for vals, lbl, col in layers:
        vals_a = np.array(vals)
        ax1.bar(x, vals_a, w, bottom=bottom, label=lbl, color=col, edgecolor="white", linewidth=0.8)
        for i, v in enumerate(vals_a):
            if v >= 5.0:
                txt_col = "white" if col in ("#1d4ed8", "#2563eb", "#0d9488") else "#0f172a"
                ax1.text(x[i], bottom[i] + 0.5 * v, f"{v:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color=txt_col)
        bottom += vals_a

    # Annotate total eta line
    for i, (k, _) in enumerate(CASE_ORDER):
        eta_pct = summary[k]["baseline"]["eta_eff"] * 100.0
        ax1.plot([x[i] - w * 0.55, x[i] + w * 0.55], [eta_pct, eta_pct], color="#0f172a", lw=2.0)
        ax1.text(x[i] + w * 0.58, eta_pct, f"η={eta_pct:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylim(0, 108)
    ax1.set_xlim(-0.5, 2.85)
    ax1.set_ylabel("占总入射激光功率百分比 [% P_in]", fontsize=9.8, fontweight="bold")
    ax1.set_title("100% 入射激光能量去向账本（吸收阶次 vs 逃逸阶次）", fontsize=10.8, fontweight="bold", color="#0f172a", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.1, frameon=False)
    ax1.grid(axis="y", ls=":", color="#cbd5e1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Right: Spatial Deposition Zones (% of absorbed) + Cavity vs Outside eta ----
    zones = [
        ("outside", "孔外平液面/唇缘", "#94a3b8"),
        ("front_wall", "锁孔前壁", "#f59e0b"),
        ("bottom_15um", "锁孔底部 (15μm)", "#ef4444"),
        ("rear_wall", "锁孔后壁", "#059669"),
    ]
    bw = 0.18
    for zi, (zk, zlbl, zcol) in enumerate(zones):
        vals = [summary[k]["baseline"]["spatial_partition"]["dep_zone_pct_of_abs"][zk] for k, _ in CASE_ORDER]
        pos_x = x + (zi - 1.5) * bw
        bars = ax2.bar(pos_x, vals, bw * 0.92, label=zlbl, color=zcol, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#1e293b", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylim(0, 58)
    ax2.set_ylabel("占已吸收能量百分比 [% P_abs]", fontsize=9.8, fontweight="bold")
    ax2.set_title("锁孔空间沉积分区对比（前壁 / 孔底 / 后壁 / 孔外）", fontsize=10.8, fontweight="bold", color="#0f172a", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.3, frameon=False)
    ax2.grid(axis="y", ls=":", color="#cbd5e1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "图 B：激光能量分阶次吸收/逃逸账本与空间沉积分区对比",
        fontsize=12.8, fontweight="bold", color="#0f172a", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94], w_pad=2.4)
    for out_p in (OUT_DIR / "raytrace_energy_ledger_breakdown.png", ASSET_DIR / "raytrace_energy_ledger_breakdown.png"):
        fig.savefig(out_p, dpi=220)
    plt.close(fig)


def main():
    summary = json.loads((DIAG_DIR / "raytrace_diag_summary.json").read_text(encoding="utf-8"))
    plot_fig_a(summary)
    plot_fig_b(summary)
    print("DONE_PLOTS")


if __name__ == "__main__":
    main()
