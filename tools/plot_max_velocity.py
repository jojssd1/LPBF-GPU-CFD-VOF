#!/usr/bin/env python3
"""Plot publication-grade maximum velocity evolution (liquid & global/gas) across all LPBF benchmark regimes."""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_DIR = os.path.join(BASE_DIR, "runs", "diag_csvs")
OUT_PNG = os.path.join(BASE_DIR, "reports", "max_velocity_evolution_all_regimes.png")
ARTIFACT_PNG = r"C:\Users\user\.gemini\antigravity\brain\51961e2c-4386-445b-bb00-517ea4ebdb9c\assets\max_velocity_evolution_all_regimes.png"


def load_diag(filename):
    path = os.path.join(CSV_DIR, filename)
    t, ul, ug, um = [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t.append(float(row["t_us"]))
            ul.append(float(row["u_liquid_max_m_s"]))
            ug.append(float(row["u_gas_max_m_s"]))
            um.append(float(row["u_max_m_s"]))
    return np.array(t), np.array(ul), np.array(ug), np.array(um)


def smooth_moving_avg(x, y, win_us=8.0):
    if len(x) < 5:
        return y.copy()
    out = np.empty_like(y)
    half = 0.5 * win_us
    j0 = 0
    j1 = 0
    n = len(x)
    for i in range(n):
        while j0 < n and x[j0] < x[i] - half:
            j0 += 1
        while j1 < n and x[j1] <= x[i] + half:
            j1 += 1
        out[i] = np.mean(y[j0:j1]) if j1 > j0 else y[i]
    return out


GROUPS = [
    {
        "title": "传导态 IN625 Case B (600 μs)",
        "xlim": (0, 600),
        "steady_t": 150.0,
        "win_us": 14.0,
        "runs": [
            ("in625_caseB_p0_diag.csv", "P0 (旧 2D Marangoni)", "#64748b", "--"),
            ("in625_caseB_p1b_diag.csv", "+P1-B (3D Marangoni)", "#1d4ed8", "-"),
        ],
    },
    {
        "title": "过渡锁孔 Ti64 122.5 μm (单因素演进)",
        "xlim": (0, 300),
        "steady_t": 100.0,
        "win_us": 8.0,
        "runs": [
            ("nist_amb2022_scan_300us_D15_p1a_recfix_diag.csv", "P1-A + RecFix", "#64748b", "--"),
            ("nist_amb2022_scan_300us_D15_p1b_recfix_diag.csv", "+P1-B", "#2563eb", "-"),
            ("nist_amb2022_scan_300us_D15_p1b_muT_diag.csv", "+P1-B + μ(T)", "#059669", "-"),
        ],
    },
    {
        "title": "深陡锁孔 Ti64 D70_k515 (单因素演进)",
        "xlim": (0, 300),
        "steady_t": 100.0,
        "win_us": 8.0,
        "runs": [
            ("nist_amb2022_scan_300us_D15_p1a_recfix_D70_k515_diag.csv", "P1-A + RecFix", "#64748b", "--"),
            ("nist_amb2022_scan_300us_D15_p1b_recfix_D70_k515_diag.csv", "+P1-B", "#2563eb", "-"),
            ("nist_amb2022_scan_300us_D15_p1b_muT_D70_k515_diag.csv", "+P1-B + μ(T)", "#059669", "-"),
        ],
    },
    {
        "title": "真 122.5 μm 完整 v6 光学/羽流对比",
        "xlim": (0, 300),
        "steady_t": 100.0,
        "win_us": 8.0,
        "runs": [
            ("v6_D122_k515_diag.csv", "v6_k515 (常数 k)", "#64748b", "--"),
            ("v6_D122_t3200_plume_diag.csv", "v6_t3200 + 羽流", "#059669", "-"),
            ("v6_D122_t2600_diag.csv", "v6_t2600 (高温光学)", "#d97706", "-"),
        ],
    },
]


def main():
    print(f"{'Run':48s} | {'N':4s} | {'u_liq med':9s} {'p95':6s} {'max':6s} | {'u_max med':9s} {'p95':6s} {'max':6s}")
    print("-" * 106)

    fig, axes = plt.subplots(2, 4, figsize=(18.8, 8.3), dpi=220)
    fig.patch.set_facecolor("white")

    for col, grp in enumerate(GROUPS):
        ax_liq = axes[0, col]
        ax_all = axes[1, col]
        steady_t = grp["steady_t"]
        win_us = grp["win_us"]

        for fname, label, color, ls in grp["runs"]:
            t, ul, ug, um = load_diag(fname)
            m = t >= steady_t
            ul_med, ul_p95, ul_max = np.median(ul[m]), np.percentile(ul[m], 95), ul.max()
            um_med, um_p95, um_max = np.median(um[m]), np.percentile(um[m], 95), um.max()
            print(
                f"{fname.replace('_diag.csv', ''):48s} | {len(t):4d} | "
                f"{ul_med:9.2f} {ul_p95:6.2f} {ul_max:6.2f} | "
                f"{um_med:9.2f} {um_p95:6.2f} {um_max:6.2f}"
            )

            ul_sm = smooth_moving_avg(t, ul, win_us=win_us)
            um_sm = smooth_moving_avg(t, um, win_us=win_us)

            # Row 0: Liquid max velocity
            ax_liq.plot(t, ul, color=color, alpha=0.18, lw=0.8)
            ax_liq.plot(
                t, ul_sm, color=color, ls=ls, lw=1.9,
                label=f"{label}  (中位 {ul_med:.1f} / 峰 {ul_max:.1f})"
            )

            # Row 1: Global / Gas max velocity
            ax_all.plot(t, um, color=color, alpha=0.18, lw=0.8)
            ax_all.plot(
                t, um_sm, color=color, ls=ls, lw=1.9,
                label=f"{label}  (中位 {um_med:.1f} / 峰 {um_max:.1f})"
            )

        ax_liq.set_title(grp["title"], fontsize=11.0, fontweight="bold", color="#0f172a", pad=8)
        ax_liq.set_xlim(*grp["xlim"])
        ax_all.set_xlim(*grp["xlim"])
        ax_all.set_xlabel("激光作用时间 t [μs]", fontsize=9.8, color="#1e293b")

        # Smart y-limits so all raw spikes + legend have clean headroom
        if col == 0:
            ax_liq.set_ylim(0, 12)
            ax_all.set_ylim(0, 18)
        elif col == 1:
            ax_liq.set_ylim(0, 32)
            ax_all.set_ylim(0, 108)
        elif col == 2:
            ax_liq.set_ylim(0, 78)
            ax_all.set_ylim(0, 175)
        else:
            ax_liq.set_ylim(0, 48)
            ax_all.set_ylim(0, 112)

        for ax in (ax_liq, ax_all):
            ax.grid(True, linestyle=":", linewidth=0.65, color="#cbd5e1", alpha=0.9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=8.8, colors="#334155")
            ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cbd5e1")

    axes[0, 0].set_ylabel("液相最大流速  $u_{\\mathrm{liq,max}}$  [m/s]", fontsize=10.5, fontweight="bold", color="#0f172a")
    axes[1, 0].set_ylabel("全场/气相最大流速  $u_{\\mathrm{max}}$  [m/s]", fontsize=10.5, fontweight="bold", color="#0f172a")

    fig.suptitle(
        "3D PLIC-VOF GPU-Resident LPBF 求解器全流态最大流速时间演化对比（浅线：瞬时采样；实线：窗口滑动均值；均远低于熔断阈值 150 / 250 m/s）",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955], w_pad=1.6, h_pad=1.8)

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    os.makedirs(os.path.dirname(ARTIFACT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    fig.savefig(ARTIFACT_PNG, dpi=220)
    plt.close(fig)
    print(f"\nSAVED: {OUT_PNG}")
    print(f"SAVED: {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
