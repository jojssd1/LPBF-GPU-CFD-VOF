#!/usr/bin/env python3
"""Plot 0-300 us metal vs apparent integrating-sphere absorptivity sweep against NIST A-AMB2022-01."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
NIST_CSV = ROOT / "data" / "nist_amb2022" / "Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv"
SWEEP_JSON = ROOT / "runs" / "raytrace_diag" / "apparent_plume_sweep_0_300us.json"
OUT_PNG = ROOT / "reports" / "apparent_plume_nist_comparison.png"
ASSET_PNG = Path(r"C:\Users\user\.gemini\antigravity\brain\51961e2c-4386-445b-bb00-517ea4ebdb9c\assets\apparent_plume_nist_comparison.png")


def load_nist():
    t, p_in, p_abs = [], [], []
    with NIST_CSV.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                tv = float(row["Time"])
                pi = float(row["InputLaser"])
                pa = float(row["AbsoluteAbsorption"])
            except ValueError:
                continue
            if pi > 10.0:
                t.append(tv)
                p_in.append(pi)
                p_abs.append(pa)
    t = np.array(t)
    p_in = np.array(p_in)
    p_abs = np.array(p_abs)
    t_us = (t - t[0]) * 1e6
    eta = p_abs / np.maximum(p_in, 1e-9)
    bins = np.arange(0.0, 315.0, 5.0)
    tb, eb, sb = [], [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (t_us >= b0) & (t_us < b1)
        if m.any():
            tb.append(0.5 * (b0 + b1))
            eb.append(float(np.mean(eta[m])))
            sb.append(float(np.std(eta[m])))
    return np.array(tb), np.array(eb), np.array(sb)


def main():
    tn, en, sn = load_nist()
    data = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=220)
    fig.patch.set_facecolor("white")

    # ---- Left panel: NIST vs Metal & Apparent Absorptivity ----
    ax1.fill_between(tn, en - sn, en + sn, color="#93c5fd", alpha=0.35, label="NIST A-AMB2022-01 (±1σ)")
    ax1.plot(tn, en, color="#1d4ed8", lw=2.3, label="NIST 积分球实测 (稳态 0.699)")

    styles = [
        ("plume_2500_T3000", "2500 $\\mathrm{m}^{-1}$, T>3000K (当前基线)", "#64748b", "--", "o"),
        ("plume_2500_T1500", "2500 $\\mathrm{m}^{-1}$, T>1500K (表观)", "#059669", "-.", "s"),
        ("plume_5000_T1500", "5000 $\\mathrm{m}^{-1}$, T>1500K (表观)", "#dc2626", "-", "^"),
        ("plume_8000_T1500", "8000 $\\mathrm{m}^{-1}$, T>1500K (表观)", "#d97706", ":", "d"),
    ]
    # Also plot metal baseline (2500, 3000K)
    r0 = data["plume_2500_T3000"]
    t0 = np.array([r["t_us"] for r in r0])
    m0 = np.array([r["eta_metal"] for r in r0])
    ax1.plot(t0, m0, color="#334155", lw=1.6, ls=":", label=f"基线金属净吸收 η_metal (稳态 {m0[t0>=150].mean():.3f})")

    for key, lbl, col, ls, mk in styles:
        rows = data[key]
        ts = np.array([r["t_us"] for r in rows])
        ea = np.array([r["eta_apparent"] for r in rows])
        st_val = ea[ts >= 150.0].mean()
        ax1.plot(ts, ea, color=col, lw=2.0, ls=ls, marker=mk, markersize=4.2, label=f"{lbl} (稳态 {st_val:.3f})")

    ax1.axhline(0.553, color="#7c3aed", ls="--", lw=1.1, alpha=0.8)
    ax1.text(8, 0.562, "纯高斯 122.5 μm 几何硬上界 (0.553)", fontsize=8.0, color="#6d28d9", fontweight="bold")
    ax1.set_xlim(0, 305)
    ax1.set_ylim(0.20, 0.85)
    ax1.set_xlabel("激光作用时间 t [μs]", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("有效 / 表观吸收率 η", fontsize=9.8, fontweight="bold")
    ax1.set_title("真 122.5 μm 大光斑：金属净吸收 vs 积分球表观吸收（含出射羽流）", fontsize=10.6, fontweight="bold", color="#0f172a", pad=8)
    ax1.grid(True, ls=":", color="#cbd5e1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

    # ---- Right panel: Stacked decomposition for plume_5000_T1500 ----
    r5 = data["plume_5000_T1500"]
    t5 = np.array([r["t_us"] for r in r5])
    b1 = np.array([r["eta_b1"] for r in r5])
    bm = np.array([r["eta_multi"] for r in r5])
    pe = np.array([r["plume_esc_pct"] / 100.0 for r in r5])

    ax2.stackplot(
        t5, b1, bm, pe,
        labels=[
            f"首次反射+入射羽流 $\\eta_1$ (稳态 {b1[t5>=150].mean():.3f})",
            f"多次反射+孔内羽流 $\\eta_{{2+}}$ (稳态 {bm[t5>=150].mean():.3f})",
            f"出射逃逸羽流衰减 $\\Delta\\eta_{{\\mathrm{{esc}}}}$ (稳态 +{pe[t5>=150].mean()*100:.1f} pp)",
        ],
        colors=["#3b82f6", "#0ea5e9", "#f97316"],
        alpha=0.78,
    )
    ax2.plot(tn, en, color="#0f172a", lw=2.2, label="NIST 积分球实测")
    ax2.plot(t5, b1 + bm, color="#1e3a8a", lw=1.6, ls="--", label="金属实际热沉积 η_metal (守恒不变)")
    ax2.set_xlim(0, 305)
    ax2.set_ylim(0.0, 0.85)
    ax2.set_xlabel("激光作用时间 t [μs]", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("吸收率分量贡献", fontsize=9.8, fontweight="bold")
    ax2.set_title("5000 $\\mathrm{m}^{-1}$ / T>1500K 能量构成拆解（金属沉积 vs 出射羽流表观项）", fontsize=10.6, fontweight="bold", color="#0f172a", pad=8)
    ax2.grid(True, ls=":", color="#cbd5e1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

    fig.suptitle(
        "NIST A-AMB2022-01 (D = 122.5 μm)：出射羽流表观吸收率诊断与分量拆解（0–300 μs 全序列）",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.0)
    for out_p in (OUT_PNG, ASSET_PNG):
        fig.savefig(out_p, dpi=220)
    plt.close(fig)
    print("PLOTTED_APPARENT_PLUME")


if __name__ == "__main__":
    main()
