"""1:1 physical-aspect comparison of Bayat 2019 P170:
Two-Phase (Job 2278588) vs Single-Phase Free-Surface Void (Job 2280264) vs KU Leuven Experimental Truth.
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


def load_csv(p: Path):
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    return {
        "t": np.array([float(r["t_us"]) for r in rows]),
        "kh": np.array([float(r["keyhole_depth_um"]) for r in rows]),
        "d": np.array([float(r["melt_depth_um"]) for r in rows]),
        "w": np.array([float(r["melt_width_um"]) for r in rows]),
        "eta": np.array([float(r["eta_eff"]) * 100.0 for r in rows]),
        "dt": np.array([float(r["dt_s"]) * 1e9 for r in rows]),
    }


def main() -> int:
    tp_dir = ROOT / "runs/bayat2019_p170_6um"
    sp_dir = ROOT / "runs/bayat2019_p170_spvoid_6um"
    tp_vtks = sorted((tp_dir / "vtk").glob("frame_*.vtk"))
    sp_vtks = sorted((sp_dir / "vtk").glob("frame_*.vtk"))

    d_tp_m = aud.load_legacy_vtk_structured_points(tp_vtks[0])
    d_tp_e = aud.load_legacy_vtk_structured_points(tp_vtks[-1])
    d_sp_m = aud.load_legacy_vtk_structured_points(sp_vtks[0])
    d_sp_e = aud.load_legacy_vtk_structured_points(sp_vtks[-1])

    tp_c = load_csv(tp_dir / "bayat2019_p170_6um_diag.csv")
    sp_c = load_csv(sp_dir / "bayat2019_p170_spvoid_6um_diag.csv")

    dx = d_sp_m["dx"] * 1e6  # 6.0 um
    nx, ny, nz = d_sp_m["scalars"]["phi"].shape
    z_sub = 70 * dx  # 420 um
    xs = np.arange(nx) * dx
    zs = np.arange(nz) * dx - z_sub  # Z=0 is substrate top

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16.5, 11.8), dpi=160, facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.05, 0.95], hspace=0.38, wspace=0.22)

    # Row 0: Mid-scan steady-state X-Z symmetry slice (j=0), 1:1 physical aspect
    for col, (dat, f_name, title_txt) in enumerate([
        (d_tp_m, tp_vtks[0].name, "旧两相版 2278588 (稳态中段, j=0 对称面)\n1:1 比例 | 白线=T_liq 1928 K | 黑线=φ=0.5"),
        (d_sp_m, sp_vtks[0].name, "新单相 Void 2280264 (稳态中段, j=0 对称面)\n1:1 比例 | 匙孔更深 (+26 μm)、更窄 (-21 μm)"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        p4 = up4(dat["scalars"]["phi"][:, 0, :].T)
        T4 = up4(dat["scalars"]["temperature_K"][:, 0, :].T)
        xs4 = np.linspace(xs[0], xs[-1], p4.shape[1])
        zs4 = np.linspace(zs[0], zs[-1], p4.shape[0])
        ax.set_facecolor("#eef2f7")
        im = ax.imshow(np.ma.masked_where(p4 < 0.5, T4), origin="lower",
                       extent=[xs[0], xs[-1], zs[0], zs[-1]],
                       cmap="turbo", vmin=300, vmax=3600, aspect="equal", interpolation="bilinear")
        ax.contour(xs4, zs4, p4, levels=[0.5], colors="black", linewidths=1.2)
        ax.contour(xs4, zs4, T4, levels=[1928.15], colors="white", linewidths=1.3)
        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax.axhline(-322.0, color="#ef4444", ls="--", lw=1.2, label="Bayat 实测熔深 (-322 μm)")
        ax.set_xlim(60, 900); ax.set_ylim(-350, 90)
        ax.set_title(f"{title_txt} ({f_name})", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("X [μm]"); ax.set_ylabel("Z [μm]")
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.85)
        plt.colorbar(im, ax=ax, fraction=0.025, pad=0.015, label="T [K]")

    # Row 1: Final solidified X-Z symmetry slice (j=0) + zoomed view comparison
    for col, (dat, f_name, title_txt) in enumerate([
        (d_tp_e, tp_vtks[-1].name, "旧两相版 2278588 (终态 t=1.90 ms, j=0 对称面)\n201 闭孔 (0.257%, 最大 36.1 μm)"),
        (d_sp_e, sp_vtks[-1].name, "新单相 Void 2280264 (终态 t=1.90 ms, j=0 对称面)\n闭孔体积 -33.3% (0.169%, 内部气泡明显减少)"),
    ]):
        ax = fig.add_subplot(gs[1, col])
        p4 = up4(dat["scalars"]["phi"][:, 0, :].T)
        T4 = up4(dat["scalars"]["temperature_K"][:, 0, :].T)
        xs4 = np.linspace(xs[0], xs[-1], p4.shape[1])
        zs4 = np.linspace(zs[0], zs[-1], p4.shape[0])
        ax.set_facecolor("#eef2f7")
        im = ax.imshow(np.ma.masked_where(p4 < 0.5, T4), origin="lower",
                       extent=[xs[0], xs[-1], zs[0], zs[-1]],
                       cmap="turbo", vmin=300, vmax=2200, aspect="equal", interpolation="bilinear")
        ax.contour(xs4, zs4, p4, levels=[0.5], colors="black", linewidths=1.2)
        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax.axhline(-322.0, color="#ef4444", ls="--", lw=1.2, label="Bayat 实测熔深 (-322 μm)")
        ax.set_xlim(60, 900); ax.set_ylim(-350, 90)
        ax.set_title(f"{title_txt} ({f_name})", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("X [μm]"); ax.set_ylabel("Z [μm]")
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.85)
        plt.colorbar(im, ax=ax, fraction=0.025, pad=0.015, label="T [K]")

    # Row 2 Left: Melt depth & Keyhole depth vs time
    ax2 = fig.add_subplot(gs[2, 0])
    ax2.plot(tp_c["t"], tp_c["d"], color="#64748b", lw=1.8, label="两相 2278588 — 熔深 D (均值 168 μm)")
    ax2.plot(tp_c["t"], tp_c["kh"], color="#94a3b8", lw=1.2, ls="--", label="两相 2278588 — 匙孔 KH (均值 153 μm)")
    ax2.plot(sp_c["t"], sp_c["d"], color="#dc2626", lw=2.2, label="单相 Void 2280264 — 熔深 D (均值 196 μm)")
    ax2.plot(sp_c["t"], sp_c["kh"], color="#f97316", lw=1.5, ls="--", label="单相 Void 2280264 — 匙孔 KH (均值 179 μm)")
    ax2.axhline(322.0, color="#1d4ed8", ls="-.", lw=1.6, label="KU Leuven 实测熔深 322 μm")
    ax2.axvline(1440.0, color="gray", ls=":", lw=1.2, label="关光 1440 μs")
    ax2.set_xlim(0, 1900); ax2.set_ylim(0, 360)
    ax2.set_xlabel("时间 t [μs]"); ax2.set_ylabel("深度 [μm]")
    ax2.set_title("熔深 D 与匙孔深度 KH 演化（单相明显更深且稳定）", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.0, ncol=2)

    # Row 2 Right: Melt width W & Time step dt comparison
    ax3 = fig.add_subplot(gs[2, 1])
    ax3.plot(tp_c["t"], tp_c["w"], color="#64748b", lw=1.8, label="两相 2278588 — 熔宽 W (均值 172 μm)")
    ax3.plot(sp_c["t"], sp_c["w"], color="#059669", lw=2.2, label="单相 Void 2280264 — 熔宽 W (均值 151 μm)")
    ax3.axhline(115.2, color="#1d4ed8", ls="-.", lw=1.6, label="KU Leuven 实测熔宽 115.2 μm")
    ax3.axvline(1440.0, color="gray", ls=":", lw=1.2)
    ax3.set_xlim(0, 1900); ax3.set_ylim(0, 260)
    ax3.set_xlabel("时间 t [μs]"); ax3.set_ylabel("熔宽 W [μm]", color="#059669")
    ax3.grid(alpha=0.25)

    ax3_r = ax3.twinx()
    ax3_r.plot(tp_c["t"], tp_c["dt"], color="#94a3b8", lw=1.0, alpha=0.65, label="两相 dt (中位 35.9 ns)")
    ax3_r.plot(sp_c["t"], sp_c["dt"], color="#7c3aed", lw=1.1, alpha=0.75, label="单相 dt (中位 106.8 ns)")
    ax3_r.set_ylabel("时间步 dt [ns]", color="#7c3aed")
    ax3_r.set_ylim(0, 280)
    ax3.set_title("熔宽 W 收窄 + 时间步 dt 放大 3.0×（提速 2.56×）", fontsize=11, fontweight="bold")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_r.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.0, ncol=2)

    fig.suptitle("Bayat 2019 P170 (170 W, 500 mm/s, r_b=25 μm) — 单相 Void 2280264 vs 旧两相 2278588 (1:1 比例)",
                 fontsize=13.5, fontweight="bold", y=0.985)
    out_png = ROOT / "reports/bayat_p170_spvoid_vs_twophase.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved ->", out_png, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
