"""Side-by-side rainbow-temperature 1:1 comparison:
GOLDEN 2270426 (freeze=ON) vs NOFREEZE 2275024 (freeze=OFF) at t = 500 us.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from audit_flow3d_benchmark import (
    X_OFFSET_UM,
    Y_OFFSET_UM,
    Z_OFFSET_UM,
    load_legacy_vtk_structured_points as L,
)


ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _up(a: np.ndarray, s: int = 4, sig: float = 0.42) -> np.ndarray:
    return gaussian_filter(zoom(a.astype(np.float64), float(s), order=1, mode="nearest"), sigma=sig * s, mode="nearest")


def _top_surface(phi: np.ndarray, T: np.ndarray, dx: float):
    nx, ny, nz = phi.shape
    z_top = np.full((nx, ny), -Z_OFFSET_UM, dtype=np.float64)
    t_top = np.full((nx, ny), 300.0, dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            ks = np.where(phi[i, j, :] >= 0.5)[0]
            if ks.size > 0:
                k = int(ks[-1])
                z_top[i, j] = (k + 1) * dx - Z_OFFSET_UM
                t_top[i, j] = float(T[i, j, k])
    return z_top, t_top


def main() -> int:
    d_old = L(ROOT / "runs" / "flow3d_tc4_s3_golden_500us" / "vtk" / "frame_07704.vtk")
    d_new = L(ROOT / "runs" / "flow3d_tc4_s3_nofreeze_500us" / "vtk" / "frame_07865.vtk")

    nx, ny, nz = d_old["nx"], d_old["ny"], d_old["nz"]
    dx = d_old["dx"] * 1e6
    xf = (np.arange(nx) + 0.5) * dx - X_OFFSET_UM
    yf = (np.arange(ny) + 0.5) * dx - Y_OFFSET_UM
    zf = (np.arange(nz) + 0.5) * dx - Z_OFFSET_UM
    j_sl = int(np.argmin(np.abs(yf - (-100.0))))

    fig, axes = plt.subplots(3, 2, figsize=(13.8, 10.4), dpi=165)

    for col, (lbl, d) in enumerate([
        ("修复前 GOLDEN 2270426 (freeze=ON · 漏粉 -18.7% / 漏能 -28.1%)", d_old),
        ("修复后 NOFREEZE 2275024 (freeze=OFF · 粉层 +0.34% / 能量 -2.5%)", d_new),
    ]):
        phi = d["scalars"]["phi"]
        T = d["scalars"]["temperature_K"]
        z_top, t_top = _top_surface(phi, T, dx)

        # Row 0: Top-down surface height (RdYlBu_r, 1:1)
        ax = axes[0, col]
        im0 = ax.imshow(
            z_top.T, origin="lower", extent=[xf[0], xf[-1], yf[0], yf[-1]],
            cmap="RdYlBu_r", vmin=-45.0, vmax=80.0, aspect="equal",
        )
        ax.contour(xf, yf, t_top.T, levels=[1928.15], colors="black", linewidths=1.3)
        ax.set_ylim(-230, 80)
        ax.set_title(f"{lbl}\n俯视表面高度 Z_top (1:1, 黑线 T_liq)", fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Y [um]")
        fig.colorbar(im0, ax=ax, fraction=0.030, pad=0.02, label="Z_top [um]")

        # Row 1: Longitudinal X-Z slice @ Y = -99 um (Rainbow turbo, 1:1 + 4x smooth)
        ax = axes[1, col]
        phi_u = _up(phi[:, j_sl, :])
        T_u = _up(T[:, j_sl, :], sig=0.32)
        x_u = np.linspace(xf[0], xf[-1], phi_u.shape[0])
        z_u = np.linspace(zf[0], zf[-1], phi_u.shape[1])
        T_m = np.where(phi_u >= 0.45, T_u, np.nan)
        ax.set_facecolor("#f1f5f9")
        im1 = ax.imshow(
            T_m.T, origin="lower", extent=[xf[0], xf[-1], zf[0], zf[-1]],
            cmap="turbo", vmin=300.0, vmax=3800.0, aspect="equal",
        )
        ax.contour(x_u, z_u, phi_u.T, levels=[0.5], colors="black", linewidths=1.0)
        T_met = np.where(phi_u >= 0.48, T_u, 300.0)
        ax.contour(x_u, z_u, T_met.T, levels=[1928.15], colors="white", linewidths=1.3)
        ax.axhline(0.0, color="gray", ls=":", lw=0.9)
        ax.set_xlim(50, 880)
        ax.set_ylim(-100, 85)
        ax.set_title("Y = -99 um 纵剖面彩虹温度场 (1:1, 白线 T_liq, 观察熔道饱满度)", fontsize=9.4, fontweight="bold")
        ax.set_xlabel("X [um]")
        ax.set_ylabel("Z [um]")
        fig.colorbar(im1, ax=ax, fraction=0.032, pad=0.02, label="T [K]")

    # Row 2 Left: Conservation bar chart
    ax = axes[2, 0]
    cats = ["全域总质量\n漂移 |ΔV/V|", "粉层(Z≥0)\n体积流失", "ROI 内金属\n体积流失", "全局能量账本\n残差 |ΔE/E|"]
    x = np.arange(len(cats))
    w = 0.35
    v_old = [3.18, 18.73, 7.76, 28.13]
    v_new = [0.19,  0.34, 1.42,  2.49]
    ax.bar(x - w/2, v_old, w, color="#e45756", label="修复前 (freeze=ON)")
    ax.bar(x + w/2, v_new, w, color="#10b981", label="修复后 (freeze=OFF)")
    for i, (vo, vn) in enumerate(zip(v_old, v_new)):
        ax.text(i - w/2, vo + 0.6, f"{vo:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#b91c1c")
        ax.text(i + w/2, vn + 0.6, f"{vn:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#047857")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("守恒误差 [%] (越低越好)")
    ax.set_ylim(0, 33)
    ax.set_title("P0 质量与能量守恒闭环对比 (500 us)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Row 2 Right: Cross-section X = 497 um comparison (track 1 bead fullness!)
    ax = axes[2, 1]
    i_sl = int(np.argmin(np.abs(xf - 497.0)))
    for lbl_c, d_c, col_c, ls_c in [
        ("修复前 (freeze=ON, 熔道被吃瘪)", d_old, "#e45756", "--"),
        ("修复后 (freeze=OFF, 熔道饱满隆起)", d_new, "#10b981", "-"),
    ]:
        phi_yz = _up(d_c["scalars"]["phi"][i_sl, :, :])
        y_u = np.linspace(yf[0], yf[-1], phi_yz.shape[0])
        z_u = np.linspace(zf[0], zf[-1], phi_yz.shape[1])
        cs = ax.contour(y_u, z_u, phi_yz.T, levels=[0.5], colors=col_c, linestyles=ls_c, linewidths=2.0)
        ax.plot([], [], color=col_c, ls=ls_c, lw=2.2, label=lbl_c)
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlim(-220, 40)
    ax.set_ylim(-80, 75)
    ax.set_aspect("equal")
    ax.set_xlabel("Y [um]")
    ax.set_ylabel("Z [um]")
    ax.set_title("X = 497 um 横截面自由表面轮廓叠加 (1:1 真实比例)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(alpha=0.25)

    fig.suptitle("P0 质量/能量守恒修复 A/B 实测对比：关闭粉床 freeze_solid_surface (t = 500 us)", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    out_png = ROOT / "reports" / "nofreeze_vs_golden_500us_ab.png"
    fig.savefig(out_png, dpi=165)
    plt.close(fig)
    print(f"Saved -> {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
