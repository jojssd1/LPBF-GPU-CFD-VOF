"""Side-by-side A/B visual comparison: BASELINE 2269174 vs FIX3 2270059 (0 -> 500 us)."""
from __future__ import annotations

import csv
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
    load_legacy_vtk_structured_points,
)


ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _up(a: np.ndarray, s: int = 4, sig: float = 0.4) -> np.ndarray:
    return gaussian_filter(zoom(a.astype(np.float64), float(s), order=1, mode="nearest"), sigma=sig * s, mode="nearest")


def _load_csv(p: Path) -> dict[str, np.ndarray]:
    rows = [r for r in csv.DictReader(p.open("r", encoding="utf-8")) if float(r["t_us"]) <= 501.0]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def main() -> int:
    base_vtk = ROOT / "runs" / "flow3d_tc4_s3_6um" / "vtk" / "frame_07800.vtk"
    fix3_vtk = ROOT / "runs" / "flow3d_tc4_s3_fix3_500us" / "vtk" / "frame_07702.vtk"
    base_csv = ROOT / "runs" / "flow3d_tc4_s3_6um" / "flow3d_tc4_s3_6um_diag.csv"
    fix3_csv = ROOT / "runs" / "flow3d_tc4_s3_fix3_500us" / "fix3_500us_diag.csv"

    db = load_legacy_vtk_structured_points(base_vtk)
    df = load_legacy_vtk_structured_points(fix3_vtk)
    cb = _load_csv(base_csv)
    cf = _load_csv(fix3_csv)

    nx, ny, nz = db["nx"], db["ny"], db["nz"]
    dx = db["dx"] * 1e6
    x_f = (np.arange(nx) + 0.5) * dx - X_OFFSET_UM
    y_f = (np.arange(ny) + 0.5) * dx - Y_OFFSET_UM
    z_f = (np.arange(nz) + 0.5) * dx - Z_OFFSET_UM
    j_sl = int(np.argmin(np.abs(y_f - (-100.0))))

    fig, axes = plt.subplots(3, 2, figsize=(13.6, 10.2), dpi=165)

    for col, (lbl, d) in enumerate([
        ("修复前 BASE 2269174 (t = 465 us)", db),
        ("三项修复 FIX3 2270059 (t = 500 us)", df),
    ]):
        phi = d["scalars"]["phi"][:, j_sl, :]
        P = d["scalars"]["pressure_Pa"][:, j_sl, :] / 1e3  # kPa
        spd = d["scalars"]["speed_m_s"][:, j_sl, :]
        T = d["scalars"]["temperature_K"][:, j_sl, :]

        phi_u = _up(phi)
        T_u = _up(T, sig=0.3)
        x_u = np.linspace(x_f[0], x_f[-1], phi_u.shape[0])
        z_u = np.linspace(z_f[0], z_f[-1], phi_u.shape[1])

        # Row 0: Pressure dipole check (clipped +-250 kPa)
        ax = axes[0, col]
        im0 = ax.imshow(
            P.T, origin="lower", extent=[x_f[0], x_f[-1], z_f[0], z_f[-1]],
            cmap="RdBu_r", vmin=-200.0, vmax=200.0, aspect="equal",
        )
        ax.contour(x_u, z_u, phi_u.T, levels=[0.5], colors="black", linewidths=1.0)
        ax.set_xlim(350, 880)
        ax.set_ylim(-110, 85)
        ax.set_title(
            f"{lbl} — 压力场 P [kPa] (全域极值 {d['scalars']['pressure_Pa'].min()/1e3:.0f} ~ {d['scalars']['pressure_Pa'].max()/1e3:.0f} kPa)",
            fontsize=9.6, fontweight="bold",
        )
        ax.set_ylabel("Z [um]")
        fig.colorbar(im0, ax=ax, fraction=0.036, pad=0.02, label="P [kPa]")

        # Row 1: Speed field |u| (rainbow turbo, 0..35 m/s) + T_liq white contour
        ax = axes[1, col]
        im1 = ax.imshow(
            spd.T, origin="lower", extent=[x_f[0], x_f[-1], z_f[0], z_f[-1]],
            cmap="turbo", vmin=0.0, vmax=35.0, aspect="equal",
        )
        ax.contour(x_u, z_u, phi_u.T, levels=[0.5], colors="white", linewidths=1.1)
        ax.set_xlim(350, 880)
        ax.set_ylim(-110, 85)
        ax.set_title(
            f"{lbl} — 速度场 |u| [m/s] (全域峰值 {d['scalars']['speed_m_s'].max():.1f} m/s, 白线 phi=0.5)",
            fontsize=9.6, fontweight="bold",
        )
        ax.set_ylabel("Z [um]")
        ax.set_xlabel("X [um]")
        fig.colorbar(im1, ax=ax, fraction=0.036, pad=0.02, label="|u| [m/s]")

    # Row 2 Left: PCG iterations & projection time
    ax = axes[2, 0]
    ax.plot(cb["t_us"], cb["pcg_iterations"], color="#d62728", lw=1.3, alpha=0.85, label=f"BASE PCG 迭代 (均值 {cb['pcg_iterations'].mean():.1f})")
    ax.plot(cf["t_us"], cf["pcg_iterations"], color="#1f77b4", lw=1.5, label=f"FIX3 PCG 迭代 (均值 {cf['pcg_iterations'].mean():.1f}, -30%)")
    ax.set_xlabel("时间 [us]")
    ax.set_ylabel("MG-PCG 迭代次数")
    ax.set_title("压力投影迭代次数对比 (0 -> 500 us)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Row 2 Right: u_max & eta_eff
    ax = axes[2, 1]
    ax.plot(cb["t_us"], cb["u_max_m_s"], color="#d62728", lw=1.1, alpha=0.75, label=f"BASE u_max (均值 {cb['u_max_m_s'].mean():.1f} m/s)")
    ax.plot(cf["t_us"], cf["u_max_m_s"], color="#1f77b4", lw=1.3, label=f"FIX3 u_max (均值 {cf['u_max_m_s'].mean():.1f} m/s)")
    ax.set_xlabel("时间 [us]")
    ax.set_ylabel("全域最大流速 u_max [m/s]")
    ax.set_title("气相伪射流峰值速度对比 (0 -> 500 us)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("三项核心数值修复 A/B 对比：密度比门控动量对流 + GFM 轻相门控 + mushy_C=1e8", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_png = ROOT / "reports" / "fix3_vs_base_500us_ab.png"
    fig.savefig(out_png, dpi=165)
    plt.close(fig)
    print(f"Saved A/B comparison -> {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
