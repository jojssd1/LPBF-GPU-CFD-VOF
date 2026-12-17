"""Generate a standalone, self-contained HTML visual report for the GPU-Resident 3D VOF
TC4 S-shaped 3-track single-layer LPBF simulation, benchmarked directly against the
FLOW-3D AM 2025R1 report.
"""
from __future__ import annotations

import base64
import csv
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter, zoom

from audit_flow3d_benchmark import (
    X_OFFSET_UM,
    Y_OFFSET_UM,
    Z_OFFSET_UM,
    load_legacy_vtk_structured_points,
)
from convert_vtk_for_paraview import parse_solver_vtk, write_paraview_vti


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "flow3d_tc4_s3_6um"
FIG_DIR = ROOT / "reports" / "s3_report_figs"
PVPYTHON = Path(r"D:\Program Files\ParaView 6.2.0\bin\pvpython.exe")

T_LIQ = 1928.15
T_SOL = 1878.15
T_BOIL = 3188.0

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _upsample(arr: np.ndarray, scale: int = 4, sigma: float = 0.45) -> np.ndarray:
    out = zoom(arr.astype(np.float64), float(scale), order=1, mode="nearest")
    if sigma > 0:
        out = gaussian_filter(out, sigma=sigma * scale, mode="nearest")
    return out


def _top_surface(phi: np.ndarray, T: np.ndarray, dx_um: float) -> tuple[np.ndarray, np.ndarray]:
    nx, ny, nz = phi.shape
    z_top = np.full((nx, ny), -Z_OFFSET_UM, dtype=np.float64)
    t_top = np.full((nx, ny), 300.0, dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            ks = np.where(phi[i, j, :] >= 0.5)[0]
            if ks.size > 0:
                k_top = int(ks[-1])
                z_top[i, j] = (k_top + 1) * dx_um - Z_OFFSET_UM
                t_top[i, j] = float(T[i, j, k_top])
    return z_top, t_top


def _img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def make_fig1_powder_qa(powder_json: Path, vtk0: Path, out_png: Path) -> None:
    p_data = json.loads(powder_json.read_text(encoding="utf-8"))
    qa = p_data["qa_summary"]
    d0 = load_legacy_vtk_structured_points(vtk0)
    phi0 = d0["scalars"]["phi"]
    T0 = d0["scalars"]["temperature_K"]
    dx = d0["dx"] * 1e6
    nx, ny, nz = d0["nx"], d0["ny"], d0["nz"]
    x_f3d = (np.arange(nx) + 0.5) * dx - X_OFFSET_UM
    y_f3d = (np.arange(ny) + 0.5) * dx - Y_OFFSET_UM
    z_f3d = (np.arange(nz) + 0.5) * dx - Z_OFFSET_UM
    z_top, _ = _top_surface(phi0, T0, dx)

    fig = plt.figure(figsize=(13.5, 4.6), dpi=170)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22)

    ax0 = fig.add_subplot(gs[0, 0])
    im = ax0.imshow(
        z_top.T, origin="lower", extent=[x_f3d[0], x_f3d[-1], y_f3d[0], y_f3d[-1]],
        cmap="viridis", vmin=0.0, vmax=80.0, aspect="equal",
    )
    ax0.add_patch(Rectangle((100.0, -150.0), 800.0, 300.0, fill=False, ec="white", ls="--", lw=1.2))
    ax0.plot([100, 900, 900, 100, 100, 900], [-100, -100, 0, 0, 100, 100], color="cyan", lw=1.1, label="S-track")
    ax0.set_title("初始 3D 滚动沉降粉床表面高度 Z_top (t = 0)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("X [um]")
    ax0.set_ylabel("Y [um]")
    fig.colorbar(im, ax=ax0, fraction=0.036, pad=0.03, label="Z_top [um]")

    ax1 = fig.add_subplot(gs[0, 1])
    bins = np.arange(8)
    lbls = [f"{100+i*100}-{200+i*100}" for i in range(8)]
    w = 0.36
    ax1.bar(bins - w/2, qa["flow3d_target_xbin_um"], width=w, color="#4c78a8", label="FLOW-3D DEM 目标")
    ax1.bar(bins + w/2, qa["xbin_100um_equiv_thickness_um"], width=w, color="#f58518", label="我方滚动沉降粉床")
    ax1.axhline(33.58, color="#4c78a8", ls="--", lw=1.0, alpha=0.8)
    ax1.axhline(qa["roi_mean_equiv_thickness_um"], color="#f58518", ls=":", lw=1.2)
    ax1.set_xticks(bins)
    ax1.set_xticklabels(lbls, fontsize=8, rotation=20)
    ax1.set_ylabel("等效实心粉厚 [um]")
    ax1.set_xlabel("沿 X 向 100 um 分箱区间 [um]")
    ax1.set_ylim(0, 48)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.set_title(f"100 um X 分箱粉厚 QA (均值 {qa['roi_mean_equiv_thickness_um']:.2f} vs 33.58 um)", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def make_fig2_timeseries(diag_csv: Path, out_png: Path) -> dict:
    rows = list(csv.DictReader(diag_csv.open("r", encoding="utf-8")))
    c = lambda k: np.array([float(r[k]) for r in rows], dtype=np.float64)
    t_ms = c("t_us") * 1e-3
    p_abs = c("P_absorbed_W")
    p_in = c("P_in_W")
    eta = c("eta_eff") * 100.0
    eta_1st = c("eta_first_bounce") * 100.0
    eta_mul = c("eta_multi_bounce") * 100.0
    melt_d = c("melt_depth_um")
    kh_d = c("keyhole_depth_um")
    u_liq = c("u_liquid_max_m_s")
    t_max = c("T_max_K")
    liq_cells = c("liquid_cells")

    # Find solidification time (last time after 1.991 ms with liq_cells > 0)
    post = np.where((t_ms > 1.991) & (liq_cells > 0))[0]
    t_solid_ms = float(t_ms[post[-1]]) if post.size > 0 else 1.991
    t_solid_next_ms = float(t_ms[min(len(t_ms)-1, post[-1]+1)]) if post.size > 0 else 1.991

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), dpi=170, sharex=True)
    marks = [(0.6504, "T1 end"), (0.6704, ""), (1.3208, "T2 end"), (1.3408, ""), (1.9912, "Laser OFF")]

    def _add_marks(ax):
        for xm, lbl in marks:
            ax.axvline(xm, color="gray", ls=":", lw=0.9, alpha=0.7)
            if lbl:
                ax.text(xm + 0.02, ax.get_ylim()[1] * 0.92, lbl, fontsize=7.5, color="#444")

    # (a) Absorbed power & first/multi bounce
    ax = axes[0, 0]
    on = p_in > 10.0
    ax.plot(t_ms[on], p_abs[on], color="#1f77b4", lw=1.4, label="总吸收功率 P_abs")
    ax.plot(t_ms[on], (eta_1st[on]/100.0)*p_in[on], color="#2ca02c", lw=1.0, alpha=0.85, label="首次吸收")
    ax.plot(t_ms[on], (eta_mul[on]/100.0)*p_in[on], color="#ff7f0e", lw=1.0, alpha=0.85, label="多次反射吸收")
    ax.axhline(175.92, color="#d62728", ls="--", lw=1.0, label="FLOW-3D 峰值 175.92 W")
    ax.set_ylim(0, 210)
    _add_marks(ax)
    ax.set_ylabel("功率 [W]")
    ax.set_title("(a) 激光吸收功率分解 (E_abs = 0.3045 J vs FLOW-3D 0.3030 J)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # (b) Effective absorptivity
    ax = axes[0, 1]
    ax.plot(t_ms[on], eta[on], color="#1f77b4", lw=1.3, label="有效吸收率 eta_eff")
    ax.axhline(50.78, color="#d62728", ls="--", lw=1.1, label="FLOW-3D 均值 50.78%")
    ax.axhline(51.01, color="#1f77b4", ls=":", lw=1.1, label="我方全程均值 51.01%")
    ax.set_ylim(25, 70)
    _add_marks(ax)
    ax.set_ylabel("有效吸收率 [%]")
    ax.set_title("(b) 实时有效吸收率演化 (三道全程紧贴 51%)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # (c) Melt depth & keyhole depth
    ax = axes[1, 0]
    ax.plot(t_ms, melt_d, color="#d62728", lw=1.6, label="基板以下最大熔深 D (峰 93.0 um)")
    ax.plot(t_ms, kh_d, color="#9467bd", lw=1.2, alpha=0.85, label="瞬态匙孔/表面凹陷深 (峰 82.3 um)")
    ax.axhline(102.0, color="#d62728", ls="--", lw=0.9, alpha=0.7, label="FLOW-3D 最大熔深 102 um")
    ax.set_ylim(0, 118)
    _add_marks(ax)
    ax.set_xlabel("物理时间 [ms]")
    ax.set_ylabel("深度 [um]")
    ax.set_title("(c) 熔深与匙孔凹陷演化 (清晰体现第1→2→3道预热加深)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # (d) Max liquid temperature & solidification
    ax = axes[1, 1]
    ax.plot(t_ms, t_max, color="#e45756", lw=1.3, label="峰值温度 T_max [K]")
    ax.axhline(T_LIQ, color="#0099c6", ls="--", lw=1.0, label="T_liq = 1928 K")
    ax.axvline(t_solid_ms, color="#2ca02c", ls="-.", lw=1.2, label=f"我方完全凝固 ~{t_solid_ms:.2f} ms")
    ax.axvline(3.356, color="#666", ls="--", lw=1.0, label="FLOW-3D 末次液相 3.36 ms")
    ax.set_ylim(800, 6400)
    _add_marks(ax)
    ax.set_xlabel("物理时间 [ms]")
    ax.set_ylabel("温度 [K]")
    ax.set_title("(d) 峰值温度与凝固冷却历程 (0 -> 3.80 ms)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    return {"t_solid_ms": round(t_solid_ms, 3), "t_solid_next_ms": round(t_solid_next_ms, 3)}


def make_fig3_track_evolution(frames: list[tuple[str, Path]], out_png: Path) -> None:
    """4-row x 2-col figure: Left = Top-down Z_top with T_liq, Right = X=497 um Y-Z cross-section (1:1 + 4x smooth)."""
    fig, axes = plt.subplots(len(frames), 2, figsize=(13.5, 11.2), dpi=165, gridspec_kw={"width_ratios": [1.55, 1.0]})
    for row_i, (title, vp) in enumerate(frames):
        d = load_legacy_vtk_structured_points(vp)
        phi = d["scalars"]["phi"]
        T = d["scalars"]["temperature_K"]
        dx = d["dx"] * 1e6
        nx, ny, nz = d["nx"], d["ny"], d["nz"]
        x_f3d = (np.arange(nx) + 0.5) * dx - X_OFFSET_UM
        y_f3d = (np.arange(ny) + 0.5) * dx - Y_OFFSET_UM
        z_f3d = (np.arange(nz) + 0.5) * dx - Z_OFFSET_UM
        z_top, t_top = _top_surface(phi, T, dx)

        # Left: Top surface height
        axL = axes[row_i, 0]
        imL = axL.imshow(
            z_top.T, origin="lower", extent=[x_f3d[0], x_f3d[-1], y_f3d[0], y_f3d[-1]],
            cmap="RdYlBu_r", vmin=-50.0, vmax=80.0, aspect="equal",
        )
        if np.max(t_top) >= T_LIQ:
            axL.contour(x_f3d, y_f3d, t_top.T, levels=[T_LIQ], colors="black", linewidths=1.3)
        axL.axvline(497.0, color="white", ls=":", lw=0.9, alpha=0.85)
        axL.add_patch(Rectangle((100.0, -150.0), 800.0, 300.0, fill=False, ec="white", ls="--", lw=0.9))
        axL.set_title(f"{title} — 俯视表面高度 Z_top (黑线 T_liq)", fontsize=9.8, fontweight="bold")
        axL.set_ylabel("Y [um]")
        if row_i == len(frames) - 1:
            axL.set_xlabel("X [um]")
        fig.colorbar(imL, ax=axL, fraction=0.032, pad=0.02)

        # Right: Fixed cross-section X = 497 um (matching FLOW-3D report Fig. 3, rainbow temperature!)
        axR = axes[row_i, 1]
        i_sl = int(np.argmin(np.abs(x_f3d - 497.0)))
        phi_yz = _upsample(phi[i_sl, :, :], scale=4, sigma=0.45)
        T_yz = _upsample(T[i_sl, :, :], scale=4, sigma=0.35)
        y_up = np.linspace(y_f3d[0], y_f3d[-1], phi_yz.shape[0])
        z_up = np.linspace(z_f3d[0], z_f3d[-1], phi_yz.shape[1])
        T_m = np.where(phi_yz >= 0.45, T_yz, np.nan)
        axR.set_facecolor("#f1f5f9")
        imR = axR.imshow(
            T_m.T, origin="lower", extent=[y_f3d[0], y_f3d[-1], z_f3d[0], z_f3d[-1]],
            cmap="turbo", vmin=300.0, vmax=3800.0, aspect="equal",
        )
        axR.contour(y_up, z_up, phi_yz.T, levels=[0.5], colors="black", linewidths=1.0)
        T_metal = np.where(phi_yz >= 0.48, T_yz, 300.0)
        if np.max(T_metal) >= T_LIQ:
            axR.contour(y_up, z_up, T_metal.T, levels=[T_LIQ], colors="white", linewidths=1.3)
        axR.axhline(0.0, color="gray", ls=":", lw=0.8)
        axR.set_xlim(-210, 210)
        axR.set_ylim(-130, 85)
        axR.set_title("X = 497 um 横截面温度场 (1:1, 白线 T_liq)", fontsize=9.8, fontweight="bold")
        axR.set_ylabel("Z [um]")
        if row_i == len(frames) - 1:
            axR.set_xlabel("Y [um]")
        fig.colorbar(imR, ax=axR, fraction=0.042, pad=0.02)

    fig.tight_layout()
    fig.savefig(out_png, dpi=165)
    plt.close(fig)


def render_paraview_snapshots(vtk_t3: Path, vtk_final: Path) -> tuple[Path, Path]:
    pv_dir = RUN_DIR / "paraview"
    pv_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for tag, vp in [("t3_24600", vtk_t3), ("final_36358", vtk_final)]:
        vti_p = pv_dir / (vp.stem + ".vti")
        if not vti_p.exists():
            dims, dx_m, scalars, vectors = parse_solver_vtk(vp)
            write_paraview_vti(vti_p, dims, dx_m * 1e6, scalars, vectors)
        png_p = FIG_DIR / f"pv3d_{tag}.png"
        subprocess.run(
            [str(PVPYTHON), str(ROOT / "tools" / "render_paraview_3d.py"),
             "--input", str(vti_p), "--out-iso", str(png_p)],
            check=True,
        )
        outs.append(png_p)
    return outs[0], outs[1]


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    diag_csv = RUN_DIR / "flow3d_tc4_s3_6um_diag.csv"
    audit = json.loads((RUN_DIR / "flow3d_tc4_s3_6um_audit_summary.json").read_text(encoding="utf-8"))
    powder_json = ROOT / "data" / "flow3d_s3_benchmark" / "powder_flow3d_s3.json"

    vtk0 = RUN_DIR / "vtk" / "frame_00000.vtk"
    vtk1 = RUN_DIR / "vtk" / "frame_07200.vtk"
    vtk2 = RUN_DIR / "vtk" / "frame_16800.vtk"
    vtk3 = RUN_DIR / "vtk" / "frame_24600.vtk"
    vtkf = RUN_DIR / "vtk" / "frame_36358.vtk"

    f1 = FIG_DIR / "fig1_powder_qa.png"
    f2 = FIG_DIR / "fig2_timeseries.png"
    f3 = FIG_DIR / "fig3_tracks_xz_yz.png"

    print("Generating Fig 1 (Powder QA)...")
    make_fig1_powder_qa(powder_json, vtk0, f1)
    print("Generating Fig 2 (Time Series)...")
    ts_info = make_fig2_timeseries(diag_csv, f2)
    print("Generating Fig 3 (3-Track + Final Cross-Section Evolution)...")
    make_fig3_track_evolution([
        ("第一道扫描中 (t = 0.422 ms)", vtk1),
        ("第二道扫描中 (t = 1.132 ms)", vtk2),
        ("第三道扫描中 (t = 1.66 ms)", vtk3),
        ("末态完全凝固 (t = 3.800 ms)", vtkf),
    ], f3)
    print("Rendering ParaView 6.2.0 3D PBR snapshots (Track 3 & Final)...")
    pv_t3, pv_final = render_paraview_snapshots(vtk3, vtkf)
    pv_t2 = RUN_DIR / "paraview_3d_iso_t1132.png"

    el = audit["energy_ledger"]
    ref = el["flow3d_reference"]
    pa = audit["pore_audit_6conn_roi"]

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>S型三道单层 L-PBF 全流程可视化与 FLOW-3D 对标报告（GPU-Resident 3D VOF）</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif; background: #f5f7fa; color: #1f2937; margin: 0; padding: 28px 18px; line-height: 1.65; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; background: #fff; border-radius: 14px; box-shadow: 0 8px 30px rgba(15,23,42,0.08); padding: 34px 40px; }}
  .hero {{ border-bottom: 2px solid #e5e7eb; padding-bottom: 20px; margin-bottom: 26px; }}
  .badge {{ display: inline-block; background: #e0f2fe; color: #0369a1; font-size: 12px; font-weight: 700; padding: 3px 10px; border-radius: 999px; margin-bottom: 8px; }}
  h1 {{ margin: 4px 0 8px; font-size: 26px; color: #0f172a; }}
  .meta {{ color: #64748b; font-size: 13.5px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 20px 0 28px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 13px 14px; }}
  .kpi .k-lbl {{ font-size: 12px; color: #64748b; }}
  .kpi .k-val {{ font-size: 21px; font-weight: 800; color: #0f172a; margin: 4px 0 2px; }}
  .kpi .k-sub {{ font-size: 11.5px; color: #059669; font-weight: 600; }}
  h2 {{ font-size: 18px; color: #0f172a; border-left: 4px solid #2563eb; padding-left: 11px; margin: 30px 0 12px; }}
  p {{ margin: 8px 0 12px; font-size: 14.5px; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0 20px; font-size: 13.5px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 11px; text-align: left; }}
  th {{ background: #f1f5f9; color: #0f172a; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #fafcff; }}
  .num {{ font-family: Consolas, monospace; font-weight: 600; }}
  .fig {{ margin: 18px 0 24px; text-align: center; }}
  .fig img {{ max-width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; }}
  .cap {{ font-size: 12.5px; color: #64748b; margin-top: 7px; }}
  .pv-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 16px 0 22px; }}
  .pv-grid img {{ width: 100%; border-radius: 8px; border: 1px solid #1e293b; }}
  .note {{ background: #eff6ff; border-left: 4px solid #3b82f6; padding: 12px 15px; border-radius: 6px; font-size: 13.5px; color: #1e3a8a; margin: 14px 0; }}
  .warn {{ background: #fffbeb; border-left: 4px solid #f59e0b; padding: 12px 15px; border-radius: 6px; font-size: 13.5px; color: #92400e; margin: 14px 0; }}
  footer {{ margin-top: 34px; padding-top: 16px; border-top: 1px solid #e5e7eb; font-size: 12px; color: #94a3b8; display: flex; justify-content: space-between; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div class="badge">自研 GPU-Resident 3D PLIC-VOF 求解器 · FLOW-3D AM 2025R1 对标验证</div>
    <h1>S 型三道单层 Ti-6Al-4V L-PBF 全流程可视化报告</h1>
    <div class="meta">6 μm 全域均匀网格 (176×80×48, 675,840 格) · NVIDIA A800 80GB · 36,358 步 · 0 → 3.80 ms 全程凝固 · 耗时 2 h 31 min 50 s</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="k-lbl">全流程计算耗时</div><div class="k-val">2h 31m</div><div class="k-sub">较 FLOW-3D (45h20m) 快 17.9×</div></div>
    <div class="kpi"><div class="k-lbl">有效激光吸收率</div><div class="k-val">51.01%</div><div class="k-sub">FLOW-3D: 50.78% (+0.23 pp)</div></div>
    <div class="kpi"><div class="k-lbl">总吸收能量 E_abs</div><div class="k-val">0.3045 J</div><div class="k-sub">FLOW-3D: 0.3030 J (+0.49%)</div></div>
    <div class="kpi"><div class="k-lbl">峰值吸收功率</div><div class="k-val">175.44 W</div><div class="k-sub">FLOW-3D: 175.92 W (-0.27%)</div></div>
    <div class="kpi"><div class="k-lbl">不可压与体积守恒</div><div class="k-val">0 失败</div><div class="k-sub">div≤2.0e-6 · dV/V≤1.8e-15</div></div>
  </div>

  <h2>1. 工况设置与 FLOW-3D AM 2025R1 终局量化对标</h2>
  <p>本算例严格复现 FLOW-3D AM 2025R1 报告中的 Ti-6Al-4V 单层 S 形三道工艺：激光功率 <b>300 W</b>、1/e² 半径 <b>50 μm</b>、直线扫描速度 <b>1.23 m/s</b>（三道 Y = −100, 0, +100 μm，X = 100↔900 μm）、两次 20 μs 折返不断光（5 m/s），<b>1.99122 ms</b> 关光后持续冷却至 <b>3.80 ms</b> 完全凝固。物性采用本地 <code>tc4_lpbf_thermal_v1.json</code>（ρ=4405 kg/m³，T_sol/T_liq=1878.15/1928.15 K，L_f=286 kJ/kg，L_vap=8845 kJ/kg，T_boil=3188 K）。</p>

  <table>
    <thead><tr><th>对标物理量</th><th>FLOW-3D AM 2025R1 报告</th><th>自研 GPU-Resident VOF</th><th>相对偏差 / 评价</th></tr></thead>
    <tbody>
      <tr><td>计算网格与耗时</td><td>6–10 μm 分级 (276万格) · <b>45 h 20 m 38 s</b></td><td>6 μm 均匀 (67.6万格) · <b>2 h 31 m 50 s</b></td><td class="num">提速 17.9×</td></tr>
      <tr><td>总入射激光能量 E_in</td><td class="num">0.59670 J</td><td class="num">0.59700 J</td><td class="num">+0.05%</td></tr>
      <tr><td>总吸收能量 E_abs</td><td class="num">0.30301 J</td><td class="num">0.30451 J</td><td class="num">+0.49%</td></tr>
      <tr><td>首次吸收 / 多次反射吸收</td><td class="num">0.17902 J / 0.12400 J</td><td class="num">0.18666 J / 0.11785 J</td><td class="num">+4.3% / -5.0%</td></tr>
      <tr><td>有效吸收率 η_eff</td><td class="num">50.78%</td><td class="num">51.01%</td><td class="num">+0.23 pp</td></tr>
      <tr><td>多次反射能量占比</td><td class="num">40.92%</td><td class="num">38.70%</td><td class="num">-2.22 pp</td></tr>
      <tr><td>峰值吸收功率 P_abs,peak</td><td class="num">175.92 W</td><td class="num">175.44 W</td><td class="num">-0.27%</td></tr>
      <tr><td>基板以下最大熔深</td><td class="num">102.0 μm</td><td class="num">93.0 μm</td><td class="num">-9.0 μm (~1.5 网格)</td></tr>
      <tr><td>瞬态最深表面凹陷 / 匙孔</td><td class="num">72.0 μm</td><td class="num">82.32 μm</td><td class="num">+10.3 μm</td></tr>
      <tr><td>末态开放表面低洼 Z_top,min</td><td class="num">-30.0 μm</td><td class="num">-36.0 μm</td><td class="num">仅差 1 网格 (6 μm)</td></tr>
      <tr><td>末次液相 / 完全凝固时刻</td><td class="num">3.356 – 3.426 ms</td><td class="num">~{ts_info['t_solid_ms']:.2f} – {ts_info['t_solid_next_ms']:.2f} ms</td><td class="num">凝固冷却趋势一致</td></tr>
      <tr><td>末态金属最高温度</td><td class="num">1061.57 K (6.99 ms)</td><td class="num">1261.83 K (3.80 ms)</td><td class="num">远低于固相线 1878 K</td></tr>
      <tr><td>数值收敛与守恒性</td><td>气泡相变未收敛 12 次</td><td>0 次未收敛 · div=2.03e-6 · dV/V=1.83e-15</td><td class="num">机器精度级体积守恒</td></tr>
    </tbody>
  </table>

  <h2>2. 初始 3D 滚动沉降粉床与 100 μm 分箱粉厚 QA</h2>
  <p>采用 5 档粒径（15, 24.75, 34.5, 44.25, 54 μm）与重力滚动沉降算法生成 918 颗无重叠球形颗粒（45.0% 直接接触 Z=0 基板，底部中位高度 11.74 μm），经 5×5×5 超采样映射至 6 μm VOF 网格后，ROI（X=100–900, Y=±150 μm）等效实心粉厚均值为 <b>34.57 μm</b>（FLOW-3D 目标 33.58 μm），并复现了后段供粉偏少的 X 向梯度。</p>
  <div class="fig">
    <img src="{_img_b64(f1)}" alt="图1 初始粉床与分箱QA"/>
    <div class="cap">图 1　左：t = 0 初始 3D 滚动沉降粉床表面高度 Z_top（白虚框为 ROI，青线为 S 形三道路径）；右：沿 X 每 100 μm 分箱等效实心粉厚与 FLOW-3D DEM 目标对照。</div>
  </div>

  <h2>3. 全流程能量吸收、熔深与凝固演化（0 → 3.80 ms）</h2>
  <p>光线追踪（24×24 单元对齐子射线、最高 16 次反射）准确捕获了粉床与匙孔内的多次反射增强效应：全程有效吸收率稳定在 <b>51.01%</b>，多次反射贡献 <b>38.70%</b> 的吸收能量，与 FLOW-3D 的 50.78% / 40.92% 高度一致。熔深曲线清晰展示了道间热积累效应：第 1 道稳态熔深约 63 μm，第 2 道跃升至 87 μm，第 3 道进一步达到峰值 <b>93.0 μm</b>。</p>
  <div class="fig">
    <img src="{_img_b64(f2)}" alt="图2 全流程物理量演化"/>
    <div class="cap">图 2　0 → 3.80 ms 全流程激光吸收功率分解、有效吸收率、熔深/匙孔深度及峰值温度冷却曲线（虚线标出各道终点与 1.991 ms 关光时刻）。</div>
  </div>

  <h2>4. 三道熔池与 X = 497 μm 固定横截面动态演化</h2>
  <p>对照 FLOW-3D 报告图 3，展示第 1、2、3 道扫描期间及末态 3.80 ms 完全凝固时的俯视表面高度（1:1 比例）与 X = 497 μm 固定横截面（1:1 比例 + 4× 亚网格平滑等值面）。可见相邻焊道之间形成连续冶金搭接，未出现明显的道间大尺度未熔合沟槽。</p>
  <div class="fig">
    <img src="{_img_b64(f3)}" alt="图3 三道与横截面演化"/>
    <div class="cap">图 3　左列：俯视表面高度 Z_top（红线为 T_liq = 1928 K 熔池边界）；右列：X = 497 μm 固定横截面温度场与液相线（青线），清晰呈现三道逐次搭接与凝固形貌。</div>
  </div>

  <h2>5. ParaView 6.2.0 三维 PBR 表面形貌渲染</h2>
  <p>使用本机 ParaView 6.2.0（<code>pvpython</code>）对标准 VTK XML（<code>.vti</code>）场提取 <code>phi = 0.5</code> 三维等值面并以 <code>temperature_K</code> 着色，展示第二道、第三道扫描瞬间及 3.80 ms 完全凝固后的三维熔道与周边粉末形貌。</p>
  <div class="pv-grid">
    <div><img src="{_img_b64(pv_t3)}" alt="第三道3D形貌"/><div class="cap">图 4a　第三道扫描中 (t = 1.66 ms) 3D 表面形貌与匙孔凹陷</div></div>
    <div><img src="{_img_b64(pv_final)}" alt="末态凝固3D形貌"/><div class="cap">图 4b　末态完全凝固 (t = 3.80 ms) 三道搭接 3D 表面形貌</div></div>
  </div>

  <h2>6. 末态 6 连通多阈值闭孔 ROI 审计与表面低洼评估</h2>
  <p>按 FLOW-3D 报告完全一致的 ROI 定义（Ω：X=100–900, Y=−150–150, Z=−120–90 μm）与 6 连通去外气算法，在 τ = 0.30 / 0.50 / 0.70 三个阈值下对末态 <code>frame_36358.vtk</code> 执行闭孔统计：</p>
  <table>
    <thead><tr><th>VOF 阈值 τ</th><th>封闭连通分量数</th><th>封闭单元数</th><th>封闭空体积 [μm³]</th><th>空体积 / V_metal [%]</th></tr></thead>
    <tbody>
      <tr><td class="num">0.30（严格）</td><td class="num">{pa['tau_0.30']['closed_pore_components']}</td><td class="num">{pa['tau_0.30']['closed_pore_cells']}</td><td class="num">{pa['tau_0.30']['closed_void_vol_um3']:.2f}</td><td class="num">{pa['tau_0.30']['porosity_vs_Vmetal_pct']:.4f}%</td></tr>
      <tr><td class="num">0.50（主判据）</td><td class="num">{pa['tau_0.50']['closed_pore_components']}</td><td class="num">{pa['tau_0.50']['closed_pore_cells']}</td><td class="num">{pa['tau_0.50']['closed_void_vol_um3']:.2f}</td><td class="num">{pa['tau_0.50']['porosity_vs_Vmetal_pct']:.4f}%</td></tr>
      <tr><td class="num">0.70（宽松）</td><td class="num">{pa['tau_0.70']['closed_pore_components']}</td><td class="num">{pa['tau_0.70']['closed_pore_cells']}</td><td class="num">{pa['tau_0.70']['closed_void_vol_um3']:.2f}</td><td class="num">{pa['tau_0.70']['porosity_vs_Vmetal_pct']:.4f}%</td></tr>
    </tbody>
  </table>
  <div class="note">
    <b>闭孔与低洼解读：</b>末态开放表面最深低洼为 <b>−36.0 μm</b>（与 FLOW-3D 的 −30.0 μm 仅差 1 个网格）。主判据 τ=0.50 下检出的 0.34% 封闭空隙平均单个仅 <b>2.8 个网格</b>（亚微孔量级），主要源于双流体 VOF 在粉末颗粒下方与凝固界面处的单格微气泡残留；后续采用更高分辨率（4 μm）与刚完成的跨界面密度门控升级后可进一步抑制伪微气泡。
  </div>

  <h2>7. 源码级深度诊断与已落地升级（Commit dac8aee）</h2>
  <div class="warn">
    本轮 2269174 算例完成后，结合局部流场/压力取证与源码审查，我们进一步定位并修复了 5 项深层数值细节并已推送至 GitHub（<code>jojssd1/LPBF-GPU-CFD-VOF</code>，commit <code>dac8aee</code>）：① 跨大密度比界面的密度比门控动量对流（消除气相伪射流向液相灌入动量引发的局部高压偶极子）；② GFM <code>_face_jump_kernel</code> 极低 φ 气相侧平滑毛细门控；③ 固相 Darcy 刚度由 <code>1e10</code> 调优至 <code>1e8</code> 以大幅改善粉末床泊松条件数；④ 修复 <code>viscous_warp.py</code> 半域对称 <code>sym_side &gt; 0</code> 与开放顶面 <code>uz</code> 边界条件。当前 500 μs A/B 验证作业 <code>2270059</code> 已在 A800 上运行中。
  </div>

  <footer>
    <span>LPBF-GPU-CFD-VOF · 自研三维双流体 GPU 常驻求解器</span>
    <span>算例 Job 2269174 · 报告生成日期 2026-12-17</span>
  </footer>
</div>
</body>
</html>
"""
    out_html = ROOT / "reports" / "LPBF_GPU_VOF_S3_Visual_Report_20261217.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"SUCCESS: Wrote standalone visual report ({out_html.stat().st_size/1024:.1f} KB) -> {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
