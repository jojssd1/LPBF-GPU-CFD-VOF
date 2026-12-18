"""Grand System Diagnosis on the 60-frame local GOLDEN 3-track dataset
(runs/flow3d_tc4_s3_golden_local_6um/).

Answers 5 concrete diagnostic questions with exact numbers:
  P0-1: Global vs ROI metal volume conservation across all 60 frames (where did -26% ROI metal go?)
  P0-2: T_max=6000 K hotspot phi-distribution + full thermal energy ledger (E_abs vs dE_metal + E_evap + E_bot)
  P1-3: Bottom conductive heat loss (180 um substrate) & Y/X sidewall temperature rise
  P1-4: Closed-pore (tau=0.30/0.50) spatial attribution: melted-track interior vs unmelted dry-powder gaps
  P2-5: Transient u_max spike anatomy (phi, T, location of top velocity spikes)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_flow3d_benchmark import (
    X_OFFSET_UM,
    Y_OFFSET_UM,
    Z_OFFSET_UM,
    closed_pores_6conn,
    count_6conn_components,
    load_legacy_vtk_structured_points as load_vtk,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "flow3d_tc4_s3_golden_local_6um"
VTK_DIR = RUN_DIR / "vtk"
DIAG_CSV = RUN_DIR / "flow3d_tc4_s3_golden_local_diag.csv"
CARD_JSON = ROOT / "data" / "tc4_lpbf_thermal_v1.json"

T_SOL = 1878.15
T_LIQ = 1928.15
RHO_S = 4405.0
L_F = 286000.0
CP_GAS = 520.0
RHO_G = 1.6

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_enthalpy_interp(card_path: Path):
    """Exact metal specific sensible enthalpy h(T) [J/kg] relative to 300 K from tc4_lpbf_thermal_v1.json."""
    c = json.loads(card_path.read_text(encoding="utf-8"))
    cp_tbl = c["tables"]["cp"]
    ts = np.array(cp_tbl["T"], dtype=np.float64)
    cps = np.array(cp_tbl["v"], dtype=np.float64)
    t_grid = np.arange(293.0, 6001.0, 1.0)
    cp_grid = np.interp(t_grid, ts, cps)
    h_grid = np.zeros_like(t_grid)
    h_grid[1:] = np.cumsum(0.5 * (cp_grid[:-1] + cp_grid[1:]))
    h_300 = float(np.interp(300.0, t_grid, h_grid))
    h_grid -= h_300

    k_tbl = c["tables"].get("k_xy", c["tables"].get("k"))
    k_ts = np.array(k_tbl["T"], dtype=np.float64)
    k_vs = np.array(k_tbl["v"], dtype=np.float64)
    return t_grid, h_grid, k_ts, k_vs


def main() -> int:
    t_grid, h_grid, k_ts, k_vs = build_enthalpy_interp(CARD_JSON)
    # Step -> time map from CSV
    step_t = {0: 0.0}
    csv_rows = list(csv.DictReader(DIAG_CSV.open("r", encoding="utf-8")))
    for r in csv_rows:
        step_t[int(float(r["step"]))] = float(r["t_us"])
    sorted_steps = sorted(step_t.keys())

    def _step_to_t(st: int) -> float:
        if st in step_t:
            return step_t[st]
        nearest = min(sorted_steps, key=lambda s: abs(s - st))
        return step_t[nearest]

    vtks = sorted(VTK_DIR.glob("frame_*.vtk"))
    print(f"Scanning {len(vtks)} VTK frames in {VTK_DIR}...", flush=True)

    # Accumulators
    t_arr = []
    v_total_mm3 = []
    v_sub_mm3 = []
    v_above_mm3 = []
    v_roi_mm3 = []
    v_roi_sub_mm3 = []
    v_roi_above_mm3 = []
    v_outside_above_mm3 = []
    e_metal_J = []
    e_gas_J = []
    p_bot_W = []
    t_ymax_arr = []
    t_ymin_arr = []
    t_xmax_arr = []
    t_zbot_arr = []

    # Hotspot & velocity spike histograms
    hot4k_phi = []
    hot55k_phi = []
    top_u_events = []

    # Reconstruct 3D T_peak across all 60 frames
    T_peak = None
    last_data = None
    dx_m = dx_um = cell_vol_m3 = cell_vol_mm3 = 0.0
    roi_mask = roi_sub_mask = roi_above_mask = None
    x_f = y_f = z_f = None

    for idx, vp in enumerate(vtks):
        st = int(vp.stem.split("_")[-1])
        t_us = _step_to_t(st)
        d = load_vtk(vp)
        phi = d["scalars"]["phi"]
        T = d["scalars"]["temperature_K"]
        fl = d["scalars"]["liquid_fraction"]
        spd = d["scalars"]["speed_m_s"]
        if T_peak is None:
            nx, ny, nz = d["nx"], d["ny"], d["nz"]
            dx_m = d["dx"]
            dx_um = dx_m * 1e6
            cell_vol_m3 = dx_m ** 3
            cell_vol_mm3 = (dx_um ** 3) * 1e-9
            x_f = (np.arange(nx) + 0.5) * dx_um - X_OFFSET_UM
            y_f = (np.arange(ny) + 0.5) * dx_um - Y_OFFSET_UM
            z_f = (np.arange(nz) + 0.5) * dx_um - Z_OFFSET_UM
            rx = (x_f >= 100.0) & (x_f <= 900.0)
            ry = (y_f >= -150.0) & (y_f <= 150.0)
            rz = (z_f >= -120.0) & (z_f <= 90.0)
            roi_mask = rx[:, None, None] & ry[None, :, None] & rz[None, None, :]
            roi_sub_mask = roi_mask & (z_f[None, None, :] < 0.0)
            roi_above_mask = roi_mask & (z_f[None, None, :] >= 0.0)
            T_peak = T.copy()
        else:
            np.maximum(T_peak, T, out=T_peak)
        last_data = d

        # P0-1: Volumes
        vt = float(phi.sum()) * cell_vol_mm3
        vs = float(phi[:, :, :30].sum()) * cell_vol_mm3
        va = float(phi[:, :, 30:].sum()) * cell_vol_mm3
        vr = float(phi[roi_mask].sum()) * cell_vol_mm3
        vrs = float(phi[roi_sub_mask].sum()) * cell_vol_mm3
        vra = float(phi[roi_above_mask].sum()) * cell_vol_mm3
        t_arr.append(t_us)
        v_total_mm3.append(vt)
        v_sub_mm3.append(vs)
        v_above_mm3.append(va)
        v_roi_mm3.append(vr)
        v_roi_sub_mm3.append(vrs)
        v_roi_above_mm3.append(vra)
        v_outside_above_mm3.append(va - vra)

        # P0-2: Thermal energy
        h_m = np.interp(np.clip(T, 293.0, 6000.0), t_grid, h_grid)
        em = float(np.sum(phi * RHO_S * (h_m + fl * L_F))) * cell_vol_m3
        eg = float(np.sum((1.0 - phi) * RHO_G * CP_GAS * (T - 300.0))) * cell_vol_m3
        e_metal_J.append(em)
        e_gas_J.append(eg)

        # P1-3: Bottom conductive heat loss & sidewall temps
        # Bottom boundary is Dirichlet T=300 K at z=0 (0.5*dx below k=0 center)
        T_k0 = T[:, :, 0]
        k_bot = np.interp(0.5 * (T_k0 + 300.0), k_ts, k_vs)
        q_bot = float(np.sum(k_bot * (T_k0 - 300.0) / (0.5 * dx_m))) * (dx_m * dx_m)
        p_bot_W.append(q_bot)
        t_ymin_arr.append(float(T[:, 0, :].max()))
        t_ymax_arr.append(float(T[:, -1, :].max()))
        t_xmax_arr.append(float(T[-1, :, :].max()))
        t_zbot_arr.append(float(T[:, :, 0].max()))

        # Hotspots during active laser (t <= 2000 us)
        if 10.0 <= t_us <= 2000.0:
            m4 = T >= 4000.0
            if np.any(m4):
                hot4k_phi.append(phi[m4])
            m55 = T >= 5500.0
            if np.any(m55):
                hot55k_phi.append(phi[m55])
            umax = float(spd.max())
            if umax > 15.0:
                ci, cj, ck = np.unravel_index(int(np.argmax(spd)), spd.shape)
                top_u_events.append({
                    "t_us": round(t_us, 1),
                    "u_max_m_s": round(umax, 2),
                    "phi": round(float(phi[ci, cj, ck]), 4),
                    "T_K": round(float(T[ci, cj, ck]), 1),
                    "fl": round(float(fl[ci, cj, ck]), 3),
                    "xyz_f3d_um": [round(float(x_f[ci]), 1), round(float(y_f[cj]), 1), round(float(z_f[ck]), 1)],
                })

        if (idx + 1) % 15 == 0 or idx == len(vtks) - 1:
            print(f"  [{idx+1:2d}/{len(vtks)}] t={t_us:7.1f} us | V_tot={vt:.5f} V_roi={vr:.5f} mm^3 | E_m={em:.4f} J | P_bot={q_bot:.1f} W", flush=True)

    t_s = np.array(t_arr) * 1e-6
    e_bot_loss_J = float(np.trapezoid(p_bot_W, t_s))
    i_off = int(np.argmin(np.abs(np.array(t_arr) - 1991.22)))
    e_bot_loss_to_off_J = float(np.trapezoid(p_bot_W[:i_off + 1], t_s[:i_off + 1]))

    # CSV energy integrals
    t_csv = np.array([float(r["t_us"]) * 1e-6 for r in csv_rows])
    e_in_csv = float(np.trapezoid([float(r["P_in_W"]) for r in csv_rows], t_csv))
    e_abs_csv = float(np.trapezoid([float(r["P_absorbed_W"]) for r in csv_rows], t_csv))
    e_evap_csv = float(np.trapezoid([float(r["P_evap_W"]) for r in csv_rows], t_csv))
    m_off = t_csv <= 2.0e-3
    e_evap_to_off = float(np.trapezoid([float(r["P_evap_W"]) for r in csv_rows][:int(m_off.sum())], t_csv[m_off]))

    # Hotspot phi breakdown
    def _phi_bins(arr_list):
        if not arr_list:
            return {"n": 0}
        a = np.concatenate(arr_list)
        return {
            "n_cell_frames": int(a.size),
            "phi_lt_0.05_pct": round(100.0 * float((a < 0.05).mean()), 1),
            "phi_0.05_0.5_pct": round(100.0 * float(((a >= 0.05) & (a < 0.5)).mean()), 1),
            "phi_ge_0.5_pct": round(100.0 * float((a >= 0.5).mean()), 1),
            "phi_median": round(float(np.median(a)), 4),
        }

    # P1-4: Closed-pore spatial attribution at final frame (melted vs unmelted dry powder)
    phi_f = last_data["scalars"]["phi"]
    # Dilate T_peak >= T_liq by 1 cell (6-neighbors) so a pore right inside/against melted bead counts as melted-zone
    melted_ever = T_peak >= T_LIQ
    melted_dil = melted_ever.copy()
    melted_dil[1:, :, :] |= melted_ever[:-1, :, :]
    melted_dil[:-1, :, :] |= melted_ever[1:, :, :]
    melted_dil[:, 1:, :] |= melted_ever[:, :-1, :]
    melted_dil[:, :-1, :] |= melted_ever[:, 1:, :]
    melted_dil[:, :, 1:] |= melted_ever[:, :, :-1]
    melted_dil[:, :, :-1] |= melted_ever[:, :, 1:]

    pore_breakdown = {}
    for tau in (0.30, 0.50):
        cl = closed_pores_6conn(phi_f, tau) & roi_mask
        cl_melt = cl & melted_dil
        cl_dry = cl & (~melted_dil)
        vol_all = float((1.0 - phi_f[cl]).sum()) * (dx_um ** 3)
        vol_melt = float((1.0 - phi_f[cl_melt]).sum()) * (dx_um ** 3)
        vol_dry = float((1.0 - phi_f[cl_dry]).sum()) * (dx_um ** 3)
        # Also split melted pores by Z < 0 (in substrate) vs Z >= 0 (in powder layer)
        cl_melt_sub = cl_melt & (z_f[None, None, :] < 0.0)
        vol_melt_sub = float((1.0 - phi_f[cl_melt_sub]).sum()) * (dx_um ** 3)
        pore_breakdown[f"tau_{tau:.2f}"] = {
            "total_cells": int(cl.sum()),
            "total_components": count_6conn_components(cl),
            "total_vol_um3": round(vol_all, 1),
            "melted_zone_cells": int(cl_melt.sum()),
            "melted_zone_components": count_6conn_components(cl_melt),
            "melted_zone_vol_um3": round(vol_melt, 1),
            "melted_zone_porosity_pct": round(100.0 * vol_melt * 1e-9 / max(v_roi_mm3[-1], 1e-12), 5),
            "melted_sub_Zlt0_cells": int(cl_melt_sub.sum()),
            "melted_sub_Zlt0_vol_um3": round(vol_melt_sub, 1),
            "unmelted_dry_powder_cells": int(cl_dry.sum()),
            "unmelted_dry_powder_components": count_6conn_components(cl_dry),
            "unmelted_dry_powder_vol_um3": round(vol_dry, 1),
            "unmelted_dry_share_pct": round(100.0 * vol_dry / max(vol_all, 1e-9), 1),
        }

    # Sort top velocity spikes
    top_u_events.sort(key=lambda e: -e["u_max_m_s"])

    summary = {
        "P0_1_mass_conservation": {
            "V_total_t0_mm3": round(v_total_mm3[0], 6),
            "V_total_tend_mm3": round(v_total_mm3[-1], 6),
            "V_total_drift_pct": round(100.0 * (v_total_mm3[-1] - v_total_mm3[0]) / v_total_mm3[0], 3),
            "V_sub_t0_to_tend_mm3": [round(v_sub_mm3[0], 6), round(v_sub_mm3[-1], 6)],
            "V_above_t0_to_tend_mm3": [round(v_above_mm3[0], 6), round(v_above_mm3[-1], 6)],
            "V_roi_t0_to_tend_mm3": [round(v_roi_mm3[0], 6), round(v_roi_mm3[-1], 6)],
            "V_roi_delta_pct": round(100.0 * (v_roi_mm3[-1] - v_roi_mm3[0]) / v_roi_mm3[0], 2),
            "V_roi_sub_t0_to_tend_mm3": [round(v_roi_sub_mm3[0], 6), round(v_roi_sub_mm3[-1], 6)],
            "V_roi_above_t0_to_tend_mm3": [round(v_roi_above_mm3[0], 6), round(v_roi_above_mm3[-1], 6)],
            "V_outside_above_t0_to_tend_mm3": [round(v_outside_above_mm3[0], 6), round(v_outside_above_mm3[-1], 6)],
        },
        "P0_2_hotspots_and_energy_ledger": {
            "hot_ge_4000K_phi": _phi_bins(hot4k_phi),
            "hot_ge_5500K_phi": _phi_bins(hot55k_phi),
            "E_in_J": round(e_in_csv, 5),
            "E_abs_J": round(e_abs_csv, 5),
            "E_evap_total_J": round(e_evap_csv, 5),
            "E_evap_to_laser_off_J": round(e_evap_to_off, 5),
            "E_metal_at_laser_off_J": round(e_metal_J[i_off], 5),
            "E_metal_at_3p8ms_J": round(e_metal_J[-1], 5),
            "E_gas_at_laser_off_J": round(e_gas_J[i_off], 5),
            "E_gas_at_3p8ms_J": round(e_gas_J[-1], 5),
            "E_bot_loss_to_laser_off_J": round(e_bot_loss_to_off_J, 5),
            "E_bot_loss_total_3p8ms_J": round(e_bot_loss_J, 5),
            "ledger_sum_at_3p8ms_J": round(e_metal_J[-1] + e_gas_J[-1] + e_evap_csv + e_bot_loss_J, 5),
            "ledger_residual_pct": round(100.0 * (e_metal_J[-1] + e_gas_J[-1] + e_evap_csv + e_bot_loss_J - e_abs_csv) / max(e_abs_csv, 1e-12), 2),
        },
        "P1_3_boundaries": {
            "max_T_Ymin_K": round(max(t_ymin_arr), 1),
            "max_T_Ymax_K": round(max(t_ymax_arr), 1),
            "max_T_Xmax_K": round(max(t_xmax_arr), 1),
            "max_T_Zbot_k0_K": round(max(t_zbot_arr), 1),
            "peak_P_bot_W": round(max(p_bot_W), 2),
        },
        "P1_4_closed_pore_attribution": pore_breakdown,
        "P2_5_top_velocity_spikes": top_u_events[:10],
    }

    out_json = RUN_DIR / "grand_diagnosis_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== GRAND DIAGNOSIS SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Generate 4-panel diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=165)
    t_ms = np.array(t_arr) * 1e-3

    # (a) Mass conservation: Global vs ROI vs Outside-ROI
    ax = axes[0, 0]
    ax.plot(t_ms, v_total_mm3, color="#1f77b4", lw=2.0, label=f"全域总金属 V_total ({v_total_mm3[0]:.4f}->{v_total_mm3[-1]:.4f} mm3)")
    ax.plot(t_ms, v_roi_mm3, color="#d62728", lw=1.8, label=f"ROI 内金属 V_roi ({v_roi_mm3[0]:.4f}->{v_roi_mm3[-1]:.4f} mm3)")
    ax.plot(t_ms, v_above_mm3, color="#2ca02c", lw=1.5, ls="--", label=f"全域 Z>=0 粉层 ({v_above_mm3[0]:.4f}->{v_above_mm3[-1]:.4f} mm3)")
    ax.axvline(1.991, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("时间 [ms]")
    ax.set_ylabel("金属体积 [mm³]")
    ax.set_title(f"(a) P0-1 质量守恒诊断：全域漂移 {summary['P0_1_mass_conservation']['V_total_drift_pct']:+.2f}% vs ROI {summary['P0_1_mass_conservation']['V_roi_delta_pct']:+.1f}%", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="best")
    ax.grid(alpha=0.25)

    # (b) Energy ledger breakdown
    ax = axes[0, 1]
    e_bot_cum = np.zeros_like(t_s)
    for k in range(1, len(t_s)):
        e_bot_cum[k] = e_bot_cum[k - 1] + 0.5 * (p_bot_W[k - 1] + p_bot_W[k]) * (t_s[k] - t_s[k - 1])
    ax.plot(t_ms, e_metal_J, color="#d62728", lw=2.0, label=f"金属储热 E_metal (末 {e_metal_J[-1]:.3f} J)")
    ax.plot(t_ms, e_bot_cum, color="#1f77b4", lw=1.8, label=f"底壁抽热累计 E_bot (末 {e_bot_loss_J:.3f} J)")
    ax.axhline(e_abs_csv, color="#10b981", ls="--", lw=1.3, label=f"激光总吸收 E_abs = {e_abs_csv:.3f} J")
    ax.plot(t_ms, np.array(e_metal_J) + e_bot_cum + e_evap_csv * np.minimum(1.0, t_ms / 1.991), color="#9467bd", ls=":", lw=1.6, label=f"账本总和 (残差 {summary['P0_2_hotspots_and_energy_ledger']['ledger_residual_pct']:+.1f}%)")
    ax.axvline(1.991, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("时间 [ms]")
    ax.set_ylabel("能量 [J]")
    ax.set_title("(b) P0-2 全流程能量账本与 180 um 基板底壁抽热", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="best")
    ax.grid(alpha=0.25)

    # (c) Boundary temperatures
    ax = axes[1, 0]
    ax.plot(t_ms, t_ymin_arr, color="#e45756", lw=1.6, label=f"Y_min 侧壁峰值 (max {max(t_ymin_arr):.0f} K)")
    ax.plot(t_ms, t_ymax_arr, color="#f58518", lw=1.6, label=f"Y_max 侧壁峰值 (max {max(t_ymax_arr):.0f} K)")
    ax.plot(t_ms, t_zbot_arr, color="#4c78a8", lw=1.6, label=f"Z_bot 底层峰值 (max {max(t_zbot_arr):.0f} K)")
    ax.axvline(1.991, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("时间 [ms]")
    ax.set_ylabel("边界最高温度 [K]")
    ax.set_title("(c) P1-3 边界热影响诊断 (Y=±240 um 侧壁 & Z=-180 um 底面)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="best")
    ax.grid(alpha=0.25)

    # (d) Hotspot phi distribution & Closed-pore attribution
    ax = axes[1, 1]
    h55 = summary["P0_2_hotspots_and_energy_ledger"]["hot_ge_5500K_phi"]
    p50 = summary["P1_4_closed_pore_attribution"]["tau_0.50"]
    cats = ["≥5500K\nφ<0.05", "≥5500K\n0.05≤φ<0.5", "≥5500K\nφ≥0.5", "闭孔(τ=0.5)\n已熔道内", "闭孔(τ=0.5)\n未熔干粉"]
    vals = [
        h55.get("phi_lt_0.05_pct", 0.0),
        h55.get("phi_0.05_0.5_pct", 0.0),
        h55.get("phi_ge_0.5_pct", 0.0),
        100.0 - p50["unmelted_dry_share_pct"],
        p50["unmelted_dry_share_pct"],
    ]
    cols = ["#f59e0b", "#ef4444", "#3b82f6", "#8b5cf6", "#10b981"]
    bars = ax.bar(np.arange(len(cats)), vals, color=cols, width=0.58)
    for b_i, v_i in zip(bars, vals):
        ax.text(b_i.get_x() + b_i.get_width() / 2, v_i + 1.8, f"{v_i:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 112)
    ax.set_ylabel("占比 [%]")
    ax.set_title("(d) P0-2 ≥5500K 热点相分布 & P1-4 闭孔空间归属", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("LPBF GPU-VOF 全系统大诊断（GOLDEN 60 帧全流程 0 → 3.80 ms）", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = ROOT / "reports" / "grand_diagnosis_golden_60frames.png"
    fig.savefig(out_png, dpi=165)
    plt.close(fig)
    print(f"Saved diagnostic figure -> {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
