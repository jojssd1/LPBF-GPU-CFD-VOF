#!/usr/bin/env python3
"""A/B comparison between PSD baseline (2087804) and Hybrid3D+Guard7 (2088685) for IN625_CaseB."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from plot_meltpool_morphology import read_lpbf_vtk, plot_single, plot_strip


def summarize_csv(csv_path: Path, name: str):
    rows = list(csv.DictReader(csv_path.open()))
    t = np.array([float(r["t_us"]) for r in rows])
    Tmax = np.array([float(r["T_max_K"]) for r in rows])
    umax = np.array([float(r["u_max_m_s"]) for r in rows])
    eta = np.array([float(r["eta_eff"]) for r in rows])
    dv = np.array([abs(float(r.get("dV_rel", r.get("dV_V", 0.0)))) for r in rows])
    div = np.array([abs(float(r.get("div_max", 0.0))) for r in rows])
    tstep = np.array([float(r["t_step_s"]) for r in rows])
    mid = (t >= 200.0) & (t <= 500.0)
    idx_T = int(np.argmax(Tmax))
    print(f"[{name}] rows={len(rows)} | last step={rows[-1]['step']} @ t={t[-1]:.2f} us")
    print(f"  T_max peak = {Tmax[idx_T]:.1f} K @ t={t[idx_T]:.2f} us | final T_max = {Tmax[-1]:.1f} K")
    print(f"  u_max peak = {umax.max():.2f} m/s | final u_max = {umax[-1]:.2f} m/s")
    print(f"  eta_eff mid(200-500us) mean = {eta[mid].mean():.4f} | final = {eta[-1]:.4f}")
    print(f"  max|dV/V| = {dv.max():.2e} | max|div| = {div.max():.2e}")
    print(f"  mean t_step(excl 1st) = {tstep[1:].mean()*1e3:.2f} ms")
    return t, Tmax, eta, umax


def main():
    psd_dir = ROOT / "runs/nist_amb2018_in625_caseB_psd"
    hyb_dir = ROOT / "runs/nist_amb2018_in625_caseB_hybrid3d"

    t_p, T_p, eta_p, u_p = summarize_csv(psd_dir / "in625_caseB_psd_diag.csv", "PSD_2087804")
    t_h, T_h, eta_h, u_h = summarize_csv(hyb_dir / "in625_caseB_hybrid3d_diag.csv", "HYBRID3D_2088685")

    for name, jpath in [
        ("PSD_2087804", psd_dir / "in625_caseB_fragmentation_metrics.json"),
        ("HYBRID3D_2088685", hyb_dir / "in625_caseB_fragmentation_metrics.json"),
    ]:
        if jpath.exists():
            d = json.loads(jpath.read_text())
            print(f"[{name} frag all]", d["frames"])

    card = json.loads((ROOT / "data/in625_amb2018_v1.json").read_text())
    t_liq = float(card["parameters"]["T_liquidus"])
    t_boil = float(card["parameters"].get("T_boil", 3005.0))

    vtks_h = sorted((hyb_dir / "vtk").glob("frame_*.vtk"))
    print("HYBRID3D vtks:", [v.name for v in vtks_h])
    plot_single(
        vtks_h[-1],
        hyb_dir / "in625_caseB_hybrid3d_final.png",
        t_liq=t_liq,
        t_boil=t_boil,
        half_y=True,
    )
    plot_strip(
        hyb_dir / "vtk",
        hyb_dir / "in625_caseB_hybrid3d_strip.png",
        n_frames=4,
        t_liq=t_liq,
        t_boil=t_boil,
        half_y=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=160)
    axes[0].plot(t_p, T_p, label="PSD Baseline (2087804)", color="#d62728", lw=1.5, alpha=0.85)
    axes[0].plot(t_h, T_h, label="Hybrid3D + Guard7 (2088685)", color="#1f77b4", lw=1.6)
    axes[0].set_xlabel("Time [us]")
    axes[0].set_ylabel("T_max [K]")
    axes[0].set_title("Peak Temperature T_max(t)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].plot(t_p, eta_p, label="PSD Baseline (mid=0.3015)", color="#d62728", lw=1.5, alpha=0.85)
    axes[1].plot(t_h, eta_h, label="Hybrid3D + Guard7 (mid=0.2911)", color="#1f77b4", lw=1.6)
    axes[1].axhline(0.2802, color="k", ls="--", lw=1.1, label="Target eta_eff = 0.2802")
    axes[1].set_xlabel("Time [us]")
    axes[1].set_ylabel("eta_eff [-]")
    axes[1].set_title("Effective Absorptivity eta_eff(t)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.suptitle("IN625_CaseB (600 us) A/B Comparison: PSD vs Hybrid 3D + 3x3x3 Guard", fontsize=12)
    fig.tight_layout()
    fig.savefig(hyb_dir / "in625_hybrid3d_vs_psd_cmp.png", dpi=160)
    plt.close(fig)
    print("PLOTS_SAVED_OK")


if __name__ == "__main__":
    main()
