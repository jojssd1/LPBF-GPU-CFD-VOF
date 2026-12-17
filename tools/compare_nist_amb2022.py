#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare coupled VOF-CFD simulation diag CSV against NIST A-AMB2022-01 Ti-6Al-4V data.

Usage:
  python3 tools/compare_nist_amb2022.py \
      --sim-csv runs/nist_scan_diag.csv \
      --nist-csv data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv \
      --out-png runs/nist_scan_comparison.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_nist_series(path: Path, bin_us: float = 5.0):
    df = pd.read_csv(path, low_memory=False)
    t = pd.to_numeric(df["Time"], errors="coerce").to_numpy()
    p_in = pd.to_numeric(df["InputLaser"], errors="coerce").to_numpy()
    p_abs = pd.to_numeric(df["AbsoluteAbsorption"], errors="coerce").to_numpy()
    valid = np.isfinite(t) & np.isfinite(p_in) & np.isfinite(p_abs)
    t, p_in, p_abs = t[valid], p_in[valid], p_abs[valid]

    on = p_in > 10.0
    if not np.any(on):
        raise ValueError(f"No laser-on samples (InputLaser > 10 W) found in {path}")
    t0 = float(t[on][0])
    t_us = (t[on] - t0) * 1e6
    eta = p_abs[on] / np.maximum(p_in[on], 1e-9)

    # Bin into uniform windows for clean noise-reduced comparison
    t_max = float(t_us.max())
    edges = np.arange(0.0, t_max + bin_us, bin_us)
    centers, p_in_b, p_abs_b, eta_b, eta_std = [], [], [], [], []
    idx = np.digitize(t_us, edges) - 1
    for b in range(len(edges) - 1):
        m = idx == b
        if np.any(m):
            centers.append(0.5 * (edges[b] + edges[b + 1]))
            p_in_b.append(float(np.mean(p_in[on][m])))
            p_abs_b.append(float(np.mean(p_abs[on][m])))
            eta_b.append(float(np.mean(eta[m])))
            eta_std.append(float(np.std(eta[m])))
    return {
        "t_us": np.asarray(centers),
        "p_in_W": np.asarray(p_in_b),
        "p_abs_W": np.asarray(p_abs_b),
        "eta": np.asarray(eta_b),
        "eta_std": np.asarray(eta_std),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare simulation diagnostics with NIST A-AMB2022-01 absorptance.")
    ap.add_argument("--sim-csv", required=True, help="Simulation --diag-csv output")
    ap.add_argument("--nist-csv", required=True, help="NIST A-AMB2022-01 calibrated absorption CSV")
    ap.add_argument("--bin-us", type=float, default=5.0, help="NIST time-bin width [us] (default: 5.0)")
    ap.add_argument("--out-png", default=None, help="Optional output comparison PNG path")
    args = ap.parse_args()

    sim = pd.read_csv(args.sim_csv)
    nist = load_nist_series(Path(args.nist_csv), bin_us=args.bin_us)

    t_sim = sim["t_us"].to_numpy(dtype=float)
    eta_sim = sim["eta_eff"].to_numpy(dtype=float)
    p_in_sim = sim["P_in_W"].to_numpy(dtype=float) if "P_in_W" in sim.columns else None

    # Interpolate NIST binned absorptance onto simulation timestamps where laser is on
    mask = (t_sim >= nist["t_us"][0]) & (t_sim <= nist["t_us"][-1])
    if p_in_sim is not None:
        mask &= (p_in_sim > 10.0)
    if not np.any(mask):
        print("No overlapping laser-on timestamps between simulation and NIST CSV.")
        return 1

    t_cmp = t_sim[mask]
    eta_s = eta_sim[mask]
    eta_n = np.interp(t_cmp, nist["t_us"], nist["eta"])
    diff = eta_s - eta_n
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    print("=" * 72)
    print(f"NIST A-AMB2022-01 Absorptance Comparison | t = {t_cmp[0]:.1f} .. {t_cmp[-1]:.1f} us")
    print(f"  Mean eta (Sim vs NIST) : {eta_s.mean():.4f} vs {eta_n.mean():.4f}")
    print(f"  Absorptance MAE        : {mae:.4f} ({mae*100:.2f} percentage points)")
    print(f"  Absorptance RMSE       : {rmse:.4f} ({rmse*100:.2f} percentage points)")
    if "keyhole_depth_um" in sim.columns:
        print(f"  Max keyhole depth (Sim): {sim['keyhole_depth_um'].max():.2f} um")
    if "melt_depth_um" in sim.columns:
        print(f"  Max melt depth    (Sim): {sim['melt_depth_um'].max():.2f} um")
    if "melt_width_um" in sim.columns:
        print(f"  Max melt width    (Sim): {sim['melt_width_um'].max():.2f} um")
    print("=" * 72)

    # Print checkpoints every 50 us
    print(f"{'t [us]':>8s} | {'eta_NIST':>9s} | {'eta_Sim':>9s} | {'err':>8s} | {'KH_D[um]':>9s} | {'Melt_D[um]':>10s}")
    print("-" * 68)
    for tc in np.arange(25.0, t_cmp[-1] + 1e-6, 25.0):
        j = int(np.argmin(np.abs(t_cmp - tc)))
        if abs(t_cmp[j] - tc) > 5.0:
            continue
        kh = float(sim["keyhole_depth_um"].to_numpy()[mask][j]) if "keyhole_depth_um" in sim.columns else float("nan")
        md = float(sim["melt_depth_um"].to_numpy()[mask][j]) if "melt_depth_um" in sim.columns else float("nan")
        print(f"{t_cmp[j]:8.1f} | {eta_n[j]:9.4f} | {eta_s[j]:9.4f} | {eta_s[j]-eta_n[j]:+8.4f} | {kh:9.2f} | {md:10.2f}")

    if args.out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True)
        ax0, ax1 = axes

        m_n = nist["t_us"] <= t_cmp[-1] * 1.05
        ax0.fill_between(nist["t_us"][m_n],
                         nist["eta"][m_n] - nist["eta_std"][m_n],
                         nist["eta"][m_n] + nist["eta_std"][m_n],
                         color="#4c78a8", alpha=0.2, label="NIST A-AMB2022-01 (±1σ)")
        ax0.plot(nist["t_us"][m_n], nist["eta"][m_n], color="#4c78a8", lw=2.0, label="NIST Measured")
        ax0.plot(t_cmp, eta_s, color="#e45756", lw=1.8, label="GPU VOF-CFD (Ray-Trace)")
        ax0.set_ylabel("Effective Absorptivity η")
        ax0.set_ylim(0.0, 1.0)
        ax0.grid(True, alpha=0.3)
        ax0.legend(loc="best")
        ax0.set_title(f"NIST A-AMB2022-01 Ti-6Al-4V Validation (MAE={mae:.3f}, RMSE={rmse:.3f})")

        if "keyhole_depth_um" in sim.columns:
            ax1.plot(t_sim, sim["keyhole_depth_um"], color="#f58518", lw=1.8, label="Sim Keyhole Depth")
        if "melt_depth_um" in sim.columns:
            ax1.plot(t_sim, sim["melt_depth_um"], color="#54a24b", lw=1.8, label="Sim Melt Depth (T ≥ T_liq)")
        if "melt_width_um" in sim.columns:
            ax1.plot(t_sim, sim["melt_width_um"], color="#72b7b2", lw=1.5, ls="--", label="Sim Melt Width")
        ax1.set_xlabel("Time since laser-on [μs]")
        ax1.set_ylabel("Dimension [μm]")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best")

        out_p = Path(args.out_png)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_p, dpi=180)
        print(f"Saved comparison figure to: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
