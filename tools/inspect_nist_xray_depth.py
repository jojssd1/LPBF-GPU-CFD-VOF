#!/usr/bin/env python3
"""Map NIST mds2-2525 Scan X-ray frames to exact t_us & eta_NIST and render calibrated montage."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
csv_path = ROOT / "data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv"
xray_dir = ROOT / "runs/nist_xray_frames"

df = pd.read_csv(csv_path, low_memory=False)
t = pd.to_numeric(df["Time"], errors="coerce").to_numpy()
p_in = pd.to_numeric(df["InputLaser"], errors="coerce").to_numpy()
p_abs = pd.to_numeric(df["AbsoluteAbsorption"], errors="coerce").to_numpy()
fnum = pd.to_numeric(df["FrameNumber"], errors="coerce").to_numpy()

on = np.isfinite(p_in) & (p_in > 10.0)
t0 = float(t[on][0])
t_us = (t - t0) * 1e6

# Map each available .tif frame to its exact start time & eta_NIST
tifs = sorted(xray_dir.glob("*.tif"))
print(f"Found {len(tifs)} X-ray frames in {xray_dir}")
frame_info = []
for p in tifs:
    # Last 3 digits before .tif
    fn = int(p.stem[-3:])
    idx = np.where(fnum == fn)[0]
    if idx.size == 0:
        continue
    i0 = int(idx[0])
    # Average eta over 5 us around frame exposure (2.5 us exposure)
    m_exp = (t_us >= t_us[i0]) & (t_us <= t_us[i0] + 2.5) & (p_in > 10.0)
    eta_f = float(np.mean(p_abs[m_exp] / p_in[m_exp])) if np.any(m_exp) else 0.0
    p_f = float(np.mean(p_in[m_exp])) if np.any(m_exp) else float(p_in[i0])
    frame_info.append((fn, float(t_us[i0]), p_f, eta_f, p))

print(f"{'Frame':>6} | {'t_us':>8} | {'P_in[W]':>8} | {'eta_NIST':>8} | File")
print("-" * 70)
for fn, tu, pf, ef, p in frame_info:
    if -40.0 <= tu <= 420.0:
        print(f"{fn:6d} | {tu:8.2f} | {pf:8.2f} | {ef:8.4f} | {p.name}")

# Inspect image shape & value range of first frame
im0 = np.array(Image.open(tifs[0]))
print(f"\nImage shape: {im0.shape}, dtype: {im0.dtype}, min={im0.min()}, max={im0.max()}")

# Render a clean 3x3 montage of key timestamps (~20, 40, 60, 80, 100, 140, 200, 260, 300 us)
targets = [20.0, 40.0, 60.0, 80.0, 100.0, 140.0, 200.0, 260.0, 300.0]
chosen = []
for tc in targets:
    best = min(frame_info, key=lambda x: abs(x[1] - tc))
    chosen.append(best)

# Also save one full-resolution annotated frame at t~260 us with pixel coordinates so we can measure scale bar & depth!
fig, axes = plt.subplots(3, 3, figsize=(15, 11), dpi=160)
for ax, (fn, tu, pf, ef, p) in zip(axes.ravel(), chosen):
    arr = np.array(Image.open(p))
    ax.imshow(arr, cmap="gray")
    ax.set_title(f"Frame {fn} | t={tu:.1f} us | eta={ef:.3f} (P={pf:.1f} W)", fontsize=9.5)
    # Show pixel ticks every 50 px
    ax.set_xticks(np.arange(0, arr.shape[1], 100))
    ax.set_yticks(np.arange(0, arr.shape[0], 50))
    ax.tick_params(labelsize=7)
    ax.grid(color="cyan", alpha=0.35, lw=0.6)

plt.tight_layout()
out1 = xray_dir / "nist_scan_xray_montage_0_300us.png"
plt.savefig(out1, dpi=160)
plt.close(fig)
print(f"Saved {out1}")

# Save zoomed high-res single frame at t~200 us & t~300 us with fine 10-pixel grid for exact micrometer reading
fig, axes = plt.subplots(2, 1, figsize=(13, 9), dpi=180)
for ax, tc in zip(axes, [200.0, 300.0]):
    fn, tu, pf, ef, p = min(frame_info, key=lambda x: abs(x[1] - tc))
    arr = np.array(Image.open(p))
    ax.imshow(arr, cmap="gray")
    ax.set_title(f"NIST X-Ray Ground Truth: Frame {fn} | t={tu:.1f} us | eta_NIST={ef:.4f} | shape={arr.shape}", fontsize=11)
    ax.set_xticks(np.arange(0, arr.shape[1], 50))
    ax.set_yticks(np.arange(0, arr.shape[0], 20))
    ax.grid(color="lime", alpha=0.45, lw=0.7)
plt.tight_layout()
out2 = xray_dir / "nist_scan_xray_zoom_200_300us.png"
plt.savefig(out2, dpi=180)
plt.close(fig)
print(f"Saved {out2}")
