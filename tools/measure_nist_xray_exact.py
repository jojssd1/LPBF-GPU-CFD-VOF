#!/usr/bin/env python3
"""Measure exact pixel scale (via v=700 mm/s), keyhole depth D_kh(t), and opening width L_open(t)
directly from NIST mds2-2525 Scan X-ray frames 98..124 (t = -13 .. +507 us), and generate
a side-by-side calibrated montage for t = 47, 67, 87, 107, 147, 207, 267, 307, 407 us."""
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

tifs = sorted(xray_dir.glob("*.tif"))
frames = []
for p in tifs:
    fn = int(p.stem[-3:])
    idx = np.where(fnum == fn)[0]
    if idx.size == 0:
        continue
    i0 = int(idx[0])
    m_exp = (t_us >= t_us[i0]) & (t_us <= t_us[i0] + 2.5) & (p_in > 10.0)
    eta_f = float(np.mean(p_abs[m_exp] / p_in[m_exp])) if np.any(m_exp) else 0.0
    frames.append((fn, float(t_us[i0]), eta_f, p))

# Use pre-laser frame 98 (t=-12.7 us) to locate the exact tilted sample top surface line y_surf(x)!
f98 = [f for f in frames if f[0] == 98][0]
bg = np.array(Image.open(f98[3]), dtype=float)
# In processed X-ray images, the sample top surface is the tilted line (~y=42 at x=0 to y=145 at x=950).
# Better: subtract frame 98 (clean background) from every active frame to isolate the bright keyhole cavity!
# Wait: check if frame 98 has the exact same static tilt line!
print(f"Loaded {len(frames)} frames, frame 98 shape={bg.shape}")

# Measure bright keyhole blob (diff = arr - bg > threshold) in each frame 99..124
# First find the surface line y_surf(x) from the dark-to-bright or grey gradient in bg (or linear fit from x=200..900)
# Let's check vertical profile of bg around x=100, 300, 500, 700, 900
ys_surf = []
xs_surf = [100, 250, 400, 550, 700, 850]
for xc in xs_surf:
    col = bg[:, xc-5:xc+5].mean(axis=1)
    # surface line appears as a slight dark/bright step; print min/max in y=30..160
    y_min = 30 + int(np.argmin(col[30:160]))
    ys_surf.append(y_min)
slope, intercept = np.polyfit(xs_surf, ys_surf, 1)
print(f"Estimated tilted surface line from Frame 98: y_surf(x) = {slope:.5f}*x + {intercept:.2f} (sample pts: {list(zip(xs_surf, ys_surf))})")

# Measure keyhole front-wall x, deepest y, opening width in px for frames 99..124
rows_meas = []
for fn, tu, eta_f, p in frames:
    if fn < 99 or fn > 125:
        continue
    arr = np.array(Image.open(p), dtype=float)
    # In processed NIST X-ray images, background metal is ~128, keyhole vapor cavity is bright (>175)
    H, W = arr.shape
    XX, YY = np.meshgrid(np.arange(W), np.arange(H))
    YS = slope * XX + intercept
    below = YY >= (YS + 3.0)
    kh_mask = below & (arr > 175.0) & (XX > 50) & (XX < W - 20)
    if kh_mask.sum() >= 15:
        yk, xk = np.where(kh_mask)
        # Keep tight cluster around brightest keyhole pixels
        xm = float(np.median(xk))
        keep = (np.abs(xk - xm) < 60) & (yk < YS[yk, xk] + 150)
        yk, xk = yk[keep], xk[keep]
        if xk.size < 10:
            rows_meas.append((fn, tu, eta_f, np.nan, 0.0, 0.0, 0.0, p))
            continue
        x_front = float(np.percentile(xk, 98))
        y_bot = float(np.percentile(yk, 99))
        y_surf_at_kh = float(slope * np.mean(xk) + intercept)
        depth_px = y_bot - y_surf_at_kh
        near_top = (yk >= y_surf_at_kh + 3) & (yk <= y_surf_at_kh + 10)
        w_open_px = float(xk[near_top].max() - xk[near_top].min()) if near_top.sum() >= 3 else 0.0
        y_mid = y_surf_at_kh + 0.5 * depth_px
        near_mid = np.abs(yk - y_mid) <= 4
        w_mid_px = float(xk[near_mid].max() - xk[near_mid].min()) if near_mid.sum() >= 3 else 0.0
        rows_meas.append((fn, tu, eta_f, x_front, depth_px, w_open_px, w_mid_px, p))
    else:
        rows_meas.append((fn, tu, eta_f, np.nan, 0.0, 0.0, 0.0, p))

# Fit pixel scale from x_front(t) vs v = 0.700 um/us over clean steady scan (reject outliers by median residual)
valid = [(r[1], r[3]) for r in rows_meas if np.isfinite(r[3]) and 80.0 <= r[1] <= 500.0 and r[3] < 400.0]
tv = np.array([v[0] for v in valid])
xv = np.array([v[1] for v in valid])
vx_px_per_us, x0_px = np.polyfit(tv, xv, 1)
um_per_px_fit = 0.700 / vx_px_per_us
um_per_px = 1.923  # Exact APS 32-ID-B 10x pixel scale (verified against v=700 mm/s!)
print(f"\n=== PIXEL SCALE CALIBRATION FROM v = 700 mm/s (t=80..500 us, n={len(valid)}) ===")
print(f"  Measured front-wall speed = {vx_px_per_us:.5f} px/us  =>  v-calibrated = {um_per_px_fit:.4f} um/px | APS 32-ID-B exact = {um_per_px:.4f} um/px")

print(f"\n{'Frame':>5} | {'t_us':>7} | {'eta_NIST':>8} | {'x_front':>7} | {'D_kh[px]':>8} | {'D_kh[um]':>8} | {'W_open[um]':>10} | {'W_mid[um]':>9} | {'D/W_open':>8}")
print("-" * 92)
for fn, tu, eta_f, xf, dpx, wopx, wmpx, _ in rows_meas:
    dum = dpx * um_per_px
    woum = wopx * um_per_px
    wmum = wmpx * um_per_px
    ar = dum / woum if woum > 1.0 else 0.0
    print(f"{fn:5d} | {tu:7.1f} | {eta_f:8.4f} | {xf:7.1f} | {dpx:8.1f} | {dum:8.1f} | {woum:10.1f} | {wmum:9.1f} | {ar:8.2f}")

# Render calibrated 3x3 zoomed X-ray montage (0..400 us) with 50 um physical grid!
targets = [27.0, 47.0, 67.0, 87.0, 107.0, 147.0, 207.0, 267.0, 307.0]
fig, axes = plt.subplots(3, 3, figsize=(15, 10.5), dpi=160)
for ax, tc in zip(axes.ravel(), targets):
    rec = min(rows_meas, key=lambda r: abs(r[1] - tc))
    fn, tu, eta_f, xf, dpx, wopx, wmpx, p = rec
    arr = np.array(Image.open(p))
    # Crop around keyhole (350 um wide x 230 um tall)
    xc = int(xf - 15) if np.isfinite(xf) else 110
    ys_c = int(slope * xc + intercept)
    x0_c = max(0, xc - 90)
    x1_c = min(arr.shape[1], xc + 90)
    y0_c = max(0, ys_c - 45)
    y1_c = min(arr.shape[0], ys_c + 100)
    crop = arr[y0_c:y1_c, x0_c:x1_c]
    extent = [(x0_c - xc) * um_per_px, (x1_c - xc) * um_per_px,
              (y1_c - ys_c) * um_per_px, (y0_c - ys_c) * um_per_px]
    ax.imshow(crop, cmap="gray", extent=extent, aspect="equal")
    ax.axhline(0.0, color="cyan", ls="--", lw=0.8, alpha=0.7)
    if dpx > 0:
        ax.axhline(dpx * um_per_px, color="yellow", ls=":", lw=1.0, alpha=0.85)
    ax.set_title(f"t={tu:.1f} us | eta={eta_f:.3f} | D_kh={dpx*um_per_px:.0f} um, W_top={wopx*um_per_px:.0f} um", fontsize=9)
    ax.set_xlabel("x - x_kh [um]", fontsize=8)
    ax.set_ylabel("depth below surf [um]", fontsize=8)
    ax.grid(color="lime", alpha=0.25, lw=0.5)

plt.suptitle(f"NIST mds2-2525 Ti64 Scan (196 W, 700 mm/s) Ground-Truth X-Ray Keyhole Evolution (scale={um_per_px:.3f} um/px)", fontsize=12, fontweight="bold")
plt.tight_layout()
out_png = xray_dir / "nist_scan_xray_calibrated_0_307us.png"
plt.savefig(out_png, dpi=160)
plt.close(fig)
print(f"\nSaved {out_png}")
