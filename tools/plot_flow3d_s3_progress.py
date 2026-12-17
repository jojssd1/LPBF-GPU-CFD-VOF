"""Visualize FLOW-3D S-track 3-track TC4 benchmark progress (top-down height/T, X-Z track 1, Y-Z cross-section, eta/depth curve)
and optionally render a full-process animation (GIF/MP4) from a VTK directory."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from audit_flow3d_benchmark import (
    X_OFFSET_UM,
    Y_OFFSET_UM,
    Z_OFFSET_UM,
    load_legacy_vtk_structured_points,
)


T_LIQ = 1928.15
T_BOIL = 3188.0


def _upsample_2d(arr: np.ndarray, scale: int = 4, sigma_cells: float = 0.45) -> np.ndarray:
    """4x sub-grid bicubic/bilinear upsampling + light anti-alias for smooth contour rendering (display only)."""
    if scale <= 1:
        return arr
    try:
        from scipy.ndimage import gaussian_filter, zoom
        out = zoom(arr.astype(np.float64), float(scale), order=1, mode="nearest")
        if sigma_cells > 0.0:
            out = gaussian_filter(out, sigma=sigma_cells * scale, mode="nearest")
        return out
    except Exception:
        return arr


def _load_diag(csv_path: Path | None) -> dict[str, np.ndarray]:
    if csv_path is None or not csv_path.exists():
        return {}
    cols: dict[str, list[float]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def _top_surface_height_and_temp(phi: np.ndarray, T: np.ndarray | None, dx_um: float) -> tuple[np.ndarray, np.ndarray]:
    nx, ny, nz = phi.shape
    z_top = np.full((nx, ny), -Z_OFFSET_UM, dtype=np.float64)
    t_top = np.full((nx, ny), 300.0, dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            ks = np.where(phi[i, j, :] >= 0.5)[0]
            if ks.size > 0:
                k_top = int(ks[-1])
                z_top[i, j] = (k_top + 1) * dx_um - Z_OFFSET_UM
                if T is not None:
                    t_top[i, j] = float(T[i, j, k_top])
    return z_top, t_top


def render_frame_figure(
    vtk_path: Path,
    diag: dict[str, np.ndarray],
    out_png: Path,
    scan_json: Path | None = None,
    step_time_us: float | None = None,
) -> None:
    data = load_legacy_vtk_structured_points(vtk_path)
    phi = data["scalars"]["phi"]
    T = data["scalars"].get("temperature_K", data["scalars"].get("T"))
    nx, ny, nz = data["nx"], data["ny"], data["nz"]
    dx_um = data["dx"] * 1e6

    x_f3d = (np.arange(nx) + 0.5) * dx_um - X_OFFSET_UM
    y_f3d = (np.arange(ny) + 0.5) * dx_um - Y_OFFSET_UM
    z_f3d = (np.arange(nz) + 0.5) * dx_um - Z_OFFSET_UM

    # Infer step from filename frame_XXXXX.vtk
    stem = vtk_path.stem
    step_num = int(stem.split("_")[-1]) if "_" in stem and stem.split("_")[-1].isdigit() else 0
    t_us = step_time_us
    bx_f3d = by_f3d = None
    if diag and "step" in diag and step_num > 0:
        idx = int(np.argmin(np.abs(diag["step"] - step_num)))
        if t_us is None:
            t_us = float(diag["t_us"][idx])
        if "beam_x_um" in diag:
            bx_f3d = float(diag["beam_x_um"][idx]) - X_OFFSET_UM
            by_f3d = float(diag["beam_y_um"][idx]) - Y_OFFSET_UM
    if t_us is None:
        t_us = 0.0

    z_top, t_top = _top_surface_height_and_temp(phi, T, dx_um)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
    fig.patch.set_facecolor("white")

    # 1) Top-left: Top-down surface height Z_top(X, Y)
    ax = axes[0, 0]
    im0 = ax.imshow(
        z_top.T,
        origin="lower",
        extent=[x_f3d[0], x_f3d[-1], y_f3d[0], y_f3d[-1]],
        cmap="terrain",
        vmin=-60.0,
        vmax=90.0,
        aspect="equal",
    )
    if T is not None:
        ax.contour(x_f3d, y_f3d, t_top.T, levels=[T_LIQ], colors="red", linewidths=1.2)
    # ROI box
    ax.add_patch(Rectangle((100.0, -150.0), 800.0, 300.0, fill=False, ec="white", ls="--", lw=1.0))
    # S-path
    if scan_json and scan_json.exists():
        sc = json.loads(scan_json.read_text(encoding="utf-8"))
        for seg in sc["segments"]:
            ax.plot(
                [seg["x0_um"] - X_OFFSET_UM, seg["x1_um"] - X_OFFSET_UM],
                [seg["y0_um"] - Y_OFFSET_UM, seg["y1_um"] - Y_OFFSET_UM],
                color="cyan", lw=0.8, alpha=0.7,
            )
    if bx_f3d is not None and by_f3d is not None:
        ax.plot(bx_f3d, by_f3d, "r*", ms=9, mec="white", mew=0.6, label="Laser center")
    ax.set_title(f"Top Surface Z_top [um] (t = {t_us:.1f} us, red = T_liq)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("X_flow3d [um]")
    ax.set_ylabel("Y_flow3d [um]")
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03, label="Z_top [um]")

    # 2) Top-right: Top surface temperature T_top(X, Y)
    ax = axes[0, 1]
    t_show = np.where(z_top > -Z_OFFSET_UM + 1.0, t_top, np.nan)
    im1 = ax.imshow(
        t_show.T,
        origin="lower",
        extent=[x_f3d[0], x_f3d[-1], y_f3d[0], y_f3d[-1]],
        cmap="inferno",
        vmin=300.0,
        vmax=4500.0,
        aspect="equal",
    )
    if T is not None:
        ax.contour(x_f3d, y_f3d, t_top.T, levels=[T_LIQ, T_BOIL], colors=["cyan", "lime"], linewidths=[1.1, 0.9])
    if bx_f3d is not None and by_f3d is not None:
        ax.plot(bx_f3d, by_f3d, "w+", ms=9, mew=1.5)
    ax.set_title("Surface Temperature T [K] (cyan=T_liq 1928 K, green=T_boil 3188 K)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("X_flow3d [um]")
    ax.set_ylabel("Y_flow3d [um]")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03, label="T [K]")

    # 3) Bottom-left: Longitudinal X-Z slice along active Y (with 4x sub-grid contour interpolation)
    ax = axes[1, 0]
    y_slice_f3d = by_f3d if by_f3d is not None else -100.0
    j_sl = int(np.argmin(np.abs(y_f3d - y_slice_f3d)))
    phi_xz = phi[:, j_sl, :]
    T_xz = T[:, j_sl, :] if T is not None else np.full_like(phi_xz, 300.0)
    up = 4
    phi_xz_up = _upsample_2d(phi_xz, scale=up, sigma_cells=0.45)
    T_xz_up = _upsample_2d(T_xz, scale=up, sigma_cells=0.35)
    x_up = np.linspace(x_f3d[0], x_f3d[-1], phi_xz_up.shape[0])
    z_up = np.linspace(z_f3d[0], z_f3d[-1], phi_xz_up.shape[1])
    T_xz_masked = np.where(phi_xz_up >= 0.45, T_xz_up, np.nan)
    ax.set_facecolor("#e8eef4")
    im2 = ax.imshow(
        T_xz_masked.T,
        origin="lower",
        extent=[x_f3d[0], x_f3d[-1], z_f3d[0], z_f3d[-1]],
        cmap="inferno",
        vmin=300.0,
        vmax=4500.0,
        aspect="equal",
    )
    ax.contour(x_up, z_up, phi_xz_up.T, levels=[0.5], colors="black", linewidths=1.1)
    if T is not None:
        T_metal_up = np.where(phi_xz_up >= 0.48, T_xz_up, 300.0)
        ax.contour(x_up, z_up, T_metal_up.T, levels=[T_LIQ], colors="cyan", linewidths=1.2)
    ax.axhline(0.0, color="gray", ls=":", lw=0.9)
    ax.set_ylim(-140.0, 100.0)
    ax.set_title(f"Longitudinal X-Z Slice @ Y = {y_f3d[j_sl]:.1f} um (black: phi=0.5, cyan: T_liq)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("X_flow3d [um]")
    ax.set_ylabel("Z_flow3d [um]")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03, label="T [K]")

    # 4) Bottom-right: Live absorptivity eta_eff(t) and melt depth D(t) from DIAG_CSV
    ax = axes[1, 1]
    if diag and "t_us" in diag and len(diag["t_us"]) > 0:
        t_arr = diag["t_us"]
        l1 = ax.plot(t_arr, diag["eta_eff"] * 100.0, color="#1f77b4", lw=1.6, label="eta_eff [%]")
        ax.axhline(50.78, color="#1f77b4", ls="--", lw=1.0, alpha=0.7, label="FLOW-3D mean eta (50.78%)")
        ax.set_xlabel("Time [us]")
        ax.set_ylabel("Absorptivity eta_eff [%]", color="#1f77b4")
        ax.set_ylim(0.0, 85.0)
        ax.grid(True, alpha=0.25)

        ax2 = ax.twinx()
        l2 = ax2.plot(t_arr, diag["melt_depth_um"], color="#d62728", lw=1.5, label="Melt depth D [um]")
        ax2.set_ylabel("Melt depth below Z=0 [um]", color="#d62728")
        ax2.set_ylim(0.0, 130.0)

        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="lower right", fontsize=8.5)
        ax.set_title(f"Live Absorptivity & Melt Depth (0 -> {t_arr[-1]:.1f} us)", fontsize=10.5, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No DIAG_CSV data yet", ha="center", va="center")

    fig.suptitle("FLOW-3D AM 2025R1 Benchmark Reproduction — GPU-Resident 3D VOF (TC4, 300 W, 1.23 m/s, dx=6 um)",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot FLOW-3D S3 benchmark preview or render animation.")
    ap.add_argument("--vtk", default=None, help="Single VTK file to render")
    ap.add_argument("--vtk-dir", default=None, help="VTK directory for multi-frame GIF animation")
    ap.add_argument("--diag-csv", default=None, help="DIAG_CSV file")
    ap.add_argument("--scan-json", default="data/flow3d_s3_benchmark/scan_path_flow3d_s3.json")
    ap.add_argument("--out-png", default=None, help="Output PNG path (single frame)")
    ap.add_argument("--out-gif", default=None, help="Output GIF path (animation from --vtk-dir)")
    ap.add_argument("--fps", type=int, default=6)
    args = ap.parse_args()

    diag = _load_diag(Path(args.diag_csv) if args.diag_csv else None)
    scan_p = Path(args.scan_json) if args.scan_json else None

    if args.vtk and args.out_png:
        render_frame_figure(Path(args.vtk), diag, Path(args.out_png), scan_p)
        print(f"Saved preview -> {args.out_png}")
    elif args.vtk_dir and args.out_gif:
        from PIL import Image
        vtks = sorted(Path(args.vtk_dir).glob("frame_*.vtk"))
        tmp_dir = Path(args.out_gif).parent / "_anim_frames"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        imgs = []
        for idx, vp in enumerate(vtks):
            png_p = tmp_dir / f"f_{idx:04d}.png"
            render_frame_figure(vp, diag, png_p, scan_p)
            imgs.append(Image.open(png_p).convert("P", palette=Image.ADAPTIVE))
        if imgs:
            imgs[0].save(
                args.out_gif,
                save_all=True,
                append_images=imgs[1:],
                duration=int(1000 / max(1, args.fps)),
                loop=0,
            )
            print(f"Saved {len(imgs)}-frame animation -> {args.out_gif}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
