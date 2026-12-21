"""Generate 1:1 physical-aspect 2D slice comparisons and VTI files (with closed_pore mask)
for Job 2275521 (Conserved NOFREEZE) vs Old GOLDEN (freeze=ON).
"""
from __future__ import annotations

import base64
import struct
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


def write_vti(out_path: Path, scalars: dict[str, np.ndarray], dx_um: float) -> None:
    """Write standard VTK XML ImageData (.vti) with Fortran-order inline base64 float32."""
    nx, ny, nz = next(iter(scalars.values())).shape
    ox, oy, oz = -aud.X_OFFSET_UM, -aud.Y_OFFSET_UM, -aud.Z_OFFSET_UM
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        '<?xml version="1.0"?>\n',
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt32">\n',
        f'  <ImageData WholeExtent="0 {nx-1} 0 {ny-1} 0 {nz-1}" Origin="{ox} {oy} {oz}" Spacing="{dx_um} {dx_um} {dx_um}">\n',
        f'    <Piece Extent="0 {nx-1} 0 {ny-1} 0 {nz-1}">\n',
        '      <PointData Scalars="phi">\n',
    ]
    for name, arr in scalars.items():
        raw = np.asfortranarray(arr, dtype=np.float32).tobytes(order="F")
        hdr = struct.pack("<I", len(raw))
        b64 = base64.b64encode(hdr + raw).decode("ascii")
        parts.append(f'        <DataArray type="Float32" Name="{name}" format="binary">\n')
        parts.append(b64 + "\n")
        parts.append("        </DataArray>\n")
    parts.extend([
        "      </PointData>\n",
        "    </Piece>\n",
        "  </ImageData>\n",
        "</VTKFile>\n",
    ])
    out_path.write_text("".join(parts), encoding="utf-8")


def compute_z_top(phi: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """Sub-grid interpolated highest phi=0.5 surface height Z_top(i, j) [um]."""
    nx, ny, nz = phi.shape
    z_top = np.full((nx, ny), zs[0], dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            col = phi[i, j, :]
            idx = np.where(col >= 0.5)[0]
            if len(idx) == 0:
                continue
            k = int(idx[-1])
            if k < nz - 1 and col[k] > col[k + 1]:
                frac = (col[k] - 0.5) / max(col[k] - col[k + 1], 1e-12)
                z_top[i, j] = zs[k] + frac * (zs[k + 1] - zs[k])
            else:
                z_top[i, j] = zs[k]
    return z_top


def find_closed_pores(phi: np.ndarray, roi: np.ndarray, tau: float = 0.5) -> tuple[np.ndarray, list[dict]]:
    gas = phi < tau
    lbl, _ = ndimage.label(gas)
    border = (
        set(np.unique(lbl[:, :, -1]))
        | set(np.unique(lbl[:, :, 0]))
        | set(np.unique(lbl[0, :, :]))
        | set(np.unique(lbl[-1, :, :]))
        | set(np.unique(lbl[:, 0, :]))
        | set(np.unique(lbl[:, -1, :]))
    )
    closed = (lbl > 0) & (~np.isin(lbl, list(border)))
    cl_roi = closed & roi
    lbl_c, nc = ndimage.label(cl_roi)
    sizes = ndimage.sum(cl_roi, lbl_c, range(1, nc + 1)) if nc > 0 else np.array([])
    top_list = []
    if nc > 0:
        for rank, idx in enumerate(np.argsort(sizes)[::-1][:5], 1):
            sz = int(sizes[idx])
            coords = np.argwhere(lbl_c == idx + 1)
            top_list.append({
                "rank": rank,
                "cells": sz,
                "deq": (6.0 * sz * 216.0 / np.pi) ** (1.0 / 3.0),
                "x": coords[:, 0].mean() * 6.0 - aud.X_OFFSET_UM,
                "y": coords[:, 1].mean() * 6.0 - aud.Y_OFFSET_UM,
                "z": coords[:, 2].mean() * 6.0 - aud.Z_OFFSET_UM,
            })
    return cl_roi.astype(np.float32), top_list


def upsample_2d(arr: np.ndarray, factor: int = 4) -> np.ndarray:
    return ndimage.zoom(arr, factor, order=1)


def main() -> int:
    vtk_new = ROOT / "runs/flow3d_tc4_s3_conserved_6um/vtk/frame_37237.vtk"
    vtk_old = ROOT / "runs/flow3d_tc4_s3_golden_local_6um/vtk/frame_35262.vtk"

    print("Loading VTKs...", flush=True)
    d_new = aud.load_legacy_vtk_structured_points(vtk_new)
    d_old = aud.load_legacy_vtk_structured_points(vtk_old)

    phi_n, T_n = d_new["scalars"]["phi"], d_new["scalars"]["temperature_K"]
    phi_o, T_o = d_old["scalars"]["phi"], d_old["scalars"]["temperature_K"]
    dx_um = d_new["dx"] * 1e6
    nx, ny, nz = phi_n.shape
    xs = np.arange(nx) * dx_um - aud.X_OFFSET_UM
    ys = np.arange(ny) * dx_um - aud.Y_OFFSET_UM
    zs = np.arange(nz) * dx_um - aud.Z_OFFSET_UM
    roi = (
        ((xs >= 100) & (xs <= 900))[:, None, None]
        & ((ys >= -150) & (ys <= 150))[None, :, None]
        & ((zs >= -120) & (zs <= 90))[None, None, :]
    )

    cl_n, top_n = find_closed_pores(phi_n, roi, 0.5)
    cl_o, _ = find_closed_pores(phi_o, roi, 0.5)
    print("Top 5 pores (2275521):", top_n, flush=True)

    # Export .vti for ParaView 3D rendering
    pv_dir = ROOT / "runs/flow3d_tc4_s3_conserved_6um/paraview"
    write_vti(pv_dir / "conserved_37237.vti", {"phi": phi_n, "temperature_K": T_n, "closed_pore": cl_n}, dx_um)
    write_vti(pv_dir / "old_35262.vti", {"phi": phi_o, "temperature_K": T_o, "closed_pore": cl_o}, dx_um)
    print("Exported VTIs to", pv_dir, flush=True)

    # Compute top surface maps
    zt_n = compute_z_top(phi_n, zs)
    zt_o = compute_z_top(phi_o, zs)

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 12.5), dpi=160, facecolor="white")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.85, 0.95], hspace=0.34, wspace=0.18)

    # Row 0: Top surface Z_top (1:1 aspect)
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(zt_o.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]],
                     cmap="turbo", vmin=-40, vmax=80, aspect="equal", interpolation="bilinear")
    ax0.set_title("旧版 GOLDEN (freeze=ON, t=3.80 ms)\n顶面高度 Z_top [μm] — 粉层流失 -58.5%, 熔道塌陷", fontsize=11, fontweight="bold")
    ax0.set_xlabel("X [μm]"); ax0.set_ylabel("Y [μm]")
    ax0.add_patch(plt.Rectangle((100, -150), 800, 300, fill=False, ec="white", ls="--", lw=1.2))
    plt.colorbar(im0, ax=ax0, fraction=0.032, pad=0.02, label="Z_top [μm]")

    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(zt_n.T, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]],
                     cmap="turbo", vmin=-40, vmax=80, aspect="equal", interpolation="bilinear")
    ax1.set_title("新版 2275521 (freeze=OFF, 质量守恒, t=3.80 ms)\n顶面高度 Z_top [μm] — 三道饱满 (红圈=Top5闭孔)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("X [μm]"); ax1.set_ylabel("Y [μm]")
    ax1.add_patch(plt.Rectangle((100, -150), 800, 300, fill=False, ec="white", ls="--", lw=1.2))
    for p in top_n:
        ax1.plot(p["x"], p["y"], "o", mfc="none", mec="red", ms=10, mew=2.0)
        ax1.text(p["x"] + 14, p["y"] + 10, f"#{p['rank']} ({p['deq']:.0f}μm)", color="white",
                 fontsize=8.5, fontweight="bold", bbox=dict(fc="black", alpha=0.6, pad=1.5, ec="none"))
    plt.colorbar(im1, ax=ax1, fraction=0.032, pad=0.02, label="Z_top [μm]")

    # Row 1: Longitudinal X-Z slice at Y = -99 um (Track 1 centerline, passing through Pore #1)
    j_t1 = int(np.argmin(np.abs(ys - (-99.0))))
    ax2 = fig.add_subplot(gs[1, :])
    phi_sl = upsample_2d(phi_n[:, j_t1, :].T, 4)
    T_sl = upsample_2d(T_n[:, j_t1, :].T, 4)
    xs4 = np.linspace(xs[0], xs[-1], phi_sl.shape[1])
    zs4 = np.linspace(zs[0], zs[-1], phi_sl.shape[0])
    T_masked = np.ma.masked_where(phi_sl < 0.5, T_sl)
    ax2.set_facecolor("#eef2f7")
    im2 = ax2.imshow(T_masked, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]],
                     cmap="turbo", vmin=300, vmax=1500, aspect="equal", interpolation="bilinear")
    ax2.contour(xs4, zs4, phi_sl, levels=[0.5], colors="black", linewidths=1.2)
    ax2.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax2.set_xlim(40, 960); ax2.set_ylim(-140, 95)
    ax2.set_title(f"新版 2275521 纵剖面 X-Z @ Y = {ys[j_t1]:.0f} μm（第1道中心，1:1比例，4×等值面插值）— 可见 #1 大气泡 (45.5 μm)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("X [μm]"); ax2.set_ylabel("Z [μm]")
    ax2.annotate("#1 气泡 D=45.5 μm\n(150, -99, -8)", xy=(150, -8), xytext=(215, -85),
                 arrowprops=dict(arrowstyle="->", color="red", lw=1.8),
                 color="red", fontsize=9.5, fontweight="bold",
                 bbox=dict(fc="white", alpha=0.85, ec="red", pad=2))
    plt.colorbar(im2, ax=ax2, fraction=0.02, pad=0.015, label="T [K]")

    # Row 2: Transverse Y-Z slices (1:1 aspect) at X=497 um (FLOW-3D fixed cross-section) & X=745 um (Pore #3)
    for col_idx, (x_target, title_txt, annot) in enumerate([
        (497.0, "新版 2275521 横剖面 Y-Z @ X = 497 μm\n（对标 FLOW-3D 固定截面，1:1 比例）", None),
        (745.0, "新版 2275521 横剖面 Y-Z @ X = 745 μm\n（穿经 #3 深匙孔气泡 D=27.2 μm, Z=-54 μm）", (49, -54, "#3 匙孔气泡\nD=27.2 μm")),
    ]):
        i_sl = int(np.argmin(np.abs(xs - x_target)))
        ax = fig.add_subplot(gs[2, col_idx])
        p_s = upsample_2d(phi_n[i_sl, :, :].T, 4)
        t_s = upsample_2d(T_n[i_sl, :, :].T, 4)
        ys4 = np.linspace(ys[0], ys[-1], p_s.shape[1])
        zs4 = np.linspace(zs[0], zs[-1], p_s.shape[0])
        ax.set_facecolor("#eef2f7")
        im = ax.imshow(np.ma.masked_where(p_s < 0.5, t_s), origin="lower",
                       extent=[ys[0], ys[-1], zs[0], zs[-1]],
                       cmap="turbo", vmin=300, vmax=1500, aspect="equal", interpolation="bilinear")
        ax.contour(ys4, zs4, p_s, levels=[0.5], colors="black", linewidths=1.2)
        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        for yc in (-100, 0, 100):
            ax.axvline(yc, color="white", ls="--", lw=0.8, alpha=0.6)
        ax.set_xlim(-220, 220); ax.set_ylim(-140, 95)
        ax.set_title(title_txt, fontsize=11, fontweight="bold")
        ax.set_xlabel("Y [μm]"); ax.set_ylabel("Z [μm]")
        if annot is not None:
            ax.annotate(annot[2], xy=(annot[0], annot[1]), xytext=(annot[0] + 55, annot[1] - 45),
                        arrowprops=dict(arrowstyle="->", color="red", lw=1.8),
                        color="red", fontsize=9.5, fontweight="bold",
                        bbox=dict(fc="white", alpha=0.85, ec="red", pad=2))
        plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02, label="T [K]")

    fig.suptitle("Job 2275521 (质量/能量守恒版) vs 旧版 GOLDEN — 终态形貌与 26–46 μm 闭孔切片诊断 (t = 3.80 ms)",
                 fontsize=13.5, fontweight="bold", y=0.985)
    out_png = ROOT / "reports/conserved_2275521_vs_old_slices.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved 2D slices ->", out_png, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
