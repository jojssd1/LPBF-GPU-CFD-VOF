#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-dependency melt-pool & keyhole morphology viewer for LPBF ASCII VTK snapshots.

Reads legacy STRUCTURED_POINTS VTK files written by ``write_paraview_vtk`` in
``run_coupled_case.py`` (legacy C-order or marked F-order (nx, ny, nz) fields) using only
numpy + matplotlib (no pyvista/vtk required).

Produces:
  1. Single-frame 3-view diagnostic (X-Z longitudinal centerplane, mirrored Y-Z
     transverse cross-section at deepest keyhole/melt, mirrored X-Y top view).
  2. Multi-frame X-Z + Y-Z time-evolution strip when given a directory of VTKs.

Usage:
  # Single VTK frame
  python3 plot_meltpool_morphology.py /path/to/frame_0036.vtk -o morph_300us.png

  # Multi-frame evolution strip from a run directory (auto-picks 4 key frames)
  python3 plot_meltpool_morphology.py /path/to/runs/nist_amb2022_scan_300us_3um_v3_paper -o morph_strip.png --n-frames 4
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_lpbf_vtk(vtk_path: Path) -> dict:
    """Parse ASCII STRUCTURED_POINTS VTK written by run_coupled_case.write_paraview_vtk."""
    lines = vtk_path.read_text(encoding="utf-8", errors="replace").splitlines()
    order = "F" if "order=F" in lines[1] else "C"  # old solver snapshots had z fastest
    nx = ny = nz = 0
    origin = np.zeros(3)
    spacing = np.ones(3)
    n_pts = 0
    i = 0
    while i < len(lines):
        toks = lines[i].split()
        if not toks:
            i += 1
            continue
        key = toks[0].upper()
        if key == "DIMENSIONS":
            nx, ny, nz = int(toks[1]), int(toks[2]), int(toks[3])
        elif key == "ORIGIN":
            origin = np.array([float(toks[1]), float(toks[2]), float(toks[3])])
        elif key == "SPACING":
            spacing = np.array([float(toks[1]), float(toks[2]), float(toks[3])])
        elif key == "POINT_DATA":
            n_pts = int(toks[1])
            i += 1
            break
        i += 1

    assert nx * ny * nz == n_pts and n_pts > 0, f"Invalid VTK header in {vtk_path}"
    shape = (nx, ny, nz)
    fields: dict[str, np.ndarray] = {}

    while i < len(lines):
        toks = lines[i].split()
        if not toks:
            i += 1
            continue
        key = toks[0].upper()
        if key == "SCALARS":
            name = toks[1]
            i += 1
            if i < len(lines) and lines[i].strip().upper().startswith("LOOKUP_TABLE"):
                i += 1
            vals = np.fromstring(" ".join(lines[i : i + n_pts]), sep=" ", count=n_pts)
            fields[name] = vals.reshape(shape, order=order)
            i += n_pts
        elif key == "VECTORS":
            name = toks[1]
            i += 1
            vals = np.fromstring(" ".join(lines[i : i + n_pts]), sep=" ", count=3 * n_pts)
            fields[name] = vals.reshape(-1, 3).reshape((nx, ny, nz, 3), order=order)
            i += n_pts
        else:
            i += 1

    return {
        "nx": nx, "ny": ny, "nz": nz,
        "origin": origin, "spacing": spacing,
        "fields": fields,
        "path": vtk_path,
    }


def _infer_z0_um(phi: np.ndarray, dz_um: float) -> float:
    """Infer initial flat metal top surface z0 [um] from corner columns."""
    col_h = np.sum(phi, axis=2) * dz_um
    return float(np.median(np.concatenate([col_h[0, :], col_h[-1, :], col_h[:, -1]])))


def _metrics(data: dict, t_liq: float = 1928.15, half_y: bool = True) -> dict:
    dx, dy, dz = data["spacing"] * 1e6  # um
    phi = data["fields"]["phi"]
    T = data["fields"]["temperature_K"]
    fl = data["fields"].get("liquid_fraction", (T >= t_liq).astype(float))
    u = data["fields"].get("velocity_m_s")

    z0 = _infer_z0_um(phi, dz)
    col_h = np.sum(phi, axis=2) * dz
    kh_depth = max(0.0, z0 - float(col_h.min()))
    kh_ix, kh_iy = np.unravel_index(np.argmin(col_h), col_h.shape)

    melted = (phi > 0.5) & (T >= t_liq)
    if np.any(melted):
        ix, iy, iz = np.where(melted)
        melt_depth = max(0.0, z0 - (float(iz.min()) + 0.5) * dz)
        melt_len = (float(ix.max() - ix.min()) + 1.0) * dx
        if half_y:
            melt_width = 2.0 * (float(iy.max()) + 1.0) * dy
        else:
            melt_width = (float(iy.max() - iy.min()) + 1.0) * dy
        # Pick x-slice at deepest melt if keyhole is shallow
        iz_min_col = np.where(np.any(melted, axis=(1, 2)))[0]
        deep_ix = int(kh_ix) if kh_depth > 3.0 else int(ix[np.argmin(iz)])
    else:
        melt_depth = melt_len = melt_width = 0.0
        deep_ix = data["nx"] // 2

    u_pool_max = 0.0
    if u is not None:
        umag = np.linalg.norm(u, axis=-1)
        lmask = (phi > 0.5) & (fl > 0.5)
        if np.any(lmask):
            u_pool_max = float(umag[lmask].max())

    return {
        "z0_um": z0,
        "kh_depth_um": kh_depth,
        "melt_depth_um": melt_depth,
        "melt_width_um": melt_width,
        "melt_len_um": melt_len,
        "deep_ix": deep_ix,
        "T_max_K": float(T.max()),
        "u_pool_max": u_pool_max,
    }


def _filter_isolated_1cell(phi_3d: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Zero out 3D isolated single-cell VOF debris (phi >= thresh with 0 6-neighbors >= thresh)."""
    m = phi_3d >= thresh
    if not np.any(m):
        return phi_3d
    has_nbr = np.zeros_like(m, dtype=bool)
    has_nbr[1:, :, :] |= m[:-1, :, :]
    has_nbr[:-1, :, :] |= m[1:, :, :]
    has_nbr[:, 1:, :] |= m[:, :-1, :]
    has_nbr[:, :-1, :] |= m[:, 1:, :]
    has_nbr[:, :, 1:] |= m[:, :, :-1]
    has_nbr[:, :, :-1] |= m[:, :, 1:]
    isolated = m & (~has_nbr)
    if not np.any(isolated):
        return phi_3d
    out = phi_3d.copy()
    out[isolated] = 0.0
    return out


def _gaussian_1d(arr: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    """Separable 1-D Gaussian filter (pure NumPy, edge-clamped)."""
    if sigma <= 0.0:
        return arr
    rad = max(1, int(round(3.0 * sigma)))
    k = np.arange(-rad, rad + 1, dtype=float)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= w.sum()
    pad_w = [(rad, rad) if a == axis else (0, 0) for a in range(arr.ndim)]
    padded = np.pad(arr, pad_w, mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, w, mode="valid"), axis, padded)


def _upsample_2d(
    x: np.ndarray,
    z: np.ndarray,
    phi: np.ndarray,
    T: np.ndarray,
    factor: int = 4,
    phi_sigma_cells: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sub-grid 4x bicubic/bilinear isosurface interpolation for ParaView-grade rendering.

    Physical metrics are always computed on the raw VOF grid; this only refines
    the 2-D display slice so 3-um cell stair-steps do not distort the phi=0.5 contour.
    """
    if factor <= 1:
        return x, z, phi, T
    nz, nx = phi.shape
    xf = np.linspace(float(x[0]), float(x[-1]), (nx - 1) * factor + 1)
    zf = np.linspace(float(z[0]), float(z[-1]), (nz - 1) * factor + 1)
    try:
        from scipy.ndimage import zoom, gaussian_filter
        # Smooth phi gently (~0.55 cell) before cubic upsampling so phi=0.5 is C^2 smooth
        phi_s = gaussian_filter(phi.astype(float), sigma=phi_sigma_cells, mode="nearest") if phi_sigma_cells > 0 else phi.astype(float)
        phi_f = zoom(phi_s, (len(zf) / nz, len(xf) / nx), order=3, mode="nearest")
        T_f = zoom(T.astype(float), (len(zf) / nz, len(xf) / nx), order=3, mode="nearest")
        T_f = np.clip(T_f, float(T.min()), float(T.max()))
    except Exception:
        # Pure-NumPy bilinear upsampling + separable Gaussian smoothing
        phi_s = _gaussian_1d(_gaussian_1d(phi.astype(float), phi_sigma_cells, 0), phi_sigma_cells, 1)
        def _interp2(a):
            tmp = np.empty((nz, len(xf)), dtype=float)
            for iz in range(nz):
                tmp[iz] = np.interp(xf, x, a[iz])
            out = np.empty((len(zf), len(xf)), dtype=float)
            for ix in range(len(xf)):
                out[:, ix] = np.interp(zf, z, tmp[:, ix])
            return out
        phi_f = _interp2(phi_s)
        T_f = _interp2(T.astype(float))
    return xf, zf, phi_f, T_f


def _plot_xz(ax, data: dict, m: dict, t_liq: float, t_boil: float, title: str, show_cb: bool = False, smooth_iso: bool = True):
    dx, dy, dz = data["spacing"] * 1e6
    nx, ny, nz = data["nx"], data["ny"], data["nz"]
    x = (np.arange(nx) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dz - m["z0_um"]

    phi = data["fields"]["phi"][:, 0, :].T          # (nz, nx)
    T = data["fields"]["temperature_K"][:, 0, :].T  # (nz, nx)
    fl = data["fields"].get("liquid_fraction", (T >= t_liq).astype(float))
    if fl.ndim == 3:
        fl = fl[:, 0, :].T

    if smooth_iso:
        x_v, z_v, phi_v, T_p = _upsample_2d(x, z, phi, T, factor=4, phi_sigma_cells=0.55)
    else:
        x_v, z_v, phi_v, T_p = x, z, phi, T

    T_vis = np.ma.masked_where(phi_v < 0.5, T_p)
    ax.set_facecolor("#e8ecf0")
    im = ax.pcolormesh(x_v, z_v, T_vis, cmap="inferno", vmin=300, vmax=max(3800, min(4500, m["T_max_K"])), shading="auto")
    ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
    if np.any(phi_v < 0.5) and np.any(phi_v > 0.5):
        ax.contour(x_v, z_v, phi_v, levels=[0.5], colors=["#1a1a1a"], linewidths=1.6)
    if T_vis.count() > 0 and float(T_vis.max()) >= t_liq:
        ax.contour(x_v, z_v, T_vis, levels=[t_liq], colors=["#00e5ff"], linewidths=1.4)
    if T_vis.count() > 0 and float(T_vis.max()) >= t_boil:
        ax.contour(x_v, z_v, T_vis, levels=[t_boil], colors=["#ffee58"], linewidths=1.1, linestyles="--")

    # Publication-grade uniform-length velocity arrows colored by |u| [m/s]
    u = data["fields"].get("velocity_m_s")
    q = None
    if u is not None:
        ux = u[:, 0, :, 0].T
        uz = u[:, 0, :, 2].T
        stride = max(1, nx // 32)
        mask = (phi > 0.5) & (fl > 0.5)
        X, Z = np.meshgrid(x, z)
        sel = mask[::stride, ::stride]
        if np.any(sel):
            xs = X[::stride, ::stride][sel]
            zs = Z[::stride, ::stride][sel]
            ux_s = ux[::stride, ::stride][sel]
            uz_s = uz[::stride, ::stride][sel]
            umag_s = np.hypot(ux_s, uz_s)
            active = umag_s >= 0.05
            if np.any(active):
                u_hat_x = ux_s[active] / umag_s[active]
                u_hat_z = uz_s[active] / umag_s[active]
                arrow_len_um = 0.78 * stride * dx  # ~9.4 um uniform length on 12 um grid
                q = ax.quiver(
                    xs[active], zs[active], u_hat_x, u_hat_z, umag_s[active],
                    cmap="turbo", clim=(0.0, 5.0),
                    pivot="mid", angles="xy", scale_units="xy", scale=1.0 / arrow_len_um,
                    width=0.0038, headwidth=3.6, headlength=4.0, headaxislength=3.5,
                    edgecolor="#101010", linewidth=0.35, alpha=0.95, zorder=5,
                )

    ax.axvline((m["deep_ix"] + 0.5) * dx, color="#00e5ff", lw=0.8, ls=":", alpha=0.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("z - z0 [µm]")
    ax.set_title(title, fontsize=9.5)
    info = (f"KH={m['kh_depth_um']:.1f} µm | D={m['melt_depth_um']:.1f} µm\n"
            f"W={m['melt_width_um']:.1f} µm | Tmax={m['T_max_K']:.0f} K | u_l={m['u_pool_max']:.1f} m/s")
    ax.text(0.02, 0.04, info, transform=ax.transAxes, fontsize=8, color="white",
            bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.65, lw=0), zorder=6)
    if show_cb:
        if q is not None:
            plt.colorbar(q, ax=ax, fraction=0.032, pad=0.02, extend="max", label="|u| [m/s]")
        else:
            plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02, label="T [K]")
    return im, q


def _plot_yz(ax, data: dict, m: dict, t_liq: float, t_boil: float, half_y: bool, title: str, smooth_iso: bool = True):
    dx, dy, dz = data["spacing"] * 1e6
    ny, nz = data["ny"], data["nz"]
    ix = m["deep_ix"]
    z = (np.arange(nz) + 0.5) * dz - m["z0_um"]

    phi_h = data["fields"]["phi"][ix, :, :].T          # (nz, ny)
    T_h = data["fields"]["temperature_K"][ix, :, :].T
    if half_y:
        y_pos = (np.arange(ny) + 0.5) * dy
        y = np.concatenate([-y_pos[::-1], y_pos])
        phi = np.concatenate([phi_h[:, ::-1], phi_h], axis=1)
        T = np.concatenate([T_h[:, ::-1], T_h], axis=1)
    else:
        y = (np.arange(ny) + 0.5 - 0.5 * ny) * dy
        phi, T = phi_h, T_h

    if smooth_iso:
        y_v, z_v, phi_v, T_p = _upsample_2d(y, z, phi, T, factor=4, phi_sigma_cells=0.55)
    else:
        y_v, z_v, phi_v, T_p = y, z, phi, T

    T_vis = np.ma.masked_where(phi_v < 0.5, T_p)
    ax.set_facecolor("#e8ecf0")
    im_yz = ax.pcolormesh(y_v, z_v, T_vis, cmap="inferno", vmin=300, vmax=max(3800, min(4500, m["T_max_K"])), shading="auto")
    ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
    if np.any(phi_v < 0.5) and np.any(phi_v > 0.5):
        ax.contour(y_v, z_v, phi_v, levels=[0.5], colors=["#1a1a1a"], linewidths=1.6)
    if T_vis.count() > 0 and float(T_vis.max()) >= t_liq:
        ax.contour(y_v, z_v, T_vis, levels=[t_liq], colors=["#00e5ff"], linewidths=1.4)
    if T_vis.count() > 0 and float(T_vis.max()) >= t_boil:
        ax.contour(y_v, z_v, T_vis, levels=[t_boil], colors=["#ffee58"], linewidths=1.1, linestyles="--")

    ax.set_aspect("equal")
    ax.set_xlabel("y [µm]")
    ax.set_ylabel("z - z0 [µm]")
    dw = m["melt_depth_um"] / max(m["melt_width_um"], 1e-6)
    ax.set_title(f"{title} (x={(ix+0.5)*dx:.0f} µm, D/W={dw:.2f})", fontsize=9.5)
    return im_yz


def _plot_xy_top(ax, data: dict, m: dict, t_liq: float, half_y: bool, smooth_iso: bool = True):
    dx, dy, dz = data["spacing"] * 1e6
    nx, ny, nz = data["nx"], data["ny"], data["nz"]
    x = (np.arange(nx) + 0.5) * dx
    iz0 = min(nz - 1, max(0, int(round(m["z0_um"] / dz)) - 1))

    phi_3d = data["fields"]["phi"]
    T_3d = data["fields"]["temperature_K"]
    # Max temperature in metal across z (shows full melt footprint) & keyhole depression
    T_top_h = np.where(phi_3d > 0.5, T_3d, 300.0).max(axis=2).T  # (ny, nx)
    dep_h = np.maximum(0.0, m["z0_um"] - np.sum(phi_3d, axis=2) * dz).T  # (ny, nx)

    if half_y:
        y_pos = (np.arange(ny) + 0.5) * dy
        y = np.concatenate([-y_pos[::-1], y_pos])
        T_top = np.concatenate([T_top_h[::-1, :], T_top_h], axis=0)
        dep = np.concatenate([dep_h[::-1, :], dep_h], axis=0)
    else:
        y = (np.arange(ny) + 0.5 - 0.5 * ny) * dy
        T_top, dep = T_top_h, dep_h

    if smooth_iso:
        x_v, y_v, dep_v, T_v = _upsample_2d(x, y, dep, T_top, factor=4, phi_sigma_cells=0.55)
    else:
        x_v, y_v, dep_v, T_v = x, y, dep, T_top

    ax.pcolormesh(x_v, y_v, T_v, cmap="inferno", vmin=300, vmax=max(3800, min(4500, m["T_max_K"])), shading="auto")
    if float(T_v.max()) >= t_liq:
        ax.contour(x_v, y_v, T_v, levels=[t_liq], colors=["#00e5ff"], linewidths=1.4)
    if float(dep_v.max()) >= 5.0:
        ax.contour(x_v, y_v, dep_v, levels=[5.0, 20.0, 40.0], colors=["white"], linewidths=1.1, linestyles="--")
    ax.set_aspect("equal")
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("y [µm]")
    ax.set_title(f"Top-down projection (cyan=T_liq, white dashed=KH 5/20/40 µm)", fontsize=9.5)


def plot_single(vtk_path: Path, out_png: Path, t_liq: float, t_boil: float, half_y: bool, keep_1cell: bool = False, smooth_iso: bool = True) -> None:
    data = read_lpbf_vtk(vtk_path)
    if not keep_1cell:
        data["fields"]["phi"] = _filter_isolated_1cell(data["fields"]["phi"])
    m = _metrics(data, t_liq=t_liq, half_y=half_y)
    fig = plt.figure(figsize=(13, 7.5), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0], height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.30)
    ax_xz = fig.add_subplot(gs[0, 0])
    ax_yz = fig.add_subplot(gs[0, 1])
    ax_xy = fig.add_subplot(gs[1, :])

    im_xz, q_xz = _plot_xz(ax_xz, data, m, t_liq, t_boil, f"Longitudinal X-Z (y=0) | {vtk_path.name}", show_cb=True, smooth_iso=smooth_iso)
    im_yz = _plot_yz(ax_yz, data, m, t_liq, t_boil, half_y, "Transverse Y-Z", smooth_iso=smooth_iso)
    plt.colorbar(im_yz, ax=ax_yz, fraction=0.046, pad=0.03, label="T [K]")
    _plot_xy_top(ax_xy, data, m, t_liq, half_y, smooth_iso=smooth_iso)

    fig.suptitle(f"Melt Pool & Keyhole Morphology — {vtk_path.name}", fontsize=12, fontweight="bold")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} | KH={m['kh_depth_um']:.1f} um, D={m['melt_depth_um']:.1f} um, W={m['melt_width_um']:.1f} um, Tmax={m['T_max_K']:.0f} K")


def plot_strip(vtk_dir: Path, out_png: Path, n_frames: int, t_liq: float, t_boil: float, half_y: bool, keep_1cell: bool = False, smooth_iso: bool = True) -> None:
    vtks = sorted(vtk_dir.rglob("*.vtk"))
    if not vtks:
        raise FileNotFoundError(f"No .vtk files found under {vtk_dir}")
    idxs = np.unique(np.linspace(max(1, len(vtks) // max(n_frames, 2)), len(vtks) - 1, n_frames).astype(int))
    chosen = [vtks[i] for i in idxs]

    fig, axes = plt.subplots(len(chosen), 2, figsize=(13.2, 3.3 * len(chosen)), dpi=170,
                             gridspec_kw={"width_ratios": [1.7, 1.0], "wspace": 0.28, "hspace": 0.34})
    if len(chosen) == 1:
        axes = np.array([axes])

    im_ref, q_ref = None, None
    for r, vp in enumerate(chosen):
        data = read_lpbf_vtk(vp)
        if not keep_1cell:
            data["fields"]["phi"] = _filter_isolated_1cell(data["fields"]["phi"])
        m = _metrics(data, t_liq=t_liq, half_y=half_y)
        im_r, q_r = _plot_xz(axes[r, 0], data, m, t_liq, t_boil, f"X-Z | {vp.name}", show_cb=False, smooth_iso=smooth_iso)
        _plot_yz(axes[r, 1], data, m, t_liq, t_boil, half_y, "Y-Z", smooth_iso=smooth_iso)
        if im_ref is None:
            im_ref = im_r
        if q_ref is None and q_r is not None:
            q_ref = q_r

    # Dedicated top horizontal dual colorbars (T [K] and |u| [m/s]) — top-journal layout
    fig.subplots_adjust(top=0.90)
    if im_ref is not None:
        cax_T = fig.add_axes([0.13, 0.935, 0.32, 0.014])
        cb_T = fig.colorbar(im_ref, cax=cax_T, orientation="horizontal")
        cb_T.set_label("Temperature T [K]", fontsize=9.5, labelpad=3)
        cb_T.ax.xaxis.set_label_position("top")
    if q_ref is not None:
        cax_u = fig.add_axes([0.55, 0.935, 0.32, 0.014])
        cb_u = fig.colorbar(q_ref, cax=cax_u, orientation="horizontal", extend="max")
        cb_u.set_label("Liquid Velocity |u| [m/s] (uniform-length arrows)", fontsize=9.5, labelpad=3)
        cb_u.ax.xaxis.set_label_position("top")

    fig.suptitle(f"Melt Pool & Keyhole Evolution ({vtk_dir.name}) — dark: phi=0.5, cyan: T_liq, yellow: T_boil",
                 fontsize=11.5, fontweight="bold", y=0.992)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} ({len(chosen)} frames from {len(vtks)} VTKs)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize LPBF VOF-CFD melt pool & keyhole morphology from VTK.")
    ap.add_argument("input", type=Path, help="Single .vtk file or directory containing .vtk snapshots")
    ap.add_argument("-o", "--output", type=Path, default=Path("meltpool_morphology.png"))
    ap.add_argument("--n-frames", type=int, default=4, help="Number of frames for directory strip mode")
    ap.add_argument("--t-liq", type=float, default=1928.15, help="Liquidus temperature [K]")
    ap.add_argument("--t-boil", type=float, default=3560.0, help="Boiling temperature contour [K]")
    ap.add_argument("--full-y", action="store_true", help="Disable half-y mirror (for full-domain runs)")
    ap.add_argument("--keep-1cell", action="store_true", help="Keep isolated 1-cell VOF debris instead of filtering")
    ap.add_argument("--raw-iso", action="store_true", help="Disable 4x sub-grid isosurface interpolation (plot raw cells)")
    args = ap.parse_args()

    half_y = not args.full_y
    smooth_iso = not args.raw_iso
    if args.input.is_dir():
        plot_strip(args.input, args.output, args.n_frames, args.t_liq, args.t_boil, half_y, keep_1cell=args.keep_1cell, smooth_iso=smooth_iso)
    else:
        plot_single(args.input, args.output, args.t_liq, args.t_boil, half_y, keep_1cell=args.keep_1cell, smooth_iso=smooth_iso)


if __name__ == "__main__":
    main()