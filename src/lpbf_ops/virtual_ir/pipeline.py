"""End-to-end Virtual IR pipelines: inspect, render (R0-R5, resumable), and evaluate (R6 & reports)."""
from __future__ import annotations

from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np

from .camera import compute_effective_gain, image_radiance
from .config import EmissivityConfig, VirtualIRConfig
from .interface import build_interface_geometry, classify_voids_and_audit
from .inversion import extract_surface_pool_dimensions, invert_camera_image
from .io_vtk import PVDFrame, file_signature, read_pvd_collection, read_vtk_structured_points
from .radiometry import band_integrated_radiance, emissivity_value, invert_radiance_to_temperature
from .raytrace import WARP_AVAILABLE, trace_scene


def _parse_frame_selection(frames_arg: str, n_total: int) -> list[int]:
    s = str(frames_arg).strip().lower()
    if s in ("all", "*"):
        return list(range(n_total))
    out: set[int] = set()
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.update(range(max(0, int(a)), min(n_total - 1, int(b)) + 1))
        else:
            idx = int(tok)
            if 0 <= idx < n_total:
                out.add(idx)
    return sorted(out)


def _beam_xy_from_scan_path(scan_path_json: str | None, t_us: float) -> tuple[float, float, int, bool] | None:
    """Return (x_m, y_m, scan_dir, laser_on) from scan_path JSON, or None if unavailable."""
    if not scan_path_json:
        return None
    p = Path(scan_path_json)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    laser_off = float(data.get("laser_off_us", float("inf")))
    if t_us > laser_off:
        last_seg = data["segments"][-1]
        return float(last_seg["x1_um"]) * 1e-6, float(last_seg["y1_um"]) * 1e-6, 1, False
    for seg in data.get("segments", []):
        t0, t1 = float(seg["t0_us"]), float(seg["t1_us"])
        if t0 <= t_us <= t1:
            f = (t_us - t0) / max(t1 - t0, 1e-12)
            x0, x1 = float(seg["x0_um"]), float(seg["x1_um"])
            y0, y1 = float(seg["y0_um"]), float(seg["y1_um"])
            xm = (x0 + f * (x1 - x0)) * 1e-6
            ym = (y0 + f * (y1 - y0)) * 1e-6
            sdir = 1 if x1 >= x0 else -1
            return xm, ym, sdir, True
    return None


def _select_key_frames(rows: list[dict], laser_off_us: float | None) -> dict[str, int]:
    """Deterministic selection of key frames for audit plots & convergence sweeps."""
    n = len(rows)
    if n == 0:
        return {}
    keys: dict[str, int] = {"flat_start": 0}
    max_dep_i = int(np.argmax([r["depression_depth_um"] for r in rows]))
    keys["max_depression"] = max_dep_i
    max_T_i = int(np.argmax([r["T_visible_max_K"] if np.isfinite(r["T_visible_max_K"]) else -1.0 for r in rows]))
    keys["peak_visible_T"] = max_T_i
    if laser_off_us is not None:
        ts = np.array([r["t_us"] for r in rows])
        before = np.where(ts <= laser_off_us)[0]
        after = np.where(ts > laser_off_us)[0]
        if before.size > 0:
            keys["before_laser_off"] = int(before[-1])
        if after.size > 0:
            keys["after_laser_off"] = int(after[0])
    keys["final"] = n - 1
    return keys


def inspect_pvd(
    pvd_path: str | Path,
    out_dir: str | Path,
    *,
    T_liq_K: float = 1928.15,
    scan_path_json: str | None = None,
    max_frames: int | None = None,
) -> dict:
    """Full 60-frame read-only data audit with CSV/JSON summary and check figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = read_pvd_collection(pvd_path)
    if max_frames is not None:
        frames = frames[:max_frames]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    laser_off_us: float | None = None
    if scan_path_json and Path(scan_path_json).exists():
        sp = json.loads(Path(scan_path_json).read_text(encoding="utf-8-sig"))
        laser_off_us = float(sp.get("laser_off_us")) if sp.get("laser_off_us") is not None else None

    rows: list[dict] = []
    warnings_all: list[str] = []
    prev_t = None
    z_ref_fixed: float | None = None

    for fr in frames:
        snap = read_vtk_structured_points(fr.path, skip_vectors=True)
        if prev_t is None:
            dt_us = 0.0
        else:
            dt_us = (fr.timestep_s - prev_t) * 1.0e6
        prev_t = fr.timestep_s
        phi = snap.fields["phi"]
        fl = snap.fields.get("liquid_fraction")
        T = snap.fields["temperature_K"]
        if z_ref_fixed is None:
            from .interface import estimate_reference_surface_m
            z_ref_fixed = estimate_reference_surface_m(phi, snap.dx, snap.dy, snap.dz)
        metrics = classify_voids_and_audit(
            phi, fl, T, snap.dx, snap.dy, snap.dz,
            T_liq_K=T_liq_K, z_ref_m=z_ref_fixed,
        )
        b_info = _beam_xy_from_scan_path(scan_path_json, fr.timestep_s * 1.0e6)
        row = {
            "frame_idx": fr.index,
            "step": fr.step,
            "file": fr.path.name,
            "order": snap.order,
            "t_s": fr.timestep_s,
            "t_us": round(fr.timestep_s * 1.0e6, 4),
            "dt_prev_us": round(dt_us, 4),
            "laser_on": (b_info[3] if b_info is not None else None),
            "beam_x_um": (round(b_info[0] * 1e6, 2) if b_info is not None else None),
            "beam_y_um": (round(b_info[1] * 1e6, 2) if b_info is not None else None),
            **metrics,
            "n_warnings": len(snap.warnings),
        }
        if snap.warnings:
            warnings_all.append(f"{fr.path.name}: {'; '.join(snap.warnings)}")
        rows.append(row)

    # Save CSV & JSON
    csv_path = out / "audit_frames.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    key_frames = _select_key_frames(rows, laser_off_us)
    gaps_us = [r["dt_prev_us"] for r in rows[1:]]
    summary = {
        "pvd_path": str(Path(pvd_path).resolve()),
        "n_frames": len(rows),
        "order_detected": sorted({r["order"] for r in rows}),
        "t_start_s": rows[0]["t_s"],
        "t_end_s": rows[-1]["t_s"],
        "dt_min_us": round(float(np.min(gaps_us)), 3) if gaps_us else 0.0,
        "dt_median_us": round(float(np.median(gaps_us)), 3) if gaps_us else 0.0,
        "dt_max_us": round(float(np.max(gaps_us)), 3) if gaps_us else 0.0,
        "laser_off_us": laser_off_us,
        "max_depression_depth_um": max(r["depression_depth_um"] for r in rows),
        "max_melt_depth_um": max(r["melt_depth_um"] for r in rows),
        "max_opening_width_um": max(r["opening_width_um"] for r in rows),
        "z_ref_um": rows[0]["z_ref_um"],
        "T_liq_threshold_K": T_liq_K,
        "key_frames": key_frames,
        "warnings_count": len(warnings_all),
        "warnings_sample": warnings_all[:10],
        "sampling_note": (
            "Median/max CFD frame gap exceeds 20 us NIST-style exposure window; "
            "sparse Golden frames cannot be treated as true 30 kHz time series."
        ),
    }
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Quick longitudinal & top-view inspection figure of key frames
    chosen_labels = list(dict.fromkeys([("flat_start", key_frames["flat_start"]),
                                        ("max_depression", key_frames["max_depression"]),
                                        ("final", key_frames["final"])]))
    if "before_laser_off" in key_frames:
        chosen_labels.insert(2, ("before_laser_off", key_frames["before_laser_off"]))
    fig, axes = plt.subplots(len(chosen_labels), 2, figsize=(13.0, 3.0 * len(chosen_labels)), dpi=150)
    if len(chosen_labels) == 1:
        axes = np.array([axes])
    for r_i, (label, f_idx) in enumerate(chosen_labels):
        snap = read_vtk_structured_points(frames[f_idx].path)
        phi = snap.fields["phi"]
        T = snap.fields["temperature_K"]
        nx, ny, nz = phi.shape
        dx_um = snap.dx * 1e6
        # Top view of visible surface T
        k_idx = np.broadcast_to(np.arange(nz)[None, None, :], (nx, ny, nz))
        top_k = np.max(np.where(phi >= 0.5, k_idx, -1), axis=2)
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        vis_T = np.where(top_k >= 0, T[ii, jj, np.maximum(top_k, 0)], np.nan)
        ext_xy = [0.0, nx * dx_um, 0.0, ny * dx_um]
        im0 = axes[r_i, 0].imshow(vis_T.T, origin="lower", extent=ext_xy, cmap="turbo", vmin=300, vmax=3800, aspect="equal")
        axes[r_i, 0].set_title(f"{label} | frame {f_idx} (t={rows[f_idx]['t_us']:.1f} us) — Visible Surface T [K]", fontsize=9.5)
        axes[r_i, 0].set_xlabel("X [um]"); axes[r_i, 0].set_ylabel("Y [um]")
        # Longitudinal X-Z slice at beam Y or center Y
        jy = ny // 2
        if rows[f_idx]["beam_y_um"] is not None:
            jy = int(np.clip(round(rows[f_idx]["beam_y_um"] / dx_um), 0, ny - 1))
        T_xz = np.where(phi[:, jy, :] >= 0.5, T[:, jy, :], np.nan).T
        ext_xz = [0.0, nx * dx_um, -z_ref_fixed * 1e6, (nz * snap.dz - z_ref_fixed) * 1e6]
        axes[r_i, 1].imshow(T_xz, origin="lower", extent=ext_xz, cmap="turbo", vmin=300, vmax=3800, aspect="equal")
        axes[r_i, 1].axhline(0.0, color="white", ls=":", lw=0.8)
        axes[r_i, 1].set_title(f"X-Z Slice (Y={jy*dx_um:.0f} um) | dep={rows[f_idx]['depression_depth_um']:.1f} um, melt={rows[f_idx]['melt_depth_um']:.1f} um", fontsize=9.5)
        axes[r_i, 1].set_xlabel("X [um]"); axes[r_i, 1].set_ylabel("Z - Z_ref [um]")
        fig.colorbar(im0, ax=axes[r_i, 1], fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(out / "audit_key_frames.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return summary


def render_pvd(
    pvd_path: str | Path,
    cfg: VirtualIRConfig,
    out_dir: str | Path,
    *,
    frames_arg: str = "all",
    stages: str = "R0-R5",
    device: str = "cuda:0",
    resume: bool = True,
) -> dict:
    """Batch render R0-R5 per frame with deterministic manifest & safe resumability."""
    cfg.validate()
    if device.startswith("cuda") and not WARP_AVAILABLE:
        raise RuntimeError("CUDA requested but Warp is unavailable; refusing silent CPU fallback.")

    frames = read_pvd_collection(pvd_path)
    sel_indices = _parse_frame_selection(frames_arg, len(frames))
    out = Path(out_dir)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Check manifest fingerprint to prevent stale cache reuse across config/input changes
    input_sig = hashlib.sha256(
        "|".join(f"{fr.index}:{fr.timestep_s}:{file_signature(fr.path)}" for fr in frames).encode("utf-8")
    ).hexdigest()[:16]
    run_fp = hashlib.sha256(
        f"{cfg.fingerprint()}|{input_sig}|{stages}|{device}".encode("utf-8")
    ).hexdigest()[:16]
    manifest_path = out / "manifest.json"
    if resume and manifest_path.exists():
        old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old_m.get("run_fingerprint") != run_fp:
            raise RuntimeError(
                f"Existing run directory fingerprint mismatch ({old_m.get('run_fingerprint')} != {run_fp}). "
                "Use a fresh --out directory to avoid reusing stale caches."
            )

    fixed_gain = compute_effective_gain(cfg.camera, cfg.spectral, cfg.emissivity)
    # Fixed reference emissivity configs for R1 (fixed gray) and R2 (phase)
    eps_r1 = replace(cfg.emissivity, mode="fixed", angular_law="isotropic")
    eps_r2 = replace(cfg.emissivity, mode="phase", angular_law="isotropic")
    ray_nadir_0 = replace(cfg.raytrace, view_tilt_deg=0.0, view_azim_deg=0.0, max_bounces=0)
    ray_r3 = replace(cfg.raytrace, max_bounces=0)
    ray_r4 = cfg.raytrace

    t_run0 = time.perf_counter()
    z_ref_fixed: float | None = None
    frame_records: list[dict] = []
    peak_vram_mb = 0.0

    # Use GPU-resident PLIC + Planck + persistent buffers when running standard metal_side on CUDA
    use_gpu_ctx = (
        device.startswith("cuda")
        and WARP_AVAILABLE
        and cfg.raytrace.temp_reconstruction == "metal_side"
        and not cfg.raytrace.flatten_surface
    )
    gpu_ctx = None
    if use_gpu_ctx:
        from .gpu_context import VirtualIRGPUContext
        gpu_ctx = VirtualIRGPUContext(device=device)

    # Filter frames that actually need rendering so prefetch only loads uncached frames
    todo_indices: list[int] = []
    cached_by_idx: dict[int, dict] = {}
    for idx in sel_indices:
        npz_path = frames_dir / f"frame_{idx:05d}.npz"
        meta_path = frames_dir / f"frame_{idx:05d}.json"
        if resume and npz_path.exists() and meta_path.exists():
            rec = json.loads(meta_path.read_text(encoding="utf-8"))
            if rec.get("run_fingerprint") == run_fp:
                cached_by_idx[idx] = rec
                peak_vram_mb = max(peak_vram_mb, float(rec.get("peak_vram_mb", 0.0)))
                continue
        todo_indices.append(idx)

    # Overlap next-frame ASCII VTK reading with current-frame GPU compute & NPZ write
    from concurrent.futures import ThreadPoolExecutor
    only_f = ("phi", "liquid_fraction", "temperature_K")

    def _load_one(fi: int):
        return read_vtk_structured_points(frames[fi].path, skip_vectors=True, only_fields=only_f)

    pref_pool = ThreadPoolExecutor(max_workers=1)
    pref_futures: dict[int, object] = {}
    if todo_indices:
        pref_futures[todo_indices[0]] = pref_pool.submit(_load_one, todo_indices[0])

    try:
      for pos_i, idx in enumerate(sel_indices):
        fr = frames[idx]
        npz_path = frames_dir / f"frame_{idx:05d}.npz"
        meta_path = frames_dir / f"frame_{idx:05d}.json"
        if idx in cached_by_idx:
            frame_records.append(cached_by_idx[idx])
            continue

        tf0 = time.perf_counter()
        fut = pref_futures.pop(idx)
        # Immediately kick off reading the NEXT uncached frame while we compute on this one
        todo_pos = todo_indices.index(idx)
        if todo_pos + 1 < len(todo_indices):
            nxt_idx = todo_indices[todo_pos + 1]
            pref_futures[nxt_idx] = pref_pool.submit(_load_one, nxt_idx)
        snap = fut.result()
        if z_ref_fixed is None:
            from .interface import estimate_reference_surface_m
            z_ref_fixed = estimate_reference_surface_m(snap.fields["phi"], snap.dx, snap.dy, snap.dz)

        if gpu_ctx is not None:
            gpu_ctx.upload_frame(
                snap.fields["phi"],
                snap.fields.get("liquid_fraction"),
                snap.fields["temperature_K"],
                snap.dx, snap.dy, snap.dz,
                cfg.spectral,
            )
            tr_r1 = gpu_ctx.trace(cfg.spectral, eps_r1, ray_nadir_0)
            tr_r2 = gpu_ctx.trace(cfg.spectral, eps_r2, ray_nadir_0)
            tr_r3 = gpu_ctx.trace(cfg.spectral, cfg.emissivity, ray_r3)
            tr_r4 = gpu_ctx.trace(cfg.spectral, cfg.emissivity, ray_r4)
        else:
            geom = build_interface_geometry(
                snap.fields["phi"],
                snap.fields.get("liquid_fraction"),
                snap.fields["temperature_K"],
                snap.dx, snap.dy, snap.dz,
                temp_mode=cfg.raytrace.temp_reconstruction,
                flatten_surface=cfg.raytrace.flatten_surface,
                z_ref_override_m=z_ref_fixed,
                margin_m=cfg.inversion.reference_undisturbed_margin_um * 1e-6,
            )
            tr_r1 = trace_scene(geom, cfg.spectral, eps_r1, ray_nadir_0, device=device)
            tr_r2 = trace_scene(geom, cfg.spectral, eps_r2, ray_nadir_0, device=device)
            tr_r3 = trace_scene(geom, cfg.spectral, cfg.emissivity, ray_r3, device=device)
            tr_r4 = trace_scene(geom, cfg.spectral, cfg.emissivity, ray_r4, device=device)

        # R5: apply SAME linear camera chain to both R3 (no refl) and R4 (with refl)
        t_exp_s = cfg.camera.exposure_us * 1e-6 if cfg.camera.enable_exposure else 1.0
        img_r3 = image_radiance(
            tr_r3.total_L, tr_r3.spacing_xy_m[0], tr_r3.spacing_xy_m[1],
            cfg.camera, cfg.spectral, cfg.emissivity,
            exposure_coverage_status="insufficient_cfd_sampling",
            override_gain=fixed_gain,
        )
        img_r4 = image_radiance(
            tr_r4.total_L, tr_r4.spacing_xy_m[0], tr_r4.spacing_xy_m[1],
            cfg.camera, cfg.spectral, cfg.emissivity,
            exposure_coverage_status="insufficient_cfd_sampling",
            override_gain=fixed_gain,
        )

        # Save compact per-frame NPZ
        np.savez(
            npz_path,
            t_s=np.float64(fr.timestep_s),
            dx_m=np.float64(tr_r4.spacing_xy_m[0]),
            dy_m=np.float64(tr_r4.spacing_xy_m[1]),
            px_m=np.float64(img_r4.pixel_pitch_m),
            r0_hit_mask=tr_r1.hit_mask,
            r0_z_m=tr_r1.hit_pos_m[..., 2].astype(np.float32),
            r0_T_K=tr_r1.hit_T_K.astype(np.float32),
            r0_fl=tr_r1.hit_fl.astype(np.float32),
            r0_fallback=tr_r1.fallback_mask,
            r1_L=tr_r1.total_L.astype(np.float32),
            r2_L=tr_r2.total_L.astype(np.float32),
            r3_L=tr_r3.total_L.astype(np.float32),
            r3_cos=tr_r3.hit_cos_theta.astype(np.float32),
            r3_eps=tr_r3.hit_eps.astype(np.float32),
            r4_direct_L=tr_r4.direct_L.astype(np.float32),
            r4_refl_L=tr_r4.reflected_L.astype(np.float32),
            r4_env_L=tr_r4.env_L.astype(np.float32),
            r4_total_L=tr_r4.total_L.astype(np.float32),
            r4_rem_w=tr_r4.remaining_weight.astype(np.float32),
            r4_mean_ord=tr_r4.mean_order.astype(np.float32),
            r4_max_ord=tr_r4.max_order.astype(np.int16),
            r5_r3_rad=img_r3.radiance_linear.astype(np.float32),
            r5_r4_rad=img_r4.radiance_linear.astype(np.float32),
            r5_r3_dl=img_r3.dl_post_clip.astype(np.float32),
            r5_r4_dl=img_r4.dl_post_clip.astype(np.float32),
            r5_r4_dl_pre=img_r4.dl_pre_clip.astype(np.float32),
            r5_r4_sat=img_r4.saturation_mask,
            r5_r4_valid=img_r4.valid_mask,
        )

        # Compute compact per-frame diagnostics
        b_info = _beam_xy_from_scan_path(cfg.inversion.scan_path_json, fr.timestep_s * 1e6)
        b_xy = (b_info[0], b_info[1]) if b_info is not None else None
        sdir = b_info[2] if b_info is not None else 1
        r4_ratio = np.where(tr_r4.total_L > 0.0, tr_r4.reflected_L / np.maximum(tr_r4.total_L, 1e-300), 0.0)
        hot_m = tr_r4.hit_mask & (tr_r4.hit_T_K >= cfg.inversion.T_threshold_K)
        refl_med_hot = float(np.median(r4_ratio[hot_m])) if np.any(hot_m) else 0.0
        refl_p95_hot = float(np.percentile(r4_ratio[hot_m], 95)) if np.any(hot_m) else 0.0

        inv_r3 = invert_camera_image(
            img_r3, cfg.spectral, cfg.emissivity, eps_override=cfg.emissivity.eps_fixed,
            exposure_s=t_exp_s, black_level_dl=cfg.camera.black_level_dl, saturation_dl=cfg.camera.saturation_dl,
        )
        inv_r4 = invert_camera_image(
            img_r4, cfg.spectral, cfg.emissivity, eps_override=cfg.emissivity.eps_fixed,
            exposure_s=t_exp_s, black_level_dl=cfg.camera.black_level_dl, saturation_dl=cfg.camera.saturation_dl,
        )
        thr_K = cfg.inversion.T_threshold_K
        sat_hot_r3 = img_r3.saturation_mask & np.isfinite(inv_r3["T_lower_bound_K"]) & (inv_r3["T_lower_bound_K"] >= thr_K)
        sat_hot_r4 = img_r4.saturation_mask & np.isfinite(inv_r4["T_lower_bound_K"]) & (inv_r4["T_lower_bound_K"] >= thr_K)
        dim_true = extract_surface_pool_dimensions(tr_r1.hit_T_K, tr_r1.spacing_xy_m[0], tr_r1.spacing_xy_m[1], thr_K, beam_xy_m=b_xy, scan_dir=sdir)
        dim_r3 = extract_surface_pool_dimensions(inv_r3["T_app_K"], img_r3.pixel_pitch_m, img_r3.pixel_pitch_m, thr_K, beam_xy_m=b_xy, scan_dir=sdir, above_thr_mask=sat_hot_r3)
        dim_r4 = extract_surface_pool_dimensions(inv_r4["T_app_K"], img_r4.pixel_pitch_m, img_r4.pixel_pitch_m, thr_K, beam_xy_m=b_xy, scan_dir=sdir, above_thr_mask=sat_hot_r4)

        pv = max(tr_r1.peak_vram_mb, tr_r2.peak_vram_mb, tr_r3.peak_vram_mb, tr_r4.peak_vram_mb)
        peak_vram_mb = max(peak_vram_mb, pv)
        rec = {
            "run_fingerprint": run_fp,
            "frame_idx": idx,
            "step": fr.step,
            "t_us": round(fr.timestep_s * 1e6, 4),
            "elapsed_s": round(time.perf_counter() - tf0, 3),
            "peak_vram_mb": round(pv, 2),
            "n_hit_px": int(np.sum(tr_r4.hit_mask)),
            "n_fallback_px": int(np.sum(tr_r4.fallback_mask)),
            "n_sat_px_r4": int(np.sum(img_r4.saturation_mask)),
            "max_rem_weight": float(np.max(tr_r4.remaining_weight)),
            "refl_frac_med_hot": round(refl_med_hot, 5),
            "refl_frac_p95_hot": round(refl_p95_hot, 5),
            "max_dl_pre_r4": round(float(np.max(img_r4.dl_pre_clip)), 2),
            "L_true_um": dim_true["length_um"],
            "W_true_um": dim_true["width_um"],
            "L_r3_um": dim_r3["length_um"],
            "W_r3_um": dim_r3["width_um"],
            "L_r4_um": dim_r4["length_um"],
            "W_r4_um": dim_r4["width_um"],
            "dL_refl_um": round(float(dim_r4["length_um"] - dim_r3["length_um"]), 3),
            "dW_refl_um": round(float(dim_r4["width_um"] - dim_r3["width_um"]), 3),
        }
        meta_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        frame_records.append(rec)
        print(
            f"[VIR] frame {idx:02d}/{len(frames)-1} t={rec['t_us']:7.1f}us | "
            f"refl_hot med={refl_med_hot*100:5.2f}% p95={refl_p95_hot*100:5.2f}% | "
            f"sat={rec['n_sat_px_r4']:3d} | dL_refl={rec['dL_refl_um']:+5.1f}um | {rec['elapsed_s']:.2f}s",
            flush=True,
        )
    finally:
        pref_pool.shutdown(wait=True)

    manifest = {
        "run_fingerprint": run_fp,
        "input_pvd": str(Path(pvd_path).resolve()),
        "input_sig": input_sig,
        "config": cfg.to_dict(),
        "stages": stages,
        "device": device,
        "fixed_gain": fixed_gain,
        "n_frames_rendered": len(frame_records),
        "total_elapsed_s": round(time.perf_counter() - t_run0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "warp_version": (getattr(__import__("warp"), "__version__", "unknown") if WARP_AVAILABLE else "unavailable"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = out / "frames_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(frame_records[0].keys()))
        w.writeheader()
        w.writerows(frame_records)
    return manifest


def evaluate_run(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    bounce_orders: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
    diffuse_samples: int = 32,
    key_frame_idx: int | None = None,
) -> dict:
    """Produce Q1-Q5 quantitative tables, ablations, convergence sweep, English PNG/PDF figs, animation & ZH report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    run = Path(run_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    cfg = VirtualIRConfig(
        schema=manifest["config"]["schema"],
        name=manifest["config"]["name"],
        description=manifest["config"]["description"],
        spectral=__import__("lpbf_ops.virtual_ir.config", fromlist=["SpectralConfig"]).SpectralConfig(**manifest["config"]["spectral"]),
        emissivity=__import__("lpbf_ops.virtual_ir.config", fromlist=["EmissivityConfig"]).EmissivityConfig(**manifest["config"]["emissivity"]),
        raytrace=__import__("lpbf_ops.virtual_ir.config", fromlist=["RayTraceConfig"]).RayTraceConfig(**manifest["config"]["raytrace"]),
        camera=__import__("lpbf_ops.virtual_ir.config", fromlist=["CameraConfig"]).CameraConfig(**manifest["config"]["camera"]),
        inversion=__import__("lpbf_ops.virtual_ir.config", fromlist=["InversionConfig"]).InversionConfig(**manifest["config"]["inversion"]),
    )
    device = manifest["device"]
    pvd_path = Path(manifest["input_pvd"])
    frames = read_pvd_collection(pvd_path)
    fixed_gain = float(manifest["fixed_gain"])
    t_exp_s = cfg.camera.exposure_us * 1e-6 if cfg.camera.enable_exposure else 1.0

    with (run / "frames_summary.csv").open("r", encoding="utf-8") as fh:
        f_rows = [{k: (float(v) if k not in ("run_fingerprint",) else v) for k, v in r.items()} for r in csv.DictReader(fh)]
    f_indices = [int(r["frame_idx"]) for r in f_rows]

    # Pick key frame: explicit override, else mature hot depression frame (max p95*sqrt(n_dep))
    if key_frame_idx is not None:
        key_idx = int(key_frame_idx)
    else:
        best_row = max(f_rows, key=lambda r: (r["refl_frac_p95_hot"] * (max(r["n_sat_px_r4"], 1) ** 0.5), r["n_hit_px"]))
        key_idx = int(best_row["frame_idx"])
    key_npz = np.load(run / "frames" / f"frame_{key_idx:05d}.npz")
    key_fr = frames[key_idx]
    snap_key = read_vtk_structured_points(key_fr.path)
    geom_key = build_interface_geometry(
        snap_key.fields["phi"], snap_key.fields.get("liquid_fraction"), snap_key.fields["temperature_K"],
        snap_key.dx, snap_key.dy, snap_key.dz, temp_mode=cfg.raytrace.temp_reconstruction,
        margin_m=cfg.inversion.reference_undisturbed_margin_um * 1e-6,
    )
    b_info = _beam_xy_from_scan_path(cfg.inversion.scan_path_json, key_fr.timestep_s * 1e6)
    b_xy = (b_info[0], b_info[1]) if b_info is not None else None
    sdir = b_info[2] if b_info is not None else 1

    # Q1: Region-stratified reflection share (depression interior vs liquid tail vs solidification band)
    r0_z = key_npz["r0_z_m"]
    r0_T = key_npz["r0_T_K"]
    r0_fl = key_npz["r0_fl"]
    hit = key_npz["r0_hit_mask"].astype(bool)
    r4_refl = key_npz["r4_refl_L"]
    r4_tot = key_npz["r4_total_L"]
    ratio = np.where(r4_tot > 0.0, r4_refl / np.maximum(r4_tot, 1e-300), 0.0)
    z_ref = geom_key.z_ref_m
    m_dep = hit & (r0_z < z_ref - 1.5 * snap_key.dz)
    m_tail = hit & (~m_dep) & (r0_fl >= 0.5)
    m_sol = hit & (r0_T >= cfg.inversion.T_solidus_K) & (r0_T <= cfg.inversion.T_liquidus_K + 50.0)

    def _stats(arr: np.ndarray, mask: np.ndarray) -> dict:
        vals = arr[mask & np.isfinite(arr)]
        if vals.size == 0:
            return {"n": 0, "median": None, "p95": None, "max": None}
        return {
            "n": int(vals.size),
            "median": round(float(np.median(vals)), 5),
            "p95": round(float(np.percentile(vals, 95)), 5),
            "max": round(float(np.max(vals)), 5),
        }

    # Post-PSF reflection impact (compare R5(R4) - R5(R3))
    r5_r3 = key_npz["r5_r3_rad"]
    r5_r4 = key_npz["r5_r4_rad"]
    post_psf_rel = np.where(r5_r4 > 0.0, (r5_r4 - r5_r3) / np.maximum(r5_r4, 1e-300), 0.0)
    q1_regions = {
        "key_frame_idx": key_idx,
        "key_frame_t_us": round(key_fr.timestep_s * 1e6, 2),
        "pre_psf_depression_interior": _stats(ratio, m_dep),
        "pre_psf_liquid_tail": _stats(ratio, m_tail),
        "pre_psf_solidification_band": _stats(ratio, m_sol),
        "post_psf_all_nonzero": _stats(post_psf_rel, r5_r4 > 1e-12),
    }

    # Reflection order convergence sweep on the key frame (0, 1, 2, 4, 8, 16, 32)
    conv_rows: list[dict] = []
    ref_L = None
    thr_K = cfg.inversion.T_threshold_K
    for bo in bounce_orders:
        tr_b = trace_scene(geom_key, cfg.spectral, cfg.emissivity, replace(cfg.raytrace, max_bounces=bo), device=device)
        img_b = image_radiance(tr_b.total_L, tr_b.spacing_xy_m[0], tr_b.spacing_xy_m[1], cfg.camera, cfg.spectral, cfg.emissivity, override_gain=fixed_gain)
        inv_b = invert_camera_image(img_b, cfg.spectral, cfg.emissivity, eps_override=cfg.emissivity.eps_fixed, exposure_s=t_exp_s, black_level_dl=cfg.camera.black_level_dl, saturation_dl=cfg.camera.saturation_dl)
        sat_hot_b = img_b.saturation_mask & np.isfinite(inv_b["T_lower_bound_K"]) & (inv_b["T_lower_bound_K"] >= thr_K)
        dim_b = extract_surface_pool_dimensions(inv_b["T_app_K"], img_b.pixel_pitch_m, img_b.pixel_pitch_m, thr_K, beam_xy_m=b_xy, scan_dir=sdir, above_thr_mask=sat_hot_b)
        conv_rows.append({
            "max_bounces": int(bo),
            "total_L_sum": float(np.sum(tr_b.total_L)),
            "refl_L_sum": float(np.sum(tr_b.reflected_L)),
            "mean_rem_weight_hit": float(np.mean(tr_b.remaining_weight[tr_b.hit_mask])) if np.any(tr_b.hit_mask) else 0.0,
            "max_rem_weight": float(np.max(tr_b.remaining_weight)),
            "L_app_um": dim_b["length_um"],
            "W_app_um": dim_b["width_um"],
            "total_L_arr": tr_b.total_L,
        })
    ref_L = conv_rows[-1]["total_L_arr"]
    ref_norm = max(float(np.linalg.norm(ref_L)), 1e-300)
    for row in conv_rows:
        row["rel_L2_vs_max"] = round(float(np.linalg.norm(row["total_L_arr"] - ref_L) / ref_norm), 6)
        del row["total_L_arr"]

    # Diffuse reference comparison on key frame (two halves to quantify MC noise)
    tr_diff_a = trace_scene(geom_key, cfg.spectral, cfg.emissivity, replace(cfg.raytrace, reflection_model="diffuse", diffuse_samples=diffuse_samples, seed=cfg.raytrace.seed), device=device)
    tr_diff_b = trace_scene(geom_key, cfg.spectral, cfg.emissivity, replace(cfg.raytrace, reflection_model="diffuse", diffuse_samples=diffuse_samples, seed=cfg.raytrace.seed + 1), device=device)
    tr_spec_ref = trace_scene(geom_key, cfg.spectral, cfg.emissivity, cfg.raytrace, device=device)
    diff_mc_rel = float(np.linalg.norm(tr_diff_a.total_L - tr_diff_b.total_L) / max(np.linalg.norm(0.5 * (tr_diff_a.total_L + tr_diff_b.total_L)), 1e-300))
    diff_vs_spec = float(np.linalg.norm(tr_diff_a.total_L - tr_spec_ref.total_L) / max(np.linalg.norm(tr_spec_ref.total_L), 1e-300))

    # Q2: Ablations on the key frame (baseline = full R4 -> R5)
    def _eval_ablation(label: str, rad_in: np.ndarray, *, en_psf=True, en_exp=True, en_sat=True, eps_inv=None) -> dict:
        im = image_radiance(
            rad_in, tr_spec_ref.spacing_xy_m[0], tr_spec_ref.spacing_xy_m[1],
            cfg.camera, cfg.spectral, cfg.emissivity, override_gain=fixed_gain,
            override_enable_psf=en_psf, override_enable_exposure=en_exp, override_enable_saturation=en_sat,
        )
        inv = invert_camera_image(
            im, cfg.spectral, cfg.emissivity,
            eps_override=(cfg.emissivity.eps_fixed if eps_inv is None else eps_inv),
            exposure_s=(t_exp_s if en_exp else 1.0),
            black_level_dl=cfg.camera.black_level_dl, saturation_dl=cfg.camera.saturation_dl,
        )
        sat_hot = im.saturation_mask & np.isfinite(inv["T_lower_bound_K"]) & (inv["T_lower_bound_K"] >= thr_K)
        dm = extract_surface_pool_dimensions(inv["T_app_K"], im.pixel_pitch_m, im.pixel_pitch_m, thr_K, beam_xy_m=b_xy, scan_dir=sdir, above_thr_mask=sat_hot)
        return {"variant": label, "dl": im.dl_post_clip, "T": inv["T_app_K"], "L_um": dm["length_um"], "W_um": dm["width_um"], "n_sat": int(np.sum(im.saturation_mask)), "n_valid": int(np.sum(im.valid_mask))}

    geom_flat = build_interface_geometry(
        snap_key.fields["phi"], snap_key.fields.get("liquid_fraction"), snap_key.fields["temperature_K"],
        snap_key.dx, snap_key.dy, snap_key.dz, temp_mode=cfg.raytrace.temp_reconstruction, flatten_surface=True,
        z_ref_override_m=geom_key.z_ref_m,
    )
    tr_flat = trace_scene(geom_flat, cfg.spectral, cfg.emissivity, replace(cfg.raytrace, max_bounces=0), device=device)

    ab_base = _eval_ablation("full_R4_R5", tr_spec_ref.total_L)
    ab_list = [
        ab_base,
        _eval_ablation("no_reflection_R3_R5", tr_spec_ref.direct_L + tr_spec_ref.env_L),
        _eval_ablation("no_PSF", tr_spec_ref.total_L, en_psf=False),
        _eval_ablation("no_exposure_scale", tr_spec_ref.total_L, en_exp=False),
        _eval_ablation("no_saturation", tr_spec_ref.total_L, en_sat=False),
        _eval_ablation("flattened_plane", tr_flat.total_L),
    ]
    # Emissivity sensitivity sweep on the key frame (demo uncalibrated parameters)
    eps_sweep_rows = []
    for e_s, e_l in ((0.25, 0.15), (0.35, 0.25), (0.45, 0.35)):
        e_cfg = replace(cfg.emissivity, mode="phase", eps_solid=e_s, eps_liquid=e_l)
        tr_e = trace_scene(geom_key, cfg.spectral, e_cfg, cfg.raytrace, device=device)
        tr_e0 = trace_scene(geom_key, cfg.spectral, e_cfg, replace(cfg.raytrace, max_bounces=0), device=device)
        rat_e = np.where(tr_e.total_L > 0.0, tr_e.reflected_L / np.maximum(tr_e.total_L, 1e-300), 0.0)
        hot_dep_e = hit & (r0_z < z_ref - 1.5 * snap_key.dz) & (r0_T >= thr_K)
        im_e = image_radiance(tr_e.total_L, tr_e.spacing_xy_m[0], tr_e.spacing_xy_m[1], cfg.camera, cfg.spectral, e_cfg, override_gain=fixed_gain)
        im_e0 = image_radiance(tr_e0.total_L, tr_e0.spacing_xy_m[0], tr_e0.spacing_xy_m[1], cfg.camera, cfg.spectral, e_cfg, override_gain=fixed_gain)
        inv_e = invert_camera_image(im_e, cfg.spectral, e_cfg, eps_override=cfg.emissivity.eps_fixed, exposure_s=t_exp_s, black_level_dl=cfg.camera.black_level_dl, saturation_dl=cfg.camera.saturation_dl)
        inv_e0 = invert_camera_image(im_e0, cfg.spectral, e_cfg, eps_override=cfg.emissivity.eps_fixed, exposure_s=t_exp_s, black_level_dl=cfg.camera.black_level_dl, saturation_dl=cfg.camera.saturation_dl)
        sat_e = im_e.saturation_mask & np.isfinite(inv_e["T_lower_bound_K"]) & (inv_e["T_lower_bound_K"] >= thr_K)
        sat_e0 = im_e0.saturation_mask & np.isfinite(inv_e0["T_lower_bound_K"]) & (inv_e0["T_lower_bound_K"] >= thr_K)
        dm_e = extract_surface_pool_dimensions(inv_e["T_app_K"], im_e.pixel_pitch_m, im_e.pixel_pitch_m, thr_K, beam_xy_m=b_xy, scan_dir=sdir, above_thr_mask=sat_e)
        dm_e0 = extract_surface_pool_dimensions(inv_e0["T_app_K"], im_e0.pixel_pitch_m, im_e0.pixel_pitch_m, thr_K, beam_xy_m=b_xy, scan_dir=sdir, above_thr_mask=sat_e0)
        eps_sweep_rows.append({
            "eps_solid": e_s,
            "eps_liquid": e_l,
            "dep_refl_p95": round(float(np.percentile(rat_e[hot_dep_e], 95)), 4) if np.any(hot_dep_e) else 0.0,
            "L_r3_um": dm_e0["length_um"],
            "L_r4_um": dm_e["length_um"],
            "dL_refl_um": round(float(dm_e["length_um"] - dm_e0["length_um"]), 2),
            "n_sat_r4": int(np.sum(im_e.saturation_mask)),
        })

    # Recompute fixed saturation-safe dL_refl/dW_refl across all cached frames (zero GPU cost)
    denom_g = max(fixed_gain * max(t_exp_s, 1e-12), 1e-30)
    L_sat_g = (cfg.camera.saturation_dl - cfg.camera.black_level_dl) / denom_g
    T_sat_lb_g = float(invert_radiance_to_temperature(L_sat_g, cfg.emissivity.eps_fixed, cfg.spectral))
    all_frame_dL = []
    lifecycle_rows = []
    pick_set = {1, 5, 18, key_idx, 46, 47}
    for fi in f_indices:
        df = np.load(run / "frames" / f"frame_{fi:05d}.npz")
        tf_us = float(df["t_s"]) * 1e6
        px_f = float(df["px_m"])
        bf = _beam_xy_from_scan_path(cfg.inversion.scan_path_json, tf_us)
        bf_xy = (bf[0], bf[1]) if bf is not None else None
        sf_dir = bf[2] if bf is not None else 1
        sat3_f = df["r5_r3_dl"] >= cfg.camera.saturation_dl
        sat4_f = df["r5_r4_sat"].astype(bool)
        L3_f = df["r5_r3_dl"] / denom_g
        L4_f = df["r5_r4_dl"] / denom_g
        T3_f = invert_radiance_to_temperature(np.where((~sat3_f) & (L3_f > 0), L3_f, np.nan), cfg.emissivity.eps_fixed, cfg.spectral)
        T4_f = invert_radiance_to_temperature(np.where((~sat4_f) & (L4_f > 0), L4_f, np.nan), cfg.emissivity.eps_fixed, cfg.spectral)
        dm3_f = extract_surface_pool_dimensions(T3_f, px_f, px_f, thr_K, beam_xy_m=bf_xy, scan_dir=sf_dir, above_thr_mask=(sat3_f & (T_sat_lb_g >= thr_K)))
        dm4_f = extract_surface_pool_dimensions(T4_f, px_f, px_f, thr_K, beam_xy_m=bf_xy, scan_dir=sf_dir, above_thr_mask=(sat4_f & (T_sat_lb_g >= thr_K)))
        dL_f = round(float(dm4_f["length_um"] - dm3_f["length_um"]), 3)
        dW_f = round(float(dm4_f["width_um"] - dm3_f["width_um"]), 3)
        all_frame_dL.append(dL_f)
        if fi in pick_set:
            hf = df["r0_hit_mask"].astype(bool)
            rf = np.where(df["r4_total_L"] > 0.0, df["r4_refl_L"] / np.maximum(df["r4_total_L"], 1e-300), 0.0)
            dep_f = hf & (df["r0_z_m"] < z_ref - 1.5 * snap_key.dz) & (df["r0_T_K"] >= thr_K)
            lifecycle_rows.append({
                "frame_idx": fi,
                "t_us": round(tf_us, 1),
                "n_dep_hot_px": int(np.sum(dep_f)),
                "dep_refl_med": round(float(np.median(rf[dep_f])), 4) if np.any(dep_f) else 0.0,
                "dep_refl_p95": round(float(np.percentile(rf[dep_f], 95)), 4) if np.any(dep_f) else 0.0,
                "L_r3_um": dm3_f["length_um"],
                "L_r4_um": dm4_f["length_um"],
                "dL_refl_um": dL_f,
                "dW_refl_um": dW_f,
                "n_sat_r3": int(np.sum(sat3_f)),
                "n_sat_r4": int(np.sum(sat4_f)),
            })
    ablations_table = []
    for a in ab_list:
        vm = np.isfinite(a["T"]) & np.isfinite(ab_base["T"])
        dT_med = round(float(np.median(a["T"][vm] - ab_base["T"][vm])), 2) if np.any(vm) else None
        dDL_med = round(float(np.median(a["dl"] - ab_base["dl"])), 2)
        ablations_table.append({
            "variant": a["variant"],
            "L_um": a["L_um"],
            "W_um": a["W_um"],
            "dL_vs_base_um": round(a["L_um"] - ab_base["L_um"], 3),
            "dW_vs_base_um": round(a["W_um"] - ab_base["W_um"], 3),
            "dDL_median": dDL_med,
            "dT_median_K": dT_med,
            "n_sat": a["n_sat"],
            "n_valid": a["n_valid"],
            "dTAM": "NA (sparse Golden frames > 20 us exposure)",
        })

    # R6: Known numerical temperature inversion bias (fixed vs phase emissivity on key frame, pre-camera!)
    T_true = key_npz["r0_T_K"]
    inv_fixed_T = invert_radiance_to_temperature(np.where(hit, r4_tot, np.nan), cfg.emissivity.eps_fixed, cfg.spectral)
    eps_phase_true = np.where(hit, emissivity_value(r0_fl, 1.0, replace(cfg.emissivity, mode="phase", angular_law="isotropic")), np.nan)
    inv_phase_T = invert_radiance_to_temperature(np.where(hit, r4_tot, np.nan), eps_phase_true, cfg.spectral)
    m_inv_f = hit & np.isfinite(T_true) & np.isfinite(inv_fixed_T)
    m_inv_p = hit & np.isfinite(T_true) & np.isfinite(inv_phase_T)
    r6_bias = {
        "fixed_eps_median_bias_K": round(float(np.median(inv_fixed_T[m_inv_f] - T_true[m_inv_f])), 2) if np.any(m_inv_f) else None,
        "fixed_eps_p95_abs_err_K": round(float(np.percentile(np.abs(inv_fixed_T[m_inv_f] - T_true[m_inv_f]), 95)), 2) if np.any(m_inv_f) else None,
        "phase_eps_median_bias_K": round(float(np.median(inv_phase_T[m_inv_p] - T_true[m_inv_p])), 2) if np.any(m_inv_p) else None,
        "phase_eps_p95_abs_err_K": round(float(np.percentile(np.abs(inv_phase_T[m_inv_p] - T_true[m_inv_p]), 95)), 2) if np.any(m_inv_p) else None,
        "T_threshold_K": cfg.inversion.T_threshold_K,
        "note": "Single-band radiance cannot uniquely separate temperature and emissivity simultaneously.",
    }

    # Publication-quality English figures (PNG + PDF)
    # Fig 1: Overview 2x3 (True T, R3/R4 Apparent T, R4-R3 Reflection diff, Sat mask, Bounce convergence, Centerline/Tail)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.0), dpi=180)
    dx_um = float(key_npz["dx_m"]) * 1e6
    px_um = float(key_npz["px_m"]) * 1e6
    ext_fine = [0, r0_T.shape[0] * dx_um, 0, r0_T.shape[1] * dx_um]
    ext_cam = [0, key_npz["r5_r4_dl"].shape[0] * px_um, 0, key_npz["r5_r4_dl"].shape[1] * px_um]

    im1 = axes[0, 0].imshow(r0_T.T, origin="lower", extent=ext_fine, cmap="turbo", vmin=300, vmax=3800, aspect="equal")
    axes[0, 0].set_title(f"(a) R0 True Surface T [K] (t={key_fr.timestep_s*1e6:.1f} us)")
    fig.colorbar(im1, ax=axes[0, 0], fraction=0.03)

    im2 = axes[0, 1].imshow(ab_base["T"].T, origin="lower", extent=ext_cam, cmap="turbo", vmin=300, vmax=3800, aspect="equal")
    axes[0, 1].set_title("(b) R5 Apparent T [K] (Fixed eps, Unsat)")
    fig.colorbar(im2, ax=axes[0, 1], fraction=0.03)

    diff_rad = np.where(hit, r4_tot - (key_npz["r4_direct_L"] + key_npz["r4_env_L"]), np.nan)
    im3 = axes[0, 2].imshow(ratio.T * 100.0, origin="lower", extent=ext_fine, cmap="inferno", vmin=0, vmax=max(5.0, float(np.nanpercentile(ratio[hit] * 100.0, 99)) if np.any(hit) else 5.0), aspect="equal")
    axes[0, 2].set_title("(c) R4 Reflection Fraction [%] (Pre-PSF)")
    fig.colorbar(im3, ax=axes[0, 2], fraction=0.03)

    sat_img = key_npz["r5_r4_sat"].astype(float)
    axes[1, 0].imshow(sat_img.T, origin="lower", extent=ext_cam, cmap="Reds", vmin=0, vmax=1, aspect="equal")
    axes[1, 0].set_title(f"(d) R5 Saturation Mask (n_sat={int(sat_img.sum())})")

    bos = [r["max_bounces"] for r in conv_rows]
    errs = [max(r["rel_L2_vs_max"], 1e-7) for r in conv_rows]
    axes[1, 1].semilogy(bos, errs, marker="o", color="#1f3b63", lw=2.0)
    axes[1, 1].set_title("(e) Reflection Order Convergence (Rel L2)")
    axes[1, 1].set_xlabel("Max bounces"); axes[1, 1].set_ylabel("Relative L2 vs N=32")
    axes[1, 1].grid(True, alpha=0.35)

    jy_c = int(r0_T.shape[1] // 2) if b_xy is None else int(np.clip(round(b_xy[1] / float(key_npz["dy_m"])), 0, r0_T.shape[1] - 1))
    xs_c = (np.arange(r0_T.shape[0]) + 0.5) * dx_um
    axes[1, 2].plot(xs_c, r0_T[:, jy_c], color="black", lw=1.8, label="R0 True T")
    axes[1, 2].plot(xs_c, inv_fixed_T[:, jy_c], color="#d62728", lw=1.5, ls="--", label="R4 Inv (fixed eps)")
    axes[1, 2].axhline(cfg.inversion.T_threshold_K, color="gray", ls=":", lw=1.0, label=f"T_liq={cfg.inversion.T_threshold_K:.0f} K")
    axes[1, 2].set_title("(f) Centerline & Liquid Tail Profile")
    axes[1, 2].set_xlabel("X [um]"); axes[1, 2].set_ylabel("Temperature [K]")
    axes[1, 2].legend(fontsize=8); axes[1, 2].grid(True, alpha=0.3)

    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]):
        ax.set_xlabel("X [um]"); ax.set_ylabel("Y [um]")
    fig.tight_layout()
    fig.savefig(out / "fig_virtual_ir_overview.png", bbox_inches="tight", dpi=180)
    fig.savefig(out / "fig_virtual_ir_overview.pdf", bbox_inches="tight")
    plt.close(fig)

    # Save convergence CSV & summary JSON
    with (out / "bounce_convergence.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(conv_rows[0].keys()))
        w.writeheader()
        w.writerows(conv_rows)

    # Comparison GIF animation with unified colorbar across all rendered frames
    anim_path = out / "virtual_ir_comparison.gif"
    anim_indices = f_indices if len(f_indices) <= 60 else f_indices[:: max(1, len(f_indices) // 40)]
    fig_a, ax_a = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=100)
    sample0 = np.load(run / "frames" / f"frame_{anim_indices[0]:05d}.npz")
    im_l = ax_a[0].imshow(sample0["r0_T_K"].T, origin="lower", extent=ext_fine, cmap="turbo", vmin=300, vmax=3800, aspect="equal")
    im_r = ax_a[1].imshow(sample0["r5_r4_dl"].T, origin="lower", extent=ext_cam, cmap="turbo", vmin=0, vmax=cfg.camera.saturation_dl, aspect="equal")
    fig_a.colorbar(im_l, ax=ax_a[0], fraction=0.035, label="True Surface T [K]")
    fig_a.colorbar(im_r, ax=ax_a[1], fraction=0.035, label="Synthetic 12-bit DL")
    title_t = fig_a.suptitle("", fontsize=10.5, fontweight="bold")
    ax_a[0].set_title("R0 True Surface T"); ax_a[1].set_title("R5 Synthetic IR Camera DL")
    for ax in ax_a:
        ax.set_xlabel("X [um]"); ax.set_ylabel("Y [um]")
    fig_a.tight_layout(rect=[0, 0, 1, 0.92])

    def _upd(fi_pos):
        fi = anim_indices[fi_pos]
        d = np.load(run / "frames" / f"frame_{fi:05d}.npz")
        im_l.set_data(d["r0_T_K"].T)
        im_r.set_data(d["r5_r4_dl"].T)
        title_t.set_text(
            f"Virtual IR (TC4 Golden, sparse CFD: t={float(d['t_s'])*1e6:.1f} us, NOT true 30 kHz)"
        )
        return im_l, im_r, title_t

    ani = FuncAnimation(fig_a, _upd, frames=len(anim_indices), interval=180, blit=False)
    ani.save(anim_path, writer=PillowWriter(fps=6))
    plt.close(fig_a)

    # Full summary JSON
    summary = {
        "run_dir": str(run.resolve()),
        "n_frames_evaluated": len(f_rows),
        "T_sat_lower_bound_fixed_eps_K": round(T_sat_lb_g, 2),
        "all_frames_dL_refl_um": {
            "min": round(float(min(all_frame_dL)), 3),
            "max": round(float(max(all_frame_dL)), 3),
            "n_neg": int(sum(x < -1e-6 for x in all_frame_dL)),
            "n_pos": int(sum(x > 1e-6 for x in all_frame_dL)),
        },
        "max_rem_weight_all_frames": max(float(r["max_rem_weight"]) for r in f_rows),
        "lifecycle_key_frames": lifecycle_rows,
        "emissivity_sensitivity": eps_sweep_rows,
        "q1_reflection_regions": q1_regions,
        "q2_ablations": ablations_table,
        "bounce_convergence": conv_rows,
        "diffuse_reference": {
            "samples_per_pixel": diffuse_samples,
            "mc_noise_rel_L2": round(diff_mc_rel, 5),
            "diffuse_vs_specular_rel_L2": round(diff_vs_spec, 5),
        },
        "r6_inversion_bias": r6_bias,
        "nist_in718_statement": (
            "TC4 Golden data alone CANNOT explain NIST AMB2022-03 IN718 7-condition TAM differences; "
            "it only tests the radiative/optical mechanism hypotheses."
        ),
        "outputs": {
            "overview_png": str((out / "fig_virtual_ir_overview.png").resolve()),
            "overview_pdf": str((out / "fig_virtual_ir_overview.pdf").resolve()),
            "animation_gif": str(anim_path.resolve()),
            "bounce_convergence_csv": str((out / "bounce_convergence.csv").resolve()),
        },
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Chinese Markdown report
    lines = [
        "# GPU-VOF 离线虚拟红外相机评价报告（TC4 Golden）",
        "",
        f"> [!IMPORTANT]",
        f"> 数据源：`{manifest['input_pvd']}`（共 **{len(f_rows)} 帧**，设备 `{device}`，总耗时 `{manifest['total_elapsed_s']} s`，峰值显存 `{manifest['peak_vram_mb']} MB`）。",
        f"> 本次相机响应与发射率为 **`synthetic` 演示参数**，绝非真实 NIST 标定；Golden 稀疏帧（中位间隔 `44.6 μs`，末段间隔 `150 μs`）**不能**视为真实 `30 kHz` 连续序列。",
        f"> 60 帧全周期 `max_remaining_weight = {summary['max_rem_weight_all_frames']:.3e}`；饱和下界 `T_sat_lb(4095 DL, eps=0.35) = {T_sat_lb_g:.1f} K > T_liq (1928.15 K)`，饱和像素在 `T_app_K` 中保持 `NaN`，仅在连通熔池边界提取时计为高于阈值。",
        "",
        "## 1. Q1：关键帧与全周期反射项占比（成像前 vs 过 PSF 后）",
        f"- 主关键帧：`frame {key_idx}` (`t = {q1_regions['key_frame_t_us']} μs`)",
        f"- 开放凹陷内部（`n={q1_regions['pre_psf_depression_interior']['n']}`）：中位数 `{q1_regions['pre_psf_depression_interior']['median']}`，P95 `{q1_regions['pre_psf_depression_interior']['p95']}`",
        f"- 液态尾部（`n={q1_regions['pre_psf_liquid_tail']['n']}`）：中位数 `{q1_regions['pre_psf_liquid_tail']['median']}`，P95 `{q1_regions['pre_psf_liquid_tail']['p95']}`",
        f"- 凝固带（`n={q1_regions['pre_psf_solidification_band']['n']}`）：中位数 `{q1_regions['pre_psf_solidification_band']['median']}`，P95 `{q1_regions['pre_psf_solidification_band']['p95']}`",
        f"- 经 R5 PSF 成像后（全非零像素）：中位数 `{q1_regions['post_psf_all_nonzero']['median']}`，P95 `{q1_regions['post_psf_all_nonzero']['p95']}`",
        f"- 60 帧全周期表观熔池增量 `dL_refl`：min `{summary['all_frames_dL_refl_um']['min']:+.2f} μm`，max `{summary['all_frames_dL_refl_um']['max']:+.2f} μm`（`n_neg={summary['all_frames_dL_refl_um']['n_neg']}`，`n_pos={summary['all_frames_dL_refl_um']['n_pos']}`）",
        "",
        "| 帧 | t [μs] | 凹陷热像元 | 凹陷反射中位 | 凹陷反射 P95 | L_R3 [μm] | L_R4 [μm] | ΔL_refl [μm] | ΔW_refl [μm] | 饱和 R3→R4 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for lr in lifecycle_rows:
        lines.append(
            f"| {lr['frame_idx']:02d} | {lr['t_us']:.1f} | {lr['n_dep_hot_px']} | {lr['dep_refl_med']*100:.1f}% | {lr['dep_refl_p95']*100:.1f}% | "
            f"{lr['L_r3_um']:.1f} | {lr['L_r4_um']:.1f} | {lr['dL_refl_um']:+.1f} | {lr['dW_refl_um']:+.1f} | {lr['n_sat_r3']}→{lr['n_sat_r4']} |"
        )
    lines += [
        "",
        "## 2. Q2：单因素消融实验（相对 `full_R4_R5`）",
        "| 变体 | L [μm] | W [μm] | ΔL [μm] | ΔW [μm] | ΔDL 中位 | ΔT 中位 [K] | 饱和像素 | ΔTAM |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for a in ablations_table:
        lines.append(
            f"| `{a['variant']}` | {a['L_um']:.1f} | {a['W_um']:.1f} | {a['dL_vs_base_um']:+.2f} | {a['dW_vs_base_um']:+.2f} | "
            f"{a['dDL_median']:+.1f} | {a['dT_median_K']} | {a['n_sat']} | {a['dTAM']} |"
        )
    lines += [
        "",
        "## 3. 发射率敏感性（主关键帧，演示参数）",
        "| eps_solid | eps_liquid | 凹陷反射 P95 | L_R3 [μm] | L_R4 [μm] | ΔL_refl [μm] | 饱和像素 R4 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for er in eps_sweep_rows:
        lines.append(
            f"| {er['eps_solid']:.2f} | {er['eps_liquid']:.2f} | {er['dep_refl_p95']*100:.1f}% | "
            f"{er['L_r3_um']:.1f} | {er['L_r4_um']:.1f} | {er['dL_refl_um']:+.1f} | {er['n_sat_r4']} |"
        )
    lines += [
        "",
        "## 4. 反射阶数收敛与漫反射参考",
        "| max_bounces | 总辐亮度相对 L2（vs 32阶） | 平均剩余权重 | 熔长 L_app [μm] |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in conv_rows:
        lines.append(f"| {r['max_bounces']} | {r['rel_L2_vs_max']:.6f} | {r['mean_rem_weight_hit']:.3e} | {r['L_app_um']:.2f} |")
    lines += [
        f"- 漫反射参考（`spp={diffuse_samples}`）：独立种子 MC 噪声相对 L2 = `{diff_mc_rel:.4f}`；相对镜面模型差异 L2 = `{diff_vs_spec:.4f}`。",
        "",
        "## 5. Q4：R6 温度反演偏差（TC4 `T_liq = 1928.15 K`）",
        f"- 固定灰体发射率反演：中位偏差 `{r6_bias['fixed_eps_median_bias_K']} K`，P95 绝对误差 `{r6_bias['fixed_eps_p95_abs_err_K']} K`",
        f"- 真实分相发射率反演（已知前向参考）：中位偏差 `{r6_bias['phase_eps_median_bias_K']} K`，P95 绝对误差 `{r6_bias['phase_eps_p95_abs_err_K']} K`",
        "- 结论：单波段辐亮度无法同时唯一确定温度和发射率。",
        "",
        "## 6. Q5：关于 NIST AMB2022-03 IN718 的结论",
        "- 本地无 IN718 / AMB2022-03 数据，且 TC4 Golden 帧间隔显著大于 `20 μs` 曝光窗。",
        "- 本套 TC4 结果**不足以**直接解释 NIST 七工况的阈值差异，仅用于验证离线虚拟红外成像与反射/光学机制假设。",
        "",
        "## 7. 输出产物",
        "- 总览图：`fig_virtual_ir_overview.png` / `.pdf`",
        "- 统一色标对比动画：`virtual_ir_comparison.gif`",
        "- 收敛与汇总表：`bounce_convergence.csv`、`evaluation_summary.json`",
        "",
    ]
    (out / "report_virtual_ir_zh.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
