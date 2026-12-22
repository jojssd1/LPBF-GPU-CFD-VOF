# Offline GPU-VOF Virtual Infrared (IR) Camera

Offline radiative post-processing module for the GPU-VOF LPBF solver, implemented on isolated branch `codex/vof-virtual-ir` without modifying the CFD solver, physics, or default configs.

> [!IMPORTANT]
> - All camera response, gain, PSF, and emissivity settings in `configs/virtual_ir/tc4_nist_style_demo.json` are **uncalibrated `synthetic` demo parameters**, NOT actual NIST calibration data.
> - The local TC4 Golden sequence (`flow3d_tc4_s3_golden_local_6um/vtk/case.pvd`, 60 frames) has frame gaps of `26.6–150.0 μs` (median `44.6 μs`), which exceed a `20 μs` exposure window. It **cannot** be treated as a true `30 kHz` continuous time series.
> - No local Inconel 718 / NIST AMB2022-03 dataset exists in this workspace; `configs/virtual_ir/in718_amb2022_03_placeholder.json` is a **placeholder only** (`is_placeholder: true`). Do NOT evaluate TC4 fields with IN718 thresholds (`1571.15 K`).

## Architecture

- `src/lpbf_ops/virtual_ir/config.py` — Typed JSON schema (`lpbf.virtual_ir.v1`), validation, and SHA256 `fingerprint()`.
- `src/lpbf_ops/virtual_ir/io_vtk.py` — `.pvd` parser (rejects `.vti` mixing, preserves non-uniform seconds) and ASCII `STRUCTURED_POINTS` reader auto-detecting legacy **C-order** (`z` fastest, used by Golden snapshots) vs **`order=F`** (`x` fastest).
- `src/lpbf_ops/virtual_ir/gpu_context.py` — GPU-resident `VirtualIRGPUContext` running Warp CUDA FP64 PLIC normal/alpha (`_vir_build_geom_kernel`), monochromatic Planck radiance, and reusable ray/scene buffers across `R1–R4` and all frames. Combined with byte-sliced VTK reading (`io_vtk.py`, skipping unused fields) and 1-thread prefetch overlap (`pipeline.py`), the full 60-frame `2.96 GB` ASCII Golden render dropped from `1378.12 s` → `83.29 s` → **`32.18 s`** (**`42.8×` end-to-end speedup**, `0.54 s/frame`, peak VRAM `56.61 MB`).
- `src/lpbf_ops/virtual_ir/interface.py` — Vectorized CPU equivalents of `lpbf_ops.plic.plic_normal` (mixed-cell-only) and `plic_alpha` (Scaramozzino–Zaleski closed-form + safeguarded Newton with convergence freeze), matching `lpbf_ops.plic` to `~1e-11` (`build_interface_geometry`: `20.5 s → 0.35 s`); metal-side one-sided temperature reconstruction strictly ignoring pure gas (`phi == 0`); 6-connected void classification.
- `src/lpbf_ops/virtual_ir/radiometry.py` — CODATA 2018 SI Planck spectral/band radiance, conductor Fresnel / Schlick / isotropic emissivity clamped to `[0, 1]`, and broadcasted radiance-to-temperature inversion (`invert_radiance_to_temperature`).
- `src/lpbf_ops/virtual_ir/raytrace.py` — FP64 CPU reference (`trace_cpu`) and NVIDIA Warp CUDA FP64 kernel (`trace_cuda`), PLIC cut-plane & iso-phi DDA, explicit `phi_hit_min` threshold (default `1e-9`, never silently drops low-`phi` cells), specular multi-bounce + seeded Lambertian diffuse MC, explicit `direct_L` / `reflected_L` / `env_L` / `remaining_weight`, with zero silent CPU↔CUDA fallback.
- `src/lpbf_ops/virtual_ir/camera.py` — Linear-radiance normalized Gaussian PSF (`mode='nearest'`), flux-conserving overlap-weighted pixel downsampling, exposure integration with `insufficient_cfd_sampling` flagging, strictly fixed global gain, `<100 DL -> 0`, `>=4095 DL -> 4095` & `saturation_mask`.
- `src/lpbf_ops/virtual_ir/inversion.py` — Saturated pixels stay `NaN` in `T_app_K` (never fabricating peak `T`) with separate `T_lower_bound_K`; optional `above_thr_mask` keeps saturated pixels whose lower bound exceeds `T_liq` inside the contiguous geometric melt-pool footprint without splitting `L`/`W`.
- `src/lpbf_ops/virtual_ir/pipeline.py` & `tools/virtual_ir.py` — `inspect`, resumable `render` (`R0–R5`), and `evaluate` (`R6`, Q1–Q5 ablations, lifecycle table, emissivity sensitivity, bounce-order sweep, diffuse MC noise check, PNG/PDF figures, unified-colorbar GIF animation, Chinese report).

## Runnable Commands

```powershell
# 1. Read-only 60-frame Golden audit
uv run --with numpy --with scipy --with matplotlib python -u tools/virtual_ir.py inspect `
  --input "<main_repo>\runs\flow3d_tc4_s3_golden_local_6um\vtk\case.pvd" `
  --scan-path "<main_repo>\data\flow3d_s3_benchmark\scan_path_flow3d_s3.json" `
  --T-liq 1928.15 `
  --out "<out_root>\audit"

# 2. Full 60-frame R0-R5 render on CUDA (resumable, FP64)
uv run --with warp-lang --with numpy --with scipy python -u tools/virtual_ir.py render `
  --input "<main_repo>\runs\flow3d_tc4_s3_golden_local_6um\vtk\case.pvd" `
  --config configs/virtual_ir/tc4_nist_style_demo.json `
  --frames all --stages R0-R5 --device cuda:0 `
  --out "<out_root>\run_nist_demo"

# 3. Evaluation, ablations, bounce convergence, emissivity sweep, figures & report
uv run --with warp-lang --with numpy --with scipy --with matplotlib --with pillow python -u tools/virtual_ir.py evaluate `
  --run "<out_root>\run_nist_demo" `
  --out "<out_root>\report" `
  --diffuse-samples 32 --key-frame 38

# 4. Acceptance tests
uv run --with pytest --with warp-lang --with numpy --with scipy pytest -v tests/test_virtual_ir.py
```

## Key TC4 Golden Findings (60 Frames, `cuda:0`)

Lightweight summary files are stored under [`docs/virtual_ir_results/`](virtual_ir_results/):
- `audit_summary.json` — `order_detected = ["C"]`, `0` warnings, `dt = 26.6–150.0 μs` (median `44.6 μs`), `max_depression = 75.0 μm`, `max_melt = 87.0 μm`.
- `evaluation_summary.json` & `report_virtual_ir_zh.md` — `render` runtime `1378.12 s`, peak VRAM `46.3 MB`, `max_rem_weight = 7.517e-3`, `T_sat_lb(4095 DL, eps=0.35) = 2828.2 K > T_liq (1928.15 K)`.
  - Across all 60 frames, multi-bounce cavity reflection adds **`+0.00` to `+145.03 μm`** (`n_neg = 0`, `n_pos = 46`) to apparent melt-pool length.
  - On mature track-3 max-depression frame (`frame 38`, `t = 1611.82 μs`): `L_R3 = 415.3 μm` → `L_R4 = 472.8 μm` (`ΔL = +57.5 μm`, `ΔW = +59.1 μm`, `sat: 11 → 37 px`), pre-PSF P95 reflection fraction `68.4%` in depression interior, `74.8%` in liquid tail, `72.2%` in solidification band.
  - Even post-laser-off (`frame 47`, `t = 2034.8 μs`, `sat = 0`): `ΔL = +30.6 μm`, `ΔW = +39.8 μm`, depression P95 reflection `33.1%`.
  - Flattening the 3D surface removes `-56.6 μm` of apparent length (`ΔT_med = -14.6 K`), matching the `no_reflection` ablation (`-57.5 μm`).
  - Bounce-order sweep (`frame 38`, vs `N=32`): `N=0` (`0.682`), `N=4` (`0.152`), `N=8` (`0.045`), `N=16` (`0.0038`).
  - Diffuse MC reference (`spp=32`): independent-seed noise rel L2 = `0.184`, diffuse vs specular rel L2 = `0.548`.
  - R6 single-band inversion P95 abs error on `frame 38`: `338.2 K` (fixed gray `eps=0.35`), `387.3 K` (true phase `eps`).
- `bounce_convergence.csv` — Bounce-order convergence table (`0..32`).
- `frame38_phi_hit_min_compare.json` — Diagnostic comparison on `frame 38` (`phi_hit_min = 1e-9 / 0.05 / 0.50`): raising `phi_hit_min` to `0.5` removes **93.6%** of top-boundary low-`phi` wisp cold specks (`266 → 17`), reduces `z > 258 μm` hits (`380 → 67`), keeps keyhole reflection strong (`dep_refl_p95: 72.5% → 65.7%`, `post_psf_med: 54.1% → 47.8%`, `sat: 15 → 36`), and shows single-pixel rear-edge sensitivity (`dL_refl: +57.5 → +7.7 μm`, `dW_refl: +59.1 → +129.7 μm`).
- `phi05/` — Clean 60-frame Golden results using `configs/virtual_ir/tc4_nist_style_demo_phi05.json` (`phi_hit_min = 0.50`, render runtime **`83.29 s`**, `ΔL_refl = +0.00` to `+65.63 μm`, `n_neg = 0`, `n_pos = 44`; on `frame 38`, `no_reflection_R3_R5` and `flattened_plane` match identically at `ΔL = -7.70 μm`, `ΔW = -129.72 μm`, `ΔT_med = -11.49 K`, `sat: 36 → 15`).

Heavy outputs (`*.npz`, `*.png`, `*.pdf`, `*.gif`, raw VTKs) are kept outside git in `virtual_ir_outputs/tc4_golden_60f/`.
