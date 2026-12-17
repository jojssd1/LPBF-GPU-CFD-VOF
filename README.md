# LPBF-GPU-CFD-VOF

GPU-Resident 3D PLIC-VOF multiphysics solver for Laser Powder Bed Fusion (LPBF) melt-pool & keyhole dynamics, built on NVIDIA Warp (FP64) with 3D Fresnel multi-reflection ray tracing.

## Core Physics Stack (`v6`)
- **Two-Phase 3D PLIC-VOF**: Weymouth-Yue conservative split advection (`|dV/V| ~ 1e-15`), FP64 GPU multigrid-preconditioned projection (`|div u| ~ 1e-6`), full momentum advection (`P0`).
- **Interface Forces**:
  - Hybrid 3D overhanging curvature + PSD curvature clamping (`P1-A`).
  - Interface-weighted 3D recoil pressure CSF with exact half-Y mirror symmetry (`RecFix`) and 3-component Ti-6Al-4V evaporation (`tc4_3comp`).
  - Full 3D density-weighted co-area Marangoni CSF (`LPBF_MARANGONI_3D=1`, `P1-B`).
  - Temperature-dependent liquid viscosity `μ_l(T)` (`LPBF_MU_OF_T=1`) loaded directly from material JSON cards.
- **Laser-Matter Interaction**:
  - Full GPU 3D Fresnel multi-reflection ray tracing (`warp_kernels.py` / `raytrace_laser.py`) with optional temperature-dependent optics and vapor-plume attenuation.
  - Offline VTK ray-tracing diagnostic & bounce/spatial energy ledger (`tools/diagnose_raytrace_vtk.py`).

## Repository Structure
- `src/lpbf_ops/` — Core GPU-resident Warp kernels, VOF advection, GFM/MG projection, forces, ray tracing, thermal-enthalpy & material models.
- `run_coupled_case.py` — Main CLI driver for coupled 3D LPBF simulations.
- `configs/` — Case configurations (NIST AMB2018-02 IN625, NIST A-AMB2022-01 Ti-6Al-4V, etc.).
- `data/` — Material property cards (`tc4_lpbf_thermal_v1.json`, `in625_amb2018_v1.json`, etc.) and NIST AM-Bench calibrated absorption data.
- `scripts/` — Reproducible NVIDIA A800 SLURM benchmark & ablation scripts.
- `tests/` — CPU/GPU FP64 parity, conservation, and physics regression test suites.
- `tools/` — Post-processing, NIST comparison, uniform-length velocity-colored morphology plotting, fragmentation audit, and offline ray-tracing diagnostics.
- `reports/` — Progress report (PDF/HTML) and diagnostic figures.

## Quick Verification
```bash
export PYTHONPATH=src
pytest tests/test_recoil_csf_fixes.py tests/test_marangoni_3d.py tests/test_mu_of_t.py
```
