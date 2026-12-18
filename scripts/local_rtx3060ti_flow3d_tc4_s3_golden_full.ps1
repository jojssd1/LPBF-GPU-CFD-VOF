$ErrorActionPreference = "Continue"
$Root = "c:\Users\user\WorkBuddy\2026-11-28-03-00-24\vof3d_solver_gpu_resident_20261201"
Set-Location $Root

$OutDir = "runs\flow3d_tc4_s3_golden_local_6um"
New-Item -ItemType Directory -Force -Path "$OutDir\vtk" | Out-Null

# Environment: D15 frozen baseline + Production Golden Parameters
$env:PYTHONPATH = "$Root\src"
$env:LPBF_GPU_RESIDENT = "1"
$env:LPBF_EVAP_MODEL = "single"
$env:LPBF_K_LIQUID_CLAMP = "34.02"
$env:LPBF_SIGMA_OF_T = "1"
$env:LPBF_CSF_RECOIL_LIT = "1"
$env:LPBF_RECOIL_NET = "1"
$env:LPBF_SPATTER_GUARD = "1"
$env:LPBF_OPEN_TOP_P = "1"
$env:LPBF_RELEASE_KEYHOLE_DAMPING = "1"
$env:LPBF_MOMENTUM_ADVECTION = "1"
$env:LPBF_CELL_ALIGNED_RAYS = "1"
$env:LPBF_RAY_SUBCELL = "2"
$env:LPBF_DESPIKE_POWER = "1"
$env:LPBF_TWO_FLUID_ENTHALPY = "1"
$env:LPBF_CP_GAS = "520.0"
$env:LPBF_K_GAS = "0.02"
$env:LPBF_EVAP_3D_CSF = "1"
$env:LPBF_TOP_SPATTER_OUTFLOW = "2"
$env:LPBF_RHO_GAS = "1.6"
$env:LPBF_VOF_WEYMOUTH_YUE = "1"
$env:LPBF_T_MAX_K = "6000.0"
$env:LPBF_PURE_GAS_U_CAP = "0"
$env:LPBF_CAP_FL_GATE = "1"
$env:LPBF_CURVATURE_MODE = "psd"
$env:LPBF_RECOIL_IFACE_WEIGHT = "1"
$env:LPBF_HYBRID_3D_CURV = "1"
$env:LPBF_SPATTER_GUARD_MIN_VOL = "7.0"
$env:LPBF_MARANGONI_3D = "1"
$env:LPBF_MU_OF_T = "1"
$env:LPBF_OPT_TEMP_DRUDE = "0"
$env:LPBF_PLUME_ATTEN_M = "0.0"
$env:LPBF_RAY_SMOOTH_PASSES = "1"
$env:LPBF_POWDER_FREEZE_MODE = "1"
$env:LPBF_NO_SUBSTRATE_REFILL = "1"

# Production Golden Parameters
$env:LPBF_ADVECT_RHO_GATE = "1"
$env:LPBF_GFM_LOWPHI_GATE = "1"
$env:LPBF_MUSHY_C = "1e9"

$Uv = "C:\Users\user\.local\bin\uv.exe"
Write-Output "=== Local RTX 3060 Ti GOLDEN 3-Track Full 3.8 ms Run ==="
nvidia-smi -L

& $Uv run --with warp-lang --with numpy --with scipy python -u run_coupled_case.py `
  --config configs/FLOW3D_TC4_S3_P300_V1230.json `
  --card data/tc4_lpbf_thermal_v1.json `
  --physics-from-config `
  --nx 176 --ny 80 --nz 48 --n-metal 30 --dx-um 6.0 `
  --powder-json data/flow3d_s3_benchmark/powder_flow3d_s3.json `
  --scan-path-json data/flow3d_s3_benchmark/scan_path_flow3d_s3.json `
  --laser-mode raytrace --rays-per-axis 24 --max-bounces 16 --raytrace-ell-um 2.0 `
  --capillary gfm --capillary-theta 0.25 --no-recoil-in-gfm `
  --projection warp --precond mg --mg-precision fp32 --warp-precision fp64 `
  --projection-rtol 1e-11 --graph-block 4 --viscous-rtol 1e-7 `
  --warp-fields --gpu-resident `
  --bottom-T 300.0 `
  --adaptive-dt --target-time-us 3800.0 --dt 1.2e-7 --dt-min 2.0e-8 --dt-max 2.5e-7 --cfl-target 0.35 `
  --audit-stride 100 --vtk-stride 600 `
  --diag-csv "$OutDir\flow3d_tc4_s3_golden_local_diag.csv" `
  --vtk-dir "$OutDir\vtk"

$SimRc = $LASTEXITCODE
Write-Output "=== Solver exited with code $SimRc ==="

$FinalVtk = Get-ChildItem "$OutDir\vtk\frame_*.vtk" | Sort-Object Name | Select-Object -Last 1
if ($FinalVtk) {
    Write-Output "=== Running FLOW-3D 6-Connectivity ROI Pore & Energy Audit on $($FinalVtk.FullName) ==="
    & $Uv run --with numpy python -u tools/audit_flow3d_benchmark.py `
      --vtk $FinalVtk.FullName `
      --diag-csv "$OutDir\flow3d_tc4_s3_golden_local_diag.csv" `
      --out-json "$OutDir\flow3d_tc4_s3_golden_local_audit_summary.json"
}
exit $SimRc
