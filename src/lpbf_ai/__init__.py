"""LPBF Physics-AI module: Optics-Split GeoTransolver (OS-GeoTransolver, Scheme A).

Provides a strictly zero-global-coordinate, moving-window 3D hybrid neural-physics
solver for single-track LPBF keyhole melt-pool evolution:
  - Stage 1: Exact GPU Warp PLIC 16-bounce ray tracing + Anisimov/HK source fields
  - Stage 2: Geometry-Aware Stem + Transolver++ Eidetic Physics-Attention predicting
             narrow-band SDF increments (Scheme A), enthalpy increments, and velocity
  - Stage 3: Differentiable narrow-band volume conservation projection + GPU far-field
             3D thermal conduction tail
"""
from .features import (
    WindowSpec,
    phi_to_narrow_sdf,
    sdf_to_phi_torch,
    volume_conserving_shift_sdf,
    extract_moving_window_np,
    scatter_moving_window_np,
    build_window_features_np,
    build_condition_vector_np,
    EnthalpyConverterTorch,
)
from .transolver3d import OSGeoTransolver3D, UNet3DBaseline
from .optikin import (
    OptiKinTransolver3D,
    StrangOptiKinTransolver3D,
    compute_dilated_cold_mask_np,
    compute_regime_priors_torch,
    semi_lagrangian_advect_3d,
    helmholtz_velocity_3d,
)
from .strang_physics import ExactThermalStrangStep, interface_area_density_torch
from .dual_manifold import (
    DualManifoldTransolver3D,
    compute_surface_geometry_torch,
    compute_surface_geometry_and_forces_torch,
)
from .neural_ns import (
    MimeticDualManifoldNS,
    ExactWarpTransportEngine,
    NeuralNSSolver,
    build_local_ns_features_torch,
    build_universal_ns_cond,
    compute_edge_free_masks,
    mimetic_curl_mac_3d,
    mac_divergence_3d,
    universal_velocity_scale,
)
from .fast_warp_transport import FastWarpTransportEngine, gpu_narrow_sdf_torch
from .neural_poisson import (
    OpCondLinearMG,
    apply_gfm_poisson_3d,
    build_matrix_stencil_features,
    damped_jacobi_smooth_3d,
    jacobi_pcg_baseline,
)
from .neural_poisson_v5 import (
    OpCondLinearMGv5,
    galerkin_coarsen_7pt_3d,
    galerkin_prolong_3d,
    galerkin_restrict_3d,
)
from .neural_piso import (
    NeuralPISOSolver,
    NeuralPoissonProjectorHook,
    NeuralPoissonStats,
)
from .fast_neural_piso import (
    CUDAGraphNeuralPoissonRunner,
    FastNeuralPISOEngine,
    FastNeuralPoissonHook,
    apply_gfm_poisson_3d_inplace,
)
from .unified_neural_piso import (
    CongruenceCUDAGraphRunner,
    UnifiedNeuralPISOEngine,
    assemble_viscous_brinkman_batch_gpu,
)
from .fused_stencil_warp import (
    apply7_fused_warp,
    can_use_fused_warp_stencil,
    jacobi_step_fused_warp,
    residual_fused_warp,
)
from .long_horizon_distill import (
    HardOperatorBuffer,
    HardOperatorRecord,
    compute_long_horizon_telemetry,
    distill_hard_operators_self_supervised,
    evaluate_hard_operators,
    sample_long_horizon_synthetic_rhs,
)
from .physics_losses import OSGeoTransolverLoss
from .hybrid_rollout import HybridSingleTrackSolver, WarpCFDEscalator

__all__ = [
    "WindowSpec",
    "phi_to_narrow_sdf",
    "sdf_to_phi_torch",
    "volume_conserving_shift_sdf",
    "extract_moving_window_np",
    "scatter_moving_window_np",
    "build_window_features_np",
    "build_condition_vector_np",
    "EnthalpyConverterTorch",
    "OSGeoTransolver3D",
    "UNet3DBaseline",
    "OptiKinTransolver3D",
    "StrangOptiKinTransolver3D",
    "DualManifoldTransolver3D",
    "MimeticDualManifoldNS",
    "ExactWarpTransportEngine",
    "FastWarpTransportEngine",
    "gpu_narrow_sdf_torch",
    "OpCondLinearMG",
    "apply_gfm_poisson_3d",
    "build_matrix_stencil_features",
    "damped_jacobi_smooth_3d",
    "jacobi_pcg_baseline",
    "OpCondLinearMGv5",
    "galerkin_coarsen_7pt_3d",
    "galerkin_restrict_3d",
    "galerkin_prolong_3d",
    "NeuralPISOSolver",
    "NeuralPoissonProjectorHook",
    "NeuralPoissonStats",
    "CUDAGraphNeuralPoissonRunner",
    "FastNeuralPISOEngine",
    "FastNeuralPoissonHook",
    "apply_gfm_poisson_3d_inplace",
    "CongruenceCUDAGraphRunner",
    "UnifiedNeuralPISOEngine",
    "assemble_viscous_brinkman_batch_gpu",
    "apply7_fused_warp",
    "can_use_fused_warp_stencil",
    "jacobi_step_fused_warp",
    "residual_fused_warp",
    "HardOperatorBuffer",
    "HardOperatorRecord",
    "compute_long_horizon_telemetry",
    "distill_hard_operators_self_supervised",
    "evaluate_hard_operators",
    "sample_long_horizon_synthetic_rhs",
    "NeuralNSSolver",
    "build_local_ns_features_torch",
    "build_universal_ns_cond",
    "compute_edge_free_masks",
    "mimetic_curl_mac_3d",
    "mac_divergence_3d",
    "universal_velocity_scale",
    "ExactThermalStrangStep",
    "interface_area_density_torch",
    "compute_surface_geometry_torch",
    "compute_surface_geometry_and_forces_torch",
    "compute_dilated_cold_mask_np",
    "compute_regime_priors_torch",
    "semi_lagrangian_advect_3d",
    "helmholtz_velocity_3d",
    "OSGeoTransolverLoss",
    "HybridSingleTrackSolver",
    "WarpCFDEscalator",
]
