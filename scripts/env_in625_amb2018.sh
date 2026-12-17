#!/bin/bash
# Frozen solver numerics/physics toggles adapted cleanly for IN625 NIST AMB2018-02 AMMT
# (Material/optical/evaporation properties come from data/in625_amb2018_v1.json and config JSON)
export LPBF_EVAP_MODEL=single
unset LPBF_K_LIQUID_CLAMP
unset LPBF_RHO_GAS
unset LPBF_OPT_N
unset LPBF_OPT_K
unset LPBF_T_BOIL_K
unset LPBF_L_VAP_J_KG
unset LPBF_M_MOL_KG

export LPBF_SIGMA_OF_T=1
export LPBF_CSF_RECOIL_LIT=1
export LPBF_RECOIL_NET=1
export LPBF_SPATTER_GUARD=1
export LPBF_OPEN_TOP_P=1
export LPBF_RELEASE_KEYHOLE_DAMPING=1
export LPBF_MOMENTUM_ADVECTION=1
export LPBF_CELL_ALIGNED_RAYS=1
export LPBF_RAY_SUBCELL=2
export LPBF_DESPIKE_POWER=1
export LPBF_TWO_FLUID_ENTHALPY=1
export LPBF_CP_GAS=520.0
export LPBF_K_GAS=0.02
export LPBF_EVAP_3D_CSF=1
export LPBF_TOP_SPATTER_OUTFLOW=2
export LPBF_VOF_WEYMOUTH_YUE=1
export LPBF_RAY_SMOOTH_PASSES=0
export LPBF_T_MAX_K=6000.0
export LPBF_PURE_GAS_U_CAP=0
export LPBF_CAP_FL_GATE=1
export LPBF_CURVATURE_MODE=psd
