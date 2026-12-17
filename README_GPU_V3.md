# GPU v3 Fused Momentum-Viscous-Projection Patch

零物理改动、**不触碰 `coupled_step.py` / `raytrace_laser.py` / `warp_kernels.py` / `run_coupled_case.py`**（与你们本地新增的 `--k-solid` / `--T-boil` / `phi_gate` 零冲突）。

## 核心优化
1. **`viscous.py`**：缓存 `uniform_geometry(mesh)`（消除每步 4 次在 32.8 万网格上重复 `np.unique`，直接省 ~25–35 ms/step）。
2. **`step_fs.py` + `gfm_warp.py` + `viscous_warp.py`**：
   - 将整个 `free_surface_step`（`face_density` + 显式力/重力 + 隐式黏性 + `face_jump` + 4 层 SRBGS MG-PCG + 速度更新 + `div_linf` + `unpack_faces`）彻底融合到 A800 显存内执行。
   - 消除步内 2 次 `pack_faces`、1 次 `unpack_faces`、`face_jump_warp` 6 数组分配与 D2H/H2D、`drag_face` 重复上传、`viscous→projection` 速度往返，以及连续步 `p_init` 热启动上传（`proj.x` 直接常驻显存）。
   - 永久内置 `_alpha` / `_residual` / `_beta` 的 `1e-300` 除零保护（同时支持 FP64 与混合精度 `--mg-precision fp32`）。

## 验证与测速
```bash
pytest tests/test_warp_projection_parity.py tests/test_warp_viscous_parity.py -q
python3 tools/bench_v3_fused.py
```
