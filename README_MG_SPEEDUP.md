# Zero-Atomic SRBGS MG-PCG + Full GPU Assembly/Post Patch (v2)

零物理改动、纯 GPU 加速补丁，兼容 Warp 1.4.2（A800）与 Warp 1.19.0（RTX 3060 Ti）。

## v2 新增优化（相对 v1）
- **投影装配与后处理全部上 GPU**（`gfm_warp.py`）：
  - 缓存一次网格面拓扑（`idx_x/y/z`, `left`, `right`, `area`, `dist`, `volume`）常驻 GPU。
  - 用无原子 6 邻域 Gather Kernel（`_mg_build_rhs_diag_kernel`）取代 CPU 端 100 万面上的 `np.bincount`、`divergence` 和 `component_lattice` 索引。
  - 用 GPU Kernel（`_mg_update_u_kernel` + `_mg_div_linf_p1_kernel`）取代 CPU 端 `gradient` 速度更新与 `div_linf` 计算。
  - 包含 v1 的全部优化：1024 线程零原子 2 阶段规约（`gfm_warp.py` + `viscous_warp.py`）、4 层严格 SPD 对称 SRBGS 多重网格、GPU 端 Galerkin 粗化与 CUDA Graph 捕获。

## 验证与测速
```bash
pytest tests/test_warp_projection_parity.py tests/test_warp_viscous_parity.py -q
python3 tools/bench_mg_speedup.py --nx 128 --ny 40 --nz 64 --mg-precision fp64 --graph-block 4 --repeats 20
```
