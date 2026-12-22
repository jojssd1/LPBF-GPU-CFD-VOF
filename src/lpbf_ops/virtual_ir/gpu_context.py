"""GPU-resident PLIC geometry + Planck radiance + reusable-buffer Virtual IR tracer (FP64)."""
from __future__ import annotations

import math
import time
import numpy as np

from .config import EmissivityConfig, RayTraceConfig, SpectralConfig
from .radiometry import C1_RAD, C2_RAD, band_integrated_radiance, conductor_fresnel_emissivity
from .raytrace import WARP_AVAILABLE, TraceResult, _vir_trace_kernel

if WARP_AVAILABLE:
    import warp as wp

    @wp.func
    def _vir_plic_alpha_gpu(n: wp.vec3d, phi: wp.float64) -> wp.float64:
        """Exact Scaramozzino-Zaleski (1999) + safeguarded Newton PLIC offset (FP64)."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        half = wp.float64(0.5)
        eps12 = wp.float64(1.0e-12)
        p = wp.clamp(phi, zero, one)
        nx = n[0]
        ny = n[1]
        nz = n[2]
        l2 = wp.sqrt(nx * nx + ny * ny + nz * nz)
        if l2 <= wp.float64(1.0e-30):
            return zero
        ax = wp.abs(nx)
        ay = wp.abs(ny)
        az = wp.abs(nz)
        s = ax + ay + az
        neg_shift = zero
        if nx < zero:
            neg_shift += ax
        if ny < zero:
            neg_shift += ay
        if nz < zero:
            neg_shift += az
        # Sort m1 <= m2 <= m3 with m1+m2+m3 = 1
        m1 = ax / s
        m2 = ay / s
        m3 = az / s
        if m1 > m2:
            tmp = m1
            m1 = m2
            m2 = tmp
        if m2 > m3:
            tmp = m2
            m2 = m3
            m3 = tmp
        if m1 > m2:
            tmp = m1
            m1 = m2
            m2 = tmp

        flip = int(0)
        v = p
        if p > half:
            flip = int(1)
            v = one - p

        a = zero
        if m2 <= eps12:
            a = v * m3
        elif m1 <= eps12:
            v_kink = half * m2 / m3
            if v <= v_kink:
                a = wp.sqrt(wp.max(zero, wp.float64(2.0) * m2 * m3 * v))
            else:
                a = m3 * v + half * m2
        else:
            inv6 = one / (wp.float64(6.0) * m1 * m2 * m3)
            m12 = m1 + m2
            v1 = (m1 * m1) / (wp.float64(6.0) * m2 * m3)
            v2 = (wp.float64(3.0) * m1 * m2 * m2 - wp.float64(3.0) * m1 * m1 * m2 + m1 * m1 * m1) * inv6
            if v <= v1:
                a = wp.pow(wp.max(zero, wp.float64(6.0) * m1 * m2 * m3 * v), wp.float64(1.0 / 3.0))
            elif v <= v2:
                disc = wp.float64(2.0) * m2 * m3 * v - (m1 * m1) / wp.float64(12.0)
                a = half * m1 + wp.sqrt(wp.max(zero, disc))
            elif m12 <= half and v >= (half * m12 / m3):
                a = m3 * v + half * m12
            else:
                rlo = m2
                rhi = m12
                if rhi > half:
                    rhi = half
                ra = half * (rlo + rhi)
                for _it in range(24):
                    t1 = wp.max(zero, ra - m1)
                    t2 = wp.max(zero, ra - m2)
                    t3 = wp.max(zero, ra - m3)
                    val = (ra * ra * ra - t1 * t1 * t1 - t2 * t2 * t2 - t3 * t3 * t3) * inv6
                    res = val - v
                    if wp.abs(res) <= wp.float64(1.0e-14):
                        break
                    if res > zero:
                        rhi = ra
                    else:
                        rlo = ra
                    dval = wp.float64(3.0) * (ra * ra - t1 * t1 - t2 * t2 - t3 * t3) * inv6
                    nxt = half * (rlo + rhi)
                    if dval > wp.float64(1.0e-300):
                        cand = ra - res / dval
                        if cand > rlo and cand < rhi:
                            nxt = cand
                    ra = nxt
                a = ra

        if flip == 1:
            a = one - a
        return a * s - neg_shift

    @wp.kernel
    def _vir_build_geom_kernel(
        phi_raw: wp.array3d(dtype=wp.float64),
        T_raw: wp.array3d(dtype=wp.float64),
        nx: int, ny: int, nz: int,
        dx: wp.float64, dy: wp.float64, dz: wp.float64,
        phi_out: wp.array3d(dtype=wp.float64),
        T_metal_out: wp.array3d(dtype=wp.float64),
        b_out: wp.array3d(dtype=wp.float64),
        n_out: wp.array3d(dtype=wp.vec3d),
        alpha_out: wp.array3d(dtype=wp.float64),
        fb_out: wp.array3d(dtype=wp.int32),
        compute_mono_b: int,
        lam_m: wp.float64,
        c1_rad: wp.float64,
        c2_rad: wp.float64,
    ):
        i, j, k = wp.tid()
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        half = wp.float64(0.5)
        ph = wp.clamp(phi_raw[i, j, k], zero, one)
        phi_out[i, j, k] = ph

        t_self = T_raw[i, j, k]
        valid_self = int(0)
        if ph > zero and wp.isfinite(t_self):
            valid_self = int(1)

        # Metal-side temperature reconstruction (strictly ignoring pure gas phi==0)
        tm = zero
        fb = int(0)
        if ph >= half and wp.isfinite(t_self):
            tm = t_self
        elif ph > zero:
            wsum = zero
            twsum = zero
            for o0 in range(-1, 2):
                ix = wp.clamp(i + o0, 0, nx - 1)
                for o1 in range(-1, 2):
                    iy = wp.clamp(j + o1, 0, ny - 1)
                    for o2 in range(-1, 2):
                        iz = wp.clamp(k + o2, 0, nz - 1)
                        pn = wp.clamp(phi_raw[ix, iy, iz], zero, one)
                        tn = T_raw[ix, iy, iz]
                        if pn >= half and wp.isfinite(tn):
                            wsum += pn
                            twsum += pn * tn
            if wsum > wp.float64(1.0e-12):
                tm = twsum / wsum
            elif wp.isfinite(t_self):
                tm = t_self
                fb = int(1)
            if ph < wp.float64(0.05):
                fb = int(1)
        T_metal_out[i, j, k] = tm

        # Monochromatic Planck radiance on GPU (optional; band mode sets compute_mono_b=0)
        if compute_mono_b == 1:
            bv = zero
            if valid_self == 1 and tm > zero:
                x = c2_rad / (lam_m * tm)
                if x < wp.float64(700.0):
                    lm5 = lam_m * lam_m * lam_m * lam_m * lam_m
                    bv = (c1_rad / lm5) / (wp.exp(x) - one)
            b_out[i, j, k] = bv

        # PLIC normal & alpha for mixed cells only
        nv = wp.vec3d(zero, zero, zero)
        al = zero
        if ph > wp.float64(1.0e-9) and ph < one - wp.float64(1.0e-9):
            m00 = zero; m01 = zero; m02 = zero; m03 = zero
            m11 = zero; m12 = zero; m13 = zero
            m22 = zero; m23 = zero; m33 = zero
            r0 = zero; r1 = zero; r2 = zero; r3 = zero
            for o0 in range(-1, 2):
                ix = wp.clamp(i + o0, 0, nx - 1)
                fo0 = wp.float64(o0)
                for o1 in range(-1, 2):
                    iy = wp.clamp(j + o1, 0, ny - 1)
                    fo1 = wp.float64(o1)
                    for o2 in range(-1, 2):
                        iz = wp.clamp(k + o2, 0, nz - 1)
                        fo2 = wp.float64(o2)
                        vv = wp.clamp(phi_raw[ix, iy, iz], zero, one)
                        ww = vv * (one - vv)
                        m00 += ww
                        m01 += ww * fo0
                        m02 += ww * fo1
                        m03 += ww * fo2
                        m11 += ww * fo0 * fo0
                        m12 += ww * fo0 * fo1
                        m13 += ww * fo0 * fo2
                        m22 += ww * fo1 * fo1
                        m23 += ww * fo1 * fo2
                        m33 += ww * fo2 * fo2
                        wv = ww * vv
                        r0 += wv
                        r1 += wv * fo0
                        r2 += wv * fo1
                        r3 += wv * fo2
            M = wp.mat44d(
                m00, m01, m02, m03,
                m01, m11, m12, m13,
                m02, m12, m22, m23,
                m03, m13, m23, m33,
            )
            det = wp.determinant(M)
            nlen = zero
            if wp.abs(det) > wp.float64(1.0e-12):
                rhs = wp.vec4d(r0, r1, r2, r3)
                sol = wp.inverse(M) * rhs
                gx = -sol[1] / dx
                gy = -sol[2] / dy
                gz = -sol[3] / dz
                gn = wp.sqrt(gx * gx + gy * gy + gz * gz)
                if gn > wp.float64(1.0e-30):
                    nv = wp.vec3d(gx / gn, gy / gn, gz / gn)
                    nlen = one
            if nlen < wp.float64(1.0e-12):
                # Youngs central-difference -grad(phi) fallback on singular stencils
                pxm = wp.clamp(phi_raw[wp.clamp(i - 1, 0, nx - 1), j, k], zero, one)
                pxp = wp.clamp(phi_raw[wp.clamp(i + 1, 0, nx - 1), j, k], zero, one)
                pym = wp.clamp(phi_raw[i, wp.clamp(j - 1, 0, ny - 1), k], zero, one)
                pyp = wp.clamp(phi_raw[i, wp.clamp(j + 1, 0, ny - 1), k], zero, one)
                pzm = wp.clamp(phi_raw[i, j, wp.clamp(k - 1, 0, nz - 1)], zero, one)
                pzp = wp.clamp(phi_raw[i, j, wp.clamp(k + 1, 0, nz - 1)], zero, one)
                gx = -(pxp - pxm) / (wp.float64(2.0) * dx)
                gy = -(pyp - pym) / (wp.float64(2.0) * dy)
                gz = -(pzp - pzm) / (wp.float64(2.0) * dz)
                gn = wp.sqrt(gx * gx + gy * gy + gz * gz)
                if gn > wp.float64(1.0e-12):
                    nv = wp.vec3d(gx / gn, gy / gn, gz / gn)
                else:
                    nv = wp.vec3d(zero, zero, one)
                fb = int(1)
            al = _vir_plic_alpha_gpu(nv, ph)

        n_out[i, j, k] = nv
        alpha_out[i, j, k] = al
        fb_out[i, j, k] = fb


def _build_camera_rays(shape: tuple[int, int, int], dx: float, dy: float, dz: float, ray_cfg: RayTraceConfig):
    nx, ny, nz = shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    s = max(1, int(ray_cfg.rays_per_voxel_xy))
    nx_r, ny_r = nx * s, ny * s
    sx, sy = dx / s, dy / s
    xs = (np.arange(nx_r, dtype=np.float64) + 0.5) * sx
    ys = (np.arange(ny_r, dtype=np.float64) + 0.5) * sy
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    tilt = math.radians(float(ray_cfg.view_tilt_deg))
    az = math.radians(float(ray_cfg.view_azim_deg))
    d_vec = np.array(
        [-math.sin(tilt) * math.cos(az), -math.sin(tilt) * math.sin(az), -math.cos(tilt)],
        dtype=np.float64,
    )
    d_vec /= np.linalg.norm(d_vec)
    z_top = lz - 1.0e-9 * dz
    if abs(tilt) < 1.0e-12:
        origins = np.stack([xg, yg, np.full_like(xg, z_top)], axis=-1)
    else:
        z_ref = 0.5 * lz
        t_back = (z_top - z_ref) / max(-d_vec[2], 1.0e-12)
        origins = np.stack([xg - d_vec[0] * t_back, yg - d_vec[1] * t_back, np.full_like(xg, z_top)], axis=-1)
    dirs = np.broadcast_to(d_vec[None, None, :], origins.shape).copy()
    return origins, dirs, (nx_r, ny_r), (sx, sy)


class VirtualIRGPUContext:
    """Reusable CUDA buffers + GPU PLIC builder + Planck kernel across R1-R4 and all frames."""

    def __init__(self, device: str = "cuda:0") -> None:
        if not WARP_AVAILABLE:
            raise RuntimeError("Warp is not available; refusing silent fallback to CPU.")
        wp.init()
        if device.startswith("cuda") and not wp.is_cuda_available():
            raise RuntimeError(f"Requested CUDA device '{device}' is unavailable; refusing silent fallback.")
        self.device = device
        self._shape: tuple[int, int, int] | None = None
        self._n_rays: int = 0
        self._ray_key: tuple | None = None
        self._dx = self._dy = self._dz = 0.0
        self._nx_r = self._ny_r = 0
        self._sx = self._sy = 0.0
        self._peak_vram_mb = 0.0

    def _ensure_grid_buffers(self, shape: tuple[int, int, int]) -> None:
        if self._shape == shape:
            return
        self._shape = shape
        dev = self.device
        self.phi_raw_w = wp.empty(shape, dtype=wp.float64, device=dev)
        self.fl_w = wp.empty(shape, dtype=wp.float64, device=dev)
        self.T_raw_w = wp.empty(shape, dtype=wp.float64, device=dev)
        self.phi_w = wp.empty(shape, dtype=wp.float64, device=dev)
        self.T_metal_w = wp.empty(shape, dtype=wp.float64, device=dev)
        self.b_w = wp.empty(shape, dtype=wp.float64, device=dev)
        self.n_w = wp.empty(shape, dtype=wp.vec3d, device=dev)
        self.a_w = wp.empty(shape, dtype=wp.float64, device=dev)
        self.fb_w = wp.empty(shape, dtype=wp.int32, device=dev)

    def _ensure_ray_buffers(self, n_rays: int) -> None:
        if self._n_rays == n_rays:
            return
        self._n_rays = n_rays
        dev = self.device
        self.o_w = wp.empty(n_rays, dtype=wp.vec3d, device=dev)
        self.d_w = wp.empty(n_rays, dtype=wp.vec3d, device=dev)
        self.out_direct = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_refl = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_env = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_rem = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_hit = wp.empty(n_rays, dtype=wp.int32, device=dev)
        self.out_pos = wp.empty(n_rays, dtype=wp.vec3d, device=dev)
        self.out_nrm = wp.empty(n_rays, dtype=wp.vec3d, device=dev)
        self.out_T = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_fl = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_eps = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_cos = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_fb = wp.empty(n_rays, dtype=wp.int32, device=dev)
        self.out_mean_ord = wp.empty(n_rays, dtype=wp.float64, device=dev)
        self.out_max_ord = wp.empty(n_rays, dtype=wp.int32, device=dev)
        self.out_nbnc = wp.empty(n_rays, dtype=wp.int32, device=dev)

    def upload_frame(
        self,
        phi_raw: np.ndarray,
        fl_raw: np.ndarray | None,
        T_raw: np.ndarray,
        dx: float,
        dy: float,
        dz: float,
        spec_cfg: SpectralConfig,
    ) -> float:
        """Upload raw (phi, fl, T) ONCE and build PLIC geometry + Planck table on GPU."""
        t0 = time.perf_counter()
        shape = phi_raw.shape
        self._ensure_grid_buffers(shape)
        self._dx, self._dy, self._dz = float(dx), float(dy), float(dz)

        phi_c = np.ascontiguousarray(phi_raw, dtype=np.float64)
        fl_c = (
            np.zeros(shape, dtype=np.float64)
            if fl_raw is None
            else np.clip(np.ascontiguousarray(fl_raw, dtype=np.float64), 0.0, 1.0)
        )
        T_c = np.ascontiguousarray(T_raw, dtype=np.float64)
        wp.copy(self.phi_raw_w, wp.from_numpy(phi_c, dtype=wp.float64, device="cpu"))
        wp.copy(self.fl_w, wp.from_numpy(fl_c, dtype=wp.float64, device="cpu"))
        wp.copy(self.T_raw_w, wp.from_numpy(T_c, dtype=wp.float64, device="cpu"))

        is_mono = 1 if spec_cfg.mode == "monochromatic" else 0
        lam_m = float(spec_cfg.wavelength_nm) * 1.0e-9
        wp.launch(
            _vir_build_geom_kernel,
            dim=shape,
            inputs=[
                self.phi_raw_w, self.T_raw_w,
                int(shape[0]), int(shape[1]), int(shape[2]),
                wp.float64(dx), wp.float64(dy), wp.float64(dz),
                self.phi_w, self.T_metal_w, self.b_w,
                self.n_w, self.a_w, self.fb_w,
                is_mono, wp.float64(lam_m), wp.float64(C1_RAD), wp.float64(C2_RAD),
            ],
            device=self.device,
        )
        if not is_mono:
            # Multi-wavelength band mode: compute weighted band radiance from GPU T_metal
            T_m = self.T_metal_w.numpy()
            phi_v = self.phi_w.numpy()
            b_cpu = np.where(
                (phi_v > 0.0) & np.isfinite(T_m) & (T_m > 0.0),
                band_integrated_radiance(np.where(np.isfinite(T_m), T_m, 0.0), spec_cfg),
                0.0,
            ).astype(np.float64)
            wp.copy(self.b_w, wp.from_numpy(np.ascontiguousarray(b_cpu), dtype=wp.float64, device="cpu"))
        return time.perf_counter() - t0

    def trace(
        self,
        spec_cfg: SpectralConfig,
        eps_cfg: EmissivityConfig,
        ray_cfg: RayTraceConfig,
    ) -> TraceResult:
        """Trace using the already-resident GPU PLIC scene and reusable ray buffers."""
        assert self._shape is not None, "Call upload_frame() before trace()"
        t0 = time.perf_counter()
        ray_key = (
            self._shape, self._dx, self._dy, self._dz,
            int(ray_cfg.rays_per_voxel_xy), float(ray_cfg.view_tilt_deg), float(ray_cfg.view_azim_deg),
        )
        if self._ray_key != ray_key:
            origins, dirs, (nx_r, ny_r), (sx, sy) = _build_camera_rays(
                self._shape, self._dx, self._dy, self._dz, ray_cfg
            )
            n_rays = nx_r * ny_r
            self._ensure_ray_buffers(n_rays)
            wp.copy(self.o_w, wp.from_numpy(np.ascontiguousarray(origins.reshape(n_rays, 3)), dtype=wp.vec3d, device="cpu"))
            wp.copy(self.d_w, wp.from_numpy(np.ascontiguousarray(dirs.reshape(n_rays, 3)), dtype=wp.vec3d, device="cpu"))
            self._nx_r, self._ny_r, self._sx, self._sy = nx_r, ny_r, sx, sy
            self._ray_key = ray_key

        nx_r, ny_r = self._nx_r, self._ny_r
        l_env = float(band_integrated_radiance(ray_cfg.env_temperature_K, spec_cfg))
        h_min = min(self._dx, self._dy, self._dz)
        eps_off = max(1.0e-6, float(ray_cfg.self_hit_eps_cells)) * h_min
        eps_mode = 0 if eps_cfg.mode == "fixed" else 1
        ang_mode = {"isotropic": 0, "schlick": 1, "conductor_fresnel": 2}[eps_cfg.angular_law]
        eps_norm_ref = float(conductor_fresnel_emissivity(1.0, eps_cfg.angular_n, eps_cfg.angular_k))
        is_diff = 1 if ray_cfg.reflection_model == "diffuse" else 0
        n_spp = int(ray_cfg.diffuse_samples) if is_diff else 1

        wp.launch(
            _vir_trace_kernel,
            dim=self._n_rays,
            inputs=[
                self.o_w, self.d_w, self.phi_w, self.fl_w, self.T_metal_w, self.b_w,
                self.n_w, self.a_w, self.fb_w,
                wp.float64(self._dx), wp.float64(self._dy), wp.float64(self._dz),
                int(self._shape[0]), int(self._shape[1]), int(self._shape[2]),
                0 if ray_cfg.geometry == "plic" else 1,
                wp.float64(ray_cfg.iso_phi),
                wp.float64(ray_cfg.phi_hit_min),
                is_diff,
                int(ray_cfg.max_bounces),
                wp.float64(ray_cfg.min_weight),
                n_spp,
                wp.uint32(int(ray_cfg.seed) & 0xFFFFFFFF),
                wp.float64(l_env),
                wp.float64(eps_off),
                eps_mode,
                wp.float64(eps_cfg.eps_fixed),
                wp.float64(eps_cfg.eps_solid),
                wp.float64(eps_cfg.eps_liquid),
                ang_mode,
                wp.float64(eps_cfg.angular_n),
                wp.float64(eps_cfg.angular_k),
                wp.float64(eps_norm_ref),
                self.out_direct, self.out_refl, self.out_env, self.out_rem,
                self.out_hit, self.out_pos, self.out_nrm, self.out_T, self.out_fl,
                self.out_eps, self.out_cos, self.out_fb,
                self.out_mean_ord, self.out_max_ord, self.out_nbnc,
            ],
            device=self.device,
        )
        wp.synchronize_device(self.device)

        hit_m = self.out_hit.numpy().reshape(nx_r, ny_r).astype(bool)
        direct = self.out_direct.numpy().reshape(nx_r, ny_r)
        refl = self.out_refl.numpy().reshape(nx_r, ny_r)
        env = self.out_env.numpy().reshape(nx_r, ny_r)
        rem = self.out_rem.numpy().reshape(nx_r, ny_r)
        hpos = np.where(hit_m[..., None], self.out_pos.numpy().reshape(nx_r, ny_r, 3), np.nan)
        hnrm = np.where(hit_m[..., None], self.out_nrm.numpy().reshape(nx_r, ny_r, 3), np.nan)
        hT = np.where(hit_m, self.out_T.numpy().reshape(nx_r, ny_r), np.nan)
        hfl = np.where(hit_m, self.out_fl.numpy().reshape(nx_r, ny_r), np.nan)
        heps = np.where(hit_m, self.out_eps.numpy().reshape(nx_r, ny_r), np.nan)
        hcos = np.where(hit_m, self.out_cos.numpy().reshape(nx_r, ny_r), np.nan)
        hfb = self.out_fb.numpy().reshape(nx_r, ny_r).astype(bool)
        mord = self.out_mean_ord.numpy().reshape(nx_r, ny_r)
        mxord = self.out_max_ord.numpy().reshape(nx_r, ny_r)
        nbnc = self.out_nbnc.numpy().reshape(nx_r, ny_r)

        mem_mb = 0.0
        if self.device.startswith("cuda"):
            try:
                mem_mb = float(wp.get_mempool_used_mem_high(self.device)) / (1024.0 * 1024.0)
            except Exception:
                pass
        self._peak_vram_mb = max(self._peak_vram_mb, mem_mb)
        return TraceResult(
            backend="cuda_resident",
            shape_xy=(nx_r, ny_r),
            origin_xy_m=(0.0, 0.0),
            spacing_xy_m=(self._sx, self._sy),
            samples_per_pixel=n_spp,
            hit_mask=hit_m,
            hit_pos_m=hpos,
            hit_normal=hnrm,
            hit_T_K=hT,
            hit_fl=hfl,
            hit_eps=heps,
            hit_cos_theta=hcos,
            fallback_mask=hfb,
            direct_L=direct,
            reflected_L=refl,
            env_L=env,
            total_L=direct + refl + env,
            remaining_weight=rem,
            mean_order=mord,
            max_order=mxord,
            n_bounces=nbnc,
            elapsed_s=time.perf_counter() - t0,
            peak_vram_mb=self._peak_vram_mb,
        )
