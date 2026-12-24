"""Single-phase void enclosed cold-bubble condensation pressure boundary condition.

In single-phase void mode, all void cells (phi < void_thr) are excluded from the
pressure projection and assigned Dirichlet gauge pressure p = 0 by default.
Pinched-off sub-grid metal-vapor pockets that cool below T_boil therefore stay
artificially inflated as permanent p = 0 cavities.

This optional module (enabled via LPBF_VOID_BUBBLE_COND=1) reuses a GPU-resident
6-connected flood-fill from the open exterior void boundaries to separate:
  - open keyhole / atmosphere (open_mask == 1): stays p_void = 0
  - enclosed disconnected cavities (open_mask == 0): when the surrounding metal
    wall cools below T_boil, applies a negative gauge pressure
        p_void = -p_atm * clamp((T_boil - T_wall) / (T_boil - T_liq), 0, 1)
    on the metal-void interface face jump, pulling surrounding liquid metal
    inward to collapse cold vapor pockets while preserving exact metal volume
    conservation (dV/V ~ 1e-15).
"""
from __future__ import annotations

import os
import warp as wp

_DEV = "cuda:0"


@wp.kernel
def _void_flood_init_kernel(
    phi: wp.array(dtype=wp.float64),
    open_mask: wp.array(dtype=wp.int32),
    void_thr: wp.float64,
    nx: int,
    ny: int,
    nz: int,
    half_y: int,
):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    is_ext = (k == nz - 1) or (i == 0) or (i == nx - 1) or (j == ny - 1) or (half_y == 0 and j == 0)
    if is_ext and phi[idx] < void_thr:
        open_mask[idx] = int(1)
    else:
        open_mask[idx] = int(0)


@wp.kernel
def _void_flood_step_kernel(
    phi: wp.array(dtype=wp.float64),
    src: wp.array(dtype=wp.int32),
    dst: wp.array(dtype=wp.int32),
    void_thr: wp.float64,
    nx: int,
    ny: int,
    nz: int,
):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    if src[idx] != 0:
        dst[idx] = int(1)
        return
    if phi[idx] >= void_thr:
        dst[idx] = int(0)
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    s = ny * nz
    hit = int(0)
    if i > 0:
        if src[idx - s] != 0:
            hit = int(1)
    if i < nx - 1:
        if src[idx + s] != 0:
            hit = int(1)
    if j > 0:
        if src[idx - nz] != 0:
            hit = int(1)
    if j < ny - 1:
        if src[idx + nz] != 0:
            hit = int(1)
    if k > 0:
        if src[idx - 1] != 0:
            hit = int(1)
    if k < nz - 1:
        if src[idx + 1] != 0:
            hit = int(1)
    dst[idx] = hit


@wp.kernel
def _bubble_cond_pressure_kernel(
    phi: wp.array(dtype=wp.float64),
    T: wp.array(dtype=wp.float64),
    open_mask: wp.array(dtype=wp.int32),
    p_cond_out: wp.array(dtype=wp.float64),
    void_thr: wp.float64,
    T_boil: wp.float64,
    T_liq: wp.float64,
    p_atm: wp.float64,
    max_local_cells: int,
    nx: int,
    ny: int,
    nz: int,
):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    z = wp.float64(0.0)
    if phi[idx] >= void_thr or open_mask[idx] != 0:
        p_cond_out[idx] = z
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    if max_local_cells > 0:
        local_void = int(0)
        for di in range(-2, 3):
            ii = i + di
            if ii >= 0 and ii < nx:
                for dj in range(-2, 3):
                    jj = j + dj
                    if jj >= 0 and jj < ny:
                        for dk in range(-2, 3):
                            kk = k + dk
                            if kk >= 0 and kk < nz:
                                qn = (ii * ny + jj) * nz + kk
                                if phi[qn] < void_thr and open_mask[qn] == 0:
                                    local_void += 1
        if local_void > max_local_cells:
            p_cond_out[idx] = z
            return
    s = ny * nz
    T_sum = z
    n_wall = int(0)
    if i > 0:
        if phi[idx - s] >= void_thr:
            T_sum += T[idx - s]
            n_wall += 1
    if i < nx - 1:
        if phi[idx + s] >= void_thr:
            T_sum += T[idx + s]
            n_wall += 1
    if j > 0:
        if phi[idx - nz] >= void_thr:
            T_sum += T[idx - nz]
            n_wall += 1
    if j < ny - 1:
        if phi[idx + nz] >= void_thr:
            T_sum += T[idx + nz]
            n_wall += 1
    if k > 0:
        if phi[idx - 1] >= void_thr:
            T_sum += T[idx - 1]
            n_wall += 1
    if k < nz - 1:
        if phi[idx + 1] >= void_thr:
            T_sum += T[idx + 1]
            n_wall += 1
    T_wall = T[idx]
    if n_wall > 0:
        T_wall = T_sum / wp.float64(n_wall)
    denom = wp.max(T_boil - T_liq, wp.float64(100.0))
    subcool = wp.clamp((T_boil - T_wall) / denom, z, wp.float64(1.0))
    p_cond_out[idx] = -p_atm * subcool


@wp.kernel
def _bubble_zombie_sink_kernel(
    phi: wp.array(dtype=wp.float64),
    T: wp.array(dtype=wp.float64),
    fl: wp.array(dtype=wp.float64),
    open_hi: wp.array(dtype=wp.int32),
    s_div_out: wp.array(dtype=wp.float64),
    void_thr: wp.float64,
    heal_thr: wp.float64,
    T_boil: wp.float64,
    T_liq: wp.float64,
    dt: wp.float64,
    tau_cond: wp.float64,
    rate_cap: wp.float64,
    max_local_cells: int,
    nx: int,
    ny: int,
    nz: int,
):
    """Conservative local condensation divergence sink for enclosed sub-grid
    partially-filled micro-bubbles (void_thr <= phi < heal_thr).

    In single-phase void projection, cells with phi >= void_thr are forced to be
    incompressible (div u = 0), which permanently locks collapsing micro-bubbles
    at phi in [0.05, 0.50). Applying a bounded negative divergence sink
    div(u) = -(frac / dt) * (1 - phi) strictly inside enclosed liquid micro-bubbles
    allows surrounding liquid metal to flow in and heal the cavity to phi -> 1
    while Weymouth-Yue flux-form VOF preserves exact global metal volume (dV/V ~ 1e-15).
    """
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    z = wp.float64(0.0)
    p = phi[idx]
    # Strictly restrict divergence sink to phi < 0.50 so Weymouth-Yue always
    # takes the ref==0 conservative metal-flux branch (exact dV/V ~ 1e-15).
    if p < void_thr or p >= wp.float64(0.5) or open_hi[idx] != 0:
        s_div_out[idx] = z
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    if max_local_cells > 0:
        local_core = int(0)
        for di in range(-2, 3):
            ii = i + di
            if ii >= 0 and ii < nx:
                for dj in range(-2, 3):
                    jj = j + dj
                    if jj >= 0 and jj < ny:
                        for dk in range(-2, 3):
                            kk = k + dk
                            if kk >= 0 and kk < nz:
                                qn = (ii * ny + jj) * nz + kk
                                if phi[qn] < wp.float64(0.5):
                                    if open_hi[qn] == 0:
                                        local_core += 1
        if local_core > max_local_cells:
            s_div_out[idx] = z
            return
    s = ny * nz
    T_sum = T[idx]
    n_wall = int(1)
    fl_max = fl[idx]
    if i > 0:
        if phi[idx - s] >= void_thr:
            T_sum += T[idx - s]
            n_wall += 1
            if fl[idx - s] > fl_max:
                fl_max = fl[idx - s]
    if i < nx - 1:
        if phi[idx + s] >= void_thr:
            T_sum += T[idx + s]
            n_wall += 1
            if fl[idx + s] > fl_max:
                fl_max = fl[idx + s]
    if j > 0:
        if phi[idx - nz] >= void_thr:
            T_sum += T[idx - nz]
            n_wall += 1
            if fl[idx - nz] > fl_max:
                fl_max = fl[idx - nz]
    if j < ny - 1:
        if phi[idx + nz] >= void_thr:
            T_sum += T[idx + nz]
            n_wall += 1
            if fl[idx + nz] > fl_max:
                fl_max = fl[idx + nz]
    if k > 0:
        if phi[idx - 1] >= void_thr:
            T_sum += T[idx - 1]
            n_wall += 1
            if fl[idx - 1] > fl_max:
                fl_max = fl[idx - 1]
    if k < nz - 1:
        if phi[idx + 1] >= void_thr:
            T_sum += T[idx + 1]
            n_wall += 1
            if fl[idx + 1] > fl_max:
                fl_max = fl[idx + 1]
    if fl_max <= wp.float64(0.5):
        s_div_out[idx] = z
        return
    T_wall = T_sum / wp.float64(n_wall)
    if T_wall >= T_boil:
        s_div_out[idx] = z
        return
    denom = wp.max(T_boil - T_liq, wp.float64(100.0))
    subcool = wp.clamp((T_boil - T_wall) / denom, z, wp.float64(1.0))
    drive = wp.max(subcool, wp.float64(0.25))
    t_fl = wp.clamp((fl_max - wp.float64(0.5)) / wp.float64(0.25), z, wp.float64(1.0))
    g_fl = t_fl * t_fl * (wp.float64(3.0) - wp.float64(2.0) * t_fl)
    frac = wp.min(rate_cap, (dt / wp.max(tau_cond, dt)) * drive * g_fl)
    s_div_out[idx] = -(frac / dt) * (wp.float64(1.0) - p)


@wp.kernel
def add_bubble_cond_jump(
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    p: wp.array(dtype=wp.float64),
    p_cond: wp.array(dtype=wp.float64),
    jump: wp.array(dtype=wp.float64),
    threshold: wp.float64,
):
    """Superpose enclosed cold-bubble condensation gauge pressure onto GFM jump.

    Matches recoil_jump sign convention:
      - l metal, r void: jump += -p_cond[r]  (since p_cond <= 0, adds +|p_cond|)
      - l void, r metal: jump += +p_cond[l]  (since p_cond <= 0, adds -|p_cond|)
    """
    f = wp.tid()
    l = left[f]
    r = right[f]
    l_metal = p[l] >= threshold
    r_metal = p[r] >= threshold
    if l_metal and (not r_metal):
        jump[f] = jump[f] - p_cond[r]
    elif (not l_metal) and r_metal:
        jump[f] = jump[f] + p_cond[l]


class VoidBubbleCondensation:
    """GPU-resident flood-fill & condensation pressure/sink state for single-phase void."""

    def __init__(self, nx: int, ny: int, nz: int, half_y: bool = False):
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.nc = self.nx * self.ny * self.nz
        self.half_y = 1 if half_y else 0
        self.open_a = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self.open_b = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self.open_hi_a = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self.open_hi_b = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self.p_cond = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self.s_div = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self._step_counter = 0

    def update(
        self,
        phi: wp.array,
        T: wp.array,
        void_thr: float,
        T_boil: float,
        T_liq: float,
        fl: wp.array | None = None,
        dt: float = 0.0,
    ) -> wp.array:
        nx, ny, nz, nc = self.nx, self.ny, self.nz, self.nc
        stride = max(1, int(os.environ.get("LPBF_VOID_BUBBLE_COND_STRIDE", "10").strip() or "10"))
        p_atm = float(os.environ.get("LPBF_VOID_BUBBLE_COND_PA", "101325.0").strip() or "101325.0")
        max_local_cells = int(os.environ.get("LPBF_VOID_BUBBLE_COND_MAX_CELLS", "0").strip() or "0")
        enable_zombie = os.environ.get("LPBF_VOID_BUBBLE_COND_ZOMBIE", "1").strip() != "0"
        heal_thr = float(os.environ.get("LPBF_VOID_BUBBLE_COND_HEAL_THR", "0.50").strip() or "0.50")
        tau_us = float(os.environ.get("LPBF_VOID_BUBBLE_COND_TAU_US", "1.0").strip() or "1.0")
        thr = wp.float64(float(void_thr))
        hthr = wp.float64(max(float(void_thr) + 0.05, min(heal_thr, 0.90)))

        if (self._step_counter % stride) == 0:
            n_iters = min(max(nx + ny + nz, 120), 220)
            if (n_iters % 2) == 1:
                n_iters += 1
            wp.launch(
                _void_flood_init_kernel, dim=nc,
                inputs=[phi, self.open_a, thr, nx, ny, nz, self.half_y],
                device=_DEV,
            )
            for _ in range(n_iters // 2):
                wp.launch(_void_flood_step_kernel, dim=nc, inputs=[phi, self.open_a, self.open_b, thr, nx, ny, nz], device=_DEV)
                wp.launch(_void_flood_step_kernel, dim=nc, inputs=[phi, self.open_b, self.open_a, thr, nx, ny, nz], device=_DEV)
            if enable_zombie and fl is not None and dt > 0.0:
                wp.launch(
                    _void_flood_init_kernel, dim=nc,
                    inputs=[phi, self.open_hi_a, hthr, nx, ny, nz, self.half_y],
                    device=_DEV,
                )
                for _ in range(n_iters // 2):
                    wp.launch(_void_flood_step_kernel, dim=nc, inputs=[phi, self.open_hi_a, self.open_hi_b, hthr, nx, ny, nz], device=_DEV)
                    wp.launch(_void_flood_step_kernel, dim=nc, inputs=[phi, self.open_hi_b, self.open_hi_a, hthr, nx, ny, nz], device=_DEV)
        self._step_counter += 1

        wp.launch(
            _bubble_cond_pressure_kernel, dim=nc,
            inputs=[
                phi, T, self.open_a, self.p_cond, thr,
                wp.float64(float(T_boil)), wp.float64(float(T_liq)), wp.float64(p_atm),
                int(max_local_cells), nx, ny, nz,
            ],
            device=_DEV,
        )
        if enable_zombie and fl is not None and dt > 0.0 and tau_us > 0.0:
            tau_s = max(10.0 * float(dt), tau_us * 1.0e-6)
            wp.launch(
                _bubble_zombie_sink_kernel, dim=nc,
                inputs=[
                    phi, T, fl, self.open_hi_a, self.s_div,
                    thr, hthr,
                    wp.float64(float(T_boil)), wp.float64(float(T_liq)),
                    wp.float64(float(dt)), wp.float64(tau_s), wp.float64(0.15),
                    int(max_local_cells), nx, ny, nz,
                ],
                device=_DEV,
            )
        else:
            self.s_div.zero_()
        return self.p_cond
