"""GPU-resident Option C: Two-species gas (condensable metal vapor Yv + non-condensable Argon)
and closed-cavity subcooled vapor condensation divergence sink S_div <= 0.

Physics:
  - Gas phase carries metal vapor mass/volume fraction Yv in [0, 1] (0 = pure Argon, 1 = pure metal vapor).
  - Boiling keyhole walls (T_metal >= T_boil - 250 K) inject metal vapor (Yv -> 1); open top stays pure Argon (Yv = 0).
  - Yv advects with MAC velocity + physical binary gas diffusion (D_vap ~ 2e-4 m^2/s) inside gas regions.
  - GPU 6-connected flood-fill from open exterior gas boundaries distinguishes open keyhole/atmosphere (open_mask=1)
    from pinched-off closed interior cavities (open_mask=0, phi < 0.45).
  - Inside closed cavities surrounded by liquid metal (3x3x3 max fl > 0.2) and subcooled below T_boil,
    a volumetric condensation sink S_div <= 0 is supplied to the pressure projection RHS:
        S_div = -(Yv / tau_cond) * clamp((T_boil - T_wall) / (T_boil - T_liq), 0, 1) * (1 - phi)
    and Yv is updated conservatively for non-condensable Argon retention:
        dYv/dt = (1 - Yv) * S_div   (so pure Argon Yv=0 never condenses; mixed gas stops when Argon fills cavity).
"""
from __future__ import annotations

import os
import warp as wp

_DEV = "cuda:0"


@wp.kernel
def _flood_init_kernel(
    phi: wp.array(dtype=wp.float64),
    open_mask: wp.array(dtype=wp.int32),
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
    if is_ext:
        if phi[idx] < wp.float64(0.5):
            open_mask[idx] = int(1)
        else:
            open_mask[idx] = int(0)
    else:
        open_mask[idx] = int(0)


@wp.kernel
def _flood_step_kernel(
    phi: wp.array(dtype=wp.float64),
    src: wp.array(dtype=wp.int32),
    dst: wp.array(dtype=wp.int32),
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
    if phi[idx] >= wp.float64(0.5):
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
def _inject_and_advect_yv_kernel(
    yv_in: wp.array(dtype=wp.float64),
    yv_out: wp.array(dtype=wp.float64),
    phi: wp.array(dtype=wp.float64),
    T: wp.array(dtype=wp.float64),
    ux: wp.array(dtype=wp.float64),
    uy: wp.array(dtype=wp.float64),
    uz: wp.array(dtype=wp.float64),
    T_boil: wp.float64,
    tau_inj: wp.float64,
    D_vap: wp.float64,
    dx: wp.float64,
    dy: wp.float64,
    dz: wp.float64,
    dt: wp.float64,
    nx: int,
    ny: int,
    nz: int,
):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz

    # Open ambient top is pure Argon; deep solid/liquid metal has no gas vapor
    if k == nz - 1 or phi[idx] >= wp.float64(0.95):
        yv_out[idx] = wp.float64(0.0)
        return

    yc = yv_in[idx]
    s = ny * nz

    # 1st-order upwind advection from MAC velocities
    # x-faces: ux shape (nx+1, ny, nz)
    ux_l = ux[(i * ny + j) * nz + k]
    ux_r = ux[((i + 1) * ny + j) * nz + k]
    uc = wp.float64(0.5) * (ux_l + ux_r)
    dydx = wp.float64(0.0)
    if uc > wp.float64(0.0) and i > 0:
        dydx = (yc - yv_in[idx - s]) / dx
    elif uc < wp.float64(0.0) and i < nx - 1:
        dydx = (yv_in[idx + s] - yc) / dx

    # y-faces: uy shape (nx, ny+1, nz)
    uy_l = uy[(i * (ny + 1) + j) * nz + k]
    uy_r = uy[(i * (ny + 1) + (j + 1)) * nz + k]
    vc = wp.float64(0.5) * (uy_l + uy_r)
    dydy = wp.float64(0.0)
    if vc > wp.float64(0.0) and j > 0:
        dydy = (yc - yv_in[idx - nz]) / dy
    elif vc < wp.float64(0.0) and j < ny - 1:
        dydy = (yv_in[idx + nz] - yc) / dy

    # z-faces: uz shape (nx, ny, nz+1)
    uz_l = uz[(i * ny + j) * (nz + 1) + k]
    uz_r = uz[(i * ny + j) * (nz + 1) + (k + 1)]
    wc = wp.float64(0.5) * (uz_l + uz_r)
    dydz = wp.float64(0.0)
    if wc > wp.float64(0.0) and k > 0:
        dydz = (yc - yv_in[idx - 1]) / dz
    elif wc < wp.float64(0.0) and k < nz - 1:
        dydz = (yv_in[idx + 1] - yc) / dz

    y_adv = yc - dt * (uc * dydx + vc * dydy + wc * dydz)

    # Gentle gas-phase binary diffusion (only between gas/interface cells, stability-capped)
    alpha_d = wp.min(wp.float64(0.10), D_vap * dt / (dx * dx))
    if alpha_d > wp.float64(0.0):
        lap = wp.float64(0.0)
        if i > 0:
            if phi[idx - s] < wp.float64(0.95):
                lap += yv_in[idx - s] - yc
        if i < nx - 1:
            if phi[idx + s] < wp.float64(0.95):
                lap += yv_in[idx + s] - yc
        if j > 0:
            if phi[idx - nz] < wp.float64(0.95):
                lap += yv_in[idx - nz] - yc
        if j < ny - 1:
            if phi[idx + nz] < wp.float64(0.95):
                lap += yv_in[idx + nz] - yc
        if k > 0:
            if phi[idx - 1] < wp.float64(0.95):
                lap += yv_in[idx - 1] - yc
        if k < nz - 1:
            if phi[idx + 1] < wp.float64(0.95):
                lap += yv_in[idx + 1] - yc
        y_adv = y_adv + alpha_d * lap

    y_adv = wp.clamp(y_adv, wp.float64(0.0), wp.float64(1.0))

    # Boiling keyhole interface vapor injection (T_metal >= T_boil - 250 K)
    T_hot = wp.float64(0.0)
    if phi[idx] > wp.float64(0.05):
        T_hot = T[idx]
    if i > 0:
        if phi[idx - s] >= wp.float64(0.5):
            T_hot = wp.max(T_hot, T[idx - s])
    if i < nx - 1:
        if phi[idx + s] >= wp.float64(0.5):
            T_hot = wp.max(T_hot, T[idx + s])
    if j > 0:
        if phi[idx - nz] >= wp.float64(0.5):
            T_hot = wp.max(T_hot, T[idx - nz])
    if j < ny - 1:
        if phi[idx + nz] >= wp.float64(0.5):
            T_hot = wp.max(T_hot, T[idx + nz])
    if k > 0:
        if phi[idx - 1] >= wp.float64(0.5):
            T_hot = wp.max(T_hot, T[idx - 1])
    if k < nz - 1:
        if phi[idx + 1] >= wp.float64(0.5):
            T_hot = wp.max(T_hot, T[idx + 1])

    T_onset = T_boil - wp.float64(250.0)
    if T_hot > T_onset:
        frac = wp.clamp((T_hot - T_onset) / wp.float64(250.0), wp.float64(0.0), wp.float64(1.0))
        relax = wp.min(wp.float64(1.0), dt / tau_inj) * frac
        y_adv = y_adv + (wp.float64(1.0) - y_adv) * relax

    yv_out[idx] = wp.clamp(y_adv, wp.float64(0.0), wp.float64(1.0))


@wp.kernel
def _compute_condensation_sink_kernel(
    phi: wp.array(dtype=wp.float64),
    T: wp.array(dtype=wp.float64),
    fl: wp.array(dtype=wp.float64),
    open_mask: wp.array(dtype=wp.int32),
    yv: wp.array(dtype=wp.float64),
    s_div_out: wp.array(dtype=wp.float64),
    T_boil: wp.float64,
    T_liq: wp.float64,
    tau_cond: wp.float64,
    max_shrink_per_step: wp.float64,
    phi_max: wp.float64,
    dt: wp.float64,
    nx: int,
    ny: int,
    nz: int,
):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    # Only act on closed interior gas/interface cells with condensable metal vapor
    if open_mask[idx] != 0 or phi[idx] >= phi_max:
        s_div_out[idx] = wp.float64(0.0)
        return
    yc = yv[idx]
    if yc <= wp.float64(1e-4):
        s_div_out[idx] = wp.float64(0.0)
        return

    i = idx / (ny * nz)
    rem = idx - i * ny * nz
    j = rem / nz
    k = rem - j * nz
    s = ny * nz

    # Check 3x3x3 neighborhood for molten metal wall (do NOT pull suction inside frozen solid!)
    fl_max = wp.float64(0.0)
    T_wall_sum = wp.float64(0.0)
    n_wall = int(0)
    for di in range(-1, 2):
        ii = i + di
        if ii >= 0 and ii < nx:
            for dj in range(-1, 2):
                jj = j + dj
                if jj >= 0 and jj < ny:
                    for dk in range(-1, 2):
                        kk = k + dk
                        if kk >= 0 and kk < nz:
                            nb = ii * s + jj * nz + kk
                            if phi[nb] >= wp.float64(0.5):
                                fl_max = wp.max(fl_max, fl[nb])
                                T_wall_sum += T[nb]
                                n_wall += int(1)

    # Also allow interior of a multi-cell bubble if its own T >= T_liq (surrounded by liquid cavity)
    if fl_max < wp.float64(0.20) and T[idx] < T_liq:
        s_div_out[idx] = wp.float64(0.0)
        return

    T_wall = T[idx]
    if n_wall > 0:
        T_wall = T_wall_sum / wp.float64(n_wall)

    denom = wp.max(T_boil - T_liq, wp.float64(100.0))
    subcool = wp.clamp((T_boil - T_wall) / denom, wp.float64(0.0), wp.float64(1.0))
    if subcool <= wp.float64(0.0):
        s_div_out[idx] = wp.float64(0.0)
        return

    sink = -(yc / tau_cond) * subcool * (wp.float64(1.0) - phi[idx])
    sink_cap = -max_shrink_per_step / wp.max(dt, wp.float64(1e-12))
    if sink < sink_cap:
        sink = sink_cap

    s_div_out[idx] = sink
    # Exact two-species update: as vapor condenses (sink < 0), remaining gas enriches in non-condensable Argon
    yv[idx] = wp.clamp(yc + (wp.float64(1.0) - yc) * sink * dt, wp.float64(0.0), wp.float64(1.0))


class VaporCondensationState:
    """GPU-resident state for Option C two-species vapor/Argon closed-bubble condensation."""

    def __init__(self, nx: int, ny: int, nz: int, half_y: bool = False):
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.nc = self.nx * self.ny * self.nz
        self.half_y = 1 if half_y else 0
        self.yv = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self.yv_tmp = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self.open_a = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self.open_b = wp.zeros(self.nc, dtype=wp.int32, device=_DEV)
        self.s_div = wp.zeros(self.nc, dtype=wp.float64, device=_DEV)
        self._step_counter = 0

    def update(
        self,
        phi: wp.array,
        T: wp.array,
        fl: wp.array,
        ux: wp.array,
        uy: wp.array,
        uz: wp.array,
        T_boil: float,
        T_liq: float,
        dx: float,
        dy: float,
        dz: float,
        dt: float,
        tau_cond_s: float,
    ) -> wp.array:
        nx, ny, nz, nc = self.nx, self.ny, self.nz, self.nc
        stride = max(1, int(os.environ.get("LPBF_VAPOR_COND_STRIDE", "10").strip() or "10"))
        tau_inj = float(os.environ.get("LPBF_VAPOR_INJ_TAU_US", "1.0").strip() or "1.0") * 1e-6
        d_vap = float(os.environ.get("LPBF_VAPOR_DIFF_M2S", "2e-4").strip() or "2e-4")
        max_shrink = float(os.environ.get("LPBF_VAPOR_MAX_SHRINK", "0.12").strip() or "0.12")
        phi_max = float(os.environ.get("LPBF_VAPOR_PHI_MAX", "0.45").strip() or "0.45")

        # 1. Inject + advect + diffuse vapor fraction Yv
        wp.launch(
            _inject_and_advect_yv_kernel, dim=nc,
            inputs=[
                self.yv, self.yv_tmp, phi, T, ux, uy, uz,
                wp.float64(T_boil), wp.float64(tau_inj), wp.float64(d_vap),
                wp.float64(dx), wp.float64(dy), wp.float64(dz), wp.float64(dt),
                nx, ny, nz,
            ],
            device=_DEV,
        )
        self.yv, self.yv_tmp = self.yv_tmp, self.yv

        # 2. Refresh open-atmosphere flood-fill mask every `stride` steps (100% GPU-resident, zero D2H sync)
        if (self._step_counter % stride) == 0:
            wp.launch(
                _flood_init_kernel, dim=nc,
                inputs=[phi, self.open_a, nx, ny, nz, self.half_y],
                device=_DEV,
            )
            n_iters = min(max(nz + 60, 100), 180)
            if (n_iters % 2) == 1:
                n_iters += 1
            for _ in range(n_iters // 2):
                wp.launch(_flood_step_kernel, dim=nc, inputs=[phi, self.open_a, self.open_b, nx, ny, nz], device=_DEV)
                wp.launch(_flood_step_kernel, dim=nc, inputs=[phi, self.open_b, self.open_a, nx, ny, nz], device=_DEV)
        self._step_counter += 1

        # 3. Compute closed-cavity subcooled condensation sink S_div <= 0 & update Yv conservatively
        wp.launch(
            _compute_condensation_sink_kernel, dim=nc,
            inputs=[
                phi, T, fl, self.open_a, self.yv, self.s_div,
                wp.float64(T_boil), wp.float64(T_liq), wp.float64(tau_cond_s),
                wp.float64(max_shrink), wp.float64(phi_max), wp.float64(dt), nx, ny, nz,
            ],
            device=_DEV,
        )
        return self.s_div
