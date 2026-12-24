"""Assembled first-order thermal/flow step on a uniform flow box.

Sequence (same as clean_solver.ShortThermalFlowSolver.advance):

    Marangoni shear -> implicit viscous predict (Darcy drag + traction)
                    -> variable-mobility projection -> conservative enthalpy transport

Momentum advection and viscous dissipation heating are omitted, as upstream.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .faces import FaceMesh
from .csf import csf_force
from .curvature import height_normal
from .marangoni import marangoni_shear
from .operators import (advect_upwind, cell_gradient, divergence, gradient,
                        laplacian, pcg)
from .viscous import (component_lattice, mac_viscous_matrix, uniform_geometry,
                      viscous_predict)


@dataclass(frozen=True)
class FlowParameters:
    """Flow coefficients.

    Defaults match the Fluent case settings read from the .cas.h5 dump:

        (melt/solid-model-lever? #t)
        (melt/method-mushy-zone-constant ((constant . 10000000000.)))   -> C = 1e10
        (melt/liqf-small 0.0001)                                        -> eps = 1e-4
        (melt/pow-index 2.)                                             -> (1-f)^2
        (melt/therm-buoyancy? #f)                                       -> no buoyancy

    The material card's flow_diagnostic_parameters still carries
    mushy_C = 1e7 / mushy_eps = 1e-3, which is 1000x softer and does NOT
    reproduce the frozen solid; it is kept as a historical diagnostic value.
    """

    rho: float
    mu: float
    dgamma_dT: float
    mushy_C: float = 1.0e10
    mushy_eps: float = 1.0e-4
    activation_exponent: float = 1.0
    projection: str = "cpu"           # "cpu" | "gpu"
    buoyancy: bool = False
    beta_T: float = 1.005e-4          # 1/K, thermal expansion
    T_ref: float = 300.0
    gravity: tuple = (0.0, 0.0, -9.81)
    sigma: float = 0.0                # surface tension [N/m], 0 disables the CSF term

    def __post_init__(self):
        if self.rho <= 0.0 or self.mu <= 0.0:
            raise ValueError("rho and mu must be positive")
        if not np.isfinite(self.dgamma_dT):
            raise ValueError("dgamma_dT must be finite")
        if self.mushy_C < 0.0 or self.mushy_eps <= 0.0:
            raise ValueError("invalid mushy parameters")


def mushy_drag(liquid_fraction, constant: float, epsilon: float) -> np.ndarray:
    """Cell Darcy coefficient beta = C (1-f_l)^2 / (f_l^3 + eps)  [kg/(m3 s)]."""
    fl = np.asarray(liquid_fraction, dtype=float)
    if np.any(fl < 0.0) or np.any(fl > 1.0):
        raise ValueError("liquid fraction must lie in [0, 1]")
    beta = constant * (1.0 - fl) ** 2 / (fl ** 3 + epsilon)
    if not np.all(np.isfinite(beta)):
        raise ValueError("mushy drag overflow")
    return beta


def face_beta(mesh: FaceMesh, beta: np.ndarray) -> np.ndarray:
    """Arithmetic cell-to-face average, as upstream mushy_drag_coefficients."""
    return 0.5 * (np.asarray(beta)[mesh.left] + np.asarray(beta)[mesh.right])


def buoyancy_force(temperature, params: FlowParameters) -> np.ndarray:
    """Boussinesq body force density [N/m3], cell centred: -rho beta (T-Tref) g."""
    T = np.asarray(temperature, dtype=float)
    g = np.asarray(params.gravity, dtype=float)
    if g.shape != (3,):
        raise ValueError("gravity must be a 3-vector")
    return -params.rho * params.beta_T * (T - params.T_ref)[..., None] * g[None, None, None, :]


def scalar_to_faces(mesh: FaceMesh, field, geom: dict):
    """Cell scalar -> the three MAC component arrays (arithmetic mean, walls copy)."""
    values = np.asarray(field, dtype=float)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    if values.shape != shape:
        raise ValueError("field must be a cell-centred scalar")
    flat = values.ravel()
    average = 0.5 * (flat[mesh.left] + flat[mesh.right])
    out = []
    for axis in range(3):
        component = np.empty(list(shape[:axis]) + [shape[axis] + 1] + list(shape[axis + 1:]))
        interior = tuple(slice(None) if k != axis else slice(1, -1) for k in range(3))
        component[interior] = average[component_lattice(mesh, axis, geom).ravel()].reshape(
            [shape[k] - (1 if k == axis else 0) for k in range(3)])
        for index in (0, -1):
            wall = tuple(slice(None) if k != axis else index for k in range(3))
            component[wall] = values[wall]
        out.append(component)
    return out


def buoyancy_faces(mesh: FaceMesh, temperature, params: FlowParameters, geom: dict):
    """Boussinesq force on the MAC faces: f = -rho beta (T - Tref) g."""
    delta = scalar_to_faces(mesh, np.asarray(temperature, dtype=float) - params.T_ref, geom)
    g = np.asarray(params.gravity, dtype=float)
    scale = -params.rho * params.beta_T
    return tuple(scale * g[axis] * delta[axis] for axis in range(3))


def cell_to_faces(mesh: FaceMesh, field, geom: dict):
    """Cell-centred vector field -> the three MAC component arrays (walls copy)."""
    values = np.asarray(field, dtype=float)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    if values.shape != shape + (3,):
        raise ValueError("field must be cell centred with three components")
    flat = values.reshape(-1, 3)
    average = 0.5 * (flat[mesh.left] + flat[mesh.right])
    out = []
    for axis in range(3):
        component = np.empty(list(shape[:axis]) + [shape[axis] + 1] + list(shape[axis + 1:]) + [3])
        interior = tuple(slice(None) if k != axis else slice(1, -1) for k in range(3))
        component[interior] = average[component_lattice(mesh, axis, geom).ravel()].reshape(
            [shape[k] - (1 if k == axis else 0) for k in range(3)] + [3])
        for side, index in ((0, 0), (1, -1)):
            wall = tuple(slice(None) if k != axis else index for k in range(3))
            component[wall] = values[wall]
        out.append(component[..., axis])
    return tuple(out)


def _smooth_vec3(f, passes: int):
    """[1,2,1]/4 smoothing of a (nx, ny, nz, 3) field, edge padded."""
    out = f
    for _ in range(max(0, int(passes))):
        for axis in range(3):
            p = np.pad(out, [(1, 1) if a == axis else (0, 0) for a in range(3)] + [(0, 0)],
                       mode="edge")
            out = 0.25 * (np.take(p, range(0, p.shape[axis] - 2), axis=axis)
                          + 2.0 * np.take(p, range(1, p.shape[axis] - 1), axis=axis)
                          + np.take(p, range(2, p.shape[axis]), axis=axis))
    return out


def marangoni_csf_faces(mesh: FaceMesh, temperature, phi, params: FlowParameters, geom: dict,
                        mag_smooth: int = 1, liquid_fraction=None, liq_lo: float = 0.90,
                        grad_smooth: int = 0, grad_tmax=None, normal_from: str = "phi",
                        force_smooth: int = 0, mode_3d: bool | None = None,
                        rho_l: float = 4405.0, rho_g: float = 15.0,
                        mirror_y: bool = False, normal_smooth_passes: int = 2):
    """Tangential Marangoni force density on the MAC faces [N/m^3].

        f = dgamma_dT * |grad(phi)| * [ grad(T) - (grad(T).n) n ]

    When ``mode_3d=True`` (or ``LPBF_MARANGONI_3D=1``), upgrades to full 3D
    density-scaled CSF (OpenFOAM / Brackbill-Kothe):
      - True 3D coarea delta |grad(phi)| * (2*rho/(rho_l + rho_g)) for phi >= 0.01
        (no 2D column-z normalization that underestimates steep keyhole walls);
      - Smooth 3D interface unit normal n_3d from 2-pass smoothed phi with exact
        half-Y mirror symmetry at j=0 (handles overhangs, steep walls, bubbles);
      - Optional smoothing controlled via ``LPBF_MARANGONI_3D_SMOOTH`` (default 0).
    """
    import os as _os_m3
    if mode_3d is None:
        mode_3d = (_os_m3.environ.get("LPBF_MARANGONI_3D", "0").strip() == "1")

    nx, ny, nz = int(geom["nx"]), int(geom["ny"]), int(geom["nz"])
    dx, dy, dz = float(geom["dx"]), float(geom["dy"]), float(geom["dz"])
    T3 = np.asarray(temperature, dtype=float).reshape(nx, ny, nz)
    P3 = np.asarray(phi, dtype=float).reshape(nx, ny, nz)
    Tg = np.minimum(T3, grad_tmax) if grad_tmax else T3
    gT = cell_gradient(mesh, Tg.ravel())          # (n_cells, 3)
    if grad_smooth:
        gT = _smooth_vec3(gT.reshape(nx, ny, nz, 3), grad_smooth).reshape(-1, 3)
    gP = cell_gradient(mesh, P3.ravel())
    mag = np.sqrt((gP * gP).sum(axis=1))

    if mode_3d:
        p_flat = P3.ravel()
        rho_c = rho_g + (rho_l - rho_g) * p_flat
        scale_rho = (2.0 * rho_c) / (rho_l + rho_g)
        mag3 = np.where(p_flat >= 0.01, mag * scale_rho, 0.0).reshape(nx, ny, nz)
        if liquid_fraction is not None:
            fl3 = np.asarray(liquid_fraction, dtype=float).reshape(nx, ny, nz)
            t = np.clip((fl3 - liq_lo) / 0.10, 0.0, 1.0)
            mag3 = mag3 * (t * t * (3.0 - 2.0 * t))
        mag_flat = mag3.ravel()

        # Smooth 3D phi (matching forces_warp._smooth_phi_axis_kernel exactly)
        phi_s = P3.copy()
        for _ in range(max(0, int(normal_smooth_passes))):
            if nx >= 3:
                g = phi_s.copy()
                phi_s[1:-1, :, :] = 0.5 * g[1:-1, :, :] + 0.25 * (g[2:, :, :] + g[:-2, :, :])
            if ny >= 2:
                g = phi_s.copy()
                if ny >= 3:
                    phi_s[:, 1:-1, :] = 0.5 * g[:, 1:-1, :] + 0.25 * (g[:, 2:, :] + g[:, :-2, :])
                if mirror_y:
                    phi_s[:, 0, :] = 0.75 * g[:, 0, :] + 0.25 * g[:, 1, :]
            if nz >= 3:
                g = phi_s.copy()
                phi_s[:, :, 1:-1] = 0.5 * g[:, :, 1:-1] + 0.25 * (g[:, :, 2:] + g[:, :, :-2])

        # Central-difference 3D unit normal (matching _normal_from_phi_3d_kernel exactly)
        px = np.empty_like(phi_s)
        px[1:-1, :, :] = (phi_s[2:, :, :] - phi_s[:-2, :, :]) * (0.5 / dx)
        px[0, :, :] = (phi_s[min(1, nx - 1), :, :] - phi_s[0, :, :]) * (0.5 / dx)
        px[-1, :, :] = (phi_s[-1, :, :] - phi_s[max(0, nx - 2), :, :]) * (0.5 / dx)

        py = np.empty_like(phi_s)
        py[:, 1:-1, :] = (phi_s[:, 2:, :] - phi_s[:, :-2, :]) * (0.5 / dy)
        py[:, 0, :] = (phi_s[:, min(1, ny - 1), :] - phi_s[:, 0, :]) * (0.5 / dy)
        py[:, -1, :] = (phi_s[:, -1, :] - phi_s[:, max(0, ny - 2), :]) * (0.5 / dy)

        pz = np.empty_like(phi_s)
        pz[:, :, 1:-1] = (phi_s[:, :, 2:] - phi_s[:, :, :-2]) * (0.5 / dz)
        pz[:, :, 0] = (phi_s[:, :, min(1, nz - 1)] - phi_s[:, :, 0]) * (0.5 / dz)
        pz[:, :, -1] = (phi_s[:, :, -1] - phi_s[:, :, max(0, nz - 2)]) * (0.5 / dz)

        gmag = np.sqrt(px * px + py * py + pz * pz)
        thresh = 1.0e-6 / dx
        valid_n = gmag > thresh
        inv_g = np.where(valid_n, 1.0 / np.where(valid_n, gmag, 1.0), 0.0)
        normal = np.column_stack([
            (px * inv_g).ravel(),
            (py * inv_g).ravel(),
            (pz * inv_g).ravel(),
        ])
        gdotn = (gT * normal).sum(axis=1)
        tangential = gT - normal * gdotn[:, None]
        force = params.dgamma_dT * mag_flat[:, None] * tangential
        f3 = force.reshape(nx, ny, nz, 3)
        f_sm = int(_os_m3.environ.get("LPBF_MARANGONI_3D_SMOOTH", "0").strip() or "0")
        if f_sm > 0:
            f3 = _smooth_vec3(f3, f_sm)
        return cell_to_faces(mesh, f3, geom)

    # Legacy 2D column-height path (unchanged for backward compatibility)
    mag3 = mag.reshape(nx, ny, nz) * P3
    col = mag3.sum(axis=2) * dz
    good = col > 1e-12
    scale = np.ones_like(col)
    scale[good] = 1.0 / col[good]
    mag3 = mag3 * scale[:, :, None]

    for _ in range(int(mag_smooth)):
        g = mag3.copy()
        mag3[1:-1] = 0.5 * g[1:-1] + 0.25 * (g[2:] + g[:-2])
        g = mag3.copy()
        mag3[:, 1:-1] = 0.5 * g[:, 1:-1] + 0.25 * (g[:, 2:] + g[:, :-2])
    if mag_smooth:
        col = mag3.sum(axis=2) * dz
        good = col > 1e-12
        scale = np.ones_like(col)
        scale[good] = 1.0 / col[good]
        mag3 = mag3 * scale[:, :, None]

    if liquid_fraction is not None:
        fl3 = np.asarray(liquid_fraction, dtype=float).reshape(nx, ny, nz)
        t = np.clip((fl3 - liq_lo) / 0.10, 0.0, 1.0)
        mag3 = mag3 * (t * t * (3.0 - 2.0 * t))

    mag = mag3.ravel()

    if normal_from == "height":
        n2, _tilt = height_normal(P3, dx, dy, dz)
        normal = np.repeat(n2[None, :, :, :], nz, axis=0) \
            .transpose(1, 2, 0, 3).reshape(-1, 3)
    else:
        normal = gP / np.maximum(np.sqrt((gP * gP).sum(axis=1)), 1e-30)[:, None]
    gdotn = (gT * normal).sum(axis=1)
    tangential = gT - normal * gdotn[:, None]
    force = params.dgamma_dT * mag[:, None] * tangential
    shape3 = (nx, ny, nz, 3)
    f3 = force.reshape(shape3)
    if force_smooth:
        f3 = _smooth_vec3(f3, force_smooth)
    return cell_to_faces(mesh, f3, geom)


def recoil_csf_faces(mesh: FaceMesh, temperature, phi, params, geom: dict,
                     mag_smooth: int = 1, liquid_fraction=None, liq_lo: float = 0.90,
                     factor: float = 0.54, normal_from: str = "phi",
                     force_smooth: int = 0, **recoil_kw):
    """Normal recoil force density on the MAC faces [N/m^3].

        f = -p_recoil(T) * |grad(phi)| * n ,   n = grad(phi)/|grad(phi)|

    The vapour leaves the superheated surface and pushes the interface BACK into
    the liquid, so the force is along -n.  Flow-3D runs this case with
    if_prsrecoil = 1; our solver had no recoil at all.  At 3200 K
    p_recoil ~ 82 kPa against a Marangoni traction of ~4 kPa, so this is the
    dominant surface force and its absence is the obvious candidate for the
    melt depth coming out 25% too shallow.

    The interface-delta machinery below mirrors marangoni_csf_faces exactly (the
    |grad phi| normalisation and the alternation smoothing are the same physics),
    so the two forces are localised identically and can be added.
    """
    from .recoil import recoil_pressure
    T3 = np.asarray(temperature, dtype=float).reshape(geom["nx"], geom["ny"], geom["nz"])
    P3 = np.asarray(phi, dtype=float).reshape(geom["nx"], geom["ny"], geom["nz"])
    gP = cell_gradient(mesh, P3.ravel())
    mag = np.sqrt((gP * gP).sum(axis=1))
    mag3 = mag.reshape(geom["nx"], geom["ny"], geom["nz"]) * P3
    col = mag3.sum(axis=2) * geom["dz"]
    good = col > 1e-12
    scale = np.ones_like(col)
    scale[good] = 1.0 / col[good]
    mag3 = mag3 * scale[:, :, None]
    for _ in range(int(mag_smooth)):
        g = mag3.copy()
        mag3[1:-1] = 0.5 * g[1:-1] + 0.25 * (g[2:] + g[:-2])
        g = mag3.copy()
        mag3[:, 1:-1] = 0.5 * g[:, 1:-1] + 0.25 * (g[:, 2:] + g[:, :-2])
    if mag_smooth:
        col = mag3.sum(axis=2) * geom["dz"]
        good = col > 1e-12
        scale = np.ones_like(col)
        scale[good] = 1.0 / col[good]
        mag3 = mag3 * scale[:, :, None]
    if liquid_fraction is not None:
        fl3 = np.asarray(liquid_fraction, dtype=float).reshape(
            geom["nx"], geom["ny"], geom["nz"])
        t = np.clip((fl3 - liq_lo)/0.10, 0.0, 1.0)
        mag3 = mag3 * (t*t*(3.0 - 2.0*t))
    mag = mag3.ravel()
    if normal_from == "height":
        from .curvature import height_normal
        n2, _tilt = height_normal(P3, geom["dx"], geom["dy"], geom["dz"])
        normal = -np.repeat(n2[None, :, :, :], geom["nz"], axis=0) \
            .transpose(1, 2, 0, 3).reshape(-1, 3)
    else:
        normal = gP / np.maximum(np.sqrt((gP * gP).sum(axis=1)), 1e-30)[:, None]
    p = np.asarray(recoil_pressure(T3.ravel(), factor=factor, **recoil_kw), dtype=float)
    # normal points INTO the liquid (phi rises from gas to liquid), so the vapour
    # pressure pushes the interface back into the liquid along +normal.
    force = p[:, None] * mag[:, None] * normal
    shape3 = (geom["nx"], geom["ny"], geom["nz"], 3)
    f3 = force.reshape(shape3)
    if force_smooth:
        f3 = _smooth_vec3(f3, force_smooth)
    return cell_to_faces(mesh, f3, geom)


def pressure_mobility(dt: float, rho: float, beta_face: np.ndarray | None) -> np.ndarray:
    """m_f = 1 / (1 + dt beta_f / rho); 1 without drag."""
    if beta_face is None:
        return np.ones(1)
    return 1.0 / (1.0 + dt / rho * np.asarray(beta_face, dtype=float))


def pack_faces(mesh: FaceMesh, components, geom: dict) -> np.ndarray:
    """MAC component arrays -> one vector over every internal face."""
    out = np.zeros(mesh.n_faces, dtype=float)
    for axis in range(3):
        component = np.asarray(components[axis], dtype=float)
        interior = component[tuple(slice(None) if k != axis else slice(1, -1) for k in range(3))]
        out[component_lattice(mesh, axis, geom).ravel()] = interior.ravel()
    return out


def unpack_faces(mesh: FaceMesh, vector: np.ndarray, geom: dict):
    """One vector over internal faces -> the three MAC component arrays."""
    shape = (geom["nx"], geom["ny"], geom["nz"])
    vector = np.asarray(vector, dtype=float)
    out = []
    for axis in range(3):
        component = np.zeros(list(shape[:axis]) + [shape[axis] + 1] + list(shape[axis + 1:]))
        interior = tuple(slice(None) if k != axis else slice(1, -1) for k in range(3))
        component[interior] = vector[component_lattice(mesh, axis, geom).ravel()].reshape(
            [shape[k] - (1 if k == axis else 0) for k in range(3)])
        out.append(component)
    return tuple(out)


_GPU_SOLVERS = {}


def gpu_solver(mesh: FaceMesh, geom: dict):
    """One cached GpuPressureSolver per mesh."""
    key = id(mesh)
    if key not in _GPU_SOLVERS:
        from .mg_gpu import GpuPressureSolver
        _GPU_SOLVERS[key] = GpuPressureSolver(mesh, geom)
    return _GPU_SOLVERS[key]


def project_drag(mesh: FaceMesh, u_face: np.ndarray, dt: float, rho: float,
                 weight: np.ndarray | None = None, rtol: float = 1e-13,
                 solver=None, x0=None):
    """Variable-mobility projection: A p = -rho V div(u)/dt, u -= dt/rho m Gp."""
    weight = np.ones(mesh.n_faces) if weight is None else np.asarray(weight, dtype=float)
    if weight.size == 1:
        weight = np.full(mesh.n_faces, float(weight[0]))
    if weight.shape != (mesh.n_faces,):
        raise ValueError("mobility must be defined on the internal faces")
    u = np.asarray(u_face, dtype=float).copy()
    div_star = divergence(mesh, u)
    rhs = -rho / dt * mesh.volume * div_star
    rhs = rhs - rhs.mean()
    if solver is None:
        matrix = laplacian(mesh, weight)
        p, iterations, residual = pcg(matrix, rhs, rtol=rtol)
    else:
        p, iterations, residual = solver.solve(rhs, weight, rtol=rtol, x0=x0)
    p -= p.mean()
    u -= dt / rho * weight * gradient(mesh, p)
    div = divergence(mesh, u)
    return u, p, {"div_before": float(np.abs(div_star).max()),
                  "div_after": float(np.abs(div).max()),
                  "pcg_iterations": int(iterations),
                  "pcg_relative_residual": float(residual),
                  "mobility_min": float(weight.min())}


def flow_step(mesh: FaceMesh, temperature, liquid_fraction, enthalpy, velocity,
              dt: float, params: FlowParameters, cfl_limit: float = 0.8,
              rtol: float = 1e-12, projection_rtol: float = 1e-10, vof=None):
    """One first-order Marangoni + Stokes + projection + transport step."""
    geom = uniform_geometry(mesh)
    shape = (geom["nx"], geom["ny"], geom["nz"])
    T3 = np.asarray(temperature, dtype=float).reshape(shape)
    fl3 = np.asarray(liquid_fraction, dtype=float).reshape(shape)
    H = np.asarray(enthalpy, dtype=float).copy()
    if not np.all(np.isfinite(H)):
        raise ValueError("enthalpy must be finite")

    activation = fl3 ** params.activation_exponent
    tau = marangoni_shear(T3, geom["dx"], geom["dy"], params.dgamma_dT, activation=activation)

    beta = mushy_drag(fl3, params.mushy_C, params.mushy_eps)
    beta_f = face_beta(mesh, beta.ravel())
    weight = pressure_mobility(dt, params.rho, beta_f) if params.mushy_C > 0.0 else None

    forces = None
    if params.buoyancy:
        forces = buoyancy_faces(mesh, T3, params, geom)
    if params.sigma > 0.0 and vof is not None:
        # vof = (volume_fraction, curvature) on the cell grid -> balanced-force CSF
        phi_vof, kappa_vof = vof
        csf = unpack_faces(mesh, csf_force(mesh,
                             np.asarray(phi_vof, dtype=float).ravel(),
                             np.asarray(kappa_vof, dtype=float).ravel(),
                             params.sigma), geom)
        forces = csf if forces is None else tuple(forces[i] + csf[i] for i in range(3))
    if params.projection == "gpu":
        from .viscous_gpu import viscous_predict_gpu
        predicted, visc_info = viscous_predict_gpu(
            mesh, velocity, dt, params.rho, params.mu, top_shear=tau,
            drag_face=beta_f, body_force=forces, rtol=1e-12)
    else:
        predicted, visc_info = viscous_predict(
            mesh, velocity, dt, params.rho, params.mu, top_shear=tau,
            drag_face=beta_f, body_force=forces, solve=None, rtol=rtol)
    u_star = pack_faces(mesh, predicted, geom)
    solver = gpu_solver(mesh, geom) if params.projection == "gpu" else None
    u_new, p, proj_info = project_drag(mesh, u_star, dt, params.rho, weight,
                                       rtol=projection_rtol, solver=solver)

    # conservative enthalpy transport with CFL substepping
    speed = np.abs(u_new)
    h_min = min(geom["dx"], geom["dy"], geom["dz"])
    cfl = dt * float(speed.max()) / h_min if speed.size else 0.0
    substeps = max(1, int(np.ceil(cfl / cfl_limit)))
    dt_sub = dt / substeps
    before = float(H.sum())
    for _ in range(substeps):
        H, info_h = advect_upwind(mesh, H, u_new, dt_sub)
    drift = abs(float(H.sum()) - before) / max(abs(before), 1e-300)

    return (unpack_faces(mesh, u_new, geom), H, p,
            {"tau_max_Pa": float(max(np.abs(tau[0]).max(), np.abs(tau[1]).max())),
             "buoyancy": bool(params.buoyancy),
             "cfl": cfl, "substeps": substeps,
             "div_after": proj_info["div_after"],
             "projection_rtol": float(projection_rtol),
             "pcg_iterations": proj_info["pcg_iterations"],
             "pcg_residual": proj_info["pcg_relative_residual"],
             "mobility_min": proj_info["mobility_min"],
             "enthalpy_drift": drift,
             "viscous_iterations": visc_info["iterations"]})
