"""Free-surface step: one-fluid variable density + CSF + Marangoni.

The LPBF surface is a liquid/vacuum interface: rho_gas/rho_liquid ~ 1e-5.  A
single fluid with one uniform density cannot represent that - the "gas" above
the melt has the same inertia as the melt, so the surface cannot oscillate and
the capillary force turns into an energy source instead of a restoring force.

This module adds the one-fluid model:

    rho(phi) = rho_l phi + rho_g (1 - phi)

    u* = u + dt f / rho_f                        (explicit forcing)
    viscous damping (implicit, liquid viscosity) (viscous_predict)
    div( (1/rho) grad p ) = div(u*)/dt           (variable-density projection)
    u  = u* - dt grad(p) / rho_f

Velocity stays divergence free, so the VOF transport keeps conserving volume.
"""
from __future__ import annotations

import os
import time

import numpy as np

from .csf import csf_force
from .gfm import face_jump, gfm_project
from .operators import cell_gradient, divergence, gradient, laplacian, pcg
from .step import pack_faces, unpack_faces
from .viscous import viscous_predict


def face_density(mesh, phi, rho_l: float, rho_g: float):
    """Density on the faces from the volume fraction."""
    p = np.asarray(phi, dtype=float)
    ph = 0.5 * (p[mesh.left] + p[mesh.right])
    return rho_g + (rho_l - rho_g) * ph


def variable_density_project(mesh, u_face, dt, rho_face, rtol: float = 1e-10,
                             drag_face=None):
    """Project onto div(u)=0 with a 1/(rho + dt*beta) weighted pressure operator."""
    u = np.asarray(u_face, dtype=float).copy()
    rho_eff = np.asarray(rho_face, dtype=float)
    if drag_face is not None:
        rho_eff = rho_eff + dt * np.asarray(drag_face, dtype=float)
    div_star = divergence(mesh, u)
    b = -mesh.volume * div_star / dt
    b = b - b.mean()
    A = laplacian(mesh, mobility=1.0 / rho_eff)
    p, iters, rel = pcg(A, b, rtol=rtol)
    p = p - p.mean()
    u = u - dt * gradient(mesh, p) / rho_eff
    return u, p, {"pcg_iterations": iters, "pcg_relative_residual": rel,
                  "div_linf": float(np.abs(divergence(mesh, u)).max())}


def free_surface_step(mesh, phi, kappa, velocity, dt, geom, rho_l, rho_g, mu,
                      sigma, extra_force=None, do_viscous: bool = True,
                      mu_gas: float = 1.8e-5,
                      projection_rtol: float = 1e-10, capillary: str = "gfm",
                      drag_face=None, free_top: bool = False, projection: str = "cpu",
                      # Kept for API compatibility only: curvature smoothing is
                      # applied once upstream in coupled_step (do NOT smooth here
                      # as well, or the capillary jump would be filtered twice).
                      kappa_smooth: int = 0, gravity_z: float = 0.0,
                      symmetry=None, p_recoil=None, capillary_theta: float = 0.5,
                      p_init=None, warp_graph_block: int = 10,
                      warp_refinement: int = 2, warp_precision: str = "fp64",
                      preconditioner: str = "jacobi", mg_precision: str = "fp32",
                      forces_backend: str = "cpu",
                      viscous_backend: str = "cpu",
                      viscous_rtol: float = 1e-7,
                      open_top_p: bool | None = None,
                      release_keyhole_damping: bool | None = None,
                      mu_liquid_field=None):
    """One free-surface momentum step; velocity is a tuple of MAC components.

    capillary="gfm"  the jump (sigma*kappa + p_recoil) goes into the pressure
                     equation (Fluent-style IBF); p_recoil=None disables it.
    capillary="csf"  the classic continuum surface force body term
    capillary_theta  Hysing semi-implicit capillary viscosity on interface cells
                     (0.0 = purely explicit capillary treatment).

    symmetry=(axis, side) marks a mirror plane for the viscous step: side=-1 is
    the LOW face of `axis`, side=+1 the HIGH face.  It must be set whenever the
    thermal grid was built with y_symmetry=True, otherwise the flow treats the
    mirror plane as a no-slip wall and kills the tangential surface velocity
    there (clean_solver: "symmetry plane is ymin", so it is (1, -1)).

    free_top=True makes the top of the box a stress-free surface for the
    tangential components (the normal velocity stays zero).  With free_top=False
    the gas layer's top becomes a no-slip wall; at nu_gas = 4.1e-7 m^2/s the
    800 us viscous diffusion length is 26 um against a 40 um gas layer, so that
    wall reaches the interface and damps it.
    """
    # Optional physics v4 toggles (CLI arg or env var; default OFF preserves exact v3 behavior)
    if open_top_p is None:
        open_top_p = os.environ.get("LPBF_OPEN_TOP_P", "0") == "1"
    if release_keyhole_damping is None:
        release_keyhole_damping = os.environ.get("LPBF_RELEASE_KEYHOLE_DAMPING", "0") == "1"
    _env_rg = os.environ.get("LPBF_RHO_GAS")
    if _env_rg:
        rho_g = float(_env_rg)

    # Navier-Stokes convective momentum advection BEFORE both fused GPU-MG and legacy paths
    if os.environ.get("LPBF_MOMENTUM_ADVECTION", "0").strip() == "1":
        from .momentum_advect_warp import advect_momentum_mac
        velocity = advect_momentum_mac(
            velocity, dt, float(geom["dx"]), float(geom["dy"]), float(geom["dz"]),
            use_warp=(str(forces_backend).lower() == "warp"),
            open_top=bool(open_top_p),
        )

    # Fast fused GPU-resident path (forcing -> viscous -> face_jump -> MG-PCG in VRAM)
    if (capillary == "gfm"
            and projection == "warp"
            and str(preconditioner).lower() == "mg"
            and (not do_viscous or str(viscous_backend).lower() == "warp")):
        from .gfm_warp import WARP_AVAILABLE as _GFM_WA, free_surface_step_warp_fused
        from .viscous_warp import WARP_AVAILABLE as _VW_WA
        if _GFM_WA and (not do_viscous or _VW_WA):
            return free_surface_step_warp_fused(
                mesh=mesh, phi=phi, kappa=kappa, velocity=velocity, dt=dt, geom=geom,
                rho_l=rho_l, rho_g=rho_g, mu=mu, sigma=sigma,
                extra_force=extra_force, do_viscous=do_viscous,
                mu_gas=mu_gas, projection_rtol=projection_rtol,
                drag_face=drag_face, free_top=free_top,
                gravity_z=gravity_z, symmetry=symmetry,
                p_recoil=p_recoil, capillary_theta=capillary_theta,
                p_init=p_init, warp_graph_block=warp_graph_block,
                mg_precision=mg_precision,
                forces_backend=forces_backend,
                viscous_rtol=viscous_rtol,
                open_top_p=bool(open_top_p),
                release_keyhole_damping=bool(release_keyhole_damping),
                mu_liquid_field=mu_liquid_field,
            )

    t_viscous_s = 0.0
    t_projection_s = 0.0
    rho_f = face_density(mesh, phi, rho_l, rho_g)
    u_star = pack_faces(mesh, velocity, geom)
    if gravity_z:
        # Gravity is an ACCELERATION, independent of density: just add g*dt to the
        # z-faces.  Flow-3D runs the LPBF case with gz = -9.81 and the free-surface
        # path had no gravity at all, so a Marangoni-driven depression had no
        # hydrostatic restoring force.
        from .viscous import component_lattice as _cl
        u_star[_cl(mesh, 2, geom).ravel()] += dt*gravity_z

    if capillary == "csf":
        force = csf_force(mesh, phi, kappa, sigma)
        if extra_force is not None:
            force = force + extra_force
        u_star = u_star + dt * force / rho_f
    elif extra_force is not None:
        u_star = u_star + dt * extra_force / rho_f

    if do_viscous:
        # The gas must carry its own density and viscosity.  Using the liquid
        # values everywhere makes the gas 100x too viscous in kinematic terms
        # (rho_gas = rho_liquid/100) and it drags the interface like syrup:
        # the free-surface Marangoni flow came out 117x too slow.
        shape = (geom["nx"], geom["ny"], geom["nz"])
        p3 = np.asarray(phi, dtype=float).reshape(shape)
        if mu_liquid_field is not None:
            mu_l3 = np.asarray(mu_liquid_field, dtype=float).reshape(shape)
            mu_cell = mu_l3 * p3 + mu_gas * (1.0 - p3)
        else:
            mu_cell = mu * p3 + mu_gas * (1.0 - p3)
        # Hysing (2006) semi-implicit capillary stabilisation: add an effective
        # viscosity only on interface transition cells. theta*dt*sigma*|grad phi|
        # has units [s][N/m][1/m] = [Pa s], matching dynamic viscosity.
        if sigma > 0.0 and capillary_theta > 0.0:
            if str(forces_backend).lower() == "warp":
                from .forces_warp import WARP_AVAILABLE as FW_AVAILABLE, hysing_mu_cap_warp
                if FW_AVAILABLE:
                    mu_cell = mu_cell + hysing_mu_cap_warp(mesh, p3, capillary_theta, dt, sigma)
                else:
                    gP = cell_gradient(mesh, p3.ravel())
                    grad_phi_mag = np.sqrt((gP * gP).sum(axis=1)).reshape(shape)
                    iface_mask = (p3 >= 0.05) & (grad_phi_mag > 1e-6)
                    mu_cell = mu_cell + np.where(iface_mask, capillary_theta * dt * sigma * grad_phi_mag, 0.0)
            else:
                gP = cell_gradient(mesh, p3.ravel())
                grad_phi_mag = np.sqrt((gP * gP).sum(axis=1)).reshape(shape)
                iface_mask = (p3 >= 0.05) & (grad_phi_mag > 1e-6)
                mu_cell = mu_cell + np.where(iface_mask, capillary_theta * dt * sigma * grad_phi_mag, 0.0)
        rho_cell = rho_l * p3 + rho_g * (1.0 - p3)
        comps = unpack_faces(mesh, u_star, geom)
        _tv = time.perf_counter()
        if str(viscous_backend).lower() == "warp":
            from .viscous_warp import WARP_AVAILABLE as VW_AVAILABLE, viscous_predict_warp
            if VW_AVAILABLE:
                pred, _ = viscous_predict_warp(mesh, comps, dt, rho_cell, mu_cell, rtol=float(viscous_rtol),
                                               drag_face=drag_face, free_top=free_top,
                                               symmetry=symmetry)
            else:
                pred, _ = viscous_predict(mesh, comps, dt, rho_cell, mu_cell, rtol=1e-12,
                                          drag_face=drag_face, free_top=free_top,
                                          symmetry=symmetry)
        else:
            pred, _ = viscous_predict(mesh, comps, dt, rho_cell, mu_cell, rtol=1e-12,
                                      drag_face=drag_face, free_top=free_top,
                                      symmetry=symmetry)
        t_viscous_s = time.perf_counter() - _tv
        u_star = pack_faces(mesh, pred, geom)

    _tp = time.perf_counter()
    t_face_jump_s = 0.0
    if capillary == "gfm":
        if projection == "warp":
            from .gfm_warp import face_jump_warp, gfm_project_warp
            _tfj = time.perf_counter()
            jump = face_jump_warp(mesh, phi, kappa, sigma, p_recoil=p_recoil)
            t_face_jump_s = time.perf_counter() - _tfj
            u_new, p, info = gfm_project_warp(mesh, u_star, dt, rho_f, jump,
                                              rtol=projection_rtol,
                                              drag_face=drag_face,
                                              p_init=p_init,
                                              graph_block=warp_graph_block,
                                              refinement=warp_refinement,
                                              precision=warp_precision,
                                              precond=preconditioner,
                                              mg_precision=mg_precision)
        else:
            jump = face_jump(mesh, phi, kappa, sigma, p_recoil=p_recoil)
            if projection == "gpu":
                from .gfm_gpu import gfm_project_gpu
                u_new, p, info = gfm_project_gpu(mesh, u_star, dt, rho_f, jump,
                                                 rtol=projection_rtol,
                                                 drag_face=drag_face)
            else:
                u_new, p, info = gfm_project(mesh, u_star, dt, rho_f, jump,
                                             rtol=projection_rtol,
                                             drag_face=drag_face)
    else:
        u_new, p, info = variable_density_project(mesh, u_star, dt, rho_f,
                                                  rtol=projection_rtol,
                                                  drag_face=drag_face)
    t_projection_s = time.perf_counter() - _tp
    info["t_viscous_s"] = t_viscous_s
    info["t_face_jump_s"] = t_face_jump_s
    info["t_projection_s"] = t_projection_s
    return unpack_faces(mesh, u_new, geom), p, info
