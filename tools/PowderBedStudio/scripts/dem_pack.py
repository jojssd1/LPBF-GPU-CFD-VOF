# -*- coding: utf-8 -*-
"""Soft-sphere DEM packing for the powder bed.

Why this exists
---------------
The ballistic packer in `powder_bed.drop_bed()` walks every grain down until it
first touches a neighbour and stops there.  That is a *deposition* model: each
grain is arrested by the first contact it meets, so the bed is held up by
arches and bridges and comes out at a solid fraction of 0.46-0.47.  That is
looser than any real powder layer (0.50-0.62) and, because the Gusarov optical
penetration depth goes as  delta = 2*gamma*D / (3*(1-gamma)), it inflates the
absorption depth by ~40 %.

A real recoater does something the ballistic model cannot express: it lets the
grains jostle, roll and slide past each other until the contact network jams.
That needs contact MECHANICS, not a rest-height rule, so this module integrates
a soft-sphere DEM:

    m dv/dt = sum_contacts ( -k*delta*n - gamma*v_n*n + mu*|F_n|*t_hat )
              + m*g + walls

with

  * linear spring-dashpot normal contact, stiffness tied to the effective mass
    so every grain has the same contact frequency (a uniform timestep, and the
    same relative overlap, for a 16 um and an 86 um grain);
  * regularised Coulomb friction (history-free: the tangential force is capped
    at mu*F_n and saturates over a velocity v_eps).  Storing a tangential spring
    would be more faithful but costs a per-contact state array, and for packing
    density the regularised form gives the same jamming behaviour;
  * rigid walls at x_min, x_max, y = 0, y = y_max and the substrate z = 0;
  * gravity, optionally scaled by `g_scale`.  This is standard DEM practice:
    the final packing fraction is a function of friction and geometry, not of g,
    while the settling time goes as 1/sqrt(g).  20x gravity makes a 180 um drop
    take 1.3 ms instead of 6 ms of physical time, i.e. 4.5x fewer steps.

Protocol
--------
1. Random sequential adsorption (RSA) into a box taller than the target layer,
   at a solid fraction of ~0.30 -- loose, but with no initial overlap, so the
   first step does not explode.
2. Settle under gravity + (optional) sinusoidal floor vibration until the
   kinetic energy has decayed and the bed height has stopped moving.
3. Trim: grains that end up entirely above the recoater plane z = layer are
   removed (the blade would have swept them away).

The solid fraction is then MEASURED, not imposed.  `--solid-fraction` becomes a
prediction for how many grains to pour, not a target the packer is forced to
hit.
"""

from __future__ import annotations

import math

import numpy as np

from _npmath import close_pairs

G_ACC = 9.81

# --------------------------------------------------------------------------
# defaults (all overridable from the CLI)
# --------------------------------------------------------------------------
DEF = dict(
    rho=2700.0,       # solid density of the grain [kg/m3]
    mu=0.30,          # grain-grain friction coefficient
    mu_wall=0.25,     # grain-wall friction
    restitution=0.20, # coefficient of restitution -> dashpot damping
    f_contact=25000.0,# contact frequency [Hz]; sets k and, with it, dt
    g_scale=20.0,     # gravity scaling (see the module docstring)
    phi_seed=0.30,    # solid fraction of the RSA start
    vib_amp=0.0,      # floor vibration amplitude [um], 0 = off
    vib_freq=1000.0,  # floor vibration frequency [Hz]
    vib_time=0.0,     # how long to vibrate [ms]
    max_settle=8.0,   # max settling time [ms] after the vibration stops
    v_stop=2.0e-4,    # early exit when every grain moves slower than this [m/s]
    v_eps=1e-3,       # regularisation velocity for Coulomb friction [m/s]
)


def _damping(restitution):
    """Dashpot ratio from the coefficient of restitution."""
    e = min(max(restitution, 1e-3), 0.999)
    le = math.log(e)
    return -le / math.sqrt(math.pi ** 2 + le ** 2)


# --------------------------------------------------------------------------
# 1. initial configuration: random sequential adsorption
# --------------------------------------------------------------------------
def rsa(radii, box, phi_hint=0.30, gap=1.02, tries=400, rng=None):
    """Loose, overlap-free random placement filling a box of height H.

    `box` is (xmin, xmax, ymin, ymax, H).  Returns (pos, ok) where `ok` marks the
    grains that were placed; partial success is normal when H is too small for
    the requested number of grains.
    """
    rng = rng or np.random.default_rng(0)
    xmin, xmax, ymin, ymax, H = box
    n = len(radii)
    rmax = float(radii.max())
    cell = 2.0 * rmax * gap
    nx = max(1, int(math.ceil((xmax - xmin) / cell)))
    ny = max(1, int(math.ceil((ymax - ymin) / cell)))
    nz = max(1, int(math.ceil(H / cell)))
    grid = {}
    pos = np.zeros((n, 3))
    ok = np.zeros(n, dtype=bool)

    for k in range(n):
        r = radii[k]
        for _ in range(tries):
            x = rng.uniform(xmin + r, xmax - r)
            y = rng.uniform(ymin + r, ymax - r)
            z = rng.uniform(r, H - r)
            ix = min(nx - 1, int((x - xmin) / cell))
            iy = min(ny - 1, int((y - ymin) / cell))
            iz = min(nz - 1, int(z / cell))
            clash = False
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        for j in grid.get((ix + dx, iy + dy, iz + dz), ()):
                            q = pos[j]
                            rr = (radii[j] + r) * gap
                            if ((x - q[0]) ** 2 + (y - q[1]) ** 2
                                    + (z - q[2]) ** 2) < rr * rr:
                                clash = True
                                break
                        if clash:
                            break
                    if clash:
                        break
                if clash:
                    break
            if clash:
                continue
            pos[k] = (x, y, z)
            ok[k] = True
            grid.setdefault((ix, iy, iz), []).append(k)
            break
    return pos, ok


# --------------------------------------------------------------------------
# 2. the solver
# --------------------------------------------------------------------------
def _wall_forces(pos, vel, rad, mass, box, cfg, vf=0.0, zf=0.0):
    """Contacts with the five rigid walls.  Returns (F, energy_sink).

    The wall stiffness is scaled by the INDIVIDUAL grain mass (k = omega^2 m),
    so every grain rebounds off a wall with the same contact frequency.  Using
    one global k instead makes the large grains 100x softer than the small ones
    and they sink 10 um into the floor before bouncing back.
    """
    xmin, xmax, ymin, ymax, _H = box
    omega = cfg["omega"]
    F = np.zeros_like(pos)

    def plane(sel, depth, normal, vn, sign):
        if not np.any(sel):
            return
        idx = np.nonzero(sel)[0]
        kk = omega ** 2 * mass[idx]
        gg = 2.0 * cfg["zeta"] * omega * mass[idx]
        f = np.maximum(kk * depth[idx] - gg * vn[idx], 0.0)
        F[idx, normal] += sign * f
        # tangential friction at the wall
        t = [a for a in (0, 1, 2) if a != normal]
        vt = vel[idx][:, t]
        vm = np.linalg.norm(vt, axis=1)
        s = np.tanh(vm / cfg["v_eps"])
        mag = cfg["mu_wall"] * f * s
        for a, col in enumerate(t):
            F[idx, col] -= mag * vt[:, a] / np.maximum(vm, 1e-30)

    # floor (moving): contact when z - r < zf, the wall pushes +z
    dep = zf + rad - pos[:, 2]
    plane(dep > 0.0, dep, 2, vel[:, 2] - vf, +1.0)
    # the left/bottom walls push inward, the right/top walls push back
    dep = (xmin + rad) - pos[:, 0]
    plane(dep > 0.0, dep, 0, vel[:, 0], +1.0)
    dep = pos[:, 0] - (xmax - rad)
    plane(dep > 0.0, dep, 0, -vel[:, 0], -1.0)
    dep = (ymin + rad) - pos[:, 1]
    plane(dep > 0.0, dep, 1, vel[:, 1], +1.0)
    dep = pos[:, 1] - (ymax - rad)
    plane(dep > 0.0, dep, 1, -vel[:, 1], -1.0)
    return F


def settle(radii, pos, box, cfg, t_total, dt, t_start=0.0, vib=None,
           log_every=0, v_stop=None, t_min=0.0):
    """Integrate the DEM until t_total has elapsed (or the bed has stopped).

    Returns (pos, vel, history, cfg).  `history` carries one row per sampled step
    so the caller can show that the kinetic energy really decayed.

    `v_stop` / `t_min` add an early exit: once every grain moves slower than
    `v_stop` and at least `t_min` has elapsed, the bed is at rest and integrating
    further only costs time.
    """
    n = len(radii)
    rho = cfg["rho"]
    mass = rho * (4.0 / 3.0) * np.pi * radii ** 3
    # Mass-scaled stiffness: k_ij = omega^2 * m_eff_ij.  Every contact then has
    # the SAME contact frequency, so one timestep is right for a 16 um grain and
    # an 86 um grain alike, and the relative overlap is the same everywhere.
    omega = 2.0 * math.pi * cfg["f_contact"]
    cfg = dict(cfg)
    cfg["omega"] = omega

    vel = np.zeros_like(pos)
    g = G_ACC * cfg["g_scale"]
    dt = min(dt, 0.05 / omega)
    steps = int(math.ceil(t_total / dt))
    cut = 2.0 * radii.max() + 0.25 * radii.max()
    rebuild = 25

    hist = []
    pairs = None
    t = t_start
    for s in range(steps):
        if s % rebuild == 0 or pairs is None:
            pairs = close_pairs(pos, cut)

        # ---- floor motion
        if vib is not None:
            A, w = vib
            zf = A * math.sin(w * t)
            vf = A * w * math.cos(w * t)
        else:
            zf = vf = 0.0

        i, j, _ = pairs
        F = np.zeros_like(pos)
        if i.size:
            dx = pos[j] - pos[i]
            d = np.sqrt(np.einsum("ij,ij->i", dx, dx))
            delta = radii[i] + radii[j] - d
            m = delta > 0.0
            if np.any(m):
                di, dj, dd, de = i[m], j[m], d[m], delta[m]
                nrm = dx[m] / dd[:, None]
                vrel = vel[dj] - vel[di]
                vn = np.einsum("ij,ij->i", vrel, nrm)
                meff = mass[di] * mass[dj] / (mass[di] + mass[dj])
                kk = omega ** 2 * meff
                gg = 2.0 * cfg["zeta"] * omega * meff
                fn = np.maximum(kk * de - gg * vn, 0.0)
                vt = vrel - vn[:, None] * nrm
                vm = np.linalg.norm(vt, axis=1)
                s_ = np.tanh(vm / cfg["v_eps"])
                ft = (cfg["mu"] * fn * s_ / np.maximum(vm, 1e-30))[:, None] * vt
                f_on_i = -fn[:, None] * nrm + ft
                for a in range(3):
                    F[:, a] = (np.bincount(di, weights=f_on_i[:, a], minlength=n)
                               - np.bincount(dj, weights=f_on_i[:, a], minlength=n))

        F += _wall_forces(pos, vel, radii, mass, box, cfg, vf=vf, zf=zf)
        F[:, 2] -= mass * g

        vel += dt * F / mass[:, None]
        pos += dt * vel
        t += dt

        if log_every and (s % log_every == 0):
            ke = float(np.sum(0.5 * mass * np.einsum("ij,ij->i", vel, vel)))
            hist.append((t * 1e3, ke,
                         float(np.percentile(pos[:, 2] + radii, 99)), 0))
        if v_stop is not None and t >= t_min and (s % 250 == 0):
            if float(np.abs(vel).max()) < v_stop:
                break
    return pos, vel, hist, cfg


# --------------------------------------------------------------------------
# 3. driver
# --------------------------------------------------------------------------
def dem_bed(radii, box, layer, cfg=None, dt=None, rng=None, verbose=False):
    """Full protocol: RSA -> settle -> vibrate -> settle -> trim at the layer.

    `radii` [um], `box` = (xmin, xmax, ymin, ymax, H) [um], `layer` [um].
    Returns (sph, info) with sph = columns x, y, z, r [um].
    """
    cfg = dict(DEF, **(cfg or {}))
    cfg["zeta"] = _damping(cfg["restitution"])
    cfg["rho"] = cfg.get("rho", 2700.0)          # kg/m3

    radii = np.asarray(radii, dtype=float)
    # work internally in SI so the DEM coefficients are physical
    R = radii * 1e-6
    B = tuple(v * 1e-6 for v in box)
    H = B[4]

    pos, ok = rsa(R, B, cfg["phi_seed"], rng=rng)
    cfg["rsa_failed"] = int((~ok).sum())
    if not ok.all():
        pos, R = pos[ok], R[ok]

    omega = 2.0 * math.pi * cfg["f_contact"]
    if dt is None:
        dt = 0.05 / omega

    # --- phase 1: free fall + settling
    t_free = math.sqrt(2.0 * max(H - layer * 1e-6, 1e-6) / (G_ACC * cfg["g_scale"]))
    t_settle = min(max(2.5 * t_free, 2.0e-3), cfg["max_settle"] * 1e-3)

    vib = None
    if cfg["vib_amp"] > 0.0:
        vib = (cfg["vib_amp"] * 1e-6, 2.0 * math.pi * cfg["vib_freq"])

    pos, vel, h1, cf = settle(R, pos, B, cfg, t_settle, dt,
                              log_every=max(1, int(0.10e-3 / dt)),
                              v_stop=cfg["v_stop"], t_min=1.4 * t_free)
    t = t_settle

    if vib is not None and cfg["vib_time"] > 0.0:
        pos, vel, h2, cf = settle(R, pos, B, cf, cfg["vib_time"] * 1e-3, dt,
                                  t_start=t, vib=vib,
                                  log_every=max(1, int(0.05e-3 / dt)))
        t += cfg["vib_time"] * 1e-3
        pos, vel, h3, cf = settle(R, pos, B, cf, t_settle * 0.6, dt, t_start=t)
        h1 = h1 + h2 + h3

    # --- trim: the blade pushes away every grain whose CENTRE is above its
    # plane.  Grains that survive with their apex above the plane are sheared
    # flat -- `particle_indicator()` returns 0 above LAYER_H, and the volume
    # accounting below subtracts exactly that cap.
    ztop = pos[:, 2] + R
    keep = pos[:, 2] < layer * 1e-6
    pos, R = pos[keep], R[keep]

    sph = np.column_stack([pos * 1e6, R * 1e6])
    sph = sph[np.argsort(sph[:, 0], kind="stable")]

    info = dict(
        dt_s=dt, steps=int(round(t / dt)), t_ms=t * 1e3,
        removed=int((~keep).sum()), kept=int(keep.sum()),
        rsa_failed=int(cfg.get("rsa_failed", 0)),
        top_um=float((sph[:, 2] + sph[:, 3]).max()),
        hist=h1, cfg=cfg,
    )
    return sph, info


def solid_fraction(sph, box, layer):
    """Solid fraction of the layer, with the recoater cut applied.

    A grain that pokes above the blade plane contributes only its spherical cap
    below the plane -- exactly what `particle_indicator()` returns in the UDF,
    which is zero above LAYER_H.  Counting the full sphere instead inflates phi
    by 5-10 % in a bed that is only two grains thick.
    """
    A = (box[1] - box[0]) * (box[3] - box[2])
    r = sph[:, 3]
    v_full = 4.0 / 3.0 * np.pi * r ** 3
    over = sph[:, 2] + r - layer
    cap = np.where(over > 0.0, over, 0.0)
    v_cap = np.where(cap > 0.0,
                     np.pi * cap ** 2 * (3.0 * r - cap) / 3.0, 0.0)
    v_inside = float((v_full - v_cap).sum())
    return v_inside / (A * layer), float(np.percentile(sph[:, 2] + r, 99))


def pour_count(radii, box, layer, phi=0.58):
    """How many grains of this size mix fill the layer at `phi`."""
    A = (box[1] - box[0]) * (box[3] - box[2])
    vbar = float(np.mean(4.0 / 3.0 * np.pi * radii ** 3))
    return int(round(phi * A * layer / vbar))


def pack(args, radius_pool):
    """Drop-in replacement for `powder_bed.drop_bed()`.

    Same return tuple, so `powder_bed.build()` does not need to know which
    packer produced the bed:

        (sph, vol_metal, vol_box, tries, rej_high, rej_ovl, trimmed)

    The bed is poured from `pour_factor` times the number of grains that would
    fill the layer at `phi_target`, settled, then cut at the recoater plane.
    `solid_fraction` therefore comes out of the mechanics; the CLI value
    `--solid-fraction` only sets how much is poured.
    """
    from types import SimpleNamespace

    box = (args.xmin, args.xmax, 0.0, args.ymax)
    layer = float(args.layer)
    radii = np.asarray(radius_pool, dtype=float)

    cfg = dict(mu=getattr(args, "dem_mu", 0.20),
               f_contact=getattr(args, "dem_fc", 15000.0),
               g_scale=getattr(args, "dem_g", 40.0),
               phi_seed=getattr(args, "dem_seed_phi", 0.30),
               vib_freq=getattr(args, "dem_vib_f", 1800.0),
               vib_gamma=getattr(args, "dem_vib", 6.0),
               mu_wall=getattr(args, "dem_mu_wall", 0.20))

    # pour enough to over-fill the layer, then let the blade cut it back
    n_need = pour_count(radii, box, layer, 0.58)
    n_pour = int(min(len(radii), max(64, n_need * getattr(args, "dem_pour", 1.5))))
    radii = radii[:n_pour]

    # the RSA box has to be tall enough for a loose start
    H = layer * 3.2
    vib_amp = cfg["vib_gamma"] * G_ACC * cfg["g_scale"] / (2 * math.pi * cfg["vib_freq"]) ** 2 * 1e6

    sph, info = dem_bed(radii, box + (H,), layer,
                        cfg=dict(cfg, vib_amp=vib_amp,
                                 vib_time=getattr(args, "dem_vib_ms", 4.0)),
                        rng=np.random.default_rng(args.seed + 31))

    r = sph[:, 3]
    v_full = 4.0 / 3.0 * np.pi * r ** 3
    over = np.clip(sph[:, 2] + r - layer, 0.0, None)
    v_cap = np.where(over > 0.0, np.pi * over ** 2 * (3.0 * r - over) / 3.0, 0.0)
    vol_metal = float((v_full - v_cap).sum())
    vol_box = (args.xmax - args.xmin) * args.ymax * layer

    pack_info = dict(n_pour=n_pour, n_need=n_need, dt_s=info["dt_s"],
                     steps=info["steps"], t_ms=info["t_ms"],
                     vib_amp_um=float(vib_amp), vib_gamma=cfg["vib_gamma"],
                     vib_freq=cfg["vib_freq"], mu=cfg["mu"],
                     g_scale=cfg["g_scale"], f_contact=cfg["f_contact"],
                     removed=info["removed"], kept=info["kept"],
                     rsa_failed=info["rsa_failed"])
    args._dem_info = pack_info
    last_info.clear()
    last_info.update(pack_info)

    return (sph, vol_metal, vol_box, 0, 0, 0, info["removed"])


last_info = {}

