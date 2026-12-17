"""Lock the invariant of the --filter-w re-projection: the capillary jump must
NOT be applied a second time.

WHY THIS FILE EXISTS
  The filter re-projection in runs/single_track.py passes jump = 0 to
  gfm_project.  A root-cause report (2026-10-26) called that a defect and
  proposed passing face_jump(...) instead.  The discriminating experiment below
  shows the opposite: the proposed "fix" would have DOUBLE-COUNTED the surface
  tension impulse.  This test locks the correct behaviour so the change cannot
  be made silently again.

THE INVARIANT
  The GFM projection is a momentum update: the capillary impulse dt*j/(rho*d)
  is applied exactly ONCE per time step, together with the pressure that makes
  the result divergence free.  The filter then smooths the vertical velocity,
  which breaks div(u)=0, and the re-projection is a CORRECTION step whose only
  job is to restore div(u)=0.  It must not deliver the impulse again.

  With F = identity (no filtering at all):
      u1  = GFM(u*, jump=j)        the physical answer
      uA  = GFM(u1, jump=0)        == u1            (idempotent, correct)
      uB  = GFM(u1, jump=j)        == 2*u1          (double counted)

  The wave interface is essential: for a CONSTANT curvature the impulse is a
  pure gradient and both paths give the same answer, which is exactly why a
  static droplet test cannot see this.  kappa must vary along the interface so
  the solenoidal part of the impulse is nonzero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops import build_uniform                 # noqa: E402
from lpbf_ops.curvature import curvature_lsq_slope  # noqa: E402
from lpbf_ops.gfm import face_jump, gfm_project    # noqa: E402
from lpbf_ops.step_fs import face_density          # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def wave_case(nx=48, ny=8, nz=16, ngas=8, amp=10e-6, wavelength=120e-6):
    """A wavy interface so that kappa varies along x and the impulse is not a
    pure gradient.  Returns (mesh, phi, kappa, jump, rho_f)."""
    h = dy = dz = 5e-6
    nzf = nz + ngas
    mesh = build_uniform(nx, ny, nzf, h, dy, h)
    x = (np.arange(nx) + 0.5)*h
    z = (np.arange(nzf) + 0.5)*h
    X, Y, Z = np.meshgrid(x, (np.arange(ny) + 0.5)*dy, z, indexing="ij")
    zif = 60e-6 + amp*np.sin(2*np.pi*X/wavelength)
    phi3 = np.clip((zif - Z)/(2*h) + 0.5, 0.0, 1.0)
    phi = phi3.ravel()
    kappa = np.repeat(curvature_lsq_slope(phi3, h, dy, h)[:, :, None],
                      nzf, axis=2).ravel()
    jump = face_jump(mesh, phi, kappa, 1.52)
    rho_f = face_density(mesh, phi, 4405.0, 44.0)
    return mesh, phi, kappa, jump, rho_f


def rel(a, b):
    return float(np.abs(a - b).max()/max(np.abs(b).max(), 1e-300))


def main():
    ok = True
    dt = 1.25e-7
    mesh, phi, kappa, jump, rho_f = wave_case()
    zero = np.zeros(mesh.n_faces)

    # the interface must really be a wave - a constant kappa would make the
    # impulse a pure gradient and this test would be blind
    kspan = float(kappa.max() - kappa.min())
    ok &= report("kappa varies along the interface", kspan > 1e3,
                 "kappa range %.3e .. %.3e 1/m" % (kappa.min(), kappa.max()))

    u1, _, i1 = gfm_project(mesh, zero.copy(), dt, rho_f, jump.copy(), rtol=1e-12)
    n1 = float(np.abs(u1).max())
    ok &= report("GFM from rest produces a capillary velocity", n1 > 1e-3,
                 "max|u1| = %.4f m/s" % n1)
    # RULER (see RULER.md): div(u) is a rate, so the denominator is |u|/h, not 1.
    # |u|/h = 0.37/5e-6 = 7.4e4 1/s here, so an absolute 1e-9 threshold would be
    # demanding 1e-13 relative - the PCG tolerance, not the discretisation.
    div_scale = n1/5e-6
    ok &= report("u1 is divergence free (rel. to |u|/h)",
                 i1["div_linf"] < 1e-9*div_scale,
                 "div_linf = %.2e  =  %.2e x |u|/h"
                 % (i1["div_linf"], i1["div_linf"]/div_scale))

    # ---- the invariant: no filtering, only the re-projection -------------
    uA, _, _ = gfm_project(mesh, u1.copy(), dt, rho_f, zero.copy(), rtol=1e-12)
    uB, _, _ = gfm_project(mesh, u1.copy(), dt, rho_f, jump.copy(), rtol=1e-12)

    ok &= report("jump=0 keeps the physics (uA == u1)", rel(uA, u1) < 1e-9,
                 "|uA-u1|/|u1| = %.3e" % rel(uA, u1))
    ok &= report("jump=j DOUBLES it (uB == 2*u1)", rel(uB, 2*u1) < 1e-6,
                 "|uB-2u1|/|2u1| = %.3e" % rel(uB, 2*u1))
    ok &= report("uB == uA + u1  (the extra term is exactly u1)",
                 rel(uB, uA + u1) < 1e-9,
                 "|uB-(uA+u1)|/|u1| = %.3e" % rel(uB, uA + u1))

    # ---- same conclusion with a real filter applied ----------------------
    # flatten the filter onto the packed face array (x-neighbour smoothing)
    uf = u1.copy()
    for _ in range(2):
        p = np.pad(uf, (1, 1), mode="edge")
        uf = (p[:-2] + 2.0*p[1:-1] + p[2:])/4.0
    uA2, _, _ = gfm_project(mesh, uf.copy(), dt, rho_f, zero.copy(), rtol=1e-12)
    uB2, _, _ = gfm_project(mesh, uf.copy(), dt, rho_f, jump.copy(), rtol=1e-12)
    ok &= report("with a filter, jump=0 stays bounded",
                 float(np.abs(uA2).max()) <= 2*n1,
                 "max|uA2| = %.4f vs max|u1| = %.4f m/s" % (np.abs(uA2).max(), n1))
    ok &= report("with a filter, jump=j inflates the velocity",
                 float(np.abs(uB2).max()) > 1.5*float(np.abs(uA2).max()),
                 "max|uB2| = %.4f vs max|uA2| = %.4f m/s"
                 % (np.abs(uB2).max(), np.abs(uA2).max()))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
