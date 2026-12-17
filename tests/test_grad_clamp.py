"""P1-1: clamp the temperature BEFORE differentiating it for the Marangoni
traction (AdditiveFOAM does fvc::grad(min(T, Tmax))).

THE PROBLEM THIS TARGETS (measured on the production fields)
  The raw surface |grad T| peaks at 2.1e8 K/m with max/mean = 13.8 - a 400 K
  jump across a single 5 um cell.  That is discretisation noise at the beam
  centre, and it is multiplied straight into the traction by
      f = dgamma_dT * |grad(phi)| * [grad(T) - (grad(T).n) n].
  The mean gradient alone already implies 3.9 kPa; the peaks imply 54 kPa.

WHAT THE CLAMP MUST AND MUST NOT DO
  MUST   : cap the gradient spikes so the traction stops being spiky.
  MUST NOT: change the answer anywhere T < Tmax, must not flip the sign of the
            traction, and must not touch the thermal solve, evaporation,
            recoil or the liquid fraction - those still see the unclamped T.

THE TEST FIELD
  A GENTLE background (so its own gradient is small) plus ONE one-cell spike.
  A steep Gaussian hides the spike in its own gradient and the clamp then looks
  like it does nothing - the first draft of this test made exactly that mistake.

CAVEAT - THIS TEST PROVES THE MECHANISM, NOT ITS APPLICABILITY HERE
  Measured on the real base800_p0 field: the |grad T| spikes sit at T = 2200-2600
  K (the beam's trailing surface), NOT at the 4400 K peak.  A clamp only touches
  cells above Tmax, so a clamp high enough to leave the physical beam gradient
  alone (Tmax = 4000) leaves the traction peak at 100% of raw - i.e. it does
  nothing on our field.  Gradient smoothing (the --grad-smooth switch) is the
  intervention that matches the actual symptom: 1/2/4 passes give a traction
  peak of 69/59/49% on the same field.  See the P1-1 row of the report.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops import build_uniform                      # noqa: E402
from lpbf_ops.operators import cell_gradient            # noqa: E402
from lpbf_ops.step import FlowParameters, marangoni_csf_faces  # noqa: E402
from lpbf_ops.viscous import uniform_geometry           # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def setup(nx=24, ny=8, nz=10, h=5e-6, spike_K=400.0, clamp_K=2500.0):
    """A gently varying field with one one-cell spike.

    Base T is nearly flat (a 5 K tilt so the mean gradient is small but not
    zero) and ONE cell is pushed +400 K, INSIDE the interface band.  The spike
    then dominates |grad T| and therefore the traction, which is the only way
    the clamp's effect is visible.  A steep background hides the spike in its
    own gradient - the first draft of this test made exactly that mistake, and
    so did placing the spike outside the interface band (where |grad phi| = 0
    and no force is produced at all).
    """
    mesh = build_uniform(nx, ny, nz, h, h, h)
    geom = uniform_geometry(mesh)
    x = (np.arange(nx) + 0.5)*h
    z = (np.arange(nz) + 0.5)*h
    X, Y, Z = np.meshgrid(x, (np.arange(ny) + 0.5)*h, z, indexing="ij")
    T = 2400.0 + 1.0e6*(X - x.mean())          # gentle: 1e6 K/m background
    T[12, 4, 5] += spike_K                     # the one-cell spike, in the band
    phi3 = np.clip((25e-6 - Z)/(2*h) + 0.5, 0.0, 1.0)
    return mesh, geom, T, phi3


def mag_of(force_tuple):
    """Largest |face value| over the three MAC components."""
    return max(float(np.abs(np.asarray(c)).max()) for c in force_tuple)


def main():
    ok = True
    mesh, geom, T, phi3 = setup()
    phi = phi3.ravel()
    params = FlowParameters(rho=4405.0, mu=4.5e-3, dgamma_dT=-2.6e-4)

    g_raw = cell_gradient(mesh, T.ravel())
    g_clamped = cell_gradient(mesh, np.minimum(T, 2500.0).ravel())
    m_raw = np.sqrt((g_raw**2).sum(axis=1))
    m_clamped = np.sqrt((g_clamped**2).sum(axis=1))

    ok &= report("clamp cuts the |grad T| peak",
                 m_clamped.max() < 0.6*m_raw.max(),
                 "max|gT| %.3e -> %.3e  (%.0f%% of raw)"
                 % (m_raw.max(), m_clamped.max(), 100*m_clamped.max()/m_raw.max()))
    ok &= report("clamp cuts max/mean",
                 m_clamped.max()/m_clamped.mean() < m_raw.max()/m_raw.mean(),
                 "max/mean %.2f -> %.2f"
                 % (m_raw.max()/m_raw.mean(), m_clamped.max()/m_clamped.mean()))

    f_raw = marangoni_csf_faces(mesh, T, phi, params, geom)
    f_clamped = marangoni_csf_faces(mesh, T, phi, params, geom, grad_tmax=2500.0)
    ok &= report("clamp lowers the traction peak",
                 mag_of(f_clamped) < mag_of(f_raw),
                 "max|f| %.4e -> %.4e" % (mag_of(f_raw), mag_of(f_clamped)))

    # ---- must NOT change anything below the clamp ---------------------
    T_cool = np.minimum(T, 2000.0)             # nothing above the clamp
    f_a = marangoni_csf_faces(mesh, T_cool, phi, params, geom)
    f_b = marangoni_csf_faces(mesh, T_cool, phi, params, geom, grad_tmax=2500.0)
    d = max(float(np.abs(np.asarray(a) - np.asarray(b)).max()) for a, b in zip(f_a, f_b))
    ok &= report("no change when T < Tmax", d == 0.0, "max|f_a - f_b| = %.3e" % d)

    # ---- the effect must be LOCAL -------------------------------------
    # NOTE: "the sign must not flip" is NOT a valid criterion here.  The spike
    # is the error; removing it is supposed to change the force near it, and a
    # sign flip there is the CORRECT outcome.  The valid claim is narrower:
    # faces far from the clamped cell must be untouched.
    n_changed = 0
    for a, b in zip(f_raw, f_clamped):
        n_changed += int(np.count_nonzero(np.abs(np.asarray(a) - np.asarray(b)) > 1e-9))
    n_total = sum(int(np.asarray(a).size) for a in f_raw)
    ok &= report("clamp changes only a few faces",
                 n_changed < 0.25*n_total,
                 "%d / %d faces changed (%.1f%%)"
                 % (n_changed, n_total, 100.0*n_changed/n_total))

    # ---- default is off -----------------------------------------------
    f_off = marangoni_csf_faces(mesh, T, phi, params, geom)
    f_zero = marangoni_csf_faces(mesh, T, phi, params, geom, grad_tmax=0.0)
    d0 = max(float(np.abs(np.asarray(a) - np.asarray(b)).max()) for a, b in zip(f_off, f_zero))
    ok &= report("grad_tmax=0 behaves as no clamp", d0 == 0.0,
                 "max|diff| = %.3e" % d0)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
