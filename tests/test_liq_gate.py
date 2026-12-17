"""Marangoni force: the liquid-fraction gate must switch the force off in mush."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.faces import build_uniform                       # noqa: E402
from lpbf_ops.step import FlowParameters, marangoni_csf_faces  # noqa: E402
from lpbf_ops.viscous import uniform_geometry                  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(54) + detail)
    return ok


def main():
    ok = True
    nx, ny, nz = 24, 4, 40
    h = 2e-6
    mesh = build_uniform(nx, ny, nz, h, h, h)
    geom = uniform_geometry(mesh)
    phi3 = np.zeros((nx, ny, nz)); phi3[:, :, :20] = 1.0
    T = np.broadcast_to((300.0 + 1e6*(np.arange(nx)+0.5)*h)[:, None, None], (nx, ny, nz)).copy()
    params = FlowParameters(rho=4400.0, mu=4.03e-3, dgamma_dT=-2.6e-4, sigma=1.52, mushy_C=0.0)
    fl = np.ones((nx, ny, nz))

    base = marangoni_csf_faces(mesh, T, phi3.ravel(), params, geom)
    gated = marangoni_csf_faces(mesh, T, phi3.ravel(), params, geom, liquid_fraction=fl)
    fb = np.concatenate([np.asarray(c).ravel() for c in base])
    fg = np.concatenate([np.asarray(c).ravel() for c in gated])
    ok &= report("a fully liquid surface is untouched by the gate",
                 np.abs(fb - fg).max() < 1e-9 * max(np.abs(fb).max(), 1e-30),
                 "max |df| = %.2e" % np.abs(fb - fg).max())

    fl_mush = np.full((nx, ny, nz), 0.5)     # all mushy
    fm = marangoni_csf_faces(mesh, T, phi3.ravel(), params, geom, liquid_fraction=fl_mush)
    fmv = np.concatenate([np.asarray(c).ravel() for c in fm])
    ok &= report("a mushy region gets exactly zero force",
                 np.abs(fmv).max() == 0.0, "max |f| = %.1e" % np.abs(fmv).max())

    fl_half = np.full((nx, ny, nz), 0.95)    # midway through the smoothstep
    fh = marangoni_csf_faces(mesh, T, phi3.ravel(), params, geom, liquid_fraction=fl_half)
    fhv = np.concatenate([np.asarray(c).ravel() for c in fh])
    ratio = np.abs(fhv).max()/max(np.abs(fb).max(), 1e-30)
    ok &= report("the smoothstep is half open at f_l = liq_lo + 0.05",
                 0.3 < ratio < 0.7, "|f| ratio = %.3f" % ratio)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
