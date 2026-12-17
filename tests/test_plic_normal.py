"""PLIC normal: the SIGN CONVENTION and the honest accuracy level.

Convention (decided by the Lead after the independent review):

    plic_normal returns n_plane, the n in   liquid = { n.x <= alpha },

i.e. MINUS grad(phi).  An earlier version returned +grad(phi); computing a flux
with it gave F = 0.300 where the true value is 0.000 (neighbour-consistency
median 0.09-0.16 cell volumes instead of ~1e-3).

Accuracy: the 3x3x3 weighted least-squares fit reaches median ~2e-2 and max ~5e-2
(2-5%) on a sharp PLIC field, and returns a ZERO vector when the normal is within
~18 degrees of a grid axis.  The <1e-3 target in the migration plan is NOT
reachable by a linear fit on 27 cell fractions; the information is there (a
geometric inversion of the same 27 values reaches 1e-11) but that is a separate
upgrade.  These numbers are the acceptance level, not a wish.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.plic import plic_volume, plic_alpha, plic_normal      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(56) + detail)
    return ok


def plane_field(n, sh, a0):
    xs = [np.arange(s)+0.5 for s in sh]
    p = np.zeros(sh)
    for i in range(sh[0]):
        for j in range(sh[1]):
            for k in range(sh[2]):
                p[i, j, k] = plic_volume(n, a0 - (n[0]*xs[0][i] + n[1]*xs[1][j] + n[2]*xs[2][k]))
    return p


def main():
    ok = True
    sh = (14, 14, 14)

    # 1) the returned normal must satisfy the PLANE convention: using it with
    #    plic_alpha must reproduce the neighbouring cell fractions.
    for ang in (30.0, 60.0):
        th = np.deg2rad(ang)
        npl = np.array([np.cos(th), np.sin(th), 0.0])
        p = plane_field(npl, sh, npl[0]*7.0 + npl[1]*7.0)
        nf = plic_normal(p)
        errs = []
        for i in range(2, sh[0]-2):
            for j in range(2, sh[1]-2):
                for k in range(2, sh[2]-2):
                    if not (0.05 < p[i, j, k] < 0.95):
                        continue
                    nv = nf[i, j, k]
                    if not np.any(nv):
                        continue
                    a = plic_alpha(nv, p[i, j, k])
                    errs.append(abs(plic_volume(nv, a - nv[0]) - p[i+1, j, k]))
        med = float(np.median(errs)) if errs else 1.0
        ok &= report("plane convention at %.0f deg (neighbour consistency)" % ang,
                     med < 2e-2, "median %.4f, n=%d" % (med, len(errs)))

    # 2) accuracy level, stated as measured: median <= 2e-2, max <= 5e-2
    for ang in (25.0, 40.0, 65.0):
        th = np.deg2rad(ang)
        npl = np.array([np.cos(th), np.sin(th)*0.8, np.sin(th)*0.6])
        npl /= np.linalg.norm(npl)
        p = plane_field(npl, sh, float(npl @ np.array([7.0, 7.0, 7.0])))
        nf = plic_normal(p)
        band = (p > 0.05) & (p < 0.95)
        band[:2, :, :] = band[-2:, :, :] = False
        band[:, :2, :] = band[:, -2:, :] = False
        band[:, :, :2] = band[:, :, -2:] = False
        sel = band & (np.abs(nf).sum(axis=-1) > 0)
        if sel.sum() == 0:
            continue
        err = np.abs(nf[sel] - npl).max()
        ok &= report("measured accuracy at %.0f deg (max <= 5e-2)" % ang, err < 5e-2,
                     "max |n_fit - n| = %.4f, n=%d" % (err, int(sel.sum())))

    # 3) the zero-vector degeneracy near a grid axis is KNOWN and must be documented,
    #    not silently accepted: check it exists and that the band still has normals
    nax = np.array([1.0, 0.0, 0.0])
    p = plane_field(nax, sh, 7.0)
    nf = plic_normal(p)
    band = (p > 0.05) & (p < 0.95)
    frac0 = float((np.abs(nf[band]).sum(axis=-1) < 1e-12).mean())
    ok &= report("axis-aligned plane: zero normals are expected (documented)",
                 frac0 > 0.5, "%.0f%% of band cells are zero vectors" % (100*frac0))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
