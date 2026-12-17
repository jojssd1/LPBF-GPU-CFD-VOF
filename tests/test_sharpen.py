"""P-L1: conservative interface sharpening - and its measured limit.

The operator is exactly conservative (the flux divergence telescopes to zero at
both ends of every axis).  What it CANNOT do is repair a five-cell band: one pass
at c = 0.2 narrows it by only 12%, because anti-diffusion moves volume inside the
band while the band is already too wide.  The honest conclusion is that a post-hoc
sharpening is the wrong tool; the interface has to stay sharp DURING advection
(THINC/WLIC, or PLIC geometric reconstruction).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.vof import sharpen_vof      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def band_width(p):
    lo = (p > 0.02) & (p < 0.98)
    cols = ((p[:, :, :-1]-0.5)*(p[:, :, 1:]-0.5) < 0).sum()
    return lo.sum()/max(int(cols), 1)


def main():
    ok = True
    nx, ny, nz = 48, 12, 24
    h = 2e-6
    z = (np.arange(nz)+0.5)*h
    # Z must be three dimensional: broadcasting z[None,None,:] against a
    # (nx,1,1) surface gave a (nx,1,nz) field, i.e. a degenerate y axis.
    Z = np.broadcast_to(z[None, None, :], (nx, ny, nz))
    surf = 24e-6 + 1e-6*np.sin(2*np.pi*np.arange(nx)/nx)[:, None, None]
    phi = 1.0/(1.0 + np.exp((Z - surf)/h))          # a one-cell tanh band

    w0 = band_width(phi)
    s0 = float(phi.sum())
    p2 = sharpen_vof(phi, h, h, h, c=0.10)
    w1 = band_width(p2)
    s1 = float(p2.sum())

    ok &= report("volume is conserved exactly", abs(s1-s0) <= 1e-12*abs(s0),
                 "dsum/sum = %.2e" % (abs(s1-s0)/s0))
    ok &= report("an already-sharp band is not destroyed", abs(w1-w0)/w0 < 0.3,
                 "width %.2f -> %.2f cells" % (w0, w1))

    # a wide (diffuse) band is the case that matters
    phi_w = 1.0/(1.0 + np.exp((Z - surf)/(3.0*h)))
    ww0 = band_width(phi_w)
    sw0 = float(phi_w.sum())
    pw = sharpen_vof(phi_w, h, h, h, c=0.20, passes=3)
    ww1 = band_width(pw)
    ok &= report("a diffuse band narrows", ww1 < ww0,
                 "%.2f -> %.2f cells" % (ww0, ww1))
    ok &= report("still exactly conservative", abs(float(pw.sum())-sw0) <= 1e-12*sw0,
                 "dsum/sum = %.2e" % (abs(float(pw.sum())-sw0)/sw0))

    # measured limitation, stated as a number rather than a hope
    narrow = (ww0 - ww1)/ww0
    ok &= report("three passes close < 40% of the excess width (a limit, not a win)",
                 narrow < 0.40, "closed %.1f%% of the band" % (100*narrow))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
