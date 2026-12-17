"""Height-field Marangoni shear: u_s, wall shear, pressure gradient, zero flux."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.height import channel_marangoni      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(50) + detail)
    return ok


def main():
    ok = True
    mu, h, tau = 4.03e-3, 40e-6, 3900.0
    ana_us = tau * h / (4.0 * mu)
    u, G, dz = channel_marangoni(160, h, tau, mu)
    us = u[-1]
    ok &= report("u_s within 10% of tau*h/(4 mu)", abs(us - ana_us)/ana_us < 0.10,
                 "%.4f vs %.4f = %.3f%%" % (us, ana_us, 100*abs(us-ana_us)/ana_us))
    ratio = us / (tau*h/mu)
    ok &= report("u_s/(tau h/mu) = 0.25 (closed pool)", abs(ratio - 0.25) < 0.005,
                 "%.4f" % ratio)
    wall = mu*(u[1]-u[0])/dz
    ok &= report("wall shear = -tau/2 within 2%", abs(wall + tau/2)/(tau/2) < 0.02,
                 "%.1f vs %.1f Pa" % (wall, -tau/2))
    ok &= report("dp/dx = 3 tau/(2h) within 2%", abs(G - 3*tau/(2*h))/(3*tau/(2*h)) < 0.02,
                 "%.4e vs %.4e Pa/m" % (G, 3*tau/(2*h)))
    flux = 0.5*dz*u[0] + dz*u[1:-1].sum() + 0.5*dz*u[-1]
    ok &= report("zero net flux", abs(flux) < 1e-14, "%.2e m^2/s" % flux)
    z = np.arange(len(u))*dz
    exact = (3*tau/(4*mu*h))*z**2 - (tau/(2*mu))*z
    prof = np.abs(u-exact).max()/ana_us
    ok &= report("full profile within 2%", prof < 0.02, "%.3f%%" % (100*prof))
    errs = []
    for nz in (40, 80, 160):
        uu, _, _ = channel_marangoni(nz, h, tau, mu)
        errs.append(abs(uu[-1]-ana_us)/ana_us)
    first = errs[0] > errs[1] > errs[2]
    ok &= report("converges monotonically with nz", first,
                 " -> ".join("%.3f%%" % (100*e) for e in errs))
    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
