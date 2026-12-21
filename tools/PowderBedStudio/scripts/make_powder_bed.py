# -*- coding: utf-8 -*-
"""Make a particle-resolved powder bed with a CUSTOM size distribution and box.

Everything is specified in MICRONS on the command line.  Two ways to describe
the size distribution:

  A) three percentiles (recommended -- this is what a laser-diffraction / sieve
     report gives you):
         --d10 54.29 --d50 88.45 --d90 138.90 --dmin 53 --dmax 150
  B) the old median + spread form (kept for reproducing old beds):
         --d50 30 --sigma-log 0.28 --dmin 12 --dmax 56

Examples
--------
  # the historical 30 um bed, bit-for-bit
  python scripts/make_powder_bed.py --preset 30um

  # 53-150 um Al powder, D10/D50/D90 as measured, layer auto-sized
  python scripts/make_powder_bed.py \
      --d10 54.29 --d50 88.45 --d90 138.90 --dmin 53 --dmax 150 \
      --xmin -600 --xmax 1400 --ymax 800 --layer auto \
      --name powder_particles_d50_88um.h

  # same but force the realised bed to match the requested percentiles
  python scripts/make_powder_bed.py --d10 54.29 --d50 88.45 --d90 138.90 \
      --dmin 53 --dmax 150 --retarget 4

  # write the table AND patch the UDF include / LAYER_H / POWDER_POROSITY /
  # POWDER_D50 in one go (a .bak copy is kept)
  python scripts/make_powder_bed.py --d10 54.29 --d50 88.45 --d90 138.90 \
      --dmin 53 --dmax 150 --apply-udf
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import powder_bed as pb  # noqa: E402

UM = pb.UM

PRESETS = {
    # the bed the current Fluent case was built on
    "30um": dict(d50=30.0, sigma_log=0.28, dmin=12.0, dmax=56.0, layer=50.0,
                 name="powder_particles_30um.h"),
}


# --------------------------------------------------------------------- args
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Generate a particle-resolved powder bed (.h + .csv + .json)",
        epilog=__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS), help="load a stored configuration")

    g = p.add_argument_group("size distribution")
    g.add_argument("--d10", type=float, help="D10 diameter [um] (volume-weighted)")
    g.add_argument("--d50", type=float, help="D50 diameter [um]")
    g.add_argument("--d90", type=float, help="D90 diameter [um]")
    g.add_argument("--sigma-log", type=float, default=0.28,
                   help="log-normal sigma, only used when D10/D90 are not given")
    g.add_argument("--sieve", choices=("nominal", "hard"), default="nominal",
                   help="how to treat dmin/dmax: nominal = a production label, the "
                        "percentiles stay exact and a few %% of the volume sits "
                        "outside (what real sieved powder does); hard = pin the "
                        "support at dmin/dmax and force a knee there")
    g.add_argument("--dmin", type=float, help="sieve lower cut, diameter [um]")
    g.add_argument("--dmax", type=float, help="sieve upper cut, diameter [um]")
    g.add_argument("--psd", metavar="\"d,w; d,w; ...\"",
                   help="paste a measured PSD directly: pairs of diameter,weight "
                        "(volume %%, mass %% or counts).  Overrides D10/D50/D90.")
    g.add_argument("--psd-file", metavar="PATH",
                   help="same, read from a two-column text/CSV file")
    g.add_argument("--family", choices=("quantile", "lognormal", "rosin-rammler"),
                   default=None,
                   help="distribution law; default quantile (honours the sieve range "
                        "AND D10/D50/D90 exactly)")
    g.add_argument("--weighting", choices=("volume", "number"), default="volume",
                   help="how to read D10/D50/D90: volume (laser diffraction, default) "
                        "or number")
    g.add_argument("--retarget", type=int, default=0, metavar="N",
                   help="re-run the packing up to N times to make the REALISED bed "
                        "match the requested percentiles")

    g = p.add_argument_group("bed box [um]")
    g.add_argument("--xmin", type=float, default=-600.0)
    g.add_argument("--xmax", type=float, default=1400.0)
    g.add_argument("--ymax", type=float, default=800.0,
                   help="half width; y=0 is the mirror plane")
    g.add_argument("--layer", default=None,
                   help="layer thickness [um] or 'auto' (default: >=1.25 D90, "
                        ">=1.15 Dmax)")
    g.add_argument("--bin", type=float, default=30.0,
                   help="UDF lookup-bin size [um]; smaller = finer bed-top table")
    g.add_argument("--cell", type=float, default=4.0,
                   help="CFD cell size [um], used only for the resolution report")
    g.add_argument("--domain-top", type=float, default=200.0,
                   help="z of the case's top boundary [um], for the freeboard check")

    g = p.add_argument_group("packing")
    g.add_argument("--solid-fraction", type=float, default=0.50)
    g.add_argument("--overlap", type=float, default=0.06,
                   help="allowed interpenetration fraction (recoater compaction)")
    g.add_argument("--attempts", type=int, default=40)
    g.add_argument("--packing", choices=("ballistic", "dem"), default="ballistic",
                   help="ballistic = fast drop-and-stop (solids 0.46-0.52); "
                        "dem = soft-sphere contact mechanics with gravity + "
                        "vibration (solids 0.55-0.62, 20-100x slower)")
    g.add_argument("--dem-mu", type=float, default=0.20, help="grain friction")
    g.add_argument("--dem-pour", type=float, default=1.5,
                   help="how many times the filling amount to pour before the "
                        "blade cuts the bed back (1.5 gives solids ~0.59)")
    g.add_argument("--dem-vib", type=float, default=6.0,
                   help="vibration intensity Gamma = A*omega^2/g (0 turns it off)")
    g.add_argument("--dem-vib-f", type=float, default=1800.0, help="vibration [Hz]")
    g.add_argument("--dem-vib-ms", type=float, default=4.0, help="vibration [ms]")
    g.add_argument("--dem-fc", type=float, default=15000.0,
                   help="contact frequency [Hz]; sets stiffness and timestep")
    g.add_argument("--dem-g", type=float, default=40.0,
                   help="gravity scaling (time saver; density is insensitive)")
    g.add_argument("--compact", type=int, default=0, metavar="PASSES",
                   help="gravity + lateral-slip compaction passes after the drop "
                        "(0 = off).  Measured: raises the coordination number, but "
                        "does NOT densify a jammed bed -- see the report")
    g.add_argument("--compact-slips", type=int, default=8)
    g.add_argument("--compact-global", type=int, default=0,
                   help="extra random re-seats per grain per pass (slow)")
    g.add_argument("--order", choices=("desc", "random"), default="desc",
                   help="placement order: desc (big first, denser bed, favours the "                        "large end) or random (looser, favours the small end)")
    g.add_argument("--trim-max", type=float, default=0.5)
    g.add_argument("--pool-factor", type=float, default=3.0)
    g.add_argument("--max-fill", type=float, default=0.72)
    g.add_argument("--max-pool", type=int, default=400000)
    g.add_argument("--seed", type=int, default=20261026)

    g = p.add_argument_group("output")
    g.add_argument("--name", help="header file name")
    g.add_argument("--outdir", default=str(pb.DEFAULT_OUTDIR))
    g.add_argument("--apply-udf", nargs="?", const="auto", default=None,
                   metavar="PATH",
                   help="patch #include / LAYER_H / POWDER_POROSITY / POWDER_D50 in the "
                        "UDF (default path: udf_src/Al_ring_native_30um.c)")
    g.add_argument("--html", dest="html", action="store_true", default=True,
                   help="also write <stem>_report.html (default: on)")
    g.add_argument("--no-html", dest="html", action="store_false",
                   help="skip the HTML report")
    g.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def parse_psd(text=None, path=None):
    """Two columns of (diameter, weight) from a pasted string or a file."""
    rows = []
    raw = ""
    if path:
        raw += Path(path).read_text(encoding="utf-8-sig", errors="replace")
    if text:
        raw += "\n" + text.replace(";", "\n")
    for line in raw.splitlines():
        line = line.strip().strip("[]()")
        if not line or line[0] in "#%/" or line[0].isalpha():
            continue
        parts = [t for t in line.replace(",", " ").replace("\t", " ").split() if t]
        if len(parts) < 2:
            continue
        try:
            d, w = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        rows.append((d, w))
    if len(rows) < 2:
        raise SystemExit("PSD table needs at least two numeric rows of "
                         "'diameter weight' (got %d)" % len(rows))
    rows.sort()
    return [r[0] for r in rows], [r[1] for r in rows]


def resolve(args):
    """Apply presets and validate; returns a plain namespace for the library."""
    if args.preset:
        pre = PRESETS[args.preset]
        for k, v in pre.items():
            if k in ("name",):
                args.name = args.name or v
            elif getattr(args, k, None) is None:
                setattr(args, k, v)

    if args.psd or args.psd_file:
        ds, ws = parse_psd(args.psd, args.psd_file)
        args._psd = (ds, ws)
        args.legacy = False
        args.family = "table"
        args.d10, args.d50, args.d90 = pb.table_percentiles(ds, ws)
        if args.dmin is None:
            args.dmin = float(min(ds))
        if args.dmax is None:
            args.dmax = float(max(ds))
        args.d10 = max(args.d10, args.dmin)
        args.d90 = min(args.d90, args.dmax)

    elif args.d10 is not None or args.d90 is not None:
        if args.d10 is None or args.d90 is None:
            raise SystemExit("--d10 and --d90 must be given together")
        if args.d50 is None:
            raise SystemExit("--d50 is required together with --d10/--d90")
        if not (args.d10 < args.d50 < args.d90):
            raise SystemExit("need D10 < D50 < D90 (got %.2f / %.2f / %.2f)"
                             % (args.d10, args.d50, args.d90))
        args.legacy = False
    else:
        if args.d50 is None:
            raise SystemExit("give either --d10/--d50/--d90 or --d50 (+ --sigma-log)")
        args.legacy = True
        args.d10 = args.d50 * math.exp(pb.ZQ[0.10] * args.sigma_log)
        args.d90 = args.d50 * math.exp(pb.ZQ[0.90] * args.sigma_log)

    if args.family is None:
        args.family = "lognormal" if args.legacy else "quantile"

    lo = args.dmin
    hi = args.dmax
    if args.sieve == "hard":
        if lo is not None and args.d10 < lo:
            raise SystemExit("hard sieve: D10 (%.2f) is below dmin (%.2f)"
                             % (args.d10, lo))
        if hi is not None and args.d90 > hi:
            raise SystemExit("hard sieve: D90 (%.2f) is above dmax (%.2f)"
                             % (args.d90, hi))

    # layer
    if args.layer is None:
        args.layer = "auto"
    if str(args.layer).lower() == "auto":
        cand = 1.25 * args.d90
        if args.dmax:
            cand = max(cand, 1.15 * args.dmax)
        args.layer = 5.0 * math.ceil(cand / 5.0)
        args.layer_auto = True
    else:
        args.layer = float(args.layer)
        args.layer_auto = False

    # radii in the packing core are radii, the CLI speaks diameters
    args.rmin = 0.5 * (args.dmin if args.dmin else args.d10 * 0.5)
    args.rmax = 0.5 * (args.dmax if args.dmax else args.d90 * 1.5)
    if args.rmin <= 0:
        raise SystemExit("dmin must be > 0")

    if not args.name:
        tag = "d50_%dum" % round(args.d50)
        args.name = "powder_particles_%s.h" % tag
    return args


# ------------------------------------------------------------------- report
def print_report(args, dist, res, meta, sph, settle):
    d = 2.0 * sph[:, 3]
    tgt = (args.d10, args.d50, args.d90)
    real_v, real_n = meta["realised_volume"], meta["realised_number"]
    ref = real_v if args.weighting == "volume" else real_n
    xspan, yspan = args.xmax - args.xmin, args.ymax
    nx, ny, nz = meta["bins"]
    ncell = (xspan / args.cell) * (yspan / args.cell) * (args.layer / args.cell)
    bed_top = float((sph[:, 2] + sph[:, 3]).max())

    L = []
    A = L.append
    A("=" * 74)
    A(" powder bed  |  N = %d  |  seed %d" % (len(sph), args.seed))
    A("=" * 74)

    A("[box]  um, half domain (mirror plane y = 0)")
    A("   x        %8.1f .. %8.1f   length %8.1f" % (args.xmin, args.xmax, xspan))
    A("   y        %8.1f .. %8.1f   width  %8.1f" % (0.0, args.ymax, yspan))
    A("   z        %8.1f .. %8.1f   layer  %8.1f%s"
      % (0.0, args.layer, args.layer, "  (auto)" if args.layer_auto else ""))
    A("   lookup bins %g um  ->  %d x %d x %d = %d"
      % (args.bin, nx, ny, nz, nx * ny * nz))
    A("   at %g um cells     ->  %.0f x %.0f x %.0f = %.2e cells"
      % (args.cell, xspan / args.cell, yspan / args.cell, args.layer / args.cell, ncell))
    A("   bed top (grain apex) %.1f um  |  freeboard to z=%g : %.1f um"
      % (bed_top, args.domain_top, args.domain_top - bed_top))

    A("")
    A("[distribution]  targets read as %s-weighted" % meta["weighting"])
    A("   target    D10 %8.2f   D50 %8.2f   D90 %8.2f  um" % tgt)
    A("   sieve     %s .. %s um   (%s)"
      % ("-" if args.dmin is None else "%.1f" % args.dmin,
         "-" if args.dmax is None else "%.1f" % args.dmax,
         "hard cut" if args.sieve == "hard" else "nominal label"))
    if dist is None:
        A("   model     log-normal  d50 %.1f um  sigma_log %.2f  (legacy form)"
          % (args.d50, args.sigma_log))
    else:
        A("   model     %s" % dist.describe())
        A("   fit err   %+6.2f %%   %+6.2f %%   %+6.2f %%" % tuple(100.0 * e for e in res))
        mq = [dist.quantile(q) for q in (0.10, 0.50, 0.90)]
        A("   in window %8.1f %8.1f %8.1f   (%s-weighted%s)"
          % (*mq, args.weighting,
             ", retargeted x%d -- %s" % (args.retarget, "numerical compensation")
             if args.retarget else ", after the sieve cut"))
    if meta.get("pool"):
        p = meta["pool"]
        A("   pool      %d grains drawn, number median %.1f um, %.1f .. %.1f um"
          % (p["n_pool"], p["d50"], p["dmin"], p["dmax"]))
        if "outside_frac" in p:
            A("   outside   %.1f %% of the VOLUME is outside the nominal sieve "
              "(%.1f %% below, %.1f %% above)"
              % (100 * p["outside_frac"], 100 * p["below_frac"],
                 100 * p["above_frac"]))

    A("")
    A("[realised bed]")
    A("   %-14s %8s %8s %8s %9s" % ("", "D10", "D50", "D90", "dev@D50"))
    for tag, vals in (("volume-wtd", real_v), ("number-wtd", real_n)):
        dev = 100 * (vals[1] / tgt[1] - 1) if args.weighting[0] == tag[0] else None
        A("   %-14s %8.1f %8.1f %8.1f %9s"
          % (tag, *vals, "-" if dev is None else "%+7.1f%%" % dev))
    A("   %-14s %8.1f %8.1f %8.1f" % ("actual min/max", d.min(), np.median(d), d.max()))
    A("   solid fraction  %.4f  (sum %.4f, lens -%.1f%%)   porosity %.4f"
      % (meta["solid_fraction"], meta["solid_fraction_sum"],
         100 * meta["overlap_lens_frac"], 1.0 - meta["solid_fraction"]))
    A("   compaction sink mean %.2f  p95 %.2f  max %.2f um   (%d/%d grains moved)"
      % (meta["settle"]["mean"], meta["settle"]["p95"], meta["settle"]["max"],
         int((settle > 0.05).sum()), len(settle)))
    A("   placement  tries %d   blade-rejected %d   overlap-rejected %d   "
      "poking above layer %d/%d (layer/D50 = %.1f)"
      % (meta["tries"], meta["rej_high"], meta["rej_ovl"], meta["trimmed"],
         len(sph), args.layer / max(1e-9, float(np.median(d)))))
    A("   resolution cell/dmax %.3f   cell/D50 %.3f"
      % (args.cell / d.max(), args.cell / np.median(d)))

    d32 = float((d ** 3).sum() / (d ** 2).sum())
    beta, delta = pb.optics(1.0 - meta["solid_fraction"], float(np.median(d)))
    _, delta32 = pb.optics(1.0 - meta["solid_fraction"], d32)
    A("")
    A("[optics, Gusarov]  beta = %.0f 1/m" % beta)
    A("   delta = 2 gD/(3(1-g)):  %.2f um with the number median %.1f um"
      % (delta * 1e6, np.median(d)))
    A("                             %.2f um with the Sauter mean D32 = %.1f um"
      % (delta32 * 1e6, d32))

    # ---- warnings
    W = []
    if meta["solid_fraction"] < 0.85 * args.solid_fraction:
        W.append("packing only reached solid fraction %.3f against a %.3f target -- "
                 "the layer is too thin for this size distribution"
                 % (meta["solid_fraction"], args.solid_fraction))
    if bed_top > args.domain_top:
        W.append("bed top %.1f um exceeds the case top boundary %.1f um -- the case "
                 "mesh must be made taller" % (bed_top, args.domain_top))
    elif args.domain_top - bed_top < 0.3 * args.layer:
        W.append("only %.1f um of gas above the bed (bed top %.1f, domain %.1f) -- "
                 "thin freeboard, consider raising the domain top"
                 % (args.domain_top - bed_top, bed_top, args.domain_top))
    if len(sph) < 60:
        W.append("only %d grains -- the size distribution of the bed is poorly "
                 "sampled" % len(sph))
    if args.cell / float(d.min()) > 0.35:
        W.append("cell %g um resolves the smallest grain (%.1f um) with only %.1f "
                 "cells across" % (args.cell, d.min(), d.min() / args.cell))
    dev = 100 * (ref[1] / tgt[1] - 1)
    if abs(dev) > 3.0 and not args.retarget:
        if args.packing == "dem":
            W.append("realised D50 is %+.1f%% off the target: the blade sweeps away "
                     "grains that ride on the surface, and those are the coarse "
                     "ones (Brazil-nut effect).  Add --retarget 1 to compensate "
                     "-- one extra DEM pass, ~%.0f s"
                     % (dev, 0.05 * len(sph)))
        else:
            W.append("realised D50 is %+.1f%% off the target: a big-first packing in a "
                     "%.1f-grain-layer bed biases the large end.  Either --retarget 4 "
                     "(numeric compensation) or --order random (biases the small end)"
                     % (dev, args.layer / max(1e-9, float(np.median(d)))))
    if dist is not None and args.family != "quantile":
        mq = np.array([dist.quantile(q) for q in (0.10, 0.50, 0.90)])
        d3 = 100 * (mq / np.array(tgt) - 1)
        if np.max(np.abs(d3)) > 3.0:
            W.append("%s fitted to these percentiles lands at %.1f/%.1f/%.1f um "
                     "inside the sieve window (%+.1f%%/%+.1f%%/%+.1f%%); "
                     "--family quantile hits all three exactly"
                     % (args.family, mq[0], mq[1], mq[2], d3[0], d3[1], d3[2]))
    if W:
        A("")
        A("[warnings]")
        for w in W:
            A("   ! " + w)

    A("")
    A("[UDF macros to keep in sync]")
    A('   #include "%s"' % args.name)
    A("   #define LAYER_H          (%.1fe-6)" % args.layer)
    A("   #define POWDER_POROSITY  %.4f" % (1.0 - meta["solid_fraction"]))
    A("   #define POWDER_D50       %.1fe-6" % np.median(d))
    if d32 > 1.15 * np.median(d):
        A("   # 宽分布建议把 POWDER_D50 换成 D32 = %.1fe-6（Gusarov delta 从 %.1f 变 %.1f um）"
          % (d32, delta * 1e6, delta32 * 1e6))
    A("=" * 74)
    return "\n".join(L), W, bed_top, beta, delta


# ------------------------------------------------------------------- udf patch
def apply_udf(path: Path, name, layer, porosity, d50_m):
    txt = path.read_text(encoding="utf-8")
    subs = [
        (r'#include\s+"powder_particles[^"]*\.h"', '#include "%s"' % name),
        (r"#define\s+LAYER_H\s+\([^)]*\)", "#define LAYER_H        (%.1fe-6)" % layer),
        (r"#define\s+POWDER_POROSITY\s+[\d.]+", "#define POWDER_POROSITY %.4f" % porosity),
        (r"#define\s+POWDER_D50\s+[\d.eE+-]+", "#define POWDER_D50      %.1fe-6" % d50_m),
    ]
    out, changes = txt, []
    for pat, rep in subs:
        new, n = re.subn(pat, rep, out, count=1)
        if n:
            changes.append((pat, rep))
            out = new
    if not changes:
        raise SystemExit("nothing matched in %s -- patch it by hand" % path)
    bak = path.with_suffix(path.suffix + ".bak_" + time.strftime("%Y%m%d_%H%M%S"))
    shutil.copy2(path, bak)
    path.write_text(out, encoding="utf-8")
    return bak, changes


# ------------------------------------------------------------------- main
def main(argv=None):
    args = resolve(parse_args(argv))

    dist = None
    res = np.zeros(3)
    if not args.legacy:
        fam = args.family or "quantile"
        if fam == "lognormal":
            dist, res = pb.fit_lognormal(args.d10, args.d50, args.d90,
                                         args.dmin, args.dmax, args.weighting)
        elif fam == "table":
            dist = pb.make_from_table(*args._psd, weighting=args.weighting,
                                      lo=args.dmin, hi=args.dmax)
            res = np.array([np.log(dist.quantile(q)) - np.log(t)
                            for q, t in zip(pb.QUANT, (args.d10, args.d50, args.d90))])
        elif fam == "rosin-rammler":
            dist, res = pb.fit_rosin(args.d10, args.d50, args.d90,
                                     args.dmin, args.dmax, args.weighting)
        else:
            dist = pb.make_quantile(args.d10, args.d50, args.d90,
                                    args.dmin, args.dmax, args.weighting,
                                    hard=(args.sieve == "hard"))
            res = np.zeros(3)

    best = None
    sph = settle = meta = None
    rounds = args.retarget + 1
    for it in range(rounds):
        sph, settle, meta = pb.build(args, dist)
        if dist is None:
            break
        ref = meta["realised_volume"] if args.weighting == "volume" else meta["realised_number"]
        tgt = (args.d10, args.d50, args.d90)
        err = np.log(np.array(tgt) / np.array(ref))
        score = float(np.max(np.abs(err)))
        if best is None or score < best[0]:
            best = (score, _clone(dist))
        if score < 0.01 or it == rounds - 1:
            break
        spread = math.log(ref[2] / ref[0])
        k = 1.0 + (err[2] - err[0]) / spread if spread > 1e-9 else 1.0
        # damped: the packing response is discrete and slightly over-shoots a
        # full-step correction (measured: -14 %, +7.5 %, -5 %, +5 % at gain 1.0)
        dist = _nudge(dist, 0.55 * err[1], 1.0 + 0.55 * (k - 1.0))
        if not args.quiet:
            print("  retarget %d: D50 %+5.1f%%  spread x%.3f  -> next"
                  % (it + 1, 100 * err[1], k))

    if best is not None and dist is not None:
        if not _same(dist, best[1]):
            dist = best[1]
            sph, settle, meta = pb.build(args, dist)

    meta["dist_desc"] = dist.describe() if dist else \
        "log-normal d50=%.1f um sigma_log=%.2f" % (args.d50, args.sigma_log)
    meta["target_str"] = "%.1f/%.1f/%.1f" % (args.d10, args.d50, args.d90)
    meta["weighting"] = args.weighting if dist else "number"
    meta["target"] = list((args.d10, args.d50, args.d90))

    report, warns, bed_top, beta, delta = print_report(args, dist, res, meta, sph, settle)
    if not args.quiet:
        print(report)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hdr = outdir / args.name
    pb.write_header(hdr, sph, args, meta)
    d = 2.0 * sph[:, 3]
    ident = np.arange(1, len(sph) + 1)
    ztop = sph[:, 2] + sph[:, 3]
    cols = [sph, settle, ident, d, 4.0 / 3.0 * np.pi * sph[:, 3] ** 3, ztop,
            (ztop > args.layer).astype(int)]
    csv = outdir / (hdr.stem + ".csv")
    np.savetxt(csv, np.column_stack(cols), delimiter=",",
               header="x_um,y_um,z_um,r_um,settle_um,id,d_um,volume_um3,"
                      "z_top_um,above_layer",
               comments="",
               fmt=["%.6f"] * 5 + ["%d"] + ["%.6f"] * 3 + ["%d"])

    d32 = float((d ** 3).sum() / (d ** 2).sum())

    # ---- powder summary: one row per quantity, opens straight into Excel
    srows = [("N_grains", len(sph), "-", "placed in the bed"),
             ("box_xmin", args.xmin, "um", ""),
             ("box_xmax", args.xmax, "um", ""),
             ("box_ymax", args.ymax, "um", "half domain, y=0 is the mirror plane"),
             ("layer", args.layer, "um", "auto" if args.layer_auto else "given"),
             ("bed_top", bed_top, "um", "grain apex"),
             ("solid_fraction", meta["solid_fraction"], "-", "union volume / box"),
             ("porosity", 1.0 - meta["solid_fraction"], "-", ""),
             ("sieve_mode", args.sieve if dist else "n/a", "-",
              "nominal label / hard cut / n/a for the legacy preset"),
             ("D10_target", args.d10, "um",
              "%s-weighted" % (args.weighting if dist else "number")),
             ("D50_target", args.d50, "um", ""),
             ("D90_target", args.d90, "um", ""),
             ("D10_pool", dist.quantile(0.10) if dist else
              args.d50 * math.exp(-1.2816 * args.sigma_log), "um",
              "the pool actually drawn; retargeted so the placed BED hits the target" if dist else "log-normal from d50+sigma_log"),
             ("D50_pool", dist.quantile(0.50) if dist else args.d50, "um", ""),
             ("D90_pool", dist.quantile(0.90) if dist else
              args.d50 * math.exp(1.2816 * args.sigma_log), "um", ""),
             ("D10_bed_volume", meta["realised_volume"][0], "um", "of the placed grains"),
             ("D50_bed_volume", meta["realised_volume"][1], "um", ""),
             ("D90_bed_volume", meta["realised_volume"][2], "um", ""),
             ("D10_bed_number", meta["realised_number"][0], "um", ""),
             ("D50_bed_number", meta["realised_number"][1], "um", ""),
             ("D90_bed_number", meta["realised_number"][2], "um", ""),
             ("D_min", float(d.min()), "um", ""),
             ("D_max", float(d.max()), "um", ""),
             ("D32_sauter", d32, "um", "sum d^3 / sum d^2"),
             ("delta_opt_D50", delta * 1e6, "um", "Gusarov 2 g D / (3(1-g))"),
             ("delta_opt_D32", pb.optics(1.0 - meta["solid_fraction"], d32)[1] * 1e6,
              "um", "same with the Sauter mean"),
             ("beta", beta, "1/m", ""),
             ("settle_mean", meta["settle"]["mean"], "um", "compaction sink"),
             ("settle_p95", meta["settle"]["p95"], "um", ""),
             ("outside_nominal_volume", meta.get("pool", {}).get("outside_frac", 0.0),
              "-", "fraction of the pool VOLUME outside dmin..dmax"),
             ("retarget_rounds", args.retarget, "-", "0 = none"),
             ("packing", meta.get("packing", "ballistic"), "-",
              "ballistic drop-and-stop / dem soft-sphere")]
    dem = meta.get("dem") or {}
    if dem:
        srows += [("dem_poured", dem.get("n_pour", 0), "-",
                   "grains poured (2.2x the filling amount)"),
                  ("dem_removed", dem.get("removed", 0), "-",
                   "grains the blade swept away"),
                  ("dem_mu", dem.get("mu", 0.0), "-", "grain friction"),
                  ("dem_vib_gamma", dem.get("vib_gamma", 0.0), "-",
                   "A*omega^2/g"),
                  ("dem_vib_freq", dem.get("vib_freq", 0.0), "Hz", ""),
                  ("dem_vib_amp", dem.get("vib_amp_um", 0.0), "um", ""),
                  ("dem_dt", dem.get("dt_s", 0.0), "s", "timestep"),
                  ("dem_steps", dem.get("steps", 0), "-", ""),
                  ("dem_time", dem.get("t_ms", 0.0), "ms", "simulated"),
                  ("dem_f_contact", dem.get("f_contact", 0.0), "Hz", ""),
                  ("dem_g_scale", dem.get("g_scale", 0.0), "-",
                   "gravity multiplier (time saver)"),
                  ("coordination", meta.get("coordination", 0.0), "-",
                   "mean touching neighbours")]
    if dist is not None:
        srows.append(("distribution", dist.describe(), "-", ""))
    summ = outdir / (hdr.stem + "_summary.csv")
    with summ.open("w", encoding="utf-8-sig", newline="") as fh:
        fh.write("item,value,unit,note\n")
        for k, v, u, n in srows:
            if isinstance(v, float):
                v = ("%.4f" % v).rstrip("0").rstrip(".") if abs(v) < 1e5 else "%.4e" % v
            fh.write("%s,%s,%s,%s\n" % (k, v, u, n.replace(",", ";")))

    # ---- size distribution table: 20 log bins, number + volume
    lo_b, hi_b = float(d.min()), float(d.max())
    edges = np.geomspace(max(lo_b, 1e-3), hi_b * 1.0001, 21)
    idx = np.clip(np.digitize(d, edges) - 1, 0, 19)
    cnt = np.bincount(idx, minlength=20).astype(float)
    vol = np.bincount(idx, weights=d ** 3, minlength=20)
    psd = outdir / (hdr.stem + "_psd.csv")
    with psd.open("w", encoding="utf-8-sig", newline="") as fh:
        fh.write("bin_lo_um,bin_hi_um,count,number_pct,volume_pct,"
                 "cum_number_pct,cum_volume_pct\n")
        cn = cv = 0.0
        for i in range(20):
            cn += 100 * cnt[i] / max(cnt.sum(), 1)
            cv += 100 * vol[i] / max(vol.sum(), 1e-30)
            fh.write("%.2f,%.2f,%d,%.3f,%.3f,%.3f,%.3f\n"
                     % (edges[i], edges[i + 1], cnt[i],
                        100 * cnt[i] / max(cnt.sum(), 1),
                        100 * vol[i] / max(vol.sum(), 1e-30), cn, cv))

    js = outdir / (hdr.stem + "_meta.json")
    js.write_text(json.dumps(
        {k: (list(v) if isinstance(v, tuple) else v) for k, v in meta.items()}
        | dict(d50_um=float(np.median(d)), layer_um=args.layer,
               box=dict(xmin=args.xmin, xmax=args.xmax, ymin=0.0, ymax=args.ymax,
                        zmin=0.0, zmax=args.layer),
               bed_top_um=bed_top, porosity=1.0 - meta["solid_fraction"],
               optics=dict(beta_per_m=beta, delta_um=delta * 1e6),
               dist=meta["dist_desc"], target=meta["target"],
               args={k: v for k, v in vars(args).items()}),
        indent=2), encoding="utf-8")

    rep = None
    if args.html:
        try:
            import powder_report
            rep = powder_report.build(csv)
        except Exception as exc:                   # noqa: BLE001
            print("report  : FAILED  %s: %s" % (type(exc).__name__, exc))

    print("written : %s  (%d KB)" % (hdr, hdr.stat().st_size // 1024))
    print("csv     : %s   (per grain: x,y,z,r,settle,id,d,volume,z_top,above_layer)" % csv.name)
    print("summary : %s" % summ.name)
    print("psd     : %s   (20 bins, number + volume %%)" % psd.name)
    print("meta    : %s" % js.name)
    if rep:
        print("report  : %s  (%d KB, 打开看粒径分布 / 3D 床层 / 剖面)" % (rep.name, rep.stat().st_size // 1024))

    if args.apply_udf:
        p = Path(args.apply_udf)
        if str(args.apply_udf) == "auto":
            p = pb.DEFAULT_OUTDIR / "Al_ring_native_30um.c"
        bak, changes = apply_udf(p, args.name, args.layer,
                                 1.0 - meta["solid_fraction"],
                                 float(np.median(2 * sph[:, 3])))
        print("patched : %s   (backup %s)" % (p.name, bak.name))
        for pat, rep in changes:
            print("          " + rep)
        print("next    : rebuild the UDF (dsh_run/build_v16.py)")
    return 0


def _clone(dist):
    """Shallow rebuild (PchipInterpolator holds a module ref, deepcopy fails)."""
    if dist is None:
        return None
    if isinstance(dist, pb.QuantileDist):
        return pb.QuantileDist(list(dist.anchors), dist.weighting)
    if isinstance(dist, pb.Lognormal):
        return pb.Lognormal(dist.mu, dist.sigma, dist.lo, dist.hi, dist.weighting)
    return pb.RosinRammler(dist.n, dist.x, dist.lo, dist.hi, dist.weighting)


def _nudge(dist, dln, k):
    """Rescale one step: median x exp(dln), log-spread x k.  Returns a NEW dist."""
    if isinstance(dist, pb.Lognormal):
        return pb.Lognormal(dist.mu + dln, min(max(dist.sigma * k, 1e-3), 3.0),
                            dist.lo, dist.hi, dist.weighting)
    if isinstance(dist, pb.RosinRammler):
        return pb.RosinRammler(min(max(dist.n * k, 0.05), 200.0),
                               dist.x * math.exp(dln), dist.lo, dist.hi, dist.weighting)
    # QuantileDist: move the interior anchors, keep the sieve ends pinned
    qs = [a[0] for a in dist.anchors]
    dm = [a[1] for a in dist.anchors]
    d50 = dm[len(dm) // 2]
    new = list(dm)
    for i in range(1, len(dm) - 1):
        v = d50 * math.exp(dln) * (dm[i] / d50) ** k
        lo_b = new[i - 1] * 1.002
        hi_b = dm[i + 1] / 1.002
        new[i] = min(max(v, lo_b), hi_b)
    return pb.QuantileDist(list(zip(qs, new)), dist.weighting)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, pb.QuantileDist):
        return np.allclose([x[1] for x in a.anchors], [x[1] for x in b.anchors],
                           rtol=1e-9, atol=0)
    if isinstance(a, pb.Lognormal):
        return abs(a.mu - b.mu) < 1e-9 and abs(a.sigma - b.sigma) < 1e-9
    return abs(a.n - b.n) < 1e-9 and abs(a.x - b.x) < 1e-9


if __name__ == "__main__":
    sys.exit(main())
