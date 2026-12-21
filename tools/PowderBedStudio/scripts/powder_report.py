# -*- coding: utf-8 -*-
"""One-file HTML report for a generated powder bed.

Inputs are the three CSVs that make_powder_bed.py already writes:
    <stem>.csv          per grain: x,y,z,r,...
    <stem>_psd.csv      20 bins, number % and volume %
    <stem>_summary.csv  the key numbers (long table)

Output: <stem>_report.html -- self contained, no CDN, light theme, opens offline.

Sections
    1  headline numbers
    2  size distribution: volume histogram + cumulative volume/number curves
    3  3-D bed view: canvas, drag to rotate, wheel to zoom, colour by diameter
    4  bed-top height map (x-y), i.e. what the recoater actually left behind
    5  the full summary table

Usage
    python scripts/powder_report.py --csv .../powder_particles_d50_88um.csv
    # or simply:  make_powder_bed.py ... (HTML is written automatically)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1f2430;--ink2:#4a5262;--ink3:#7b8494;
      --line:#e4e8ee;--accent:#2f6fb3;--warm:#c8791f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:15px/1.65 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:26px 20px 64px}
h1{font-size:21px;margin:0 0 2px;font-weight:650}
.sub{color:var(--ink3);font-size:13px;margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
      padding:16px 18px;margin:14px 0}
h2{font-size:14.5px;margin:0 0 12px;font-weight:640;color:var(--ink2);
   letter-spacing:.02em}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:10px}
.kpi div{background:#fafbfd;border:1px solid var(--line);border-radius:9px;padding:9px 11px}
.kpi b{display:block;font-size:19px;font-weight:650;letter-spacing:-.01em}
.kpi span{font-size:11.5px;color:var(--ink3)}
.kpi i{font-style:normal;font-size:11px;color:var(--ink3)}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:5px 9px;border-bottom:1px solid #eef1f5;text-align:left}
th{background:#fafbfc;color:var(--ink2);font-size:11.5px;text-transform:uppercase;
   letter-spacing:.04em;font-weight:600}
td.n{font-family:Consolas,monospace;text-align:right}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
#view{width:100%;height:440px;display:block;border-radius:9px;cursor:grab;
      background:linear-gradient(180deg,#fbfcfe,#f2f5f9);border:1px solid var(--line)}
#view:active{cursor:grabbing}
.ctl{display:flex;gap:16px;align-items:center;margin-top:10px;font-size:12.5px;
     color:var(--ink2);flex-wrap:wrap}
.ctl label{display:flex;gap:6px;align-items:center;cursor:pointer}
input[type=range]{width:130px;accent-color:var(--accent)}
.legend{display:flex;align-items:center;gap:8px;font-size:11.5px;color:var(--ink3)}
.legend .bar{width:110px;height:10px;border-radius:5px}
code{font-family:Consolas,monospace;font-size:12.3px;background:#f2f4f7;
     padding:1px 5px;border-radius:4px}
.note{font-size:12.5px;color:var(--ink2);margin:8px 0 0}
@media(max-width:900px){.two{grid-template-columns:1fr}}
"""


# ------------------------------------------------------------------ colours
PALETTES = {
    "graphite": ("#dbe4f0", "#1f3b63"),   # default: cool graphite
    "bronze":   ("#efe2cf", "#8f5a24"),
    "jade":     ("#d6ece6", "#1c6357"),
    "rose":     ("#f6e0e2", "#8e3a4a"),
    "slate":    ("#e3e6ec", "#3a4250"),
    "amber":    ("#f7e8cc", "#a06a12"),
}


def _hex2rgb(h):
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _rgb(t):
    return "rgb(%d,%d,%d)" % t


def _mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _hex(t):
    return "#%02x%02x%02x" % t


# ------------------------------------------------------------------ helpers
def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) for r in rows])
        except ValueError:
            out[k] = [r[k] for r in rows]
    return out


def read_summary(path):
    d = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            v = r["value"]
            try:
                v = float(v)
            except ValueError:
                pass
            d[r["item"]] = v
    return d


def fmt(v, nd=1):
    if isinstance(v, float):
        if abs(v) >= 1e5 or (v != 0 and abs(v) < 1e-3):
            return "%.2e" % v
        return ("%." + str(nd) + "f") % v
    return str(v)


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9:
        ticks.append(v)
        v += step
    return ticks


# ------------------------------------------------------------------ panels
def psd_svg(psd, summary, clo=(219, 228, 240), chi=(31, 59, 99)):
    lo = np.array([float(x) for x in psd["bin_lo_um"]])
    hi = np.array([float(x) for x in psd["bin_hi_um"]])
    volp = np.array([float(x) for x in psd["volume_pct"]])
    nump = np.array([float(x) for x in psd["number_pct"]])
    cv = np.array([float(x) for x in psd["cum_volume_pct"]])
    cn = np.array([float(x) for x in psd["cum_number_pct"]])

    W, H = 1160, 668          # histogram + cumulative + axis labels
    L, R, T = 58, 58, 18
    HP, HC = 150, 190          # histogram panel height, cumulative panel height
    y0h = T + HP               # bottom of histogram
    y0c = y0h + 66 + HC        # bottom of cumulative
    x0, x1 = L, W - R
    xlo, xhi = lo[0], hi[-1]

    def X(d):
        return x0 + (math.log10(max(d, 1e-3)) - math.log10(xlo)) / (
            math.log10(xhi) - math.log10(xlo)) * (x1 - x0)

    s = ['<svg viewBox="0 0 %d %d" style="width:100%%;height:auto;display:block">'
         % (W, H)]
    s.append('<rect width="%d" height="%d" fill="#fff"/>' % (W, H))

    # x ticks shared by both panels
    decades = []
    d = 10 ** math.floor(math.log10(xlo))
    while d <= xhi * 1.01:
        if d >= xlo * 0.99:
            decades.append(d)
        d *= 10
    minor = []
    for dec in decades:
        for m in (2, 3, 4, 5, 6, 7, 8, 9):
            v = dec * m
            if xlo * 0.99 <= v <= xhi * 1.01:
                minor.append(v)

    # ---- histogram
    vmax = volp.max() * 1.18
    s.append('<text x="%d" y="%d" font-size="12.5" fill="#4a5262">体积分数分布</text>'
             % (x0, T - 2))
    for t in nice_ticks(0, vmax, 4):
        yy = y0h - t / vmax * HP
        s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eef1f5"/>'
                 % (x0, yy, x1, yy))
        s.append('<text x="%d" y="%.1f" text-anchor="end" font-size="10.5" fill="#8a93a3">%s</text>'
                 % (x0 - 6, yy + 4, ("%g" % t)))
    for i in range(len(volp)):
        xa, xb = X(lo[i]), X(hi[i])
        h = volp[i] / vmax * HP
        s.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" '
                 'stroke="#fff" stroke-width="0.6"/>'
                 % (xa + 0.5, y0h - h, max(xb - xa - 1.0, 1.0), h,
                    _rgb(_mix(clo, chi, 0.42))))
    s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#c9d1da"/>'
             % (x0, y0h, x1, y0h))
    for d in decades + minor:
        s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#eef1f5"/>'
                 % (X(d), y0h, X(d), y0c + HC))
    s.append('<text x="%d" y="%.1f" font-size="10.5" fill="#8a93a3">体积 %%</text>'
             % (x0 - 6, T - 2))

    # ---- cumulative
    s.append('<text x="%d" y="%d" font-size="12.5" fill="#4a5262">累积分布</text>'
             % (x0, y0h + 44))
    for t in (0, 20, 40, 60, 80, 100):
        yy = y0c + HC - t / 100.0 * HC
        s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eef1f5"/>'
                 % (x0, yy, x1, yy))
        s.append('<text x="%d" y="%.1f" text-anchor="end" font-size="10.5" fill="#8a93a3">%d</text>'
                 % (x0 - 6, yy + 4, t))
    s.append('<text x="%d" y="%.1f" font-size="10.5" fill="#8a93a3">累积 %%</text>'
             % (x0 - 6, y0h + 44))

    def curve(vals, colour, dash=""):
        pts = ' '.join('%.1f,%.1f' % (X((lo[i] + hi[i]) / 2), y0c + HC - vals[i] / 100 * HC)
                       for i in range(len(vals)))
        da = ' stroke-dasharray="%s"' % dash if dash else ''
        return ('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.1"%s/>'
                % (pts, colour, da))

    s.append(curve(cv, _rgb(chi)))
    s.append(curve(cn, "#b08040", "5 4"))
    s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#c9d1da"/>'
             % (x0, y0c + HC, x1, y0c + HC))

    # ---- target markers
    for key, col in (("D10_bed_volume", _rgb(chi)), ("D50_bed_volume", _rgb(chi)),
                     ("D90_bed_volume", _rgb(chi))):
        v = summary.get(key)
        if not isinstance(v, float):
            continue
        xx = X(v)
        s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" '
                 'stroke-width="1" stroke-dasharray="3 3" opacity=".55"/>'
                 % (xx, y0h + 8, xx, y0c + HC, col))
        s.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="10" fill="%s">'
                 'D%s</text>' % (xx, y0h + 22, col, key[1:3]))

    # x axis labels: a hand-picked ladder reads better than decades alone
    ladder = [20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100,
              120, 140, 160, 180, 200, 250, 300, 400]
    ticks = [t for t in ladder if xlo * 0.98 <= t <= xhi * 1.02]
    while len(ticks) > 8:
        ticks = ticks[::2]
    for d in ticks:
        s.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="10.5" fill="#8a93a3">%g</text>'
                 % (X(d), y0c + HC + 16, d))
    s.append('<text x="%d" y="%d" text-anchor="middle" font-size="11.5" fill="#4a5262">'
             '粒径 d [µm]（对数轴）</text>' % ((x0 + x1) // 2, y0c + HC + 36))

    # legend
    lx, ly = x1 - 250, y0h + 44
    s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="2.1"/>'
             '<text x="%d" y="%d" font-size="11" fill="#4a5262">体积累积</text>'
             % (lx, ly - 4, lx + 22, ly - 4, _rgb(chi), lx + 28, ly))
    s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#b08040" stroke-width="2.1" '
             'stroke-dasharray="5 4"/><text x="%d" y="%d" font-size="11" fill="#4a5262">'
             '数量累积</text>' % (lx, ly + 18, lx + 22, ly + 18, lx + 28, ly + 22))
    s.append("</svg>")
    return "".join(s)


def heightmap_svg(x, y, ztop, box, nx=44, ny=18, clo=(219, 228, 240), chi=(31, 59, 99)):
    xmin, xmax, ymax = box
    X = ((x - xmin) / (xmax - xmin) * nx).astype(int).clip(0, nx - 1)
    Y = (y / ymax * ny).astype(int).clip(0, ny - 1)
    H = np.full((nx, ny), -np.inf)
    np.maximum.at(H, (X, Y), ztop)
    H[H == -np.inf] = np.nan
    v = H[~np.isnan(H)]
    if v.size == 0:
        return "", dict(lo=0.0, hi=0.0, p50=0.0, rough=0.0)
    lo, hi = float(np.percentile(v, 2)), float(np.percentile(v, 98))
    W, Hc = 1100, 300
    cw, ch = W / nx, Hc / ny
    s = ['<svg viewBox="0 0 %d %d" style="width:100%%;height:auto;display:block">'
         % (W, Hc + 46)]
    s.append('<rect width="%d" height="%d" fill="#fff"/>' % (W, Hc + 46))
    for i in range(nx):
        for j in range(ny):
            val = H[i, j]
            if np.isnan(val):
                col = "#f1f3f6"
            else:
                t = min(max((val - lo) / max(hi - lo, 1e-9), 0.0), 1.0)
                # light -> deep blue, readable on white
                col = _rgb(_mix(_mix(clo, (255, 255, 255), 0.35), chi, t))
            px = (nx - 1 - i) * cw          # x grows to the left (beam travels -x? keep raw)
            s.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s"/>'
                     % (px, (ny - 1 - j) * ch, cw + 0.4, ch + 0.4, col))
    # axes hints
    s.append('<text x="4" y="%d" font-size="11" fill="#7b8494">y = %.0f µm</text>'
             % (Hc + 40, ymax))
    s.append('<text x="%d" y="%d" font-size="11" fill="#7b8494" text-anchor="start">'
             'x = %.0f µm</text>' % (W - 110, Hc + 40, xmin))
    s.append('<text x="4" y="12" font-size="11" fill="#7b8494">y = 0（对称面）</text>')
    # colour bar
    bx, by, bw, bh = W - 300, Hc + 16, 200, 11
    s.append('<defs><linearGradient id="hmg" x1="0" x2="1">'
             '<stop offset="0" stop-color="%s"/>'
             '<stop offset="1" stop-color="%s"/></linearGradient></defs>'
             % (_hex(_mix(clo, (255, 255, 255), 0.35)), _hex(chi)))
    s.append('<rect x="%d" y="%d" width="%d" height="%d" fill="url(#hmg)" rx="3"/>'
             % (bx, by, bw, bh))
    s.append('<text x="%d" y="%d" font-size="10.5" fill="#8a93a3" text-anchor="end">'
             '%.0f µm</text>' % (bx - 6, by + 9, lo))
    s.append('<text x="%d" y="%d" font-size="10.5" fill="#8a93a3">%.0f µm</text>'
             % (bx + bw + 6, by + 9, hi))
    s.append("</svg>")
    stats = dict(lo=lo, hi=hi,
                 p50=float(np.median(v)), rough=float(np.percentile(v, 95) - np.percentile(v, 5)))
    return "".join(s), stats


def slice_svg(x, y, z, r, layer, win=(-100.0, 500.0), halfwidth=40.0):
    """x-z projection of the grains whose centre is within +-halfwidth of y=0.

    This is the panel that answers "how did the recoater actually lay the bed":
    circles are drawn at their true radius, the nominal layer height is a dashed
    line, and every grain that pokes above it is visible as an overhang.
    """
    m = np.abs(y) < halfwidth
    xs, zs, rs = x[m], z[m], r[m]
    if xs.size == 0:
        return "", 0, 0
    W, H = 1100, 260
    L, R, T, B = 54, 14, 14, 30
    xlo = max(win[0], float(xs.min() - rs.max()))
    xhi = min(win[1], float(xs.max() + rs.max()))
    if xhi - xlo < 50:
        xlo, xhi = float(xs.min() - 20), float(xs.max() + 20)
    zlo, zhi = -60.0, max(float(layer) * 1.35, float((zs + rs).max()) * 1.05)
    sx = (W - L - R) / (xhi - xlo)
    sz = (H - T - B) / (zhi - zlo)
    k = min(sx, sz)
    ox = L + ((W - L - R) - (xhi - xlo) * k) / 2
    oy = T + ((H - T - B) - (zhi - zlo) * k) / 2

    def PX(v): return ox + (v - xlo) * k
    def PZ(v): return oy + (zhi - v) * k

    s = ['<svg viewBox="0 0 %d %d" style="width:100%%;height:auto;display:block">' % (W, H)]
    s.append('<rect width="%d" height="%d" fill="#fff"/>' % (W, H))
    s.append('<a>')
    # substrate hatching band below z=0
    s.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#f2f4f7"/>'
             % (PX(xlo), PZ(0), (xhi - xlo) * k, 60 * k))
    s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#8a93a3" '
             'stroke-width="1.2"/>' % (PX(xlo), PZ(0), PX(xhi), PZ(0)))
    s.append('<text x="%.1f" y="%.1f" font-size="10.5" fill="#7b8494">基板 z = 0</text>'
             % (PX(xlo) + 4, PZ(0) + 12))
    # nominal layer top
    s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#c8791f" '
             'stroke-width="1.3" stroke-dasharray="6 4"/>'
             % (PX(xlo), PZ(layer), PX(xhi), PZ(layer)))
    s.append('<text x="%.1f" y="%.1f" font-size="10.5" fill="#c8791f">层厚 %.0f µm</text>'
             % (PX(xhi) - 86, PZ(layer) - 6, layer))
    # grains, far ones first (larger |y| behind)
    o = np.argsort(-np.abs(y[m]))
    poked = int(((zs + rs) > layer + 1e-9).sum())
    for i in o:
        cx, cy, rr = PX(xs[i]), PZ(zs[i]), rs[i] * k
        above = (zs[i] + rs[i]) > layer + 1e-9
        fill = "#cfe0f2" if not above else "#f0cf9a"
        s.append('<circle cx="%.2f" cy="%.2f" r="%.2f" fill="%s" stroke="#5b7ea6" '
                 'stroke-width="0.6" opacity="0.95"/>' % (cx, cy, max(rr, 0.4), fill))
    s.append('</a>')
    # x ticks
    for v in nice_ticks(xlo, xhi, 6):
        s.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="10.5" '
                 'fill="#8a93a3">%.0f</text>' % (PX(v), H - 10, v))
    s.append('<text x="%d" y="%d" text-anchor="middle" font-size="11" fill="#4a5262">'
             'x [µm]</text>' % ((L + W - R) // 2, H - 10))
    s.append("</svg>")
    return "".join(s), poked, int(xs.size)


# ------------------------------------------------------------------ page
def build(csv_path: Path, out_path: Path | None = None, colours=None):
    stem = csv_path.with_suffix("")
    psd_path = Path(str(stem) + "_psd.csv")
    sum_path = Path(str(stem) + "_summary.csv")
    for p in (psd_path, sum_path):
        if not p.exists():
            raise SystemExit("missing %s -- run make_powder_bed.py first" % p.name)

    g = read_csv(csv_path)
    psd = read_csv(psd_path)
    S = read_summary(sum_path)

    x, y, z, r = g["x_um"], g["y_um"], g["z_um"], g["r_um"]
    d = 2 * r
    ztop = z + r
    box = (S["box_xmin"], S["box_xmax"], S["box_ymax"])
    layer = S["layer"]

    parts = [[round(float(a), 2), round(float(b), 2), round(float(c), 2),
              round(float(e), 2)] for a, b, c, e in zip(x, y, z, r)]
    clo_h, chi_h = colours if colours else PALETTES["graphite"]
    clo, chi = _hex2rgb(clo_h), _hex2rgb(chi_h)

    data = dict(box=[float(box[0]), float(box[1]), float(box[2]), float(layer)],
                dmin=float(d.min()), dmax=float(d.max()), parts=parts,
                clo=list(clo), chi=list(chi))

    psd_s = psd_svg(psd, S, clo, chi)
    hm_s, hm = heightmap_svg(x, y, ztop, box, clo=clo, chi=chi)
    sl_s, poked, n_slice = slice_svg(x, y, z, r, layer)
    poked_all = int(g["above_layer"].sum()) if "above_layer" in g else poked

    kpi = [
        ("颗粒数", "%d" % S["N_grains"], "颗"),
        ("层厚", fmt(S["layer"], 0), "µm"),
        ("孔隙率", fmt(S["porosity"], 3), "—"),
        ("床顶（颗粒顶端）", fmt(S["bed_top"], 1), "µm"),
        ("D50 体积加权", fmt(S.get("D50_bed_volume"), 1), "µm"),
        ("D90 体积加权", fmt(S.get("D90_bed_volume"), 1), "µm"),
        ("D32（Sauter）", fmt(S.get("D32_sauter"), 1), "µm"),
        ("δ_opt（Gusarov, D32）", fmt(S.get("delta_opt_D32"), 1), "µm"),
        ("高出层厚", "%.0f %%" % (100.0 * poked_all / max(len(x), 1)), "颗数占比"),
    ]
    kpi_html = "".join('<div><b>%s</b><span>%s</span></div>' % (v, k)
                       for k, v, u in kpi)

    rows = ""
    order = [k for k in S if not str(k).startswith(("box_",))]
    for k in order:
        v = S[k]
        if k in ("distribution",):
            rows += ('<tr><td>%s</td><td colspan="2" style="font-size:12px">%s</td></tr>'
                     % (k, v))
            continue
        rows += '<tr><td>%s</td><td class="n">%s</td></tr>' % (k, fmt(v, 4))

    html = TEMPLATE
    html = html.replace("__CSS__", CSS)
    html = html.replace("__KPI__", kpi_html)
    html = html.replace("__PSD__", psd_s)
    legacy = str(S.get("sieve_mode", "")) == "n/a"
    html = html.replace("__PSDNOTE__", (
        '<p class="note" style="color:#c8791f">这张床由旧接口（--d50 + --sigma-log）生成：'
        '半径在 [rmin, rmax] 处<strong>硬截断</strong>，所以最末两个分箱有堆积（体积分数偏高）。'
        '新接口（--d10 / --d50 / --d90）用重采样，不会出现这个尖峰。</p>'
        if legacy else ""))
    html = html.replace("__HM__", hm_s)
    html = html.replace("__SLICE__", sl_s)
    html = html.replace("__POKED__", str(poked))
    html = html.replace("__POKEDALL__", str(poked_all))
    html = html.replace("__NSLICE__", str(n_slice))
    html = html.replace("__POKEPCT__", "%.0f" % (100.0 * poked_all / max(len(x), 1)))
    html = html.replace("__POKESLICE__", "%.0f" % (100.0 * poked / max(n_slice, 1)))
    html = html.replace("__ROWS__", rows)
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    html = html.replace("__TITLE__", csv_path.stem.replace("powder_particles_", "粉末床 "))
    html = html.replace("__N__", str(S["N_grains"]))
    html = html.replace("__LAYER__", fmt(S["layer"], 0))
    html = html.replace("__PORO__", fmt(S["porosity"], 3))
    html = html.replace("__ROUGH__", fmt(hm["rough"], 1))
    html = html.replace("__HMP50__", fmt(hm["p50"], 1))
    html = html.replace("__CSVNAME__", csv_path.name)

    out = Path(out_path) if out_path else Path(str(stem) + "_report.html")
    out.write_text(html, encoding="utf-8")
    return out


TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ 报告</title><style>__CSS__</style></head><body><div class="wrap">

<h1>__TITLE__ · 颗粒床报告</h1>
<div class="sub">__N__ 颗球 · 层厚 __LAYER__ µm · 孔隙率 __PORO__ · 数据源 <code>__CSVNAME__</code></div>

<div class="card"><div class="kpi">__KPI__</div></div>

<div class="card"><h2>粒径分布</h2>__PSD__
<p class="note">柱：每个分箱承载的体积分数；实线：体积累积；虚线：数量累积。两条曲线的差距就是这个分布的
“体积被大颗粒主导”的程度——数量中位径明显小于体积中位径时属正常。</p>__PSDNOTE__</div>

<div class="card"><h2>三维床层</h2>
<canvas id="view"></canvas>
<div class="ctl">
  <label>旋转 <input id="az" type="range" min="0" max="360" value="32"></label>
  <label>俯仰 <input id="el" type="range" min="8" max="88" value="24"></label>
  <label>缩放 <input id="zm" type="range" min="60" max="400" value="100"></label>
  <label><input id="cb" type="checkbox" checked> 按粒径着色</label>
  <label><input id="cb2" type="checkbox"> 只看光斑附近（|x−100|&lt;250 µm）</label>
  <span class="legend"><span>细</span><span class="bar" id="lg"></span><span>粗</span></span>
</div>
<p class="note">拖拽旋转、滚轮缩放。球按画家算法排序（远的先画），所以前后遮挡是对的。
床很扁（长 2000 µm、厚 __LAYER__ µm），默认视角会看到一张“薄板”，这是真实的几何比例。</p></div>

<div class="card"><h2>剖面（|y| &lt; 40 µm 的颗粒，真实半径）</h2>__SLICE__
<p class="note">橙色 = 顶端高出层厚的颗粒：本切片 <b>__POKED__ / __NSLICE__</b>（__POKESLICE__ %），
全床 <b>__POKEDALL__ / __N__</b>（__POKEPCT__ %）。这些就是刮刀实际削过 / 压过的部分；
粗粉配薄层时这个比例会很高，此时“层厚”只是个名义值，真实床面由颗粒顶端决定。</p></div>

<div class="card"><h2>床面高度图（俯视，x–y）</h2>__HM__
<p class="note">每个格子取该格内最高颗粒的顶点。床顶中位 <b>__HMP50__ µm</b>，
p5–p95 起伏 <b>__ROUGH__ µm</b>——这就是刮刀走后留下的表面粗糙度，也是激光实际照到的面。</p></div>

<div class="card"><h2>全部数值</h2>
<table><thead><tr><th>项</th><th style="text-align:right">值</th></tr></thead>
<tbody>__ROWS__</tbody></table></div>

<div class="sub" style="margin-top:18px">由 scripts/powder_report.py 生成 ·
零外部依赖，可直接发给别人</div>
</div>

<script>
const D = __DATA__;
const cv = document.getElementById('view');
const ctx = cv.getContext('2d');
let az = 32 * Math.PI/180, el = 24 * Math.PI/180, zoom = 1.0;
let byD = true, nearOnly = false;
const LG = document.getElementById('lg');
const rgbOf = c => 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')';
const mixc = (a, b, t) => [Math.round(a[0]+(b[0]-a[0])*t),
                           Math.round(a[1]+(b[1]-a[1])*t),
                           Math.round(a[2]+(b[2]-a[2])*t)];
LG.style.background = 'linear-gradient(90deg,' + rgbOf(D.clo) + ',' + rgbOf(D.chi) + ')';

function resize(){
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = r.width * dpr; cv.height = r.height * dpr;
  ctx.setTransform(dpr,0,0,dpr,0,0);
  draw();
}
window.addEventListener('resize', resize);

function colourOf(rad){
  const t = (rad*2 - D.dmin) / Math.max(D.dmax - D.dmin, 1e-9);
  return rgbOf(mixc(D.clo, D.chi, Math.min(Math.max(t,0),1)));
}

function draw(){
  const W = cv.clientWidth, H = cv.clientHeight;
  if(!W || !H) return;
  ctx.clearRect(0,0,W,H);

  const [xmin,xmax,ymax,layer] = D.box;
  let parts = D.parts;
  if(nearOnly) parts = parts.filter(p => Math.abs(p[0]-100) < 250);

  // rotation about z, then tilt: screen-x = x', screen-y = z*cos(el) - y'*sin(el)
  const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
  const P = parts.map(p => {
    const x1 = p[0]*ca - p[1]*sa;
    const y1 = p[0]*sa + p[1]*ca;
    return {sx:x1, sy:p[2]*ce - y1*se, dp:y1*ce + p[2]*se, r:p[3], d:p[3]*2};
  });

  let ax=1e9,bx=-1e9,ay=1e9,by=-1e9;
  for(const q of P){ if(q.sx<ax)ax=q.sx; if(q.sx>bx)bx=q.sx;
                     if(q.sy<ay)ay=q.sy; if(q.sy>by)by=q.sy; }
  const pad = 26;
  const s = Math.min((W-2*pad)/Math.max(bx-ax,1), (H-2*pad)/Math.max(by-ay,1)) * zoom;
  const ox = W/2 - (ax+bx)/2*s, oy = H/2 + (ay+by)/2*s;

  P.sort((a,b) => a.dp - b.dp);
  for(const q of P){
    const cx = ox + q.sx*s, cy = oy - q.sy*s, rr = Math.max(q.r*s, 0.35);
    const col = byD ? colourOf(q.r) : rgbOf(mixc(D.clo, D.chi, 0.55));
    if(rr < 1.4){
      ctx.fillStyle = col; ctx.fillRect(cx, cy, Math.max(rr*2,0.8), Math.max(rr*2,0.8));
      continue;
    }
    const g = ctx.createRadialGradient(cx-rr*0.35, cy-rr*0.4, rr*0.15, cx, cy, rr);
    g.addColorStop(0, '#ffffff');
    g.addColorStop(0.35, col);
    g.addColorStop(1, col);
    ctx.beginPath(); ctx.arc(cx, cy, rr, 0, 6.2832); ctx.fillStyle = g; ctx.fill();
    ctx.strokeStyle = 'rgba(40,60,90,0.20)'; ctx.lineWidth = 0.5; ctx.stroke();
  }

  // scale bar, 200 um
  const bar = 200*s;
  if(bar > 30 && bar < W*0.6){
    ctx.strokeStyle = '#4a5262'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(20, H-20); ctx.lineTo(20+bar, H-20); ctx.stroke();
    ctx.fillStyle = '#4a5262'; ctx.font = '11px Consolas, monospace';
    ctx.fillText('200 µm', 20, H-26);
  }
  ctx.fillStyle = '#7b8494'; ctx.font = '11.5px "Segoe UI",sans-serif';
  ctx.fillText(parts.length + ' 颗可见', W-90, 20);
}

function drag(){
  let down=false, px=0, py=0;
  cv.addEventListener('mousedown', e => {down=true; px=e.clientX; py=e.clientY;});
  window.addEventListener('mouseup', () => down=false);
  window.addEventListener('mousemove', e => {
    if(!down) return;
    az += (e.clientX-px)*0.008; el -= (e.clientY-py)*0.006;
    el = Math.min(Math.max(el, 0.05), 1.5);
    px=e.clientX; py=e.clientY;
    document.getElementById('az').value = ((az*180/Math.PI)%360+360)%360;
    document.getElementById('el').value = el*180/Math.PI;
    draw();
  });
  cv.addEventListener('wheel', e => {
    e.preventDefault(); zoom *= (e.deltaY < 0 ? 1.1 : 1/1.1);
    zoom = Math.min(Math.max(zoom, 0.4), 8);
    document.getElementById('zm').value = zoom*100; draw();
  }, {passive:false});
}

document.getElementById('az').oninput = e => { az = e.target.value*Math.PI/180; draw(); };
document.getElementById('el').oninput = e => { el = e.target.value*Math.PI/180; draw(); };
document.getElementById('zm').oninput = e => { zoom = e.target.value/100; draw(); };
document.getElementById('cb').onchange = e => { byD = e.target.checked; draw(); };
document.getElementById('cb2').onchange = e => { nearOnly = e.target.checked; draw(); };

drag(); resize();
</script></body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description="HTML report for a powder bed")
    ap.add_argument("--csv", required=True, help="<stem>.csv written by make_powder_bed.py")
    ap.add_argument("--out", default=None, help="output html (default <stem>_report.html)")
    a = ap.parse_args(argv)
    out = build(Path(a.csv), Path(a.out) if a.out else None)
    print("written:", out, "(%d KB)" % (out.stat().st_size // 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
