# -*- coding: utf-8 -*-
"""Powder Bed Studio -- a local web app that wraps the powder-bed generator.

Why a web UI instead of tkinter: the report is HTML anyway, so the preview can
be the real thing (an iframe of the generated page) and the whole interface can
use proper typography, hairlines and colour swatches.  The process is a plain
ThreadingHTTPServer bound to 127.0.0.1, so nothing is exposed outside the machine
and the browser is the only dependency.

Endpoints
    GET  /                 the UI
    GET  /api/init         defaults + palettes
    POST /api/generate     {params} -> build the bed, the CSVs and the report
    GET  /out/<file>       serve a generated file (report inline, CSV download)
    POST /api/quit         stop the server

Run as a script:  python scripts/powder_studio.py [--port 0] [--no-browser]
Frozen:           double-click the exe; the browser opens by itself.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

# A --windowed build has no console: sys.stdout/stderr are None and any print()
# would raise AttributeError.  Redirect them to a null device before anything
# else runs, and keep a real message box for fatal errors.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _fatal(msg):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, str(msg)[:900], "Powder Bed Studio", 0x10)
    except Exception:                       # noqa: BLE001
        pass


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_powder_bed as mpb  # noqa: E402
import powder_report as pr  # noqa: E402


# --------------------------------------------------------------------- paths
def app_dir() -> Path:
    """Where generated files and (for the frozen build) nothing else lives."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return HERE.parent


def res_dir() -> Path:
    """Where bundled read-only resources live (the UI)."""
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) if base else HERE


def default_outdir() -> Path:
    d = app_dir() / "powder_output"
    d.mkdir(parents=True, exist_ok=True)
    return d


LAST = {"report": None, "files": [], "summary": {}, "outdir": None}
LOCK = threading.Lock()
BOOT = time.time()


# --------------------------------------------------------------------- generate
def _num(p, k, default):
    v = p.get(k, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def generate(p: dict) -> dict:
    base_outdir = default_outdir().resolve()
    raw_outdir = p.get("outdir")
    if raw_outdir:
        cand = Path(str(raw_outdir)).resolve()
        try:
            cand.relative_to(base_outdir)
        except ValueError:
            return {"ok": False, "error": f"非法 outdir：仅允许写入 {base_outdir} 及其子目录"}
        outdir = cand
    else:
        outdir = base_outdir
    outdir.mkdir(parents=True, exist_ok=True)

    raw_name = str(p.get("name") or "").strip()
    if raw_name:
        safe_name = Path(raw_name).name
        if safe_name != raw_name or ".." in safe_name or not all(ch.isalnum() or ch in ("_", "-", ".") for ch in safe_name):
            return {"ok": False, "error": "非法输出文件名：禁止包含路径分隔符或 '..'"}
        p = dict(p, name=safe_name)

    mode = p.get("mode", "psd")          # psd | table | legacy
    argv = []
    if mode == "table":
        text = (p.get("psd") or "").strip()
        if len(text.splitlines()) < 2:
            return {"ok": False, "error": "分布表至少需要两行「粒径 权重」"}
        tmp = Path(outdir) / "_psd_input.txt"
        tmp.write_text(text, encoding="utf-8")
        # name the output after the D50 of the table so the report title reads
        # "粉末床 d50 XXum" instead of "table"
        try:
            import powder_bed as _pb
            ds, ws = mpb.parse_psd(text)
            d50_t = _pb.table_percentiles(ds, ws)[1]
        except Exception:                   # noqa: BLE001
            d50_t = 0.0
        name = p.get("name") or ("powder_particles_d50_%dum.h" % round(d50_t)
                                 if d50_t > 0 else "powder_particles_custom.h")
        argv += ["--psd-file", str(tmp)]
        if p.get("dmin"):
            argv += ["--dmin", "%g" % _num(p, "dmin", 0)]
        if p.get("dmax"):
            argv += ["--dmax", "%g" % _num(p, "dmax", 0)]
        argv += ["--weighting", p.get("weighting", "volume")]
    elif mode == "legacy":
        d50 = _num(p, "d50", 30.0)
        name = p.get("name") or ("powder_particles_d50_%dum.h" % round(d50))
        argv += ["--d50", "%g" % d50, "--sigma-log", "%g" % _num(p, "sigma_log", 0.28)]
        if p.get("dmin"):
            argv += ["--dmin", "%g" % _num(p, "dmin", 0)]
        if p.get("dmax"):
            argv += ["--dmax", "%g" % _num(p, "dmax", 0)]
    else:
        d50 = _num(p, "d50", 88.45)
        name = p.get("name") or ("powder_particles_d50_%dum.h" % round(d50))
        argv += ["--d10", "%g" % _num(p, "d10", 54.29),
                 "--d50", "%g" % d50,
                 "--d90", "%g" % _num(p, "d90", 138.9),
                 "--family", p.get("family", "quantile"),
                 "--weighting", p.get("weighting", "volume"),
                 "--sieve", p.get("sieve", "nominal"),
                 "--retarget", "%d" % int(_num(p, "retarget", 6))]
        if p.get("dmin"):
            argv += ["--dmin", "%g" % _num(p, "dmin", 0)]
        if p.get("dmax"):
            argv += ["--dmax", "%g" % _num(p, "dmax", 0)]

    packing = p.get("packing", "ballistic")
    if packing == "dem" and "--retarget" in argv:
        # a DEM pass is ~1 min; six retarget rounds would be ten minutes
        i = argv.index("--retarget")
        argv[i + 1] = str(min(int(argv[i + 1]), 1))

    argv += ["--packing", packing]
    if packing == "dem":
        argv += ["--dem-mu", "%g" % _num(p, "dem_mu", 0.20),
                 "--dem-pour", "%g" % _num(p, "dem_pour", 1.5),
                 "--dem-vib", "%g" % _num(p, "dem_vib", 6.0)]

    argv += ["--xmin", "%g" % _num(p, "xmin", -600),
             "--xmax", "%g" % _num(p, "xmax", 1400),
             "--ymax", "%g" % _num(p, "ymax", 800),
             "--layer", str(p.get("layer", "auto")),
             "--bin", "%g" % _num(p, "bin", 30),
             "--solid-fraction", "%g" % _num(p, "solid_fraction", 0.5),
             "--overlap", "%g" % _num(p, "overlap", 0.06),
             "--attempts", "%d" % int(_num(p, "attempts", 40)),
             "--order", p.get("order", "desc"),
             "--seed", "%d" % int(_num(p, "seed", 20261026)),
             "--name", name,
             "--outdir", str(outdir),
             "--no-html"]
    if p.get("sieve") == "hard" and mode == "psd":
        pass

    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        try:
            mpb.main(argv)
        except SystemExit as exc:
            msg = str(exc) or "参数检查未通过"
            return {"ok": False, "error": msg, "log": buf.getvalue()}
        except Exception:                       # noqa: BLE001
            return {"ok": False, "error": traceback.format_exc(limit=3),
                    "log": buf.getvalue()}
    log = buf.getvalue()
    dt = time.time() - t0

    hdr = outdir / name
    csv_path = hdr.with_suffix(".csv")
    colours = (p.get("colour_lo") or "#dbe4f0", p.get("colour_hi") or "#1f3b63")
    rep = pr.build(csv_path, out_path=hdr.with_name(hdr.stem + "_report.html"),
                   colours=colours)
    LAST["outdir"] = outdir

    summary = {}
    sp = hdr.with_name(hdr.stem + "_summary.csv")
    if sp.exists():
        for row in _rows(sp):
            if len(row) >= 2:
                summary[row[0]] = row[1]

    files = []
    for f in (csv_path, hdr.with_name(hdr.stem + "_psd.csv"), sp,
              hdr.with_name(hdr.stem + "_meta.json"), rep, hdr):
        if f.exists():
            files.append({"name": f.name, "size": f.stat().st_size,
                          "url": "/out/" + f.name})

    return {"ok": True, "seconds": round(dt, 1), "report": "/out/" + rep.name,
            "files": files, "summary": summary, "log": log,
            "outdir": str(outdir)}


def _rows(path):
    import csv as _csv
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in _csv.reader(fh):
            if row:
                yield row


# --------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "PowderStudio/1.0"

    def log_message(self, fmt, *a):           # keep the console quiet
        pass

    # ---- helpers
    def _send(self, code, body=b"", ctype="application/json; charset=utf-8",
              extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    # ---- routes
    def do_GET(self):
        u = urlparse(self.path)
        path = unquote(u.path)
        if path in ("/", "/index.html"):
            f = res_dir() / "ui.html"
            if not f.exists():
                return self._send(500, b"ui.html missing", "text/plain; charset=utf-8")
            return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/init":
            return self._json({
                "outdir": str(default_outdir()),
                "palettes": {k: list(v) for k, v in pr.PALETTES.items()},
                "defaults": {
                    "mode": "psd", "d10": 54.29, "d50": 88.45, "d90": 138.9,
                    "dmin": 53, "dmax": 150, "family": "quantile",
                    "weighting": "volume", "sieve": "nominal", "retarget": 6,
                    "xmin": -600, "xmax": 1400, "ymax": 800, "layer": "auto",
                    "bin": 30, "solid_fraction": 0.5, "overlap": 0.06,
                    "attempts": 40, "order": "desc", "seed": 20261026,
                    "sigma_log": 0.28, "colour_lo": "#dbe4f0",
                    "colour_hi": "#1f3b63",
                },
            })
        if path.startswith("/out/"):
            name = Path(path[5:]).name
            f = None
            for base in (LAST.get("outdir"), default_outdir()):
                if base is None:
                    continue
                cand = Path(base) / name
                if cand.exists():
                    f = cand
                    break
            if f is None:
                return self._json({"ok": False, "error": "not found"}, 404)
            ctype = ("text/html; charset=utf-8" if f.suffix == ".html"
                     else "text/csv; charset=utf-8" if f.suffix in (".csv",)
                     else "application/octet-stream")
            extra = {}
            if f.suffix != ".html":
                extra["Content-Disposition"] = 'attachment; filename="%s"' % f.name
            return self._send(200, f.read_bytes(), ctype, extra)
        if path == "/favicon.ico":
            return self._send(204, b"")
        return self._json({"ok": False, "error": "bad path"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        if u.path == "/api/generate":
            try:
                params = json.loads(raw.decode("utf-8") or "{}")
            except Exception:                   # noqa: BLE001
                return self._json({"ok": False, "error": "bad json"}, 400)
            try:
                res = generate(params)
            except Exception:                   # noqa: BLE001
                res = {"ok": False, "error": traceback.format_exc(limit=4)}
            if res.get("ok"):
                LAST.update(report=res["report"], files=res["files"],
                            summary=res.get("summary", {}))
            return self._json(res)
        if u.path == "/api/quit":
            self._json({"ok": True})
            threading.Timer(0.4, lambda: os._exit(0)).start()
            return
        return self._json({"ok": False, "error": "bad path"}, 404)


def free_port(preferred=0):
    s = socket.socket()
    s.bind(("127.0.0.1", preferred))
    port = s.getsockname()[1]
    s.close()
    return port


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    port = 0
    if "--port" in argv:
        port = int(argv[argv.index("--port") + 1])
    no_browser = "--no-browser" in argv
    port = free_port(port)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = "http://127.0.0.1:%d/" % port
    print("Powder Bed Studio ->", url, flush=True)
    if not no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    # exit when the tab has been gone for a while, so no orphan process is left
    def watchdog():
        while True:
            time.sleep(60)
            if time.time() - BOOT > 60 * 60:
                os._exit(0)
    threading.Thread(target=watchdog, daemon=True).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:                       # noqa: BLE001
        _fatal(traceback.format_exc(limit=6))
        raise
