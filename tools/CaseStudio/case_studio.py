# -*- coding: utf-8 -*-
"""LPBF Case Studio — lightweight local web server for the 4-interface JSON configurator.

Mirrors the architecture of tools/PowderBedStudio/scripts/powder_studio.py:
plain stdlib ThreadingHTTPServer bound to 127.0.0.1, zero external packages.

Endpoints:
    GET  /                serve ui.html
    GET  /api/scan        list real repo configs, material cards, powder beds, scan paths, CSVs
    GET  /api/powder      ?path=<relpath> -> return sphere preview (sampled <= 1500) + metadata
    POST /api/save        {case_id, files: {name: obj}} -> save to cases/<case_id>/
    POST /api/quit        stop the server

Usage:
    python tools/CaseStudio/case_studio.py [--port 8765] [--no-browser]
Or simply double-click tools/CaseStudio/ui.html for offline mode.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
UI_PATH = HERE / "ui.html"
POWDER_STUDIO_SCRIPTS = REPO_ROOT / "tools" / "PowderBedStudio" / "scripts"
POWDER_PORT = 8766
POWDER_STATE = {"running": False, "url": None, "error": None, "outdir": None}


def start_powder_studio(port: int = POWDER_PORT) -> None:
    """Start PowderBedStudio HTTP handler in a daemon thread on a sibling port."""
    if not POWDER_STUDIO_SCRIPTS.exists():
        POWDER_STATE["error"] = "未找到 tools/PowderBedStudio/scripts"
        return
    try:
        sys.path.insert(0, str(POWDER_STUDIO_SCRIPTS))
        import powder_studio as ps  # type: ignore

        srv = ThreadingHTTPServer(("127.0.0.1", port), ps.Handler)
        real_port = srv.server_address[1]
        POWDER_STATE["running"] = True
        POWDER_STATE["url"] = f"http://127.0.0.1:{real_port}/"
        POWDER_STATE["outdir"] = str(ps.default_outdir())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"[CaseStudio] Embedded PowderBedStudio on {POWDER_STATE['url']}", flush=True)
    except Exception as exc:
        POWDER_STATE["error"] = str(exc)
        print(f"[CaseStudio] PowderBedStudio unavailable: {exc}", flush=True)


def import_latest_powder_csv(dx_um: float = 6.0, z_sub_um: float = 180.0, half_y: bool = True, out_name: str = "") -> dict:
    """Convert the newest PowderBedStudio CSV into a solver-ready powder_json under data/custom_powder/."""
    out_root = Path(POWDER_STATE["outdir"]) if POWDER_STATE.get("outdir") else (REPO_ROOT / "tools" / "PowderBedStudio" / "powder_output")
    if not out_root.exists():
        return {"ok": False, "error": "PowderBedStudio 尚未生成任何粉末床文件"}
    csvs = [
        p for p in out_root.glob("*.csv")
        if not p.name.endswith(("_summary.csv", "_psd.csv"))
    ]
    if not csvs:
        return {"ok": False, "error": "尚未检测到粉末床 CSV，请先在「铺粉神器」标签点击生成"}
    latest = max(csvs, key=lambda p: p.stat().st_mtime)
    particles = []
    xs, ys, z_tops = [], [], []
    with latest.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            x = float(row["x_um"])
            y = float(row["y_um"])
            z = float(row["z_um"])
            r = float(row["r_um"])
            particles.append({"x": x, "y": y, "z": z, "r": r})
            xs.append(x - r); xs.append(x + r)
            ys.append(y - r); ys.append(y + r)
            z_tops.append(z + r)
    if not particles:
        return {"ok": False, "error": f"{latest.name} 中没有颗粒记录"}
    x_shift = min(xs)
    lx = math.ceil((max(xs) - x_shift + 2 * dx_um) / dx_um) * dx_um
    ly = math.ceil((max(ys) + dx_um) / dx_um) * dx_um
    lz_raw = z_sub_um + max(z_tops) + 48.0
    lz = math.ceil(lz_raw / dx_um) * dx_um
    shifted = [
        {
            "x_um": round(p["x"] - x_shift, 4),
            "y_um": round(p["y"], 4),
            "z_um": round(p["z"] + z_sub_um, 4),
            "r_um": round(p["r"], 4),
        }
        for p in particles
    ]
    stem = "".join(ch for ch in (out_name or latest.stem) if ch.isalnum() or ch in ("_", "-")) or "custom_powder"
    dst_dir = REPO_ROOT / "data" / "custom_powder"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{stem}.json"
    payload = {
        "schema_version": 1,
        "description": f"Imported from PowderBedStudio ({latest.name})",
        "domain_um": {
            "Lx": round(lx, 2),
            "Ly": round(ly, 2),
            "Lz": round(lz, 2),
            "z_sub": round(z_sub_um, 2),
            "dx": round(dx_um, 2),
            "half_y": bool(half_y),
        },
        "qa_summary": {
            "total_particles": len(shifted),
            "max_z_top_above_sub_um": round(max(z_tops), 2),
            "source_csv": latest.name,
        },
        "particles": shifted,
    }
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "path": _rel(dst),
        "total_particles": len(shifted),
        "source_csv": latest.name,
        "domain_um": payload["domain_um"],
    }


def _rel(p: Path) -> str:
    return p.relative_to(REPO_ROOT).as_posix()


def _safe_repo_path(rel_str: str) -> Path | None:
    try:
        candidate = (REPO_ROOT / rel_str).resolve()
        candidate.relative_to(REPO_ROOT.resolve())
        return candidate if candidate.exists() and candidate.is_file() else None
    except Exception:
        return None


def scan_repo() -> dict:
    data_dir = REPO_ROOT / "data"
    cfg_dir = REPO_ROOT / "configs"
    cards = sorted(_rel(p) for p in data_dir.glob("*.json")) if data_dir.exists() else []
    powders = sorted(_rel(p) for p in data_dir.rglob("*powder*.json")) if data_dir.exists() else []
    scan_paths = sorted(_rel(p) for p in data_dir.rglob("*scan_path*.json")) if data_dir.exists() else []
    waveforms = sorted(_rel(p) for p in data_dir.rglob("*.csv")) if data_dir.exists() else []
    configs = sorted(_rel(p) for p in cfg_dir.glob("*.json")) if cfg_dir.exists() else []
    return {
        "repo_root": REPO_ROOT.as_posix(),
        "material_cards": cards,
        "powder_beds": powders,
        "scan_paths": scan_paths,
        "waveforms": waveforms,
        "configs": configs,
        "powder_studio": POWDER_STATE,
    }


def load_powder_preview(rel_str: str) -> dict:
    path = _safe_repo_path(rel_str)
    if path is None:
        return {"error": f"找不到文件: {rel_str}"}
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    particles = raw.get("particles", [])
    max_pts = 3000
    stride = max(1, len(particles) // max_pts) if len(particles) > max_pts else 1
    sampled = particles[::stride]
    pts = [
        {
            "x": float(p.get("x_um", 0.0)),
            "y": float(p.get("y_um", 0.0)),
            "z": float(p.get("z_um", 0.0)),
            "r": float(p.get("r_um", 0.0)),
        }
        for p in sampled
    ]
    domain_um = dict(raw.get("domain_um", {}) or {})
    bounds = {}
    if pts:
        x_min = min(p["x"] - p["r"] for p in pts)
        x_max = max(p["x"] + p["r"] for p in pts)
        y_min = min(p["y"] - p["r"] for p in pts)
        y_max = max(p["y"] + p["r"] for p in pts)
        z_bot = min(p["z"] - p["r"] for p in pts)
        z_top = max(p["z"] + p["r"] for p in pts)
        bounds = {
            "x_min": round(x_min, 2), "x_max": round(x_max, 2),
            "y_min": round(y_min, 2), "y_max": round(y_max, 2),
            "z_bot": round(z_bot, 2), "z_top": round(z_top, 2),
        }
        if not domain_um:
            cmap = raw.get("coordinate_mapping", {}) or {}
            z_sub = float(cmap.get("z_sim_minus_z_flow3d_um", round(z_bot, 1)))
            dx_guess = 6.0
            nx_g = int((x_max + 28.0 + dx_guess - 1e-6) // dx_guess)
            ny_g = int((y_max + 28.0 + dx_guess - 1e-6) // dx_guess)
            # Snap common FLOW-3D S3 box when coordinate_mapping matches
            if "flow3d" in rel_str.lower() or abs(z_sub - 180.0) < 1.0:
                domain_um = {"Lx": 1056.0, "Ly": 480.0, "Lz": 288.0, "z_sub": 180.0, "dx": 6.0, "half_y": False}
            else:
                lz_g = z_top + 48.0
                domain_um = {
                    "Lx": round(nx_g * dx_guess, 1),
                    "Ly": round(ny_g * dx_guess, 1),
                    "Lz": round(math.ceil(lz_g / dx_guess) * dx_guess, 1),
                    "z_sub": round(z_sub, 1),
                    "dx": dx_guess,
                    "half_y": False,
                }
    return {
        "path": rel_str,
        "domain_um": domain_um,
        "bounds_um": bounds,
        "qa_summary": raw.get("qa_summary", {}),
        "total_particles": len(particles),
        "stride": stride,
        "particles": pts,
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/ui.html"):
            body = UI_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/scan":
            self._send_json(scan_repo())
            return
        if parsed.path == "/api/powder":
            qs = parse_qs(parsed.query)
            rel = unquote((qs.get("path") or [""])[0])
            res = load_powder_preview(rel)
            self._send_json(res, status=404 if "error" in res else 200)
            return
        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"JSON 解析失败: {exc}"}, status=400)
            return

        if parsed.path == "/api/save":
            raw_id = str(data.get("case_id", "custom_case")).strip()
            if not raw_id or any(ch in raw_id for ch in ("/", "\\", ".")) or not all(ch.isalnum() or ch in ("_", "-") for ch in raw_id):
                self._send_json({"error": "非法 case_id：仅允许字母、数字、下划线与连字符，禁止包含 '.' 或路径分隔符"}, status=400)
                return
            case_id = raw_id
            files = data.get("files", {})
            if not isinstance(files, dict) or not files:
                self._send_json({"error": "files 不能为空"}, status=400)
                return
            cases_root = (REPO_ROOT / "cases").resolve()
            out_dir = (cases_root / case_id).resolve()
            try:
                out_dir.relative_to(cases_root)
            except ValueError:
                self._send_json({"error": "非法保存路径"}, status=400)
                return
            if out_dir == cases_root:
                self._send_json({"error": "非法 case_id"}, status=400)
                return
            out_dir.mkdir(parents=True, exist_ok=True)
            saved = []
            for fname, content in files.items():
                safe_name = Path(str(fname)).name
                if not safe_name or safe_name in (".", "..") or not safe_name.endswith((".json", ".sh", ".txt")):
                    continue
                target = (out_dir / safe_name).resolve()
                try:
                    target.relative_to(out_dir)
                except ValueError:
                    continue
                if isinstance(content, str):
                    target.write_text(content, encoding="utf-8")
                else:
                    target.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                saved.append(_rel(target))
            self._send_json({"ok": True, "outdir": _rel(out_dir), "saved": saved})
            return

        if parsed.path == "/api/import_powder":
            dx_um = float(data.get("dx_um", 6.0) or 6.0)
            z_sub_um = float(data.get("z_sub_um", 180.0) or 180.0)
            half_y = bool(data.get("half_y", True))
            out_name = str(data.get("name", "") or "")
            res = import_latest_powder_csv(dx_um=dx_um, z_sub_um=z_sub_um, half_y=half_y, out_name=out_name)
            self._send_json(res, status=200 if res.get("ok") else 400)
            return

        if parsed.path == "/api/quit":
            self._send_json({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        self._send_json({"error": "not found"}, status=404)


def main() -> int:
    ap = argparse.ArgumentParser(description="LPBF 4-Interface Case Studio")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--powder-port", type=int, default=POWDER_PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    start_powder_studio(args.powder_port)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), StudioHandler)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"[CaseStudio] Repo: {REPO_ROOT}")
    print(f"[CaseStudio] Serving on {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[CaseStudio] Stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
