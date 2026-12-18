"""Lightweight local HTTP live progress dashboard for the RTX 3060 Ti LPBF simulation.
Zero external dependencies (Python stdlib only). Serves on http://127.0.0.1:8765.
"""
from __future__ import annotations

import csv
import json
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "flow3d_tc4_s3_golden_local_6um"
DIAG_CSV = OUT_DIR / "flow3d_tc4_s3_golden_local_diag.csv"
RUN_LOG = OUT_DIR / "run.log"
VTK_DIR = OUT_DIR / "vtk"
TARGET_US = 3800.0
START_WALL = time.time()


def get_gpu_stats() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "util_pct": float(parts[1]),
            "vram_used_mb": float(parts[2]),
            "vram_total_mb": float(parts[3]),
            "temp_c": float(parts[4]),
            "power_w": float(parts[5]),
        }
    except Exception:
        return {"name": "RTX 3060 Ti", "util_pct": 0, "vram_used_mb": 0, "vram_total_mb": 8192, "temp_c": 0, "power_w": 0}


def get_stage(t_us: float) -> str:
    if t_us < 650.41:
        return f"第 1 道扫描 ({100.0*t_us/650.41:.0f}%)"
    if t_us < 670.41:
        return "折返 1 (Y: -100 → 0 μm)"
    if t_us < 1320.81:
        return f"第 2 道扫描 ({100.0*(t_us-670.41)/650.41:.0f}%)"
    if t_us < 1340.81:
        return "折返 2 (Y: 0 → +100 μm)"
    if t_us < 1991.22:
        return f"第 3 道扫描 ({100.0*(t_us-1340.81)/650.41:.0f}%)"
    if t_us < 3800.0:
        return f"关光冷却凝固 ({100.0*(t_us-1991.22)/1808.78:.0f}%)"
    return "已完成 (3.80 ms)"


def collect_status() -> dict:
    rows = []
    if DIAG_CSV.exists():
        try:
            with DIAG_CSV.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
        except Exception:
            rows = []

    vtks = list(VTK_DIR.glob("frame_*.vtk")) if VTK_DIR.exists() else []
    log_tail = ""
    if RUN_LOG.exists():
        try:
            lines = RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = "\n".join(lines[-22:])
        except Exception:
            pass

    if rows:
        last = rows[-1]
        t_us = float(last["t_us"])
        step = int(float(last["step"]))
        dt_ns = float(last["dt_s"]) * 1e9
        eta_pct = float(last["eta_eff"]) * 100.0
        melt_d = float(last["melt_depth_um"])
        kh_d = float(last["keyhole_depth_um"])
        u_max = float(last["u_max_m_s"])
        u_liq = float(last["u_liquid_max_m_s"])
        div_val = float(last["div_linf"])
        dv_v = float(last["dV_V"])
        t_step_ms = float(last["t_step_s"]) * 1e3
        pcg_it = float(last["pcg_iterations"])
        t_max_k = float(last["T_max_K"])

        # Estimate elapsed & ETA from file mtime vs ctime
        t0_file = DIAG_CSV.stat().st_ctime
        elapsed_s = max(1.0, time.time() - t0_file)
        rate_us_per_min = t_us / (elapsed_s / 60.0) if elapsed_s > 5 else 0.0
        eta_min = (TARGET_US - t_us) / max(rate_us_per_min, 1e-6) if rate_us_per_min > 0.05 else -1.0

        # Downsample series to <= 120 points for fast SVG sparklines
        stride = max(1, len(rows) // 120)
        samp = rows[::stride]
        series = {
            "t_us": [round(float(r["t_us"]), 1) for r in samp],
            "eta": [round(float(r["eta_eff"]) * 100.0, 2) for r in samp],
            "melt_d": [round(float(r["melt_depth_um"]), 1) for r in samp],
            "u_max": [round(float(r["u_max_m_s"]), 1) for r in samp],
            "pcg": [round(float(r["pcg_iterations"]), 1) for r in samp],
        }
    else:
        t_us = 0.0; step = 0; dt_ns = 0.0; eta_pct = 0.0; melt_d = 0.0; kh_d = 0.0
        u_max = 0.0; u_liq = 0.0; div_val = 0.0; dv_v = 0.0; t_step_ms = 0.0; pcg_it = 0.0; t_max_k = 300.0
        elapsed_s = max(1.0, time.time() - START_WALL); rate_us_per_min = 0.0; eta_min = -1.0
        series = {"t_us": [], "eta": [], "melt_d": [], "u_max": [], "pcg": []}

    return {
        "t_us": round(t_us, 2),
        "target_us": TARGET_US,
        "pct": round(min(100.0, 100.0 * t_us / TARGET_US), 2),
        "stage": get_stage(t_us),
        "step": step,
        "dt_ns": round(dt_ns, 1),
        "eta_pct": round(eta_pct, 2),
        "melt_d": round(melt_d, 1),
        "kh_d": round(kh_d, 1),
        "u_max": round(u_max, 2),
        "u_liq": round(u_liq, 2),
        "div": f"{div_val:.2e}",
        "dv_v": f"{dv_v:.2e}",
        "t_step_ms": round(t_step_ms, 1),
        "pcg_it": round(pcg_it, 1),
        "t_max_k": round(t_max_k, 1),
        "vtk_count": len(vtks),
        "elapsed_min": round(elapsed_s / 60.0, 1),
        "rate_us_per_min": round(rate_us_per_min, 2),
        "eta_min": round(eta_min, 1),
        "gpu": get_gpu_stats(),
        "series": series,
        "log_tail": log_tail,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>LPBF RTX 3060 Ti 实时仿真进度看板</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif; background: #0d1117; color: #e6edf3; padding: 20px 24px; }
  .wrap { max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
  .hdr { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #30363d; padding-bottom: 12px; }
  .hdr h1 { font-size: 20px; color: #58a6ff; }
  .pill { background: #1f6feb22; border: 1px solid #388bfd; color: #79c0ff; padding: 4px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600; }
  .prog-card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px 18px; }
  .prog-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
  .prog-stage { font-size: 15px; font-weight: 700; color: #7ee787; }
  .prog-num { font-family: Consolas, monospace; font-size: 14px; color: #c9d1d9; }
  .bar-bg { height: 14px; background: #21262d; border-radius: 7px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #1f6feb, #2ea043); width: 0%; transition: width 0.5s ease; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 13px 15px; }
  .lbl { font-size: 12px; color: #8b949e; }
  .val { font-size: 22px; font-weight: 700; font-family: Consolas, monospace; margin: 4px 0 2px; color: #f0f6fc; }
  .sub { font-size: 11.5px; color: #7ee787; }
  .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .chart-card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px 14px; }
  .chart-title { font-size: 13px; font-weight: 600; color: #c9d1d9; margin-bottom: 6px; display: flex; justify-content: space-between; }
  svg { width: 100%; height: 130px; background: #0d1117; border-radius: 6px; border: 1px solid #21262d; }
  .log-card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px 14px; }
  pre { font-family: Consolas, monospace; font-size: 12px; color: #8b949e; line-height: 1.5; max-height: 220px; overflow-y: auto; white-space: pre-wrap; margin-top: 6px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>LPBF GPU-VOF 三道 S 形全流程实时看板 (GOLDEN 参数)</h1>
    <span class="pill" id="gpuPill">RTX 3060 Ti · 连接中...</span>
  </div>

  <div class="prog-card">
    <div class="prog-top">
      <div class="prog-stage" id="stageTxt">读取中...</div>
      <div class="prog-num" id="progNum">0.0 / 3800.0 us (0.0%)</div>
    </div>
    <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>
    <div style="display:flex; justify-content:space-between; margin-top:8px; font-size:12px; color:#8b949e;">
      <span id="timeLeft">已运行: 0.0 min ｜ 速率: -- us/min ｜ 预计剩余: 计算中...</span>
      <span id="vtkInfo">已写出 VTK 帧: 0 ｜ 每 3 秒自动刷新</span>
    </div>
  </div>

  <div class="grid">
    <div class="card"><div class="lbl">当前步数 / 步长</div><div class="val" id="vStep">0</div><div class="sub" id="sStep">dt = -- ns · -- ms/step</div></div>
    <div class="card"><div class="lbl">有效吸收率 η_eff</div><div class="val" id="vEta">--%</div><div class="sub">FLOW-3D 目标均值: 50.78%</div></div>
    <div class="card"><div class="lbl">熔深 D / 匙孔深 KH</div><div class="val" id="vDepth">-- / --</div><div class="sub" id="sTemp">T_max = -- K</div></div>
    <div class="card"><div class="lbl">不可压散度 / 体积守恒</div><div class="val" id="vDiv">--</div><div class="sub" id="sDv">dV/V = -- · PCG = -- 次</div></div>
  </div>

  <div class="charts">
    <div class="chart-card"><div class="chart-title"><span>有效吸收率 η_eff [%]</span><span id="cEtaVal" style="color:#58a6ff;"></span></div><svg id="svgEta"></svg></div>
    <div class="chart-card"><div class="chart-title"><span>基板以下熔深 D [μm]</span><span id="cDepVal" style="color:#f78166;"></span></div><svg id="svgDep"></svg></div>
  </div>

  <div class="log-card">
    <div class="chart-title"><span>实时求解日志 (run.log 最新 22 行)</span><span id="uInfo" style="color:#7ee787;"></span></div>
    <pre id="logPre">等待日志输出...</pre>
  </div>
</div>
<script>
function drawLine(svgId, xs, ys, color, yMin, yMax, refY) {
  const svg = document.getElementById(svgId);
  const W = 560, H = 130, pad = 12;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  if (!ys || ys.length < 2) { svg.innerHTML = ''; return; }
  const x0 = xs[0], x1 = Math.max(xs[xs.length - 1], x0 + 1);
  let html = '';
  if (refY !== null) {
    const ry = H - pad - ((refY - yMin) / (yMax - yMin)) * (H - 2 * pad);
    html += `<line x1="${pad}" y1="${ry}" x2="${W-pad}" y2="${ry}" stroke="#484f58" stroke-dasharray="4 4" stroke-width="1"/>`;
  }
  const pts = ys.map((y, i) => {
    const px = pad + ((xs[i] - x0) / (x1 - x0)) * (W - 2 * pad);
    const py = H - pad - (Math.max(yMin, Math.min(yMax, y)) - yMin) / (yMax - yMin) * (H - 2 * pad);
    return `${px.toFixed(1)},${py.toFixed(1)}`;
  }).join(' ');
  html += `<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>`;
  svg.innerHTML = html;
}

async function refresh() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('gpuPill').textContent =
      `${d.gpu.name} · 负载 ${d.gpu.util_pct}% · 显存 ${(d.gpu.vram_used_mb/1024).toFixed(2)}/${(d.gpu.vram_total_mb/1024).toFixed(0)} GB · ${d.gpu.temp_c}°C · ${d.gpu.power_w.toFixed(0)}W`;
    document.getElementById('stageTxt').textContent = d.stage;
    document.getElementById('progNum').textContent = `${d.t_us.toFixed(1)} / ${d.target_us.toFixed(0)} μs (${d.pct.toFixed(2)}%)`;
    document.getElementById('barFill').style.width = `${d.pct}%`;
    const etaStr = d.eta_min > 0 ? `${(d.eta_min/60).toFixed(1)} 小时 (${d.eta_min.toFixed(0)} min)` : '计算中...';
    document.getElementById('timeLeft').textContent = `已运行: ${d.elapsed_min} min ｜ 速率: ${d.rate_us_per_min} μs/min ｜ 预计剩余: ${etaStr}`;
    document.getElementById('vtkInfo').textContent = `已写出 VTK 帧: ${d.vtk_count} ｜ 每 3 秒自动刷新`;

    document.getElementById('vStep').textContent = d.step.toLocaleString();
    document.getElementById('sStep').textContent = `dt = ${d.dt_ns} ns · ${d.t_step_ms} ms/step`;
    document.getElementById('vEta').textContent = `${d.eta_pct.toFixed(2)}%`;
    document.getElementById('vDepth').textContent = `${d.melt_d} / ${d.kh_d} μm`;
    document.getElementById('sTemp').textContent = `T_max = ${d.t_max_k} K`;
    document.getElementById('vDiv').textContent = d.div;
    document.getElementById('sDv').textContent = `dV/V = ${d.dv_v} · PCG = ${d.pcg_it} 次`;
    document.getElementById('uInfo').textContent = `u_max = ${d.u_max} m/s · u_liq = ${d.u_liq} m/s`;
    document.getElementById('cEtaVal').textContent = `${d.eta_pct.toFixed(2)}%`;
    document.getElementById('cDepVal').textContent = `${d.melt_d} μm`;
    document.getElementById('logPre').textContent = d.log_tail || '等待日志输出...';

    drawLine('svgEta', d.series.t_us, d.series.eta, '#58a6ff', 30, 70, 50.78);
    drawLine('svgDep', d.series.t_us, d.series.melt_d, '#f78166', 0, 110, 102.0);
  } catch (e) {}
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/api/status":
            body = json.dumps(collect_status(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


if __name__ == "__main__":
    srv = HTTPServer(("127.0.0.1", 8765), Handler)
    print("Dashboard running at http://127.0.0.1:8765", flush=True)
    srv.serve_forever()
