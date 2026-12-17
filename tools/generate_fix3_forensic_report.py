"""Generate a full quantitative forensic analysis figure + standalone HTML report
for Job 2270059 (FIX3) vs Job 2269174 (BASE), covering:
- Liquid velocity percentiles (p50/p90/p95/p99/p99.9/max)
- Residual solid & cold-solid velocity under mushy_C = 1e8 vs 1e10
- 500 us melt depth, keyhole depth, melt width, energy absorptivity
- Pressure distribution across liquid / solid / full domain
- Engineering recommendations for optimal production settings.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_flow3d_benchmark import load_legacy_vtk_structured_points as L


ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _b64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def main() -> int:
    data = json.loads((ROOT / "runs" / "flow3d_tc4_s3_fix3_500us" / "full_forensic_ab.json").read_text(encoding="utf-8"))
    b = data["BASE_2269174"]
    f = data["FIX3_2270059"]

    db = L(ROOT / b["vtk"])
    df = L(ROOT / f["vtk"])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=165)

    # (a) Liquid speed percentile bar chart
    ax = axes[0, 0]
    keys = ["p50", "p90", "p95", "p99", "p999", "max"]
    lbls = ["p50", "p90", "p95", "p99", "p99.9", "max"]
    x = np.arange(len(keys))
    w = 0.36
    vb = [b["liquid_speed_m_s"][k] for k in keys]
    vf = [f["liquid_speed_m_s"][k] for k in keys]
    ax.bar(x - w/2, vb, w, color="#e45756", label="BASE 2269174 (mushy=1e10)")
    ax.bar(x + w/2, vf, w, color="#4c78a8", label="FIX3 2270059 (Fix1+2+3)")
    for i, (bv, fv) in enumerate(zip(vb, vf)):
        ax.text(i - w/2, bv + 0.35, f"{bv:.1f}", ha="center", va="bottom", fontsize=7.5, color="#b91c1c")
        ax.text(i + w/2, fv + 0.35, f"{fv:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("液相速度 |u| [m/s]")
    ax.set_ylim(0, 22.5)
    ax.set_title("(a) 液相金属速度分位 (phi>=0.5 & fl>=0.5)：p99 降 30.6%", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # (b) Solid residual speed (log-scale CCDF / percentiles) — reveals mushy_C=1e8 trade-off!
    ax = axes[0, 1]
    skeys = ["p50", "p90", "p95", "p99", "p999", "max"]
    sb = [b["solid_speed_m_s"][k] for k in skeys]
    sf = [f["solid_speed_m_s"][k] for k in skeys]
    ax.semilogy(x, sb, "o-", color="#e45756", lw=2.0, ms=6, label="BASE (mushy_C = 1e10)")
    ax.semilogy(x, sf, "s-", color="#4c78a8", lw=2.0, ms=6, label="FIX3 (mushy_C = 1e8)")
    ax.axhline(1e-2, color="#f59e0b", ls="--", lw=1.0, label="工程固相警戒线 0.01 m/s")
    for i, (bv, fv) in enumerate(zip(sb, sf)):
        ax.text(i, fv * 1.45, f"{fv:.1e}", ha="center", va="bottom", fontsize=7.2, color="#1d4ed8")
        ax.text(i, bv * 0.55, f"{bv:.1e}", ha="center", va="top", fontsize=7.2, color="#b91c1c")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("固相残余速度 |u| [m/s] (对数坐标)")
    ax.set_ylim(1e-8, 20.0)
    ax.set_title("(b) 固相金属残余速度分位 (fl < 0.01)：mushy_C=1e8 明显偏软", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(True, which="both", alpha=0.2)

    # (c) Pressure distribution (Liquid & Solid & All, p99 / p99.9 / max)
    ax = axes[1, 0]
    p_cats = ["全域 p99.9", "全域 max", "液相 p99", "液相 max", "固相 p99.9", "固相 max"]
    pb = [
        b["pressure_all_kPa"]["p999"], b["pressure_all_kPa"]["max"],
        b["pressure_liq_kPa"]["p99"], b["pressure_liq_kPa"]["max"],
        b["pressure_solid_kPa"]["p999"], b["pressure_solid_kPa"]["max"],
    ]
    pf = [
        f["pressure_all_kPa"]["p999"], f["pressure_all_kPa"]["max"],
        f["pressure_liq_kPa"]["p99"], f["pressure_liq_kPa"]["max"],
        f["pressure_solid_kPa"]["p999"], f["pressure_solid_kPa"]["max"],
    ]
    xp = np.arange(len(p_cats))
    ax.bar(xp - w/2, pb, w, color="#e45756", label="BASE 2269174")
    ax.bar(xp + w/2, pf, w, color="#4c78a8", label="FIX3 2270059")
    for i, (bv, fv) in enumerate(zip(pb, pf)):
        ax.text(i - w/2, bv + 6, f"{bv:.0f}", ha="center", va="bottom", fontsize=7.5, color="#b91c1c")
        ax.text(i + w/2, fv + 6, f"{fv:.0f}", ha="center", va="bottom", fontsize=7.5, color="#1d4ed8")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_cats, fontsize=8.5, rotation=15)
    ax.set_ylabel("压力 [kPa]")
    ax.set_ylim(0, 440)
    ax.set_title("(c) 分区高压尖峰对比：FIX3 全面压降 45%–49%", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # (d) Liquid speed CCDF (tail probability P(|u| > v))
    ax = axes[1, 1]
    for lbl_s, d_vtk, col_s in [("BASE 2269174", db, "#e45756"), ("FIX3 2270059", df, "#4c78a8")]:
        m = (d_vtk["scalars"]["phi"] >= 0.5) & (d_vtk["scalars"]["liquid_fraction"] >= 0.5)
        u_vals = np.sort(d_vtk["scalars"]["speed_m_s"][m])
        ccdf = 1.0 - np.arange(len(u_vals)) / float(max(1, len(u_vals)))
        ax.semilogy(u_vals, ccdf * 100.0, lw=2.0, color=col_s, label=lbl_s)
    ax.axvline(5.0, color="gray", ls=":", lw=1.0)
    ax.axvline(10.0, color="gray", ls="--", lw=1.0)
    ax.set_xlim(0, 20)
    ax.set_ylim(1e-2, 100)
    ax.set_xlabel("液相速度阈值 v [m/s]")
    ax.set_ylabel("超过阈值的液相单元占比 [%]")
    ax.set_title("(d) 液相速度尾部分布 CCDF (>5 m/s 占比从 3.20% 降至 1.25%)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, which="both", alpha=0.2)

    fig.suptitle("Job 2270059 (FIX3) vs Job 2269174 (BASE) — 500 us 全量物理场分位与固相残余取证", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_p = ROOT / "reports" / "fix3_forensic_distributions.png"
    fig.savefig(fig_p, dpi=165)
    plt.close(fig)

    ab_img = ROOT / "reports" / "fix3_vs_base_500us_ab.png"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Job 2270059 (FIX3) 全量数值诊断与性能分析报告</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif; background: #f5f7fa; color: #1f2937; margin: 0; padding: 26px 16px; line-height: 1.65; }}
  .wrap {{ max-width: 1160px; margin: 0 auto; background: #fff; border-radius: 14px; box-shadow: 0 8px 28px rgba(15,23,42,0.08); padding: 32px 38px; }}
  .hero {{ border-bottom: 2px solid #e5e7eb; padding-bottom: 18px; margin-bottom: 22px; }}
  .badge {{ display: inline-block; background: #dbeafe; color: #1d4ed8; font-size: 12px; font-weight: 700; padding: 3px 10px; border-radius: 999px; margin-bottom: 6px; }}
  h1 {{ margin: 4px 0 8px; font-size: 24px; color: #0f172a; }}
  .meta {{ color: #64748b; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 11px; margin: 18px 0 24px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 13px; }}
  .kpi.warn-card {{ background: #fffbeb; border-color: #fcd34d; }}
  .kpi .k-lbl {{ font-size: 11.5px; color: #64748b; }}
  .kpi .k-val {{ font-size: 20px; font-weight: 800; color: #0f172a; margin: 4px 0 2px; }}
  .kpi .k-sub {{ font-size: 11px; color: #059669; font-weight: 600; }}
  .kpi.warn-card .k-sub {{ color: #b45309; }}
  h2 {{ font-size: 17.5px; color: #0f172a; border-left: 4px solid #2563eb; padding-left: 10px; margin: 26px 0 10px; }}
  p {{ margin: 8px 0 11px; font-size: 14px; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 18px; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; }}
  th {{ background: #f1f5f9; color: #0f172a; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #fafcff; }}
  .num {{ font-family: Consolas, monospace; font-weight: 600; }}
  .good {{ color: #059669; font-weight: 700; }}
  .bad {{ color: #dc2626; font-weight: 700; }}
  .fig {{ margin: 16px 0 22px; text-align: center; }}
  .fig img {{ max-width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; }}
  .cap {{ font-size: 12px; color: #64748b; margin-top: 6px; }}
  .box-ok {{ background: #ecfdf5; border-left: 4px solid #10b981; padding: 12px 15px; border-radius: 6px; font-size: 13.5px; color: #065f46; margin: 12px 0; }}
  .box-warn {{ background: #fef2f2; border-left: 4px solid #ef4444; padding: 12px 15px; border-radius: 6px; font-size: 13.5px; color: #991b1b; margin: 12px 0; }}
  .box-rec {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 15px; border-radius: 6px; font-size: 13.5px; color: #1e3a8a; margin: 12px 0; }}
  footer {{ margin-top: 30px; padding-top: 14px; border-top: 1px solid #e5e7eb; font-size: 12px; color: #94a3b8; display: flex; justify-content: space-between; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div class="badge">A/B 源码修复定量取证 · Commit dac8aee · 0 → 500 μs</div>
    <h1>Job 2270059 (FIX3) 全量速度分位、熔深形貌与固相残余速度分析报告</h1>
    <div class="meta">对照基准：Job 2269174 (BASE) ｜ 同粉床 (918 颗滚动沉降 TC4) ｜ 176×80×48 (dx = 6 μm) ｜ NVIDIA A800 80GB</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="k-lbl">液相速度 p99</div><div class="k-val">5.33 m/s</div><div class="k-sub">较 BASE (7.69) 降 30.6%</div></div>
    <div class="kpi"><div class="k-lbl">液相 &gt;5 m/s 占比</div><div class="k-val">1.25%</div><div class="k-sub">较 BASE (3.20%) 降 60.9%</div></div>
    <div class="kpi"><div class="k-lbl">全域压力 p99.9 / max</div><div class="k-val">35 / 213 kPa</div><div class="k-sub">较 BASE 压降 49% / 45%</div></div>
    <div class="kpi"><div class="k-lbl">500 μs 熔深 / 匙孔</div><div class="k-val">57.0 / 51.5 μm</div><div class="k-sub">熔深完全一致 · 提速 1.53×</div></div>
    <div class="kpi warn-card"><div class="k-lbl">固相残余 p99.9 (1e8)</div><div class="k-val">0.081 m/s</div><div class="k-sub">较 1e10 抬头 21×，建议调至 1e9</div></div>
  </div>

  <h2>1. 液相速度分位（phi ≥ 0.5 且 fl ≥ 0.5）深度剖析</h2>
  <p>Fix 1（跨界面密度比门控动量对流）与 Fix 2（GFM 低 φ 气相侧平滑毛细门控）显著清除了由轻气相伪射流灌入液相所诱发的异常高速尾分布，同时保持熔池主体对流与 Marangoni 环流物理特征不变：</p>
  <table>
    <thead><tr><th>分区 / 指标</th><th>BASE 2269174 (修复前)</th><th>FIX3 2270059 (修复后)</th><th>变化幅度</th></tr></thead>
    <tbody>
      <tr><td>液相中位速度 p50</td><td class="num">0.764 m/s</td><td class="num">0.572 m/s</td><td class="num good">-25.1%</td></tr>
      <tr><td>液相 p90 / p95</td><td class="num">3.027 / 4.223 m/s</td><td class="num">2.338 / 3.177 m/s</td><td class="num good">-22.8% / -24.8%</td></tr>
      <tr><td><b>液相 p99</b></td><td class="num"><b>7.689 m/s</b></td><td class="num"><b>5.335 m/s</b></td><td class="num good">-30.6%</td></tr>
      <tr><td><b>液相 p99.9</b></td><td class="num"><b>13.990 m/s</b></td><td class="num"><b>12.199 m/s</b></td><td class="num good">-12.8%</td></tr>
      <tr><td>液相 max（单点极端）</td><td class="num">19.130 m/s</td><td class="num">19.423 m/s</td><td class="num">+1.5%（单格局部）</td></tr>
      <tr><td>液相 |u| &gt; 5 m/s 单元占比</td><td class="num">3.195%</td><td class="num">1.249%</td><td class="num good">-60.9%</td></tr>
      <tr><td>液相 |u| &gt; 10 m/s 单元占比</td><td class="num">0.468%</td><td class="num">0.214%</td><td class="num good">-54.3%</td></tr>
      <tr><td>气相界面带 (0.05≤φ&lt;0.5) p99</td><td class="num">4.942 m/s</td><td class="num">3.492 m/s</td><td class="num good">-29.3%</td></tr>
      <tr><td>纯气相 (φ&lt;0.05) p99 / max</td><td class="num">5.216 / 46.49 m/s</td><td class="num">3.482 / 33.46 m/s</td><td class="num good">-33.2% / -28.0%</td></tr>
    </tbody>
  </table>

  <h2>2. 固相与糊状区残余速度取证（mushy_C = 1e8 vs 1e10 关键发现）</h2>
  <p>为了量化验证将 Darcy 常数 <code>mushy_C</code> 从 <code>1e10</code> 降至 <code>1e8</code> 是否引入固相伪渗流，我们对末帧全部 <b>46.6 万个固相金属单元（fl &lt; 0.01）</b>、<b>45.2 万个冷固相单元（T &lt; 1500 K）</b> 及 <b>糊状区（0.01 ≤ fl &lt; 0.5）</b> 提取了完整分位：</p>
  <table>
    <thead><tr><th>金属相区</th><th>指标</th><th>BASE (mushy_C = 1e10)</th><th>FIX3 (mushy_C = 1e8)</th><th>倍数变化</th></tr></thead>
    <tbody>
      <tr><td rowspan="4"><b>全域固相</b><br>(φ≥0.5, fl&lt;0.01)</td><td>p50（中位）</td><td class="num">9.36 × 10⁻⁸ m/s</td><td class="num">9.86 × 10⁻⁶ m/s</td><td class="num">105×（仍极小）</td></tr>
      <tr><td>p99</td><td class="num">7.24 × 10⁻⁵ m/s</td><td class="num">1.76 × 10⁻³ m/s</td><td class="num">24×（~1.8 mm/s）</td></tr>
      <tr><td><b>p99.9</b></td><td class="num">3.92 × 10⁻³ m/s</td><td class="num"><b>8.12 × 10⁻² m/s</b></td><td class="num bad">20.7×（偏大！）</td></tr>
      <tr><td><b>max（三相交界单点）</b></td><td class="num">0.476 m/s</td><td class="num"><b>2.862 m/s</b></td><td class="num bad">6.0×（明显偏软）</td></tr>
      <tr><td rowspan="2"><b>冷固相</b><br>(φ≥0.5, T&lt;1500 K)</td><td>p99 / p99.9</td><td class="num">3.95e-5 / 1.69e-3 m/s</td><td class="num">1.05e-3 / 4.54e-2 m/s</td><td class="num bad">26× / 27×</td></tr>
      <tr><td>max</td><td class="num">0.219 m/s</td><td class="num"><b>2.230 m/s</b></td><td class="num bad">10.2×</td></tr>
      <tr><td><b>糊状区</b> (0.01≤fl&lt;0.5)</td><td>p50 / p99 / max</td><td class="num">0.001 / 0.79 / 2.61 m/s</td><td class="num">0.067 / 2.33 / 7.56 m/s</td><td class="num bad">阻尼偏弱 3×</td></tr>
    </tbody>
  </table>
  <div class="box-warn">
    <b>根因定量解释：</b>当 <code>mushy_C = 1e8, mushy_eps = 1e-4</code> 时，<code>β_solid = 10¹² kg/(m³·s)</code>，在 <code>dt ≈ 65 ns</code> 下隐式附加密度 <code>dt·β_solid ≈ 6.5×10⁴ kg/m³</code>（仅为液态密度 4120 的 <b>15.8 倍</b>）。在匙孔前沿陡峭压力梯度 <code>∇P ≈ 200 kPa / 6 μm ≈ 3.3×10¹⁰ Pa/m</code> 作用下，Darcy 残余渗速 <code>u ≈ ∇P / β_solid ≈ 0.03–0.08 m/s</code>，叠加局部半面平均与 <code>rtol = 1e-9</code> 松弛，导致固相极端单点抬头至 2.2–2.9 m/s。因此 <b>1e8 略微过软，最优甜点应取 <code>mushy_C = 1e9</code>（β_solid = 10¹³）</b>。
  </div>

  <h2>3. 500 μs 熔池几何、能量吸收与性能总表</h2>
  <table>
    <thead><tr><th>指标（0 → 500 μs 区间）</th><th>BASE 2269174</th><th>FIX3 2270059</th><th>对比结论</th></tr></thead>
    <tbody>
      <tr><td>基板以下熔深 D（峰值 / 末态）</td><td class="num">57.0 / 57.0 μm</td><td class="num">57.0 / 57.0 μm</td><td class="num good">完全一致 (0.0 μm 差)</td></tr>
      <tr><td>匙孔/表面凹陷深 KH（峰值 / 末态）</td><td class="num">49.63 / 49.05 μm</td><td class="num">52.29 / 51.51 μm</td><td class="num">一致 (+2.5 μm，&lt;0.5 格)</td></tr>
      <tr><td>熔池最大宽 / 末态宽 W</td><td class="num">180.0 / 174.0 μm</td><td class="num">186.0 / 174.0 μm</td><td class="num good">末态完全一致</td></tr>
      <tr><td>液相单元数 (phi≥0.5 &amp; fl≥0.5)</td><td class="num">9,609 格</td><td class="num">8,409 格</td><td class="num">因伪射流热对流减弱略收窄</td></tr>
      <tr><td>能量积分有效吸收率 η_eff</td><td class="num">52.63%</td><td class="num">51.60%</td><td class="num good">更贴近 FLOW-3D (50.78%)</td></tr>
      <tr><td>多次反射能量占比</td><td class="num">40.76%</td><td class="num">39.67%</td><td class="num good">与 FLOW-3D (40.92%) 吻合</td></tr>
      <tr><td>全域压力 p99.9 / max</td><td class="num">69.1 / 387.2 kPa</td><td class="num">35.2 / 213.2 kPa</td><td class="num good">-49.0% / -44.9%</td></tr>
      <tr><td>液相压力 p99 / max</td><td class="num">138.8 / 387.2 kPa</td><td class="num">76.8 / 202.8 kPa</td><td class="num good">-44.6% / -47.6%</td></tr>
      <tr><td>固相压力渗入 p99 / p99.9</td><td class="num">5.72 / 43.98 kPa</td><td class="num">1.80 / 23.94 kPa</td><td class="num good">-68.6% / -45.6%</td></tr>
      <tr><td>MG-PCG 平均迭代 / 投影耗时</td><td class="num">127.2 次 / 203.2 ms</td><td class="num">89.2 次 / 141.4 ms</td><td class="num good">-29.9% / -30.4%</td></tr>
      <tr><td>总步数 / 500 μs 墙钟耗时</td><td class="num">8,200 步 / ~37 min</td><td class="num">7,702 步 / 24m 23s</td><td class="num good">提速 1.53×</td></tr>
      <tr><td>最大不可压散度 div_max</td><td class="num">1.54 × 10⁻⁶ (rtol=1e-12)</td><td class="num">2.18 × 10⁻³ (rtol=1e-9)</td><td class="num bad">需回调 rtol=1e-11</td></tr>
      <tr><td>最大体积守恒漂移 dV/V</td><td class="num">1.83 × 10⁻¹⁵</td><td class="num">1.71 × 10⁻¹⁵</td><td class="num good">机器精度级守恒</td></tr>
    </tbody>
  </table>

  <h2>4. 分位分布与空间场 A/B 对比图</h2>
  <div class="fig">
    <img src="{_b64(fig_p)}" alt="分位分布对比图"/>
    <div class="cap">图 1　(a) 液相速度分位（p99 降 30.6%）；(b) 固相残余速度对数分位（揭示 mushy_C=1e8 偏软）；(c) 分区高压尖峰全面压降 45%–49%；(d) 液相速度尾部分布 CCDF。</div>
  </div>
  <div class="fig">
    <img src="{_b64(ab_img)}" alt="空间场A/B对比图"/>
    <div class="cap">图 2　Y = -99 μm 纵剖面压力场、速度场及 0→500 μs PCG 迭代与最大流速时序 A/B 对照。</div>
  </div>

  <h2>5. 生产级最优参数定型建议</h2>
  <div class="box-rec">
    基于本轮全量取证，下一阶段正式多道粉床算例（含 <code>PowderBedStudio</code> 7,940 颗真 DEM 粉床或 4 μm 细网格）推荐锁定以下「黄金组合」：<br/>
    1. <b>保留 Fix 1 + Fix 2 + viscous_warp 修复</b>：<code>LPBF_ADVECT_RHO_GATE=1</code> + <code>LPBF_GFM_LOWPHI_GATE=1</code>（实证液相 p99 降 30.6%、压力尖峰降 45–49%、吸收率与熔深 100% 保真）；<br/>
    2. <b>将 <code>LPBF_MUSHY_C</code> 从 <code>1e8</code> 回调至 <code>1e9</code></b>（<code>β_solid = 10¹³</code>，把固相残余 p99.9 压回 <code>&lt; 0.008 m/s</code>、消除糊状区偏软，同时比 <code>1e10</code> 仍改善 10 倍条件数）；<br/>
    3. <b>将 <code>--projection-rtol</code> 从 <code>1e-9</code> 回调至 <code>1e-11</code></b>（兼顾 <code>div &lt; 1e-5</code> 严格不可压与 PCG 提速）。
  </div>

  <footer>
    <span>LPBF-GPU-CFD-VOF · Commit dac8aee 全量数值诊断报告</span>
    <span>Job 2270059 vs Job 2269174 · 2026-12-17</span>
  </footer>
</div>
</body>
</html>
"""
    out_html = ROOT / "reports" / "FIX3_2270059_Full_Forensic_Report_20261217.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"SUCCESS: Wrote {fig_p} and {out_html} ({out_html.stat().st_size/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
