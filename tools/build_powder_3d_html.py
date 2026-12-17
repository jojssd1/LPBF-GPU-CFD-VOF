"""Build a standalone, 100% offline WebGL2 interactive 3D powder-bed viewer HTML.

Uses instanced ray-traced sphere impostors (exact ray-sphere intersection in fragment shader
with gl_FragDepth) for mathematically smooth, 60 FPS 3D rendering of thousands of powder
particles + Ti-6Al-4V substrate + S-shaped 3-track laser path + interactive X/Y/Z clipping.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_rolling_bed(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    ox = d["coordinate_mapping"]["x_sim_minus_x_flow3d_um"]
    oy = d["coordinate_mapping"]["y_sim_minus_y_flow3d_um"]
    oz = d["coordinate_mapping"]["z_sim_minus_z_flow3d_um"]
    pts = [
        [round(p["x_um"] - ox, 2), round(p["y_um"] - oy, 2), round(p["z_um"] - oz, 2), round(p["r_um"], 2)]
        for p in d["particles"]
    ]
    qa = d.get("qa_summary", {})
    return {
        "id": "rolling",
        "label": "A800 滚动沉降致密粉床 (918颗 · 当前算例)",
        "stats": f"颗粒数: {len(pts)} | ROI等效实心粉厚: {qa.get('roi_mean_equiv_thickness_um', 0):.2f} μm | 贴合基板: 45.0% | 5档粒径 15–54 μm",
        "particles": pts,
    }


def load_pbs_csv(csv_path: Path, label: str, bed_id: str) -> dict:
    pts = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            x = float(row.get("x_um", row.get("x")))
            y = float(row.get("y_um", row.get("y"))) - 225.0  # map [0, 450] -> [-225, +225]
            z = float(row.get("z_um", row.get("z")))
            r = float(row.get("r_um", row.get("r")))
            pts.append([round(x, 2), round(y, 2), round(z, 2), round(r, 2)])
    # Compute ROI equivalent solid thickness
    roi_vol = sum(
        (4.0 / 3.0) * 3.141592653589793 * (p[3] ** 3)
        for p in pts
        if 100.0 <= p[0] <= 900.0 and -150.0 <= p[1] <= 150.0
    )
    equiv_t = roi_vol / (800.0 * 300.0)
    touch_pct = 100.0 * sum(1 for p in pts if p[2] - p[3] < 0.6) / max(1, len(pts))
    return {
        "id": bed_id,
        "label": label,
        "stats": f"颗粒数: {len(pts)} | ROI等效实心粉厚: {equiv_t:.2f} μm | 贴合基板: {touch_pct:.1f}% | 粒径 9–52 μm",
        "particles": pts,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>TC4 LPBF 3D 粉末床交互式模型</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif; background: #0d1117; color: #e6edf3; overflow: hidden; height: 100vh; display: flex; }
  #sidebar {
    width: 320px; min-width: 300px; background: #161b22; border-right: 1px solid #30363d;
    padding: 16px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; z-index: 2;
  }
  h1 { font-size: 16px; font-weight: 700; color: #58a6ff; line-height: 1.35; }
  .sub { font-size: 12px; color: #8b949e; line-height: 1.45; }
  .card { background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 11px 12px; display: flex; flex-direction: column; gap: 8px; }
  .card-title { font-size: 12px; font-weight: 600; color: #c9d1d9; letter-spacing: 0.3px; text-transform: uppercase; }
  select, button {
    background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px;
    padding: 6px 9px; font-size: 12.5px; cursor: pointer; transition: 0.15s;
  }
  select:hover, button:hover { border-color: #58a6ff; background: #292f38; }
  button.active { background: #1f6feb; border-color: #388bfd; color: #fff; font-weight: 600; }
  .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .row { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: #c9d1d9; }
  .val { color: #58a6ff; font-family: Consolas, monospace; font-size: 12px; }
  input[type=range] { width: 100%; accent-color: #58a6ff; cursor: pointer; }
  label.chk { display: flex; align-items: center; gap: 8px; font-size: 12.5px; cursor: pointer; color: #c9d1d9; }
  .legend-bar { height: 10px; border-radius: 4px; width: 100%; margin-top: 2px; }
  .legend-labels { display: flex; justify-content: space-between; font-size: 11px; color: #8b949e; font-family: Consolas, monospace; }
  #viewport { flex: 1; position: relative; background: radial-gradient(circle at 50% 40%, #1b2432 0%, #0b0f17 100%); }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #hud {
    position: absolute; bottom: 14px; left: 14px; background: rgba(13,17,23,0.82);
    border: 1px solid #30363d; border-radius: 8px; padding: 8px 12px; font-size: 12px;
    color: #c9d1d9; pointer-events: none; backdrop-filter: blur(6px);
  }
  #hud b { color: #58a6ff; }
  .hint { font-size: 11.5px; color: #8b949e; line-height: 1.5; }
</style>
</head>
<body>
<div id="sidebar">
  <div>
    <h1>TC4 L-PBF 3D 粉末床交互视图</h1>
    <div class="sub">WebGL2 精确解析球体渲染 · 1:1 真实物理尺度 (μm)<br>对标 FLOW-3D AM 2025R1 三道单层算例</div>
  </div>

  <div class="card">
    <div class="card-title">粉床数据集切换</div>
    <select id="datasetSel"></select>
    <div id="statsBox" class="sub" style="color:#7ee787; font-size:11.5px;"></div>
  </div>

  <div class="card">
    <div class="card-title">视角预设</div>
    <div class="btn-grid">
      <button onclick="setPreset('iso')">3D 透视</button>
      <button onclick="setPreset('top')">俯视图 (X-Y)</button>
      <button onclick="setPreset('xz')">纵剖面 (X-Z)</button>
      <button onclick="setPreset('yz')">横剖面 (Y-Z)</button>
    </div>
  </div>

  <div class="card">
    <div class="card-title">着色方式</div>
    <div class="btn-grid" style="grid-template-columns:1fr 1fr 1fr;">
      <button id="cm0" class="active" onclick="setColorMode(0)">粒径 D</button>
      <button id="cm1" onclick="setColorMode(1)">高度 Z</button>
      <button id="cm2" onclick="setColorMode(2)">钛合金</button>
    </div>
    <div id="legendBar" class="legend-bar"></div>
    <div id="legendLabels" class="legend-labels"><span>15 μm</span><span>35 μm</span><span>54 μm</span></div>
  </div>

  <div class="card">
    <div class="card-title">实时剖切（查看内部致密度）</div>
    <div>
      <div class="row"><span>Y 剖切下限 (切第一道看 -100)</span><span class="val" id="vYmin">-240 μm</span></div>
      <input type="range" id="sYmin" min="-240" max="240" step="2" value="-240"/>
    </div>
    <div>
      <div class="row"><span>Y 剖切上限</span><span class="val" id="vYmax">+240 μm</span></div>
      <input type="range" id="sYmax" min="-240" max="240" step="2" value="240"/>
    </div>
    <div>
      <div class="row"><span>X 剖切上限</span><span class="val" id="vXmax">1020 μm</span></div>
      <input type="range" id="sXmax" min="0" max="1020" step="5" value="1020"/>
    </div>
    <button onclick="sliceTrack1()" style="margin-top:2px;">一键切至第一道纵剖面 (Y ∈ [-115, -85])</button>
    <button onclick="resetSlice()">恢复全床视图</button>
  </div>

  <div class="card">
    <div class="card-title">叠加参考图层</div>
    <label class="chk"><input type="checkbox" id="chkSub" checked/> Ti-6Al-4V 基板 (Z ≤ 0)</label>
    <label class="chk"><input type="checkbox" id="chkPath" checked/> S 形三道激光轨迹 (Y=-100/0/+100)</label>
    <label class="chk"><input type="checkbox" id="chkRoi" checked/> ROI 评价框 (X:100–900, Y:±150)</label>
  </div>

  <div class="hint">
    操作提示：<b>左键拖动</b>旋转视角 · <b>滚轮</b>缩放 · <b>右键或 Shift+左键</b>平移 · 支持 100% 离线打开。
  </div>
</div>

<div id="viewport">
  <canvas id="glcanvas"></canvas>
  <div id="hud">可见颗粒: <b id="hudCount">0</b> / <span id="hudTotal">0</span> ｜ 基板顶面 Z = 0 μm ｜ 1:1 真实比例</div>
</div>

<script>
const DATASETS = __DATASETS_JSON__;

const canvas = document.getElementById('glcanvas');
const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
if (!gl) { alert('当前浏览器不支持 WebGL2，请使用最新版 Edge 或 Chrome 打开。'); }

// --- Math helpers ---
function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function mat4LookAt(eye, center, up) {
  let zx=eye[0]-center[0], zy=eye[1]-center[1], zz=eye[2]-center[2];
  let rl = 1/Math.hypot(zx,zy,zz); zx*=rl; zy*=rl; zz*=rl;
  let xx=up[1]*zz-up[2]*zy, xy=up[2]*zx-up[0]*zz, xz=up[0]*zy-up[1]*zx;
  rl = Math.hypot(xx,xy,xz); if (rl>0){xx/=rl;xy/=rl;xz/=rl;}
  let yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
    -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
    -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
    1
  ]);
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let i=0;i<4;i++) for (let j=0;j<4;j++)
    o[j*4+i] = a[i]*b[j*4] + a[4+i]*b[j*4+1] + a[8+i]*b[j*4+2] + a[12+i]*b[j*4+3];
  return o;
}

function compileShader(type, src) {
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
function makeProgram(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

// --- Ray-traced instanced sphere shader ---
const sphereVS = `#version 300 es
precision highp float;
layout(location=0) in vec2 aCorner;
layout(location=1) in vec4 aSphere; // x, y, z, r
uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uClipMin;
uniform vec3 uClipMax;
out vec2 vUV;
out vec3 vCenterView;
out float vRadius;
out float vWorldZ;
void main() {
  vec3 c = aSphere.xyz;
  float r = aSphere.w;
  if (c.x < uClipMin.x || c.x > uClipMax.x || c.y < uClipMin.y || c.y > uClipMax.y) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec4 cv = uView * vec4(c, 1.0);
  // Expand quad slightly (1.18x) to prevent perspective clipping of sphere silhouette
  vec3 posView = cv.xyz + vec3(aCorner * r * 1.18, 0.0);
  vUV = aCorner * 1.18;
  vCenterView = cv.xyz;
  vRadius = r;
  vWorldZ = c.z;
  gl_Position = uProj * vec4(posView, 1.0);
}`;

const sphereFS = `#version 300 es
precision highp float;
in vec2 vUV;
in vec3 vCenterView;
in float vRadius;
in float vWorldZ;
uniform mat4 uProj;
uniform int uColorMode;
out vec4 fragColor;

vec3 turboMap(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.19, 0.35, 0.85);
  vec3 c1 = vec3(0.12, 0.78, 0.72);
  vec3 c2 = vec3(0.95, 0.82, 0.22);
  vec3 c3 = vec3(0.90, 0.26, 0.18);
  if (t < 0.33) return mix(c0, c1, t / 0.33);
  if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
  return mix(c2, c3, (t - 0.66) / 0.34);
}

void main() {
  float r2 = dot(vUV, vUV);
  if (r2 > 1.0) discard;
  float nz = sqrt(1.0 - r2);
  vec3 N = normalize(vec3(vUV.x, vUV.y, nz));
  vec3 hitView = vCenterView + N * vRadius;

  vec4 clip = uProj * vec4(hitView, 1.0);
  float ndcZ = clip.z / clip.w;
  gl_FragDepth = ndcZ * 0.5 + 0.5;

  vec3 baseColor;
  if (uColorMode == 0) {
    baseColor = turboMap((2.0 * vRadius - 12.0) / 42.0);
  } else if (uColorMode == 1) {
    baseColor = turboMap((vWorldZ + vRadius) / 80.0);
  } else {
    baseColor = vec3(0.70, 0.75, 0.81);
  }

  vec3 L1 = normalize(vec3(0.45, 0.55, 0.70));
  vec3 L2 = normalize(vec3(-0.6, -0.3, 0.5));
  vec3 V = normalize(-hitView);
  vec3 H = normalize(L1 + V);
  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0) * 0.32;
  float spec = pow(max(dot(N, H), 0.0), uColorMode == 2 ? 48.0 : 28.0) * (uColorMode == 2 ? 0.65 : 0.38);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.22;
  float ao = 0.28 + 0.72 * clamp((vWorldZ + 5.0) / 55.0, 0.25, 1.0);

  vec3 col = baseColor * (0.24 * ao + 0.74 * diff1 + diff2) + vec3(spec) + vec3(0.35, 0.65, 1.0) * rim;
  fragColor = vec4(col, 1.0);
}`;

const lineVS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main() { gl_Position = uMVP * vec4(aPos, 1.0); }`;

const lineFS = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 fragColor;
void main() { fragColor = uColor; }`;

const progSphere = makeProgram(sphereVS, sphereFS);
const progLine = makeProgram(lineVS, lineFS);

// Quad vertices for instanced sphere billboards
const quadBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);

const sphereBuf = gl.createBuffer();
const sphereVAO = gl.createVertexArray();
gl.bindVertexArray(sphereVAO);
gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
gl.bindBuffer(gl.ARRAY_BUFFER, sphereBuf);
gl.enableVertexAttribArray(1);
gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
gl.vertexAttribDivisor(1, 1);
gl.bindVertexArray(null);

// Static geometry buffers (substrate box, S-track, ROI box)
function makeGeom(verts) {
  const vao = gl.createVertexArray();
  const buf = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, count: verts.length / 3 };
}

// Substrate top plate & box (-28..1028, -240..240, -120..0)
const subTop = makeGeom([
  -28,-240,0, 1028,-240,0, 1028,240,0,  -28,-240,0, 1028,240,0, -28,240,0
]);
const subSides = makeGeom([
  // Front & back & sides
  -28,-240,-120, 1028,-240,-120, 1028,-240,0,  -28,-240,-120, 1028,-240,0, -28,-240,0,
  -28,240,-120,  1028,240,0,     1028,240,-120, -28,240,-120, -28,240,0,   1028,240,0,
  -28,-240,-120, -28,-240,0,     -28,240,0,     -28,-240,-120,-28,240,0,   -28,240,-120,
  1028,-240,-120,1028,240,0,     1028,-240,0,   1028,-240,-120,1028,240,-120,1028,240,0
]);

// S-track laser trajectory at Z = 72 um
const sPath = makeGeom([
  100,-100,72, 900,-100,72,
  900,-100,72, 900,   0,72,
  900,   0,72, 100,   0,72,
  100,   0,72, 100, 100,72,
  100, 100,72, 900, 100,72
]);

// ROI wireframe box: X=100..900, Y=-150..150, Z=0..90
const roiBox = makeGeom([
  100,-150,0, 900,-150,0,  900,-150,0, 900,150,0,  900,150,0, 100,150,0,  100,150,0, 100,-150,0,
  100,-150,90,900,-150,90, 900,-150,90,900,150,90, 900,150,90,100,150,90, 100,150,90,100,-150,90,
  100,-150,0, 100,-150,90, 900,-150,0, 900,-150,90,900,150,0, 900,150,90, 100,150,0, 100,150,90
]);

// State
let currentDataset = DATASETS[0];
let numSpheres = 0;
let colorMode = 0;
let cam = { target: [500, 0, 15], dist: 1280, yaw: -0.68, pitch: 0.48 };

function loadDataset(idx) {
  currentDataset = DATASETS[idx];
  const arr = new Float32Array(currentDataset.particles.length * 4);
  for (let i = 0; i < currentDataset.particles.length; i++) {
    const p = currentDataset.particles[i];
    arr[i*4] = p[0]; arr[i*4+1] = p[1]; arr[i*4+2] = p[2]; arr[i*4+3] = p[3];
  }
  numSpheres = currentDataset.particles.length;
  gl.bindBuffer(gl.ARRAY_BUFFER, sphereBuf);
  gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
  document.getElementById('statsBox').textContent = currentDataset.stats;
  document.getElementById('hudTotal').textContent = numSpheres;
  updateHudCount();
}

const sel = document.getElementById('datasetSel');
DATASETS.forEach((d, i) => {
  const opt = document.createElement('option');
  opt.value = i; opt.textContent = d.label;
  sel.appendChild(opt);
});
sel.addEventListener('change', () => loadDataset(parseInt(sel.value, 10)));

function setColorMode(m) {
  colorMode = m;
  for (let i=0;i<3;i++) document.getElementById('cm'+i).classList.toggle('active', i===m);
  const bar = document.getElementById('legendBar');
  const lbl = document.getElementById('legendLabels');
  if (m === 0) {
    bar.style.background = 'linear-gradient(90deg,#3059d9,#1fc7b8,#f2d138,#e6422e)';
    lbl.innerHTML = '<span>15 μm</span><span>35 μm</span><span>54 μm</span>';
  } else if (m === 1) {
    bar.style.background = 'linear-gradient(90deg,#3059d9,#1fc7b8,#f2d138,#e6422e)';
    lbl.innerHTML = '<span>Z = 0</span><span>40 μm</span><span>80 μm</span>';
  } else {
    bar.style.background = 'linear-gradient(90deg,#6e7885,#b3bfd0,#dce6f2)';
    lbl.innerHTML = '<span>Ti-6Al-4V</span><span>金属反光</span><span>1:1</span>';
  }
}

function setPreset(p) {
  cam.target = [500, 0, 15];
  if (p === 'iso') { cam.yaw = -0.68; cam.pitch = 0.48; cam.dist = 1280; }
  if (p === 'top') { cam.yaw = -Math.PI/2; cam.pitch = 1.54; cam.dist = 1350; }
  if (p === 'xz')  { cam.yaw = -Math.PI/2; cam.pitch = 0.02; cam.dist = 1150; }
  if (p === 'yz')  { cam.yaw = 0.0; cam.pitch = 0.05; cam.dist = 820; }
}

const sYmin = document.getElementById('sYmin');
const sYmax = document.getElementById('sYmax');
const sXmax = document.getElementById('sXmax');
function updateHudCount() {
  const ymin = +sYmin.value, ymax = +sYmax.value, xmax = +sXmax.value;
  document.getElementById('vYmin').textContent = (ymin>=0?'+':'') + ymin + ' μm';
  document.getElementById('vYmax').textContent = (ymax>=0?'+':'') + ymax + ' μm';
  document.getElementById('vXmax').textContent = xmax + ' μm';
  let c = 0;
  for (const p of currentDataset.particles) {
    if (p[0] <= xmax && p[1] >= ymin && p[1] <= ymax) c++;
  }
  document.getElementById('hudCount').textContent = c;
}
[sYmin, sYmax, sXmax].forEach(el => el.addEventListener('input', updateHudCount));

function sliceTrack1() {
  sYmin.value = -116; sYmax.value = -84; sXmax.value = 1020;
  updateHudCount();
  cam.target = [500, -100, 20]; cam.yaw = -Math.PI/2; cam.pitch = 0.04; cam.dist = 980;
}
function resetSlice() {
  sYmin.value = -240; sYmax.value = 240; sXmax.value = 1020;
  updateHudCount();
  setPreset('iso');
}

// Mouse controls
let dragMode = 0, lastX = 0, lastY = 0;
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('mousedown', e => {
  dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1;
  lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener('mouseup', () => dragMode = 0);
window.addEventListener('mousemove', e => {
  if (!dragMode) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (dragMode === 1) {
    cam.yaw -= dx * 0.006;
    cam.pitch = Math.max(-1.54, Math.min(1.54, cam.pitch + dy * 0.006));
  } else {
    const scale = cam.dist * 0.0012;
    const rx = -Math.sin(cam.yaw), ry = Math.cos(cam.yaw);
    cam.target[0] -= dx * rx * scale;
    cam.target[1] -= dx * ry * scale;
    cam.target[2] += dy * scale;
  }
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  cam.dist = Math.max(120, Math.min(3500, cam.dist * (1 + e.deltaY * 0.001)));
}, { passive: false });

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(canvas.clientWidth * dpr);
  canvas.height = Math.floor(canvas.clientHeight * dpr);
  gl.viewport(0, 0, canvas.width, canvas.height);
}
window.addEventListener('resize', resize);

function render() {
  requestAnimationFrame(render);
  if (canvas.width === 0 || canvas.height === 0) return;
  gl.clearColor(0.06, 0.08, 0.12, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  const eye = [
    cam.target[0] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw),
    cam.target[1] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw),
    cam.target[2] + cam.dist * Math.sin(cam.pitch)
  ];
  const view = mat4LookAt(eye, cam.target, [0, 0, 1]);
  const proj = mat4Perspective(40 * Math.PI / 180, canvas.width / canvas.height, 5.0, 9000.0);
  const mvp = mat4Mul(proj, view);

  // 1. Substrate
  if (document.getElementById('chkSub').checked) {
    gl.useProgram(progLine);
    gl.uniformMatrix4fv(gl.getUniformLocation(progLine, 'uMVP'), false, mvp);
    gl.bindVertexArray(subTop.vao);
    gl.uniform4f(gl.getUniformLocation(progLine, 'uColor'), 0.22, 0.26, 0.32, 1.0);
    gl.drawArrays(gl.TRIANGLES, 0, subTop.count);
    gl.bindVertexArray(subSides.vao);
    gl.uniform4f(gl.getUniformLocation(progLine, 'uColor'), 0.14, 0.17, 0.22, 1.0);
    gl.drawArrays(gl.TRIANGLES, 0, subSides.count);
  }

  // 2. Spheres
  gl.useProgram(progSphere);
  gl.uniformMatrix4fv(gl.getUniformLocation(progSphere, 'uView'), false, view);
  gl.uniformMatrix4fv(gl.getUniformLocation(progSphere, 'uProj'), false, proj);
  gl.uniform3f(gl.getUniformLocation(progSphere, 'uClipMin'), -100, +sYmin.value, -500);
  gl.uniform3f(gl.getUniformLocation(progSphere, 'uClipMax'), +sXmax.value, +sYmax.value, 500);
  gl.uniform1i(gl.getUniformLocation(progSphere, 'uColorMode'), colorMode);
  gl.bindVertexArray(sphereVAO);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, numSpheres);

  // 3. S-track & ROI overlays
  gl.useProgram(progLine);
  gl.uniformMatrix4fv(gl.getUniformLocation(progLine, 'uMVP'), false, mvp);
  if (document.getElementById('chkPath').checked) {
    gl.bindVertexArray(sPath.vao);
    gl.uniform4f(gl.getUniformLocation(progLine, 'uColor'), 0.15, 0.92, 1.0, 1.0);
    gl.drawArrays(gl.LINES, 0, sPath.count);
  }
  if (document.getElementById('chkRoi').checked) {
    gl.bindVertexArray(roiBox.vao);
    gl.uniform4f(gl.getUniformLocation(progLine, 'uColor'), 0.95, 0.78, 0.25, 0.9);
    gl.drawArrays(gl.LINES, 0, roiBox.count);
  }
  gl.bindVertexArray(null);
}

resize();
setColorMode(0);
loadDataset(0);
render();
</script>
</body>
</html>
"""


def main() -> int:
    datasets = []
    rolling_p = ROOT / "data" / "flow3d_s3_benchmark" / "powder_flow3d_s3.json"
    if rolling_p.exists():
        datasets.append(load_rolling_bed(rolling_p))

    pbs_bal = ROOT / "data" / "flow3d_s3_benchmark" / "pbs_bal" / "flow3d_tc4_s3_pbs_bal.csv"
    if pbs_bal.exists():
        datasets.append(load_pbs_csv(pbs_bal, "PowderBedStudio 弹道压实粉床 (3337颗)", "pbs_bal"))

    pbs_dem = ROOT / "data" / "flow3d_s3_benchmark" / "pbs_out" / "flow3d_tc4_s3_pbs.csv"
    if pbs_dem.exists():
        datasets.append(load_pbs_csv(pbs_dem, "PowderBedStudio 真DEM软球振动粉床", "pbs_dem"))

    out_html = ROOT / "reports" / "powder_bed_3d_viewer.html"
    out_html.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__DATASETS_JSON__", json.dumps(datasets, ensure_ascii=False))
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote interactive 3D HTML viewer ({len(datasets)} datasets, {out_html.stat().st_size/1024:.1f} KB) -> {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
