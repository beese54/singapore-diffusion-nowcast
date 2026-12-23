// hero.js: the opening screen. An AI-made picture of a Singapore canal, drawn
// as layers in one WebGL shader (picture, depth map, surface map), with rain,
// flowing water and drifting light added live. The rain follows NEA's rain
// gauges (data.gov.sg, refreshed every 5 minutes) unless the visitor picks a
// preview. No libraries.
//
// Runtime rules (Pattern BB, adapted to a shader that animates over time):
// - Raster budget: the canvas backing store is the hero's CSS size x min(dpr,
//   1.5), scaled down to at most 1.2 MP (0.6 MP on small or weak devices), at
//   30 frames a second. A shader's cost is its pixel count: on the laptop that
//   built it a 1.8 MP frame took 18 ms, too much. If frames still come late
//   the runtime lowers the resolution further (down to 40%). The picture is
//   soft anyway, so the CSS upscale does not show.
//    Because the picture is cropped to the hero's shape inside the
//   shader, a resize handler IS needed here (ResizeObserver, once per frame).
// - The loop runs only while the hero is on screen, the tab is visible and
//   motion is allowed; otherwise it is cancelled, not idling.
// - Fail visible: the still picture (<img>) is always underneath. The canvas
//   fades in only after it has drawn a frame; any WebGL failure leaves the
//   picture.
// - Reduced motion: no WebGL and no textures beyond the still picture.
(function () {
'use strict';

// ---------- pure helpers (also loaded by tests/hero_harness.js) ----------

const LEVELS = { dry: 0, drizzle: 0.35, downpour: 1 };

// Turn a data.gov.sg rainfall reply into what the hero shows.
// Readings are millimetres in the last 5 minutes; x 12 gives mm per hour.
function rainFromReadings(json) {
  const d = json && json.data;
  const r = d && d.readings && d.readings[0];
  if (!r || !Array.isArray(r.data) || !r.data.length) return { ok: false };
  const names = {};
  (d.stations || []).forEach(s => { names[s.id] = s.name; });
  const vals = r.data.filter(x => typeof x.value === 'number' && x.value >= 0);
  if (!vals.length) return { ok: false };
  const wet = vals.filter(x => x.value > 0);
  const top = vals.reduce((a, b) => (b.value > a.value ? b : a), vals[0]);
  const maxMmHr = top.value * 12;
  let level = 0;
  if (wet.length) {
    level = 0.2 + 0.45 * Math.sqrt(wet.length / vals.length) + 0.35 * Math.min(maxMmHr / 50, 1);
    level = Math.min(1, Math.max(0.2, level));
  }
  return {
    ok: true,
    time: String(r.timestamp || '').slice(11, 16),
    stamp: r.timestamp || '',
    wet: wet.length,
    total: vals.length,
    maxMmHr,
    maxName: wet.length ? (names[top.stationId] || top.stationId) : '',
    level,
  };
}

// Plain words for the status line.
function statusText(s) {
  if (!s || !s.ok) return 'Live rain gauges unavailable, so the rain shown is an illustration.';
  if (!s.wet) return `Dry right now at all ${s.total} rain gauges, so the rain is switched off.`;
  const hr = Math.round(s.maxMmHr);
  const where = s.maxName ? `, at ${s.maxName}` : '';
  const heavy = hr >= 10 ? 'heavy rain' : 'light rain';
  return `Raining now at ${s.wet} of ${s.total} rain gauges. Heaviest: about ${hr} mm an hour${where} (${heavy}).`;
}

// UV scale and offset so a 16:9 picture covers a canvas of aspect cw/ch,
// keeping the point (fx, fy) of the picture in view. m < 1 leaves a margin
// for the parallax to move into.
function coverRect(cw, ch, fx, fy, m) {
  const A = cw / ch, I = 16 / 9;
  let sx = 1, sy = 1;
  if (A > I) sy = I / A; else sx = A / I;
  sx *= m; sy *= m;
  return [sx, sy, (1 - sx) * fx, (1 - sy) * fy];
}

// Backing-store size for the canvas: the raster budget.
function backingSize(cssW, cssH, dpr, small, scale) {
  const k = Math.min(dpr || 1, 1.5) * (scale || 1);
  let w = Math.max(1, Math.round(cssW * k)), h = Math.max(1, Math.round(cssH * k));
  const cap = (small ? 0.6e6 : 1.2e6) * (scale || 1) * (scale || 1);
  if (w * h > cap) { const s = Math.sqrt(cap / (w * h)); w = Math.round(w * s); h = Math.round(h * s); }
  return [w, h];
}

// The loop's on/off rule, kept pure so the harness can check it.
function shouldRun(st) { return !!(st.gl && st.onScreen && st.pageVisible && !st.reduced); }

if (typeof module !== 'undefined') module.exports = { rainFromReadings, statusText, coverRect, backingSize, shouldRun, LEVELS };
if (typeof document === 'undefined') return;

// ---------- the shader ----------

const VERT = `attribute vec2 p; varying vec2 vUv;
void main(){ vUv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;

const FRAG = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec2 vUv;
uniform sampler2D uPlate, uAux, uNrm;
uniform vec4 uCover;     // picture uv = screen uv * xy + zw (y down)
uniform vec2 uRes;       // backing store, px
uniform float uTime, uRain, uPx, uPush;
uniform vec2 uPar;       // parallax, -1..1

const float HORIZON = 0.573;   // the canal's vanishing line in the picture
const vec3 WARM = vec3(1.0, 0.83, 0.62);

float h12(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 h32(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h12(i), h12(i + vec2(1.0, 0.0)), f.x), mix(h12(i + vec2(0.0, 1.0)), h12(i + vec2(1.0, 1.0)), f.x), f.y); }
float lum(vec3 c){ return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// One sheet of falling streaks. q: screen position in screen heights.
// cw: cell width; len: streak length; wpx: width in CSS px; dens: share of cells with a drop.
float streaks(vec2 q, float cw, float speed, float len, float wpx, float dens, float seed){
  float ch = cw * 5.0;
  float col = floor(q.x / cw);
  float cs = h12(vec2(col, seed));
  vec2 g = vec2(q.x / cw, q.y / ch + uTime * speed * (0.85 + 0.3 * cs) / ch + cs * 37.0);
  vec2 id = floor(g), f = fract(g);
  vec3 r = h32(id + seed * 19.0);
  if (r.x > dens * (0.3 + 0.7 * uRain)) return 0.0;   // lighter rain: fewer drops
  float lx = (f.x - (0.2 + 0.6 * r.y)) * cw;
  float ly = (f.y - (0.5 * len / ch + (1.0 - len / ch) * r.z)) * ch;
  float w = wpx * uPx / uRes.y;
  float across = 1.0 - smoothstep(0.0, w, abs(lx));
  float t = ly / len;                       // -0.5 (bottom, the head) .. 0.5 (tail)
  float along = smoothstep(0.5, 0.25, abs(t)) * (0.55 + 0.45 * smoothstep(0.5, -0.5, t));
  return across * along * (0.6 + 0.4 * r.z);
}

void main(){
  vec2 s = vec2(vUv.x, 1.0 - vUv.y);
  vec2 uv = s * uCover.xy + uCover.zw;
  // a slow push-in while scrolling, near things moving more (2.5D dolly)
  float d0 = texture2D(uAux, uv).r;
  uv = (uv - vec2(0.505, 0.55)) / (1.0 + 0.035 * uPush * (0.6 + d0)) + vec2(0.505, 0.55);
  uv += uPar * (d0 - 0.55) * vec2(0.010, 0.006);
  uv = clamp(uv, 0.001, 0.999);
  vec3 aux = texture2D(uAux, uv).rgb;
  float depth = aux.r, water = aux.g, up = aux.b;

  // flowing water: the canal runs toward the camera
  float persp = clamp((uv.y - HORIZON) / (1.0 - HORIZON), 0.0, 1.0);
  float pf = smoothstep(0.03, 0.16, persp);
  vec2 W = vec2((uv.x - 0.505) / max(persp, 0.03), 1.0 / max(persp, 0.03));
  vec3 col;
  if (water * pf > 0.003) {
    float n = vnoise(vec2(W.x * 16.0, W.y * 2.6 - uTime * 1.7)) * 0.65
            + vnoise(vec2(W.x * 38.0, W.y * 6.5 - uTime * 2.6)) * 0.35;
    vec2 flow = vec2(0.35, 1.0) * (n - 0.5) * 0.0065 * persp * water * pf;
    col = texture2D(uPlate, uv + flow).rgb + WARM * smoothstep(0.66, 0.92, n) * water * pf * 0.16;
  } else {
    col = texture2D(uPlate, uv).rgb;
  }

  // drifting warm light across the surfaces (the Slipstream relight)
  vec3 N = texture2D(uNrm, uv).rgb * 2.0 - 1.0;
  vec3 L = normalize(vec3(0.55 * sin(uTime * 0.045), 0.55, 0.62));
  float lit = clamp(dot(normalize(N), L), 0.0, 1.0);
  float sky = smoothstep(0.06, 0.0, depth);
  col *= 1.0 + (lit - 0.55) * 0.16 * (1.0 - sky) * (1.0 - 0.6 * uRain) * WARM;

  // the shafts of light breathe a little
  if (sky > 0.01 && uv.y < 0.62) {
    vec2 sp = uv - vec2(0.33, -0.08);
    float shaft = vnoise(vec2(atan(sp.x, sp.y) * 26.0, uTime * 0.12)) - 0.5;
    col += WARM * shaft * 0.07 * sky * smoothstep(0.62, 0.2, uv.y) * (1.0 - 0.7 * uRain);
  }

  // rain: darker, and the distance fades into a grey curtain
  col *= 1.0 - 0.16 * uRain;
  col = mix(col, vec3(0.58, 0.62, 0.66), uRain * 0.5 * pow(1.0 - depth, 1.6));

  // ripples where drops land: rings laid on the ground plane, so they flatten with distance
  float green = clamp((col.g - max(col.r, col.b)) * 6.0, 0.0, 1.0);
  float hard = max(water, up * (1.0 - green) * smoothstep(0.92, 0.85, depth));
  if (uRain > 0.01 && hard > 0.01) {
    vec2 G = vec2(W.x, W.y) * 34.0;
    vec2 id = floor(G), f = fract(G);
    vec3 r = h32(id);
    float P = 0.55 + 0.6 * r.z;
    float cyc = uTime / P + r.x * 9.0;
    float on = step(h12(id + floor(cyc) * 7.13), 0.55 * uRain);
    float a = fract(cyc);
    float dist = length(f - (0.25 + 0.5 * r.xy));
    float ring = smoothstep(0.07, 0.0, abs(dist - a * 0.42)) * (1.0 - a) * (1.0 - a);
    col += vec3(0.85, 0.88, 0.92) * ring * on * hard * pf * 0.42 * uRain;
  }

  // falling rain in four sheets, far to near; the far sheets hide behind nearer things
  if (uRain > 0.01) {
    vec2 q = gl_FragCoord.xy / uRes.y;
    q.x += q.y * 0.12 + uPar.x * 0.01;
    float far  = streaks(q, 1.0 / 230.0, 1.05, 0.020, 1.0, 0.55, 1.0) * smoothstep(0.36, 0.28, depth);
    float mid  = streaks(q, 1.0 / 120.0, 1.70, 0.048, 1.2, 0.40, 2.0) * smoothstep(0.60, 0.52, depth);
    float near = streaks(q, 1.0 / 55.0, 2.60, 0.095, 1.6, 0.26, 3.0) * smoothstep(0.84, 0.76, depth);
    float lens = streaks(q, 1.0 / 16.0, 3.80, 0.240, 5.0, 0.10, 4.0);
    float amt = (far * 0.55 + mid * 0.65 + near * 0.75 + lens * 0.28) * (0.35 + 0.65 * uRain) * step(0.001, uRain);
    amt *= smoothstep(0.0, 0.25, uRain);
    vec3 rainCol = vec3(0.84, 0.87, 0.90);
    col = mix(col, rainCol, clamp(amt, 0.0, 1.0) * (1.0 - 0.55 * lum(col)));
  }
  gl_FragColor = vec4(col, 1.0);
}`;

// ---------- the runtime ----------

const root = document.getElementById('cine');
if (!root) return;
const Q = new URLSearchParams(location.search);
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const GAUGES = 'https://api-open.data.gov.sg/v2/real-time/api/rainfall';
const canvas = document.getElementById('cine-gl');
const statusEl = document.getElementById('cine-status');
const dotEl = document.getElementById('cine-dot');
const timeEl = document.getElementById('cine-time');
const segBtns = Array.from(root.querySelectorAll('.cine-seg [data-mode]'));

const st = {
  gl: null, onScreen: true, pageVisible: document.visibilityState === 'visible', reduced: REDUCED,
  mode: LEVELS[Q.get('rain')] !== undefined ? Q.get('rain') : 'live',
  live: null, rain: 0, target: 0, par: [0, 0], parTarget: [0, 0], push: 0,
  raf: 0, last: 0, fps: 30, frames: 0, lastFetch: 0, scale: 1, late: 0,
};
window.__cine = st;   // read by the browser checks

function setTarget() {
  if (st.mode === 'live') st.target = st.live && st.live.ok ? st.live.level : (st.live ? 0.6 : 0);
  else st.target = LEVELS[st.mode];
  render();
}

function render() {
  segBtns.forEach(b => b.setAttribute('aria-checked', String(b.dataset.mode === st.mode)));
  let text, state;
  if (st.mode !== 'live') {
    text = `Preview: ${st.mode === 'dry' ? 'no rain' : st.mode}. Not today's weather.`;
    state = 'preview';
  } else if (!st.live) {
    text = "Checking Singapore's rain gauges…"; state = 'wait';
  } else {
    text = statusText(st.live); state = st.live.ok ? (st.live.wet ? 'wet' : 'dry') : 'off';
  }
  statusEl.textContent = text;
  dotEl.dataset.state = state;
  timeEl.textContent = st.mode === 'live' && st.live && st.live.ok ? `Gauge reading ${st.live.time} SGT` : '';
}

async function fetchGauges() {
  st.lastFetch = Date.now();
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 8000);
  let raw = null;
  try {
    const r = await fetch(GAUGES, { signal: ctl.signal, cache: 'no-store' });
    raw = r.ok ? await r.json() : null;
    st.live = raw ? rainFromReadings(raw) : { ok: false };
  } catch (e) {
    st.live = { ok: false };
    raw = null;
  } finally {
    clearTimeout(timer);
  }
  setTarget();
  // one request serves the whole page: the "Right now" strip (now.js) listens for this
  window.__gauges = raw;
  document.dispatchEvent(new CustomEvent('sg-gauges', { detail: raw }));
}

segBtns.forEach(b => b.addEventListener('click', () => {
  st.mode = b.dataset.mode;
  const u = new URL(location.href);
  if (st.mode === 'live') u.searchParams.delete('rain'); else u.searchParams.set('rain', st.mode);
  history.replaceState(null, '', u);
  setTarget();
  start();
}));

render();
fetchGauges();
setInterval(() => { if (document.visibilityState === 'visible') fetchGauges(); }, 5 * 60 * 1000);
document.addEventListener('visibilitychange', () => {
  st.pageVisible = document.visibilityState === 'visible';
  if (st.pageVisible && Date.now() - st.lastFetch > 5 * 60 * 1000) fetchGauges();
  st.pageVisible ? start() : stop();
});

let G = null;
if (REDUCED) return;   // the still picture stays; no WebGL, no extra downloads

try { G = initGL(); } catch (e) { G = null; }
if (!G) return;

function initGL() {
  const gl = canvas.getContext('webgl', { antialias: false, alpha: false, premultipliedAlpha: false, powerPreference: 'low-power' });
  if (!gl) return null;
  const sh = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, 'p');
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const U = {};
  ['uPlate', 'uAux', 'uNrm', 'uCover', 'uRes', 'uTime', 'uRain', 'uPx', 'uPush', 'uPar']
    .forEach(n => { U[n] = gl.getUniformLocation(prog, n); });
  gl.uniform1i(U.uPlate, 0); gl.uniform1i(U.uAux, 1); gl.uniform1i(U.uNrm, 2);
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); canvas.classList.remove('on'); st.gl = null; stop(); });
  return { gl, U, ready: false };
}

function loadImage(src) {
  // resolve on onload; decode() is never awaited (it can stall in a hidden tab)
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
}

function texture(unit, img) {
  const gl = G.gl, t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
}

function resize() {
  const r = root.getBoundingClientRect();
  const small = innerWidth < 760 || (navigator.hardwareConcurrency || 8) <= 4;
  const [w, h] = backingSize(r.width, r.height, devicePixelRatio, small, st.scale);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const gl = G.gl;
  gl.viewport(0, 0, w, h);
  gl.uniform4fv(G.U.uCover, coverRect(w, h, 0.505, 0.55, 0.965));
  gl.uniform2f(G.U.uRes, w, h);
  gl.uniform1f(G.U.uPx, w / Math.max(1, r.width));
  if (G.ready) draw(performance.now());
}

function draw(now) {
  const gl = G.gl, U = G.U;
  const k = 1 - Math.pow(0.97, (now - (st.last || now)) / 16.667 || 1);
  st.rain += (st.target - st.rain) * Math.min(1, k * 0.6);
  if (Math.abs(st.target - st.rain) < 0.002) st.rain = st.target;
  st.par[0] += (st.parTarget[0] - st.par[0]) * k;
  st.par[1] += (st.parTarget[1] - st.par[1]) * k;
  const t = (now / 1000) % 3600;
  gl.uniform1f(U.uTime, t);
  gl.uniform1f(U.uRain, st.rain);
  gl.uniform1f(U.uPush, st.push);
  gl.uniform2f(U.uPar, st.par[0] + 0.25 * Math.sin(t * 0.07), st.par[1] + 0.2 * Math.sin(t * 0.05));
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  st.frames++;
}

function frame(now) {
  st.raf = 0;
  if (!shouldRun(st)) return;
  const gap = now - st.last;
  if (gap >= 1000 / st.fps - 2) {
    // frames arriving late for a second or more: draw fewer pixels
    st.late = gap > 1000 / st.fps * 1.5 && st.last ? st.late + 1 : 0;
    if (st.late > st.fps && st.scale > 0.4) { st.scale = Math.max(0.4, st.scale * 0.8); st.late = 0; resize(); }
    draw(now); st.last = now;
  }
  st.raf = requestAnimationFrame(frame);
}
function start() { if (!st.raf && G && G.ready && shouldRun(st)) st.raf = requestAnimationFrame(frame); }
function stop() { if (st.raf) cancelAnimationFrame(st.raf); st.raf = 0; }

new IntersectionObserver(es => { st.onScreen = es[es.length - 1].isIntersecting; st.onScreen ? start() : stop(); })
  .observe(root);
let rq = 0;
new ResizeObserver(() => { if (!rq) rq = requestAnimationFrame(() => { rq = 0; resize(); }); }).observe(root);

if (matchMedia('(pointer: fine)').matches) {
  root.addEventListener('pointermove', e => {
    const r = root.getBoundingClientRect();
    st.parTarget = [((e.clientX - r.left) / r.width) * 2 - 1, ((e.clientY - r.top) / r.height) * 2 - 1];
  });
  root.addEventListener('pointerleave', () => { st.parTarget = [0, 0]; });
}
addEventListener('scroll', () => {
  st.push = Math.min(1, Math.max(0, scrollY / Math.max(1, root.offsetHeight)));
}, { passive: true });

const big = innerWidth * Math.min(devicePixelRatio || 1, 1.5) > 1300;
Promise.all([
  loadImage(big ? 'hero/plate_1920.jpg' : 'hero/plate_1280.jpg'),
  loadImage('hero/layers.jpg'),
  loadImage('hero/normal.jpg'),
]).then(([plate, aux, nrm]) => {
  texture(0, plate); texture(1, aux); texture(2, nrm);
  G.ready = true;
  st.gl = G.gl;
  resize();
  draw(performance.now());
  canvas.classList.add('on');
  start();
}).catch(() => { /* the still picture stays */ });
})();
