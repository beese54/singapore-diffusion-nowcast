// hero.js: the opening screen. An AI-made picture of a Singapore canal, drawn
// as layers in one WebGL shader (picture, depth map, surface map), with rain,
// flowing water and drifting light added live. The rain follows NEA's rain
// gauges (data.gov.sg, refreshed every 5 minutes) unless the visitor picks a
// preview. No libraries.
//
// Runtime rules (Pattern BB, adapted to a shader that animates over time):
// - Raster budget: the canvas backing store is the hero's CSS size x min(dpr,
//   1.5), scaled down to at most 1.2 MP (0.6 MP on small or weak devices; phones
//   with dpr >= 2 and > 4 cores: up to 2x and 0.8 MP, see rasterTier), at
//   30 frames a second. A shader's cost is its pixel count: on the laptop that
//   built it a 1.8 MP frame took 18 ms, too much. If frames still come late
//   the runtime lowers the resolution further (down to 40%). On desktops the
//   picture is soft enough that the CSS upscale does not show; on 3x phones it
//   did, hence the phone tier and its own plate (plateFor).
//    Because the picture is cropped to the hero's shape inside the
//   shader, a resize handler IS needed here (ResizeObserver, once per frame).
// - The loop runs only while the hero is on screen, the tab is visible and
//   motion is allowed; otherwise it is cancelled, not idling.
// - Fail visible: the still picture (<img>) is always underneath. The canvas
//   fades in only after it has drawn a frame; any WebGL failure leaves the
//   picture: no WebGL, no 32-bit floats in fragment shaders, a link error, a
//   picture that does not load, a lost context (until the browser restores it).
// - Never block the page: the shader links in the background (seconds on
//   Windows when not cached) and the pictures decode off the main thread.
// - Time stays small: the shader's clock wraps every 51 minutes with a 2 s
//   crossfade; speeds that change (gusts, rain level) are integrated on the CPU.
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

// Raster tier. 'phone': a narrow screen (the picture is a 52svh band) with dpr >= 2 and more
// than 4 cores: up to 2x CSS, 0.8 MP, because there the 1.5x backing store, not the picture,
// was what made the band soft on 3x screens. 'small': other narrow screens and weak devices.
function rasterTier(narrow, dpr, cores) {
  if (narrow && (dpr || 1) >= 2 && (cores || 8) > 4) return 'phone';
  return narrow || (cores || 8) <= 4 ? 'small' : 'desk';
}

// Backing-store size for the canvas: the raster budget. tier: 'desk' | 'small' | 'phone'
// (true/false still mean small/desk).
function backingSize(cssW, cssH, dpr, tier, scale) {
  const phone = tier === 'phone', small = tier === true || tier === 'small';
  const k = Math.min(dpr || 1, phone ? 2 : 1.5) * (scale || 1);
  let w = Math.max(1, Math.round(cssW * k)), h = Math.max(1, Math.round(cssH * k));
  const cap = (phone ? 0.8e6 : small ? 0.6e6 : 1.2e6) * (scale || 1) * (scale || 1);
  if (w * h > cap) { const s = Math.sqrt(cap / (w * h)); w = Math.round(w * s); h = Math.round(h * s); }
  return [w, h];
}

// Which picture to load. Narrow screens: the full-frame 1664 px plate (the same file the poster's
// <picture> picks there, so it downloads once); it is about 1:1 with a 2x phone's backing store
// on the band shown. Wider screens: what the poster's srcset (1280w, 1920w, sizes 100vw) picks,
// so the canvas reuses that download instead of fetching the other size.
function plateFor(narrow, cssW, dpr) {
  if (narrow) return 'hero/plate_1664.jpg';
  return cssW * (dpr || 1) > 1280 ? 'hero/plate_1920.jpg' : 'hero/plate_1280.jpg';
}

// The loop's on/off rule, kept pure so the harness can check it.
function shouldRun(st) { return !!(st.gl && st.onScreen && st.pageVisible && !st.reduced); }

// ---- the clock ----
// The shader's time wraps every LOOP seconds, so its numbers stay small (32-bit floats: the
// rain's lattice is time x ~70 cells/s, which loses sub-pixel precision after a few hours).
// LOOP is a common multiple of the shader's repeating cycles (0.3, 0.8 and 0.85 s for the
// water, 10 s for the clouds), so those loop seamlessly; everything else (rain, impacts, noise)
// would jump, so at the wrap the old and the new time are crossfaded over DISSOLVE seconds.
const LOOP = 3060, DISSOLVE = 2;
const f32 = Math.fround;
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
// The shader's hash (h12), step by step in 32-bit floats, so the CPU gets the same numbers.
function h12(x, y) {
  const fr = v => f32(v - Math.floor(v)), k = f32(0.1031), c = f32(33.33);
  let qx = fr(f32(x * k)), qy = fr(f32(y * k)), qz = qx;
  const d = f32(f32(f32(qx * f32(qy + c)) + f32(qy * f32(qz + c))) + f32(qz * f32(qx + c)));
  qx = f32(qx + d); qy = f32(qy + d); qz = f32(qz + d);
  return fr(f32(f32(qx + qy) * qz));
}
// Gust strength 0..1: the value noise the shader used, vnoise(vec2(t * 0.11, 2.0)), smoothstepped.
function gustAt(t) {
  const x = f32(f32(t) * f32(0.11)), i = Math.floor(x); let f = x - i; f = f * f * (3 - 2 * f);
  const v = h12(i, 2) * (1 - f) + h12(i + 1, 2) * f;
  return smooth(0.25, 0.85, v);
}
// Its integral from 0 to t (Simpson, 0.05 s steps): for frames rendered at an arbitrary time.
function gustIntegral(t) {
  if (t <= 0) return 0;
  const n = 2 * Math.ceil(t / 0.1), h = t / n;
  let s = gustAt(0) + gustAt(t);
  for (let i = 1; i < n; i++) s += gustAt(i * h) * (i % 2 ? 4 : 2);
  return s * h / 3;
}
const fallSpeed = rain => 0.55 + 0.45 * smooth(0.2, 0.8, rain);   // drizzle falls slower
// The rain level follows a new target (a button, a new gauge reading) like a critically damped
// spring: it eases in from rest, never overshoots, and is ~90% there after 2 s. (It used to move a
// fixed share of the gap each frame: full speed in the very first frame, which read as a switch
// being flipped rather than the weather turning.) Closed form, so any frame length gives the same
// curve. Returns [level, rate per second].
const RAIN_W = 1.95;
function rainFollow(x, v, target, dt) {
  const c1 = x - target, c2 = v + RAIN_W * c1, e = Math.exp(-RAIN_W * dt);
  let nx = target + (c1 + c2 * dt) * e, nv = (c2 - RAIN_W * (c1 + c2 * dt)) * e;
  if (Math.abs(nx - target) < 0.002 && Math.abs(nv) < 0.01) { nx = target; nv = 0; }
  return [Math.min(1, Math.max(0, nx)), nv];
}
// A time state: c = the shader's clock (wraps), g = a clock that never wraps (gusts, sun, drift),
// ig = integral of the gusts and fall = integral of the fall speed, both since c's origin.
function clockAt(t, rain) { return { c: t, g: t, ig: gustIntegral(t), fall: t * fallSpeed(rain) }; }
function clockStep(T, dt, rain) {
  return { c: T.c + dt, g: T.g + dt, ig: T.ig + 0.5 * (gustAt(T.g) + gustAt(T.g + dt)) * dt, fall: T.fall + fallSpeed(rain) * dt };
}
// The phases the shader moves things by: rain bands, veil curtains, splash mist, rain fall.
function phases(T) { return [0.25 * T.c + 0.3 * T.ig, 0.05 * T.c + 0.08 * T.ig, 0.35 * (T.c + T.ig), T.fall]; }
// Advance a clock pair K = {a, b}: b is the new loop while the two are crossfaded.
function clockAdvance(K, dt, rain) {
  K.a = clockStep(K.a, dt, rain);
  if (K.b) K.b = clockStep(K.b, dt, rain);
  else if (K.a.c >= LOOP) K.b = { c: K.a.c - LOOP, g: K.a.g, ig: 0, fall: 0 };
  if (K.b && K.b.c >= DISSOLVE) { K.a = K.b; K.b = null; }
  return K;
}
const dissolveWeight = K => (K.b ? smooth(0, DISSOLVE, K.b.c) : 0);

if (typeof module !== 'undefined') module.exports = { rainFromReadings, statusText, coverRect, backingSize, rasterTier, plateFor, shouldRun, LEVELS,
  LOOP, DISSOLVE, gustAt, gustIntegral, clockAt, clockStep, clockAdvance, dissolveWeight, phases, rainFollow };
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
uniform sampler2D uPlate, uAux, uNrm, uFx, uSky, uPeople;
uniform vec4 uCover;     // picture uv = screen uv * xy + zw (y down)
uniform vec2 uRes;       // backing store, px
uniform float uTime, uRain, uPx, uPush;
uniform vec2 uPar;       // parallax, -1..1
// Wind and drift, worked out on the CPU in double precision (see clockStep): uGust is the gust
// strength 0..1; uPh holds phases that move at a speed that changes over time, so they are
// integrals, not speed x time (speed x time jumps whenever the speed changes, more the longer
// the page is open): x rain bands, y veil curtains, z splash mist, w rain fall (its speed
// follows the rain level). uLight: the drifting sun direction.
uniform float uGust;
uniform vec4 uPh;
uniform vec3 uLight;

const float HORIZON = 0.573;            // the canal's vanishing line in the picture
const vec2 VP = vec2(0.505, 0.573);     // its vanishing point
const vec3 WARM = vec3(1.0, 0.83, 0.62);
const vec3 VEIL = vec3(0.70, 0.735, 0.765);   // the colour of a tropical downpour's grey-white veil

float h12(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 h32(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h12(i), h12(i + vec2(1.0, 0.0)), f.x), mix(h12(i + vec2(0.0, 1.0)), h12(i + vec2(1.0, 1.0)), f.x), f.y); }
float fbm(vec2 p){ return vnoise(p) * 0.55 + vnoise(p * 2.13 + 7.1) * 0.30 + vnoise(p * 4.37 + 3.7) * 0.15; }
float lum(vec3 c){ return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// The picture dragged along v (picture uv per second): two copies a half-cycle apart,
// crossfaded so neither ever jumps (the flow-map technique of cinemagraph water).
vec3 flowTex(vec2 uv, vec2 v, float period, float off){
  float p0 = fract(uTime / period + off), p1 = fract(p0 + 0.5);
  float wa = 1.0 - abs(2.0 * p0 - 1.0);
  vec2 ua = uv - v * (p0 - 0.5) * period, ub = uv - v * (p1 - 0.5) * period;
  // The near rail crosses the water (picture y 902-951). Its pixels must not be dragged into the water
  // (they were: the strip under it pulsed 3.4/255 a frame and its ripples read as crumpled foil), and a
  // clamp at its edge draws combs. So the water runs on behind it: a sample that lands on the rail is
  // taken from the far side of it, as if the rail were not there. The ledge (from y 1012) is a clamp.
  const float RT = 0.8335, RB = 0.8830;
  if (uv.y > RB - 0.0015 && uv.y < 0.9355) {
    ua.y -= (RB - RT) * step(ua.y, RB); ub.y -= (RB - RT) * step(ub.y, RB);
    ua.y = min(ua.y, 0.9355); ub.y = min(ub.y, 0.9355);
  } else if (uv.y < RT + 0.001) {
    ua.y += (RB - RT) * step(RT, ua.y); ub.y += (RB - RT) * step(RT, ub.y);
  }
  vec3 a = texture2D(uPlate, ua).rgb;
  vec3 b = texture2D(uPlate, ub).rgb;
  return mix(b, a, wa);
}

// The clouds drift. The sky map (sky.png) holds each sky pixel's distance to the nearest thing
// that is not sky, in pixels of the 1920 picture; the picture is dragged only from 18 px away from
// any edge, fully from 120 px, so building edges, crowns and poles never move. The wind blows the
// cloud deck across, right to left; seen in perspective, clouds overhead cross faster than clouds
// near the horizon. Two copies half a cycle apart are crossfaded (as for the water), the cycle's
// phase varies across the sky so it never pulses as a whole, and a slow churn lets shapes change.
vec3 clouds(vec2 uv, float skyD, float R){
  float w = smoothstep(18.0, 120.0, skyD);
  float yh = clamp((HORIZON - uv.y) / HORIZON, 0.0, 1.0);    // 1 at the top .. 0 at the horizon
  float spd = 0.3 + 0.9 * smoothstep(0.0, 0.35, R) + 1.2 * smoothstep(0.35, 1.0, R);   // px/s at the top
  vec2 v = vec2(-spd * yh * w / 1920.0, 0.0);                // picture uv per second
  vec2 cp = vec2((uv.x - VP.x) * 1.7778, 1.0) / max(yh, 0.05);   // on the cloud deck
  vec2 ch = vec2(vnoise(cp * 1.6 + vec2(uTime * 0.021, 3.1)), vnoise(cp * 1.6 + vec2(7.7, uTime * 0.017))) - 0.5;
  vec2 chn = ch * (5.0 + 4.0 * R) * yh * w / vec2(1920.0, 1080.0);
  float P = 10.0;                                            // copies at most spd * 5 px apart
  float p0 = fract(uTime / P + 0.6 * vnoise(uv * vec2(2.5, 4.0))), p1 = fract(p0 + 0.5);
  float wa = 1.0 - abs(2.0 * p0 - 1.0);
  vec3 a = texture2D(uPlate, uv - v * (p0 - 0.5) * P + chn).rgb;
  vec3 b = texture2D(uPlate, uv - v * (p1 - 0.5) * P + chn).rgb;
  // thicker and thinner cloud carried along with the wind (~1.2 px/s overhead): the sun's gaps
  // open and close a little, the dark mass breathes
  float dn = fbm(cp * vec2(3.2, 2.4) + vec2(uTime * 0.0036, 0.0));
  return mix(b, a, wa) * (1.0 + (dn - 0.5) * (0.10 + 0.14 * smoothstep(0.0, 0.35, R)) * w);
}

// One sheet of falling rain. q: screen position in screen heights (already slanted).
// cw: drop spacing; len: streak length; wpx: width in CSS px; dens: share of cells with a drop.
// Returns the streak's coverage; each drop has its own length, width and brightness.
float streaks(vec2 q, float cw, float speed, float len, float wpx, float dens, float seed){
  float ch = cw * 6.0;
  float col = floor(q.x / cw);
  float cs = h12(vec2(col, seed));
  vec2 g = vec2(q.x / cw, q.y / ch + uPh.w * speed * (0.8 + 0.4 * cs) / ch + cs * 37.0);
  vec2 id = floor(g), f = fract(g);
  vec3 r = h32(id + seed * 19.0);
  if (r.x > dens) return 0.0;
  float L = len * (0.6 + 0.8 * r.y);
  float ly = (f.y - (0.5 * L / ch + (1.0 - L / ch) * r.z)) * ch;
  // each drop leans its own way, +-3 degrees: eddies in the wind (no two streaks quite parallel)
  float lx = (f.x - (0.15 + 0.7 * fract(r.y * 7.3))) * cw + ly * (fract(r.z * 3.7 + r.y) - 0.5) * 0.10;
  // width in CSS px, but thinner where the picture is shown small (a phone's band): there a CSS-px
  // line would be twice as thick for the scene as on a desktop
  float w = max(wpx * (0.7 + 0.6 * fract(r.z * 5.1)) * uPx * clamp(uRes.y / uPx / 820.0, 0.55, 1.0), 0.8) / uRes.y;
  float across = 1.0 - smoothstep(0.0, w, abs(lx));
  float t = ly / L;                         // -0.5 (head, at the bottom) .. 0.5 (tail)
  float along = smoothstep(0.5, 0.2, abs(t)) * (0.5 + 0.5 * smoothstep(0.5, -0.5, t));
  return across * along * (0.45 + 0.55 * fract(r.x * 13.7 + r.z));
}

// Drops landing on a flat surface, seen in perspective. W: position on the surface plane.
// Returns (dark pit, bright crown) for this pixel; each impact lasts a fraction of a second.
vec2 impacts(vec2 W, float scale, float rate, float seed){
  vec2 G = W * scale;
  vec2 id = floor(G), f = fract(G);
  vec3 r = h32(id + seed);
  float P = 0.45 + 0.5 * r.z;
  float cyc = uTime / P + r.x * 11.0;
  float on = step(h12(id + floor(cyc) * 7.13 + seed), rate);
  float a = fract(cyc);
  vec2 c = 0.2 + 0.6 * vec2(h12(id + floor(cyc) * 3.1), h12(id + floor(cyc) * 5.7));
  vec2 d = (f - c) * vec2(1.0, 2.2);        // flattened: the surface is seen at a low angle
  float dist = length(d);
  float crown = smoothstep(0.05, 0.0, abs(dist - 0.06 - a * 0.30)) * pow(1.0 - a, 3.0);
  float pit = smoothstep(0.07, 0.0, dist) * smoothstep(0.25, 0.0, a);
  return vec2(pit, crown) * on;
}

// Rings where drops hit the near water, in picture px (pp), carried toward us by the flow (vel,
// picture px/s). From the bridge the near water is seen ~18-20 degrees below the horizon, so a ring
// is an ellipse about three times as wide as it is tall (rings laid out on the water plane came
// out ~9:1 here: white dashes), and it rides the water (~75 px/s) instead of sitting still while
// the water slides under it. A ring spreads ~0.25 m/s (~30 px/s here) and is broken up by the
// turbulence within ~0.3 s. Returns (dark trough, bright crest).
vec2 nearRings(vec2 pp, vec2 vel, float rate, float persp){
  vec2 res = vec2(0.0);
  float sc = clamp(persp, 0.3, 1.0), asp = min(3.0 / sc, 8.0);   // smaller and flatter further off
  vec2 cell = vec2(40.0, 16.0) * sc;
  for (int j = -1; j < 3; j++) {   // a ring born further up may have drifted down to this pixel
    vec2 id = floor(pp / cell) - vec2(0.0, float(j));
    vec3 r = h32(id + 73.0);
    float P = 0.35 + 0.40 * r.z, cyc = uTime / P + r.x * 11.0, n = floor(cyc), a = fract(cyc) * P;
    if (a < 0.32 && h12(id + n * 5.3) < rate) {
      vec2 c = (id + vec2(0.3 + 0.4 * h12(id + n * 1.7), 0.2 + 0.6 * h12(id + n * 2.9))) * cell + vel * a;
      vec2 q = (pp - c) * vec2(1.0, asp);
      float dist = length(q);
      float rad = (1.5 + 32.0 * a) * sc;
      float px = (dist - rad) * dist / max(length(q * vec2(1.0, asp)), 1e-3);   // in screen px, so the line
      float fade = (1.0 - a / 0.32) * (1.0 - a / 0.32) * (0.5 + 0.5 * r.y);     // is ~1 px all round
      res.y = max(res.y, smoothstep(1.1, 0.1, abs(px)) * fade);
      res.x = max(res.x, smoothstep(0.0, -2.0, px) * smoothstep(0.5, 1.5, rad) * fade * 0.6);
      vec2 jd = (pp - c + vec2(0.0, 1.5 * sc)) * vec2(1.0, 0.45) / sc;                       // the jet as it lands
      res.y = max(res.y, smoothstep(1.6, 0.3, length(jd)) * smoothstep(0.06, 0.0, a) * 1.4);
    }
  }
  return res;
}

// distance-based coverage of a 1 px soft line from a to b (a droplet smeared over the exposure)
float segment(vec2 p, vec2 a, vec2 b, float w){
  vec2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
  return smoothstep(w + 0.7, w - 0.3, length(pa - ba * h));
}

// Rain on the slab right in front of us (picture px; its top runs from y 1012 to 1046). The slab is
// about a metre away (~500 px/m, so g ~ 4900 px/s^2). At that scale a raindrop's crown is a
// centimetre or two across and gone within a frame, and its droplets are sub-pixel: they show only
// as faint smears. So: a fizz of small soft flecks, each seen for a frame or two, and now and then a
// big drop's crown with a few droplets flung out (they never land on the slab's front face).
float ledgeSplash(vec2 pp, float R){
  float slab = smoothstep(1008.0, 1013.0, pp.y) * smoothstep(1050.0, 1045.0, pp.y);
  if (slab <= 0.0) return 0.0;
  float spl = 0.0;
  vec2 cell = vec2(11.0, 7.0);
  vec2 id = floor(pp / cell);
  vec3 r = h32(id + 41.0);
  float P = 0.08 + 0.10 * r.z, cyc = uTime / P + r.x * 9.0, n = floor(cyc), a = fract(cyc) * P;
  if (a < 0.06 && h12(id + n * 3.7) < 0.8 * R) {
    vec2 c0 = (id + 0.2 + 0.6 * vec2(h12(id + n * 1.9), h12(id + n * 2.3))) * cell;
    vec2 dv = pp - c0 + vec2(0.0, 1.5 + 70.0 * a);                    // the spray lifts off the impact
    spl = smoothstep(2.3, 0.5, length(dv * vec2(1.0, 0.45))) * exp(-a / 0.03) * (0.55 + 0.45 * r.y);
  }
  vec2 cell2 = vec2(48.0, 36.0);
  vec2 id2 = floor(pp / cell2);
  vec3 r2 = h32(id2 + 57.0);
  float P2 = 0.5 + 0.6 * r2.z, cyc2 = uTime / P2 + r2.x * 9.0, n2 = floor(cyc2), a2 = fract(cyc2) * P2;
  if (a2 < 0.12 && h12(id2 + n2 * 2.9) < 0.7 * R) {
    vec2 c2 = vec2((id2.x + 0.2 + 0.6 * h12(id2 + n2 * 1.3)) * cell2.x, 1017.0 + 26.0 * h12(id2 + n2 * 4.1));
    float crown = smoothstep(1.2, 0.2, abs(length((pp - c2) * vec2(1.0, 2.6)) - (2.0 + 150.0 * a2)))
                * exp(-a2 / 0.025);
    spl = max(spl, crown);
    for (int k = 0; k < 4; k++) {
      float fk = float(k), hk = h12(id2 + fk * 1.31 + n2 * 0.7);
      vec2 vk = vec2((hk - 0.5) * 500.0, -(250.0 + 300.0 * h12(id2 + fk * 2.9 + n2)));   // px/s
      vec2 p1 = c2 + vk * a2 + vec2(0.0, 2450.0 * a2 * a2);
      vec2 p0 = c2 + vk * max(a2 - 0.016, 0.0) + vec2(0.0, 2450.0 * max(a2 - 0.016, 0.0) * max(a2 - 0.016, 0.0));
      float up = step(p1.y, c2.y + 1.0);                                // gone once it falls back
      spl = max(spl, segment(pp, p0, p1, 0.2) * 0.6 * up * smoothstep(0.12, 0.06, a2));
    }
  }
  return spl * slab;
}

// Rain on the top of the near rail (picture px). The rail is ~5 cm thick and 48 px tall, so ~1000 px/m
// (g ~ 9800 px/s^2); its top edge runs along y ~902. A drop shatters on the round top: a small bright
// burst for a frame or two, and a few droplets flung up and out, each smeared over a 1/60 s exposure
// (so they are faint: a droplet's light is spread along its streak). Searched over three cells, since
// a droplet can leave its own. Returns coverage.
float railSplash(vec2 pp, float R){
  float res = 0.0;
  float cw = 26.0, ci = floor(pp.x / cw);
  for (int j = -1; j < 2; j++) {
    float id = ci + float(j);
    vec3 r = h32(vec2(id, 17.0));
    float P = 0.12 + 0.12 * r.z, cyc = uTime / P + r.x * 9.0, n = floor(cyc), a = fract(cyc) * P;
    if (a < 0.07 && h12(vec2(id, n * 3.1 + 0.5)) < 0.85 * R) {
      vec2 c = vec2((id + 0.15 + 0.7 * h12(vec2(id * 1.3, n + 0.2))) * cw, 902.0 + 1.5 * h12(vec2(n + 0.7, id)));
      vec2 dc = (pp - c - vec2(0.0, -0.8)) * vec2(1.0, 1.8);                 // the burst, flattened on the top
      res = max(res, smoothstep(2.2 + 25.0 * a, 0.5, length(dc)) * exp(-a / 0.03) * (0.55 + 0.45 * r.y));
      float a0 = max(a - 1.0 / 60.0, 0.0);
      for (int k = 0; k < 3; k++) {
        float fk = float(k);
        vec2 hk = vec2(h12(vec2(id + fk * 1.7, n * 0.7 + 3.0)), h12(vec2(id * 0.9 + fk, n * 1.3 + 5.0)));
        vec2 vk = vec2((hk.x - 0.5) * 900.0, -(250.0 + 650.0 * hk.y));      // px/s
        vec2 p1 = c + vk * a + vec2(0.0, 4900.0 * a * a);
        vec2 p0 = c + vk * a0 + vec2(0.0, 4900.0 * a0 * a0);
        res = max(res, segment(pp, p0, p1, 0.1) * (0.40 + 0.30 * hk.y) * step(p1.y, c.y + 1.0) * smoothstep(0.07, 0.035, a));
      }
    }
  }
  return res;
}

// The people with umbrellas (hero/people.png, built by scripts/build_hero_people.py): each figure's
// box in pixels of the 1920 picture sits at 2x in its own slot of a 320 x 208 atlas.
// R = canopy, G = whole figure. Returns 0 outside the boxes.
vec3 peopleAt(vec2 pp){
  vec4 b; float slot;
  if (pp.x < 400.0) { b = vec4(272.0, 638.0, 320.0, 704.0); slot = 0.0; }
  else if (pp.x < 1600.0) { b = vec4(1503.0, 646.0, 1542.0, 724.0); slot = 100.0; }
  else { b = vec4(1679.0, 669.0, 1742.0, 772.0); slot = 180.0; }
  if (pp.x < b.x || pp.y < b.y || pp.x > b.z || pp.y > b.w) return vec3(0.0);
  return texture2D(uPeople, ((pp - b.xy) * 2.0 + vec2(slot, 0.0)) / vec2(320.0, 208.0)).rgb;
}

// Water running off an umbrella. Drops leave the two rib tips T1, T2 (pixels of the 1920 picture;
// only tips that fall clear of the figure: drips over a body read as specks on it), fall with gravity
// g (px/s^2, from the figure's size: 9.8 m/s^2 at its distance) to the ground at gy, and smear over
// the exposure. Solved per pixel: a pixel tau seconds of fall below the tip shows the drop that let
// go tau seconds ago, so a steady stream in a downpour costs the same as a rare drip. P: seconds
// between drops. pp: this pixel; ppx: picture px per screen pixel. Returns (water, splash).
vec2 umbrellaDrips(vec2 pp, vec2 T1, vec2 T2, float gy, float g, float seed, float P, float ppx){
  float cov = 0.0, spl = 0.0;
  for (int k = 0; k < 2; k++) {
    float fk = float(k);
    vec3 h = h32(vec2(fk * 3.7 + seed, seed * 1.3));
    vec2 o = (k == 0 ? T1 : T2) + vec2(0.0, 0.7);                         // drops hang just under the tip
    float Pk = P * (0.85 + 0.3 * h.y);
    float gk = gy + (h.z - 0.5) * 3.0;                                      // near or far side of the figure
    float fallY = pp.y - o.y;
    if (fallY < -1.5 || pp.y > gk + 2.0) continue;
    float tau = sqrt(2.0 * max(fallY, 0.0) / g);                            // fall time to this pixel
    float v = max(g * tau, 20.0);                                           // px/s here
    float x = o.x + 0.012 * g * tau * tau;                                  // the wind leans it a little
    float w = max(0.45, 0.5 * ppx);
    float across = smoothstep(w + 0.8, w - 0.2, abs(pp.x - x));
    if (across > 0.0) {
      // drops let go unevenly (m + up to 0.8 of a cycle, one in four skipped); this pixel sees the
      // one that let go at uTime - tau (two candidates cover the jitter plus the smear)
      float rel = (uTime - tau) / Pk + h.z * 13.0;
      for (int j = 0; j < 2; j++) {
        float m = floor(rel) - float(j);
        vec2 hm = vec2(h12(vec2(m, seed + fk * 7.1)), h12(vec2(m * 1.7, seed + fk)));
        float lag = (rel - m - 0.8 * hm.y) * Pk;                            // s behind this drop's head
        float head = 1.2 / v;                                               // a drop is about a pixel
        float ex = 1.0 / 30.0;                                              // smear: a 1/30 s exposure
        float a = smoothstep(-head, 0.0, lag) * (1.0 - smoothstep(0.0, ex + head, lag) * 0.85) * step(lag, ex + head);
        cov = max(cov, a * step(hm.x, 0.75) * (0.55 + 0.6 * hm.x));        // each drop its own size
      }
      cov *= across * smoothstep(0.0, 3.0, fallY);                         // drops come out from behind the rim
    }
    // it lands: a flick of spray, flattened by the angle we see the ground at
    float rl = (uTime - sqrt(2.0 * max(gk - o.y, 1.0) / g)) / Pk + h.z * 13.0;
    float ml = floor(rl);
    float e = (rl - ml - 0.8 * h12(vec2(ml * 1.7, seed + fk))) * Pk / 0.09;
    if (e > 0.0 && e < 1.0 && h12(vec2(ml, seed + fk * 7.1)) < 0.75) {
      vec2 d = (pp - vec2(o.x + 0.024 * (gk - o.y), gk - 0.5)) / vec2(1.0 + 1.6 * e, 0.6 + 0.5 * e);
      spl = max(spl, exp(-dot(d, d)) * (1.0 - e));
    }
  }
  return vec2(cov, spl);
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
  vec3 fx = texture2D(uFx, uv).rgb;
  float skyD = texture2D(uSky, uv).r * 160.0;   // px to the nearest thing that is not sky (0 off the sky)
  float R = uRain;

  // wind: gusts come and go; they bend the rain, thicken it in sweeping bands and stir the mist
  float gust = uGust;
  float slant = 0.10 + 0.07 * gust;

  // ---- the picture, with its water moving ----
  float persp = clamp((uv.y - HORIZON) / (1.0 - HORIZON), 0.0, 1.0);
  float pf = smoothstep(0.03, 0.16, persp);
  vec2 W = vec2((uv.x - VP.x) / max(persp, 0.03), 1.0 / max(persp, 0.03));   // position on the water/ground plane
  vec3 col;
  float fig = 0.0;                                   // 1 on the people (people.png G)
  float wf = water * pf * (1.0 - max(fx.r, fx.g));
  if (wf > 0.003) {
    // the canal runs toward the camera: drag the picture outward from the vanishing point,
    // faster nearer the camera; a slow wobble keeps the two copies from pulsing in step
    vec2 dir = normalize(uv - VP + vec2(0.0, 0.02));
    float wob = fbm(vec2(W.x * 6.0, W.y * 1.2) - vec2(0.0, uTime * 0.25));
    // storm flow, ~2 m/s; the canal runs fuller and faster as the rain comes down (x1.45 in a downpour)
    vec2 v = dir * (0.018 + 0.085 * persp) * (0.8 + 0.4 * wob) * water * (1.0 + 0.45 * smoothstep(0.35, 1.0, R));
    col = flowTex(uv, v, 0.85, wob * 0.6);
    if (persp > 0.5) {
      // close to us the water moves several pixels during an exposure: smear it along the flow (1/30 s),
      // so the painted ripples read as running water, not as crumpled foil
      vec2 ex = v * (0.5 / 30.0) * smoothstep(0.5, 0.75, persp);
      col = (col * 2.0 + flowTex(uv - ex, v, 0.85, wob * 0.6) + flowTex(uv + ex, v, 0.85, wob * 0.6)) * 0.25;
    }
    col = mix(texture2D(uPlate, uv).rgb, col, clamp(wf * 3.0, 0.0, 1.0));
  } else {
    // umbrellas rock a little in the wind about the hand that holds them, slowly (< 0.2 px a frame):
    // typically under half a pixel at the rim, ~2 px at most in a downpour's gusts, ~0.2 px when dry.
    // Only the canopy moves (people.png R, feathered); the people themselves stay as painted.
    vec2 pq = uv * vec2(1920.0, 1080.0), swd = vec2(0.0);
    if (pq.y > 636.0 && pq.y < 774.0 && (pq.x < 400.0 || pq.x > 1500.0)) {
      vec3 pm = peopleAt(pq);
      fig = pm.g;
      if (pm.r > 0.002) {
        vec3 pv = pq.x < 400.0 ? vec3(298.0, 668.0, 1.0) : pq.x < 1600.0 ? vec3(1518.0, 676.0, 2.0) : vec3(1710.0, 703.0, 3.0);
        float amp = (0.2 + 0.55 * smoothstep(0.0, 0.35, R) + 0.7 * R * (0.5 + 0.5 * gust)) / 28.0;   // radians: px at 28 px from the hand
        float th = amp * ((vnoise(vec2(uTime * 0.45, pv.z * 7.0)) - 0.5) * 1.6               // a slow lean with the wind
                        + (vnoise(vec2(uTime * 2.1, pv.z * 3.0)) - 0.5) * 0.9 * (0.3 + 0.7 * gust));   // quick jerks in a gust
        vec2 d = pq - pv.xy;
        float a = -th * pm.r;
        swd = (vec2(cos(a) * d.x - sin(a) * d.y, sin(a) * d.x + cos(a) * d.y) - d) / vec2(1920.0, 1080.0);
      }
    }
    vec3 c0 = skyD > 18.0 ? clouds(uv, skyD, R) : texture2D(uPlate, uv + swd).rgb;
    // leaves stir: a flutter at leaf scale and a slower sway of whole crowns, stronger in a gust.
    // At most ~1.5 px, so crowns move without turning to jelly.
    float fol = clamp((c0.g - 0.5 * (c0.r + c0.b)) * 9.0, 0.0, 1.0) * smoothstep(0.08, 0.2, depth)
              * (1.0 - water) * (1.0 - smoothstep(0.3, 0.6, up)) * (1.0 - fig);
    if (fol > 0.01) {
      float env = 0.35 + 0.65 * (0.4 + 0.6 * gust) * (0.3 + 0.7 * R);
      vec2 fl = vec2(vnoise(uv * vec2(95.0, 70.0) + vec2(uTime * 2.3, uTime * 1.5)),
                     vnoise(uv * vec2(80.0, 90.0) + vec2(-uTime * 1.9, uTime * 2.1))) - 0.5;
      vec2 sw = vec2(vnoise(vec2(uv.x * 7.0 - uTime * 0.7, uv.y * 5.0)), vnoise(vec2(uv.x * 6.0, uv.y * 7.0 - uTime * 0.5))) - 0.5;
      // in the rain's wind the crowns also toss: a quicker sway (~1 Hz, up to ~1.3 px) that grows with the rain and the
      // gusts (an amplitude, never a speed, so a gust or a mode change cannot jump it)
      vec2 sw2 = vec2(vnoise(vec2(uv.x * 11.0 - uTime * 2.6, uv.y * 9.0 + 3.0)),
                      vnoise(vec2(uv.x * 10.0 + 5.0, uv.y * 11.0 - uTime * 2.1))) - 0.5;
      vec2 off = (fl * 1.0 + sw * vec2(2.2, 0.9) * (1.0 + 0.8 * R * gust)) * env * vec2(1.0 / 1920.0, 1.0 / 1080.0);
      vec2 off2 = sw2 * vec2(2.6, 1.0) * R * (0.35 + 0.65 * gust) * vec2(1.0 / 1920.0, 1.0 / 1080.0);
      col = texture2D(uPlate, uv + swd + off * fol + off2 * min(fol * 2.5, 1.0)).rgb;   // whole crowns, not just the greenest leaves
    } else {
      col = c0;
    }
  }
  // white water: sheets fall, foam churns and is carried off
  float ww = max(fx.r, fx.g);
  if (ww > 0.003) {
    float ang = (fx.b * 2.0 - 1.0) * 3.14159265;
    vec2 fd = vec2(cos(ang), sin(ang));
    vec2 fn = vec2(-fd.y, fd.x);
    vec2 lp = vec2(dot(uv, fn), dot(uv, fd)) * vec2(1.0, 16.0 / 9.0);   // across, along the flow
    vec3 base = texture2D(uPlate, uv).rgb;
    float white = smoothstep(0.38, 0.75, lum(base));
    // sheets: the picture slides a little along the fall, fine streaks race down it
    vec3 sheetCol = flowTex(uv, fd * 0.06, 0.3, 0.0);
    float rs = fbm(vec2(lp.x * 420.0, lp.y * 22.0 - uTime * 20.0));   // falls its height in ~0.4 s
    sheetCol *= 0.76 + 0.50 * rs;
    sheetCol += vec3(0.95, 0.93, 0.88) * smoothstep(0.62, 0.9, rs) * 0.22 * white;
    // foam: boils in place and drifts downstream
    vec3 foamCol = flowTex(uv, fd * 0.03, 0.8, 0.3);
    float boil = fbm(vec2(lp.x, lp.y) * 150.0 - fd.yx * 0.0 + vec2(uTime * 0.7, -uTime * 2.2))
               * 0.6 + fbm(lp * 300.0 + vec2(-uTime * 1.3, uTime * 0.9)) * 0.4;
    foamCol *= 0.84 + 0.34 * boil;
    foamCol += vec3(0.96, 0.95, 0.92) * smoothstep(0.6, 0.85, boil) * 0.16 * white;
    vec3 moved = mix(foamCol, sheetCol, fx.r / max(ww, 1e-3));
    col = mix(base, moved, ww * (0.35 + 0.65 * white));
  }

  // people under umbrellas: the picture cannot make them walk, but water runs off their umbrellas.
  // Wet umbrellas still drip now and then when the rain is off; in a downpour the rims shed steadily.
  vec2 pp = uv * vec2(1920.0, 1080.0);
  if (pp.y > 640.0 && pp.y < 772.0 && (abs(pp.x - 296.0) < 24.0 || (pp.x > 1505.0 && pp.x < 1742.0))) {
    float ppx = uCover.y * 1080.0 / uRes.y;
    float P = mix(mix(2.6, 0.75, smoothstep(0.0, 0.35, R)), 0.14, smoothstep(0.35, 1.0, R));   // s between drops at a tip
    // one call with the figure's numbers (three calls tripled the shader's compile time on Windows)
    vec2 T1 = vec2(1685.0, 687.5), T2 = vec2(1737.0, 684.5); vec3 gs = vec3(766.0, 470.0, 37.0);   // D
    if (pp.x < 400.0) { T1 = vec2(278.0, 653.0); T2 = vec2(313.5, 651.0); gs = vec3(700.0, 284.0, 11.0); }   // A
    else if (pp.x < 1600.0) {   // C, held tilted: the water runs to its low edge and leaves from there
      T1 = vec2(1536.5, 672.0); T2 = vec2(1536.0, 672.5); gs = vec3(719.0, 323.0, 23.0); }
    vec2 dr = umbrellaDrips(pp, T1, T2, gs.x, gs.y, gs.z, P, ppx);
    float bg = lum(col);
    float dv = (0.18 + 0.30 * smoothstep(0.6, 0.2, bg)) * (1.0 + 0.35 * smoothstep(0.35, 1.0, R));   // drops catch the sky
    col = mix(col, vec3(0.80, 0.83, 0.86), dr.x * dv);
    col = mix(col, vec3(0.78, 0.81, 0.84), dr.y * 0.22);
  }

  // drifting warm light across the surfaces (the Slipstream relight); it dies as the rain thickens
  vec3 N = texture2D(uNrm, uv).rgb * 2.0 - 1.0;
  float lit = clamp(dot(normalize(N), uLight), 0.0, 1.0);
  float sky = smoothstep(0.06, 0.0, depth);
  col *= 1.0 + (lit - 0.55) * 0.16 * (1.0 - sky) * (1.0 - R) * WARM;
  if (sky > 0.01 && uv.y < 0.62) {
    vec2 sp = uv - vec2(0.33, -0.08);
    float shaft = vnoise(vec2(atan(sp.x, sp.y) * 26.0, uTime * 0.12)) - 0.5;
    col += WARM * shaft * 0.07 * sky * smoothstep(0.62, 0.2, uv.y) * (1.0 - R);
  }

  float glow = fx.b * (1.0 - step(0.68, uv.y));
  col += vec3(1.0, 0.80, 0.52) * glow * glow * 0.10;                 // a little bloom even when dry
  if (R > 0.003) {
    // ---- a downpour's light: flat, cool, colour drained ----
    float farW = smoothstep(0.80, 0.25, depth);              // 0 right in front of us .. 1 in the distance
    float l = lum(col);
    // One light for everything: under a heavy overcast nothing keeps the low sun's warmth, near or far.
    // The picture's golden key light (on the water, the outfall, the concrete) goes to the grey of the
    // sky; greens keep more of their colour (they are lit by the sky, not by the sun).
    float sunW = smoothstep(0.0, 0.10, col.r - col.b);       // how much of this pixel's colour is the sun's
    float noSun = smoothstep(0.35, 1.0, R);                  // a sun shower (drizzle) keeps its sun
    col = mix(col, vec3(l) * vec3(0.975, 0.99, 1.02), (0.10 + 0.32 * farW) * R + 0.42 * sunW * (1.0 - farW) * noSun);
    col = mix(col, vec3(0.42), 0.16 * farW * R);             // and contrast drains with distance
    // close by, wet surfaces lose their dry sheen: darker, a little richer, blacks deeper (not the water:
    // squaring it sharpened the painted ripples under the rail into foil and kept them golden)
    float nearW2 = (1.0 - farW) * (1.0 - water * pf);
    col = mix(col, col * col * 1.35, 0.22 * nearW2 * R);
    col *= 1.0 - 0.07 * R;
    // white water in the rain: aerated, off-white with the sky's cool tint, not the sun's beige
    col = mix(col, vec3(lum(col)) * vec3(0.96, 0.985, 1.02) * (1.0 + 0.10 * ww), 0.75 * ww * noSun);
    float wetM = max(water * pf, smoothstep(0.934, 0.94, uv.y));
    float hi = smoothstep(0.45, 0.85, lum(col));
    col = mix(col, VEIL * lum(col) * 1.2, hi * R * 0.85 * wetM);   // reflections show the grey sky, not the sun
    col = mix(col, vec3(lum(col)), 0.30 * R * wetM);
    col *= vec3(1.0 - 0.05 * R, 1.0, 1.0 + 0.04 * R);              // no sun: the light goes cool

    // ---- rain on the water and the ground ----
    float green = clamp((col.g - max(col.r, col.b)) * 6.0, 0.0, 1.0);
    float hard = max(water, up * (1.0 - green) * smoothstep(0.92, 0.85, depth)) * pf;
    if (hard > 0.01) {
      vec2 i1 = impacts(W, 46.0, 0.50 * R, 1.0);
      vec2 i2 = impacts(W + 0.37, 71.0, 0.40 * R, 2.0);
      float near = smoothstep(0.15, 0.6, persp);            // far impacts are below a pixel
      float pit = max(i1.x, i2.x), crown = max(i1.y, i2.y);
      float hs = hard * (1.0 - fig);                        // drops hit the ground, not the people on it
      float hg = hs * (1.0 - smoothstep(0.2, 0.5, water));  // (on the water: nearRings, below)
      col *= 1.0 - 0.22 * pit * hg * near * R;
      col += vec3(0.86, 0.89, 0.92) * crown * hg * (0.10 + 0.22 * near) * R;
      // the surface turns rough: a fine shimmering stipple
      float st = vnoise(vec2(W.x * 220.0, W.y * 38.0) + vec2(uTime * 3.1, -uTime * 7.3));   // drifts, never re-seeds
      if (water > 0.2) {
        // On the water the pitting is carried toward us at the water's own speed (it used to drift the
        // other way, upstream). As for the picture's water: two copies half a cycle apart, crossfaded,
        // because the speed varies with distance. Drawn out along the flow (the exposure's smear).
        vec2 sv = normalize(uv - VP + vec2(0.0, 0.02)) * (0.018 + 0.085 * persp) * water * (1.0 + 0.45 * smoothstep(0.35, 1.0, R));
        float s0 = fract(uTime / 0.85 + 0.5 * vnoise(uv * 9.0)), s1 = fract(s0 + 0.5);
        vec2 ua = uv - sv * (s0 - 0.5) * 0.85, ub = uv - sv * (s1 - 0.5) * 0.85;
        float pa = max(ua.y - HORIZON, 0.01) / (1.0 - HORIZON), pb = max(ub.y - HORIZON, 0.01) / (1.0 - HORIZON);
        float na = vnoise(vec2((ua.x - VP.x) / pa * 140.0 + 9.0 / pa, 18.0 / pa));
        float nb = vnoise(vec2((ub.x - VP.x) / pb * 140.0 + 9.0 / pb, 18.0 / pb) + 5.3);
        st = mix(st, mix(nb, na, 1.0 - abs(2.0 * s0 - 1.0)), smoothstep(0.2, 0.6, water));
      }
      col *= 1.0 + (st - 0.5) * 0.10 * hs * R;
      // splash mist hanging just above it, thicker in a gust
      float mist = fbm(vec2(W.x * 1.6 - uPh.z, W.y * 0.25 - uTime * 0.12));
      float mz = smoothstep(0.85, 0.35, persp) + 0.35 * up * (1.0 - water);   // far water, or ground
      col = mix(col, VEIL * 1.05, hard * R * clamp(mz, 0.0, 1.0) * (0.06 + 0.20 * smoothstep(0.3, 0.8, mist)) * (0.7 + 0.5 * gust));
      // near water boils: dense short-lived rings roughen it without greying it
      // (further off a ring is a sub-pixel dash: there the stipple above stands for them)
      if (water > 0.3 && persp > 0.45) {
        // the water's mean velocity here (as in the flow above, without its wobble; recomputed rather
        // than carried over from there, which cost 0.65 ms a frame on the Intel GPU even when dry)
        vec2 wv = normalize(uv - VP + vec2(0.0, 0.02)) * (0.018 + 0.085 * persp) * water * (1.0 + 0.45 * smoothstep(0.35, 1.0, R));
        vec2 i3 = nearRings(uv * vec2(1920.0, 1080.0), wv * vec2(1920.0, 1080.0), 0.8 * R, persp);
        float nv = water * R * smoothstep(0.45, 0.75, persp);
        col *= 1.0 - 0.10 * i3.x * nv;
        col += vec3(0.86, 0.89, 0.92) * i3.y * nv * 0.42;
      }
    }

    // ---- the bridge right in front of us: splashes on its ledge and rail, drips from under the rail ----
    float railTop = smoothstep(0.834, 0.838, uv.y) * smoothstep(0.848, 0.844, uv.y);
    float ledge = smoothstep(0.934, 0.94, uv.y);               // the slab at the bottom edge, right in front of us
    float nearHard = max(railTop * smoothstep(0.93, 0.97, depth), ledge);
    if (nearHard > 0.01) {
      vec2 sp = vec2(uv.x * 16.0 / 9.0, uv.y) * vec2(34.0, 34.0 * 2.6);
      vec2 i1 = impacts(sp, 1.0, 0.55 * R, 7.0);
      vec2 i2 = impacts(sp * 1.7 + 0.31, 1.0, 0.45 * R, 9.0);
      float railM = railTop * smoothstep(0.93, 0.97, depth);
      col += vec3(0.88, 0.90, 0.93) * max(i1.y, i2.y) * railM * 0.65 * R;
      col *= 1.0 - 0.15 * max(i1.x, i2.x) * railM * R;
      // splashes at the slab's own scale (see ledgeSplash): droplets catch the sky
      float spl = ledgeSplash(uv * vec2(1920.0, 1080.0), R);
      col = mix(col, vec3(0.95, 0.96, 0.98), min(spl, 1.0) * 0.9 * ledge);
      // a film of water on it reflects the pale sky
      col = mix(col, VEIL * 0.95, ledge * 0.18 * R * (0.6 + 0.4 * fbm(sp * 0.15 + uTime * 0.2)));
    }
    if (pp.y > 852.0 && pp.y < 912.0) {
      float rs = railSplash(pp, R);                                    // in front of whatever is behind
      col = mix(col, vec3(0.90, 0.92, 0.95), rs * 0.85);
    }
    if (uv.y > 0.878 && uv.y < 0.945) {
      // water gathers under the rail in a row of beads that swell, let go and fall to the slab
      float cw = 0.0072;                                            // ~14 px between drip points
      float cx = floor(uv.x / cw);
      vec3 r = h32(vec2(cx, 91.0));
      if (r.x < 0.45 * R) {
        float x0 = (cx + 0.25 + 0.5 * r.y) * cw;
        float P = 0.6 + 1.6 * r.z;                                  // seconds between drips here
        float ph = fract(uTime / P + r.x * 7.0) * P;
        float dx = (uv.x - x0) * 1920.0;                            // in picture pixels
        float fall = ph - (P - 0.24);                               // falls for the last 0.24 s
        if (fall > 0.0) {
          float y = 0.8805 + 0.5 * 2.6 * fall * fall;               // gravity, in picture heights
          float L = max(2.6 * fall / 60.0, 0.002);                  // smear of a 1/60 s exposure
          float dy = (uv.y - y) / L;
          float drop = smoothstep(1.3, 0.3, abs(dx)) * smoothstep(0.0, 0.2, dy + 1.0) * smoothstep(0.1, -0.1, dy);
          col = mix(col, vec3(0.90, 0.92, 0.95), drop * 0.8 * mix(0.3, 1.0, clamp(dy + 1.0, 0.0, 1.0)));   // brightest at the drop, fading up its smear
        } else {
          // a bead swelling under the rail: a little lens, greyer than the dark underside, with the
          // sky's highlight in it
          float grow = clamp(ph / (P - 0.24), 0.0, 1.0);
          float rb = 0.6 + 1.2 * grow;
          vec2 bq = vec2(dx, uv.y * 1080.0 - 951.0 - 1.1 * grow);
          float bead = smoothstep(rb + 0.6, rb - 0.4, length(bq * vec2(1.0, 0.85)));
          float glint = smoothstep(0.9, 0.2, length(bq - vec2(-0.3, 0.35) * rb));
          col = mix(col, vec3(0.64, 0.67, 0.70), bead * 0.6 * grow);
          col = mix(col, vec3(0.95, 0.96, 0.98), glint * bead * 0.75 * grow);
        }
      }
    }

    // ---- the veil: the distance fades into grey-white, in curtains that sweep across ----
    float dist = 1.0 - depth;
    float veil = 0.0;
    if (depth < 0.97) {   // (zero in the last few metres: skip the noise there)
      float curtain = fbm(vec2(s.x * 2.6 - uPh.y, s.y * 0.7 + uTime * 0.02));
      veil = R * (0.02 + 0.78 * pow(dist, 1.9)) * (0.70 + 0.60 * curtain) * smoothstep(0.97, 0.80, depth);
    }
    veil *= 1.0 - 0.6 * ww;
    veil = max(veil, sky * R * 0.80);
    col = mix(col, VEIL * (1.0 + 0.08 * (1.0 - s.y)), clamp(veil, 0.0, 0.92));
    // low scud racing under the cloud base, seen through the rain: ragged darker fragments on a
    // cloud deck in perspective (smaller and slower toward the horizon), faster than the clouds above
    if (skyD > 3.0 && R > 0.35) {
      float yh = max(HORIZON - uv.y, 0.02);
      vec2 cp = vec2((uv.x - VP.x) * 1.7778, 1.0) / yh;
      vec2 q2 = cp * vec2(3.0, 1.4) + vec2(uTime * 0.024, 0.0);           // ~4 px/s at the top
      q2 += (vec2(fbm(q2 * 0.6 + vec2(uTime * 0.012, 1.3)), fbm(q2 * 0.6 + vec2(5.2, -uTime * 0.010))) - 0.5) * 1.2;
      float scud = smoothstep(0.42, 0.80, fbm(q2) + 0.12 * (vnoise(q2 * 5.3) - 0.5));
      float sm = smoothstep(3.0, 16.0, skyD) * smoothstep(0.35, 1.0, R) * smoothstep(0.10, 0.48, yh);   // far scud is lost in the rain
      col = mix(col, VEIL * vec3(0.80, 0.83, 0.87), scud * 0.32 * sm);
    }
    if (farW > 0.0) {
      float sheetsDown = fbm(vec2(s.x * 9.0 + s.y * 1.2 - uTime * 0.3, s.y * 2.2 - uTime * 1.6));
      col = mix(col, VEIL * 1.04, R * farW * 0.10 * smoothstep(0.45, 0.85, sheetsDown));
    }
    // lamps: the rain between us and them scatters their light into a halo
    col += vec3(1.0, 0.80, 0.52) * glow * (0.10 + 0.20 * glow) * R;
    col += vec3(1.0, 0.84, 0.62) * sqrt(glow) * 0.045 * R;          // and a wider, fainter bloom in the wet air

    // ---- falling rain: lit by the sky, so it shows against dark things, barely against bright ----
    vec2 q = gl_FragCoord.xy / uRes.y;
    q.x += q.y * slant + uPar.x * 0.01;
    float d = 0.35 + 0.65 * R;
    float ln = 0.55 + 0.45 * smoothstep(0.2, 0.8, R);      // drizzle falls slower (uPh.w) and draws shorter streaks
    // each sheet only where its depth mask is not zero (the far sheets are hidden behind near things)
    float far = 0.0, far2 = 0.0, mid = 0.0, nearS = 0.0;
    if (depth < 0.86) {
      float band = 0.55 + 0.9 * smoothstep(0.3, 0.8, fbm(vec2(q.x * 1.3 + uPh.x, q.y * 0.5)));
      if (depth < 0.34) far  = streaks(q, 1.0 / 300.0, 1.10, 0.026 * ln, 0.9, 0.40 * d * band, 1.0) * smoothstep(0.34, 0.26, depth);
      if (depth < 0.45) far2 = streaks(q + 0.013, 1.0 / 210.0, 1.30, 0.036 * ln, 1.0, 0.36 * d * band, 5.0) * smoothstep(0.45, 0.36, depth);
      if (depth < 0.62) mid  = streaks(q, 1.0 / 130.0, 1.75, 0.080 * ln, 1.4, 0.36 * d * band, 2.0) * smoothstep(0.62, 0.54, depth);
      nearS = streaks(q, 1.0 / 62.0, 2.55, 0.150 * ln, 2.1, 0.22 * d * band, 3.0) * smoothstep(0.86, 0.78, depth);
    }
    float lens = streaks(q, 1.0 / 14.0, 3.60, 0.34 * ln, 11.0, 0.12 * d, 4.0);   // a few out-of-focus drops right by the lens
    float amt = far * 0.30 + far2 * 0.40 + mid * 0.56 + nearS * 0.78 + lens * 0.5;
    amt *= 0.75 + 0.25 * smoothstep(0.3, 0.8, R);
    amt *= smoothstep(0.0, 0.2, R) * mix(0.7, 1.0, clamp(uRes.y / uPx / 820.0 * 2.0 - 1.0, 0.0, 1.0));   // and fainter on a phone's band
    if (amt > 0.0) {   // (most pixels of a frame have no drop on them)
      float nearW = clamp((mid * 0.4 + nearS + lens * 0.3) / max(amt, 1e-3), 0.0, 1.0);   // near drops catch more light
      // A falling drop shows a blurred average of everything around it (about 0.66 here): brighter than
      // dark foliage, about the same as the bright sky, a touch darker than the brightest of it.
      vec3 dropCol = mix(vec3(0.64, 0.665, 0.69), vec3(0.76, 0.785, 0.81), nearW) + vec3(1.0, 0.78, 0.5) * sqrt(clamp(glow, 0.0, 1.0)) * 1.1;
      float lampL = sqrt(clamp(glow, 0.0, 1.0));
      float showDark = 0.10 + 0.78 * smoothstep(0.02, 0.30, 0.74 - lum(col));        // vanish over bright sky
      float shower = 1.0 - smoothstep(0.3, 0.7, R);
      float sunlit = shower * smoothstep(0.42, 0.70, lum(texture2D(uPlate, uv).rgb)) * smoothstep(0.66, 0.2, s.y);
      float vis = mix(showDark, 1.5, sunlit) * mix(1.0, 0.24, shower * (1.0 - sunlit)) + lampL * 1.5;
      dropCol = mix(dropCol, vec3(1.0, 0.9, 0.72), sunlit * 0.85);            // backlit drops glitter warm
      col = mix(col, dropCol, clamp(amt * 0.75 * vis, 0.0, 0.9));
      col += vec3(0.9, 0.92, 0.95) * clamp(amt, 0.0, 1.0) * 0.035;   // and a glint of the sky in it
    }
  }
  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

// ---------- the runtime ----------

const root = document.getElementById('cine');
if (!root) return;
const Q = new URLSearchParams(location.search);
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const NARROW = matchMedia('(max-width: 760px)');   // the CSS's phone layout: the picture is a band
const GAUGES = 'https://api-open.data.gov.sg/v2/real-time/api/rainfall';
const canvas = document.getElementById('cine-gl');
const statusEl = document.getElementById('cine-status');
const dotEl = document.getElementById('cine-dot');
const timeEl = document.getElementById('cine-time');
const segBtns = Array.from(root.querySelectorAll('.cine-seg [data-mode]'));

const st = {
  gl: null, onScreen: true, pageVisible: document.visibilityState === 'visible', reduced: REDUCED,
  mode: LEVELS[Q.get('rain')] !== undefined ? Q.get('rain') : 'live',
  live: null, rain: 0, rainV: 0, target: 0, par: [0, 0], parTarget: [0, 0], push: 0,
  raf: 0, last: 0, fps: 30, frames: 0, lastFetch: 0, scale: 1, late: 0,
  K: null,    // the clock (see clockAdvance)
  fail: '',   // why the still picture is showing instead, if it is: for the browser checks
};
window.__cine = st;   // read by the browser checks

function setTarget() {
  if (st.mode === 'live') st.target = st.live && st.live.ok ? st.live.level : (st.live ? 0.6 : 0);
  else st.target = LEVELS[st.mode];
  // the still picture (reduced motion, or no WebGL) greys over too, so it never shows sun under "Raining now"
  root.dataset.wet = st.target >= 0.5 ? 'heavy' : st.target > 0.05 ? 'light' : '';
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
if (REDUCED) { st.fail = 'reduced-motion'; return; }   // the still picture stays; no WebGL, no extra downloads

try { G = initGL(); } catch (e) { G = null; }
if (!G) { st.fail = st.fail || 'no-webgl'; return; }

function initGL() {
  const gl = canvas.getContext('webgl', { antialias: false, alpha: false, premultipliedAlpha: false, powerPreference: 'low-power' });
  if (!gl) return null;
  // The shader needs 32-bit floats. With only 16-bit ones (some older phone GPUs have no highp in
  // fragment shaders) its pixel positions, hashes and clock fall apart (checked by emulating them):
  // keep the still picture there. ?test&prec=low pretends to be such a GPU.
  const hp = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
  if (!hp || hp.precision < 20 || (Q.has('test') && Q.get('prec') === 'low')) { st.fail = 'no-highp'; return null; }
  canvas.addEventListener('webglcontextlost', e => {
    e.preventDefault();   // ask for it back
    // hide the canvas at once (its contents are gone; a fade would show them blank over the picture)
    canvas.style.transition = 'none'; canvas.classList.remove('on'); void canvas.offsetWidth; canvas.style.transition = '';
    G.ready = false; st.gl = null; st.fail = 'context-lost'; stop();
  });
  canvas.addEventListener('webglcontextrestored', () => { boot(); });
  return { gl, U: null, ready: false, imgs: null };
}

// Compile and link without blocking the page. Uncached, this shader takes seconds to compile on
// Windows (measured 4.5 s on the laptop's Intel GPU): asked for its status straight away, the browser
// would freeze the page for that long. With KHR_parallel_shader_compile the status is polled instead.
function link() {
  const gl = G.gl;
  const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const vs = mk(gl.VERTEX_SHADER, VERT), fs = mk(gl.FRAGMENT_SHADER, FRAG);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  const par = gl.getExtension('KHR_parallel_shader_compile');
  return new Promise((res, rej) => {
    const check = () => {
      if (gl.isContextLost()) return rej(new Error('context lost'));
      if (par && !gl.getProgramParameter(prog, par.COMPLETION_STATUS_KHR)) return void setTimeout(check, 40);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return rej(new Error(gl.getShaderInfoLog(fs) || gl.getProgramInfoLog(prog)));
      res(prog);
    };
    setTimeout(check, 0);
  });
}

function useProgram(prog) {
  const gl = G.gl;
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, 'p');
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const U = {};
  ['uPlate', 'uAux', 'uNrm', 'uFx', 'uSky', 'uPeople', 'uCover', 'uRes', 'uTime', 'uRain', 'uPx', 'uPush', 'uPar', 'uGust', 'uPh', 'uLight']
    .forEach(n => { U[n] = gl.getUniformLocation(prog, n); });
  ['uPlate', 'uAux', 'uNrm', 'uFx', 'uSky', 'uPeople'].forEach((n, i) => gl.uniform1i(U[n], i));
  G.U = U;
  // The first draw with a new program costs ~90 ms more on Windows (the driver finishes the shader
  // then): do it now, into one pixel, while the textures are still loading and the picture shows.
  gl.viewport(0, 0, 1, 1);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function loadImage(src) {
  // resolve on onload; decode() is never awaited (it can stall in a hidden tab)
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
}
// Decoded off the main thread (createImageBitmap): uploading an undecoded <img> decodes it during
// texImage2D, on the main thread (measured ~270 ms for the 1920 plate, ~400 ms for all six).
function toBitmap(img) {
  if (typeof createImageBitmap !== 'function') return Promise.resolve(img);
  return createImageBitmap(img, { premultiplyAlpha: 'none', colorSpaceConversion: 'default' }).catch(() => img);
}

function texture(unit, img) {
  const gl = G.gl, t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  // RGBA: a decoded bitmap is RGBA already, and RGB made the browser repack it (twice as slow)
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
}

function resize() {
  if (!G.ready) return;
  const r = canvas.getBoundingClientRect();   // on phones the picture is a band above the words
  const tier = rasterTier(NARROW.matches, devicePixelRatio, navigator.hardwareConcurrency);
  const [w, h] = backingSize(r.width, r.height, devicePixelRatio, tier, st.scale);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const gl = G.gl;
  gl.viewport(0, 0, w, h);
  gl.uniform4fv(G.U.uCover, coverRect(w, h, 0.505, 0.55, 0.965));
  gl.uniform2f(G.U.uRes, w, h);
  gl.uniform1f(G.U.uPx, w / Math.max(1, r.width));
  paint();
}

// Advance the rain level, the parallax and the clock to `now` (the time of this frame).
function step(now) {
  const gap = st.last ? now - st.last : 0;
  const k = 1 - Math.pow(0.97, gap / 16.667 || 1);
  [st.rain, st.rainV] = rainFollow(st.rain, st.rainV, st.target, Math.min(gap / 1000, 0.25));
  st.par[0] += (st.parTarget[0] - st.par[0]) * k;
  st.par[1] += (st.parTarget[1] - st.par[1]) * k;
  // a paused loop (tab hidden, hero scrolled away) resumes where it was, not where the wall clock
  // is; slow frames (down to 4 a second) still keep real time
  clockAdvance(st.K, Math.min(gap / 1000, 0.25), st.rain);
}

// One time state into the uniforms. par: parallax, or null for the pointer plus a slow drift.
function setTime(T, par) {
  const gl = G.gl, U = G.U, ph = phases(T);
  gl.uniform1f(U.uTime, T.c);
  gl.uniform1f(U.uGust, gustAt(T.g));
  gl.uniform4f(U.uPh, ph[0], ph[1], ph[2], ph[3]);
  const lx = 0.55 * Math.sin(T.g * 0.045), ll = Math.hypot(lx, 0.55, 0.62);
  gl.uniform3f(U.uLight, lx / ll, 0.55 / ll, 0.62 / ll);   // the warm light drifting across the surfaces
  if (par) gl.uniform2f(U.uPar, par[0], par[1]);
  else gl.uniform2f(U.uPar, st.par[0] + 0.25 * Math.sin(T.g * 0.07), st.par[1] + 0.2 * Math.sin(T.g * 0.05));
}

function paint(par) {
  const gl = G.gl, K = st.K;
  gl.uniform1f(G.U.uRain, st.rain);
  gl.uniform1f(G.U.uPush, st.push);
  setTime(K.a, par);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  if (K.b) {   // the clock's wrap: the new loop fades in over the old one
    setTime(K.b, par);
    gl.enable(gl.BLEND);
    gl.blendColor(0, 0, 0, dissolveWeight(K));
    gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.BLEND);
  }
  st.frames++;
}

function frame(now) {
  st.raf = 0;
  if (!shouldRun(st)) return;
  const gap = now - st.last;
  if (gap >= 1000 / st.fps - 2) {
    // frames arriving late for a second or more: draw fewer pixels (not counted while the two
    // clocks are crossfaded, which draws twice for two seconds an hour)
    st.late = gap > 1000 / st.fps * 1.5 && st.last && !st.K.b ? st.late + 1 : 0;
    if (st.late > st.fps && st.scale > 0.4) { st.scale = Math.max(0.4, st.scale * 0.8); st.late = 0; resize(); }
    step(now); paint(); st.last = now;
  }
  st.raf = requestAnimationFrame(frame);
}
function start() { if (!st.raf && G && G.ready && shouldRun(st)) st.raf = requestAnimationFrame(frame); }
function stop() { if (st.raf) cancelAnimationFrame(st.raf); st.raf = 0; }

new IntersectionObserver(es => { st.onScreen = es[es.length - 1].isIntersecting; st.onScreen ? start() : stop(); })
  .observe(root);
let rq = 0;
{ const ro = new ResizeObserver(() => { if (!rq) rq = requestAnimationFrame(() => { rq = 0; resize(); }); });
  ro.observe(root); ro.observe(canvas); }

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

// ?test&plate=NAME loads hero/NAME.jpg instead, so frames can be compared plate by plate
const testPlate = Q.has('test') && /^[\w-]+$/.test(Q.get('plate') || '') ? `hero/${Q.get('plate')}.jpg` : '';
const SOURCES = [testPlate || plateFor(NARROW.matches, innerWidth, devicePixelRatio),
  'hero/layers.jpg', 'hero/normal.jpg', 'hero/fx.png', 'hero/sky.png', 'hero/people.png'];

// Link the shader and load the pictures side by side; the still picture shows until the first
// frame is drawn, and stays if anything fails. Called again when a lost context comes back
// (the decoded pictures are kept).
function boot() {
  const gl = G.gl;
  G.ready = false;
  if (!G.imgs) G.imgs = Promise.all(SOURCES.map(s => loadImage(s).then(toBitmap)));
  const tick = () => new Promise(res => setTimeout(res, 0));
  return Promise.all([link().then(useProgram), G.imgs]).then(async ([, imgs]) => {
    for (let i = 0; i < imgs.length; i++) {   // one upload per task, so none holds up the page long
      if (gl.isContextLost()) return;
      texture(i, imgs[i]);
      await tick();
    }
    if (gl.isContextLost()) return;
    G.ready = true;
    st.gl = gl; st.fail = '';
    resize();   // sizes the canvas and draws the first frame
    canvas.classList.add('on');
    start();
    if (Q.has('test')) testHooks();
  }).catch(e => {   // the still picture stays
    st.fail = gl.isContextLost() ? 'context-lost' : 'setup';
    if (Q.has('test')) st.error = String(e && e.message || e);
  });
}
st.K = { a: clockAt(0, 0), b: null };
boot();

// Test hooks (?test only): exact frames for the browser checks.
function testHooks() {
  const size = (w, h) => {
    const gl = G.gl, U = G.U;
    canvas.width = w; canvas.height = h;
    gl.viewport(0, 0, w, h);
    gl.uniform4fv(U.uCover, coverRect(w, h, 0.505, 0.55, 0.965));
    gl.uniform2f(U.uRes, w, h); gl.uniform1f(U.uPx, 1);
  };
  // the frame at time t (s since the clock's origin) and rain level, parallax par
  window.__cineFrame = (t, rain, w, h, par) => {
    stop(); st.mode = 'test'; size(w, h);
    st.K = { a: clockAt(t, rain), b: null }; st.rain = st.target = rain; st.rainV = 0; st.push = 0;
    paint(par || [0, 0]);
    return canvas.toDataURL('image/png');
  };
  // the runtime's own path: start the clock at t0 (or keep it, t0 = null), advance n frames of
  // 1/30 s, draw the last one (with the wrap's crossfade, if it is due)
  window.__cineRun = (t0, rain, w, h, n) => {
    stop(); st.mode = 'test'; size(w, h);
    if (t0 !== null) st.K = { a: clockAt(t0, rain), b: null };
    st.rain = st.target = rain; st.rainV = 0; st.push = 0; st.par = [0, 0];
    for (let i = 0; i < n; i++) clockAdvance(st.K, 1 / 30, rain);
    paint();
    return { url: canvas.toDataURL('image/png'), c: st.K.a.c, b: st.K.b ? st.K.b.c : null, w: dissolveWeight(st.K) };
  };
  // a change of rain mode through the runtime's own step(): start at t0 with rain `from`, then each
  // __cineRampStep(n) advances n frames of 1/30 s toward `to` and draws the last one
  window.__cineRampStart = (t0, from, to, w, h) => {
    stop(); st.mode = 'test'; size(w, h);
    st.K = { a: clockAt(t0, from), b: null }; st.rain = from; st.rainV = 0; st.target = to;
    st.push = 0; st.par = [0, 0]; st.parTarget = [0, 0]; st.last = 1000;
  };
  window.__cineRampStep = n => {
    for (let i = 0; i < n; i++) { step(st.last + 1000 / 30); st.last += 1000 / 30; }
    paint([0, 0]);
    return { url: canvas.toDataURL('image/png'), rain: st.rain, c: st.K.a.c };
  };
}
})();
