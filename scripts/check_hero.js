// Checks the opening screen's pure logic without a browser:
//   node scripts/check_hero.js
// (the shader and the loop are checked in a real browser; see dashboard/README.md)
const assert = require('assert');
const H = require('../dashboard/hero.js');

const stations = [{ id: 'S1', name: 'Ang Mo Kio' }, { id: 'S2', name: 'Changi' }, { id: 'S3', name: 'Jurong' }, { id: 'S4', name: 'Tuas' }];
const reply = vals => ({ code: 0, data: { stations, readings: [{ timestamp: '2026-12-22T20:50:00+08:00',
  data: vals.map((v, i) => ({ stationId: `S${i + 1}`, value: v })) }], readingUnit: 'mm' } });
let n = 0; const ok = (c, m) => { assert.ok(c, m); n++; };

// dry
let s = H.rainFromReadings(reply([0, 0, 0, 0]));
ok(s.ok && s.wet === 0 && s.level === 0 && s.time === '20:50', 'dry reply');
ok(/Dry right now at all 4 rain gauges/.test(H.statusText(s)), 'dry text');
// light rain at one gauge: 0.2 mm in 5 min = 2.4 mm/hr
s = H.rainFromReadings(reply([0.2, 0, 0, 0]));
ok(s.wet === 1 && s.maxName === 'Ang Mo Kio' && Math.abs(s.maxMmHr - 2.4) < 1e-9, 'light reply');
ok(s.level >= 0.2 && s.level < 0.55, `light level ${s.level}`);
ok(/1 of 4 rain gauges.*about 2 mm an hour, at Ang Mo Kio \(light rain\)/.test(H.statusText(s)), H.statusText(s));
// downpour everywhere: 6 mm in 5 min = 72 mm/hr
s = H.rainFromReadings(reply([6, 5, 4, 6]));
ok(s.level === 1 && /heavy rain/.test(H.statusText(s)), 'downpour');
// more rain never shows less
const lv = [[0, 0, 0, 0.2], [0, 0, 0.2, 0.2], [0, 0.5, 0.5, 0.5], [2, 2, 2, 2], [6, 6, 6, 6]].map(v => H.rainFromReadings(reply(v)).level);
ok(lv.every((x, i) => i === 0 || x >= lv[i - 1]), `monotonic ${lv}`);
// broken replies fall back, never throw
for (const bad of [null, {}, { data: {} }, { data: { readings: [] } }, { data: { readings: [{ data: [] }] } },
                   { data: { readings: [{ data: [{ stationId: 'S1', value: null }] }] } }]) {
  s = H.rainFromReadings(bad);
  ok(s.ok === false && /unavailable/.test(H.statusText(s)), 'bad reply');
}
// the real reply saved from the live feed (if present)
try {
  const real = require(process.argv[2] || '');
  s = H.rainFromReadings(real); ok(s.ok && s.total > 80, `real reply: ${H.statusText(s)}`);
} catch (e) { if (process.argv[2]) throw e; }

// cover: the crop keeps 16:9 inside [0,1] for wide, tall and exact screens
for (const [w, h] of [[1920, 937], [390, 760], [1600, 900], [3840, 1000]]) {
  const [sx, sy, ox, oy] = H.coverRect(w, h, 0.505, 0.55, 0.965);
  ok(ox >= 0 && oy >= 0 && ox + sx <= 1 + 1e-9 && oy + sy <= 1 + 1e-9, `cover inside ${w}x${h}`);
  ok(Math.abs((sx * 16) / (sy * 9) - w / h) < 1e-6, `cover aspect ${w}x${h}`);
}
// raster budget: never above the cap, never above CSS x 1.5
for (const [w, h, dpr, small] of [[1920, 937, 1, false], [2560, 1300, 2, false], [3840, 2000, 1.5, false], [390, 760, 3, true]]) {
  const [bw, bh] = H.backingSize(w, h, dpr, small);
  ok(bw * bh <= (small ? 0.6e6 : 1.2e6) * 1.001 && bw <= Math.round(w * 1.5), `budget ${w}x${h}@${dpr} -> ${bw}x${bh}`);
}
// phones (narrow, dpr >= 2, > 4 cores): up to 2x CSS and 0.8 MP; a 393x443 band at 3x gets 2x
for (const [w, h, dpr] of [[393, 443, 3], [430, 485, 3], [360, 416, 2]]) {
  const [bw, bh] = H.backingSize(w, h, dpr, 'phone');
  ok(bw * bh <= 0.8e6 * 1.001 && bw <= Math.round(w * 2), `phone budget ${w}x${h}@${dpr} -> ${bw}x${bh}`);
}
ok(H.backingSize(393, 443, 3, 'phone')[0] === 786, 'phone band at 3x is drawn at 2x');
ok(H.rasterTier(true, 3, 8) === 'phone' && H.rasterTier(true, 3, 4) === 'small' && H.rasterTier(true, 1.5, 8) === 'small'
  && H.rasterTier(false, 2, 8) === 'desk' && H.rasterTier(false, 1, 4) === 'small', 'raster tiers');
// plates: phones the 1664 px plate, desktops 1920 (1280 only for small backing stores)
ok(H.plateFor(true, 393, 3) === 'hero/plate_1664.jpg' && H.plateFor(false, 1440, 1) === 'hero/plate_1920.jpg'
  && H.plateFor(false, 1280, 1.5) === 'hero/plate_1920.jpg' && H.plateFor(false, 1100, 1) === 'hero/plate_1280.jpg'
  && H.plateFor(false, 844, 3) === 'hero/plate_1920.jpg', 'plate choice (same as the poster srcset)');
// lowering the scale lowers the pixel count
ok(H.backingSize(1920, 937, 1.5, false, 0.5)[0] * H.backingSize(1920, 937, 1.5, false, 0.5)[1] <= 0.3e6 * 1.01, 'scale 0.5 = quarter pixels');
// the loop runs only when everything allows it
const base = { gl: {}, onScreen: true, pageVisible: true, reduced: false };
ok(H.shouldRun(base), 'runs when visible');
for (const k of ['gl', 'onScreen', 'pageVisible']) ok(!H.shouldRun({ ...base, [k]: k === 'gl' ? null : false }), `stops without ${k}`);
ok(!H.shouldRun({ ...base, reduced: true }), 'stops under reduced motion');
// the people masks: the shader's figure boxes and atlas slots match scripts/build_hero_people.py
{
  const fs = require('fs'), path = require('path');
  const js = fs.readFileSync(path.join(__dirname, '..', 'dashboard', 'hero.js'), 'utf8');
  const py = fs.readFileSync(path.join(__dirname, 'build_hero_people.py'), 'utf8');
  const shader = [...js.matchAll(/b = vec4\(([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)\); slot = ([\d.]+);/g)]
    .map(m => m.slice(1, 6).map(Number).join(','));
  const built = [...py.matchAll(/'[A-Z]': \(\((\d+), (\d+), (\d+), (\d+)\), (\d+),/g)]
    .map(m => m.slice(1, 6).map(Number).join(','));
  ok(shader.length === 3 && shader.join(';') === built.join(';'), `people boxes: shader ${shader.join(';')} vs build ${built.join(';')}`);
}
// the clock: gusts in 0..1; stepping frame by frame matches the integral; the phases never jump
{
  let g = [], k = 0;
  for (let t = 0; t < 600; t += 0.37) g.push(H.gustAt(t));
  ok(g.every(x => x >= 0 && x <= 1) && Math.max(...g) > 0.9 && Math.min(...g) < 0.1, 'gusts span 0..1');
  const K = { a: H.clockAt(0, 1), b: null };
  for (let i = 0; i < 30 * 120; i++) H.clockAdvance(K, 1 / 30, 1);
  const ex = H.clockAt(120, 1);
  ok(Math.abs(K.a.ig - ex.ig) < 1e-3 && Math.abs(K.a.fall - ex.fall) < 1e-9 && Math.abs(K.a.c - 120) < 1e-9, `frame steps match the integral ${K.a.ig} ${ex.ig}`);
  // the phases move by about (speed x one frame), never by (speed change x elapsed time)
  let worst = 0, T = H.clockAt(2990, 1), p0 = H.phases(T);
  for (let i = 0; i < 30 * 60; i++) { T = H.clockStep(T, 1 / 30, 1); const p1 = H.phases(T); worst = Math.max(worst, ...p1.map((v, j) => Math.abs(v - p0[j]))); p0 = p1; }
  ok(worst < 0.04, `phase steps per frame at t ~ 3000 s: max ${worst.toFixed(4)}`);
  // the wrap: the new loop fades in from 0 to 1 over DISSOLVE seconds, then takes over at clock DISSOLVE
  const W = { a: H.clockAt(H.LOOP - 0.5, 1), b: null }; let wPrev = 0, maxStep = 0, took = false;
  for (let i = 0; i < 30 * 4; i++) {
    H.clockAdvance(W, 1 / 30, 1); const w = H.dissolveWeight(W);
    if (W.b) { maxStep = Math.max(maxStep, w - wPrev); wPrev = w; }
    if (!W.b && W.a.c < 3 && !took) { took = Math.abs(W.a.c - H.DISSOLVE) < 0.04; }
  }
  ok(took && maxStep < 0.03 && Math.abs(W.a.c - 3.5) < 1e-6, `clock wraps with a ${H.DISSOLVE} s crossfade (max weight step ${maxStep.toFixed(3)})`);
  // LOOP must be a whole number of every repeating cycle in the shader (flowTex periods, the clouds' P)
  const fs = require('fs'), path = require('path');
  const js = fs.readFileSync(path.join(__dirname, '..', 'dashboard', 'hero.js'), 'utf8');
  const periods = [...js.matchAll(/flowTex\([^;]*?, ([\d.]+), [^;]*?\);/g)].map(m => +m[1])
    .concat([...js.matchAll(/float P = ([\d.]+);\s+\/\/ copies/g)].map(m => +m[1]));
  ok(periods.length >= 4 && periods.every(p => Math.abs(H.LOOP / p - Math.round(H.LOOP / p)) < 1e-6), `LOOP ${H.LOOP} s is a multiple of ${periods.join(', ')}`);
  // no speed x elapsed time in the shader where the speed changes (gusts): those must be uPh phases
  ok(!/uTime \* \([^)]*gust/.test(js) && !/uTime \* [\d.]+ \* \(1\.0 \+ gust\)/.test(js), 'no gust-dependent speed multiplies uTime');
}
// a change of rain mode eases in and out: small first frame, no overshoot, ~90% at 2 s, the same
// curve at 30 and 60 fps, and it settles exactly on the target
{
  const run = (fps, from, to, secs) => { let x = from, v = 0; const xs = [x];
    for (let i = 0; i < fps * secs; i++) { [x, v] = H.rainFollow(x, v, to, 1 / fps); xs.push(x); } return xs; };
  const up = run(30, 0, 1, 6), steps = up.slice(1).map((x, i) => x - up[i]);
  ok(up[1] < 0.005 && steps[0] < steps[10], `rain change eases in (first frame ${up[1].toFixed(4)})`);
  ok(steps.every(d => d >= 0) && Math.max(...steps) < 0.03 && up.every(x => x <= 1), `no jump, no overshoot (max ${Math.max(...steps).toFixed(4)} a frame)`);
  ok(up[60] > 0.85 && up[60] < 0.95 && up[up.length - 1] === 1, `about 90% after 2 s (${up[60].toFixed(3)}), then exactly there`);
  const up60 = run(60, 0, 1, 2);
  ok(Math.abs(up60[120] - up[60]) < 1e-9, 'the same curve at 60 fps');
  // a new target mid-change (downpour, then back to drizzle at 0.5 s) never leaves [0, 1]
  let x = 0, v = 0; for (let i = 0; i < 15; i++) [x, v] = H.rainFollow(x, v, 1, 1 / 30);
  let hi = 0; for (let i = 0; i < 180; i++) { [x, v] = H.rainFollow(x, v, 0.35, 1 / 30); hi = Math.max(hi, x); }
  ok(x === 0.35 && hi < 0.45, `a switch mid-change carries on a little (to ${hi.toFixed(3)}), then settles on the new level`);
}
console.log(`check_hero: ${n} checks passed`);
