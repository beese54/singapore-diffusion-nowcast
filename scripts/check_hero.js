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
console.log(`check_hero: ${n} checks passed`);
