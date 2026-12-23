// now.js -- Phase 4: "Right now in Singapore" (live rain gauges) and the drain diagram.
//
// Right now: hero.js fetches NEA's rain gauges from data.gov.sg every 5 minutes and dispatches
// the raw reply as a 'sg-gauges' event (also kept in window.__gauges). This file draws every gauge
// on the OpenStreetMap coastline from data.json, coloured with the radar's rain scale. No second
// request: one fetch serves the whole page.
//
// Drain: the 27 Sep flood site from story.json (rain series, drain alert, flash flood; all
// checked by scripts/check_dashboard_numbers.py). Below PUB's 90% alert line the level is shown
// as "not published", because the sensor publishes nothing until then.
//
// Needs app.js's globals LEVELS and COLORS (classic scripts share one global scope).
(function nowMain() {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const sv = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const RAIN_LEVELS = (typeof LEVELS !== 'undefined') ? LEVELS : [0.5, 1, 2, 5, 10, 20, 30, 50, 100];
  const RAIN_COLORS = (typeof COLORS !== 'undefined') ? COLORS : ['#c6e8ff', '#7cc3f5', '#2f8fd8', '#3fbf4f', '#f2e03c', '#f59a23', '#e8321e', '#9b1bb5'];
  const colourOf = (mmHr) => { let k = 0; for (let i = 0; i < 8; i++) if (mmHr >= RAIN_LEVELS[i]) k = i; return RAIN_COLORS[k]; };
  const dataP = fetch('data/data.json').then((r) => r.json());
  const storyP = fetch('data/story.json').then((r) => r.json());

  // ── Right now ────────────────────────────────────────────────────────────
  const nowSvg = $('now-svg');
  let base = null, gaugesSeen = false;

  function drawBase(D) {
    const W = D.grid.w, H = D.grid.h;
    nowSvg.setAttribute('viewBox', `0 0 ${W - 1} ${H - 1}`);
    nowSvg.replaceChildren();
    sv('rect', { x: 0, y: 0, width: W - 1, height: H - 1, class: 'now-sea' }, nowSvg);
    const g = sv('g', { class: 'now-coast' }, nowSvg);
    for (const d of D.coast) sv('path', { d }, g);
    base = { D, W, H, dots: sv('g', {}, nowSvg) };
  }

  function px(lat, lon) {
    const [la0, la1] = base.D.grid.lat, [lo0, lo1] = base.D.grid.lon;
    return [(lon - lo0) / (lo1 - lo0) * (base.W - 1), (la1 - lat) / (la1 - la0) * (base.H - 1)];
  }

  function drawGauges(json) {
    gaugesSeen = true;
    const d = json && json.data, r = d && d.readings && d.readings[0];
    const status = $('now-status'), top = $('now-top');
    if (!base) return;                       // data.json not in yet: drawn again when it is
    base.dots.replaceChildren();
    if (!r || !Array.isArray(r.data) || !r.data.length) {
      status.textContent = 'The live rain gauges could not be reached just now, so the map shows no readings.';
      top.replaceChildren();
      return;
    }
    const where = {};
    (d.stations || []).forEach((s) => { where[s.id] = s; });
    const vals = r.data.filter((x) => typeof x.value === 'number' && x.value >= 0 && where[x.stationId] && where[x.stationId].location);
    const wet = vals.filter((x) => x.value > 0).sort((a, b) => b.value - a.value);
    const time = String(r.timestamp || '').slice(11, 16);
    // dry gauges first, so the wet ones sit on top
    for (const x of [...vals.filter((v) => !(v.value > 0)), ...wet.slice().reverse()]) {
      const s = where[x.stationId], [cx, cy] = px(s.location.latitude, s.location.longitude);
      if (cx < -2 || cy < -2 || cx > base.W + 1 || cy > base.H + 1) continue;
      const mmHr = x.value * 12;
      const c = x.value > 0
        ? sv('circle', { cx, cy, r: 1.9 + Math.min(mmHr / 50, 1) * 2.2, fill: colourOf(mmHr), class: 'now-wet' }, base.dots)
        : sv('circle', { cx, cy, r: 1.25, class: 'now-dry' }, base.dots);
      sv('title', {}, c).textContent = `${s.name}: ${x.value > 0 ? `about ${Math.round(mmHr)} mm an hour` : 'dry'}`;
    }
    if (!wet.length) {
      status.textContent = `Dry at all ${vals.length} rain gauges at ${time} SGT.`;
      top.replaceChildren();
    } else {
      const h = Math.round(wet[0].value * 12);
      status.textContent = `Raining at ${wet.length} of ${vals.length} rain gauges at ${time} SGT. ` +
        `Heaviest: about ${h} mm an hour (${h >= 10 ? 'heavy rain' : 'light rain'}).`;
      top.replaceChildren(...wet.slice(0, 3).map((x) => {
        const li = document.createElement('li');
        li.innerHTML = `<i style="background:${colourOf(x.value * 12)}"></i>`;
        li.append(`${where[x.stationId].name}: about ${Math.round(x.value * 12)} mm an hour`);
        return li;
      }));
    }
  }

  function nowKey() {
    $('now-key').innerHTML = `Rain now <span class="now-bar">${RAIN_COLORS.map((c) => `<i style="background:${c}"></i>`).join('')}</span> ` +
      `drizzle to downpour <span class="now-dot"></span> dry gauge · NEA's rain gauges via data.gov.sg`;
  }

  if (nowSvg) {
    nowKey();
    document.addEventListener('sg-gauges', (e) => drawGauges(e.detail));
    dataP.then((D) => {
      drawBase(D);
      if (window.__gauges !== undefined) drawGauges(window.__gauges);
    }).catch(() => { $('now-status').textContent = 'The map could not be loaded.'; });
    setTimeout(() => {                      // hero.js never answered (blocked or failed to load)
      if (!gaugesSeen && window.__gauges === undefined) drawGauges(null);
    }, 12000);
  }

  // ── The drain ────────────────────────────────────────────────────────────
  const drainSvg = $('drain-svg');
  if (!drainSvg) return;
  const toMin = (s) => +s.slice(0, 2) * 60 + +s.slice(3, 5);
  const fromMin = (m) => `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;

  storyP.then((S) => {
    const st = S.storms[0], F = S.facts, ser = st.series.site;
    const alert = toMin(F['s1.site_alert'].value), flood = toMin(F['s1.flood'].value);
    const full = F.drain_full.value / 100, heavy = F.heavy.value;
    const T0 = toMin('10:30'), T1 = toMin('12:30');
    const steps = ser.times.map((t, k) => ({ t: toMin(t), r: ser.mm_hr[k] })).filter((x) => x.t >= T0 && x.t <= T1);
    const range = $('drain-t'), out = $('drain-t-out'), state = $('drain-state'), play = $('drain-play');
    range.max = steps.length - 1;
    const startAt = Math.max(0, steps.findIndex((x) => x.t >= alert));
    range.value = startAt;

    // the drain: a concrete channel under the street, PUB's alert line at 90% of its depth
    const VW = 260, VH = 230, street = 58, x0 = 58, x1 = 202, bottom = 212;
    const lineY = bottom - full * (bottom - street);
    drainSvg.setAttribute('viewBox', `0 0 ${VW} ${VH}`);
    const defs = sv('defs', {}, drainSvg);
    const pat = sv('pattern', { id: 'drain-hatch', width: 7, height: 7, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, defs);
    sv('rect', { width: 7, height: 7, class: 'dr-hatch-bg' }, pat);
    sv('line', { x1: 0, y1: 0, x2: 0, y2: 7, class: 'dr-hatch' }, pat);
    const rainG = sv('g', { class: 'dr-rain' }, drainSvg);
    sv('rect', { x: 4, y: street, width: x0 - 4, height: 10, class: 'dr-road' }, drainSvg);
    sv('rect', { x: x1, y: street, width: VW - 4 - x1, height: 10, class: 'dr-road' }, drainSvg);
    const unknown = sv('rect', { x: x0, y: street, width: x1 - x0, height: bottom - street, fill: 'url(#drain-hatch)' }, drainSvg);
    const water = sv('rect', { x: x0, y: lineY, width: x1 - x0, height: bottom - lineY, class: 'dr-water' }, drainSvg);
    const over = sv('rect', { x: 4, y: street - 9, width: VW - 8, height: 9, rx: 3, class: 'dr-water dr-over' }, drainSvg);
    sv('path', { d: `M${x0},${street} V${bottom} H${x1} V${street}`, class: 'dr-wall' }, drainSvg);
    sv('line', { x1: x0 - 6, y1: lineY, x2: x1 + 30, y2: lineY, class: 'dr-line' }, drainSvg);
    // the alert line's label sits beside the drain, under the pavement, clear of the water
    const lineT = sv('text', { x: x1 + 8, y: lineY + 16, class: 'dr-t dr-t-line' }, drainSvg);
    lineT.textContent = F.drain_full.text;
    sv('text', { x: x1 + 8, y: lineY + 30, class: 'dr-t dr-t-line' }, drainSvg).textContent = 'alert';
    sv('text', { x: x1 + 8, y: lineY + 43, class: 'dr-t dr-t-line' }, drainSvg).textContent = 'line';
    const unkT = sv('text', { x: (x0 + x1) / 2, y: (lineY + bottom) / 2, 'text-anchor': 'middle', class: 'dr-t dr-t-unk' }, drainSvg);
    const unkT2 = sv('text', { x: (x0 + x1) / 2, y: (lineY + bottom) / 2 + 15, 'text-anchor': 'middle', class: 'dr-t dr-t-unk' }, drainSvg);
    const streetT = sv('text', { x: 6, y: street + 24, class: 'dr-t' }, drainSvg); streetT.textContent = 'street';

    // the rain chart: rain at the site every 5 minutes, the heavy-rain line, the alert and the flood
    const chart = $('drain-chart');
    // drawn at the width it is shown at (not scaled), so its text stays 11 px on a phone
    const CW = Math.round(Math.max(300, Math.min(560, chart.clientWidth || 560))), CH = CW < 420 ? 180 : 200;
    const L = 34, R = 10, Tp = 26, B = 24, ymax = 100;
    const csvg = sv('svg', { viewBox: `0 0 ${CW} ${CH}`, class: 'dr-chart', role: 'img',
      'aria-label': `Rain at the flood site on ${st.date}, every 5 minutes, ${fromMin(T0)} to ${fromMin(T1)}` }, chart);
    const X = (m) => L + (m - T0) / (T1 - T0) * (CW - L - R), Y = (v) => CH - B - Math.min(v, ymax) / ymax * (CH - B - Tp);
    for (const v of [0, 25, 50, 75, 100]) {
      sv('line', { x1: L, x2: CW - R, y1: Y(v), y2: Y(v), class: 'dr-grid' }, csvg);
      sv('text', { x: L - 5, y: Y(v) + 3.5, 'text-anchor': 'end', class: 'dr-ax' }, csvg).textContent = v;
    }
    sv('text', { x: L, y: 12, class: 'dr-ax' }, csvg).textContent = CW < 420 ? 'radar rain at the site, mm an hour'
      : 'rain at the site from the radar (heaviest in the 2 × 2 km box), mm an hour';
    for (let m = T0; m <= T1; m += 30) sv('text', { x: X(m), y: CH - 6, 'text-anchor': 'middle', class: 'dr-ax' }, csvg).textContent = fromMin(m);
    const bw = (CW - L - R) / (steps.length) * 0.72;
    const bars = steps.map((s) => sv('rect', { x: X(s.t) - bw / 2, y: Y(s.r), width: bw, height: Math.max(0, Y(0) - Y(s.r)), rx: 1.5,
      fill: s.r >= RAIN_LEVELS[0] ? colourOf(s.r) : 'transparent', class: 'dr-bar' }, csvg));
    sv('line', { x1: L, x2: CW - R, y1: Y(heavy), y2: Y(heavy), class: 'dr-heavy' }, csvg);
    sv('text', { x: L + 4, y: Y(heavy) - 4, class: 'dr-ax dr-heavy-t' }, csvg).textContent = `heavy rain: ${heavy} mm an hour`;
    const mark = (m, label, cls, anchor) => {
      sv('line', { x1: X(m), x2: X(m), y1: Tp - 6, y2: Y(0), class: 'dr-mark ' + cls }, csvg);
      sv('text', { x: X(m) + (anchor === 'end' ? -4 : 4), y: Tp + 4, 'text-anchor': anchor, class: 'dr-ax dr-mark-t ' + cls }, csvg).textContent = label;
    };
    mark(alert, `drain alert ${fromMin(alert)}`, 'dr-alert', 'end');
    mark(flood, `flood ${fromMin(flood)}`, 'dr-flood', 'start');
    const cursor = sv('line', { y1: Tp - 6, y2: Y(0), class: 'dr-cursor' }, csvg);

    function show(k) {
      const s = steps[k], t = s.t, r = Math.round(s.r * 10) / 10;
      out.textContent = `${fromMin(t)} SGT`;
      cursor.setAttribute('x1', X(t)); cursor.setAttribute('x2', X(t));
      bars.forEach((b, n) => b.classList.toggle('dr-future', n > k));
      const phase = t < alert ? 0 : t < flood ? 1 : 2;
      unknown.setAttribute('height', (phase === 0 ? bottom : lineY) - street);
      water.style.display = phase ? '' : 'none';
      over.style.display = phase === 2 ? '' : 'none';
      unkT.textContent = phase === 0 ? 'level not published' : '';
      unkT2.textContent = phase === 0 ? 'below the alert line' : '';
      // rain streaks above the street, more when it rains harder
      rainG.replaceChildren();
      const n = Math.round(Math.min(s.r, 100) / 4);
      for (let q = 0; q < n; q++) {
        const x = 10 + ((q * 37) % (VW - 20)), y = 6 + ((q * 23) % (street - 20));
        sv('line', { x1: x, y1: y, x2: x - 3, y2: y + 10 }, rainG);
      }
      const rain = r < RAIN_LEVELS[0] ? 'no rain to speak of at the site' : `rain at the site: about ${Math.round(r)} mm an hour${r >= heavy ? ' (heavy)' : ''}`;
      state.textContent = phase === 0
        ? `${fromMin(t)}: ${rain}. The drain may already be filling, but its level is not published until the sensor reaches ${F.drain_full.text}.`
        : phase === 1
          ? `${fromMin(t)}: ${rain}. The sensor reached ${F.drain_full.text} at ${fromMin(alert)} and PUB sent a drain alert; how much higher the water is, is not published.`
          : `${fromMin(t)}: ${rain}. A flash flood was reported here at ${fromMin(flood)}, ${flood - alert} minutes after the drain alert.`;
    }
    range.addEventListener('input', () => { stopPlay(); show(+range.value); });

    let timer = 0, onScreen = false;
    const fig = $('drain');
    function stopPlay() { clearInterval(timer); timer = 0; play.textContent = '▶'; play.setAttribute('aria-label', 'Play'); }
    play.addEventListener('click', () => {
      if (timer) { stopPlay(); return; }
      if (+range.value >= steps.length - 1) range.value = 0;
      show(+range.value);
      play.textContent = '❚❚'; play.setAttribute('aria-label', 'Pause');
      timer = setInterval(() => {
        if (!onScreen || document.visibilityState !== 'visible') { stopPlay(); return; }
        const k = +range.value + 1;
        if (k >= steps.length) { stopPlay(); return; }
        range.value = k; show(k);
      }, 700);
    });
    new IntersectionObserver((es) => { onScreen = es[0].isIntersecting; if (!onScreen && timer) stopPlay(); }).observe(fig);
    show(startAt);
  }).catch(() => { $('drain-state').textContent = 'The drain diagram could not be loaded.'; });
})();
