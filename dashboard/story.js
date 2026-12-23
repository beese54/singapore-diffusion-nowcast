'use strict';
// "Follow one storm": the guided story (tasks/phase2_story_brief.md).
//
// Every number and every caption comes from data/story.json, written by
// scripts/build_dashboard.py export_story() and checked by scripts/check_dashboard_numbers.py.
// Nothing numeric is typed here. Radar panels reuse app.js's Panel, loadSheet and colour
// tables: classic scripts share one global scope, and this file loads after app.js.
//
// Pattern BB:
//  - No requestAnimationFrame loop. Play is a setTimeout chain that exists only while
//    playing; it stops when the section leaves the screen, the tab is hidden, or (desktop)
//    the reader scrolls. A resize is coalesced into one rAF, then nothing.
//  - Canvases keep app.js's 217 x 120 backing store; CSS scales them.
//  - Sprites resolve on onload (loadSheet); img.decode() is never awaited.
//  - Reduced motion: nothing starts by itself (Play only runs when pressed) and beats change
//    instantly (no fades, no arrow drawing, instant scroll).
//  - Fail visible: captions are plain DOM, built before any map is drawn. If the maps or
//    the controller fail, the section switches to a static list of every caption.
//
// Arrows: one overlay over the stage. Each arrow's target is a grid point (x = column j,
// y = row i, pixel centres) mapped into the on-screen box of the panel it names, or a
// (time, value) point on the chart. Recomputed on every beat change and resize.
(function storyMain() {
  const root = document.getElementById('story');
  if (!root) return;
  const byId = (id) => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const REDUCE = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const WIDE = window.matchMedia('(min-width: 900px)');
  const BEAT_MS = 5000, MS_PER_WORD = 130;          // "about 5 s"; a long caption gets a little more

  // app.js helpers (absent if app.js failed to load or threw before defining them)
  let app = null;
  try {
    if (typeof Panel === 'function' && typeof loadSheet === 'function') {
      app = { Panel, loadSheet, RAIN: RAIN_LUT, PROB: PROB_LUT, COLORS, probColor };
      // The story's warning map: fewer than 2 of 8 futures (below the warning line) drawn very faint,
      // 2 of 8 or more at full strength, so the spots that would raise a warning stand out.
      app.WARN = (() => {
        const lut = new Uint8ClampedArray(256 * 4);
        for (let b = 3; b < 256; b++) {
          const p = b / 255;
          lut.set([...probColor(p), Math.round(255 * (p < 0.1875 ? 0.1 : Math.max(0.55, 0.12 + 0.88 * p)))], b * 4);
        }
        return lut;
      })();
    }
  } catch (e) { app = null; }

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const sv = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  };
  const dash = (s) => String(s).replace(/(\d)-(\d)/g, '$1–$2');
  const mins = (t) => { const [h, m] = t.split(':').map(Number); return h * 60 + m; };
  const clock = (m) => String(Math.floor(m / 60)).padStart(2, '0') + ':' + String(m % 60).padStart(2, '0');
  const TIME_RE = /\b\d{2}:\d{2}\b/g;

  const stage = byId('story-stage'), screen = byId('story-screen'), scenesEl = byId('story-scenes');
  const overlay = byId('story-arrows'), stepsEl = byId('story-steps'), live = byId('story-live');
  const btnPrev = byId('story-prev'), btnPlay = byId('story-play'), btnNext = byId('story-next');
  const dotsEl = byId('story-dots'), countEl = byId('story-count');

  function failStatic(msg) {
    root.classList.add('story-static');
    if (msg) stepsEl.prepend(el('p', 'story-fail', msg));
  }

  Promise.all([
    fetch('data/story.json').then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }),
    fetch('data/data.json').then((r) => r.json()).catch(() => null),      // only for the coastline
  ]).then(([S, D]) => start(S, D)).catch((err) => {
    stepsEl.replaceChildren();
    failStatic('The story could not be loaded (' + err.message + '). The full results are in docs/RESULTS.md in the repository.');
  });

  // ── captions: plain DOM, built first ─────────────────────────────────────
  const beats = [], stepEls = [];
  function buildSteps(S) {
    stepsEl.replaceChildren();
    S.storms.forEach((st, si) => {
      stepsEl.appendChild(el('h3', 'story-storm-h', st.title));
      if (si > 0) stepsEl.appendChild(el('p', 'story-storm-sub',
        'A second, smaller storm, where the heavy rain appeared too late for any method to warn.'));
      const ol = el('ol', 'story-list');
      for (const b of st.beats) {
        const i = beats.length;
        beats.push({ st, b, si });
        const li = el('li', 'story-step');
        li.id = 'story-' + b.id; li.dataset.i = i;
        const card = el('div', 'story-card');
        card.append(el('p', 'story-when', dash(b.time)), el('h4', null, b.title), el('p', 'story-cap', b.caption));
        if (b.note) card.appendChild(el('p', 'story-note', b.note));
        if (b.chain) {                     // the chain as text too: for screen readers and the static fallback
          const cl = el('ol', 'story-chainlist');
          for (const c of b.chain) { const x = el('li'); x.append(el('b', null, dash(c.time) + ' '), c.what); cl.appendChild(x); }
          card.appendChild(cl);
        }
        if (b.link) { const a = el('a', 'story-link', b.link.text + ' →'); a.href = b.link.href; card.appendChild(a); }
        li.appendChild(card); ol.appendChild(li); stepEls.push(li);
      }
      stepsEl.appendChild(ol);
    });
    const words = byId('story-words-list');
    if (words && S.words) {
      words.replaceChildren(...Object.entries(S.words).flatMap(([w, d]) => [el('dt', null, w), el('dd', null, d)]));
      byId('story-words').hidden = false;
    }
  }

  // ── the stage ────────────────────────────────────────────────────────────
  let grid = { w: 217, h: 120 }, coast = null;
  const draws = [];                                   // panels waiting for their sprite
  const scenes = [];

  function mapPanel(holder, st, spriteKey, frame, lut, withCoast = true) {
    const p = new app.Panel(holder, grid, withCoast ? coast : null);
    const s = st.site, R = s.r + 0.5;                // a ring around the site's 2 x 2 km box
    p.setMarks([{ x: s.j, y: s.i, r: R, stroke: 'rgba(0,0,0,0.6)', sw: 3.4 },
                { x: s.j, y: s.i, r: R, stroke: '#ffffff', sw: 1.6 }]);
    draws.push({ p, spec: st.sprites[spriteKey], frame, lut: lut === 'prob' ? app.WARN : app.RAIN, holder });
    return p;
  }

  function figure(kind, id, label) {
    const f = el('figure', 'sc-fig sc-' + kind);
    f.dataset.panel = id; f.dataset.kind = kind;
    f._label = label;
    return f;
  }
  function finishFig(f) { if (f._label) f.appendChild(el('figcaption', null, f._label)); return f; }

  function buildScene(B) {
    const { st, b } = B;
    const sc = el('div', 'story-scene');
    sc.dataset.beat = b.id;
    const maps = b.panels.filter((p) => p.sprite && 'frame' in p);
    const multis = b.panels.filter((p) => p.sprite && p.frames);
    const chart = b.panels.find((p) => p.series);
    const chain = b.panels.find((p) => p.id === 'chain');
    let lay;
    if (chain) lay = 'chain';
    else if (chart && maps.length === 1 && !multis.length) lay = 'map-chart';
    else if (chart && maps.length >= 2) lay = 'maps-chart';
    else if (chart) lay = 'chart';
    else if (maps.length === 1 && multis.length === 1) lay = 'map-grid';
    else if (multis.length === 1) lay = 'grid';
    else lay = maps.length >= 2 ? 'maps' : 'map';
    sc.classList.add('lay-' + lay);

    for (const p of b.panels) {
      if (p.id === 'chain') { sc.appendChild(chainBlock(B)); continue; }
      if (p.series) {
        const f = figure('chart', p.id, st.series[p.series].what ? 'Rain at the ' + siteWord(st) + ', mm an hour (' + st.series[p.series].what + ')' : null);
        const box = el('div', 'sc-chartbox');
        f.appendChild(box);
        sc.appendChild(finishFig(f));
        sc._chart = { fig: f, box, st, series: st.series[p.series], beat: b };
        continue;
      }
      if (p.frames) {
        const f = figure('multi', p.id, p.label);
        f.classList.add('n' + p.frames.length);
        const g = el('div', 'sc-grid');
        p.frames.forEach((fr, k) => {
          const cell = el('div', 'sc-cell');
          cell.dataset.frame = fr;
          const holder = el('div', 'panel');
          cell.appendChild(holder);
          if (p.times) cell.appendChild(el('span', 'sc-t', p.times[k]));
          g.appendChild(cell);
          mapPanel(holder, st, p.sprite, fr, p.lut, p.frames.length <= 6);
        });
        f.appendChild(g);
        sc.appendChild(finishFig(f));
        continue;
      }
      const f = figure('map', p.id, p.label);
      const holder = el('div', 'panel');
      f.appendChild(holder);
      mapPanel(holder, st, p.sprite, p.frame, p.lut);
      sc.appendChild(finishFig(f));
    }
    return sc;
  }

  const siteWord = (st) => {
    const a = st.beats.flatMap((b) => b.arrows).find((x) => x.panel === '*');
    return a ? a.label : 'site';
  };

  // The whole chain on one screen: a vertical timeline, each step with its real time
  // and a small picture of that moment.
  function chainBlock(B) {
    const { st, b } = B;
    const ol = el('ol', 'sc-chain');
    const probPanel = st.beats.flatMap((x) => x.panels).find((p) => p.lut === 'prob');
    const obsTimes = st.sprites.obs.times;
    for (const c of b.chain) {
      const li = el('li');
      li.appendChild(el('span', 'ch-time', dash(c.time)));
      const thumb = el('div', 'ch-thumb');
      if (c.facts.includes('members') && st.sprites.futures) {
        const g = el('div', 'ch-mini');
        for (let k = 0; k < st.sprites.futures.n; k++) {
          const h = el('div', 'panel'); g.appendChild(h);
          mapPanel(h, st, 'futures', k, null, false);
        }
        thumb.appendChild(g);
      } else {
        const h = el('div', 'panel'); thumb.appendChild(h);
        if (c.facts.some((f) => /extrap_warn$/.test(f)) && probPanel) {
          mapPanel(h, st, probPanel.sprite, probPanel.frame, 'prob', false);
        } else {
          const ts = c.time.match(TIME_RE), t = mins(ts[ts.length - 1]);
          let k = 0;
          obsTimes.forEach((x, n) => { if (Math.abs(mins(x) - t) < Math.abs(mins(obsTimes[k]) - t)) k = n; });
          mapPanel(h, st, 'obs', k, null, false);
        }
      }
      li.appendChild(thumb);
      li.appendChild(el('span', 'ch-what', c.what));
      ol.appendChild(li);
    }
    return ol;
  }

  // ── chart: rain at the site, drawn at the box's real pixel size ─────────────
  function chartWindow(st) {
    const ser = st.series.site;
    const ts = st.beats.flatMap((b) => (b.time.match(TIME_RE) || []).map(mins));
    const lo = Math.min(...ts) - 15, hi = Math.max(...ts) + 30;
    const idx = ser.times.map((t, n) => [mins(t), n]).filter(([m]) => m >= lo && m <= hi).map(([, n]) => n);
    return idx.length > 1 ? idx : ser.times.map((_, n) => n);
  }

  function drawChart(c, heavy) {
    const w = Math.round(c.box.clientWidth), h = Math.round(c.box.clientHeight);
    if (!w || !h) return;
    if (c.w === w && c.h === h) return;
    c.w = w; c.h = h;
    const ser = c.series, idx = c.idx || (c.idx = chartWindow(c.st));
    const T = idx.map((n) => mins(ser.times[n])), V = idx.map((n) => ser.mm_hr[n]);
    const t0 = T[0], t1 = T[T.length - 1];
    const vmaxRaw = Math.max(...V);
    const vstep = vmaxRaw > 50 ? 25 : 10;
    const vmax = Math.max(vstep * 2, Math.ceil(vmaxRaw / vstep) * vstep);
    const fs = w < 420 ? 10.5 : 11.5;
    const m = { l: 30, r: 10, t: 22, b: 20 };
    const X = (t) => m.l + (t - t0) / (t1 - t0) * (w - m.l - m.r);
    const Y = (v) => h - m.b - v / vmax * (h - m.t - m.b);
    const s = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}`, 'aria-hidden': 'true' });
    for (let v = 0; v <= vmax + 1e-9; v += vstep) {
      s.appendChild(sv('line', { x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v), class: 'ch-grid' }));
      s.appendChild(sv('text', { x: m.l - 5, y: Y(v) + fs * 0.35, 'text-anchor': 'end', 'font-size': fs }, String(v)));
    }
    const span = t1 - t0, every = span <= 90 ? (w < 420 ? 20 : 10) : (w < 420 ? 60 : 30);
    for (let t = Math.ceil(t0 / every) * every; t <= t1; t += every) {
      s.appendChild(sv('text', { x: X(t), y: h - 5, 'text-anchor': 'middle', 'font-size': fs }, clock(t)));
    }
    if (heavy) {                                   // the heavy-rain line (story.json facts.heavy)
      s.appendChild(sv('line', { x1: m.l, x2: w - m.r, y1: Y(heavy.value), y2: Y(heavy.value), class: 'ch-heavy' }));
      s.appendChild(sv('text', { x: m.l + 4, y: Y(heavy.value) - 4, 'text-anchor': 'start', 'font-size': fs, class: 'ch-heavy-t', 'data-avoid': '' },
        'heavy rain: ' + heavy.text + ' mm an hour'));
    }
    const pts = T.map((t, n) => `${X(t).toFixed(1)},${Y(V[n]).toFixed(1)}`);
    s.appendChild(sv('polygon', { points: `${X(t0)},${Y(0)} ${pts.join(' ')} ${X(t1)},${Y(0)}`, class: 'ch-area' }));
    s.appendChild(sv('polyline', { points: pts.join(' '), class: 'ch-line' }));
    T.forEach((t, n) => s.appendChild(sv('circle', { cx: X(t), cy: Y(V[n]), r: 2.2, class: 'ch-dot' })));
    s.appendChild(sv('text', { x: m.l + 4, y: m.t - 8, 'text-anchor': 'start', 'font-size': fs, 'data-avoid': '' }, 'mm an hour'));
    c.box.replaceChildren(s);
    c.svg = s; c.X = (hhmm) => X(mins(hhmm)); c.Y = Y;
    c.pts = T.map((t, n) => [X(t), Y(V[n])]);
  }

  // ── arrows ─────────────────────────────────────────────────────────────────
  function targetOf(a, scene, st, base) {
    const rel = (r) => ({ l: r.left - base.left, t: r.top - base.top, r: r.right - base.left, b: r.bottom - base.top });
    if (a.panel === 'chart') {
      const c = scene._chart;
      if (!c || !c.svg) return null;
      const r = c.svg.getBoundingClientRect();
      return { x: r.left - base.left + c.X(a.time), y: r.top - base.top + c.Y(a.value), ring: 5, endR: 8, label: a.label, own: rel(r) };
    }
    const fig = a.panel === '*' ? scene.querySelector('.sc-fig') : scene.querySelector(`.sc-fig[data-panel="${a.panel}"]`);
    if (!fig) return null;
    const pan = (a.frame != null && fig.querySelector(`.sc-cell[data-frame="${a.frame}"] .panel`)) || fig.querySelector('.panel');
    if (!pan) return null;
    const r = pan.getBoundingClientRect();
    const kx = r.width / grid.w, ky = r.height / grid.h;
    const onSite = Math.hypot(a.x - st.site.j, a.y - st.site.i) < 0.75;
    const ring = onSite ? 0 : Math.max(5, 1.8 * kx);
    return { x: r.left - base.left + (a.x + 0.5) * kx, y: r.top - base.top + (a.y + 0.5) * ky,
             ring, endR: onSite ? (st.site.r + 0.5) * kx + 4 : ring + 3, label: a.label, own: rel(r) };
  }

  const segDist = (px, py, ax, ay, bx, by) => {       // distance from a point to a segment
    const vx = bx - ax, vy = by - ay, L2 = vx * vx + vy * vy || 1;
    const q = Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / L2));
    return Math.hypot(px - ax - q * vx, py - ay - q * vy);
  };
  const overlapArea = (a, b) => Math.max(0, Math.min(a.r, b.r) - Math.max(a.l, b.l)) * Math.max(0, Math.min(a.b, b.b) - Math.max(a.t, b.t));

  function drawArrows(animate) {
    overlay.replaceChildren();
    overlay.classList.toggle('sa-anim', !!animate && !REDUCE);
    if (cur < 0) return;
    const { st, b } = beats[cur], scene = scenes[cur];
    if (!b.arrows.length) return;
    const base = screen.getBoundingClientRect();
    const W = base.width, H = base.height;
    const rel = (r) => ({ l: r.left - base.left, t: r.top - base.top, r: r.right - base.left, b: r.bottom - base.top });
    const tgs = b.arrows.map((a) => targetOf(a, scene, st, base)).filter(Boolean);
    const avoid = [...scene.querySelectorAll('figcaption, .sc-t, [data-avoid]'), ...screen.querySelectorAll('.story-key > *')]
      .map((e) => rel(e.getBoundingClientRect())).filter((r) => r.r > r.l);
    // the storm's name and time: never covered (the screen is only as tall as the step needs)
    const head = [...screen.querySelectorAll('.story-head > *')].map((e) => rel(e.getBoundingClientRect())).filter((r) => r.r > r.l);
    const panels = [...scene.querySelectorAll('.panel, .sc-chartbox')].map((e) => rel(e.getBoundingClientRect()));
    const c = scene._chart;
    if (c && c.svg && c.pts) {                       // the rain line: points every ~4 px along it, and its dots
      const r = rel(c.svg.getBoundingClientRect());
      for (let n = 1; n < c.pts.length; n++) {
        const [ax, ay] = c.pts[n - 1], [bx, by] = c.pts[n];
        const k = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / 4));
        for (let q = 0; q <= k; q++) {
          const x = r.l + ax + (bx - ax) * q / k, y = r.t + ay + (by - ay) * q / k;
          avoid.push({ l: x - 3, r: x + 3, t: y - 3, b: y + 3 });
        }
      }
    }
    const rings = tgs.map((t) => ({ l: t.x - t.endR, r: t.x + t.endR, t: t.y - t.endR, b: t.y + t.endR }));
    const svg = sv('svg', { class: 'sa-svg', width: W, height: H, viewBox: `0 0 ${W} ${H}` });
    overlay.appendChild(svg);
    const placed = [];
    const DIRS = [[1, -1], [-1, -1], [1, 1], [-1, 1], [0, -1], [0, 1], [1, 0], [-1, 0]];
    tgs.forEach((t, n) => {
      const tag = el('span', 'sa-tag', t.label);
      overlay.appendChild(tag);
      const w = tag.offsetWidth, h = tag.offsetHeight;
      const d0 = Math.max(22, Math.min(48, (t.own.r - t.own.l) * 0.09)) + t.endR;
      let best = null, bestS = Infinity;
      [1, 1.6, 2.4].forEach((k, ki) => DIRS.forEach(([dx, dy], di) => {
        const u = Math.hypot(dx, dy), d = d0 * k;
        const cx = t.x + dx / u * d + dx * w / 2, cy = t.y + dy / u * d + dy * h / 2;
        const R = { l: cx - w / 2, r: cx + w / 2, t: cy - h / 2, b: cy + h / 2 };
        let sc = ki * 400 + di * 6;
        if (R.l < 2 || R.t < 2 || R.r > W - 2 || R.b > H - 2) sc += 1e6;
        for (const P of placed) sc += overlapArea(R, { l: P.l - 4, r: P.r + 4, t: P.t - 4, b: P.b + 4 }) * 100;   // labels keep 4 px apart
        for (const Q of rings) sc += overlapArea(R, Q) * 40;
        for (const A of avoid) sc += overlapArea(R, A) * 6;
        for (const A of head) sc += overlapArea(R, { l: A.l - 3, r: A.r + 3, t: A.t - 3, b: A.b + 3 }) * 60;
        for (const P of panels) if (P.l !== t.own.l || P.t !== t.own.t) sc += overlapArea(R, P) * 1.5;
        // the line from this label to its target must not run past another target's ring
        tgs.forEach((o, m) => {
          if (m === n) return;
          const d = segDist(o.x, o.y, cx, cy, t.x, t.y);
          if (d < o.endR + 8) sc += 3000 + (o.endR + 8 - d) * 200;
        });
        if (sc < bestS) { bestS = sc; best = { R, cx, cy }; }
      }));
      placed.push(best.R);
      tag.style.left = best.R.l + 'px'; tag.style.top = best.R.t + 'px';
      // line from the label's edge to just outside the target ring
      let vx = t.x - best.cx, vy = t.y - best.cy;
      const L = Math.hypot(vx, vy) || 1; vx /= L; vy /= L;
      const sEdge = Math.min(Math.abs(vx) > 1e-6 ? (w / 2) / Math.abs(vx) : Infinity, Math.abs(vy) > 1e-6 ? (h / 2) / Math.abs(vy) : Infinity);
      const x0 = best.cx + vx * (sEdge + 2), y0 = best.cy + vy * (sEdge + 2);
      const x1 = t.x - vx * t.endR, y1 = t.y - vy * t.endR;
      const bend = (n % 2 ? -1 : 1) * 0.16 * Math.hypot(x1 - x0, y1 - y0);
      const qx = (x0 + x1) / 2 - vy * bend, qy = (y0 + y1) / 2 + vx * bend;
      const d = `M${x0.toFixed(1)},${y0.toFixed(1)} Q${qx.toFixed(1)},${qy.toFixed(1)} ${x1.toFixed(1)},${y1.toFixed(1)}`;
      const g = sv('g', { class: 'sa-a' });
      g.style.setProperty('--i', n);
      const cas = sv('path', { d, class: 'sa-case' }), ln = sv('path', { d, class: 'sa-line' });
      g.append(cas, ln);
      let hx = x1 - qx, hy = y1 - qy; const hl = Math.hypot(hx, hy) || 1; hx /= hl; hy /= hl;
      const A = 9, Bw = 5;
      g.appendChild(sv('polygon', { class: 'sa-head', points:
        `${x1},${y1} ${x1 - hx * A - hy * Bw},${y1 - hy * A + hx * Bw} ${x1 - hx * A + hy * Bw},${y1 - hy * A - hx * Bw}` }));
      if (t.ring) {
        g.appendChild(sv('circle', { cx: t.x, cy: t.y, r: t.ring, class: 'sa-ring-case' }));
        g.appendChild(sv('circle', { cx: t.x, cy: t.y, r: t.ring, class: 'sa-ring sa-ring-other' }));
      }
      svg.appendChild(g);
      const len = ln.getTotalLength ? ln.getTotalLength() : 200;
      g.style.setProperty('--len', len.toFixed(1));
      tag.style.setProperty('--i', n);
    });
  }

  // ── controller ─────────────────────────────────────────────────────────────
  let cur = -1, playing = false, timer = 0, lockUntil = 0, N = 0, dead = false, autoScroll = 0;
  const dots = [];
  const dur = (i) => Math.max(BEAT_MS, beats[i].b.caption.split(/\s+/).length * MS_PER_WORD);

  function setKey(i) {
    const hasProb = beats[i].b.panels.some((p) => p.lut === 'prob');
    byId('story-key-prob').hidden = !hasProb;
    byId('story-key-ring').textContent = siteWord(beats[i].st);
  }

  function setBeat(i, how = {}) {
    if (dead) return;
    i = Math.max(0, Math.min(N - 1, i));
    if (i !== cur) {
      cur = i;
      scenes.forEach((s, k) => s.classList.toggle('on', k === i));
      stepEls.forEach((s, k) => s.classList.toggle('on', k === i));
      dots.forEach((d, k) => { if (k === i) d.setAttribute('aria-current', 'step'); else d.removeAttribute('aria-current'); d.classList.remove('run'); });
      const B = beats[i];
      byId('story-storm').textContent = B.st.title;
      byId('story-time').textContent = dash(B.b.time);
      countEl.textContent = `${i + 1} / ${N}`;
      // a disabled button drops focus to <body>: hand it to the other arrow first
      const fe = document.activeElement;
      if (fe === btnNext && i === N - 1) btnPrev.focus();
      else if (fe === btnPrev && i === 0) btnNext.focus();
      btnPrev.disabled = i === 0; btnNext.disabled = i === N - 1;
      setKey(i);
      if (scenes[i]._chart) drawChart(scenes[i]._chart, heavyFact);   // phone: a hidden scene had no size yet
      drawArrows(true);
    }
    if (how.scroll && WIDE.matches) scrollToStep(i);
    if (how.say) live.textContent = `Step ${i + 1} of ${N}: ${beats[i].b.title}`;
    if (playing) schedule();
  }

  function scrollToStep(i) {
    lockUntil = performance.now() + 1500;
    clearTimeout(autoScroll);
    autoScroll = setTimeout(() => { autoScroll = 0; }, 2500);   // fallback if 'scrollend' never fires
    stepEls[i].scrollIntoView({ behavior: REDUCE ? 'instant' : 'smooth', block: 'center' });
  }

  function schedule() {
    clearTimeout(timer);
    const ms = dur(cur);
    const d = dots[cur];
    if (d && !REDUCE) { d.classList.remove('run'); void d.offsetWidth; d.style.setProperty('--dur', ms + 'ms'); d.classList.add('run'); }
    timer = setTimeout(() => {
      if (cur >= N - 1) { stop(); return; }
      setBeat(cur + 1, { scroll: true });
    }, ms);
  }
  function play() {
    if (playing) return;
    playing = true;
    btnPlay.innerHTML = '<span aria-hidden="true">&#10074;&#10074;</span> <span class="lbl">Pause</span>';
    root.classList.add('story-playing');
    setBeat(cur >= N - 1 ? 0 : cur, { scroll: true, say: true });
  }
  function stop() {
    if (!playing) return;
    playing = false;
    clearTimeout(timer); timer = 0;
    btnPlay.innerHTML = '<span aria-hidden="true">&#9654;</span> <span class="lbl">Play</span>';
    root.classList.remove('story-playing');
    dots.forEach((d) => d.classList.remove('run'));
  }
  const go = (i) => setBeat(i, { scroll: true, say: true });

  function charts() {
    for (const s of scenes) if (s._chart) drawChart(s._chart, heavyFact);
  }
  let heavyFact = null;

  // Only a change of WIDTH moves things; on phones the stage height changes with every beat,
  // and the beat change has already drawn its arrows (with their animation).
  let pending = 0, lastW = -1;
  function onResize() {
    const w = screen.clientWidth;
    if (pending || w === lastW) return;
    lastW = w;
    pending = requestAnimationFrame(() => { pending = 0; charts(); drawArrows(false); });   // one frame, not a loop
  }

  function wire() {
    btnPrev.addEventListener('click', () => go(cur - 1));
    btnNext.addEventListener('click', () => go(cur + 1));
    btnPlay.addEventListener('click', () => (playing ? stop() : play()));
    root.addEventListener('keydown', (e) => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      if (e.key === 'ArrowRight') { e.preventDefault(); go(cur + 1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); go(cur - 1); }
    });
    // desktop: the caption crossing the middle of the screen picks the beat
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((ents) => {
        if (dead || !WIDE.matches || performance.now() < lockUntil) return;
        for (const e of ents) if (e.isIntersecting) setBeat(+e.target.dataset.i);
      }, { rootMargin: '-68% 0px -31% 0px' });     // a step is current from when its top passes 68% of the
                                                    // window until its bottom does: its card stays in view
      stepEls.forEach((s) => io.observe(s));
      // off screen: stop playing; near the screen: fetch the sprites (once)
      new IntersectionObserver(([e]) => { if (!e.isIntersecting) stop(); }).observe(root);
      const near = new IntersectionObserver(([e]) => { if (e.isIntersecting) { near.disconnect(); loadSprites(); } }, { rootMargin: '800px 0px' });
      near.observe(root);
    } else {
      loadSprites();
    }
    window.addEventListener('scrollend', () => { lockUntil = 0; clearTimeout(autoScroll); autoScroll = 0; });
    stepEls.forEach((s) => s.addEventListener('click', (e) => {
      if (!WIDE.matches || e.target.closest('a')) return;
      go(+s.dataset.i);
    }));
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
    // desktop scrolling drives the story, so a reader who scrolls takes over from Play
    const userScroll = (e) => { if (playing && WIDE.matches && !(e.target.closest && e.target.closest('.story-ctl'))) stop(); };
    window.addEventListener('wheel', userScroll, { passive: true });
    window.addEventListener('touchstart', userScroll, { passive: true });
    window.addEventListener('keydown', (e) => {
      if (['PageUp', 'PageDown', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) userScroll(e);
    });
    // any scroll the story did not start itself (Space, the scrollbar, middle-click autoscroll)
    window.addEventListener('scroll', () => {
      if (playing && WIDE.matches && !autoScroll && performance.now() > lockUntil) stop();
    }, { passive: true });
    if ('ResizeObserver' in window) new ResizeObserver(onResize).observe(screen);
    else window.addEventListener('resize', onResize);
  }

  function loadSprites() {
    const byFile = new Map();
    for (const d of draws) {
      if (!byFile.has(d.spec.file)) byFile.set(d.spec.file, []);
      byFile.get(d.spec.file).push(d);
    }
    for (const [, list] of byFile) {
      app.loadSheet(list[0].spec)
        .then((sheet) => list.forEach((d) => d.p.draw(sheet, d.frame, d.lut)))
        .catch(() => list.forEach((d) => d.holder.appendChild(el('span', 'story-miss', 'Map not loaded'))));
    }
  }

  function buildKey() {
    const bar = (cols) => cols.map((c) => `<i style="background:${c}"></i>`).join('');
    byId('story-key-rain').innerHTML = `Rain <span class="sk-bar">${bar(app.COLORS)}</span> drizzle to downpour`;
    byId('story-key-prob').innerHTML = `Futures with heavy rain <span class="sk-bar">${bar([0.15, 0.35, 0.55, 0.75, 0.95].map((p) => `rgb(${app.probColor(p)})`))}</span> few to all (1 of 8 drawn faint)`;
  }

  function start(S, D) {
    buildSteps(S);                                    // fail visible: captions first
    N = beats.length;
    if (!app) { failStatic('The maps could not be drawn here; every step of the story is listed below.'); return; }
    try {
      grid = S.grid || grid;
      coast = D && D.coast ? D.coast : null;
      heavyFact = S.facts && S.facts.heavy;
      for (const B of beats) { const s = buildScene(B); scenes.push(s); scenesEl.appendChild(s); }
      beats.forEach((B, i) => {
        if (i > 0 && B.si !== beats[i - 1].si) dotsEl.appendChild(el('span', 'story-dot-gap'));
        const d = el('button', 'story-dot');
        d.type = 'button';
        d.setAttribute('aria-label', `Step ${i + 1}: ${B.b.title}`);
        d.addEventListener('click', () => go(i));
        dotsEl.appendChild(d); dots.push(d);
      });
      buildKey();
      root.classList.add('story-ready');
      wire();
      setBeat(0);
      charts(); drawArrows(false);
      window.__story = { go, play, stop, get cur() { return cur; }, get playing() { return playing; }, get n() { return N; }, beats: beats.map((x) => x.b.id) };
    } catch (e) {
      console.error('story:', e);
      dead = true; stop();
      root.classList.remove('story-ready');            // no dimmed cards, hidden headings or hidden chain list
      stepEls.forEach((s) => s.classList.remove('on'));
      overlay.replaceChildren();
      failStatic('The maps could not be drawn here; every step of the story is listed below.');
    }
  }
})();
