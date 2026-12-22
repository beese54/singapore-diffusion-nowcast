# Phase 2 brief: "Follow one storm" (dashboard)

Written 2026-12-22 for the agent swarm that builds Phase 2. The owner asked for it to be done
autonomously. Phases 0 and 1 are live at https://beese54.github.io/singapore-diffusion-nowcast/.

## Goal

A guided story section, the owner's "video explanation with arrows pointing at each graph and how
everything ties together", for a reader who knows nothing about radar or AI. One real storm is told in
about seven beats. Each beat's caption points an arrow at the real map or chart it talks about. The
story ends with the whole chain on one screen, then hands over to the fair race (`#race`), which already
exists. A second, small storm follows, where the rain appeared too late for any method to warn.

## Where it goes

New `<section id="story">` between `#intro` ("In three numbers") and `#race`. Add "The storm" (or
similar) to the top nav as the first link. Do not remove or reorder other sections.

## Storm 1: 27 Sep 2026, Neo Pee Teck Lane / Pasir Panjang Road (`cases.27sep` in data.json)

Facts already in the data (check each one again against the source before using it):
- Radar every 5 min, 08:30-13:30 SGT (`obs_times`), flood site at grid (63, 78), 2 x 2 km box.
- Rain at the site (`obs_site`): about 0-2 mm/hr until 11:05, 11.6 at 11:10, 100 by about 11:30.
- 30-min forecasts: the one made at 10:35 for 11:10 has 3 of 8 futures with heavy rain at the site.
  The naive (no-change) forecast showed no heavy rain then.
- Drain alerts (`reports`, type FLOOD_RISK) from 11:05 elsewhere in the south; a flash flood
  (FLASH_FLOOD) reported at the site at 11:57.
- On this day sliding the map forward (extrapolation) ALSO warned early: docs/RESULTS.md section 7a
  says every method warned at least 30 min before each located flash-flood report. The story must say
  this plainly. It must not suggest the AI beat the simple method. Find the exact extrapolation time for
  this site if the results files have it. If they don't, say "also warned in time" without a minute figure.

Suggested beats (adjust to the data, keep about 7):
1. 10:00: scattered showers on the radar; the flood site (ring) is dry.
2. 10:35: the AI reads the last 30 minutes (six maps).
3. It draws 8 possible futures for 11:10; 3 of 8 show heavy rain at the site (arrow at those maps).
4. A warning: the futures agree enough to flag the site. Sliding the map forward warned too.
5. 11:10-11:30: the downpour arrives; the site goes from dry to 100 mm/hr (arrow on the chart).
6. Drain sensors pass 90% full (PUB alerts), then the flash flood is reported at 11:57.
7. The whole chain on one screen: radar in → 8 futures → warning → drain sensor 90% → flood report,
   each with its real time. Then one sentence and a link to the fair race.

## Storm 2: a small storm where nothing could warn in time

Pick a real drain alert from Test 2 (30 Sep-14 Dec) where heavy rain first appeared near the drain
only 5-19 min before the alert (docs/RESULTS.md 7a/7c, `results/test2/small_storm_signals.json`,
`results/test2/drain_alert_benchmark_*`, `data/processed/eval_cache/drain_bench_*.npz`). Show 3-4 beats:
dry radar, the cell popping up next to the drain, the alert minutes later; "no method could see it 30
minutes ahead". Use radar from the processed store (`data/processed`), same encoding as other sprites.

## Data contract

- Exports go through `scripts/build_dashboard.py` (new function, e.g. `export_story()`), output
  `dashboard/data/story.json` plus PNG sprites in `dashboard/data/` using the existing `save_sprite`,
  `rain_bytes` and `prob_bytes` encodings, so `app.js`'s Panel/lookup tables can draw them.
- The 8 futures: export all 8 members of the 10:35 forecast for 11:10 (lead 30) from
  `data/processed/eval_cache/case_27sep_lead30.npz` as one sprite (8 frames).
- Every number the story shows must come from story.json, data.json or a results file, with its
  source recorded in story.json (e.g. `"source": "results/test2/... key ..."`). No number typed by hand
  into HTML without a matching source.
- Rebuilding must not change existing outputs: all existing PNGs byte-identical, existing data.json
  keys unchanged (adding keys is fine). Back up `dashboard/data/` before rebuilding and diff after.
- `scripts/check_dashboard_numbers.py` (new): checks every number the page states against the
  results files and story.json: the hero/intro stats, the fair race, and the story. Exit 1 on any
  mismatch. It must actually fail when a number is wrong; show that once by changing a copy.
- The build needs the GPU only for the denoising demo. One heavy job at a time.

## Front-end rules

- Plain static site: no libraries, no build step. New code in `dashboard/story.js` plus CSS in
  `style.css`, loaded after `app.js`. Reuse app.js helpers only if they are exposed. Otherwise copy
  the minimal sprite drawing (a `<canvas>` backing store pinned at 217 x 120, as in app.js).
- Desktop: a scroll-driven story (a sticky stage on the left or top, caption steps that scroll past).
  Everywhere: a Play button that steps through the beats on its own (about 5 s each), with
  Pause/Prev/Next, and keyboard access. Phone (390 px): stage above captions, no horizontal scroll.
- Arrows: drawn in SVG over the stage, pointing at the exact thing the caption names (the site ring,
  the 3 heavy futures, the moment on the chart). Recompute positions on resize.
- Pattern BB (see dashboard/README.md): no idle requestAnimationFrame. Pause when off screen or the
  tab is hidden. Never await `img.decode()`. Under `prefers-reduced-motion: reduce`, nothing plays by
  itself and beats change instantly. Fail visible: if anything fails, all captions are still readable.
- Dark and light themes both work (use the CSS variables; race colours `--race-map`, `--race-ai`).

## Words

- Plain words for a first-time reader. Define once and reuse: "no-change guess" (naive/persistence),
  "sliding the map" (extrapolation), "futures" (ensemble members), "downpour"/"heavy rain" (>= 10 mm/hr),
  "drain alert" (PUB sensor at 90% full).
- Never describe the reader ("even a parent", "layman", "non-technical"): tasks/lessons.md L040.
- Honest: the answer to "does the AI warn sooner than the simple method?" is "not yet" (L039). The
  story must not imply otherwise. It is not a warning service; point to PUB/MSS.
- NEA radar is shown for personal, non-commercial use (footer already says so). Don't add downloads.

## Done means

- `python scripts/build_dashboard.py` runs. Existing outputs are unchanged.
  `python scripts/check_dashboard_numbers.py` and `node scripts/check_hero.js` pass.
- Screenshots read at 1440 px (dark and light) and 390 px. Every beat checked, with arrows on target.
- No console errors in a real browser. Play, Pause, Prev and Next work. The loop stops off screen.
- dashboard/README.md gets a short "Story" design and verification note.
