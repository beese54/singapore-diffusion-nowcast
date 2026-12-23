# Dashboard

A static site (plain HTML/CSS/JS, no build step, no external libraries). Published to GitHub
Pages by `.github/workflows/pages.yml`.

- **Run locally:** `cd dashboard && python -m http.server 8765` then open http://127.0.0.1:8765
  (it must be served over HTTP; `file://` blocks reading the sprite pixels).
- **Rebuild the data:** `python scripts/build_dashboard.py` (reads the evaluation caches, radar
  archive and `results/`; the denoising demo uses the GPU if available). Output: `dashboard/data/`.

## Design notes (Pattern BB: frame runtime)

**Raster budget.** Every radar panel is a `<canvas>` whose backing store is exactly the radar's
native **217 × 120 px**; a frame is one `putImageData` with no resampling, and CSS scales it on the
GPU (so there is deliberately no resize handler). Rain fields ship as **greyscale PNG sprite sheets**
(1 byte/pixel: `round(255·log1p(mm/hr)/log1p(100))` for rain, `round(255·p)` for probability) and are
coloured in the browser through a 256-entry lookup table. Total data: **~4.7 MB** for 2 cases ×
3 leads × 3 fields, 126 observed frames and the 50-step denoising sequence (the noisy x_t sheet is
the largest single file, 1.1 MB, because noise does not compress).

**Idle cost.** Players run `requestAnimationFrame` only while playing; pause, scrolling a player out
of view (IntersectionObserver) or hiding the tab cancels the loop. Panels keep a dirty key and skip
redrawing an unchanged frame.

**Loading.** Sprite sheets resolve on `onload`; `img.decode()` is never awaited (it can stall in a
background tab).

**Reduced motion.** Under `prefers-reduced-motion: reduce` nothing autoplays: the hero shows one
static frame (16:50 SGT, peak of the 22 Sep storm) and its play button is hidden; the denoising panel
opens on the final step; sliders remain user-driven.

## The opening screen (`hero.js`, Pattern BB adapted to a shader)

**What it is.** One full-screen WebGL fragment shader draws the hero from three layers made with
Google Gemini and built by `scripts/build_hero_assets.py` into `hero/`: the picture (1920 or 1280 px on
wide screens, 1664 px on phones; made from a copy with the rain the AI painted into it taken out by
`scripts/build_hero_clean.py`, so "No rain" is dry and the shader's rain is the only rain),
a packed `layers.jpg` (R depth, G flowing-water mask, B faces-up mask) and a surface-normal map. On top it
adds flowing canal water, a slowly drifting warm light, a gentle depth parallax on pointer and scroll,
grey distance haze, ripples on hard ground, and rain in four sheets (the far sheets hide behind nearer
things using the depth map). It is labelled on screen as an AI illustration.

**Effects masks (`hero/fx.png`, built by `scripts/build_hero_fx.py`).** One 1920×1080 PNG with no alpha
(browsers premultiply alpha and would wipe the colour channels): R = falling white-water sheets,
G = foam, B = the flow angle inside those masks and, elsewhere, the glow of 22 lit lamps placed by hand.
The shader uses them to make the outfall and weir fall and churn, and to light halos and the drops
passing the lamps in rain. A downpour drains colour and contrast only with distance; the last few
metres go darker and wetter instead. Rain on the near ledge is drawn at the ledge's own scale (about a
metre away): a fizz of small flecks, each seen for a frame or two, and now and then a bigger drop's crown
with a few faint droplets. On the near water, drops leave rings about three times as wide as tall (the
angle the water is seen at), carried toward us by the flow; further off, a fine stipple stands for them.
Rounds, critiques and measurements: `tasks/hero_quality_log.md`.

**Sky map (`hero/sky.png`, built by `scripts/build_hero_sky.py`).** A 960×540 grey PNG (9 KB): each sky
pixel's distance to the nearest thing that is not sky (depth map's black, largest piece, minus a hand box
for a TV antenna the depth map missed), in pixels of the 1920 picture, 0–160 px as 0–255. The clouds drift
by displacing the picture only from 18 px away from any edge (fully from 120 px), so building edges, tree
crowns and poles never move: right to left, faster overhead than near the horizon (perspective), about
0.3 px/s at the top with no rain, 1.2 with drizzle, 2.4 in a downpour; a slow churn and a drifting
thicker/thinner cloud density (~1.2 px/s) let shapes change. In a downpour, darker ragged scud on a
perspective cloud deck (~4 px/s overhead, fading toward the horizon) moves over the pale veil.

**People (`hero/people.png`, built by `scripts/build_hero_people.py`).** The picture has three walkers
with umbrellas (pink, left bank; teal and red, right-bank walkway) frozen mid-stride; a single still
cannot make them walk, so they are left as painted. What moves: water runs off each umbrella's rib tips
(only tips that fall clear of the body), drawn in the shader from literal tip points, falling with 9.8 m/s²
at the figure's distance (from its height in pixels) to the ground at its feet: an occasional drip with no
rain, one every ~0.75 s in drizzle, a broken string in a downpour. The canopies lean about the hand in the
wind (a slow rotation, typically under half a pixel, ~2 px at most in a downpour's gusts). The mask is a
320×208 atlas (each figure's box at 2x; the shader holds the same boxes, checked by `check_hero.js`):
R = canopy (what may rotate), G = whole figure (rain hitting the ground and the leaf flutter are not drawn
on people; the distance haze and falling rain still are).

**Phones.** Below 760 px the picture is a band (52svh) above the words, not behind them, so the canal
is never under text; the canvas is sized from its own box. The band shows about 48% of the picture's
width, and on 3x screens the 1.5x backing store (not the picture) made it soft, so phones with dpr ≥ 2
and more than 4 cores draw at up to 2x (0.8 MP cap) from a full-frame 1664 px plate (about 1:1 there;
full frame, so it lines up with the depth, normal and effects maps). The poster `<picture>` picks the
same file below 760 px, so phones download one plate.

**Test hook.** With `?test` in the address, `window.__cineFrame(t, rain, w, h, par)` stops the loop and
returns one frame as a data URL, for frame-by-frame review (flicker, motion, 100% crops); `&plate=NAME`
loads `hero/NAME.jpg` instead of the usual plate, to compare plates frame by frame.
`window.__cineRun(t0, rain, w, h, n)` runs the runtime's own clock instead (start at `t0`, or `null` to
carry on; advance `n` frames of 1/30 s; draw the last, with the wrap's crossfade when due);
`window.__cineRampStart(t0, from, to, w, h)` then `window.__cineRampStep(n)` show a change of rain mode
through the runtime's own `step()` (n frames of 1/30 s per call); and
`&prec=low` makes the page behave as on a GPU without 32-bit fragment floats. `window.__cine.fail` says
why the still picture is showing instead of the canvas (`reduced-motion`, `no-webgl`, `no-highp`,
`setup`, `context-lost`; empty when the canvas runs).

**Time.** The shader's clock (`uTime`) counts from page load and wraps every **3060 s** (51 min), a
common multiple of its repeating cycles (water 0.3 / 0.8 / 0.85 s, clouds 10 s: checked by
`check_hero.js`), so 32-bit floats keep sub-pixel precision; at the wrap the old and new clock are
crossfaded over 2 s (two draws for those 2 s). Movements whose speed changes (rain bands, veil curtains
and splash mist with the gusts; the rain's fall with the rain level) take their phase from integrals
worked out on the CPU (`uPh`), not speed × time: speed × time jumped whenever the speed changed, more
the longer the page was open (at 50 min the veil over the far towers flickered by ~5/255 a frame).
Gusts (`uGust`) and the sun's drift (`uLight`) come from the CPU too, on a clock that never wraps.
A paused loop resumes where it stopped. A new rain level (a button, a gauge reading) is followed like a
critically damped spring (`rainFollow`): it eases in from rest, does not overshoot, and is ~90% there
after 2 s, the same curve at any frame rate.

**Live rain.** The browser asks data.gov.sg's free real-time rainfall feed
(`api-open.data.gov.sg/v2/real-time/api/rainfall`, CORS open, no key) on load and every 5 minutes
while the tab is visible. 5-minute totals × 12 = mm an hour. Rain amount = 0 when every gauge is dry,
otherwise rising with the share of wet gauges and the heaviest reading (`rainFromReadings`). If the feed
fails, the page says so and shows the rain as an illustration. Visitors can also preview
No rain / Drizzle / Downpour (`?rain=dry|drizzle|downpour`). Credit and licence (Singapore Open Data
Licence 1.0) are in the hero and the footer.

**Raster budget.** Backing store = hero CSS size × min(dpr, 1.5), capped at **1.2 MP** (0.6 MP below
760 px wide or on ≤ 4 cores; phones with dpr ≥ 2 and > 4 cores: × min(dpr, 2), capped at 0.8 MP), at
**30 frames a second**. Measured on the build laptop (Chrome, visible tab):
1.8 MP took 18 ms a frame; after the cap and skipping water and sky work outside their masks, **4.5 ms
at 1656 × 725**. If frames still arrive late for about a second, the resolution drops by 20% steps to 40%.
Unlike the radar panels, the picture is cropped to the hero's shape inside the shader, so a
ResizeObserver resizes the backing store (once per frame at most).

**Idle cost.** The loop runs only while the hero is on screen (IntersectionObserver), the tab is
visible and motion is allowed (`shouldRun`); otherwise the requestAnimationFrame is cancelled.

**Fail visible / reduced motion.** The still picture (`<img>`) is always underneath; the canvas fades in
only after its first frame. It stays (canvas never shown) without WebGL, on GPUs with no 32-bit floats
in fragment shaders (`highp`; with 16-bit floats the shader's hash, pixel positions and clock fall
apart), on a link error or a picture that fails to load. A lost WebGL context hides the canvas at once;
when the browser restores it the shader is linked again and the kept pictures re-uploaded. Under
`prefers-reduced-motion: reduce` no WebGL context is made and no textures beyond the still picture are
fetched; the live gauge line still shows (the rain buttons then change only the words).

**Start-up.** Uncached, the shader takes ~4.5 s to compile on Windows (ANGLE/Direct3D, the laptop's
Intel GPU; cached by the browser after that). It links in the background (`KHR_parallel_shader_compile`,
status polled), the pictures decode off the main thread (`createImageBitmap`) and upload one per task,
and a one-pixel warm-up draw takes the driver's first-draw cost (~40-90 ms) while the pictures load.
Before this, a first visit froze the page for ~5.5 s and texture uploads took ~400 ms on the main thread.

**Weight.** Desktop: picture 463 KB + layers 132 KB + normals 99 KB + effects 77 KB; phones load the
379 KB phone picture instead (220 KB before 23 Dec 2026, which was soft on 3x screens).

### Hero verification (2026-12-22)

| Check | How | Result |
|---|---|---|
| Gauge parsing, wording, crop maths, raster cap and tiers, plate choice, loop on/off rule, people-mask boxes match the shader (38 checks, plus one with a saved live reply) | `node scripts/check_hero.js` | pass (harness) |
| Renders in dry, drizzle and downpour; phone width 390 px | headless Chrome (SwiftShader) screenshots, read | pass |
| Real GPU render, no console errors, live line shows the current reading | Chrome, visible tab | pass |
| 30 fps at 1656 × 725; 4.5 ms a frame (downpour), 4.8 ms (no rain) | Chrome, visible tab, `readPixels`-synced timing | pass (browser) |
| Scrolled away: 0 frames and no pending rAF; back on screen: ~30 fps again | Chrome, visible tab, `window.__cine` | pass (browser) |
| Reduced motion | code path only (`return` before WebGL); not run in a browser | not browser-verified |
| (2026-12-23) Reduced motion, no WebGL, no highp, a picture 404, a link error, context lost then restored: still picture shown, no JS errors, `__cine.fail` names the cause; restored context draws again | Playwright (SwiftShader), screenshots read | pass |
| (2026-12-23) Clock wrap: consecutive frames across the wrap change no more than ordinary frames | `__cineRun`, frame differences by region | pass |
| (2026-12-23) Rain mode change eases in and out (sky step 0.02/255 in the first frame, was 1.8; peak ~1.2) | `__cineRampStep`, frame differences by region; `check_hero.js` (5 checks) | pass |
| (2026-12-23) Ledge splashes and water rings: cost on the Intel GPU +0.09 ms (downpour), +0.05 (drizzle), dry unchanged | headless Chromium on ANGLE/D3D11, `readPixels`-synced, A/B with the previous shader | pass |

## The story: "Follow one storm" (`story.js`, Pattern BB)

**What it is.** `<section id="story">`, between the three numbers and the fair race. One real storm
(27 Sep, Neo Pee Teck Lane) told in seven steps that end with the whole chain on one screen and a link
to `#race`, then a small storm (4 Nov, Upper Paya Lebar) where the rain appeared too late for any method.
Spec: `tasks/phase2_story_brief.md`.

**Numbers.** Every caption, time, label and arrow comes from `data/story.json` (written by
`build_dashboard.py export_story()`, each fact with its source). `story.js` types no numbers; the static
HTML of `#story` has no digits. `python scripts/check_dashboard_numbers.py` recomputes every fact and
fails on any number in a caption that is not one of that step's facts. It also checks that pictures agree
with the arrows on them ("3 of 8" = the warning map's value there; report arrows on the report's place;
the storm-cell arrow on heavy rain), and claims with no digit in them: the chain step must keep its
qualifier ("at equal false alarms"), and phrasings found false in review ("every method warns in time",
"as well or better") must not come back, in the story or in `#why`.

**One alert set.** The whole page uses the 62 drain alerts with junction locations, the fair race's set:
the intro's "≈ 25 min", `#why`, and the race's flash-flood line (7 reports on 5 days) all come from
`lead_curve_junctions.json` and `drain_alert_benchmark_junctions_seed*.json`.

**The warning map** (step 4) is not the per-pixel share of futures: it is the share of the 8 futures with
heavy rain anywhere in each spot's 7 × 7 px (2 × 2 km) box, the quantity the warning rule counts at a
site (`story_27sep_warnbox.png`). The per-pixel map showed 0 of 8 at the site's centre, under a
"3 of 8" label. On that map, spots where only 1 of 8 futures has heavy rain (below the warning line)
are drawn very faint, and 2 of 8 or more at full strength (story.js `app.WARN`).

**Layout.** Desktop (900 px and wider): the controls, then a sticky dark "screen" showing only the current
step's pictures (so it is as tall as that step needs, with no empty bands; the controls sit above it so
Next does not move under the pointer), on the left; caption cards on the right;
a step becomes current while it crosses 68% of the window height (IntersectionObserver), so its card is
still in view for the whole time it is current; the current card has an accent outline, and the others
keep full-contrast text. Narrower: the
controls, then that step's caption only, then the screen (as tall as that step needs), so the text is
read before a tall step such as the 8 futures. Everywhere:
Prev / Play / Next, one dot per step, arrow keys inside the section.

**Arrows.** One SVG overlay over the screen. A map arrow's target is story.json's grid point
(x = column, y = row, pixel centre) mapped into the on-screen box of the panel it names; a chart arrow's
is the (time, value) point. Labels are placed by trying 24 positions round the target and scoring
overlap with other labels (kept 4 px apart), targets, captions, other panels and the chart's rain line;
a placement whose line would pass another target is ruled out. A target that is not the site gets a
dashed ring, so it is never mistaken for the site's ring. Recomputed on every step and on a width change.

**Raster budget.** Panels reuse app.js's `Panel` (canvas backing store pinned at 217 × 120; 46 canvases
in all) and `loadSheet`. Sprites are fetched once, when the section comes within 800 px of the screen.

**Idle cost.** No requestAnimationFrame loop: Play is a `setTimeout` chain (5 s a step, a little more for
long captions) that exists only while playing. It stops when the section leaves the screen, the tab is
hidden, or (desktop) the reader scrolls by any means (wheel, keys, Space, scrollbar): scrolls the story
starts itself are marked and ignored. A resize costs one rAF. At either end the disabled Prev/Next hands
focus to the other arrow, so the keyboard never drops to the page.

**Reduced motion / fail visible.** Nothing starts by itself (Play only runs when pressed); under
`prefers-reduced-motion: reduce` steps change instantly (no fades, no arrow drawing, instant scroll).
Captions are built before any map; if app.js's helpers are missing or the stage throws, the section
becomes a plain list of every caption (the controller is switched off and nothing stays dimmed or
hidden); a sprite that fails says "Map not loaded" in its panel.

### Story verification (2026-12-22)

| Check | How | Result |
|---|---|---|
| Every number on the page matches its source (652 checks after the review fixes) | `python scripts/check_dashboard_numbers.py` | pass |
| The checker fails when it should | 14 mutated copies (wrong "N of 8", "did far worse", "as well or better", "every method warns in time", who-warns-first without false alarms, moved report/cell/futures arrows, wrong frame under "no heavy rain", wrong #why/intro/lede numbers): every one exits 1 | pass |
| Existing outputs unchanged by the rebuild | all 54 pre-story files in `dashboard/data/`, data.json included, byte-identical to the backup | pass |
| JS parses; hero unchanged | `node --check dashboard/story.js`; `node scripts/check_hero.js` (31 checks) | pass |
| Every step at 1440 × 900 dark and light, and 390 × 844: arrows on target, no overlap or overflow | headless Chromium (SwiftShader) screenshots, driven with Next, read | pass |
| Arrow tips at the ring edge of story.json's point in the named panel (map: ±1.5 px; chart: the series point) | the same run, recomputed in the page from panel boxes | pass (all 24 arrows, in dark, light and phone runs, after the review fixes) |
| No console errors; no horizontal scroll at 390 px | `page.on('console'/'pageerror')`; scrollWidth = clientWidth | pass |
| Scrolling picks the step (desktop) | mouse wheel to each card: steps 1–11 in order | pass |
| Play advances, Pause holds, Prev, arrow keys; Play stops at the end, off screen, on a hidden tab, and when the reader scrolls | scripted in Chromium | pass |
| No rAF from story.js when idle | rAF spy, 3 s idle: 0 calls | pass |
| Reduced motion | `reduced_motion: reduce`: not playing after 5 s; next step fully drawn 50 ms after Next | pass |
| Fail visible | sprites blocked: panels say "Map not loaded", 11 captions; app.js blocked: all 11 captions as a list; story.json blocked: a message; a data slip that throws in the first step: class `story-static` only, 11 captions at full opacity, both storm headings and the chain list shown (1440 and 390) | pass |
| Keyboard at the ends; Play's name | Next pressed to the last step: focus moves to Prev, arrow keys still work (same at the start); accessibility tree: `button "Play"` / `button "Pause"`, no glyph, no `aria-pressed` | pass |
| Play and the reader's scrolling | Play advanced 2 steps across its own scrolls; Space and `scrollBy` each stopped it | pass |
| Caption in view for the current step (desktop) | wheel in 100 px steps through the section: 0 positions where the current card is under 25% visible while another card is fully visible (was 6 of 63) | pass |

### Story (Phase 2): independent final check (2026-12-22)

Run by a separate verifier, not the builders, against the working tree at `b78e494` + the Phase 2 changes.

**Design in one paragraph.** Data flows one way: results files and `data/processed` →
`build_dashboard.py export_story()` → `data/story.json` (every fact with its `source`) and four
`story_*.png` sprites in the existing `rain_bytes`/`prob_bytes` encodings → `story.js`, which draws them
with app.js's `Panel`/`loadSheet` and types no numbers itself. `scripts/check_dashboard_numbers.py` is the
gate: it recomputes every stated number (intro, fair race, `#why`, story) from the results files and
exits 1 on any mismatch. Runtime rules: Pattern BB, no rAF loop (Play is a `setTimeout` chain that exists
only while playing), stops off screen and on a hidden tab, nothing plays by itself, instant under reduced
motion, captions readable if anything fails.

| Check | How | Result |
|---|---|---|
| Only the expected files changed; hero untouched; no reserved Windows names | `git status`, `git diff --stat`; `git diff HEAD -- dashboard/hero dashboard/hero.js` empty | pass |
| Existing outputs unchanged | 54 files in the pre-build backup `cmp`'d to `dashboard/data/`: 0 differ (data.json included, so no key lost); `git diff HEAD -- dashboard/data` empty | pass (harness) |
| Numbers | `check_dashboard_numbers.py`: 652 passed, exit 0. Own mutations: "3 of 8" → "4 of 8" in a copy of story.json, and "66% vs 52%" → "66% vs 50%" in a copy of index.html: each exit 1 with the right message | pass (harness) |
| JS and hero | `node --check` on all three `dashboard/*.js`; `node scripts/check_hero.js`: 31 passed | pass (harness) |
| Every step, 1440 × 900 dark and light, 390 × 844 | Chromium (SwiftShader), stepped with the Next button, 33 screenshots read; in-page check per step: arrow tip within the ring radius (5–15 px) of story.json's grid point mapped into the named panel, or of the chart point fitted from the chart's own axis labels; labels inside the screen and not overlapping; no element past the viewport's right edge; no blank canvas | pass (browser) |
| No errors anywhere on the page | whole page scrolled top to bottom in each run: 0 console errors or warnings, 0 page errors, 0 failed or 4xx/5xx requests | pass (browser) |
| No horizontal scroll at 390 px | `scrollWidth − clientWidth` = 0 on every step | pass (browser) |
| Controls | Play → Pause label, advanced one step in 6 s; Pause held for 5.5 s; Prev; ArrowRight key | pass (browser) |
| Off-screen idle | rAF/`setTimeout`/`setInterval` wrapped before load; Play, then scroll to the page bottom, 3 s: Play stopped, 0 calls scheduled or fired by story.js (0 by the whole page) | pass (browser) |
| Hidden tab; reduced motion | `visibilitychange` with `hidden`: Play stops. `reduced_motion: reduce`: not playing after 5 s | pass (browser) |
| Words | no "parent", "layman", "non-technical", "even a" in story.json, story.js or index.html. The only AI-before-map statement is 27 Sep's own minutes (59/49 vs 39), in the same sentence as "this storm flatters the AI" and the fair-race result that the map warned of more, and earlier | pass |

## Verification (2026-09-27)

| Check | How | Result |
|---|---|---|
| Renders, no console errors (desktop, dark and light themes) | Chrome, hard reload | pass |
| Every radar canvas is 217 × 120 | `querySelectorAll('canvas')` in the page | pass (14 canvases) |
| No horizontal scroll at phone width | page in a 390 px iframe: scrollWidth = clientWidth | pass |
| Controls: lead and case switch, denoise slider to step 50, pause stops the hero | scripted clicks in Chrome | pass |
| Timing / idle cost | not measured: the automation tab reported `visibilityState: hidden`, which suspends rAF, so a browser timing reading there would be meaningless | code-level guarantee only (`stop()` cancels rAF) |
| Plain-language pass (2026-09-27, after user feedback): each section says what to look at and why it matters; explorer verdict chips and key moments | headless Chrome render + DOM text check (verdict for the 10:35 forecast: model ✓ 3/8, naive ✗ 1 mm/hr, observed 11.6 mm/hr) | pass |
| Numbers match `results/` | exporter reads the JSON directly; spot-checked against docs/RESULTS.md | pass |

## Attribution

Radar imagery © National Environment Agency (NEA) / Meteorological Service Singapore
(weather.gov.sg), shown for personal, non-commercial, informational purposes only
(see the page footer and `docs/DATA.md`).

## Evidence (Phase 3): five statements, then the full numbers

`#evidence` leads with five plain statements, each with one small bar picture in the fair race's style
(AI orange, sliding the map blue, no-change guess grey; every bar also carries its label and value):

1. Drain alerts: sliding the map warned of more, and earlier (the fair race, `results.fair_race`).
2. Light rain 30 min ahead: the AI places it a little better than the no-change guess; not further ahead.
3. Heavy rain: no better than the no-change guess.
4. Heavy-rain warnings: right about 1 time in 5 in the later weeks, like the simple methods.
5. Early warnings where the radar shows none yet: possible, but about 3 in 4 are false alarms (first test).

Statements 2–4 use the later, larger test (Test 2: 400 forecasts, 41 days), exported by
`build_dashboard.export_test2()` from `results/test2/replication.json` into `data.json` `results.test2`;
the first test is quoted beside it. All tables moved into "The full numbers" (`details.ev-full`), with a
new Test 2 table. "Naive forecast" is now "no-change guess" throughout; the story's glossary is titled
"Words used on this page".

`check_dashboard_numbers.py` (`check_evidence`) confirms `results.test2` matches `replication.json`, and
that each worded claim still holds in the results ("a little better" needs the 30-min light-rain
difference's range above 0; "too close to call" needs the heavy-rain range to include 0; and so on). A
copy of data.json with two altered values fails three checks.

Verified 2026-12-23: 685 checks pass; screenshots of the section read at 1440 dark and light (full numbers
open) and 390 px; no console errors; no horizontal scroll.

## Right now, and the drain (Phase 4)

**Right now in Singapore** (`#now`, under the opening screen, `now.js`). hero.js already fetches NEA's
rain gauges from data.gov.sg every 5 minutes while the tab is visible; it now also keeps the raw reply in
`window.__gauges` and dispatches it as a `sg-gauges` event, so the strip draws from the same request
(no second fetch). Every gauge is placed on the OSM coastline from `data.json` (`grid.lat/lon`, `coast`):
dry gauges as small rings, wet ones filled with the radar's rain colours (5-minute mm x 12 = mm an hour)
and sized by rate, each with its name and rate as a tooltip. The text gives how many gauges are wet, the
heaviest, and the three wettest. If the feed cannot be reached within 12 s, it says so and draws no
readings. This is rain falling now, not a forecast.

**The drain diagram** (`#drain`, in "Why this matters"). The 27 Sep flood site from `story.json` (rain
series, `s1.site_alert`, `s1.flood`, `drain_full`, `heavy`; all checked by `check_dashboard_numbers.py`).
A slider and Play step through 10:30–12:30 in 5-minute steps beside the radar rain chart. Before the
alert the drain is hatched "level not published below the alert line", because PUB's sensor publishes
nothing until 90%; from the alert it shows water to the 90% line (higher is not published); from the
flood report it overflows the street. Play stops off screen or in a hidden tab. The chart is drawn at the
width it is shown at, so its text stays 11 px on a phone.

Verified 2026-12-23: screenshots read at 1440 dark (live, dry), 1440 light and 390 px with a mocked wet
gauge reply (test browser only); slider start, alert and end states and Play read; 0 console errors; no
horizontal scroll; numbers checker 686/686; hero checks 31/31; story checks 0 problems.
