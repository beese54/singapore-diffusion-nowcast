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
Google Gemini and built by `scripts/build_hero_assets.py` into `hero/`: the picture (1920 or 1280 px),
a packed `layers.jpg` (R depth, G flowing-water mask, B faces-up mask) and a surface-normal map. On top it
adds flowing canal water, a slowly drifting warm light, a gentle depth parallax on pointer and scroll,
grey distance haze, ripples on hard ground, and rain in four sheets (the far sheets hide behind nearer
things using the depth map). It is labelled on screen as an AI illustration.

**Live rain.** The browser asks data.gov.sg's free real-time rainfall feed
(`api-open.data.gov.sg/v2/real-time/api/rainfall`, CORS open, no key) on load and every 5 minutes
while the tab is visible. 5-minute totals × 12 = mm an hour. Rain amount = 0 when every gauge is dry,
otherwise rising with the share of wet gauges and the heaviest reading (`rainFromReadings`). If the feed
fails, the page says so and shows the rain as an illustration. Visitors can also preview
No rain / Drizzle / Downpour (`?rain=dry|drizzle|downpour`). Credit and licence (Singapore Open Data
Licence 1.0) are in the hero and the footer.

**Raster budget.** Backing store = hero CSS size × min(dpr, 1.5), capped at **1.2 MP** (0.6 MP below
760 px wide or on ≤ 4 cores), at **30 frames a second**. Measured on the build laptop (Chrome, visible tab):
1.8 MP took 18 ms a frame; after the cap and skipping water and sky work outside their masks, **4.5 ms
at 1656 × 725**. If frames still arrive late for about a second, the resolution drops by 20% steps to 40%.
Unlike the radar panels, the picture is cropped to the hero's shape inside the shader, so a
ResizeObserver resizes the backing store (once per frame at most).

**Idle cost.** The loop runs only while the hero is on screen (IntersectionObserver), the tab is
visible and motion is allowed (`shouldRun`); otherwise the requestAnimationFrame is cancelled.

**Fail visible / reduced motion.** The still picture (`<img>`) is always underneath; the canvas fades in
only after its first frame. Under `prefers-reduced-motion: reduce` no WebGL context is made and no
textures beyond the still picture are fetched; the live gauge line still shows.

**Weight.** Desktop: picture 465 KB + layers 132 KB + normals 99 KB; phones load the 220 KB picture.

### Hero verification (2026-12-22)

| Check | How | Result |
|---|---|---|
| Gauge parsing, wording, crop maths, raster cap, loop on/off rule (31 checks, incl. a saved live reply) | `node scripts/check_hero.js` | pass (harness) |
| Renders in dry, drizzle and downpour; phone width 390 px | headless Chrome (SwiftShader) screenshots, read | pass |
| Real GPU render, no console errors, live line shows the current reading | Chrome, visible tab | pass |
| 30 fps at 1656 × 725; 4.5 ms a frame (downpour), 4.8 ms (no rain) | Chrome, visible tab, `readPixels`-synced timing | pass (browser) |
| Scrolled away: 0 frames and no pending rAF; back on screen: ~30 fps again | Chrome, visible tab, `window.__cine` | pass (browser) |
| Reduced motion | code path only (`return` before WebGL); not run in a browser | not browser-verified |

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
