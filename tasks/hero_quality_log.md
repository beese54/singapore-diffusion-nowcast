# Opening-screen quality pass (started 2026-12-23)

The user's brief (2026-12-23): professional quality; study references; rough version end to end,
then most of the time looking and improving (render, zoom, compare with references, back-to-back
frames for flicker, play with it); throw out what still looks fake after a few tweaks; a fresh
subagent critique as a picky expert, then another full pass; a sharp final render; report what is
still weak or unchecked. No questions to the user: make the creative calls.

## References studied (Google Images, real Singapore downpours, 2026-12-23)
- Heavy rain = a pale grey-white veil: beyond ~100 m buildings and trees wash out fast, colour drains.
- Streaks show mainly against dark things (foliage, shade, under covers); almost invisible on bright sky.
- Rain comes in sheets/gusts: density varies in bands that sweep across; never even.
- Hard ground and water: low white splash mist, stippled matte water; small short-lived impacts.
- Light is flat in a downpour: no sun shafts, no hard shadows.

## Round 0: what looks fake now (screenshots read)
1. Rain streaks: uniform brightness, width and spacing; as bright on the sky as on trees: CG overlay.
2. Frozen white water: the drain outfall (right) and the weir step (left) never move.
3. Rain hitting water drawn as bright rings (check at 100%).
4. Downpour keeps a dark blue sky and fairly clear far towers; real downpour is a pale veil.
5. Dry mode: the plate itself has fine rain baked in and people with umbrellas: read as a sun shower
   just ending. Acceptable; keep "No rain" light.

## Rounds

### Round 1 (2026-12-23)
- Rain rebuilt around the references: a drop shows the blurred average of its surroundings (mix toward
  ~0.66 grey), so streaks show on foliage and vanish on the bright sky; near drops brighter; per-drop
  length/width/brightness; gust bands sweep across; slant follows gusts.
- Downpour light: desaturate 38%, flatter, a depth-based grey-white veil in drifting curtains; sky goes pale.
- Water: flow-map animation of the photo itself (two crossfaded copies). Canal flows toward the camera,
  faster near (measured 1.2 -> 2.6 px/frame far -> near). Hand-traced masks (scripts/build_hero_fx.py ->
  dashboard/hero/fx.png) for the outfall and weir: sheets fall (measured flow down-left), foam churns
  and drifts. Flicker < 1/255 per frame in every region.
- Rain on surfaces: impacts (pit + crown) in perspective, fine stipple, splash mist; splashes on the
  near ledge and rail; drips falling from under the rail (gravity, 1/60 s smear).
- Lamp halos: 22 lit lamps placed by hand (auto-detection caught sunlit glints), glow grows with rain;
  drops passing a lamp catch its light. Packed into fx.png's blue channel above 0.66 height.
- Leaves flutter (<= 1.5 px, gust-driven); trunks and buildings untouched (checked by frame difference).
- Text scrim: was a heavy full-frame darkening that turned the veil muddy; now only behind the words,
  under the menu and at the bottom edge. Contrast vs the brightest 10% behind each text line: all >= 5.4
  (headline) / >= 7.8 (others) at 1905, 1440, 1280 and 390 px wide, downpour and dry.
- Speed on the laptop's Intel UHD (real Chrome): 30 fps, ~9 ms a frame at 1688x711, no scale-down.

### Critique 1 (fresh agent, draft 1): 5/10
Worst: the downpour fogged everything evenly, 2 m railing as much as 30 m lawn ("fog filter");
the near ledge and water showed no sign of being rained on; streaks too short for their speed;
drizzle was just thin downpour; on phones the canal sat under the text; on desktop the headline
covered the canal's far end. Kept: no flicker, masks hold, far mist, streak contrast logic, water flow.

### Round 2 (2026-12-23)
- Downpour light by distance: colour and contrast drain only with distance; near surfaces go
  darker and richer (wet), the veil is zero in the last few metres; white water stays bright.
- Far rain drawn as density curtains drifting down through the veil; far streak layers thinned.
- Near water: dense short-lived rings; splash mist only over far water and ground.
- Near ledge: splashes sized in picture pixels (crown ring wets the concrete dark, 5 droplets on
  ballistic hops, ~0.25 s), and a pale film of water on the slab.
- Streaks 1.5x longer for their speed (no strobing); drizzle falls slower with shorter, fainter
  streaks and drops glinting warm up in the light (sun shower).
- Lamps light the drops passing them (2.4x more); crowns sway more in downpour gusts.
- Water stipple drifts instead of re-seeding 15 times a second.
- Layout: desktop headline narrowed (11.5em, 3.1rem max) and lede 30em so the canal's far end is clear;
  phones show the picture as a 58svh band above the words (canvas sized from its own box), so the
  canal is never under text and the picture is not blown up.
- Checks: motion directions unchanged (outfall down-left, canal toward camera 1.4 -> 2.5 px/frame,
  sky and trees still); text contrast >= 5.6:1 everywhere (1905/1440/1280/390 px, downpour and dry);
  real Chrome on the Intel GPU: 30 fps, ~7 ms a frame at 1656x725, no scale-down.

### Critique 2 (a second fresh agent, draft 2): 6/10
Worst: streaks the same thin white line at every depth and as visible over the sky as over trees;
warm sun glints left on the water and ledge under a grey sky; no visible rings on the canal; ledge
splashes like stuck pixels; the LEFT spout was never masked (frozen); drizzle not a sun shower;
desktop controls on the railing and a black bottom band over the ledge; phone controls below the fold.
Kept: the distance veil ("strongest part"), no flicker, flow direction and speed, right outfall.

### Round 3 (2026-12-23)
- Left spout traced (sheet + foam) in build_hero_fx.py; it now falls and churns like the right one.
- Streaks: visibility from what is behind them (gone over the bright sky, clear over trees and
  shadows); near defocused drops wider (11 px) and twice as visible; drops near lamps lit warm.
- Sun shower: in drizzle, drops inside the picture's own sunlit shafts glitter warm, elsewhere 30%.
- No sun in a downpour: highlights on the water and ledge re-tinted to the grey sky, light cooled.
- Canal rings visible from 15% of the way down the water; splashes on the ledge: crown ring that
  wets the concrete, 5 small droplets with motion blur, ~0.15 s, landing on the slab top only.
- Desktop: hero fills the screen under the menu (no next-section peek), words sit above the railing,
  bottom shade lightened so the ledge shows; phones: 52svh band, plain one-line kicker, rain controls
  above the fold at 390x844.
- Checks: motion directions unchanged (canal toward camera 1.0 -> 2.3 px/frame; sky, trees still;
  brightness change per frame < 3/255 everywhere, the most where rain hits the near water); contrast
  >= 6.4:1 headline, >= 4.8:1 small credit line, all sizes and modes; real Chrome on the Intel GPU:
  30 fps, drawn frames ~2-11 ms (p50-p90) at 1603x749, no scale-down.

### Still weak (honest list)
- The source still is one AI picture: people and umbrellas are frozen, and dry mode keeps the faint
  rain baked into the picture.
- The sky clouds do not drift (displacing them pulls building edges into the sky).
- On phones the band is the 1920 px picture cropped to its middle; fine at 2x, soft on 3x screens.
- Only checked on this laptop's Intel GPU and in software rendering; no real phone or other GPUs.

### Round 4, builder 1: a clean, sharper picture (2026-12-23)
- **Baked rain removed** (`scripts/build_hero_clean.py` -> `data/raw/hero_src/plate_clean.jpg`, same
  2688x1512 grid as depth/normal; `build_hero_assets.py` now uses it, `--raw-plate` for the original).
  Measured on the source: streaks lean 2 degrees from vertical (sky and trees agree), 1-2 px wide; visible
  only on the sky and over foliage and shade (none seen on facades, railings or water at 3x zoom).
  Sky: thin bright ridges coherent along the streak take the median of the pixels 3-5 px aside. Foliage:
  the side median failed there (the veil is so dense the median holds streaks too; a first try also ate
  leaf highlights and looked combed), so what is removed is the bright detail that stays coherent along
  the streak over 21 px (leaf texture does not), positive part only (dark branches kept). Protected: thin
  uprights in the depth map (lamp posts), strong edges (shelter columns, trunks), water, near rail/ledge,
  far footbridge. Three false starts are worth knowing: "depth < 0.06 = sky" ate the upper left building
  (depth map gives it ~0.04), a green test that gave grey 25% weight hit window grids, and a left-bank
  shade zone smoothed bark (left bank had no visible streaks; dropped).
  Result: 3.6% of pixels changed (mean 4.3, max 61 levels), all in sky/foliage/shade; outfall, canal,
  near rail differ only by re-encoding (max 6-7). 100% before/after crops read: sky dashes gone, the big
  right-bank tree's streak veil gone, leaves/palms/person/umbrella/columns/lamps/antenna unchanged.
  Line energy at the rain angle vs +-20 degrees on the big tree: 1.43 -> 1.08 (1.0 = no direction).
- **Left in:** the warm-lit trees left of centre keep some drooping vertical texture; at 1920 it reads as
  wet foliage painted into the picture, and removing more would flatten the trees.
- **Phones:** the task assumed plate_1920 cropped; phones actually loaded plate_1280, about 1:1 with their
  1.5x backing store (590x665 on a 393x852 3x phone). Renders upscaled to 3x showed the backing store, not
  the plate, made the band soft: the full 2688 source at 1.5x backing looked no better (just aliased),
  2x backing was a clear gain, and at 2x a 1664 plate matched 1920. So: new full-frame `plate_1664.jpg`
  (379 KB; full frame keeps uv alignment with layers/normal/fx and works in landscape), a 'phone' raster
  tier (narrow + dpr >= 2 + > 4 cores: up to 2x, 0.8 MP; still under the desktop's 1.2 MP, and the
  late-frame fallback still applies), and the poster `<picture>` takes the same file below 760 px, so one
  download. Checked in Chromium: 1440@1 and 1280@1.5 load plate_1920, 1100@1 plate_1280, 390@3 and 360@2
  plate_1664 (backing 780x878 / 720x832); a landscape phone (844@3) used to fetch both 1920 (poster) and
  1280 (canvas): the canvas now follows the srcset rule, one download everywhere.
- **plate_1920:** re-made from the clean source with the same settings. A light unsharp mask was tried
  (radius 0.8, 45%): no visible gain at desktop backing sizes, +45 KB, not shipped.
- **Measured after:** flow unchanged (canal toward camera 1.0-1.6 px/frame mid, 2.3-2.4 near; sky and
  trees still); phone frames: still regions change 0.04 levels a frame, no pixel > 8 (no shimmer). Dry
  near-canal brightness change reaches 4.4/255 a frame, the same with the old plates (pre-existing).
  check_hero 37 checks (6 new: phone tier, plate choice), numbers checker 686/686.
- **Not checked:** real phones. iOS Safari may report few cores (then iPhones keep the old 1.5x tier with
  the new plate); phone GPU cost at 2x is inferred, not measured.
- Renders: scratchpad r4/plates/ (final/, phone/, desk/, work/ for the cleaning crops).

### Round 4, builder 2: clouds that drift (2026-12-23)
- **Sky map** `dashboard/hero/sky.png` (new, 960x540 grey, 9 KB; `scripts/build_hero_sky.py`): distance from
  each sky pixel to the nearest non-sky pixel, in 1920-picture px (0-160 px -> 0-255). Sky = depth < 0.015
  (the depth map's sky is exactly 0; buildings >= 0.18), largest piece; min-filtered before downsizing so a
  texel never claims more room than there is. Read at 100% over the picture: the drying poles on both towers
  are already outside it; a TV antenna on the far right block's roof was inside, cut with a hand box.
- **Drift** (shader `clouds()`): the picture is displaced only where the map says >= 18 px from any edge,
  fully from 120 px, so the displacement is always a small fraction of the distance to the nearest edge.
  Wind right to left; speed scales with height above the horizon (a cloud deck in perspective), 0.3 /
  1.2 / 2.4 px/s at the top for dry / drizzle / downpour. Flow-map crossfade of two copies (10 s cycle,
  phase varies across the sky so it never pulses as a whole); a 14 s cycle at 1.6 px/s was tried first and
  visibly softened the bright cumulus at mid-crossfade (2x crops), so cycle and speed were cut: copies are
  now <= 6 px apart in drizzle, and fine-detail energy varies only +-4% over a cycle. Plus a slow churn
  (5-9 px, ~40 s) and a drifting thicker/thinner density (+-3-7% brightness, ~1.2 px/s, no crossfade, so
  this is what makes the long view change: t = 0/20/40/80 s read as the dark mass moving and the sun's gaps
  opening and closing, not as a smeared picture).
- **Downpour scud**: darker ragged fragments (fbm, domain-warped, on a perspective cloud deck) over the pale
  veil, ~3.5 px/s overhead (phase correlation), fading toward the horizon where more rain is in between; a
  first version kept them strong near the horizon and read as dark puffs; faded and toned down. Sky only
  (from 3 px off any edge; luminance only, no displacement).
- **Measured** (1920x1080 test frames, swiftshader; new region "skyline": non-sky within 12 px of the sky,
  and sky within 12 px of an edge, mapped through the shader's crop): new vs old shader at the same t, rain
  0 / 0.35 / 1, t = 3.3 and 27.1: skyline non-sky pixels identical (max diff 0), sky-side edge band identical
  in dry and drizzle (downpour: scud brightness only, max 7/255), trees L identical; sky core differs (the
  drift). Consecutive frames: sky per-pixel change <= 2/255, mean 0.02; region mean steps 0.00-0.04/255:
  no flicker. motion_check.py identical to the old shader in every region (trees L still).
  Drift speed by phase correlation (1 s): top-middle 0.9 px/s drizzle, 2.0 downpour, ~0.1 dry.
  Real page (desktop 1440x900, phone 390x844@2, three modes): sky.png loads (200), canvas on, no errors.
  check_hero 37, numbers 686/686.
- **Not checked**: on a real GPU (only swiftshader); watched as video (judged from frame series and crops).
  Switching rain modes slides the sky up to ~6 px (drizzle) / ~12 px (downpour) over the 1-2 s ramp, read
  as the wind picking up; not judged in motion.
- Renders: scratchpad r4/sky/ (m*/ plate-only frames, e/ old-vs-new pairs, page/ screenshots).

### Round 4, builder 3: the people with umbrellas (2026-12-23)
- **Found** (plate_1920 at 6-10x, picture px): A pink umbrella, left bank at the front edge of the curved
  shelter, canopy x 277-315 y 642-657, feet y 700 (~29 px/m); B a person without an umbrella by the shelter,
  x 503-520 y 672-716; C teal umbrella held tilted over the shoulder on the right-bank walkway, canopy
  x 1508-1537 y 650-673, feet y 719 (~33 px/m); D red umbrella on the same walkway, canopy x 1683-1738
  y 674-690, feet y 767 (~48 px/m). All four are mid-stride; C and D walk along the walkway's front columns,
  so rain landing on the canopies would be doubtful; water running off a wet rim is not.
- **Not attempted:** making anyone walk; any motion of the bodies; B (nothing honest to add: the rain
  already falls in front of all of them, mid and near streak layers cover depth 0.58-0.71).
- **Rim drips** (shader `umbrellaDrips`, no mask needed): drops leave fixed rib tips, fall with gravity at
  each figure's scale (g = 9.8 m/s^2 x px/m: 284 / 323 / 470 px/s^2) to the ground at its feet, smear over
  1/30 s, lean slightly with the wind, a soft flattened flick where they land. Solved per pixel (the pixel
  tau s of fall below the tip shows the drop released tau s ago), so a downpour's stream costs the same as a
  rare drip. Rate: one drop per tip every ~2.6 s with the rain off (umbrellas still wet), ~0.75 s in drizzle,
  ~0.14 s in a downpour; uneven release (up to 0.8 of a cycle), one in four skipped, each drop its own size.
  Three versions thrown out on the way: (1) 8 points along the whole rim, bright: read as white specks on the
  bodies, and two hanging under A's canopy looked like glowing eyes -> only tips that fall clear of the body;
  (2) a drop sitting at C's tip showed as a stuck bright pixel -> drops fade in over their first 3 px, from
  behind the rim; (3) C's two strands 2.5 px apart read as a ladder and the downpour stream as an even
  dotted line -> one strand from the tilted umbrella's low edge (where its water gathers), uneven release.
- **Canopy lean** (people.png R, rotation about the hand, mask feathered ~0.5 px): measured against the old
  shader at the two extremes of a 1-hour run (found by evaluating the shader's own noise in numpy): D tip
  0.5 / 0.9 px in opposite directions, D left 0.4, C <= 0.8, A p95 0.4; at most 0.18 px a frame, so it cannot
  shimmer. At 5x amplitude (test only) it moved as a rigid piece, with a torn right tip on D in one frame:
  that is why it stays small. Honest verdict: barely perceptible; kept because it is safe and costs one texture
  read inside three small boxes.
- **Rain on the ground is no longer drawn on the people** (impacts and stipple used the faces-up map, which
  marks A's and C's bodies as ground). A first try also removed the splash mist there and left a visible
  step at the silhouette (figure crisper than its surroundings, a cut-out look): the mist and veil stay.
- **Measured** (1920x1080 test frames, swiftshader, same instants as the old shader, rain 0 / 0.35 / 1):
  outside the four figure boxes not one pixel differs (max 0). Frame-to-frame change in each figure's box,
  old -> new: dry mean 0.01 -> 0.01-0.02 (D max 9 from the dry lean, A one drip); drizzle mean 0.36-0.64 ->
  0.46-0.69, box-mean step max 0.22 (D) / 0.62 (C, same as old 0.54-0.59 from the rain); downpour mean
  2.0-4.5 -> 2.4-5.2 (the rain streaks dominate). B unchanged everywhere. Drop fall tracked frame by frame:
  D's step grows ~0.65 px/frame/frame (expected g/900 = 0.52), A's ~0.3 (expected 0.32). motion_check.py
  identical to the old shader in every region. Real page (desktop 1440x900, phone 390x844@2, three modes):
  people.png 200, canvas on, no errors. check_hero 38 (new: people boxes in the shader match the build
  script; verified it fails on a mismatch), numbers 686/686.
- **Seen at 1:1:** the drips are hard to spot in stills (D's right-tip fringe shows at 2x in a downpour);
  in motion a falling glint beside a figure is what should register. On desktop A sits behind the lede text.
- **Not checked:** watched as video on a real GPU; phones (on the 52svh band the figures are near or past
  the edges of the crop).
- Renders: scratchpad r4/people/ (v1-v8 drafts, fin/ final frames, h5/ old-shader frames at the same t,
  add*_*.png what the change adds, ext*/ lean extremes, page/ screenshots).

### Round 4, builder 4: speed, robustness, other GPUs (2026-12-23)
- **Long-open flicker fixed** (found by rendering t = 3004 s, the page open ~50 min): rain bands, veil
  curtains and splash mist moved by `uTime * (a + b * gust)`, so every gust change shifted them by
  b x elapsed time. At t = 3004 s in a downpour the veil over the far towers jumped 4.7/255 a frame on
  average (max 8.7; sky 3.9), 30x the 0.14 at t = 43 s: read as a flashing veil. Now those phases, and the
  rain's fall (its speed follows the rain level, which also jumped every streak during a mode change),
  are integrals worked out on the CPU (`uPh`); gusts (`uGust`, the same float32 hash in JS) and the sun's
  drift (`uLight`) come from the CPU too. After: 0.07 (towers) and 0.05 (sky) at t = 3004 s, the same as
  at t = 43 s. Same frame as before wherever the gusts had been steady (t = 3.3 s, all rain levels: max
  diff 1/255); with the old phase formula plugged back in, max diff 1 at t = 27.1 s, so nothing else moved.
- **Clock wrap**: was `now % 3600` with a hard jump (measured at the old wrap: near ledge 4.5/255 step dry,
  canal 3.9 downpour, plus the parallax drift jumping). Now the shader clock counts frames since load
  (a paused loop resumes where it was), wraps at 3060 s (multiple of every repeating cycle, checked) and
  crossfades old and new clock over 2 s (two draws for those 2 s). Runtime path rendered across the wrap
  (`__cineRun`, downpour and dry, 960x540): every consecutive-frame difference within the ordinary range
  (whole frame 1.6-2.2/255 downpour, 0.14-0.17 dry). Mid-crossfade the rain shows twice the streaks at
  half strength for about a second (crop read: reads as a lighter gust band); dry sky changes 0.07/255 a
  frame instead of 0.01. Once every 51 minutes.
- **16-bit GPUs**: emulated in numpy: with fp16 the hash gives 18 distinct values instead of ~2600 (93% of
  rain cells would hold a drop instead of 39%), the far rain lattice steps 0.25 cell (~5 px) at t = 5 s and
  2 cells at t = 60 s, picture pixel positions step 0.5 px. Not fixable by wrapping time, so GPUs without
  fragment highp (precision < 20 bits) keep the still picture. Forcing `precision mediump` in SwiftShader
  changes 0.08% of pixels at t = 3000 s (single drops at hash edges) because SwiftShader runs mediump at
  ~32 bits: it cannot show the 16-bit failure, hence the emulation.
- **Start-up on Windows** (real Chrome, Intel UHD via ANGLE/D3D11, `EXT_disjoint_timer_query`): an uncached
  compile of the shader took **5.5 s and froze the page** (status asked for at once). Now linked in the
  background (`KHR_parallel_shader_compile`, polled): fresh load with an uncached shader, the canvas came on
  at 4.7 s and the main thread never stalled more than 53 ms meanwhile; no long task from the hero. One call
  for the umbrella drips instead of three cut the compile 5.7 -> 4.4 s (same pixels). Texture uploads from
  undecoded `<img>` took ~420 ms on the main thread (plate 269 ms); now decoded off-thread
  (`createImageBitmap`), uploaded as RGBA (RGB made Chrome repack: 74-87 ms vs 38-46 ms for all six), one
  per task. The first draw with a new program cost 36-92 ms more: now a one-pixel warm-up draw while the
  pictures load. **The 77 ms spike**: most likely that first draw or an upload; could not watch frame pacing
  live (the Chrome window was covered, rAF ran at 1 fps), so it is inferred, not confirmed.
- **Cost** (GPU timer, 1549x775, interleaved, medians): downpour 6.92 -> 6.21 ms, drizzle 6.68 -> 5.94,
  dry ~3.5 unchanged. Where it goes (downpour): falling rain ~2.5 ms, veil noise + scud ~1.5, surface
  impacts ~0.6, the rest of the rain block ~0.5, the picture/water/clouds ~2. Cuts, all pixel-identical:
  rain sheets and their gust bands skipped where their depth mask is zero, the drop shading skipped where no
  drop falls, veil curtains skipped in the last metres, per-pixel gust
  noise and light vector moved to the CPU. SwiftShader cannot rank this (it runs both sides of every branch:
  a shader that returns at its first line cost as much as the whole one).
- **Failure paths, read in screenshots** (SwiftShader Playwright): reduced motion (emulated: canvas
  display none, only the poster plate requested, no errors; the rain buttons then change only the words:
  left as is, noted in the README), no WebGL, no highp (`?test&prec=low`), fx.png 404 (only the browser's
  own 404 line in the console), a shader link error, context lost (canvas hidden at once, no fade of blank
  contents) then restored (relinked, pictures re-uploaded from the kept bitmaps, drawing again): all keep
  the still picture and log no JS errors; `window.__cine.fail` names the cause.
- **Checks**: check_hero 44 (6 new: gust range, frame steps = integral, phase steps per frame at 3000 s,
  wrap crossfade, LOOP is a multiple of the shader's cycles, no gust x uTime; the phase check fails on the
  old formula: step 13.4), numbers 686/686, motion_check identical to the old shader at t = 20 s, desktop
  and phone screenshots in three modes read.
- **Not checked**: real phones and other GPUs (only Intel UHD and SwiftShader); frame pacing on the real
  GPU live (window covered); a real 16-bit GPU (emulated).
- Renders and scripts: scratchpad r4/perf/ (rt.py A/B and timing with a replaced hero.js, wrap.py,
  fallbacks.py, fp16.py; ab/, big/, wrap0/, wrap1/, oldwrap/, mp/, fb/, page/).

### Round 4, builder 5: whole-picture polish (2026-12-23)
- **Looked at** (1920x1080 test frames, dry / drizzle / downpour at t = 0, 7, 19 s plus runs of consecutive
  frames, 100% and 2-5x crops; page screenshots desktop 1440x900 and phone 390x844@2 in three modes):
  far tree line, far water, lamp halos, near ledge, railings, outfall and both spouts, the people, the
  skyline, the sky. **The five worst, in order:** (1) splashes on the near ledge: clumps of opaque white
  "pills" that sat in place for ~5 frames, and white chevrons on the slab's vertical front face (slow
  droplets fell below their launch point: -v a + g a^2 / 2 > 0 at a = 0.16 s for v < 190 px/s); (2) rain
  on the near and mid water drawn as short white horizontal dashes (rings laid out on the water plane came
  out ~9:1 there) that stayed still on water flowing at 2.6 px a frame; (3) a change of rain mode started
  at full speed in its first frame (the level moved 3.5% of the gap each frame: the sky jumped 1.8/255 at
  the press, then slowed); (4) a faint warm cast on the sunlit mid trees in a downpour; (5) near streaks
  like long uniform wires over the right block. (4) and (5) read fine at 1:1 (trees r-b 0.7 vs -6.5 for the
  right bank; streaks vary in length and show mainly against the dark corridors): left as they are.
- **Ledge** (`ledgeSplash`): at the ledge's own scale (~1 m away, ~500 px/m, so g ~ 4900 px/s^2): a fizz
  of small soft flecks (11x7 px cells, a fleck lifts off its impact and is gone in ~1-2 frames), and now and
  then a bigger drop's flat crown with four faint droplets smeared over 1/60 s that vanish as they fall
  back. Only on the slab top (y 1012-1046 of the picture). The old "ring that darkens the concrete" was
  dropped (the slab is already wet). Measured: bright outlier pixels on the front face 149 -> 59 (the rest
  is the plate's own), slab region-mean step per frame max 0.65 -> 0.49; drizzle shows sparse flecks.
- **Water rings** (`nearRings`): in picture px, ~3:1 (the near water is seen ~18-20 degrees down),
  smaller and flatter with distance, a line ~1 px thick all round (distance measured through the ellipse's
  gradient), spreading ~30 px/s, gone in 0.32 s, a short bright jet as the drop lands, and carried toward
  us by the water's mean velocity. Only on the near water (persp > 0.45); the water-plane impacts now draw
  only on the ground, and the fine stipple stands for distant rain on the water. Mid water reads as matte
  stipple without dashes. A drift-carried ring can cross cells, so four cells are searched.
  Cost on the laptop's Intel UHD (headless Chromium on ANGLE/D3D11, `readPixels`-synced, A/B with the
  previous shader): first version +0.15 ms downpour and **+0.65 ms with no rain** although none of it runs
  then: carrying the water velocity out of the flow branch in a variable did that (found by variants).
  Recomputed in place: +0.09 ms downpour (6.24 -> 6.33), +0.05 drizzle, dry 1.87 -> 1.86; ledge splashes
  cost nothing measurable; time to ready with an uncached shader no longer than before.
- **Mode change** (`rainFollow`, exported): a critically damped follower (closed form, any frame length):
  0 -> 1 is 0.002 after one frame, 0.37 at 0.67 s, 0.90 at 2 s, then exactly 1; a switch mid-change carries
  on a little (to 0.42 for a drizzle target) and settles. Rendered through the runtime's own `step()` (new
  `?test` hooks `__cineRampStart` / `__cineRampStep`): sky top brightness step 0.02 / 0.39 / 0.46 / ... 1.1
  at most per frame (old: 1.82 in the first frame); the frame at R = 0.58 reads as a believable in-between.
  check_hero 49 (5 new: eases in, no jump or overshoot, ~90% at 2 s, same curve at 60 fps, mid-change switch).
- **Unchanged:** dry frames pixel-identical to before at t = 0, 7, 19; in rain, changes only below y 656
  (water and ledge). motion_check identical in direction and speed (canal near 2.6-2.8 px/frame toward the
  camera, sky and trees still); the weir curtain's per-frame change at t = 19 (max 4.1 drizzle) is the same
  with the old shader. Contrast (contrast.py): headline >= 6.4:1, small text >= 4.9:1 at 1905/1440/1280/390,
  downpour and dry. Numbers 686/686.
- **Not checked:** watched as video on a real screen (judged from frame runs); real phones. The clouds still
  slide a little while the rain level changes (their speed follows it; ~0.8 px a frame at most mid-change,
  read as the wind rising; mostly under the veil in a downpour).
- Renders: scratchpad r4/polish/ (base/ and seq/ before, v1-v5 drafts, fin/ and fseq/ final, ramp0/ old and
  ramp1/ new mode change, page1/ screenshots, tools/ crop, strip, ramp, pairs and GPU timing scripts).

### Critique 3 (two fresh agents, evidence pack r4/pack/ at 4e9cbca): 6/10 and 6.5/10
Worst, merged: (1) in a downpour the rain never lands on the near ledge, rail or water (both critics' #1);
(2) the sun's warm grade survives on the outfall jets, the near water under the rail and the left low-flow
channel: a colour seam right at the rail; (3) streaks all one hairline at one angle, thick bright lines on the
phone; (4) water "slower in downpour" (canal mid 0.78 vs 1.49 px/frame); (5) the strip under the rail a
crumpled-foil texture, brightness 2.5-5.3/255 a frame; (6) jets slow and sticker-like; (7) lamps without
scatter; (8) people frozen; (9) drizzle streaks too even; (10) dry mode keeps rain cues; trees still in the
wind; phone band fades the near rail into a muddy band. Kept by both: plate, distance haze, downpour sky,
stable sky/buildings, flow direction and gradient, drizzle look, desktop text layout.

### Round 4 fixes (critique 3, 2026-12-23)
- **Checked first, against the pack and with new measurements:** the "slower in downpour" reading was mostly
  the probe: Farneback on veiled, low-contrast water. Phase correlation on high-passed crops gave the old
  downpour canal 3.84 / 1.74 / 1.43 px/frame (near / lower mid / mid) against dry 3.98 / 1.92 / 1.79, nearly
  equal; but the surface stipple drifted *upstream* (`-uTime * 7.3` in W.y), against the water. The foil
  texture and the strip's flicker had a cause no one had named: the flow map dragged the rail's own pixels
  (it sits across the water) up to ~45 px into the water above and below it.
- **One light in a downpour:** the sun's warmth (r-b) is taken out near as well as far, scaled by how warm
  the pixel is (greens keep their colour), only from drizzle upward (a sun shower keeps its sun); the wet
  "darker, richer" squaring no longer applies to water; white water goes to a cool off-white. Measured r-b
  (downpour, t = 12): left channel 26 -> 7, near water 6 -> -4 (mid water -13), right jet 15 -> -15; drizzle
  frame keeps its warm water and rays (read).
- **Water and the rail:** a sample that lands on the rail is taken from the far side of it (the water runs on
  behind the rail); a plain clamp was tried first and drew combs above the rail (seen on the phone band).
  Near water smeared along the flow over 1/30 s (two extra flow samples, persp > 0.5). Canal flow x1.45 in a
  downpour (amplitude, not period, so LOOP still holds); rings ride the faster water. The stipple on the water
  is now a flow map of its own (two crossfaded copies) carried at the water's speed. Result: "canal near"
  brightness change a frame 3.47 -> 1.55 (dry), 2.56 -> 1.67 (downpour); phase-correlation speeds downpour
  vs dry: lower mid 2.98 vs 1.92, mid 2.82 vs 1.79 (Farneback 3.13 / 2.28 / 1.34 vs old 2.11 / 1.50 / 0.78).
- **Rain landing in front of us:** new `railSplash` (rail ~1000 px/m from its 5 cm / 48 px: a small burst on
  the top for a frame or two and three droplets flung up, 1/60 s smear, ~25 at once across the frame in a
  downpour); drips under the rail every ~14 px (was ~20), 0.6-2.2 s apart, beads as small lenses with the
  sky's highlight, the falling drop brightest at its head; ledge flecks and crowns brighter and a little bigger.
  At 3x the ledge flecks read as short bars; at 100% as a fizz. Kept subtle on purpose.
- **Streaks:** each drop leans +-3 degrees; mid and near layers wider and fainter (1.4 / 2.1 px at 0.56 / 0.78
  instead of 1.2 / 1.6 at 0.68 / 0.95); on a small band (CSS height < 820 px) thinner (to 0.55x, min 0.8 px)
  and 30% fainter: the phone's thick lines are gone (page shot read). Drizzle drops outside the sun's shafts
  0.30 -> 0.24.
- **Trees in the wind:** in rain the crowns also toss (~1 Hz, up to ~1.3 px, amplitude grows with rain and
  gusts, never a speed). Streaks switched off for the measurement: trees median 0.02 -> 0.05 px/frame, p90
  0.06 -> 0.15; region brightness step <= 0.07/255; t = 12 vs 13 crops read: no jelly. Dry unchanged.
- **Lamps:** a second, wider and fainter bloom (sqrt of the glow) in the rain.
- **Phone band:** the scrim stays clear to 78% and fades after the rail (0.22 at 89%, 0.82 at 94%): the rail
  frames the canal instead of sinking into a muddy band. Eyebrow contrast 10.0-10.6:1.
- **Rejected:** people walking or a painted-out person B (nothing honest to add from one still; builder 3's
  finding stands); dry mode relabelled or umbrellas painted shut (it reads as "just after rain", which the
  plate is); a dead near-left lamp lit (the plate paints it off; a working lamp beside a dead one is common);
  a separate veil for buildings vs trees (both use the depth map: a bright facade is already near the veil's
  colour, so the same veil lifts dark trees more; that is how airlight looks); jet edge flutter (the jet's
  streaks already run ~18 px a frame, too fast for the probe; the grade fixed what looked pasted on); a low
  mist band on the ledge (at 1 m there is nothing to see).
- **Checks:** check_hero 49, numbers 686/686, node --check; contrast >= 6.3:1 headline, >= 4.8:1 credit, all
  sizes and modes; sky and trees still in motion_check (sky 0.02/255 a frame). Intel UHD (ANGLE D3D11,
  1549x775, medians, second round): downpour 6.33 -> 6.85 ms, drizzle 5.97 -> 6.42, dry 1.83 -> 2.29.
- **Not checked:** real phones and other GPUs; watched as video (judged from frame runs and crops).
- Renders: scratchpad r4/c3/ (v/ drafts and crops, seq/ and nostreak/ consecutive frames, page1-3/ page
  shots, final/, tools/ z.py, pair.py, pc.py).

### Round 4 final verification (2026-12-23, at 9b98dbd)
- **Checks:** check_hero 49/49 (exit 0), check_dashboard_numbers 686/686 (exit 0), `node --check` clean on
  app.js, hero.js, now.js, story.js. No breakage found, so no code changed in this pass.
- **Frames** (1920x1080 test frames, swiftshader): dry / drizzle / downpour at t = 3; six consecutive frames
  (t = 3.000-3.167, 30 fps) in downpour and in dry. motion_check, downpour (dry in brackets): canal near
  dy +2.94 (+2.87) px/frame, brightness step mean 1.09 (1.10); lower mid +2.97 (+2.20); mid +1.57 (+1.70,
  Farneback under the veil, see the round 4 fixes note); outfall sheet +0.79 (+0.76); weir curtain +1.03
  (+0.91); sky 0.00 px, step 0.04 (0.00); trees L 0.03 px, step mean 0.29 max 0.56 (0.00, dry is still).
- **Contrast** (contrast.py, downpour / dry): headline >= 6.3:1 (1280x720 downpour is the lowest), lede
  >= 7.9, credit >= 4.8 (1280x720 dry, the lowest of any text), eyebrow >= 9.3, status >= 11.5, AI label
  >= 7.3 (phone downpour).
- **Console** (normal load, no `?test`, 7 s, SwiftShader Playwright): desktop 1440x900, phone 390x844@2
  (mobile + touch), both with reduced motion emulated, and `?rain=downpour`: no console errors or warnings,
  no page errors, no failed or 4xx requests. Canvas on (display block, `__cine.fail` empty) except under
  reduced motion (display none, fail = "reduced-motion", the still picture shows). Clicking Downpour,
  Drizzle, No rain, Live, Downpour in turn on desktop, phone and reduced motion: no errors, status text
  follows. `__cineFrame` is not exposed without `?test`.
- **Read:** the three stills; downpour crops at 100% (water, foreground, trees, right bank, outfall);
  frame-pair differences (water, outfall); the near ledge in three consecutive frames at 1.5x; the dry sky;
  page shots desktop and phone in three modes; the reduced-motion page on desktop and phone.

### Round 4 - still weak (honest list)
1. **Never watched as video on a real screen or a real phone.** Every judgement is from SwiftShader stills,
   frame runs and crops; GPU timing exists only for the laptop's Intel UHD. Frame pacing live, real 16-bit
   GPUs (emulated only) and phone thermals are unchecked.
2. **Near-ledge splashes read as small vertical white ticks** at 1.5x: similar size and spacing, a little
   like a pattern stamped on the slab. At 100% in motion they pass as fizz, but a close look finds them.
3. **Rings on the water just below the rail** still read as short horizontal white dashes in a still at
   100% (they are 3:1 ellipses only a few px tall there). Better than before (they ride the flow), not
   gone.
4. **Dry mode is not dry:** the canal is in spate, the outfalls gush, people hold umbrellas, all from the
   plate. It reads as "just after rain", which is honest for the picture, but "No rain" over a full canal
   is a mismatch a careful viewer will notice.
5. **Reduced motion shows the sunlit plate whatever the mode** (Live said "Raining now" over sun rays in
   this run). The words change, the picture does not.
6. **The people never move** apart from the lean and the drips: a frozen walker on the right path is the
   most likely "it's a still picture" tell in a long look.
7. **Falling streaks are still the main cue of rain and are uniform in kind** (one family of thin lines,
   small lean variation): no out-of-focus near drops, no drops hitting a lens, no streak brightness tied
   to what is behind them except via the grade.
8. **Outfall jets** move by texture scrolling inside a fixed mask: the jet's outline never changes, so it
   is a sheet sliding in place, not a jet that breathes with the flow.
9. **Mid canal under the veil**: the optical-flow probe still reads it slightly slower in a downpour than
   dry (1.57 vs 1.70 px/frame); phase correlation says faster. Unresolved which a viewer perceives.
10. **Trees toss only in rain, and only a little** (~1 px); far trees are frozen. In a real Singapore
    downpour with gusts the crowns move a lot more; more motion here would need per-tree masks that the
    picture does not have.
11. **Mode change slides the clouds a little** (~0.8 px a frame at most mid-change) and the 51-minute
    clock crossfade doubles the streaks for about a second: both rare, both visible if one is watching.
- Renders: scratchpad r4/final/ (still_*, seq_* downpour run, dseq_* dry run, crops/, page/ screenshots,
  console_*.png, tools/console.py and clicks.py).

### After round 4 (2026-12-23): reduced motion follows the mode
- With reduced motion (or no WebGL) the still picture used to stay sunny under "Raining now". It now greys over
  in rain (drizzle: slightly muted; downpour: desaturated, flatter), set from the same target as the shader.
  Checked in Playwright with reduced motion emulated: dry / drizzle / downpour give no filter / light / heavy,
  no page errors; downpour screenshot read.
