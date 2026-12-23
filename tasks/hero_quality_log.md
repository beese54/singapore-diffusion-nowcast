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
