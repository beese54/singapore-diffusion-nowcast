#!/usr/bin/env python3
"""
build_hero_fx.py -- the hand-drawn effect masks for the opening screen's picture
(dashboard/hero/fx.png), so the white water in it moves instead of standing frozen.

Shapes are traced by eye on data/raw/hero_src/plate.jpg (the AI picture), in picture uv
(0..1, y down), the way a VFX artist rotoscopes a plate:
  R  falling sheets (the drain outfall on the right, the curtain over the weir wall)
  G  foam and churn (the pools under them, the rushing channel before the weir)
  B  near the white water: its flow direction, as an angle (0..1 = -pi..pi, x right, y down);
     everywhere else (all lamps sit above 0.66 of the height, all white water below 0.70):
     the glow around each lit lamp, which rain spreads into a halo. Placed by hand: automatic
     detection also caught every sunlit glint on the water. (Not an alpha channel: browsers
     premultiply decoded images, which would wipe R, G and B wherever the glow is 0.)
Soft edges (blurred), so nothing in the shader shows a seam.

Usage: python scripts/build_hero_fx.py   -> dashboard/hero/fx.png (1920 x 1080)
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
W, H = 1920, 1080

# (points in uv, flow vector (x, y) in picture uv, kind, blur px)
SHAPES = [
    # the outfall: a curved sheet from the pipe mouth down to the left
    ([(0.661, 0.706), (0.684, 0.703), (0.684, 0.735), (0.676, 0.772), (0.664, 0.789), (0.650, 0.787),
      (0.651, 0.762), (0.657, 0.735)], (-0.28, 1.0), "sheet", 3),
    # its foam pool, spreading left and toward the camera
    ([(0.612, 0.770), (0.645, 0.758), (0.662, 0.770), (0.668, 0.790), (0.655, 0.806), (0.630, 0.806),
      (0.603, 0.798)], (-1.0, 0.45), "foam", 6),
    # the weir curtain: the right channel spilling over the wall into the left one
    ([(0.573, 0.768), (0.583, 0.762), (0.597, 0.808), (0.597, 0.833), (0.585, 0.832), (0.576, 0.800)],
     (-0.12, 1.0), "sheet", 3),
    # foam at its base, carried toward the camera
    ([(0.538, 0.790), (0.575, 0.792), (0.593, 0.812), (0.594, 0.836), (0.556, 0.838), (0.532, 0.822)],
     (-0.15, 1.0), "foam", 6),
    # the rushing right channel just before the weir
    ([(0.590, 0.758), (0.640, 0.748), (0.648, 0.770), (0.612, 0.800), (0.598, 0.800)],
     (-0.65, 0.75), "foam", 6),
    # the left spout: water pouring through the gap in the left wall, down and to the right
    ([(0.3208, 0.7370), (0.3271, 0.7352), (0.3359, 0.7472), (0.3411, 0.7639), (0.3396, 0.7759), (0.3297, 0.7778), (0.3229, 0.7611)],
     (0.25, 1.0), "sheet", 3),
    # its foam, carried out toward the middle of the canal
    ([(0.3250, 0.7648), (0.3438, 0.7602), (0.3646, 0.7639), (0.3969, 0.7676), (0.3969, 0.7935), (0.3646, 0.7954), (0.3385, 0.7898), (0.3260, 0.7833)],
     (1.0, 0.12), "foam", 6),
]


# lit lamps, in plate_1920 pixels: (x, y, radius x, radius y, strength)
LAMPS = [
    (1660, 537, 26, 24, 1.0), (1348, 559, 17, 16, 0.85), (380, 542, 13, 12, 0.45),          # lamp posts
    (636, 559, 8, 8, 0.6), (724, 567, 8, 8, 0.6), (774, 570, 8, 8, 0.6), (826, 574, 8, 8, 0.6),
    (880, 575, 7, 7, 0.5), (1039, 574, 7, 7, 0.5), (1065, 574, 7, 7, 0.5), (1077, 574, 7, 7, 0.5),
    (1091, 575, 7, 7, 0.5), (1116, 572, 8, 8, 0.6),                                           # path lamps
    (1606, 20, 20, 10, 0.7), (1812, 48, 22, 11, 0.7), (1608, 98, 20, 10, 0.7), (1814, 153, 22, 11, 0.7),
    (1608, 177, 20, 10, 0.7), (1609, 257, 20, 10, 0.7), (1814, 260, 22, 11, 0.7),           # corridor lights
    (449, 587, 12, 10, 0.5), (1607, 585, 14, 12, 0.5),                                        # lit rooms
]


def glow_map():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.zeros((H, W), np.float32)
    for cx, cy, rx, ry, s in LAMPS:
        d2 = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
        g += s * (0.65 * np.exp(-d2 * 1.2) + 0.35 * np.exp(-d2 * 0.18))   # a core and a wide skirt
    return Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8))


def main():
    r = Image.new("L", (W, H), 0)
    g = Image.new("L", (W, H), 0)
    b = glow_map()
    for pts, (vx, vy), kind, blur in sorted(SHAPES, key=lambda s: s[2] == "sheet"):   # sheets last: their fall wins
        poly = [(x * W, y * H) for x, y in pts]
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).polygon(poly, fill=255)
        m = m.filter(ImageFilter.GaussianBlur(blur))
        tgt = r if kind == "sheet" else g
        tgt.paste(Image.fromarray(np.maximum(np.asarray(tgt), np.asarray(m))))
        ang = math.atan2(vy, vx)
        grown = Image.new("L", (W, H), 0)
        ImageDraw.Draw(grown).polygon(poly, fill=255)
        grown = grown.filter(ImageFilter.MaxFilter(2 * blur + 9))
        b.paste(int(round((ang / math.pi + 1) / 2 * 255)), mask=grown)
    out = ROOT / "dashboard" / "hero" / "fx.png"
    Image.merge("RGB", (r, g, b)).save(out, optimize=True)
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
