"""Build the opening screen's sky map (dashboard/hero/sky.png), read by dashboard/hero.js.

The sky's clouds drift by displacing the picture inside the sky only. To keep building
edges, tree crowns, lamp posts and the drying poles on the towers from being pulled into
the sky, the shader needs to know how far each sky pixel is from anything that is not sky.
This map stores exactly that: the distance to the nearest non-sky pixel, in pixels of the
1920 px picture, 0..160 px as 0..255 (0 everywhere outside the sky). The shader fades the
displacement in from ~18 px to ~120 px away from any edge, so a cloud never moves more
than a small fraction of its distance from the nearest edge.

Sky = the depth map's black (inverse depth < 0.015, the generator's "infinitely far"),
largest connected piece only, minus hand boxes for thin things the depth map missed.

    python scripts/build_hero_sky.py [--src data/raw/hero_src] [--out dashboard/hero]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SW, SH = 960, 540          # the map's size (bilinear sampling of a distance field is exact enough)
MAXD = 160.0               # px of the 1920 picture stored as 255
# Things standing into the sky that the depth map does not see, on the 2688 x 1512 source:
# (x0, y0, x1, y1). Found by reading 100% crops of the mask over the picture.
CUT = [
    (1762, 238, 1806, 292),   # TV antenna on the far right-hand block's roof
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/hero_src")
    ap.add_argument("--out", default="dashboard/hero")
    ap.add_argument("--overlay", default="", help="also save the mask over the picture here (for checking)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    depth = np.asarray(Image.open(src / "depth.jpg").convert("L"), np.float32) / 255
    plate = np.asarray(Image.open(src / "plate_clean.jpg").convert("RGB"), np.float32) / 255
    H, W = depth.shape

    sky = (depth < 0.015).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sky, connectivity=4)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sky = (lab == keep).astype(np.uint8)

    for x0, y0, x1, y1 in CUT:
        sky[y0:y1, x0:x1] = 0

    # distance to the nearest non-sky pixel, in 1920-picture pixels
    dist = cv2.distanceTransform(sky, cv2.DIST_L2, 5) * (1920.0 / W)
    # each texel keeps the smallest distance under its footprint (a min filter first), so
    # bilinear sampling never claims more room than there is next to an edge
    small = cv2.resize(cv2.erode(dist, np.ones((5, 5), np.uint8)), (SW, SH), interpolation=cv2.INTER_LINEAR)
    img = np.clip(small / MAXD * 255, 0, 255).round().astype(np.uint8)
    Image.fromarray(img, "L").save(out / "sky.png", optimize=True)
    print(f"sky.png {SW}x{SH}  sky share {sky.mean():.3f}  "
          f"{(out / 'sky.png').stat().st_size / 1024:.0f} KB")

    if a.overlay:
        w = np.clip((cv2.resize(img, (W, H)).astype(np.float32) / 255 * MAXD - 18) / (120 - 18), 0, 1)
        o = plate * 255
        o[sky == 0] *= 0.55
        o[..., 0] = o[..., 0] * (1 - 0.6 * w) + 255 * 0.6 * w
        Image.fromarray(o.astype(np.uint8)).save(a.overlay)


if __name__ == "__main__":
    main()
