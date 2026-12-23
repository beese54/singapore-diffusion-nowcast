"""Take the rain out of the opening screen's picture, so "No rain" is dry.

The AI picture (data/raw/hero_src/plate.jpg, 2688 x 1512) came with rain baked in: short bright
dashes on the sky and dense, fine, near-vertical streaks over the dark trees on the right bank.
The shader draws its own rain, so the baked rain made the dry mode look like a shower ending.
This writes data/raw/hero_src/plate_clean.jpg, pixel for pixel the same picture minus the streaks
(same size, nothing moved, so the depth and normal maps still line up). build_hero_assets.py reads it.

How (measured on the picture, 2026-12-23):
- The streaks lean 2 degrees from vertical (the angle with the most line energy, sky and trees agree)
  and are 1-2 px wide. Rain only shows on the sky and over foliage and shade; on the facades,
  railings and water none is visible, so those are left alone.
- Sky: a dash is a thin bright ridge (brighter than the horizontal opening of the picture), coherent
  along the streak angle over 15 px and with nothing like it 3 px aside. Each such pixel takes the
  per-channel median of the pixels 3-5 px to either side. The sky has no texture to lose.
- Foliage and shade: the streaks are too dense for the side median (it contains streaks too), so the
  part removed is the bright, vertically coherent fine detail: the picture averaged along the streak
  over 21 px, minus its own horizontal blur (sigma 2 px), positive part only. Leaf texture is not
  coherent over 21 px and dark branches are not bright, so both stay; the removal never exceeds what
  the pixel stands above its horizontal neighbourhood.
- Zones: sky = depth exactly 0 eroded 6 px (the depth map gives the upper left building ~0.04, so a
  looser test eats its edge); foliage = green, or yellow-green where the depth map is rough (leaves)
  and not within 40 px of the sky (balcony racks there); shade = dark areas in a hand-traced band
  under the right-bank trees (the left bank shows no streaks, and its bark is vertically textured).
  Never on the canal water, the near rail and ledge (depth > 0.66) or the far footbridge.
- Protected: thin uprights that show as vertical ridges in the depth map (lamp posts, poles), and
  strong structural edges (shelter columns, trunks), found on a copy with the streaks opened away.

    python scripts/build_hero_clean.py [--src data/raw/hero_src] [--diff out.png]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

ANG = -2.0                      # streak lean, degrees from vertical (+ = leans right going down)
LUM = np.array([0.114, 0.587, 0.299], np.float32)   # BGR luma weights
# canal water on the 1600 x 900 picture, as in build_hero_assets.py
WATER = [[(595, 900), (1002, 900), (826, 516), (778, 516)], [(380, 900), (600, 900), (779, 516), (752, 516)],
         [(1000, 900), (1215, 900), (850, 516), (826, 516)]]
SHADE_BAND = [(1480, 700), (2688, 700), (2688, 1030), (2300, 1000), (1900, 950), (1480, 860)]   # 2688 px
FOOTBRIDGE = [(1150, 780), (1520, 780), (1520, 870), (1150, 870)]                               # 2688 px


def line_kernel(a0, a1, ang):
    """Averaging kernel along a line from a0 to a1 px (0 = centre), ang degrees from vertical."""
    L = max(abs(a0), abs(a1))
    k = np.zeros((2 * L + 1, 2 * L + 1), np.float32)
    a = np.deg2rad(ang)
    for s in np.linspace(a0, a1, 4 * (a1 - a0) + 1):
        k[int(round(L + s * np.cos(a))), int(round(L + s * np.sin(a)))] = 1
    return k / k.sum()


def along(img, a0, a1, ang=ANG):
    return cv2.filter2D(img, -1, line_kernel(a0, a1, ang), borderType=cv2.BORDER_REFLECT)


def clean(im, dep):
    """im: BGR float32 0..255, dep: 0..1 (1 near). Returns the cleaned picture (float32)."""
    H, W = dep.shape
    Y = im @ LUM
    blur = cv2.GaussianBlur(im, (0, 0), 6)
    b, g, r = blur[..., 0], blur[..., 1], blur[..., 2]

    # zones where the baked rain shows
    sky0 = np.clip((0.02 - dep) / 0.015, 0, 1)
    sky = ndi.grey_erosion(sky0, size=(13, 13))
    green = np.clip((g - np.maximum(r, b) - 1) / 6, 0, 1)
    band = np.zeros((H, W), np.uint8)
    cv2.fillPoly(band, [np.array(SHADE_BAND, np.int32)], 1)
    shade = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 12) * np.clip((110 - blur @ LUM) / 30, 0, 1)
    dr = np.abs(dep - ndi.grey_opening(dep, size=(3, 3))) + np.abs(ndi.grey_closing(dep, size=(3, 3)) - dep)
    rough = np.clip((cv2.GaussianBlur(dr, (0, 0), 10) - 0.006) / 0.006, 0, 1)
    yg = np.clip((g - b - 12) / 10, 0, 1) * np.clip((22 - np.abs(r - g)) / 10, 0, 1)
    nearsky = ndi.grey_dilation(sky0, size=(81, 81))
    foliage = np.maximum(np.maximum(green, shade), rough * yg * (1 - nearsky)) * (1 - sky)

    off = np.zeros((H, W), np.uint8)
    for pts in WATER:
        cv2.fillPoly(off, [np.array([(x / 1600 * W, y / 900 * H) for x, y in pts], np.int32)], 1)
    cv2.fillPoly(off, [np.array(FOOTBRIDGE, np.int32)], 1)
    keep = (1 - cv2.GaussianBlur(off.astype(np.float32), (0, 0), 4)) * np.clip((0.66 - dep) / 0.04, 0, 1)

    # protect thin uprights (vertical ridges in the depth map) and strong structural edges
    dt = np.abs(dep - ndi.grey_opening(dep, size=(1, 7))) + np.abs(ndi.grey_closing(dep, size=(1, 7)) - dep)
    pd = np.clip((ndi.grey_dilation(along(dt, -10, 10, 0), size=(9, 5)) - 0.012) / 0.012, 0, 1)
    base = ndi.grey_closing(ndi.grey_opening(Y, size=(1, 5)), size=(1, 5))
    gx = np.abs(cv2.Sobel(cv2.GaussianBlur(base, (0, 0), 1.2), cv2.CV_32F, 1, 0, ksize=3)) / 8
    pe = np.clip((ndi.grey_dilation(gx, size=(3, 7)) - 7) / 6, 0, 1)
    prot = np.maximum(pd, pe)

    # A) sky: isolated dashes -> per-channel median of the pixels 3-5 px to either side
    t = Y - ndi.grey_opening(Y, size=(1, 5))
    tv = along(t, -7, 7)
    det = np.clip((tv - 0.8 * np.maximum(np.roll(tv, 3, 1), np.roll(tv, -3, 1)) - 1.5) / 3.0, 0, 1)
    ms = np.clip(along(det * sky * keep, -3, 3) * 1.6, 0, 1)
    ms = np.maximum(ms, ndi.grey_dilation(ms, size=(1, 3)) * 0.8)
    med = np.median(np.stack([np.roll(im, s, 1) for s in (-5, -4, -3, 3, 4, 5)], 0), 0)
    ws = ms * np.clip((Y - med @ LUM) / 2.0, 0, 1)
    out = im + ws[..., None] * (med - im)

    # B) foliage and shade: remove the bright, vertically coherent fine detail
    Yo = out @ LUM
    A = along(Yo, -10, 10)
    V = np.clip(A - cv2.GaussianBlur(A, (0, 0), sigmaX=2.0, sigmaY=0.01), 0, None) * 1.7
    above = np.clip(Yo - cv2.GaussianBlur(Yo, (0, 0), sigmaX=2.0, sigmaY=0.01), 0, None) + 1.5
    amt = foliage * keep * (1 - prot) * np.minimum(V, above)
    return out - amt[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/hero_src")
    ap.add_argument("--diff", help="also write |clean - original| x 6 here, to check what changed")
    a = ap.parse_args()
    src = Path(a.src)
    im = cv2.imread(str(src / "plate.jpg")).astype(np.float32)
    dep = cv2.imread(str(src / "depth.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    if im.shape[:2] != dep.shape:
        raise SystemExit(f"plate {im.shape[:2]} and depth {dep.shape} differ: they must be pixel-registered")
    out = np.clip(clean(im, dep), 0, 255).round().astype(np.uint8)
    # 4:4:4 and high quality: this is a source, every later step resamples it
    cv2.imwrite(str(src / "plate_clean.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                                   cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    d = np.abs(out.astype(np.float32) - im).max(-1)
    print(f"plate_clean.jpg {out.shape[1]}x{out.shape[0]}: {100 * (d > 1).mean():.1f}% of pixels changed by more "
          f"than 1/255, mean change there {d[d > 1].mean():.1f}, max {d.max():.0f}")
    if a.diff:
        cv2.imwrite(a.diff, np.clip(d * 6, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    main()
