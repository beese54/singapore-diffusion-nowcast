"""Build the dashboard's opening-screen textures (dashboard/hero/).

Inputs are three images made with Google Gemini (Nano Banana) on 22 Dec 2026,
kept out of git in data/raw/hero_src/ (2688 x 1512 each):
  plate.jpg   the picture: a canal in a Singapore housing estate in a storm
  plate_clean.jpg  the same picture with its baked-in rain taken out (scripts/build_hero_clean.py);
              used by default, so "No rain" is dry and the shader's rain is the only rain
  depth.jpg   inverse depth, white = near, black = sky
  normal.jpg  camera-space surface normals (R = right, G = up, B = toward camera)

Outputs, read by dashboard/hero.js:
  plate_1920.jpg, plate_1280.jpg   the picture for wide screens
  plate_1664.jpg   the picture for phones (full frame, so it lines up with the maps below)
  layers.jpg   960 x 540: R = depth, G = flowing-water mask, B = faces-up mask
               (JPEG without chroma subsampling, so the channels stay apart)
  normal.jpg   640 x 360, for the drifting light (it only shades softly)

The water mask is traced by hand on the 1600 x 900 picture and kept off the
near railing and ledge using the depth map.

    python scripts/build_hero_assets.py [--src data/raw/hero_src] [--out dashboard/hero] [--raw-plate]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

AW, AH = 960, 540
# canal water on the 1600 x 900 picture: (x, y, weight); the main channel, then the two side lanes
WATER = [
    ([(595, 900), (1002, 900), (826, 516), (778, 516)], 1.0),
    ([(380, 900), (600, 900), (779, 516), (752, 516)], 0.45),
    ([(1000, 900), (1215, 900), (850, 516), (826, 516)], 0.45),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/hero_src")
    ap.add_argument("--out", default="dashboard/hero")
    ap.add_argument("--raw-plate", action="store_true", help="use plate.jpg as made, with its baked-in rain")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    name = "plate.jpg" if a.raw_plate else "plate_clean.jpg"
    if not (src / name).exists():
        raise SystemExit(f"{src / name} is missing: run python scripts/build_hero_clean.py first (or pass --raw-plate)")
    plate = Image.open(src / name).convert("RGB")
    # 1664: phones (the 52svh band shows ~48% of the width: ~800 px of it, 1:1 with a 2x backing store)
    for w, q in ((1920, 80), (1280, 80), (1664, 82)):
        plate.resize((w, w * 9 // 16), Image.LANCZOS).save(
            out / f"plate_{w}.jpg", quality=q, optimize=True, progressive=True)

    depth = np.asarray(Image.open(src / "depth.jpg").convert("L").resize((AW, AH), Image.LANCZOS), np.float32) / 255
    nimg = Image.open(src / "normal.jpg").convert("RGB").resize((AW, AH), Image.LANCZOS)
    ny = np.asarray(nimg, np.float32)[..., 1] / 255 * 2 - 1
    up = np.clip((ny - 0.45) / 0.35, 0, 1)

    water = np.zeros((AH, AW), np.float32)
    for pts, wgt in WATER:
        m = Image.new("L", (AW, AH), 0)
        ImageDraw.Draw(m).polygon([(x / 1600 * AW, y / 900 * AH) for x, y in pts], fill=int(255 * wgt))
        water = np.maximum(water, np.asarray(m, np.float32) / 255)
    water *= np.clip((0.86 - depth) / 0.06, 0, 1)
    water = np.asarray(Image.fromarray((water * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255

    aux = np.stack([depth, water, up], -1)
    Image.fromarray((aux * 255).round().astype(np.uint8)).save(out / "layers.jpg", quality=88, subsampling=0, optimize=True)
    nimg.resize((640, 360), Image.LANCZOS).save(out / "normal.jpg", quality=82, subsampling=0, optimize=True)
    for f in sorted(out.iterdir()):
        print(f"{f.name:16s} {f.stat().st_size / 1024:7.0f} KB")


if __name__ == "__main__":
    main()
