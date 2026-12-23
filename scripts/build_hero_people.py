#!/usr/bin/env python3
"""
build_hero_people.py -- masks for the people with umbrellas in the opening screen's picture
(dashboard/hero/people.png), so the shader can treat them as figures and not as ground.

The picture is one still: the walkers cannot walk. What the shader does with these masks:
  R  the umbrella canopies (traced by eye on dashboard/hero/plate_1920.jpg at 6-10x zoom, checked
     against the canopies' own colour: red for the right walker, pink for the left, teal for the
     one holding it over the shoulder)
  G  each whole figure (canopy, head, body, legs): rain landing on the ground is not drawn on them
  B  spare (0)
The water running off the rims is drawn in the shader from the rib tips (umbrellaDrips in hero.js);
it needs no mask.

Layout: an atlas, not a full frame. Each figure's box (pixels of the 1920 x 1080 picture) is drawn
at 2x into its own slot; the shader holds the same boxes and slots (PEOPLE in hero.js). Edges
are blurred by about half a picture pixel so nothing shows a seam. PNG without alpha (browsers
premultiply decoded images).

The figures (1920 picture px):
  A  pink umbrella, left bank, at the front edge of the curved shelter   x 277-315, feet y 700
  B  a person without an umbrella by the shelter (nothing drawn: the rain already falls in front)
  C  teal umbrella held tilted over the shoulder, right bank walkway        x 1508-1537, feet y 719
  D  red umbrella, right bank walkway                                       x 1683-1738, feet y 767

Usage: python scripts/build_hero_people.py   -> dashboard/hero/people.png (320 x 208)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
K = 2                      # atlas pixels per picture pixel
AW, AH = 320, 208          # atlas size

# name: (box x0, y0, x1, y1 in picture px, atlas slot x, canopy polygon, figure polygon)
FIGS = {
    'A': ((272, 638, 320, 704), 0,
          [(276.7, 655.0), (281.7, 649.0), (289.0, 645.0), (297.5, 642.5), (308.0, 644.7), (315.0, 647.5),
           (313.3, 650.5), (305.0, 653.0), (296.7, 654.5), (286.7, 656.0), (278.0, 657.0)],
          [(291.0, 652.0), (302.0, 652.0), (306.0, 661.0), (308.0, 675.0), (306.5, 700.5), (284.5, 700.5),
           (281.5, 676.0), (282.0, 662.0), (287.0, 657.0)]),
    'C': ((1503, 646, 1542, 724), 100,
          [(1512.0, 650.5), (1517.0, 651.0), (1521.0, 657.5), (1528.0, 658.0), (1532.0, 663.0), (1535.5, 667.5),
           (1536.5, 671.5), (1533.0, 672.5), (1527.0, 670.5), (1519.0, 666.0), (1511.5, 664.5), (1510.0, 657.0)],
          [(1513.0, 664.0), (1526.0, 664.0), (1531.0, 672.0), (1531.0, 690.0), (1530.0, 720.0), (1513.0, 720.0),
           (1511.0, 690.0), (1511.0, 670.0)]),
    'D': ((1679, 669, 1742, 772), 180,
          [(1691.0, 675.5), (1712.0, 674.0), (1721.0, 674.5), (1727.0, 676.5), (1730.0, 678.0), (1737.5, 678.0),
           (1738.5, 683.0), (1736.0, 687.5), (1728.0, 688.5), (1712.0, 689.5), (1704.0, 690.5), (1692.0, 690.5),
           (1685.0, 688.5), (1682.5, 686.0), (1683.5, 682.0), (1686.0, 679.0), (1689.0, 676.5)],
          [(1700.0, 689.0), (1716.0, 689.0), (1722.0, 697.0), (1724.0, 722.0), (1722.0, 745.0), (1723.0, 768.0),
           (1697.0, 768.0), (1696.0, 745.0), (1694.0, 712.0), (1697.0, 697.0)]),
}


def poly_mask(box, slot, pts, blur):
    """Fill a polygon (picture px) into a full-atlas float mask, supersampled 4x, then blurred."""
    x0, y0, x1, y1 = box
    S = 4
    w, h = (x1 - x0) * K * S, (y1 - y0) * K * S
    im = Image.new('L', (w, h), 0)
    ImageDraw.Draw(im).polygon([((x - x0) * K * S, (y - y0) * K * S) for x, y in pts], fill=255)
    im = im.resize(((x1 - x0) * K, (y1 - y0) * K), Image.LANCZOS)
    full = Image.new('L', (AW, AH), 0)
    full.paste(im, (slot, 0))
    return np.asarray(full.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32) / 255


def main():
    R = np.zeros((AH, AW), np.float32)
    G = np.zeros((AH, AW), np.float32)
    for name, (box, slot, canopy, figure) in FIGS.items():
        w, h = (box[2] - box[0]) * K, (box[3] - box[1]) * K
        assert slot + w <= AW and h <= AH, name
        R = np.maximum(R, poly_mask(box, slot, canopy, 1.0))
        G = np.maximum(G, np.maximum(poly_mask(box, slot, figure, 1.5), poly_mask(box, slot, canopy, 1.5)))
    rgb = np.stack([R, G, np.zeros_like(R)], -1)
    out = ROOT / 'dashboard' / 'hero' / 'people.png'
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGB').save(out, optimize=True)
    print(out, out.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
