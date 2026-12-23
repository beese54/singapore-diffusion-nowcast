"""
sg_coast.py -- Singapore land and coastline from OpenStreetMap, for matplotlib figures.

Replaces cartopy's Natural Earth land/coastline in the figure scripts
(animate_radar.py, visualise_radar.py, make_social_gif.py). Natural Earth
predates the Tuas port, Jurong Island and Changi East reclamations (lesson L038).

Source: data/static/sg_coastline_osm_wide.geojson, written by
`python scripts/fetch_osm_coastline.py --wide`. Its lines keep OSM's way
direction, where land is on the left. Land polygons are rebuilt by cutting the
frame with the coastlines and keeping the faces that lie to the left of their
nearest coastline. Credit "(c) OpenStreetMap contributors" wherever it is drawn.

    from sg_coast import coast_lines, land_polygons, draw_land, CREDIT
    draw_land(ax, (103.5, 104.1, 1.0, 1.6), land="#e8e0d0", sea="#c8dff5")
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

ROOT = Path(__file__).resolve().parent.parent
WIDE = ROOT / "data" / "static" / "sg_coastline_osm_wide.geojson"
CREDIT = "Coastline (c) OpenStreetMap contributors"


@lru_cache(maxsize=1)
def _lines() -> tuple[LineString, ...]:
    fc = json.loads(WIDE.read_text(encoding="utf-8"))
    if not fc.get("properties", {}).get("directed"):
        raise ValueError(f"{WIDE.name} was not written with --wide (way direction unknown)")
    return tuple(LineString(f["geometry"]["coordinates"]) for f in fc["features"])


def coast_lines(extent) -> list[LineString]:
    """Coastline pieces inside extent = (lon0, lon1, lat0, lat1)."""
    lon0, lon1, lat0, lat1 = extent
    frame = box(lon0, lat0, lon1, lat1)
    out = []
    for ln in _lines():
        g = ln.intersection(frame)
        out += [p for p in getattr(g, "geoms", [g]) if p.geom_type == "LineString" and not p.is_empty]
    return out


def _left_of_nearest(pt: Point, lines) -> bool:
    """True if pt lies to the left of the closest coastline segment (OSM: land)."""
    best = (np.inf, 0.0)
    for ln in lines:
        if ln.distance(pt) > best[0]:
            continue
        c = np.asarray(ln.coords)
        a, b = c[:-1], c[1:]
        ab = b - a
        p = np.array([pt.x, pt.y])
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0, 1)
        q = a + ab * t[:, None]
        d = np.hypot(*(p - q).T)
        k = int(d.argmin())
        if d[k] < best[0]:
            cross = ab[k, 0] * (p[1] - a[k, 1]) - ab[k, 1] * (p[0] - a[k, 0])
            best = (d[k], cross)
    return best[1] > 0


@lru_cache(maxsize=8)
def land_polygons(extent) -> list:
    """Land polygons inside extent = (lon0, lon1, lat0, lat1)."""
    lon0, lon1, lat0, lat1 = extent
    frame = box(lon0, lat0, lon1, lat1)
    lines = coast_lines(extent)
    faces = list(polygonize(unary_union(lines + [frame.exterior])))
    land = [f for f in faces if _left_of_nearest(f.representative_point(), lines)]
    u = unary_union(land)
    return [orient(g, 1.0) for g in getattr(u, "geoms", [u]) if not g.is_empty]


def draw_land(ax, extent, land="#e8e0d0", sea="#c8dff5", edge="#555555", lw=0.6,
              transform=None, zorder=0):
    """Fill sea and land and draw the coastline on a matplotlib (or cartopy) axes."""
    from matplotlib.patches import PathPatch, Polygon as MplPolygon
    from matplotlib.path import Path as MplPath
    kw = {} if transform is None else {"transform": transform}
    lon0, lon1, lat0, lat1 = extent
    if sea is not None:
        ax.add_patch(MplPolygon([(lon0, lat0), (lon1, lat0), (lon1, lat1), (lon0, lat1)],
                                closed=True, facecolor=sea, edgecolor="none", zorder=zorder, **kw))
    if land is not None:
        for poly in land_polygons(tuple(extent)):
            # one compound path: exterior counter-clockwise, holes clockwise
            rings = [np.asarray(poly.exterior.coords)] + [np.asarray(r.coords) for r in poly.interiors]
            verts = np.concatenate(rings)
            codes = np.concatenate([[MplPath.MOVETO] + [MplPath.LINETO] * (len(r) - 2) + [MplPath.CLOSEPOLY]
                                    for r in rings])
            ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=land, edgecolor="none",
                                   zorder=zorder, **kw))
    if edge is not None:
        for ln in coast_lines(tuple(extent)):
            x, y = ln.xy
            ax.plot(x, y, color=edge, lw=lw, zorder=zorder + 2, **kw)
