"""Maps cut from a region's warp (LOG 2026-11-02 #C8, #C9): one grid of cells over the warped
region, each map a block of its cells.

    python cut_maps.py <region warp.json> --region S,W,N,E [--world X,Y] [--osm <download>]
                       [--grid <picture.png>] [--overlap 1] [--cut NAME c0,r0,c1,r1 [--data S,W,N,E]] ...

The warp (checks/settlement_frames.py --box ... --free-edge) turns the region's land; a map's
rectangle is then a block of 300-tile cells of one grid over it - columns from its left, rows
down from its top (as the game's world cells) - so maps cut from one warp share their edges
exactly and their world cells follow from the grid: --world X,Y is the grid's top-left cell,
and a map at columns c0.. rows r0.. goes at X + c0, Y + r0 - both even (a map must start on an
8-tile chunk, and 300 tiles x an odd cell does not).

Without --cut: the grid (its size, the cells with land in them) and with --grid a picture of it,
the cells numbered over the region's roads and buildings (from --osm). With --cut NAME
c0,r0,c1,r1 (columns c0 to c1, rows r0 to r1, the ends not included): Knoxmap/output/<NAME>/
gets <NAME>_warp.json (the region's warp, the grid and the map's cells: what new_map.py --warp
reads, the cells it is built over - --overlap cells past its east and south edges, so every
shared edge has a strip both maps build - and its nominal cells) and <NAME>_shape.geojson (the region's box, cut to the area's data with --data: outside
it the map is plain ground), and the new_map.py command to make the map is printed.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys

import numpy as np
import pyproj
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # src: our packages
import ukpaths  # noqa: E402

sys.path.insert(0, ukpaths.KNOX)
from generator.rendering.warp import Warp  # noqa: E402

CELL = 300                 # tiles a cell, at 1 m a tile (pz_colors.CELL_SIZE)
OVERLAP = 1                # cells a map is built past its east and south edges (--overlap)
EDGE_STEP_M = 20.0         # the region's edge sampled this often, through the warp


def arg(k, default=None):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else default


def floats(s):
    return [float(v) for v in s.split(",")]


class Region:
    def __init__(self, warp_path, box):
        self.warp_d = json.load(open(warp_path, encoding="utf-8"))
        self.w = Warp(self.warp_d)
        self.to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{self.w.epsg}", always_xy=True)
        self.to_ll = pyproj.Transformer.from_crs(f"EPSG:{self.w.epsg}", "EPSG:4326", always_xy=True)
        self.box = box
        # the region's box, its edge every EDGE_STEP_M, through the warp
        s, w_, n, e = box
        ring = self.ll_ring(s, w_, n, e)
        x, y = self.to_utm.transform(ring[:, 1], ring[:, 0])
        wx, wy = self.w.forward(np.asarray(x), np.asarray(y))
        self.land = shapely.Polygon(np.c_[wx, wy])
        x0, y0, x1, y1 = self.land.bounds
        self.ox = math.floor(x0 / CELL) * CELL                  # the grid's top-left, warped metres
        self.oy = math.ceil(y1 / CELL) * CELL
        self.cols = math.ceil((x1 - self.ox) / CELL)
        self.rows = math.ceil((self.oy - y0) / CELL)

    def ll_ring(self, s, w, n, e):
        """(lat, lon) round a box, every EDGE_STEP_M or so."""
        k = max(2, int(max(n - s, e - w) * 111000 / EDGE_STEP_M))
        t = np.linspace(0, 1, k, endpoint=False)
        return np.concatenate([np.c_[np.full(k, s), w + (e - w) * t], np.c_[s + (n - s) * t, np.full(k, e)],
                               np.c_[np.full(k, n), e - (e - w) * t], np.c_[n - (n - s) * t, np.full(k, w)]])

    def cell_box(self, c0, r0, c1, r1):
        return shapely.box(self.ox + c0 * CELL, self.oy - r1 * CELL, self.ox + c1 * CELL, self.oy - r0 * CELL)

    def latlon_bounds(self, c0, r0, c1, r1):
        """(S, W, N, E) of the real ground a block of cells covers (its edge back through the warp)."""
        b = np.array(self.cell_box(c0, r0, c1, r1).exterior.coords)
        b = np.array(shapely.LineString(b).segmentize(EDGE_STEP_M).coords)
        x, y = self.w.inverse(b[:, 0], b[:, 1])
        lon, lat = self.to_ll.transform(x, y)
        return float(np.min(lat)), float(np.min(lon)), float(np.max(lat)), float(np.max(lon))

    def to_warped(self, lat, lon):
        x, y = self.to_utm.transform(np.asarray(lon), np.asarray(lat))
        return self.w.forward(np.asarray(x), np.asarray(y))


def picture(reg, osm_path, out):
    from PIL import Image, ImageDraw
    sys.path.insert(0, ukpaths.KNOX)
    from generator import osm
    sc = 0.1                                                     # pixels a metre
    W, H = int(reg.cols * CELL * sc), int(reg.rows * CELL * sc)
    im = Image.new("RGB", (W, H), (240, 238, 230))
    dr = ImageDraw.Draw(im)

    def px(wx, wy):
        return list(zip(((np.asarray(wx) - reg.ox) * sc).tolist(), ((reg.oy - np.asarray(wy)) * sc).tolist()))

    dr.polygon(px(*np.array(reg.land.exterior.coords).T), fill=(226, 232, 214))
    if osm_path:
        with gzip.open(osm_path, "rt", encoding="utf-8") as fh:
            got = json.load(fh).get("bbox")
        for f in osm.load_cache(osm_path, tuple(got), filters=None) or []:
            if f.kind != "way" or len(f.geometry) < 2:
                continue
            la, lo = np.array(f.geometry).T
            pts = px(*reg.to_warped(la, lo))
            if "building" in f.tags and len(pts) >= 3:
                dr.polygon(pts, fill=(178, 70, 60))
            elif f.tags.get("highway") in ("primary", "secondary", "tertiary", "unclassified", "residential", "trunk"):
                dr.line(pts, fill=(90, 90, 90), width=1)
    for c in range(reg.cols + 1):
        dr.line([(c * CELL * sc, 0), (c * CELL * sc, H)], fill=(120, 150, 200), width=1)
    for r in range(reg.rows + 1):
        dr.line([(0, r * CELL * sc), (W, r * CELL * sc)], fill=(120, 150, 200), width=1)
    for c in range(0, reg.cols, 2):
        for r in range(0, reg.rows, 2):
            dr.text((c * CELL * sc + 2, r * CELL * sc + 1), f"{c},{r}", fill=(40, 60, 120))
    im.save(out)


def main() -> int:
    reg = Region(sys.argv[1], floats(arg("--region")))
    world = [int(v) for v in arg("--world", "0,0").split(",")]
    land = [(c, r) for r in range(reg.rows) for c in range(reg.cols) if reg.cell_box(c, r, c + 1, r + 1).intersects(reg.land)]
    print(f"grid {reg.cols} x {reg.rows} cells (top-left {reg.ox:.0f},{reg.oy:.0f} m warped); "
          f"{len(land)} with the region's land in them; world cells {world[0]},{world[1]} on")
    if arg("--grid"):
        picture(reg, arg("--osm"), arg("--grid"))
        print("wrote", arg("--grid"))
    knox_out = os.path.join(ukpaths.KNOX, "output")
    overlap = int(arg("--overlap", OVERLAP))
    for k, v in enumerate(sys.argv):
        if v != "--cut":
            continue
        name, cells = sys.argv[k + 1], [int(x) for x in sys.argv[k + 2].split(",")]
        data = floats(sys.argv[k + 4]) if k + 3 < len(sys.argv) and sys.argv[k + 3] == "--data" else None
        c0, r0, c1, r1 = cells
        if not (0 <= c0 < c1 <= reg.cols and 0 <= r0 < r1 <= reg.rows):
            sys.exit(f"{name}: cells {cells} are not in the {reg.cols} x {reg.rows} grid")
        if (world[0] + c0) % 2 or (world[1] + r0) % 2:
            # a map's tiles must start on an 8-tile chunk: 300 x an odd cell does not (knoxlots)
            sys.exit(f"{name}: world cell {world[0] + c0},{world[1] + r0} - both must be even: start the cut "
                     f"one cell over, or move --world by one")
        d = os.path.join(knox_out, name)
        os.makedirs(d, exist_ok=True)
        # built one cell past its east and south edges (its origin, so its world cell, unchanged):
        # every shared edge has a strip both neighbours build (compile_region.py keeps one's, by
        # a line down its middle bent round the buildings)
        built = [c0, r0, min(c1 + overlap, reg.cols), min(r1 + overlap, reg.rows)]
        json.dump({**reg.warp_d, "grid_origin": [reg.ox, reg.oy], "cells": built, "nominal": cells,
                   "region": reg.box}, open(os.path.join(d, f"{name}_warp.json"), "w", encoding="utf-8"))
        c1, r1 = built[2], built[3]
        s, w, n, e = reg.box
        shape = shapely.box(w, s, e, n)
        if data:
            shape = shape.intersection(shapely.box(data[1], data[0], data[3], data[2]))
        json.dump({"type": "Polygon", "coordinates": [list(map(list, shape.exterior.coords))]},
                  open(os.path.join(d, f"{name}_shape.geojson"), "w", encoding="utf-8"))
        S, W, N, E = reg.latlon_bounds(c0, r0, c1, r1)
        print(f"{name}: cells {c0},{r0} to {c1},{r1} ({c1 - c0} x {r1 - r0}, nominal {cells}), "
              f"world cell {world[0] + c0},{world[1] + r0}; "
              f"ground {S:.5f},{W:.5f} to {N:.5f},{E:.5f}")
        print(f"  python new_map.py {name} {S:.5f} {W:.5f} {N:.5f} {E:.5f} --warp {os.path.join(d, name + '_warp.json')} "
              f"--shape {os.path.join(d, name + '_shape.geojson')} --widths <area> [--osm-from <download>]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
