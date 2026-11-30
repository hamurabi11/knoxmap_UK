"""Building placement lab (Mapping LOG 2026-11-10 #5): loads one map's placed outlines, the real outlines and
the street, in map tiles. Read-only on the map; what the tests write goes to Building_types/out/placement_lab.

    python detect.py                  (a) intended outlines on the street / in each other, map-wide
    python measure.py [x0 y0 x1 y1]   blocks.py's placement in a box: street, merges, shape
    python fit.py B|W|C|A [methods]   (b) and (c): the placement methods compared in a test box
    python rows.py detect             dwellings with stepped walls
"""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import sys

import numpy as np
import shapely
from shapely.geometry import shape

MAPPING = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SRC = os.path.join(MAPPING, "Building_types", "src")
sys.path.insert(0, SRC)
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from buildings import blocks as B  # noqa: E402

HERE = os.path.join(MAPPING, "Building_types", "out", "placement_lab")
os.makedirs(HERE, exist_ok=True)


def base_id(p) -> str:
    return re.sub(r"(u\d+|p\d+)+$", "", str(p.get("parent_osm_id") or p.get("osm_id")))


class Map:
    def __init__(self, name="Alton_cut_cost_front", area="alton_core"):
        self.dir = os.path.join(MAPPING, "Knoxmap", "output", name)
        self.area = os.path.join(MAPPING, "Building_types", "data", area)
        d = self.dir
        self.info = json.load(open(os.path.join(d, f"{name}_info.json"), encoding="utf-8"))
        st = pickle.load(open(os.path.join(d, f"{name}_roadgraph_state.pkl"), "rb"))
        self.links, self.proj, self.owner = st[0], st[2], st[3]
        side = np.load(os.path.join(d, f"{name}_roadside.orig.npz"))
        H, W = self.owner.shape
        self.H, self.W = H, W
        # 0 free, 1 carriageway, 2 bays, 3 verge, 4 pavement (as the hand-over drew it, before blocks' trims)
        lay = np.zeros((H, W), np.int8)
        for k, m in reversed(list(enumerate((self.owner != 0, side["parking"], side["verge"], side["pavement"])))):
            lay[m] = k + 1
        self.layer = lay
        self.placed = json.load(open(os.path.join(d, f"{name}_buildings.geojson"), encoding="utf-8"))["features"]
        real = {str(f["properties"]["osm_id"]): shape(f["geometry"])
                for f in json.load(open(os.path.join(self.area, "buildings.geojson"), encoding="utf-8"))["features"]}
        real.update(B.relation_outlines(d, self.info))
        self.real_ll = real
        self.kind = {}
        for ft in self.placed:
            self.kind.setdefault(base_id(ft["properties"]), ft["properties"].get("building"))
        # a row blocks joined (join_rows) is one building whose real outline is all its houses
        self.rows = {}
        for ft in self.placed:
            p = ft["properties"]
            if p.get("row_of"):
                self.rows[base_id(p)] = [str(i) for i in p["row_of"]]

    def px(self, geom):
        """A lon/lat polygon (or multi) as map-tile polygons."""
        out = []
        for part in getattr(geom, "geoms", [geom]):
            out.append(shapely.Polygon([self.proj.to_px(lat, lon) for lon, lat in part.exterior.coords],
                                       [[self.proj.to_px(lat, lon) for lon, lat in r.coords] for r in part.interiors]))
        return out

    def real_px(self, bid):
        ids = self.rows.get(bid, [bid])
        gs = [self.real_ll[i] for i in ids if i in self.real_ll]
        if not gs:
            return None
        return shapely.union_all([B.lonlat_to_px(self.proj, g) for g in gs])

    def intended(self, bid, frame):
        """The real outline turned and moved as blocks placed it (lidar_frame), before squaring and trims."""
        rp = self.real_px(bid)
        if rp is None or not frame:
            return None
        from ground.inspire import frame_to_game
        f = lambda ring: [frame_to_game(x, y, frame) for x, y in ring.coords]
        return shapely.union_all([shapely.Polygon(f(g.exterior), [f(r) for r in g.interiors]).buffer(0)
                                  for g in getattr(rp, "geoms", [rp])])

    def buildings(self, box=None):
        """[(id, base id, props, [map-tile polygons])] of placed pieces, those meeting box (x0, y0, x1, y1)."""
        out = []
        for ft in self.placed:
            polys = self.px(shape(ft["geometry"]))
            if box:
                b = shapely.unary_union(polys).bounds
                if b[2] < box[0] or b[0] > box[2] or b[3] < box[1] or b[1] > box[3]:
                    continue
            p = ft["properties"]
            out.append((str(p.get("osm_id")), base_id(p), p, polys))
        return out


def off_grid(g, lo=8.0) -> float:
    """Share of the outline's wall length running lo..(90-lo) degrees off the game's grid."""
    tot = off = 0.0
    for p in getattr(g, "geoms", [g]):
        cs = list(p.exterior.coords)
        for (x0, y0), (x1, y1) in zip(cs, cs[1:]):
            ln = math.hypot(x1 - x0, y1 - y0)
            a = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 90
            tot += ln
            off += ln if lo <= a <= 90 - lo else 0.0
    return off / tot if tot else 0.0


def squared(g, tol):
    """blocks.squared_walls about the building's own mean angle, turned back: walls within tol of it square."""
    from shapely import affinity
    a = B.wall_angle(g)
    c = g.centroid
    t = affinity.rotate(g, -a, origin=c)
    sq = B.squared_walls(t, tol)
    if sq is t or not sq.is_valid or sq.is_empty:
        return g
    return affinity.rotate(sq, a, origin=c)


def mask_of(polys, x0, y0, w, h):
    return B.tile_mask(list(polys), x0, y0, w, h) > 0
