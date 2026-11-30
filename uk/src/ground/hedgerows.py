"""Field hedges where the LiDAR finds them, hedgerow trees, gateways, the hedge foot and the
field furniture (KnoxMap UK countryside; the art: asset_creator/Tile_creator/src/countryside.py).

    python hedgerows.py <knoxmap map dir> <area data dir> [--picture out.png] [--box x,y,w,h]

Run after plots2.py, trees.py and sports.py, before kerbs.py and Build (uk_pipeline.py's
"hedgerows" step). Reads the plots (<map>_plots.npz), the ground as the steps before left it,
the map's OSM download (where Generate put it: plotlib.osm_features) and the point cloud
(<area>/nlp/core.npz; the composite DSM shows a field hedge on a fifth of its length where the
points show it on four fifths: the research's hedge test, 2026-10-29).

1. Boundaries: every OSM farmland, meadow and (big enough) grass field's outline, cut back off
   the street, and OSM barrier=hedge (a field edge within HEDGE_REACH of one is that hedge).
   Each is laid on the lattice as the footpaths are (plots2.smooth_path: vanilla's 16
   directions, tile corners all along), so a run is straight on x and y and angled at 45
   degrees and 2:1 - Build draws those with the angled pieces (knoxbuild/fences.py).
   A step of a line touching the street, a building, water, a drive, a garden path or a plot
   (whose own boundaries plots2 draws) gets nothing: nothing on the street.
2. Height along each line from the point cloud: the tallest vegetation point within CORR_M
   of the step (the LiDAR ridge, snapped to the field edge). A hedge is HEDGE_M or more; a gap
   under FILL_GAP_M is smoothed over; a gap of up to GATEWAY_MAX_M is a gateway only where an
   OSM gate, track or footpath meets it (else it stays a gap); a track or footpath through
   the hedge gets its gateway whatever the LiDAR shows there.
3. Style by run (STYLE_RULES, first that holds): dense evergreen (holly: most of the window's
   points vegetation in a leaf-off survey), roadside and clipped (flailed), sparse (gappy),
   tall, low.
4. Gateways (<map>_field_gateways.json, a list of {x, y, side, edge, field_x, field_y, kind, way}:
   the gate's square and its W or N edge as Build's fences, side the field's side of it, N E S W,
   one record per field it opens onto; gateway_records): a galvanised five-bar (metal_gate) across a track, two squares; on a
   footpath a stile, kissing gate or gate by the OSM barrier nearest, else a stile, and a
   waymarker beside it. On an angled run no gate stands (the picture is the hedge): a gap
   ("gap"). A cattle grid on a track where OSM maps barrier=cattle_grid.
5. Hedgerow trees: LiDAR crowns TREE_M or more on the line, TREE_APART_M apart, on the square
   behind the hedge (west of a west run, north of a north run: the hedge hides the trunk's
   foot), as big as the crown (trees.HEDGEROW_TREES: the species a lookup table).
6. The hedge foot, on the field side of each straight step: grass and cow parsley mostly,
   nettles and bramble by a seeded rule in patches; a ditch (the ditch-water floor overlay,
   rushes) where the DTM dips DITCH_M along the field side.
7. Pasture furniture, sparing and deterministic: a trough by a pasture's gateway, a few round
   bales in a stubble field by its gate, OSM barrier=fence on a field edge with no hedge as
   stock fence (knox_style "stock").

Writes <map>_fences.geojson (source=hedgerows lines with their exact `tiles`; a rerun replaces
its own), <map>_field_gateways.json, <map>_countryside.json (loose tiles Build lays:
knoxbuild/props.py) and the vegetation (<map>_veg_base.bmp, <map>_veg.bmp: the trees; the
bushes Generate drew for OSM's field hedges taken off the lines laid here), each run from the
vegetation as it was before it (<map>_veg_base.prehedge.bmp, taken afresh whenever another
step has written it since).

Fields: their use (pasture or arable) from <map>_field_crops.json when there is one (the
ground layer's crop lookup: {"fields": [{"tiles": [[x, y], ...] outline, "use": "pasture" |
"arable" | ...}]}), else OSM's landuse (meadow, grass: pasture; farmland: arable).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # src: our packages
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from area.roofs import mosaic  # noqa: E402
from buildings import blocks as B  # noqa: E402
from generator import pz_colors as C  # noqa: E402
from ground import plotlib as P  # noqa: E402
from ground.trees import HEDGEROW_TREES, SPECIES, UK_STEM, hedgerow_colour, tree_colour, uk_size_ok  # noqa: E402

SOURCE = "hedgerows"
FIELD_LANDUSE = {"farmland": "arable", "meadow": "pasture", "grass": "pasture"}
GRASS_MIN_TILES = 2500     # landuse=grass smaller than this is a verge or a green, not a field
STREET_CLEAR = 1.0         # tiles: a field's outline cut back this far off the street
PLOT_DEPTH = 2             # tiles: a step this far inside plot land is a garden's (the lattice strays 1.5)
HEDGE_REACH = 3.0          # tiles: a field edge this near an OSM hedge is that hedge
CORR_M = 2.5               # m either side of the line the LiDAR ridge is looked for
HEDGE_M = 1.0              # vegetation this high on the line is hedge
TALL_M = 2.0               # a hedge over this is the tall field hedge (2.6 m drawn)
FLAILED_MAX_M = 2.2        # ...a roadside hedge no taller than this is flailed
ROADSIDE = 4               # tiles: a run this near the road is roadside
GAPPY_COVER = 0.75         # a run with hedge on less than this share (before smoothing) is gappy
HOLLY_SHARE = 0.80         # vegetation share of the points round a run (leaf-off: an evergreen stops them)
HOLLY_MIN_M = 1.5
FILL_GAP_M = 12.0          # a gap under this is smoothed over
# One look along a boundary (user, 2026-11-03: hedges patchy, a variety along one stretch): a step
# is hedge where the LiDAR finds hedge on MAJORITY or more of the boundary within HALF_WINDOW_M
# either side of it; a run of hedge shorter than MIN_RUN_M left is none; one style a line.
HALF_WINDOW_M = 20.0
MAJORITY = 0.5
MIN_RUN_M = 8.0
# A field's boundary and a garden's (plots2) along the same edge, GARDEN_NEAR squares apart or
# nearer: one of them - the field's hedge where the LiDAR finds one there (the garden's fence on
# that stretch goes), else the garden's (user, 2026-11-03: mixed pieces several squares deep).
GARDEN_NEAR = 2
# Lane hedges (user 2026-11-03, "country lanes to feel English"; Geograph photos of the lanes round
# Odiham: the hedge or bank a metre or two off the tarmac, no wide verge): along both sides of each
# country lane (LANE_HEDGE_CLASSES, mostly out of town: the road graph's town mask), LANE_VERGE squares
# off its carriageway, a line of its own - hedge where the LiDAR finds one along that side of the
# real lane (looking LANE_LOOK squares toward the road too: the game's carriageway is wider than
# the lane's). They go first: a field's edge running beside one, a few squares behind, gives way.
LANE_HEDGE_CLASSES = ("a_road", "b_road", "local", "minor")
LANE_VERGE = 1.5
LANE_LOOK = 2.0
LANE_RURAL = 0.5            # of a lane's line out of the town mask, at least
# Roads along fields (user, 2026-11-29: "the hedgerows against the road unless there is a pavement,
# with trees added too to give depth"): where a road's side has a field (OSM's or the ground layer's)
# within FIELD_REACH squares and no pavement, the lane's line is hedge whatever the LiDAR finds, in
# town or out; every FIELD_GATE_EVERY steps of it one field gate; and besides the LiDAR's trees one
# about every ROAD_TREE_EVERY steps on the square behind the hedge, and on grass a second row 2 to
# ROAD_TREE_DEPTH squares into the field, with bushes between (ROAD_BUSH of the steps).
FIELD_REACH = 10
PAVEMENT_NEAR = 4
FIELD_GATE_EVERY = 60
ROAD_TREE_EVERY = 7
ROAD_TREE_DEPTH = 5
ROAD_BUSH = 0.3
ROAD_TREES = (("oak", 0.4), ("ash", 0.25), ("hawthorn", 0.2), ("maple", 0.15))
STOCK_GARDEN_NEAR = 3      # squares: a stocked ring this near a garden's fence leaves it to the fence
GATEWAY_MAX_M = 6.0        # a gap up to this is a gateway where a way meets it
WAY_REACH = 4.0            # tiles: a gate node or a way's crossing this near a gap is its way through
TRACK_RUN_MAX = 8          # steps of a line on a track or its blended edge in a row: more is a hedge along the track (none), fewer a crossing (a gate)
TRACK_GATE = 2             # squares a track's field gate spans (a galvanised five-bar)
TRACK_GATE_REACH = 4       # steps either side of a track crossing the hedge must be found within for a gate
OPEN_SHARE = 0.3           # of track gates, standing open (seeded by the square)
DOUBLE_TILES = 6.0         # tiles: a line's step this near a longer line's (or its own, further along), running the same
                           # way with no road, track or path between them, is that boundary again (two fields' outlines
                           # a strip apart; a green lane's two hedges have its track between and both stay)
LANE_SHARE = 0.4           # of the ground between two such steps a road, track or path takes for a lane (both hedges stay)
STOCK_YARD = 12            # squares round a building no stocked ring takes in (Build lays its front path and drive there)
STOCK_STREET_CLEAR = 2     # squares a stocked field's ring keeps off the street (it moves a square after this step)
STOCK_VERGE = 7            # squares from the street: a piece of a stocked field no deeper is its verge, not its grass
STOCK_GAP = 3              # steps of a hedge's gap closed when parting the verge from the field
STOCK_MIN_SQUARES = 40     # a stocked field's piece of grass smaller than this (a sliver between lanes) is not fenced
DOUBLE_BESIDE = 0.9        # tiles to the side a line's own step must be to count as it coming back beside itself
TREE_M = 5.0               # a hedgerow tree: a crown this high...
TREE_APART_M = 8.0         # ...at least this far from the next
TREE_REACH = 3.0           # tiles: ...its top this near the hedge line
TREE_NEAR_OTHER = 4        # tiles: none where trees.py put a tree this near
CROWN_SHARE = 0.6          # canopy this share of the top's height or more round it is its crown
TREE_XL_CROWN = 3.0        # m crown radius for the bigger sprite (5 tiles across; else 3)
DITCH_M = 0.15             # m the field side dips below the line and the field beyond
DITCH_RUN = 4              # steps in a row, at least
DITCH_IN = 4.0             # m into the field the far ground is read
BUSH_CLEAR = 2             # tiles: Generate's hedge bushes this near a line laid here go
FLORA_NONE = 0.15          # share of foot squares left bare
FLORA_MIX = [("parsley", 0.35), ("grass", 0.40), ("nettles", 0.15), ("bramble", 0.10)]
FLORA_KINDS = ["grass", "nettles", "parsley", "bramble", "ditch", "rushes"]   # countryside.FLORA_KINDS
FLORA_SHEET = "countryside_flora_uk_01"
FURN_SHEET = "countryside_furniture_uk_01"
FURN = {"bale_straw_x": 16, "bale_straw_y": 17, "bale_black_x": 18, "bale_black_y": 19, "cattle_grid_x": 20,
        "cattle_grid_y": 21, "waymarker_yellow": 24, "waymarker_blue": 25}
TROUGH = {"x": "location_farm_accesories_01_14", "y": "location_farm_accesories_01_15"}   # vanilla's small timber trough
TROUGH_SHARE = 0.5         # of pasture gateways
BALE_SHARE = 0.4           # of arable fields with a gateway
STOCK_NO_HEDGE = 0.4       # an OSM fence on a field edge with hedge on less than this share is stock fence
FENCE_ON_EDGE = 3.0        # tiles
# Style rules, the first that holds (run stats: h median, cover, share, roadside).
STYLE_RULES = [
    ("holly", lambda r: r["share"] >= HOLLY_SHARE and r["h"] >= HOLLY_MIN_M),
    ("flailed", lambda r: r["roadside"] and r["h"] <= FLAILED_MAX_M),
    ("gappy", lambda r: r["cover"] < GAPPY_COVER),
    ("field_tall", lambda r: r["h"] > TALL_M),
    ("field_low", lambda r: True),
]
STRAIGHT = {(1, 0), (-1, 0), (0, 1), (0, -1)}
ROAD = (C.MEDIUM_ASPHALT, C.DARK_ASPHALT, C.DARKEST_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE, C.PALE_CONCRETE,
        C.PAVING, C.LIGHT_ASPHALT, C.PAVING_STONE)


def uk_size_ok_(species) -> bool:
    """A species we draw at the jumbo size (else vanilla's look-alike, normal size)."""
    return species in UK_STEM.values() and uk_size_ok(species, "JUMBO")


def h01(*key) -> float:
    """A number in [0, 1) fixed by the key: the same every run."""
    return int(hashlib.md5(repr(key).encode()).hexdigest()[:8], 16) / 2 ** 32


def colour_mask(img, cols):
    m = np.zeros(img.shape[:2], bool)
    for c in cols:
        m |= np.all(img == c, axis=2)
    return m


class Real:
    """Game tiles <-> British National Grid metres: an affine fit to the map's projection
    (under a centimetre off over a town)."""

    def __init__(self, proj, W, H):
        gx, gy = np.meshgrid(np.linspace(0, W, 6), np.linspace(0, H, 6))
        gx, gy = gx.ravel(), gy.ravel()
        en = np.array([B.TO_BNG(*reversed(proj.to_latlon(x, y))) for x, y in zip(gx, gy)])
        A = np.c_[gx, gy, np.ones_like(gx)]
        self.fwd = np.linalg.lstsq(A, en, rcond=None)[0]            # [x y 1] @ fwd -> (E, N)
        M = np.r_[self.fwd.T, [[0, 0, 1]]]
        self.inv = np.linalg.inv(M)

    def to_bng(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return x * self.fwd[0, 0] + y * self.fwd[1, 0] + self.fwd[2, 0], x * self.fwd[0, 1] + y * self.fwd[1, 1] + self.fwd[2, 1]

    def to_game(self, e, n):
        e, n = np.asarray(e, float), np.asarray(n, float)
        return (self.inv[0, 0] * e + self.inv[0, 1] * n + self.inv[0, 2],
                self.inv[1, 0] * e + self.inv[1, 1] * n + self.inv[1, 2])


class Lidar:
    """The point cloud on a 1 m grid over the map: the tallest vegetation (classes 3-5) above
    the ground, its ridge within CORR_M, the share of points that are vegetation, the DTM."""

    def __init__(self, area, box_):
        e0, n0, e1, n1 = self.box = box_
        self.dtm = mosaic("dtm", box_, os.path.join(area, "lidar"))
        h, w = self.dtm.shape
        d = np.load(os.path.join(area, "nlp", "core.npz"))
        x, y, z, cls = d["x"], d["y"], d["z"], d["cls"]
        m = (x >= e0) & (x < e1) & (y >= n0) & (y < n1)
        x, y, z, cls = x[m], y[m], z[m], cls[m]
        r = np.clip((n1 - y).astype(int), 0, h - 1)
        c = np.clip((x - e0).astype(int), 0, w - 1)
        v = (cls >= 3) & (cls <= 5)
        chm = np.zeros((h, w), np.float32)
        np.maximum.at(chm, (r[v], c[v]), (z[v] - np.nan_to_num(self.dtm[r[v], c[v]], nan=1e9)).astype(np.float32))
        self.chm = ndimage.grey_closing(chm.clip(0, 40), size=2)       # 1 m holes at ~2 points a m2
        k = int(2 * CORR_M + 1)
        yy, xx = np.mgrid[-(k // 2):k // 2 + 1, -(k // 2):k // 2 + 1]
        self.ridge = ndimage.maximum_filter(self.chm, footprint=(xx * xx + yy * yy) <= CORR_M ** 2 + 0.25)
        allc = np.zeros((h, w), np.float32)
        vegc = np.zeros((h, w), np.float32)
        np.add.at(allc, (r, c), 1)
        np.add.at(vegc, (r[v], c[v]), 1)
        self.pts = ndimage.uniform_filter(allc, k)
        self.vshare = ndimage.uniform_filter(vegc, k) / np.maximum(self.pts, 1e-6)
        self.smooth = ndimage.gaussian_filter(self.chm, 1.0)

    def rc(self, e, n):
        e0, _n0, _e1, n1 = self.box
        h, w = self.chm.shape
        r, c = (n1 - np.asarray(n)).astype(int), (np.asarray(e) - e0).astype(int)
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        return np.clip(r, 0, h - 1), np.clip(c, 0, w - 1), ok

    def at(self, grid, e, n, default=0.0):
        r, c, ok = self.rc(e, n)
        return np.where(ok, np.nan_to_num(grid[r, c], nan=default), default)


# --- the lines ------------------------------------------------------------------------------------

def unit_steps(pts):
    """A lattice polyline (tile corners) as steps: (a, b), each one along the grid, at 45
    degrees or 2:1 between corners; a leg off those directions as a grid staircase."""
    from knoxbuild.fences_uk import _grid_path
    out = []
    for p, q in zip(pts, pts[1:]):
        p, q = (int(round(p[0])), int(round(p[1]))), (int(round(q[0])), int(round(q[1])))
        d = (q[0] - p[0], q[1] - p[1])
        if d == (0, 0):
            continue
        g = math.gcd(abs(d[0]), abs(d[1]))
        s = (d[0] // g, d[1] // g)
        if sorted((abs(s[0]), abs(s[1]))) in ([0, 1], [1, 1], [1, 2]):
            for k in range(g):
                out.append(((p[0] + s[0] * k, p[1] + s[1] * k), (p[0] + s[0] * (k + 1), p[1] + s[1] * (k + 1))))
        else:
            walk = _grid_path([p, q])
            out += [(a, b) for a, b in zip(walk, walk[1:]) if a != b]
    return out


def step_edges(a, b):
    """The tile edges a step stands for: [((x, y), side)] (its staircase on an angle)."""
    from knoxbuild.fences_uk import _grid_path
    walk = [a, b] if (b[0] - a[0], b[1] - a[1]) in STRAIGHT else _grid_path([a, b])
    out = []
    for u, w in zip(walk, walk[1:]):
        if u[1] == w[1]:
            out.append(((min(u[0], w[0]), u[1]), "N"))
        else:
            out.append(((u[0], min(u[1], w[1])), "W"))
    return out


def edge_squares(sq, side):
    """The two squares either side of an edge."""
    x, y = sq
    return ((x, y), (x, y - 1)) if side == "N" else ((x, y), (x - 1, y))


def merge_collinear(pts):
    out = [pts[0]]
    for q in pts[1:]:
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            if (b[0] - a[0]) * (q[1] - b[1]) == (b[1] - a[1]) * (q[0] - b[0]) and \
                    (b[0] - a[0]) * (q[0] - b[0]) + (b[1] - a[1]) * (q[1] - b[1]) > 0:
                out[-1] = q
                continue
        out.append(q)
    return out


LANE_TREE_REACH = 6        # squares off a lane's carriageway a tree is in its verge (the game's lane is wider)
LANE_TREE_SNAP = 5         # squares a verge tree moves, at most, to its lane's hedge line


def lane_trees(veg, all_steps, lines, carriage, blocked) -> int:
    """A tree in a country lane's verge (within LANE_TREE_REACH of the carriageway, nearer it than
    the lane's hedge) moved onto that hedge's line, on its field side (the photos of the lanes round
    Odiham: the trees stand in the hedge and lean over the lane; ours stood in a row down a verge
    wider than the real one). Where the lane has no hedge it stays. Returns the trees moved."""
    H, W = carriage.shape
    road_d = ndimage.distance_transform_edt(~carriage)
    spots = set()
    for a, b_, state, _st, li_, _k in all_steps:
        if state != "hedge" or lines[li_][2] is None:
            continue
        for sq, side in step_edges(a, b_):
            pair = [(x, y) for x, y in edge_squares(sq, side) if 0 <= x < W and 0 <= y < H]
            if len(pair) == 2:
                spots.add(max(pair, key=lambda p: road_d[p[1], p[0]]))   # the field side
    if not spots:
        return 0
    tree = (veg[..., 0] >= 64) & (veg[..., 2] == 0) & (veg[..., 0] != 12)
    spots = [p for p in spots if not tree[p[1], p[0]] and not blocked[p[1], p[0]]]
    if not spots:
        return 0
    pts = np.array(spots, float)
    kd = cKDTree(pts)
    hedge_d = np.array([road_d[y, x] for x, y in spots])
    taken = set()
    moved = 0
    ys, xs = np.nonzero(tree & (road_d <= LANE_TREE_REACH) & ~carriage)
    for x, y in zip(xs.tolist(), ys.tolist()):
        for dist, j in zip(*kd.query((x, y), k=6, distance_upper_bound=LANE_TREE_SNAP)):
            if not np.isfinite(dist) or j in taken or hedge_d[j] <= road_d[y, x]:
                continue                                        # not nearer the road than the hedge: it stays
            tx, ty = spots[j]
            veg[ty, tx] = veg[y, x]
            veg[y, x] = C.VEG_NOTHING
            taken.add(j)
            moved += 1
            break
    return moved


def lane_lines(map_dir, name, W, H, smooth_path) -> list:
    """[(lattice points, False, (the lane's routed line, hedged only along fields))]: a line LANE_VERGE squares off each side
    of every country lane's carriageway (the road graph's links and their routed paths, its town
    mask: <map>_roadgraph_state.pkl)."""
    import pickle
    sp = os.path.join(map_dir, f"{name}_roadgraph_state.pkl")
    if not os.path.exists(sp):
        return []
    links, paths, _p, _owner, _half, town, _chosen = pickle.load(open(sp, "rb"))
    out = []
    for i, l in enumerate(links):
        if l.cls not in LANE_HEDGE_CLASSES or i not in paths or len(paths[i]) < 2:
            continue
        pts = [(float(x), float(y)) for x, y in paths[i]]
        inside = [(int(x), int(y)) for x, y in pts if 0 <= int(x) < W and 0 <= int(y) < H]
        if not inside:
            continue
        # a road mostly in town, or a main road: only its sides along fields (main's field_side)
        fields_only = l.cls == "a_road" or sum(not town[y, x] for x, y in inside) < LANE_RURAL * len(inside)
        road = LineString(pts)
        if road.length < 12:
            continue
        for side in (1, -1):
            off = road.offset_curve(side * (float(l.width) / 2 + LANE_VERGE), join_style="mitre", mitre_limit=2.0)
            for g in getattr(off, "geoms", [off]):
                if g.is_empty or g.length < 8:
                    continue
                lp = smooth_path(list(g.coords))
                if len(lp) >= 2:
                    out.append((lp, False, (road, fields_only)))
    return out


def majority(lidar_hedge, bad, length):
    """Hedge or not along a line's steps by the boundary round each (HALF_WINDOW_M either side,
    the blocked steps left out): hedge where the LiDAR finds it on MAJORITY or more of it; gaps
    under FILL_GAP_M between hedge filled, runs under MIN_RUN_M dropped."""
    ok = ~bad
    pos = np.cumsum(length) - length / 2
    cl = np.concatenate([[0.0], np.cumsum(np.where(ok & lidar_hedge, length, 0.0))])
    ct = np.concatenate([[0.0], np.cumsum(np.where(ok, length, 0.0))])
    lo = np.searchsorted(pos, pos - HALF_WINDOW_M, "left")
    hi = np.searchsorted(pos, pos + HALF_WINDOW_M, "right")
    hedge = ((cl[hi] - cl[lo]) >= MAJORITY * np.maximum(ct[hi] - ct[lo], 1e-9)) & ok
    n = len(hedge)
    for i0, i1 in runs_of(~hedge & ok):
        if 0 < i0 and i1 < n and hedge[i0 - 1] and hedge[i1] and length[i0:i1].sum() < FILL_GAP_M:
            hedge[i0:i1] = True
    for i0, i1 in runs_of(hedge):
        if length[i0:i1].sum() < MIN_RUN_M:
            hedge[i0:i1] = False
    return hedge


def field_beside(is_field, paved_near, mid, out_v):
    """Per step: a field within FIELD_REACH squares on its outer side, and no pavement near it."""
    H, W = is_field.shape
    hit = np.zeros(len(mid), bool)
    for t in range(1, FIELD_REACH + 1):
        x = np.clip((mid[:, 0] + out_v[:, 0] * t).astype(int), 0, W - 1)
        y = np.clip((mid[:, 1] + out_v[:, 1] * t).astype(int), 0, H - 1)
        hit |= is_field[y, x]
    x, y = np.clip(mid[:, 0].astype(int), 0, W - 1), np.clip(mid[:, 1].astype(int), 0, H - 1)
    return hit & ~paved_near[y, x]


def road_gate_fits(steps_ok, hedge, track, lo) -> bool:
    """A field gate's two steps at lo, the hedge running straight on past it both sides."""
    ks = range(lo - 1, lo + TRACK_GATE + 1)
    if ks[0] < 0 or ks[-1] >= len(steps_ok) or any(not hedge[k] or track[k] for k in ks):
        return False
    dirs = {(steps_ok[k][1][0] - steps_ok[k][0][0], steps_ok[k][1][1] - steps_ok[k][0][1]) for k in ks}
    return len(dirs) == 1 and next(iter(dirs)) in STRAIGHT


def road_trees(hedge_steps, road_side, no_tree, crop) -> dict:
    """{square: species or "bush"} for the hedges along roads (ROAD_TREE_EVERY): a tree on the
    square behind the hedge, on grass a second one further in, bushes between. `no_tree`: squares
    nothing may grow on; `crop`: arable squares (only the hedge's own trees there)."""
    H, W = no_tree.shape
    out: dict = {}

    def free(x, y, deep):
        return 0 <= x < W and 0 <= y < H and not no_tree[y, x] and (x, y) not in out and not (deep and crop[y, x])

    def species(x, y):
        r, acc = h01("road tree", x, y), 0.0
        for sp, share in ROAD_TREES:
            acc += share
            if r < acc:
                return sp
        return ROAD_TREES[-1][0]
    for a, b_, state, _st, li, k in hedge_steps:
        v = road_side.get((li, k))
        if v is None or state != "hedge":
            continue
        cells = [p for e_ in step_edges(a, b_) for p in edge_squares(*e_)]
        mx, my = (a[0] + b_[0]) / 2, (a[1] + b_[1]) / 2
        near = max(cells, key=lambda p: (p[0] + 0.5 - mx) * v[0] + (p[1] + 0.5 - my) * v[1])
        slot = k // ROAD_TREE_EVERY
        pick = int(h01("slot", li, slot) * ROAD_TREE_EVERY)
        if k % ROAD_TREE_EVERY == pick and free(*near, False):
            out[near] = species(*near)
        depth = 2 + int(h01("depth", li, slot) * (ROAD_TREE_DEPTH - 1))
        deep = (int(mx + v[0] * (depth + 0.5)), int(my + v[1] * (depth + 0.5)))
        if k % ROAD_TREE_EVERY == (pick + ROAD_TREE_EVERY // 2) % ROAD_TREE_EVERY and free(*deep, True):
            out[deep] = species(*deep)
        elif h01("bush", li, k) < ROAD_BUSH:
            at = (int(mx + v[0] * 1.8), int(my + v[1] * 1.8))
            if free(*at, True):
                out[at] = "bush"
    return out


def runs_of(mask):
    """(start, end) index ranges where mask is true."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def behind(a, b):
    """The square behind a step (from the viewer, who looks from the south-east): west of a
    west run, north of a north run; on an angle the side away from the viewer."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    n = (dy, -dx)
    if n[0] + n[1] > 0 or (n[0] + n[1] == 0 and n[0] > 0):
        n = (-n[0], -n[1])
    L = math.hypot(*n)
    return int(math.floor(mx + n[0] / L * 0.6)), int(math.floor(my + n[1] / L * 0.6))


def osm_layers(map_dir, info, proj, W, H):
    """Fields (shape in tiles, use, OSM landuse), hedges, tracks, footpaths (each with whether
    it is a bridleway), barrier points and field fences, where Generate put them."""
    from generator.renderer import _is_polygon
    fields, hedges, tracks, paths, points = [], [], [], [], []
    for f in P.osm_features(map_dir, info, proj):
        t = f.tags or {}
        if f.kind == "node":
            if t.get("barrier") in ("gate", "stile", "kissing_gate", "cattle_grid", "swing_gate"):
                la, lo = f.geometry[0]
                points.append((t["barrier"], proj.to_px(la, lo)))
            continue
        lu = t.get("landuse")
        if lu in FIELD_LANDUSE:
            rings = [f.geometry] if f.kind == "way" and _is_polygon(f) else \
                [ring for role, ring in (getattr(f, "role_geoms", None) or []) if role in ("outer", "")] if f.kind == "relation" else []
            for ring in rings:
                if len(ring) < 4:
                    continue
                poly = Polygon([proj.to_px(la, lo) for la, lo in ring])
                poly = poly if poly.is_valid else poly.buffer(0)
                if lu == "grass" and poly.area < GRASS_MIN_TILES:
                    continue
                if not poly.is_empty:
                    fields.append((poly, FIELD_LANDUSE[lu], lu))
            continue
        if f.kind != "way" or len(f.geometry) < 2:
            continue
        line = LineString([proj.to_px(la, lo) for la, lo in f.geometry])
        if t.get("barrier") == "hedge":
            hedges.append(line)
        hw = t.get("highway")
        if hw == "track":
            tracks.append(line)
        elif hw in ("footway", "path", "bridleway") and t.get("footway") not in P.NOT_GARDEN_PATH:
            paths.append((line, hw == "bridleway" or t.get("designation") == "public_bridleway"))
    return fields, hedges, tracks, paths, points


def field_uses(map_dir, name, fields):
    """Each field's use: the crop lookup's (<map>_field_crops.json) where it covers the field,
    else OSM's."""
    path = os.path.join(map_dir, f"{name}_field_crops.json")
    if not os.path.exists(path):
        return [use for _p, use, _lu in fields]
    crops = []
    for fd in json.load(open(path, encoding="utf-8")).get("fields", []):
        try:
            crops.append((Polygon(fd["tiles"]), fd.get("use")))
        except (KeyError, ValueError, TypeError):
            continue
    out = []
    for poly, use, _lu in fields:
        best = max(((c.intersection(poly).area, u) for c, u in crops if c.intersects(poly)), default=(0, None))
        u = best[1] if best[0] > 0.5 * poly.area and best[1] else use
        out.append("pasture" if u in ("pasture", "grass", "grassland", "meadow") else "arable" if u else use)
    return out


def country_inputs(map_dir, ground):
    """The ground layer's own painting of the map (streets/country_ground.paint_map, as the
    surfaces step paints it after Build): the squares its farm tracks, tramlines and headlands
    take, and its field labels with the arable ones; None where that step is not there."""
    try:
        from streets import country_ground as CG
    except ImportError:
        return None
    H, W = ground.shape[:2]
    inp = CG.map_inputs(map_dir, ground)
    painted, _tally = CG.paint_map(map_dir, ground)
    track = colour_mask(painted[:H, :W], set(C.TWIN_COLOURS.values()) | set(C.TRACK2_COLOURS.values())
                        | set(getattr(C, "CORNER_COLOURS", {}).values()))
    if inp["tracks"]:
        track |= CG.draw_tracks((H, W), inp["tracks"])[1] & ~colour_mask(ground, ROAD[:5])
    return {"track": track, "label": inp["label"], "arable": set(inp["arable"]), "crops": inp.get("crops", {})}


# --- the step ---------------------------------------------------------------------------------------

def main() -> int:
    map_dir, area = sys.argv[1], sys.argv[2]
    picture = sys.argv[sys.argv.index("--picture") + 1] if "--picture" in sys.argv else None
    view = [int(v) for v in sys.argv[sys.argv.index("--box") + 1].split(",")] if "--box" in sys.argv else None
    name = os.path.basename(os.path.normpath(map_dir))
    info = json.load(open(os.path.join(map_dir, f"{name}_info.json"), encoding="utf-8"))
    b = info["bbox"]
    proj = B.Projector.build(b["south"], b["west"], b["north"], b["east"], info["meters_per_tile"],
                             info.get("rotation") or 0.0, warp=info.get("warp"))
    W, H = proj.width, proj.height
    from knoxbuild.assets_uk import off as uk_off
    if uk_off(map_dir):
        print("UK assets off: no field hedges (their pieces are the UK pack's)")
        return 0
    pl = np.load(os.path.join(map_dir, f"{name}_plots.npz"))
    plot, building, street = pl["plot"][:H, :W], pl["building"][:H, :W], pl["street"][:H, :W]
    drive = pl["drive"][:H, :W] if "drive" in pl.files else np.zeros((H, W), bool)
    gpath = pl["path"][:H, :W] if "path" in pl.files else np.zeros((H, W), bool)
    ground = np.array(Image.open(os.path.join(map_dir, f"{name}_ground_base.bmp")).convert("RGB"))[:H, :W]
    verge = np.zeros((H, W), bool)
    rs_path = os.path.join(map_dir, f"{name}_roadside.npz")
    if os.path.exists(rs_path):
        with np.load(rs_path) as rs:
            for k in ("verge", "pavement"):
                if k in rs.files:
                    verge[:rs[k].shape[0], :rs[k].shape[1]] |= rs[k][:H, :W]
    road = colour_mask(ground, ROAD) | street | verge
    water = colour_mask(ground, (C.WATER,))
    blocked = road | building | water | drive | gpath | (plot > 0)
    plot_core = ndimage.binary_erosion(plot > 0, iterations=PLOT_DEPTH)
    blocked_d = ndimage.binary_dilation(building | water)
    road_near = ndimage.distance_transform_edt(~(colour_mask(ground, ROAD[:5]) | street)) <= ROADSIDE

    fields, hedges, tracks, paths, points = osm_layers(map_dir, info, proj, W, H)
    uses = field_uses(map_dir, name, fields)
    field_id = np.zeros((H, W), np.int32)
    for k, (poly, _u, _lu) in enumerate(fields, 1):
        rr, cc = P.raster(poly, W, H)
        field_id[rr, cc] = k
    wkb = os.path.join(map_dir, f"{name}_street.wkb")
    street_shape = shapely.from_wkb(open(wkb, "rb").read()) if os.path.exists(wkb) else Polygon()

    # --- 1: boundaries --------------------------------------------------------------------------
    off_street = street_shape.buffer(STREET_CLEAR) if not street_shape.is_empty else None
    edges_ = []
    for poly, _u, _lu in fields:
        p_ = poly.difference(off_street) if off_street is not None else poly
        for g in getattr(p_, "geoms", [p_]):
            if g.geom_type == "Polygon" and g.area > 50:
                edges_.append(g.exterior)
                edges_ += list(g.interiors)
    field_lines = unary_union([LineString(r.coords) for r in edges_]) if edges_ else MultiLineString()
    hedge_lines = unary_union(hedges) if hedges else MultiLineString()
    near_fields = unary_union([p_ for p_, _u, _lu in fields]).buffer(HEDGE_REACH) if fields else Polygon()
    if not hedge_lines.is_empty:
        hedge_lines = hedge_lines.intersection(near_fields)          # field hedges only (plots2 has the gardens')
        field_lines = field_lines.difference(hedge_lines.buffer(HEDGE_REACH))
    on_map = shapely.box(1, 1, W - 1, H - 1)
    field_lines, hedge_lines = field_lines.intersection(on_map), hedge_lines.intersection(on_map)
    from ground.plots2 import smooth_path
    lines = []                                                     # (lattice points, osm hedge?)
    for src, osm in ((field_lines, False), (hedge_lines, True)):
        if src.is_empty:
            continue
        merged = shapely.line_merge(src) if src.geom_type == "MultiLineString" else src
        for ln in getattr(merged, "geoms", [merged]):
            if ln.geom_type != "LineString" or ln.length < 4:
                continue
            pts = smooth_path(list(ln.coords))
            if len(pts) >= 2:
                lines.append((pts, osm))

    lines = [(pts_, osm_, None) for pts_, osm_ in lines]
    lines += lane_lines(map_dir, name, W, H, smooth_path)
    # the lanes' hedges first, then the longer line of two doubled ones stays
    lines.sort(key=lambda ln: (ln[2] is None, -LineString(ln[0]).length))
    country = country_inputs(map_dir, ground)
    if country is not None:
        on_track_sq = country["track"]
    else:                                                       # the road graph's DIRT near an OSM track
        tk = np.zeros((H, W), bool)
        dirt = colour_mask(ground, (C.DIRT,))
        img = Image.new("1", (W, H), 0)
        d_ = ImageDraw.Draw(img)
        for ln in tracks:
            d_.line(list(ln.coords), fill=1, width=7)
        on_track_sq = dirt & np.array(img, bool) | tk
    # The track's own squares, and the squares its floor blends onto (a square either side: its
    # soft edge, blends_tracks_uk's edge pieces) - no hedge piece stands on either.
    track_core = on_track_sq
    on_track_sq = ndimage.binary_dilation(track_core, iterations=1)

    real = Real(proj, W, H)
    corners = [real.to_bng(x, y) for x, y in ((0, 0), (W, 0), (0, H), (W, H))]
    es, ns = zip(*corners)
    lid = Lidar(area, (int(min(es)) - 5, int(min(ns)) - 5, int(max(es)) + 6, int(max(ns)) + 6))

    track_u = unary_union(tracks) if tracks else None
    path_u = unary_union([ln for ln, _bw in paths]) if paths else None
    bridle_u = unary_union([ln for ln, bw in paths if bw]) if any(bw for _l, bw in paths) else None
    pt_xy = np.array([p for _k, p in points]) if points else np.zeros((0, 2))
    pt_tree = cKDTree(pt_xy) if len(pt_xy) else None

    # --- 2-4: each line's steps, hedge or gap, gateways, runs -------------------------------------
    feats, gateways, all_steps = [], [], []          # all_steps: (a, b, state, style, line, i) for trees/foot
    bad_steps = []                                   # (for the picture)
    used_edges = set()
    near_steps: dict = {}                            # (cx, cy) cell of DOUBLE_TILES -> [(mid, unit dir, line)]
    stats = Counter()

    between_way = road | building | water | gpath | drive | on_track_sq | colour_mask(ground, (C.DIRT,))
    # the gardens' boundaries (plots2's lines in the fences file, already written)
    fp_ = os.path.join(map_dir, f"{name}_fences.geojson")
    garden_sq = np.zeros((H, W), bool)
    if os.path.exists(fp_):
        for ft in json.load(open(fp_, encoding="utf-8")).get("features", []):
            pr = ft.get("properties") or {}
            if pr.get("source") == "plots" and pr.get("tiles"):
                for a, b_ in unit_steps(pr["tiles"]):
                    for e_ in step_edges(a, b_):
                        for x, y in edge_squares(*e_):
                            if 0 <= x < W and 0 <= y < H:
                                garden_sq[y, x] = True
    garden_near = ndimage.binary_dilation(garden_sq, iterations=GARDEN_NEAR) if garden_sq.any() else garden_sq
    garden_drop = np.zeros((H, W), bool)

    def doubled(mx, my, ux, uy, li, k):
        cx, cy = int(mx // DOUBLE_TILES), int(my // DOUBLE_TILES)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for (qx, qy), (vx, vy), lj, kj in near_steps.get((cx + ox, cy + oy), ()):
                    if abs(ux * vx + uy * vy) <= 0.7:
                        continue
                    d = math.hypot(qx - mx, qy - my)
                    if d > DOUBLE_TILES:
                        continue
                    # its own line only where it comes back beside itself (a narrow field's ring:
                    # off to the side, not further along)
                    if lj == li and (abs(kj - k) <= 2 or abs((qx - mx) * uy - (qy - my) * ux) < DOUBLE_BESIDE):
                        continue
                    n_ = max(2, int(d * 2))
                    on_way = sum(bool(between_way[int(my + (qy - my) * t / n_), int(mx + (qx - mx) * t / n_)])
                                 for t in range(1, n_))
                    if on_way >= LANE_SHARE * (n_ - 1):
                        continue                                  # a lane between: its two hedges (not a path across)
                    return True
        return False
    is_field = field_id > 0
    if country is not None:
        lab = country["label"][:H, :W] > 0
        is_field[:lab.shape[0], :lab.shape[1]] |= lab
    paved = colour_mask(ground, (C.PALE_CONCRETE, C.PAVING, C.PAVING_STONE))
    if os.path.exists(rs_path):
        with np.load(rs_path) as rs:
            if "pavement" in rs.files:
                paved[:rs["pavement"].shape[0], :rs["pavement"].shape[1]] |= rs["pavement"][:H, :W]
    paved_near = ndimage.binary_dilation(paved, iterations=PAVEMENT_NEAR)
    road_side: dict = {}                             # (line, step) -> unit vector into the field
    for li, (pts, osm, lane) in enumerate(lines):
        lane_road, fields_only = lane or (None, False)
        steps = [s for s in unit_steps(pts)]
        steps_ok = []
        track_step = []
        for a, b_ in steps:
            es_ = step_edges(a, b_)
            key = tuple(sorted(es_))
            pairs = [edge_squares(*e_) for e_ in es_]
            sqs = [s_ for pr in pairs for s_ in pr]
            bad = False
            on_tr = False
            if any(not (0 <= x < W and 0 <= y < H) for x, y in sqs):
                bad = True
                stats["steps off the map"] += 1
            elif any(on_track_sq[y, x] for x, y in sqs) and not any(road[y, x] or building[y, x] or water[y, x] for x, y in sqs):
                on_tr = True                                      # a track: a gateway or nothing (below)
            else:
                # Street, buildings, water either side: nothing (a hedge piece stands on its
                # square's edge); nor deep in a plot (PLOT_DEPTH), whose boundaries plots2 draws.
                # A drive or garden path on one side only, a plot's edge, is the field's
                # neighbour: the hedge between them stays (one where the LiDAR finds it is what
                # is there; plots2's boundary on the same edge gives way to it at Build).
                for why, m_, both in (("street", road, False), ("building", building, False), ("water", water, False),
                                      ("plot", plot_core, False), ("drive or path", drive | gpath, True)):
                    hit = [m_[p0[1], p0[0]] and m_[p1[1], p1[0]] if both else m_[p0[1], p0[0]] or m_[p1[1], p1[0]]
                           for p0, p1 in pairs]
                    if any(hit):
                        bad = True
                        stats[f"steps on {why}"] += 1
                        break
            mx, my = (a[0] + b_[0]) / 2, (a[1] + b_[1]) / 2
            L_ = math.hypot(b_[0] - a[0], b_[1] - a[1])
            ux, uy = (b_[0] - a[0]) / L_, (b_[1] - a[1]) / L_
            dup = key in used_edges or (not bad and doubled(mx, my, ux, uy, li, len(steps_ok)))
            if dup and not bad:
                stats["steps doubling another line"] += 1
            used_edges.add(key)
            if not bad and not dup:
                near_steps.setdefault((int(mx // DOUBLE_TILES), int(my // DOUBLE_TILES)), []).append(((mx, my), (ux, uy), li, len(steps_ok)))
            steps_ok.append((a, b_, bad or dup))
            track_step.append(on_tr and not dup)
        n = len(steps_ok)
        if not n:
            continue
        mid = np.array([((a[0] + b_[0]) / 2, (a[1] + b_[1]) / 2) for a, b_, _bad in steps_ok])
        length = np.array([math.hypot(b_[0] - a[0], b_[1] - a[1]) for a, b_, _bad in steps_ok])
        bad = np.array([bd for _a, _b, bd in steps_ok])
        e_, n_ = real.to_bng(mid[:, 0], mid[:, 1])
        h = lid.at(lid.ridge, e_, n_)
        if lane_road is not None:                              # a lane's hedge: look toward the road too
            near_ = shapely.line_interpolate_point(lane_road, shapely.line_locate_point(lane_road, shapely.points(mid)))
            vx, vy = shapely.get_x(near_) - mid[:, 0], shapely.get_y(near_) - mid[:, 1]
            vn = np.maximum(np.hypot(vx, vy), 1e-6)
            e2, n2 = real.to_bng(mid[:, 0] + vx / vn * LANE_LOOK, mid[:, 1] + vy / vn * LANE_LOOK)
            h = np.maximum(h, lid.at(lid.ridge, e2, n2))
            out_v = np.c_[-vx / vn, -vy / vn]                    # away from the road
            field_side = field_beside(is_field, paved_near, mid, out_v) & ~bad
            if fields_only:
                bad = bad | ~field_side
        else:
            field_side = np.zeros(n, bool)
        share = lid.at(lid.vshare, e_, n_)
        covered = lid.at(lid.pts, e_, n_) > 0.05
        lidar_hedge = (h >= HEDGE_M) | (osm & ~covered)        # an OSM hedge outside the survey stays
        # beside a garden's boundary: the field's hedge only where the LiDAR finds one (GARDEN_NEAR)
        by_garden = np.array([any(garden_near[y, x] for e_ in step_edges(a, b_) for x, y in edge_squares(*e_)
                                  if 0 <= x < W and 0 <= y < H) for a, b_, _bd in steps_ok], bool)
        bad = bad | (by_garden & ~lidar_hedge)
        field_side &= ~bad
        hedge = majority(lidar_hedge | field_side, bad, length)
        hedge |= field_side                                        # (majority thins it beside a stretch with none)
        for i0, i1 in runs_of(hedge):
            if length[i0:i1].sum() < MIN_RUN_M:
                hedge[i0:i1] = False
        gate_at: dict[int, str] = {}
        taken_i = set()

        def record(span, gk, way, bw=False):
            """A gateway record a step of the span (gk None: each step's own, gate_at)."""
            for k_ in span:
                (sq, side), = step_edges(steps_ok[k_][0], steps_ok[k_][1])[:1]
                gateways.append({"x": sq[0], "y": sq[1], "side": side, "kind": gk or gate_at[k_], "way": way,
                                 "bridleway": bool(bw), "line": li})
        # Tracks (as the ground layer draws them after Build): each place one crosses the line is
        # a gateway - a galvanised five-bar across it, open or shut by the square - and the hedge
        # runs on to its posts either side; on an angled run an opening (no gate stands there).
        # A line along a track for longer than TRACK_RUN_MAX steps is no hedge there.
        tr = np.array(track_step, bool)

        def crossing_edges(k_):
            """The step's tile edges with the track itself on both sides."""
            return [e_ for e_ in step_edges(steps_ok[k_][0], steps_ok[k_][1])
                    if all(track_core[y, x] for x, y in edge_squares(*e_))]
        for i0, i1 in runs_of(tr):
            span = list(range(i0, i1))
            across = [k_ for k_ in span if crossing_edges(k_)]
            # a boundary there at all: hedge on the line within TRACK_GATE_REACH steps each side (a gate
            # standing alone in a crop with nothing either side is no gate - nor gets a mud apron)
            bounded = any(hedge[max(0, i0 - TRACK_GATE_REACH):i0]) and any(hedge[i1:i1 + TRACK_GATE_REACH])
            hedge[i0:i1] = False                              # nothing on the track or its edge...
            if across and not bounded:
                stats["track crossings with no boundary"] += 1
                continue
            if i1 - i0 > TRACK_RUN_MAX or not across:      # along it, or beside it: no hedge
                bad[i0:i1] = True
                stats["steps along a track"] += i1 - i0
                continue
            # ...but its gate: a galvanised five-bar on each straight step across the track, open or
            # shut by the square; on an angled run (the picture is the hedge, no gate in it) one gate
            # on the middle tile edge across the track, standing alone in the opening.
            a0 = steps_ok[across[0]][0]
            gk = "metal_gate_open" if h01("open", a0[0], a0[1]) < OPEN_SHARE else "metal_gate"
            straight = [k_ for k_ in across
                        if (steps_ok[k_][1][0] - steps_ok[k_][0][0], steps_ok[k_][1][1] - steps_ok[k_][0][1]) in STRAIGHT]
            if straight and len(straight) == len(across):
                for k_ in span:
                    gate_at[k_] = gk if k_ in straight else "gap"
                    if k_ in straight:
                        hedge[k_] = True                      # (the gate takes its square: fences.py)
                record(span, None, "track")
            else:
                cross_ = [e_ for k_ in across for e_ in crossing_edges(k_)]
                (sq, side) = cross_[len(cross_) // 2]
                for k_ in span:
                    gate_at[k_] = "gap"
                record(span, "gap", "track")
                gateways.append({"x": sq[0], "y": sq[1], "side": side, "kind": gk, "way": "track",
                                 "bridleway": False, "line": li, "alone": True})
            taken_i.update(range(i0 - WAY_REACH_I, i1 + WAY_REACH_I))
            stats[f"track gateway {gk}"] += 1
        hedge &= ~(tr & ~np.isin(np.arange(n), [k_ for k_, g_ in gate_at.items() if g_ != "gap"]))   # never a hedge piece on a track

        # the other ways through: footpaths, gate nodes
        line_ = LineString([tuple(p) for p in pts])
        ways = []                                              # (step index, kind, bridleway)
        for geom, kind in ((path_u, "path"),):
            if geom is None:
                continue
            hit = line_.intersection(geom)
            for part in getattr(hit, "geoms", [hit]):
                if part.is_empty:
                    continue
                c_ = part if part.geom_type == "Point" else part.centroid
                i = int(np.argmin(np.hypot(mid[:, 0] - c_.x, mid[:, 1] - c_.y)))
                bw = kind == "path" and bridle_u is not None and bridle_u.distance(c_) < 2
                ways.append((i, kind, bw))
        if pt_tree is not None:
            for j in pt_tree.query_ball_point(np.c_[mid[:, 0], mid[:, 1]].mean(0), r=line_.length / 2 + WAY_REACH):
                kind, xy = points[j]
                dd = np.hypot(mid[:, 0] - xy[0], mid[:, 1] - xy[1]) + np.where(bad, 1e9, 0)
                i = int(np.argmin(dd))
                if dd[i] <= WAY_REACH:                       # the nearest step it can stand on
                    ways.append((i, kind, False))
        ways.sort(key=lambda w: w[0])
        for i, kind, bw in ways:
            if i in taken_i or bad[i] or tr[i]:
                continue
            # the gap it is in, if any
            gap = next(((i0, i1) for i0, i1 in runs_of(~hedge & ~bad) if i0 <= i <= i1 - 1), None)
            if gap and length[gap[0]:gap[1]].sum() > GATEWAY_MAX_M:
                stats["way through an open gap"] += 1
                continue
            if kind == "cattle_grid":
                continue                                         # on the track (below), the hedge kept whole
            if kind == "track":
                gk, width = "metal_gate", TRACK_GATE
            elif kind == "path":
                near = [k_ for k_, xy in points if math.dist(xy, mid[i]) <= WAY_REACH and k_ in ("stile", "kissing_gate", "gate", "swing_gate")]
                gk, width = (near[0] if near else "stile"), 1
            else:
                gk, width = kind, 1
            def dirn(k_):
                (ax, ay), (bx, by) = steps_ok[k_][0], steps_ok[k_][1]
                return bx - ax, by - ay

            def fits(lo_):
                """A gate stands only with the hedge running straight on past it both sides
                (knoxbuild/fences._uk_way): the span and a step each side, one way, none blocked."""
                ks = range(lo_ - 1, lo_ + width + 1)
                return ks[0] >= 0 and ks[-1] < n and not any(bad[k_] for k_ in ks) and (
                    len({dirn(k_) for k_ in ks}) == 1 and dirn(ks[0]) in STRAIGHT)
            lo = max(0, i - (width - 1) // 2)
            lo = next((lo + o for o in (0, 1, -1, 2, -2, 3, -3) if fits(lo + o)), lo)
            span = [k_ for k_ in range(lo, min(n, lo + width)) if not bad[k_]]
            if gap:
                hedge[gap[0]:gap[1]] = True                          # the rest of the gateway's gap is hedge
            straight = all((steps_ok[k_][1][0] - steps_ok[k_][0][0], steps_ok[k_][1][1] - steps_ok[k_][0][1]) in STRAIGHT
                           for k_ in span)
            if not straight:
                for k_ in span:
                    hedge[k_] = False                                # on an angle: open (no gate stands there)
                    gate_at[k_] = "gap"
            else:
                hedge[max(0, lo - 1):lo + width + 1] |= ~bad[max(0, lo - 1):lo + width + 1]   # hedge either side to hang it on
                for k_ in span:
                    gate_at[k_] = gk
            for k_ in range(i - WAY_REACH_I, i + WAY_REACH_I + 1):
                taken_i.add(k_)
            stats[f"gateway {gk if straight else 'gap'}"] += 1
            for k_ in span:
                a, b_ = steps_ok[k_][0], steps_ok[k_][1]
                (sq, side), = step_edges(a, b_)[:1]
                gateways.append({"x": sq[0], "y": sq[1], "side": side, "kind": gate_at[k_],
                                 "way": kind, "bridleway": bool(bw), "line": li})
        # a field gate onto the road every FIELD_GATE_EVERY steps, where nothing lets through nearer
        field_side &= hedge
        stats["steps along a road by a field"] += int(field_side.sum())
        for k_ in np.nonzero(field_side)[0]:
            road_side[(li, int(k_))] = (float(out_v[k_][0]), float(out_v[k_][1]))
        for i0, i1 in runs_of(field_side):
            for lo in range(i0 + FIELD_GATE_EVERY // 2, i1 - 2, FIELD_GATE_EVERY):
                if any(abs(k_ - lo) < FIELD_GATE_EVERY // 2 for k_ in gate_at):
                    continue
                at = next((lo + o for o in sorted(range(-10, 11), key=abs)
                           if road_gate_fits(steps_ok, hedge, tr, lo + o)), None)
                if at is not None:
                    for k_ in range(at, at + TRACK_GATE):
                        gate_at[k_] = "metal_gate"
                    record(range(at, at + TRACK_GATE), None, "track")
                    stats["gateway onto the road"] += 1
        # runs, all in the line's one style (from all its hedge)
        if hedge.any():
            hh = h[hedge & lidar_hedge]
            r = {"h": float(np.median(hh)) if len(hh) else 1.5,
                 "cover": float(lidar_hedge[hedge].mean()),
                 "share": float(np.median(share[hedge])),
                 "roadside": bool(np.mean([road_near[min(H - 1, int(m_[1])), min(W - 1, int(m_[0]))] for m_ in mid[hedge]]) > 0.5)}
            style = next(st for st, rule in STYLE_RULES if rule(r))
        for k_ in np.nonzero(hedge & by_garden)[0]:                # the garden's fence gives way here
            for e_ in step_edges(steps_ok[k_][0], steps_ok[k_][1]):
                for x, y in edge_squares(*e_):
                    if 0 <= x < W and 0 <= y < H:
                        garden_drop[y, x] = True
        for i0, i1 in runs_of(hedge):
            if length[i0:i1].sum() < 1.5:
                continue
            run_pts = merge_collinear([steps_ok[i0][0]] + [steps_ok[k_][1] for k_ in range(i0, i1)])
            feats.append((run_pts, style, osm))
            stats[style] += i1 - i0
            for k_ in range(i0, i1):
                all_steps.append((steps_ok[k_][0], steps_ok[k_][1], "gate" if k_ in gate_at else "hedge", style, li, k_))
        for k_ in range(n):
            if not hedge[k_] and not bad[k_]:
                all_steps.append((steps_ok[k_][0], steps_ok[k_][1], "gap", None, li, k_))
            elif bad[k_]:
                bad_steps.append((steps_ok[k_][0], steps_ok[k_][1]))
        stats["steps"] += n
        stats["steps blocked"] += int(bad.sum())
        stats["steps lidar hedge"] += int((lidar_hedge & ~bad).sum())

    hedge_steps = [s for s in all_steps if s[2] in ("hedge", "gate")]

    # --- 5: hedgerow trees ---------------------------------------------------------------------------
    sm = lid.smooth
    peak = (sm == ndimage.maximum_filter(sm, size=5)) & (sm >= TREE_M)
    tr, tc = np.nonzero(peak)
    te, tn = lid.box[0] + tc + 0.5, lid.box[3] - tr - 0.5
    tx, ty = real.to_game(te, tn)
    order = np.argsort(-sm[tr, tc])
    mids = np.array([((a[0] + b_[0]) / 2, (a[1] + b_[1]) / 2) for a, b_, *_r in all_steps]) if all_steps else np.zeros((0, 2))
    step_tree = cKDTree(mids) if len(mids) else None
    veg_paths = [os.path.join(map_dir, f"{name}_veg_base.bmp"), os.path.join(map_dir, f"{name}_veg.bmp")]
    before = os.path.join(map_dir, f"{name}_veg_base.prehedge.bmp")
    state_path = os.path.join(map_dir, f"{name}_hedgerows_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    if not os.path.exists(before) or state.get("veg") != _digest(veg_paths[0]):
        shutil.copy(veg_paths[0], before)                    # another step wrote it since: that is the start
    veg_full = np.array(Image.open(before).convert("RGB"))
    veg = veg_full[:H, :W]
    is_tree = (veg[..., 0] >= 64) & (veg[..., 2] == 0) & (veg[..., 1] < 60) & ~((veg[..., 0] == 12))
    near_tree = ndimage.binary_dilation(is_tree, iterations=TREE_NEAR_OTHER)
    trees, placed_xy = [], []
    for j in order:
        if step_tree is None:
            break
        d, k = step_tree.query((tx[j], ty[j]))
        if d > TREE_REACH:
            continue
        if any(math.hypot(tx[j] - px, ty[j] - py) < TREE_APART_M for px, py in placed_xy):
            continue
        a, b_ = all_steps[k][0], all_steps[k][1]
        sx, sy = behind(a, b_)
        if not (0 <= sx < W and 0 <= sy < H) or blocked[sy, sx] or near_tree[sy, sx] or on_track_sq[sy, sx]:
            continue
        rr0, cc0 = tr[j], tc[j]
        top_h = float(sm[rr0, cc0])
        win = lid.chm[max(0, rr0 - 6):rr0 + 7, max(0, cc0 - 6):cc0 + 7] >= max(3.0, CROWN_SHARE * top_h)   # crown, not hedge
        crown = math.sqrt(win.sum() / math.pi)
        size = "JUMBOXL" if crown >= TREE_XL_CROWN else "JUMBO"
        trees.append((sx, sy, size, float(sm[rr0, cc0])))
        placed_xy.append((tx[j], ty[j]))

    # --- 6: the hedge foot ------------------------------------------------------------------------------
    tiles = []                                                  # (x, y, z, layer, tile)
    dtm = lid.dtm
    foot_squares = {}
    gate_sq = {(g["x"], g["y"]) for g in gateways}
    tree_sq = {(x, y) for x, y, _s, _h in trees}
    per_line: dict = {}
    for a, b_, st, style, li, k_ in hedge_steps:
        d_ = (b_[0] - a[0], b_[1] - a[1])
        if d_ not in STRAIGHT or st != "hedge":
            continue
        (sq, side), = step_edges(a, b_)
        here, there = edge_squares(sq, side)
        for s_, e_ in ((here, side), (there, {"N": "S", "W": "E"}[side])):
            x, y = s_
            if not (0 <= x < W and 0 <= y < H) or blocked[y, x] or on_track_sq[y, x] or not field_id[y, x] or \
                    s_ in gate_sq or s_ in tree_sq:
                continue
            # the ditch: the field side lower than the line and the field further in
            cx, cy = x + 0.5, y + 0.5
            mx, my = (a[0] + b_[0]) / 2, (a[1] + b_[1]) / 2
            ux, uy = cx - mx, cy - my
            L = math.hypot(ux, uy) or 1
            fx, fy = mx + ux / L * DITCH_IN, my + uy / L * DITCH_IN
            (e1, e2, e3), (n1, n2, n3) = real.to_bng(np.array([mx, cx, fx]), np.array([my, cy, fy]))
            z = lid.at(dtm, np.array([e1, e2, e3]), np.array([n1, n2, n3]), default=np.nan)
            dip = float(min(z[0], z[2]) - z[1]) if not np.isnan(z).any() else 0.0
            per_line.setdefault((li, e_), []).append((k_, s_, e_, dip))
            stats["foot dips"] += dip >= DITCH_M
    for (_li, _e), items in per_line.items():
        items.sort()
        ditch = np.array([dip >= DITCH_M for _k, _s, _e2, dip in items])
        ks = [k_ for k_, *_r in items]
        is_ditch = np.zeros(len(items), bool)
        start = 0
        for i in range(1, len(items) + 1):           # runs of consecutive steps (DITCH_RUN or more)
            if i == len(items) or ks[i] != ks[i - 1] + 1 or ditch[i] != ditch[start]:
                if ditch[start] and i - start >= DITCH_RUN:
                    is_ditch[start:i] = True
                start = i
        for (k_, s_, e_, _dip), dch in zip(items, is_ditch):
            foot_squares[s_] = (e_, "ditch" if dch else None)
    counts = Counter()
    for (x, y), (e_, kind) in sorted(foot_squares.items()):
        idx = "NWSE".index(e_)
        if kind == "ditch":
            tiles.append((x, y, 0, "FloorOverlay", f"{FLORA_SHEET}_{FLORA_KINDS.index('ditch') * 4 + idx}"))
            tiles.append((x, y, 0, "FloorFurniture", f"{FLORA_SHEET}_{FLORA_KINDS.index('rushes') * 4 + idx}"))
            counts["ditch"] += 1
            continue
        if h01("bare", x, y) < FLORA_NONE:
            continue
        r = h01("patch", x // 4, y // 4)
        acc = 0.0
        for kind, share_ in FLORA_MIX:
            acc += share_
            if r < acc:
                break
        tiles.append((x, y, 0, "FloorFurniture", f"{FLORA_SHEET}_{FLORA_KINDS.index(kind) * 4 + idx}"))
        counts[kind] += 1

    # --- 4 (furniture at the gates), 7: pasture furniture ------------------------------------------------
    taken = set(foot_squares) | tree_sq | gate_sq
    furn = Counter()

    def free(x, y, foot_ok=False):
        return 0 <= x < W and 0 <= y < H and not blocked[y, x] and not on_track_sq[y, x] and field_id[y, x] > 0 and (
            (x, y) not in taken or (foot_ok and (x, y) in foot_squares and (x, y) not in tree_sq | gate_sq))

    def put(x, y, layer, tile, what):
        tiles.append((x, y, 0, layer, tile))
        taken.add((x, y))
        furn[what] += 1

    seen_fields = set()
    for g in gateways:
        if g["kind"] == "gap":
            continue
        x, y, side = g["x"], g["y"], g["side"]
        along = (1, 0) if side == "N" else (0, 1)
        sides = [(0, 0), (0, -1)] if side == "N" else [(0, 0), (-1, 0)]   # the squares either side
        into = [(0, 1), (0, -1)] if side == "N" else [(1, 0), (-1, 0)]
        for (ox, oy), (ix, iy) in zip(sides, into):
            fx, fy = x + ox, y + oy
            if not (0 <= fx < W and 0 <= fy < H) or not field_id[fy, fx]:
                continue
            fid = int(field_id[fy, fx])
            use = uses[fid - 1]
            if g["way"] == "path":
                # a waymarker by the stile, on the first field side, one square along the hedge
                for s_ in (1, -1):
                    wx, wy = fx + along[0] * s_, fy + along[1] * s_
                    if not g.get("marked") and free(wx, wy, foot_ok=True):
                        tiles[:] = [t for t in tiles if (t[0], t[1]) != (wx, wy)]      # in place of its plants
                        put(wx, wy, "Furniture", f"{FURN_SHEET}_{FURN['waymarker_blue' if g['bridleway'] else 'waymarker_yellow']}",
                            "waymarker")
                        g["marked"] = True
            if use == "pasture" and h01("trough", fid, x, y) < TROUGH_SHARE and ("trough", fid) not in seen_fields:
                for k_ in (3, 4, -3, -4):
                    tx_, ty_ = fx + along[0] * k_ + ix, fy + along[1] * k_ + iy
                    if free(tx_, ty_):
                        put(tx_, ty_, "Furniture", TROUGH["x" if side == "N" else "y"], "trough")
                        seen_fields.add(("trough", fid))
                        break
            if use == "arable" and h01("bales", fid) < BALE_SHARE and ("bales", fid) not in seen_fields:
                seen_fields.add(("bales", fid))
                axis = "x" if h01("axis", fid) < 0.5 else "y"
                for k_ in range(3):
                    bx, by = fx + ix * (4 + 2 * k_) + along[0] * (2 * k_ - 2), fy + iy * (4 + 2 * k_) + along[1] * (2 * k_ - 2)
                    if free(bx, by) and field_id[by, bx] == fid:
                        put(bx, by, "Furniture", f"{FURN_SHEET}_{FURN['bale_straw_' + axis]}", "bale")
    # cattle grids: on the track, across it, at OSM's node
    track_sq = colour_mask(ground, (C.DIRT, C.LIGHT_ASPHALT))
    for kind, (px, py) in points:
        if kind != "cattle_grid" or track_u is None:
            continue
        p_ = Point(px, py)
        if track_u.distance(p_) > 3:
            continue
        near = min((ln for ln in getattr(track_u, "geoms", [track_u])), key=lambda ln: ln.distance(p_))
        t_ = near.project(p_)
        q0, q1 = near.interpolate(max(0, t_ - 2)), near.interpolate(min(near.length, t_ + 2))
        along_x = abs(q1.x - q0.x) >= abs(q1.y - q0.y)
        c_ = near.interpolate(t_)
        cx, cy = int(math.floor(c_.x)), int(math.floor(c_.y))
        for k_ in range(-2, 3):
            gx_, gy_ = (cx, cy + k_) if along_x else (cx + k_, cy)
            if 0 <= gx_ < W and 0 <= gy_ < H and (track_sq[gy_, gx_] or k_ == 0) and not building[gy_, gx_]:
                tiles.append((gx_, gy_, 0, "FloorFurniture", f"{FURN_SHEET}_{FURN['cattle_grid_' + ('x' if along_x else 'y')]}"))
                furn["cattle grid squares"] += 1

    # --- 7: OSM field fences with no hedge: stock fence; and the fences file -------------------------
    fp = os.path.join(map_dir, f"{name}_fences.geojson")
    fc = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else {"type": "FeatureCollection", "features": []}
    kept = [ft for ft in fc.get("features", []) if (ft.get("properties") or {}).get("source") != SOURCE]
    field_edge = unary_union([LineString(r.coords) for r in edges_]).buffer(FENCE_ON_EDGE) if edges_ else None
    stock = 0
    for ft in kept:
        pr = ft.setdefault("properties", {})
        if pr.get("hedgerows_restyled"):
            pr.pop("knox_style", None)
            pr.pop("hedgerows_restyled", None)
        g = ft.get("geometry") or {}
        if pr.get("source") or pr.get("barrier") != "fence" or g.get("type") != "LineString" or field_edge is None:
            continue
        if pr.get("fence_type") or pr.get("material") or pr.get("knox_style"):
            continue                                              # the mapper said what fence
        pts_ = [proj.to_px(la, lo) for lo, la in g["coordinates"]]
        ln = LineString(pts_)
        if ln.length < 4 or ln.intersection(field_edge).length < 0.6 * ln.length:
            continue
        sample = [ln.interpolate(t, normalized=True) for t in np.linspace(0, 1, max(3, int(ln.length)))]
        e_, n_ = real.to_bng([p.x for p in sample], [p.y for p in sample])
        if (lid.at(lid.ridge, e_, n_) >= HEDGE_M).mean() < STOCK_NO_HEDGE:
            pr["knox_style"], pr["hedgerows_restyled"] = "stock", True
            stock += 1
    out = []
    for pts_, style, osm in feats:
        ring = [proj.to_latlon(px, py) for px, py in pts_]
        out.append({"type": "Feature",
                    "properties": {"barrier": "hedge", "knox_style": style, "source": SOURCE, "osm_hedge": osm,
                                   "tiles": [[int(px), int(py)] for px, py in pts_]},
                    "geometry": {"type": "LineString", "coordinates": [[lon, lat] for lat, lon in ring]}})
    # the gardens' fences where a field hedge took their edge (GARDEN_NEAR): cut out
    drop = ndimage.binary_dilation(garden_drop, iterations=GARDEN_NEAR) if garden_drop.any() else garden_drop
    if drop.any():
        cut_kept = []
        for ft in kept:
            pr = ft.get("properties") or {}
            if pr.get("source") != "plots" or not pr.get("tiles"):
                cut_kept.append(ft)
                continue
            st_ = unit_steps(pr["tiles"])
            keep_ = [not any(0 <= x < W and 0 <= y < H and drop[y, x]
                             for e_ in step_edges(a, b_) for x, y in edge_squares(*e_)) for a, b_ in st_]
            if all(keep_):
                cut_kept.append(ft)
                continue
            stats["garden fence steps given way to a field hedge"] += len(keep_) - sum(keep_)
            for i0, i1 in runs_of(np.array(keep_, bool)):
                tl = merge_collinear([st_[i0][0]] + [st_[k_][1] for k_ in range(i0, i1)])
                ll = [proj.to_latlon(px, py) for px, py in tl]
                cut_kept.append({"type": "Feature", "properties": {**pr, "tiles": [[int(px), int(py)] for px, py in tl]},
                                 "geometry": {"type": "LineString", "coordinates": [[lo, la] for la, lo in ll]}})
        kept = cut_kept
    fc["features"] = kept + out
    with open(fp + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(fc, fh)
    os.replace(fp + ".tmp", fp)

    with open(os.path.join(map_dir, f"{name}_field_gateways.json"), "w", encoding="utf-8") as fh:
        json.dump(gateway_records(gateways, field_id), fh)
    json.dump({"tiles": [list(t) for t in tiles]}, open(os.path.join(map_dir, f"{name}_countryside.json"), "w", encoding="utf-8"))

    # --- the vegetation: trees in, Generate's field-hedge bushes off the lines ----------------------
    line_sq = np.zeros((H, W), bool)
    for a, b_, *_r in all_steps:
        for sq, side in step_edges(a, b_):
            for x, y in edge_squares(sq, side):
                if 0 <= x < W and 0 <= y < H:
                    line_sq[y, x] = True
    bush = colour_mask(veg, (C.BUSHES,)) & ndimage.binary_dilation(line_sq, iterations=BUSH_CLEAR) & (plot == 0)
    veg[bush] = C.VEG_NOTHING
    for (x, y) in foot_squares:
        if not is_tree[y, x]:
            veg[y, x] = C.VEG_NOTHING                            # the foot's own plants, not tufts as well
    # Nothing grows in a crop (an arable field as the ground layer paints it: wheat, stubble,
    # plough, rape) but on its hedge line: the trees and bushes OSM's woods, trees.py or Generate
    # left in it go (review 2026-10-31: trees and a bush in the wheat, Odiham 967,2070).
    in_crop = 0
    if country is not None and country["arable"]:
        crop = np.isin(country["label"][:H, :W], list(country["arable"])) & \
            ~ndimage.binary_dilation(line_sq, iterations=1) & (veg.max(axis=2) > 0) & (veg[..., 0] != 12)
        veg[crop] = C.VEG_NOTHING
        in_crop = int(crop.sum())
    # Nothing grows on a farm track as the ground layer will draw it: a tree there keeps its
    # square grass (country_ground KEEP_GRASS_VEG), a hole in the track with a tree in it
    # (review 2026-10-31: Odiham 132,140-166, 145,198, 285,416).
    tree_px = (veg[..., 0] >= 64) & (veg[..., 2] == 0) & (veg[..., 0] != 12)       # every tree colour
    on_track_veg = (track_core[:H, :W] & (veg.max(axis=2) > 0) & (veg[..., 0] != 12)) |         (on_track_sq[:H, :W] & tree_px)                  # (no tree on the squares its floor blends onto either)
    veg[on_track_veg] = C.VEG_NOTHING
    for x, y, size, _h in trees:
        veg[y, x] = hedgerow_colour(size)
    crop_sq = np.isin(country["label"][:H, :W], list(country["arable"])) if country is not None else np.zeros((H, W), bool)
    gates_near = np.zeros((H, W), bool)
    for g in gateways:
        if 0 <= g["x"] < W and 0 <= g["y"] < H:
            gates_near[g["y"], g["x"]] = True
    gates_near = ndimage.binary_dilation(gates_near, iterations=2)
    is_tree_now = (veg[..., 0] >= 64) & (veg[..., 2] == 0) & (veg[..., 0] != 12)
    no_tree = blocked | on_track_sq | gates_near | ndimage.binary_dilation(building | drive | gpath) | is_tree_now
    for (x, y), what in road_trees(hedge_steps, road_side, no_tree, crop_sq).items():
        if what == "bush":
            veg[y, x] = C.BUSHES
            stats["road bushes"] += 1
        else:
            veg[y, x] = (tree_colour("uk:" + what, "JUMBO") if uk_size_ok_(what) else
                         tree_colour(what if what in SPECIES else "maple", None))
            stats["road trees"] += 1
    print(f"  roads along fields: hedge on {stats['steps along a road by a field']} steps, "
          f"{stats['gateway onto the road']} field gates, {stats['road trees']} trees, {stats['road bushes']} bushes")
    stats["lane trees onto the hedge line"] = lane_trees(veg, all_steps, lines, colour_mask(ground, ROAD[:5]) | street,
                                                         building | water | drive | gpath)
    for vp in veg_paths:
        Image.fromarray(veg_full).save(vp + ".tmp.bmp", format="BMP")
        os.replace(vp + ".tmp.bmp", vp)
    json.dump({"veg": _digest(veg_paths[0])}, open(state_path, "w"))
    from ground import field_life                                 # standing corn, the herds' zones
    print("  field life:", field_life.run(map_dir))
    if country is not None:
        hedge_sq = np.zeros((H, W), bool)                  # the hedge laid (not its gaps)
        for a, b_, *_r in hedge_steps:
            for sq, side in step_edges(a, b_):
                for x, y in edge_squares(sq, side):
                    if 0 <= x < W and 0 <= y < H:
                        hedge_sq[y, x] = True
        n_f, n_g = enclose_stock(map_dir, name, proj, country, hedge_sq,
                                 road | water | (plot > 0) | drive | ndimage.binary_dilation(building, iterations=STOCK_YARD), track_core,
                                 colour_mask(ground, (C.DIRT,)) | gpath, field_id,
                                 ndimage.binary_dilation(garden_sq, iterations=STOCK_GARDEN_NEAR) if garden_sq.any() else garden_sq)
        print(f"  stocked pastures enclosed: {n_f} stock fence runs, {n_g} gates")

    by_size = Counter(s for _x, _y, s, _h in trees)
    hedge_n = sum(v for k, v in stats.items() if k in {st for st, _r in STYLE_RULES})
    print(f"fields {len(fields)} ({Counter(uses)}); OSM field hedges {len(hedges)}; lines {len(lines)}; "
          f"steps {stats['steps']}, blocked {stats['steps blocked']} "
          f"({ {k[6:]: v for k, v in stats.items() if k.startswith(('steps on', 'steps off'))} }), "
          f"LiDAR hedge on {stats['steps lidar hedge']}")
    print(f"  hedge runs {len(feats)}, steps by style: { {k: v for k, v in stats.items() if k in {st for st, _r in STYLE_RULES}} } "
          f"({hedge_n} steps)")
    print(f"  gateways: { {k[8:]: v for k, v in stats.items() if k.startswith('gateway ')} }; track gateways { {k[14:]: v for k, v in stats.items() if k.startswith('track gateway ')} }; along tracks {stats['steps along a track']} steps; doubled {stats['steps doubling another line']} steps; "
          f"ways through open gaps (no gate) {stats['way through an open gap']}")
    print(f"  lane trees onto the hedge line {stats['lane trees onto the hedge line']}")
    print(f"  hedgerow trees {len(trees)} {dict(by_size)} ({HEDGEROW_TREES}); bushes taken off the lines {int(bush.sum())}, "
          f"vegetation taken out of the crops {in_crop}, off the tracks {int(on_track_veg.sum())}")
    print(f"  hedge foot: {dict(counts)} (squares dipping {DITCH_M} m: {stats['foot dips']}); furniture: {dict(furn)}; OSM fences as stock fence {stock}")

    if picture:
        x0, y0, w, h_ = view or (0, 0, W, H)
        K = 4
        img = Image.fromarray(ground[y0:y0 + h_, x0:x0 + w]).resize((w * K, h_ * K), Image.NEAREST)
        dr = ImageDraw.Draw(img)
        col = {"field_tall": (0, 70, 0), "field_low": (70, 170, 40), "flailed": (170, 200, 60), "gappy": (200, 120, 200),
               "holly": (0, 30, 60), "bank": (120, 80, 30)}
        for a, b_, st, *_r in all_steps:
            if st == "gap":
                dr.line([((a[0] - x0) * K, (a[1] - y0) * K), ((b_[0] - x0) * K, (b_[1] - y0) * K)], fill=(255, 230, 0), width=2)
        for a, b_ in bad_steps:
            dr.line([((a[0] - x0) * K, (a[1] - y0) * K), ((b_[0] - x0) * K, (b_[1] - y0) * K)], fill=(220, 30, 30), width=1)
        for pts_, style, _osm in feats:
            dr.line([((px - x0) * K, (py - y0) * K) for px, py in pts_], fill=col[style], width=3)
        for g in gateways:
            X, Y = (g["x"] - x0) * K, (g["y"] - y0) * K
            dr.rectangle([X - 3, Y - 3, X + 3, Y + 3], outline=(255, 0, 0) if g["kind"] != "gap" else (255, 255, 0), width=2)
        for x, y, size, _h in trees:
            X, Y = (x - x0) * K + K // 2, (y - y0) * K + K // 2
            rr_ = 6 if size == "JUMBO" else 9
            dr.ellipse([X - rr_, Y - rr_, X + rr_, Y + rr_], outline=(0, 0, 0), width=2)
        img.save(picture)
        print("wrote", picture)
    return 0


def enclose_stock(map_dir, name, proj, country, line_sq, nogo, track, path, field_id, garden=None) -> tuple[int, int]:
    """Every grass field field_life stocks (a Ranch zone in <map>_ranch.json) stock-proof all round:
    each edge of the field as the ground layer paints it (cut back a square off the street, so the
    fence stands on grass) with no field hedge beside it gets the stock fence (post-and-wire), a
    line of knox_style "stock" in the fences file; where a track crosses the boundary a galvanised
    gate, where a footpath does a timber field gate, each in the gateways file. (Review 2026-10-31:
    the herds wandered onto the roads; 2026-11-01: a closed ring, the stretches along a hedge too -
    the hedge and the fence met with gaps between them.) Where a garden's fence runs within
    STOCK_GARDEN_NEAR (garden: that mask) it holds the herd: no ring there (user 2026-11-03: a ring
    two squares outside a garden's closeboard, a double boundary). Returns (fence runs, gates)."""
    rp = os.path.join(map_dir, f"{name}_ranch.json")
    if not os.path.exists(rp):
        return 0, 0
    rs = os.path.join(map_dir, f"{name}_roadside.npz")
    if os.path.exists(rs):                                  # the paving the surfaces step lays after Build
        with np.load(rs) as z:
            for key in ("surface", "pavement", "parking", "precinct"):
                if key in z.files:
                    a = z[key][:nogo.shape[0], :nogo.shape[1]].astype(bool)
                    nogo = nogo.copy()
                    nogo[:a.shape[0], :a.shape[1]] |= a
    stocked = {z.get("field") for z in json.load(open(rp, encoding="utf-8")).get("zones", [])}
    label = country["label"]
    H, W = line_sq.shape
    ids = [k for k, c in (country.get("crops") or {}).items() if c and c[0] in stocked]
    if not ids:
        return 0, 0
    keep_off = ndimage.binary_dilation(nogo, iterations=STOCK_STREET_CLEAR)   # kerbs and the road graph move a road a square after
    ways = track | path
    # the ring keeps behind a roadside hedge: the hedge (its gaps closed) parts the verge from the
    # field, and a piece all within STOCK_VERGE of the street is the verge
    hedge_line = line_sq | ndimage.binary_closing(line_sq, np.ones((3, 3), bool), iterations=STOCK_GAP)
    near_street = ndimage.binary_dilation(nogo, iterations=STOCK_VERGE)
    n_runs = n_gates = 0
    fp = os.path.join(map_dir, f"{name}_fences.geojson")
    fc = json.load(open(fp, encoding="utf-8"))
    gp = os.path.join(map_dir, f"{name}_field_gateways.json")
    gws = json.load(open(gp, encoding="utf-8")) if os.path.exists(gp) else []
    stock_inside = np.zeros((H, W), np.uint16)
    for k in ids:
        # the herd's ground: the field off the street, and off its tracks and paths - a way through
        # a pasture is fenced either side, its own lane (no gate needed to walk it)
        field = label[:H, :W] == k
        # (the way and the square either side of it: its fence stands on grass at its outer edges, never
        # on the path or between two strips of it; slivers of grass left between lanes go to the lane)
        inside = field & ~keep_off & ~ndimage.binary_dilation(ways, iterations=1)
        inside[0, :] = inside[-1, :] = inside[:, 0] = inside[:, -1] = False   # its ring on the map, at its edge too
        inside &= ~hedge_line
        lab_i, n_i = ndimage.label(inside)
        if n_i:
            sizes = ndimage.sum(inside, lab_i, range(1, n_i + 1))
            deep = ndimage.sum(inside & ~near_street, lab_i, range(1, n_i + 1))
            inside &= np.isin(lab_i, 1 + np.nonzero((sizes >= STOCK_MIN_SQUARES) & (deep > 0))[0])
        if not inside.any():
            continue
        stock_inside[inside] = k
        if os.environ.get("HEDGEROWS_DEBUG"):
            np.savez_compressed(os.path.join(os.environ["HEDGEROWS_DEBUG"], f"inside_{k}.npz"), inside=inside,
                                field=field, keep_off=keep_off, ways=ways)
        pad = np.pad(inside, 1)
        edges = []                                               # (square, side) of Build's W / N edges
        gate_cands = {}                                          # way component -> [(edge, inside square)]
        lane = ndimage.binary_dilation(ways, iterations=1)                 # a way and its fenced edge
        lab_w, _n = ndimage.label(lane & ndimage.binary_dilation(field, iterations=3))
        near_track = ndimage.binary_dilation(track, iterations=1)
        west = pad[1:-1, 1:-1] != pad[1:-1, :-2]
        north = pad[1:-1, 1:-1] != pad[:-2, 1:-1]
        for side, m_ in (("W", west), ("N", north)):
            ys, xs = np.nonzero(m_)
            for x, y in zip(xs.tolist(), ys.tolist()):
                ox, oy = (x - 1, y) if side == "W" else (x, y - 1)
                sqs = [(x, y), (ox, oy)]
                if any(not (0 <= a < W and 0 <= b < H) for a, b in sqs):
                    continue
                # (all round, the hedge's stretches too: a hedge drifts a square or two off the field's
                # outline and has its LiDAR gaps, and a ring is only stock-proof closed; on an edge the
                # hedge itself stands on, Build keeps the hedge - fences.py)
                if garden is not None and (garden[y, x] or garden[oy, ox]):
                    continue                                     # the garden's own fence holds it
                edges.append(((x, y), side))
                (ix, iy), (wx, wy) = sqs if inside[y, x] else sqs[::-1]
                if lab_w[wy, wx]:                                # beside a way: a candidate for its gate
                    gate_cands.setdefault(int(lab_w[wy, wx]), []).append(((x, y), side, (ix, iy), bool(near_track[wy, wx])))
        # one gate from each way into the herd's field: galvanised off a track, timber off a path,
        # in the middle of the stretch they share
        for comp, cands in gate_cands.items():
            (x, y), side, (ix, iy), on_track = cands[len(cands) // 2]
            out_side = {"W": ("E", "W"), "N": ("S", "N")}[side][0 if (ix, iy) == (x, y) else 1]
            gws.append({"x": x, "y": y, "side": out_side, "edge": side, "field_x": ix, "field_y": iy,
                        "kind": "metal_gate" if on_track else "gate", "way": "stock"})
            n_gates += 1
        # straight runs, each a line in tiles
        runs = {}
        for (x, y), side in edges:
            runs.setdefault((side, y if side == "N" else x), []).append(x if side == "N" else y)
        for (side, c), vals in runs.items():
            vals.sort()
            start = prev = vals[0]
            for v in vals[1:] + [None]:
                if v is not None and v == prev + 1:
                    prev = v
                    continue
                pts = [(start, c), (prev + 1, c)] if side == "N" else [(c, start), (c, prev + 1)]
                ring = [proj.to_latlon(px, py) for px, py in pts]
                fc["features"].append({"type": "Feature",
                                       "properties": {"barrier": "fence", "knox_style": "stock", "source": SOURCE,
                                                      "stock_field": int(k), "tiles": [list(pt) for pt in pts]},
                                       "geometry": {"type": "LineString", "coordinates": [[lo, la] for la, lo in ring]}})
                n_runs += 1
                if v is not None:
                    start = prev = v
    with open(fp + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(fc, fh)
    os.replace(fp + ".tmp", fp)
    with open(gp, "w", encoding="utf-8") as fh:
        json.dump(gws, fh)
    # each ring's inside for Build: paving it lays inside a stocked field (a farm drive, a yard) is
    # fenced off as a lane there (knoxbuild/fences.py)
    np.savez_compressed(os.path.join(map_dir, f"{name}_stock_fields.npz"), inside=stock_inside)
    return n_runs, n_gates


def gateway_records(gateways, field_id) -> list:
    """The gateways file: one record per field a gateway opens onto - x, y the gate's square
    (Build's: its W or N `edge` carries the gate), `side` the field's side of the gate (N E S W),
    field_x, field_y its square there, `kind` (stile, kissing_gate, gate, metal_gate, or gap: an
    angled run's opening) and `way` (track, path, or the OSM barrier that met the hedge)."""
    H, W = field_id.shape
    out = []
    for g in gateways:
        x, y, edge = g["x"], g["y"], g["side"]
        sides = (("S", x, y), ("N", x, y - 1)) if edge == "N" else (("E", x, y), ("W", x - 1, y))
        for side, fx, fy in sides:
            if 0 <= fx < W and 0 <= fy < H and field_id[fy, fx]:
                out.append({"x": x, "y": y, "side": side, "edge": edge, "field_x": fx, "field_y": fy,
                            "kind": g["kind"], "way": g["way"]})
        if not any(r["x"] == x and r["y"] == y and r["edge"] == edge for r in out[-2:]):
            side, fx, fy = sides[0]                         # no field either side: still a gate for Build
            out.append({"x": x, "y": y, "side": side, "edge": edge, "field_x": fx, "field_y": fy,
                        "kind": g["kind"], "way": g["way"]})
    return out


WAY_REACH_I = 3            # steps either side of a gateway no second gateway goes


def _digest(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


if __name__ == "__main__":
    sys.exit(main())
