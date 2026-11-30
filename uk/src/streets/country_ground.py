"""The countryside's own ground on the finished map: fields by their crop, field margins,
gateway mud, farm tracks (2026-10-29: asset_creator/Tile_creator/src/countryside.py's floors).

    python country_ground.py <knoxmap map dir> [--dry-run]

Run by pavement_surfaces.py, the last ground pass after Build (uk_pipeline.py "surfaces"),
on <map>.bmp - the ground the compile reads - after the pavements' surfaces; on its own for a
test. Every step before reads a field as the grass Generate drew it (LIGHT_GRASS farmland,
MEDIUM_GRASS meadow) and a track as the road graph's DIRT. Colours: pz_colors FIELD_COLOURS,
TWIN_COLOURS, TRACK2_COLOURS; their rules: register.py COUNTRY_RULES. Build makes <map>.bmp afresh,
so this always starts from the unpainted ground (run again on its own output, the rural paths
and the margins beside them can shift by a square).

0. Rural footpaths (soft_path: a footway, path or bridleway with no surface or an unpaved one, out of
   town by the routing's own test): a 1-square strip of worn earth, the paving drawn for it
   (Generate's paved path, the pavement masks' flags) given back to the grass beside; and no
   pavement beside a farm track (TRACK_PAVE_REACH).
1. Tracks (OSM highway=track): the road graph's line where it routed the way (<map>_roadgraph.json;
   a way OS made a service road or more is a road, left alone), else the way moved with the
   roads as Generate moves everything (a way the graph dropped). Its kind from its own tags
   (track_kind: surface first, then tracktype): asphalt a lane, concrete concrete, gravel or
   compacted (grade2) hardcore, grade1 concrete, else the two-rut grass-centre track. Its width
   the width tag's, else TRACK_M; drawn as a few long straight or 45-degree runs (fit_runs), each
   square by the set for its run's direction (x, y, or the 45-degree d1 / d2) and its offset
   across the track (offset_of, quantise), a bend's squares by the bend's own pieces. The graph's DIRT
   left beside a narrower track goes back to grass.
2. Fields (OSM landuse=farmland / meadow, moved as Generate moved them): the crop CROME
   says (area/crome.py: the hexes' majority lucode -> pasture, stubble, plough, rape; no
   CROME, pasture), stubble and plough rows along the field's long axis; an arable field
   (stubble, plough, rape) a MARGIN strip inside its edge.
3. Mud aprons at the field gateways the hedgerow step decides (<map>_field_gateways.json:
   [{"x", "y", "side"}], side the field's side of the gate, N E S W; optional).

4. Tramlines and a headland in each arable field (field_tracks: a tramline every TRAM_EVERY m along
   its long axis, the headland HEADLAND_IN m inside its edge), drawn as the two-rut track over the
   crop; the standing crops go between them.

Never on a building, a road, a pavement, a verge or a parking bay (nothing on the street),
nor on water; only on grass or the graph's track DIRT. A crop, mud or track square under a
tree or bushes keeps its grass (KEEP_GRASS_VEG: those vegetation rules need a grass ground;
the grassy floors take medium grass's, register.py VEG_LIKE).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                 # src: ukpaths, our packages
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from generator import pz_colors as C  # noqa: E402

DATA = os.path.join(ukpaths.UK, "data")
GRASS = (C.DARK_GRASS, C.MEDIUM_GRASS, C.LIGHT_GRASS)
ROAD = (C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.DARK_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE)
TRACK_M = 3.0                # a track with no width tag (the two-rut track's 3 m)
# Rural footpaths (2026-10-31): Generate paves an untagged footway (osm.py classify) and the road
# graph's pavement masks give it flags; out of town a footway, path or bridleway with no surface,
# or an unpaved one, is a worn path - a 1-square strip of earth (DIRT: blends_natural_uk_02, the
# grass blending softly onto it), the paving drawn round it given back to the grass beside.
SOFT_PATHS = ("footway", "path", "bridleway")
UNPAVED = ("unpaved", "dirt", "earth", "ground", "grass", "mud", "compacted", "fine_gravel", "gravel",
           "woodchips", "sand")
PATH_REACH = 3               # squares from a path's line: its paving given back to the grass
PATH_REACH_FIELD = 8         # ...in a field: the road graph's earth strip (7 wide) strays from the OSM line
                             # (user 2026-11-03: bands left beside the worn path at the Greywell star)
ROAD_CLEAR = 2               # ...unless a carriageway is this near (a pavement beside a road stays)
TRACK_PAVE_REACH = 6         # squares from a farm track: the road graph's pavement by it back to grass (its line moved)
PAVINGS = (C.PALE_CONCRETE, C.PAVING, C.FOOTWAY_TARMAC, C.BLOCK_RED, C.BLOCK_BUFF, C.SETTS, C.YORK_STONE)
DIRT_REACH = 4.0             # tiles from a track's drawn line: the graph's DIRT left beside it (narrower, or the line squared), back to grass
MARGIN = 2                   # squares: an arable field's margin strip
NARROW = 20                  # ...1 square in a field narrower than this (its rectangle's short side)
APRON_R = 1.6                # squares: a gateway's mud apron, round a point a square into the field
ARABLE = ("stubble", "plough", "rape")
D45 = math.sqrt(2) / 2
# Vegetation whose rules want a grass ground (Rules.txt condition = a grass colour): trees and
# bushes with grass. A crop, mud or track square with one keeps its grass; with short or long
# grass alone (0 250 0, 0 255 0) it takes the crop, the tufts left out.
KEEP_GRASS_VEG = {(0, 128, 0), (100, 0, 200), (127, 0, 0), (150, 0, 200), (160, 80, 160), (200, 0, 0),
                  (200, 0, 200), (255, 0, 255), (64, 0, 0), (80, 20, 0)}


def _is(img: np.ndarray, colours) -> np.ndarray:
    out = np.zeros(img.shape[:2], bool)
    for c in colours:
        out |= np.all(img == c, axis=-1)
    return out


# ---- tracks ----------------------------------------------------------------------------------------

def track_kind(tags: dict) -> str:
    """'twin' | 'hardcore' | 'concrete' | 'lane' from a track's own tags: its surface first
    (asphalt a lane; concrete; gravel, compacted, hardcore hardcore; dirt, grass, ground the
    two-rut track), else its tracktype (grade1 concrete, grade2 hardcore), else the two-rut track."""
    s = (tags.get("surface") or "").lower()
    if s in ("asphalt", "paved", "tarmac", "chipseal"):
        return "lane"
    if s.startswith("concrete"):
        return "concrete"
    if s in ("gravel", "compacted", "fine_gravel", "pebblestone", "hardcore", "unpaved:gravel"):
        return "hardcore"
    if s:
        return "twin"
    g = (tags.get("tracktype") or "").lower()
    return {"grade1": "concrete", "grade2": "hardcore"}.get(g, "twin")


def track_width(tags: dict, mpt: float = 1.0) -> int:
    """Squares across: the width tag's (m), else TRACK_M; 2 or 3 (the two-rut sets' widths)."""
    try:
        w = float(str(tags.get("width") or "").replace("m", "").split()[0])
    except (ValueError, IndexError):
        w = TRACK_M
    return int(np.clip(round(w / mpt), 2, 3))


def axis_of(dx: float, dy: float) -> str:
    """The nearest of the four runs the sets are drawn for: x, y, d1 (along (1, 1)), d2 (along (1, -1))."""
    a = math.degrees(math.atan2(dy, dx)) % 180
    return min((("x", 0), ("x", 180), ("y", 90), ("d1", 45), ("d2", 135)), key=lambda t: abs(a - t[1]))[0]


def offset_of(axis: str, cx, cy, px, py):
    """A square centre's offset (m, tiles) across a run from its line's point (countryside.twin_rut's)."""
    if axis == "x":
        return cy - py
    if axis == "y":
        return cx - px
    if axis == "d1":
        return ((cx - cy) - (px - py)) * D45
    return ((cx + cy) - (px + py)) * D45


def quantise(axis: str, off, width: int):
    """The set's offset for each raw offset (an array), NaN outside the track: 3 wide -1, 0, 1;
    2 wide -0.5, 0.5; 45 degrees multiples of 0.707, up to 2 (3 wide) or 1 (2 wide) of them."""
    off = np.asarray(off, float)
    if axis in ("x", "y"):
        q = np.round(off) if width % 2 else np.floor(off) + 0.5
        return np.where(np.abs(q) <= (width - 1) / 2 + 1e-6, q, np.nan)
    k = np.round(off / D45)
    return np.where(np.abs(k) <= (2 if width >= 3 else 1), k * D45, np.nan)


def set_colour(kind: str, axis: str, q: float, width: int) -> tuple:
    """The ground colour of a track square: its kind, run and set offset."""
    if kind == "twin":
        return C.TWIN_COLOURS[(axis, round(float(q), 3) + 0.0)]
    if kind == "hardcore":
        return C.TRACK2_COLOURS["hardcore"]
    if kind == "concrete":
        return C.TRACK2_COLOURS["concrete_y" if axis in ("y", "d2") else "concrete_x"]
    if axis in ("x", "y") and width % 2 and abs(q) < 1e-6:
        return C.TRACK2_COLOURS["lane_" + axis]       # the lane's middle, its grass strip
    return C.TRACK2_COLOURS["lane_edge"]


FIT_TOL = 2.0                # tiles: a track's drawn line may stray this far from OSM's (fewer bends)
MIN_RUN = 11                 # squares: the shortest straight or 45-degree run a track is drawn in
SHORT = 5                    # squares: a part of a leg shorter than this is left out (its error carried on;
                             # not on the last leg, which ends where the track does)
BEND_REACH = 1.8             # tiles: a bend's square drawn when its centre is this near the two runs


def _snap(p, width: int) -> tuple:
    """A point on the lattice a track's line runs on: square centres (an odd width: its middle
    square's sets at offset 0), else square corners (an even width: -0.5, 0.5)."""
    if width % 2:
        return (math.floor(p[0]) + 0.5, math.floor(p[1]) + 0.5)
    return (float(round(p[0])), float(round(p[1])))


def fit_runs(pts: list, width: int = 3, tol: float = None, min_run: int = None, inside=None) -> list:
    """A track's line as a few long runs along x, y or 45 degrees, from lattice point to lattice
    point (_snap): OSM's line simplified within FIT_TOL, then each of its legs one axis run and one
    45-degree run - in as many pairs as keep within FIT_TOL of it, but no run under MIN_RUN (a
    gentle 2:1 leg is one long straight run and one long 45-degree run, not a staircase); a part
    under SHORT left out, the leg after starting from where the last ended (the last leg ends
    where the track does). Runs going the same way are joined. tol, min_run: FIT_TOL and MIN_RUN
    unless given (a field's headland: HEADLAND_TOL, HEADLAND_RUN). inside: a polygon the bends
    should fall in (a headland's own field: each pair's corner on its inner side, so a loose fit
    strays into the crop, never out over the margin and the hedge)."""
    from shapely.geometry import LineString
    tol = FIT_TOL if tol is None else tol
    min_run = MIN_RUN if min_run is None else min_run
    if len(pts) > 2:
        pts = list(LineString(pts).simplify(tol).coords)
    out = [_snap(pts[0], width)]
    for m, b in enumerate(pts[1:], 2):
        tx, ty = _snap(b, width)
        last = m == len(pts)
        x, y = out[-1]
        dx, dy = tx - x, ty - y
        ax, ay = abs(dx), abs(dy)
        diag, axis = min(ax, ay), max(ax, ay) - min(ax, ay)
        if diag < SHORT and not last:
            diag = 0
        if axis < SHORT and not last:
            axis = 0
        if not diag and not axis:
            continue
        sx, sy = math.copysign(1, dx), math.copysign(1, dy)
        ux, uy = (sx, 0.0) if ax >= ay else (0.0, sy)                 # the axis run's step
        n = 1
        if diag and axis:
            dev = axis * diag / math.hypot(dx, dy)                     # one pair's bend, off the leg
            n = max(1, min(math.ceil(dev / tol), int(min(axis, diag * math.sqrt(2)) // min_run)))
        for k in range(n):
            a_k = round(axis * (k + 1) / n) - round(axis * k / n)
            d_k = round(diag * (k + 1) / n) - round(diag * k / n)
            first = (("a", a_k), ("d", d_k))
            if inside is not None and a_k and d_k:
                from shapely.geometry import Point
                if not inside.contains(Point(x + ux * a_k, y + uy * a_k)) and \
                        inside.contains(Point(x + sx * d_k, y + sy * d_k)):
                    first = (("d", d_k), ("a", a_k))           # the 45 first: the corner falls inside
            for kind, n_k in first:
                if n_k:
                    x, y = (x + ux * n_k, y + uy * n_k) if kind == "a" else (x + sx * n_k, y + sy * n_k)
                    out.append((x, y))
    merged = out[:2]
    for p in out[2:]:
        a, b = merged[-2], merged[-1]
        d1 = (np.sign(b[0] - a[0]), np.sign(b[1] - a[1]))
        d2 = (np.sign(p[0] - b[0]), np.sign(p[1] - b[1]))
        if d1 == d2:
            merged[-1] = p
        else:
            merged.append(p)
    return merged


def _seg_dist(xx, yy, a, b):
    """Each point's distance to the segment a-b, the clipped foot (px, py), t along it, its length."""
    d = np.subtract(b, a)
    L = float(np.hypot(*d))
    if L < 1e-9:
        return np.hypot(xx - a[0], yy - a[1]), np.full(xx.shape, a[0]), np.full(xx.shape, a[1]), np.zeros(xx.shape), L
    u = d / L
    t = (xx - a[0]) * u[0] + (yy - a[1]) * u[1]
    tc = np.clip(t, 0, L)
    px, py = a[0] + u[0] * tc, a[1] + u[1] * tc
    return np.hypot(xx - px, yy - py), px, py, t, L


def bend_of(a, v, b):
    """(C.CORNER_SETS index, the two unit steps leaving v) for the bend a-v-b, or None (a turn
    the corner pieces do not draw: straight on, 135 degrees, or between the 45s)."""
    r1 = (int(np.sign(a[0] - v[0])), int(np.sign(a[1] - v[1])))
    r2 = (int(np.sign(b[0] - v[0])), int(np.sign(b[1] - v[1])))
    key = tuple(sorted((r1, r2)))
    return (C.CORNER_SETS.index(key), key) if key in C.CORNER_SETS else None


TWIN_SET = set(C.TWIN_COLOURS.values())


def draw_tracks(shape, tracks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a colour a square, where drawn; the drawn mask; each square's distance to the nearest
    track line, drawn or OSM's) for tracks [(points in tiles, kind, width)]. Each track drawn on
    its fit_runs line, each square by the run nearest it (its set by the run's direction and the
    square's offset across it); round a bend of a 3-wide two-rut track, the CORNER_N x CORNER_N
    squares about its vertex by the bend's own pieces (C.CORNER_COLOURS), so the ruts carry on."""
    H, W = shape
    best = np.full((H, W), np.inf)
    near = np.full((H, W), np.inf)
    col = np.zeros((H, W, 3), np.uint8)
    owner = np.full((H, W), -1, np.int32)                       # the track each square was drawn for
    for ti, tr in enumerate(tracks):
        raw, kind, width = tr[:3]
        pts = [tuple(p) for p in raw] if len(tr) > 3 and tr[3] else fit_runs(raw, width)
        R = width / 2 + 1.5
        for line in (raw, pts):                                   # the distance, to either line
            for a, b in zip(line, line[1:]):
                x0, x1 = int(max(0, math.floor(min(a[0], b[0]) - 5))), int(min(W, math.ceil(max(a[0], b[0]) + 5) + 1))
                y0, y1 = int(max(0, math.floor(min(a[1], b[1]) - 5))), int(min(H, math.ceil(max(a[1], b[1]) + 5) + 1))
                if x0 < x1 and y0 < y1:
                    yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
                    sub = near[y0:y1, x0:x1]
                    np.minimum(sub, _seg_dist(xx, yy, a, b)[0], out=sub)
        for k, (a, b) in enumerate(zip(pts, pts[1:])):
            axis = axis_of(b[0] - a[0], b[1] - a[1])
            x0, x1 = int(max(0, math.floor(min(a[0], b[0]) - R))), int(min(W, math.ceil(max(a[0], b[0]) + R) + 1))
            y0, y1 = int(max(0, math.floor(min(a[1], b[1]) - R))), int(min(H, math.ceil(max(a[1], b[1]) + R) + 1))
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
            perp, px, py, t, L = _seg_dist(xx, yy, a, b)
            if L < 1e-6:
                continue
            lo = -0.5 if k else 0.0                                  # joins overlap; a track's ends stop square
            hi = L + (0.5 if k < len(pts) - 2 else 0.0)
            q = quantise(axis, offset_of(axis, xx, yy, px, py), width)
            ok = (t >= lo) & (t <= hi) & ~np.isnan(q) & (perp < best[y0:y1, x0:x1])
            if not ok.any():
                continue
            best[y0:y1, x0:x1][ok] = perp[ok]
            owner[y0:y1, x0:x1][ok] = ti
            for qv in np.unique(q[ok]):
                m = ok & (q == qv)
                col[y0:y1, x0:x1][m] = set_colour(kind, axis, qv, width)
        if kind != "twin" or width != 3:
            continue
        h = C.CORNER_N // 2
        for a, v, b in zip(pts, pts[1:], pts[2:]):
            bend = bend_of(a, v, b)
            if bend is None:
                continue
            c = bend[0]
            vx, vy = int(math.floor(v[0])), int(math.floor(v[1]))
            for j in range(-h, h + 1):
                for i in range(-h, h + 1):
                    x, y = vx + i, vy + j
                    if not (0 <= x < W and 0 <= y < H):
                        continue
                    cx, cy = np.array([[x + 0.5]]), np.array([[y + 0.5]])
                    dist = min(_seg_dist(cx, cy, v, a)[0][0, 0], _seg_dist(cx, cy, v, b)[0][0, 0])
                    if dist <= BEND_REACH and not (owner[y, x] not in (-1, ti) and best[y, x] < dist - 1e-6):
                        col[y, x] = C.CORNER_COLOURS[(c, i, j)]   # (another track's line nearer: its own square)
                        best[y, x] = min(best[y, x], dist)
                        owner[y, x] = ti
                    elif owner[y, x] == ti and tuple(col[y, x]) in TWIN_SET and dist > BEND_REACH:
                        best[y, x] = np.inf                          # this track's straight square past its bend
                        owner[y, x] = -1
    return col, np.isfinite(best), near


def soft_path(tags: dict) -> bool:
    """A footway, path or bridleway a worn earth path: no surface said, or an unpaved one (not a
    pavement or crossing mapped as its own way)."""
    h = (tags.get("highway") or "").lower()
    if h not in SOFT_PATHS:
        return False
    if (tags.get("footway") or tags.get("path") or "").lower() in ("sidewalk", "crossing", "traffic_island"):
        return False
    sfc = (tags.get("surface") or "").lower()
    return not sfc or sfc in UNPAVED


def path_squares(shape, paths) -> np.ndarray:
    """The squares under rural paths' lines [(points in tiles)], one square wide."""
    H, W = shape
    img = Image.new("1", (W, H), 0)
    d = ImageDraw.Draw(img)
    for pts in paths:
        if len(pts) >= 2:
            d.line([tuple(p) for p in pts], fill=1, width=1)
    return four_connected(np.array(img, bool))


def four_connected(m: np.ndarray) -> np.ndarray:
    """A line of squares unbroken edge to edge: each diagonal step gets the square beside it (an
    8-connected line drawn as floors shows as beads joined at their corners)."""
    H, W = m.shape
    p = np.pad(m, 1)
    at = lambda dx, dy: p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]  # noqa: E731
    add = np.zeros_like(m)
    for dy in (-1, 1):
        step = m & at(1, dy) & ~at(1, 0) & ~at(0, dy)              # (x, y) to (x + 1, y + dy), corner to corner
        add[:, 1:] |= step[:, :-1]                                  # its side square (x + 1, y)
    return m | add


# ---- fields ----------------------------------------------------------------------------------------

def long_axis(poly) -> str:
    """'x' or 'y': the run of a field's long side (its minimum rotated rectangle), in tiles."""
    r = poly.minimum_rotated_rectangle
    xs, ys = r.exterior.coords.xy
    e = [(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(2)]
    dx, dy = max(e, key=lambda v: math.hypot(*v))
    return "x" if abs(dx) >= abs(dy) else "y"


def field_axis(poly) -> str:
    """The lattice run (x, y, d1, d2) nearest the long side of the field's minimum-area rectangle:
    its tramlines' way, parallel to its long edges (map directions: x and y run along the iso
    diamond's sides, a 45 up or across the screen)."""
    r = poly.minimum_rotated_rectangle
    xs, ys = r.exterior.coords.xy
    e = [(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(2)]
    return axis_of(*max(e, key=lambda v: math.hypot(*v)))


def short_side(poly) -> float:
    r = poly.minimum_rotated_rectangle
    xs, ys = r.exterior.coords.xy
    return min(math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(2))


def field_floor(surface: str, axis: str) -> str:
    """The FIELD_SETS name for a field's surface and its long axis."""
    return f"{surface}_{axis}" if surface in ("stubble", "plough") else surface


def margins(label: np.ndarray, k: int, width: int) -> np.ndarray:
    """Field k's squares within `width` of its edge (not of the map's edge: no margin along it)."""
    ys, xs = np.nonzero(label == k)
    if not len(ys):
        return np.zeros(label.shape, bool)
    H, W = label.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = label[y0:y1, x0:x1] == k
    # outside the field's box is outside the field (a ring of False), but past the map's edge
    # nothing (the transform sees no background there)
    pad = ((int(y0 > 0), int(y1 < H)), (int(x0 > 0), int(x1 < W)))
    dist = ndimage.distance_transform_edt(np.pad(m, pad))
    dist = dist[pad[0][0]:dist.shape[0] - pad[0][1], pad[1][0]:dist.shape[1] - pad[1][1]]
    out = np.zeros(label.shape, bool)
    out[y0:y1, x0:x1] = m & (dist <= width)
    return out


def recolour(ground: np.ndarray, veg: np.ndarray | None, blocked: np.ndarray, label: np.ndarray, floors: dict,
             arable: set, narrow: set, tracks: list, gateways=(), axes=None, paths=(),
             town=None, building=None, origin=(0, 0)) -> tuple[np.ndarray, dict]:
    """The ground with the countryside painted, and how many squares of each floor.
    label: a field id a square (0 none); floors {id: FIELD_SETS name}; arable: the ids with a
    margin, narrow those with a 1-square one; tracks [(points, kind, width)] in tiles;
    gateways [(x, y, side)]; axes: {arable field id: its long axis (the whole field's, not just
    this map's piece)} - their tramlines and headland (field_tracks), drawn as the tracks are but on
    the crop only; origin: the map's first square on its region's grid (tramlines line up there). paths: rural soft paths' lines (soft_path), worn earth outside `town` (a mask).
    blocked: buildings, the street's squares."""
    H, W = ground.shape[:2]
    ours = _is(ground, C.COUNTRY_COLOURS)
    water = _is(ground, (C.WATER,))
    grass = _is(ground, GRASS)
    dirt = _is(ground, (C.DIRT,))
    free = ~blocked & ~water & ~_is(ground, ROAD)
    keep = _is(veg, KEEP_GRASS_VEG) if veg is not None else np.zeros((H, W), bool)
    building_mask = building
    out = ground.copy()
    tally: dict = {}
    # 0. rural footpaths: the paving Generate and the pavement masks gave them back to the grass,
    # a 1-square strip of worn earth down the line (never beside a carriageway, never in town)
    worn = np.zeros((H, W), bool)
    if paths:
        # out of town, or across a field or meadow whatever the town mask says (2026-11-02 render
        # review: paths through the fields at a town's edge were left paved stone staircases)
        rural = (~town | (label > 0)) if town is not None else np.ones((H, W), bool)
        line = path_squares((H, W), paths) & rural & ~water & ~_is(ground, ROAD)
        if line.any():
            road = _is(ground, ROAD)
            road_near = ndimage.distance_transform_edt(~road) <= ROAD_CLEAR if road.any() else np.zeros((H, W), bool)
            d_line = ndimage.distance_transform_edt(~line)
            reach = (d_line <= PATH_REACH) | ((d_line <= PATH_REACH_FIELD) & (label > 0))
            paved = (_is(ground, PAVINGS) | dirt) & reach & rural & ~road_near   # (Generate's dirt path, 2.5 m: one square too)
            if building_mask is not None:
                paved &= ~building_mask
                line &= ~building_mask
            fieldc = _is(ground, C.FIELD_COLOURS.values())             # (ground painted by a run before)
            # where Generate drew the path (its paving or earth, 2-3 squares wide), its middle (the
            # ridge of the distance in from its edges); elsewhere the OSM line itself (moved, it
            # can stray a square or two from Generate's own drawing)
            d_in = ndimage.distance_transform_edt(paved)
            ridge = paved & (d_in >= ndimage.maximum_filter(d_in, size=3) - 1e-6)
            ridge = four_connected(ridge & reach)
            old = ndimage.binary_dilation(paved, iterations=PATH_REACH)   # (the line beside it: the drawing wins)
            worn = (ridge | (line & ~old)) & ~road_near & (paved | grass | dirt | fieldc)
            back = paved & ~worn
            green = (grass | fieldc) & ~back
            if back.any() and green.any():
                _d, (iy, ix) = ndimage.distance_transform_edt(~green, return_indices=True)
                out[back] = ground[iy[back], ix[back]]
                grass = grass | back
            out[worn] = C.DIRT
            grass &= ~worn
            dirt = (dirt | worn) & ~back
            blocked = blocked & ~(back | worn)                    # a pavement mask out there was the path's
            free = ~blocked & ~water & ~_is(ground, ROAD)
            tally["rural path squares"] = int(worn.sum())
            tally["path paving to grass"] = int(back.sum())
    # 1. tracks
    tcol, tmask, near = draw_tracks((H, W), tracks) if tracks else \
        (np.zeros((H, W, 3), np.uint8), np.zeros((H, W), bool), np.full((H, W), np.inf))
    tmask &= free & (grass | dirt | ours)
    # the graph's DIRT beside a narrower track: grass again (a field's, or its neighbour's grass)
    spare = free & dirt & ~tmask & ~worn & (near <= DIRT_REACH)
    # ...and in a field, the graph's DIRT on no track's line and no path's (a strip drawn for a way
    # whose line we no longer have: user 2026-11-03, bands across the crops at the Greywell star)
    spare |= free & dirt & ~tmask & ~worn & (label > 0) & (near > DIRT_REACH) & \
        ~ndimage.binary_dilation(worn, iterations=PATH_REACH_FIELD)
    green = grass & ~spare
    if spare.any() and green.any():
        _d, (iy, ix) = ndimage.distance_transform_edt(~green, return_indices=True)
        out[spare] = ground[iy[spare], ix[spare]]
        grass = grass | spare
    tally["track dirt to grass"] = int(spare.sum())
    paint_t = tmask & ~(keep & grass)
    out[paint_t] = tcol[paint_t]
    # ...and no pavement beside a farm track (the road graph's pavement masks drew one by the
    # Hatchwood House lane, 2026-10-31): paving within PATH_REACH of a track and clear of every
    # carriageway goes back to the grass beside it
    if tmask.any():
        road = _is(ground, ROAD)
        road_near = ndimage.distance_transform_edt(~road) <= ROAD_CLEAR if road.any() else np.zeros((H, W), bool)
        by = _is(out, PAVINGS) & (ndimage.distance_transform_edt(~tmask) <= TRACK_PAVE_REACH) & ~road_near & ~tmask
        if building is not None:
            by &= ~building
        green = grass & ~by
        if by.any() and green.any():
            _d, (iy, ix) = ndimage.distance_transform_edt(~green, return_indices=True)
            out[by] = out[iy[by], ix[by]]
            grass = grass | by
            blocked = blocked & ~by
            free = ~blocked & ~water & ~_is(ground, ROAD)
        tally["track pavement to grass"] = int(by.sum())
    # 2. fields
    field = (label > 0) & free & (grass | ours) & ~tmask & ~worn
    lab = np.where(field, label, 0)
    # the margins from the field with its footpaths in (render review 2026-11-02: a path across the
    # crop had a field margin down both sides, a grass band 3 squares wide or more)
    lab_m = np.where(field | (worn & (label > 0)), label, 0)
    margin = np.zeros((H, W), bool)
    for k in sorted(arable):
        margin |= margins(lab_m, k, 1 if k in narrow else MARGIN)
    margin &= field
    by_floor = {}
    for k, name in floors.items():
        by_floor.setdefault(name, []).append(k)
    for name, ks in by_floor.items():
        m = np.isin(lab, ks) & ~margin
        if name != "pasture":
            m &= ~keep
        out[m] = C.FIELD_COLOURS[name]
    out[margin] = C.FIELD_COLOURS["margin"]
    # 3. gateway mud, a square into the field
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    step = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
    for x, y, side in gateways:
        dx, dy = step.get(str(side or "").upper()[:1], (0, 0))
        cx, cy = x + 0.5 + dx, y + 0.5 + dy
        y0, y1, x0, x1 = (max(0, int(cy - 3)), min(H, int(cy + 4)), max(0, int(cx - 3)), min(W, int(cx + 4)))
        if y0 >= y1 or x0 >= x1:
            continue
        d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy)
        m = (d <= APRON_R) & field[y0:y1, x0:x1] & ~keep[y0:y1, x0:x1]
        out[y0:y1, x0:x1][m] = C.FIELD_COLOURS["mud"]
    # 4. tramlines and headlands: the two-rut track's own pieces, on the crop only (not its
    # margin, a gateway's mud, a track, or under a tree)
    ftracks = []
    for k, ax in (axes or {}).items():
        poly = region_polygon(lab == k)                         # the field as painted, on this map
        if poly is not None:
            ftracks += field_tracks(poly, ax or field_axis(poly), origin)
    if ftracks:
        fcol, fmask, _near = draw_tracks((H, W), ftracks)
        crop = _is(out, [C.FIELD_COLOURS[n] for n in C.FIELD_SETS if n.startswith(ARABLE)])
        m = fmask & crop & field & ~keep
        out[m] = fcol[m]
        tally["tramline squares"] = int(m.sum())
    for name, c in C.FIELD_COLOURS.items():
        n = int(_is(out, (c,)).sum())
        if n:
            tally[name] = n
    for key, c in C.TWIN_COLOURS.items():
        n = int(_is(out, (c,)).sum())
        if n:
            tally[f"twin {key[0]} {key[1]:+.3f}"] = n
    for name, c in C.TRACK2_COLOURS.items():
        n = int(_is(out, (c,)).sum())
        if n:
            tally[name] = n
    tally["twin bends"] = int(_is(out, C.CORNER_COLOURS.values()).sum())
    return out, tally


# ---- tramlines -------------------------------------------------------------------------------------
# The tractor's tracks in an arable field (the user's aerial photo, look only): a tramline every
# TRAM_EVERY m along the field's long axis (x, y or a 45, on the lattice) and a headland track round
# it HEADLAND_IN m inside its edge, the tramlines running up to it - each the two-rut track, drawn
# with the farm tracks' own sets and bend pieces (user, 2026-10-31: one look).
TRAM_EVERY = 24              # m between tramlines (cereals and rape)
HEADLAND_IN = 8              # m from the field's edge to the headland track's middle
TRAM_STOP = 2.5              # m: a tramline stops this short of the headland's middle (their edges meet)
HEADLAND_TOL = 20.0          # m: the headland may stray this far in from the field's shrunk edge (an edge between x and
                             # a 45 has no set of its own: a long run of each, the bend inside the field)...
HEADLAND_RUN = 40            # squares: ...for runs no shorter than this (long straight and 45 runs)
TURN_RUN = 12                # squares a tramline's turn runs along the headland


def region_polygon(mask: np.ndarray):
    """A field as painted (a mask of its squares) as one polygon in tiles: its rows' runs as boxes,
    joined; the largest piece; None when empty."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    ys = np.nonzero(mask.any(axis=1))[0]
    boxes = []
    for y in ys:
        row = np.concatenate([[False], mask[y], [False]])
        d = np.diff(row.astype(np.int8))
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            boxes.append(box(a, y, b, y + 1))
    if not boxes:
        return None
    u = unary_union(boxes)
    return max(getattr(u, "geoms", [u]), key=lambda g: g.area)


def field_tracks(poly, axis: str, origin=(0, 0)) -> list:
    """[(points, "twin", 3, True)], fitted: a field's headland track (the field shrunk by
    HEADLAND_IN, as a ring from mid-way along its longest side, fit_runs at HEADLAND_TOL and
    HEADLAND_RUN: long straight and 45-degree runs, bends at its corners) and its tramlines along
    `axis`, TRAM_EVERY apart on the region's grid (origin: the map's first square on it, so a
    field across two maps' seam has its tramlines line up - KnoxMap UK 2026-11-02), each running to the headland and turning
    into it at both ends (TURN_RUN along it: a bend piece, not a dead end). In tiles, on the
    lattice (square centres)."""
    from shapely.geometry import LineString, Polygon
    inner = poly.buffer(-HEADLAND_IN, join_style=2)
    parts = [g for g in getattr(inner, "geoms", [inner]) if not g.is_empty and g.area > 4 * MIN_RUN ** 2]
    out = []
    step = 1.0 if axis in ("x", "y") else D45
    every = int(round(TRAM_EVERY / step))
    ox, oy = origin
    for g in parts:
        ring = list(g.exterior.coords)[:-1]
        k = max(range(len(ring)), key=lambda i: math.dist(ring[i], ring[(i + 1) % len(ring)]))
        a, b = ring[k], ring[(k + 1) % len(ring)]
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        loop = fit_runs([mid] + ring[k + 1:] + ring[:k + 1] + [mid], 3, HEADLAND_TOL, HEADLAND_RUN, inside=g)
        if len(loop) < 4 or loop[0] != loop[-1]:
            continue
        out.append((loop, "twin", 3, True))
        head = Polygon(loop)
        if not head.is_valid:
            head = head.buffer(0)
        if head.is_empty:
            continue
        hl = LineString(loop)
        x0, y0, x1, y1 = head.bounds
        span = int(x1 - x0 + y1 - y0) + 4
        if axis == "x":
            s0 = -oy
            lines = [LineString([(x0 - 2, j + 0.5), (x1 + 2, j + 0.5)])
                     for j in range(math.floor(y0), math.ceil(y1)) if (j - s0) % every == 0]
        elif axis == "y":
            s0 = -ox
            lines = [LineString([(i + 0.5, y0 - 2), (i + 0.5, y1 + 2)])
                     for i in range(math.floor(x0), math.ceil(x1)) if (i - s0) % every == 0]
        elif axis == "d1":                                     # x - y = q through square centres
            s0 = oy - ox
            t0 = math.floor(min(x0, y0)) - span
            lines = [LineString([(t0 + q + 0.5, t0 + 0.5), (t0 + 3 * span + q + 0.5, t0 + 3 * span + 0.5)])
                     for q in range(math.floor(x0 - y1) - 1, math.ceil(x1 - y0) + 1) if (q - s0) % every == 0]
        else:                                                  # d2: x + y = q + 1 through square centres
            s0 = -ox - oy
            t0 = math.floor(x0) - 2
            lines = [LineString([(t0 + 0.5, q - t0 + 0.5), (t0 + span + 0.5, q - t0 - span + 0.5)])
                     for q in range(math.floor(x0 + y0) - 1, math.ceil(x1 + y1) + 1) if (q - s0) % every == 0]
        for ln in lines:
            cut = ln.intersection(head)
            for piece in getattr(cut, "geoms", [cut]):
                if piece.is_empty or piece.geom_type != "LineString" or piece.length < MIN_RUN:
                    continue
                if piece.interpolate(0.5, normalized=True).distance(hl) < TRAM_EVERY / 3:
                    continue                                   # one running close along the headland: left out
                p, q = _on_line(piece.coords[0], ln), _on_line(piece.coords[-1], ln)
                pts = [p, q]
                tail = _turn(q, p, loop)
                if tail:
                    pts.append(tail)
                lead = _turn(p, q, loop)
                if lead:
                    pts.insert(0, lead)
                out.append((pts, "twin", 3, True))
    return out


def _turn(v, came, loop):
    """Where a tramline arriving at v (from `came`) turns along the headland `loop`: TURN_RUN
    squares along the headland run v lies on, the way that turns it least (45 or 90 degrees: a
    bend piece); None when v is on no run of it."""
    tx, ty = np.sign(v[0] - came[0]), np.sign(v[1] - came[1])
    for a, b in zip(loop, loop[1:]):
        hx, hy = np.sign(b[0] - a[0]), np.sign(b[1] - a[1])
        rx, ry = v[0] - a[0], v[1] - a[1]
        if abs(rx * hy - ry * hx) > 1e-6:
            continue                                           # not on this run's line
        t = (rx * hx + ry * hy) / (hx * hx + hy * hy)
        L = ((b[0] - a[0]) * hx + (b[1] - a[1]) * hy) / (hx * hx + hy * hy)
        if not (-1e-6 <= t <= L + 1e-6):
            continue
        # the way along it nearer the tramline's own (the smaller turn), as far as the run goes
        sgn = 1 if tx * hx + ty * hy >= 0 else -1
        room = (L - t) if sgn > 0 else t
        n = int(min(TURN_RUN, room))
        if n < 3:
            sgn, room = -sgn, (t if sgn > 0 else L - t)
            n = int(min(TURN_RUN, room))
        if n < 3:
            return None
        return (float(v[0] + sgn * hx * n), float(v[1] + sgn * hy * n))
    return None


def _on_line(p, ln) -> tuple:
    """The square centre on the lattice line `ln` (axis or 45, through square centres) nearest p."""
    (ax, ay), (bx, by) = ln.coords[0], ln.coords[-1]
    dx, dy = np.sign(bx - ax), np.sign(by - ay)
    n = round(((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy))
    return (float(ax + n * dx), float(ay + n * dy))


# ---- the map's data ---------------------------------------------------------------------------------

def area_dir(map_dir: str) -> str | None:
    """The map's area data folder (uk.json "area": data/<area>), or None."""
    p = os.path.join(map_dir, "uk.json")
    if not os.path.exists(p):
        return None
    a = json.load(open(p, encoding="utf-8")).get("area")
    if not a:
        return None
    return a if os.path.isabs(a) and os.path.isdir(a) else os.path.join(DATA, a)


def _rings(f) -> list:
    """A field's outer rings [(lat, lon)...]: a closed way, or a relation's outer ways."""
    g = f.geometry
    if f.kind == "way":
        return [g] if len(g) >= 4 else []
    if g and isinstance(g[0], (list, tuple)) and g[0] and isinstance(g[0][0], (list, tuple)):
        return [r for r in g if len(r) >= 4]
    return [g] if len(g) >= 4 else []


def map_inputs(map_dir: str, ground: np.ndarray) -> dict:
    """recolour's inputs for a KnoxMap UK map: fields, their floors, tracks, gateways, blocked."""
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    from pyproj import Transformer
    from generator import octilinear, osm
    from generator.rendering.projection import Projector
    from area import crome
    name = os.path.basename(os.path.normpath(map_dir))
    H, W = ground.shape[:2]
    info = json.load(open(os.path.join(map_dir, f"{name}_info.json"), encoding="utf-8"))
    b = info["bbox"]
    proj = Projector.build(b["south"], b["west"], b["north"], b["east"], info["meters_per_tile"],
                           info.get("rotation") or 0.0, warp=info.get("warp"))
    mpt = info["meters_per_tile"]
    rg_path = os.path.join(map_dir, f"{name}_roadgraph.json")
    rg = json.load(open(rg_path, encoding="utf-8")) if os.path.exists(rg_path) else {}
    shift = rg.get("shift") or []
    if shift:
        move = octilinear.displacement([(np.array(proj.to_px(a, c)), np.subtract(proj.to_px(e, f), proj.to_px(a, c)))
                                        for a, c, e, f in shift], proj)
        to_px = lambda la, lo: proj.to_px(*move(la, lo))  # noqa: E731
    else:
        to_px = proj.to_px
    feats = osm.load_cache(os.path.join(map_dir, info["osm_cache"]), tuple(info["osm_bbox"]), filters=None) or []
    # tracks
    ways, drop = rg.get("ways") or {}, set(rg.get("drop") or [])
    tracks, tally = [], {"tracks": 0}
    for f in feats:
        if f.kind != "way" or (f.tags.get("highway") or "").lower() != "track" or len(f.geometry) < 2:
            continue
        w = ways.get(str(f.osm_id))
        if w is not None:
            if (w.get("tags") or {}).get("highway", "track") != "track":
                continue                                   # OS made it a road: the graph drew it so
            pts = [proj.to_px(la, lo) for la, lo in w["geometry"]]
        elif not rg or f.osm_id in drop:
            pts = [to_px(la, lo) for la, lo in f.geometry]
        else:
            continue
        if not any(0 <= x < W and 0 <= y < H for x, y in pts):
            continue
        tracks.append((pts, track_kind(f.tags), track_width(f.tags, mpt)))
        tally["tracks"] += 1
    # fields, the largest drawn first (a field inside another wins)
    hexes = crome.load(area_dir(map_dir) or "")
    tree = STRtree([h for h, _c in hexes]) if hexes else None
    bng = Transformer.from_crs(4326, 27700, always_xy=True).transform
    fields = []
    for f in feats:
        lu = (f.tags.get("landuse") or "").lower()
        if lu not in ("farmland", "meadow"):
            continue
        for ring in _rings(f):
            px = Polygon([to_px(la, lo) for la, lo in ring])
            if not px.is_valid:
                px = px.buffer(0)
            if px.is_empty or px.area < 4 or not px.intersects(Polygon([(0, 0), (W, 0), (W, H), (0, H)])):
                continue
            real = Polygon([bng(lo, la) for la, lo in ring])
            real = real if real.is_valid else real.buffer(0)
            code = crome.majority(real, hexes, tree) if hexes else None
            fields.append((px.area, px, f.osm_id, lu, code))
    fields.sort(key=lambda r: -r[0])
    img = Image.new("I", (W, H), 0)
    d = ImageDraw.Draw(img)
    floors, arable, narrow, crops, axes = {}, set(), set(), {}, {}
    for k, (_a, px, oid, lu, code) in enumerate(fields, 1):
        geoms = [px] if px.geom_type == "Polygon" else list(getattr(px, "geoms", []))
        for g in geoms:
            d.polygon(list(g.exterior.coords), fill=k)
        surface = crome.surface_of(code)
        floors[k] = field_floor(surface, long_axis(px))
        if surface in ARABLE:
            axes[k] = field_axis(px)
        crops[k] = (oid, lu, code, floors[k])
        if surface in ARABLE:
            arable.add(k)
            if short_side(px) < NARROW:
                narrow.add(k)
    label = np.array(img, np.int32)
    # gateways: the hedgerow step's file
    gateways = []
    gp = os.path.join(map_dir, f"{name}_field_gateways.json")
    if os.path.exists(gp):
        g = json.load(open(gp, encoding="utf-8"))
        for r in (g.get("gateways", []) if isinstance(g, dict) else g):
            gateways.append((int(r["x"]), int(r["y"]), r.get("side")))
    # blocked: buildings and the street's own squares
    blocked = np.zeros((H, W), bool)
    rs = os.path.join(map_dir, f"{name}_roadside.npz")
    if os.path.exists(rs):
        with np.load(rs) as z:
            for k in ("verge", "pavement", "parking"):
                if k in z.files:
                    a = z[k][:H, :W].astype(bool)
                    blocked[:a.shape[0], :a.shape[1]] |= a
    plots = os.path.join(map_dir, f"{name}_plots.npz")
    if os.path.exists(plots):
        with np.load(plots) as z:
            if "building" in z.files:
                a = z["building"][:H, :W].astype(bool)
                blocked[:a.shape[0], :a.shape[1]] |= a
    # rural soft paths (soft_path), moved with the roads as Generate drew them; the town (the
    # routing's own test: roadgraph/run.town_mask, near a building)
    paths = [[to_px(la, lo) for la, lo in f.geometry] for f in feats
             if f.kind == "way" and len(f.geometry) >= 2 and soft_path(f.tags)]
    from roadgraph.run import town_mask
    town = town_mask(map_dir, proj, H, W)
    building = None
    if os.path.exists(plots):
        with np.load(plots) as z:
            if "building" in z.files:
                building = np.zeros((H, W), bool)
                a = z["building"][:H, :W].astype(bool)
                building[:a.shape[0], :a.shape[1]] = a
    tally.update({"fields": len(fields), "fields with CROME": sum(1 for r in fields if r[4]),
                  "gateways": len(gateways), "crome": hexes is not None})
    cells = (info.get("warp") or {}).get("cells")             # a map cut from a region (cut_maps.py)
    origin = (int(cells[0]) * 300, int(cells[1]) * 300) if cells else (0, 0)
    return {"label": label, "floors": floors, "arable": arable, "narrow": narrow, "tracks": tracks, "axes": axes,
            "origin": origin, "paths": paths, "town": town, "building": building,
            "gateways": gateways, "blocked": blocked, "tally": tally, "crops": crops}


def paint_map(map_dir: str, ground: np.ndarray) -> tuple[np.ndarray, dict]:
    """The countryside painted onto a map's ground (<map>.bmp as an array), and the tallies."""
    name = os.path.basename(os.path.normpath(map_dir))
    vp = os.path.join(map_dir, f"{name}_veg.bmp")
    veg = np.array(Image.open(vp).convert("RGB")) if os.path.exists(vp) else None
    inp = map_inputs(map_dir, ground)
    out, tally = recolour(ground, veg, inp["blocked"], inp["label"], inp["floors"], inp["arable"], inp["narrow"],
                          inp["tracks"], inp["gateways"], inp["axes"], inp["paths"], inp["town"], inp["building"],
                          inp["origin"])
    return out, {**inp["tally"], **tally, "crops": inp["crops"]}


def main() -> int:
    map_dir = sys.argv[1]
    name = os.path.basename(os.path.normpath(map_dir))
    bmp = os.path.join(map_dir, f"{name}.bmp")
    ground = np.array(Image.open(bmp).convert("RGB"))
    out, tally = paint_map(map_dir, ground)
    crops = tally.pop("crops")
    print("countryside ground painted (squares):", tally)
    for k, (oid, lu, code, floor) in sorted(crops.items()):
        print(f"  field {k}: way {oid} {lu} CROME {code or '-'} -> {floor}")
    if "--dry-run" not in sys.argv:
        Image.fromarray(out).save(bmp + ".tmp", format="BMP")
        os.replace(bmp + ".tmp", bmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
