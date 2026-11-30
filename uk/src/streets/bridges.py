"""Road bridges over water: the deck as a street, nothing else on the river round it
(LOG 2026-10-24 #W15).

On a road-graph map the hand-over paints the graph's carriageway across a
river but keeps the road's verge and pavement off the water
(roadgraph/handover.repaint: `keep = ~road & ~water`), and what OpenStreetMap
maps of a bridge besides its road stays where the bridge really is while the
road is routed square: the piers (holes in the river's multipolygon) were
painted as land, so grass with trees and bushes on the river; a footway area
or cycle track on the real line a paved strip on the water, and a plot with
hedges on it; the parapet walls stood on the water off the deck, and where
one crossed the routed road kerbs.py dropped it (principle 15), so a wall
along one side only. Westminster Bridge had all of it.

kerbs.py calls lay() on its ground before kerbing:

1. The bridges: ways of a road class (roadgraph/network.CLASSES) tagged
   bridge (not "no"), drawn where the road graph routed them
   (<map>_roadgraph.json), with water beside at least WET_MIN squares of
   that line.
2. Round each, its corridor: the routed line and the real one (as Generate
   moved it, octilinear.displacement) REACH_TILES to each side, ends square.
   Land there too thin to hold a disc THIN_R across (with the carriageway
   taken out) is in the river - a pier, a strip on the real line, a plot on
   it - and is water again: a thin bit of at least JUNK_MIN squares touching
   the wide bank along at most 1 / CONTACT_SHARE of its squares (a bank's
   corner beside the abutment is smaller, or meets the bank along its width).
   A pier or footbridge mapped in its own right (man_made=pier, a path tagged
   bridge the hand-over kept) stays.
3. The deck: the carriageway as routed, and on each side with a pavement
   (as the hand-over decided that road's sides, roadside.decide) a pavement
   over the water as wide as that side's pavement, verge and bays together
   (no grass on a deck), out from the carriageway; a side with no pavement
   gets none (its verge stays off the water). In town as on land (the town
   mask judged at the bridge's ends). Kerbed by kerbs.py like any pavement.
4. Parapets: generator/structures.py's black metal railing, as on every
   other bridge over water and every lifted deck, along each edge of the deck
   that meets water (rails()); Generate's railings in the corridor, laid for
   the deck as Generate drew it, come off (drop_old_rails()).
5. Boundaries (fences, walls, hedges, any source) standing on the water or
   the deck there are set aside (set_aside()).

blocks.py also refuses a LiDAR-only shape standing on a road bridge's deck
(Decks: the LiDAR sees the deck and its parapets as a building - a "works"
shed on Lambeth Bridge).
"""
from __future__ import annotations

import json
import math
import os
import pickle
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.ops
from scipy import ndimage
from shapely.geometry import LineString
from shapely.ops import linemerge

REACH_TILES = 16      # each side of a bridge's lines (Westminster Bridge's piers run 15 out from its middle)
THIN_R = 4            # land not holding a disc of this radius (9 squares across) is thin (piers 6-7 wide)
JUNK_MIN = 10         # squares: a thin bit smaller than this is a bank's corner, left as it is
CONTACT_SHARE = 6     # a thin bit is in the river if it meets the wide bank along at most 1/6 of its squares
WATER_SHARE = 4       # ... and the water along at least 1/4 of them (not an island between two roads)
PAIR_TILES = 5        # past each of two side-by-side runs' carriageways: the water between them is deck
GAP_R = 2             # water in the deck's band narrower than a disc this radius (5 across) is deck
WET_MIN = 4           # squares of the routed line with water beside, for a bridge over water
# KnoxMap UK (2026-11-02, render review): a road over water OSM did not tag as a bridge (London
# Road over the Basingstoke Canal) is one where it crosses - water on both sides past the
# carriageway for CROSS_MIN squares - and a stream in a culvert under a road (tunnel=culvert/yes)
# gets a parapet each side of the carriageway, as long as the stream is wide and a square past it.
CROSS_MIN = 2
CROSS_PAD = 3         # squares of road each end of an inferred crossing, in its bridge
CULVERT_TAGS = ("culvert", "yes")
CULVERT_WATERWAYS = ("river", "stream", "canal", "ditch", "drain", "brook")
WET_SIDE = 3          # ... beside: this many squares past the carriageway's edge
PROTECT_TILES = 2     # round a pier or footbridge mapped in its own right
PATHS = {"footway", "cycleway", "path", "bridleway", "pedestrian", "steps"}   # path bridges (Decks)
DECK_M = 3.0          # metres each side of a road bridge's carriageway that are its deck (blocks.py, LiDAR)


@dataclass
class Result:
    corridor: np.ndarray            # (H, W) bool: round the bridges over water
    deck: np.ndarray                # their carriageway and pavements
    pave: np.ndarray                # pavement laid over the water here
    wet: np.ndarray                 # land made water again here
    water: np.ndarray               # water after
    rails: list = field(default_factory=list)   # [x, y, 0, "Furniture", tile]
    bridges: int = 0
    ways: list = field(default_factory=list)


def _px(proj, geometry, move=None):
    return [proj.to_px(*(move(la, lo) if move else (la, lo))) for la, lo in geometry]


def _fill(mask, geom, H, W):
    """Squares whose middle lies in `geom`, set in `mask`."""
    if geom.is_empty:
        return
    x0, y0, x1, y1 = geom.bounds
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    x1, y1 = min(W - 1, int(np.ceil(x1))), min(H - 1, int(np.ceil(y1)))
    if x1 < x0 or y1 < y0:
        return
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    mask[y0:y1 + 1, x0:x1 + 1] |= shapely.contains_xy(geom, xs + 0.5, ys + 0.5)


def _is_colour(img, colours):
    out = np.zeros(img.shape[:2], bool)
    for c in colours:
        out |= np.all(img == c, axis=-1)
    return out


def _wet(line: LineString, half: float, water: np.ndarray, street: np.ndarray | None = None) -> int:
    """Squares along `line` with water within its half width + WET_SIDE: a third of the
    window's squares that are not street (the road's own carriageway and pavements fill
    most of it: Swan Bridge, a canal 8 wide under a road 12 wide with its pavements, read
    as dry when the whole window was counted)."""
    H, W = water.shape
    r = int(half + WET_SIDE)
    n = 0
    for t in np.arange(0.0, line.length + 0.5, 1.0):
        p = line.interpolate(min(t, line.length))
        x, y = int(p.x), int(p.y)
        if 0 <= x < W and 0 <= y < H:
            win = water[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            if street is not None:
                off = ~street[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
                n += bool(off.any() and win[off].mean() > 0.3)
            else:
                n += bool(win.mean() > 0.3)
    return n


def road_bridges(feats, classes) -> list:
    """OSM ways of a road class tagged bridge (and not a tunnel)."""
    return [f for f in feats if f.kind == "way" and len(f.geometry) >= 2
            and (f.tags.get("highway") or "").lower() in classes
            and f.tags.get("bridge") not in (None, "no")]


def _crossings(line: LineString, half: float, water: np.ndarray) -> list:
    """Stretches of `line` over water: water on both sides beyond the carriageway (left and
    right, half + 1 to half + 3 squares out) for CROSS_MIN squares or more; each as a sub-line
    on along the squares with water on either side (water crossing the road at a slant meets
    one side first: user 2026-11-03, the canal's east edge with no railing), then CROSS_PAD
    squares longer each end."""
    H, W = water.shape
    hits, either = [], []
    L = line.length
    for t in np.arange(0.0, L + 0.5, 1.0):
        a = line.interpolate(max(0.0, t - 0.5))
        b = line.interpolate(min(L, t + 0.5))
        dx, dy = b.x - a.x, b.y - a.y
        n = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / n, dx / n
        p = line.interpolate(min(t, L))
        both, any_ = True, False
        for sgn in (1, -1):
            wet = False
            for r in (half + 1, half + 2, half + 3):
                x, y = int(p.x + sgn * nx * r), int(p.y + sgn * ny * r)
                if 0 <= x < W and 0 <= y < H and water[y, x]:
                    wet = True
                    break
            both &= wet
            any_ |= wet
        hits.append(both)
        either.append(any_)
    out, k = [], 0
    while k < len(hits):
        if hits[k]:
            j = k
            while j + 1 < len(hits) and hits[j + 1]:
                j += 1
            if j - k + 1 >= CROSS_MIN:
                k0, j0 = k, j
                while k0 > 0 and either[k0 - 1]:
                    k0 -= 1
                while j0 + 1 < len(either) and either[j0 + 1]:
                    j0 += 1
                out.append(shapely.ops.substring(line, max(0.0, k0 - CROSS_PAD), min(L, j0 + CROSS_PAD)))
            k = j + 1
        else:
            k += 1
    return out


def culvert_rails(feats, graph, proj, move, road: np.ndarray, classes) -> list:
    """Parapets where a stream in a culvert (tunnel=culvert/yes) passes under a routed road:
    along both edges of the carriageway, square to the axis the road runs nearest, as long as
    the stream is wide and a square past it each side (3 at least)."""
    from generator.structures import RAIL_N, RAIL_W
    H, W = road.shape
    roads = []
    for f in feats:
        if f.kind == "way" and (f.tags.get("highway") or "").lower() in classes:
            g = graph["ways"].get(str(f.osm_id))
            if g and len(g["geometry"]) >= 2:
                roads.append(LineString(_px(proj, g["geometry"])))
    if not roads:
        return []
    tree = shapely.STRtree(roads)
    out = []
    for f in feats:
        t = f.tags
        if f.kind != "way" or len(f.geometry) < 2 or t.get("tunnel") not in CULVERT_TAGS                 or t.get("waterway") not in CULVERT_WATERWAYS:
            continue
        stream = LineString(_px(proj, f.geometry, move))
        try:
            wide = float(str(t.get("width", "1")).split()[0].rstrip("m"))
        except ValueError:
            wide = 1.0
        span = max(3, int(round(wide / proj.meters_per_tile)) + 2)
        for i in tree.query(stream.buffer(2)):
            x = stream.intersection(roads[int(i)].buffer(1.5))
            if x.is_empty:
                continue
            c = x.centroid
            line = roads[int(i)]
            s = line.project(c)
            a, b = line.interpolate(max(0, s - 2)), line.interpolate(min(line.length, s + 2))
            along_x = abs(b.x - a.x) >= abs(b.y - a.y)          # the road runs nearer east-west
            cx, cy = int(c.x), int(c.y)
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            for k in range(-(span // 2), span - span // 2):
                if along_x:
                    x0 = cx + k
                    if not (0 <= x0 < W):
                        continue
                    col = road[:, x0]
                    y_top = y_bot = cy
                    while y_top - 1 >= 0 and col[y_top - 1]:
                        y_top -= 1
                    while y_bot + 1 < H and col[y_bot + 1]:
                        y_bot += 1
                    if not col[cy]:
                        continue
                    out.append([x0, y_top, 0, "Furniture", RAIL_N])           # its north edge
                    if y_bot + 1 < H:
                        out.append([x0, y_bot + 1, 0, "Furniture", RAIL_N])   # its south edge
                else:
                    y0 = cy + k
                    if not (0 <= y0 < H):
                        continue
                    row = road[y0, :]
                    x_l = x_r = cx
                    while x_l - 1 >= 0 and row[x_l - 1]:
                        x_l -= 1
                    while x_r + 1 < W and row[x_r + 1]:
                        x_r += 1
                    if not row[cx]:
                        continue
                    out.append([x_l, y0, 0, "Furniture", RAIL_W])
                    if x_r + 1 < W:
                        out.append([x_r + 1, y0, 0, "Furniture", RAIL_W])
    return out


def lay(map_dir: str, ground: np.ndarray, buildings, road_colours, pave_colour, water_colour,
        log=print) -> Result | None:
    """The decks of the road bridges over water laid on `ground` (changed in
    place), the river round them cleared; None on a map without a road graph."""
    from generator import octilinear, osm
    from roadgraph import network, roadside
    name = os.path.basename(os.path.normpath(map_dir))
    gpath = os.path.join(map_dir, f"{name}_roadgraph.json")
    spath = os.path.join(map_dir, f"{name}_roadgraph_state.pkl")
    if not (os.path.exists(gpath) and os.path.exists(spath)):
        return None
    graph = json.load(open(gpath, encoding="utf-8"))
    info, proj = network.projector(map_dir)
    feats = osm.load_cache(os.path.join(map_dir, info["osm_cache"]), tuple(info["osm_bbox"])) or []
    H, W = ground.shape[:2]
    water = _is_colour(ground, (water_colour,))
    street_c = tuple(road_colours) + (pave_colour,)
    road = _is_colour(ground, road_colours)
    built = buildings[:H, :W] if buildings is not None else np.zeros((H, W), bool)
    move = octilinear.displacement([(np.array(proj.to_px(a, b)), np.subtract(proj.to_px(c, d), proj.to_px(a, b)))
                                    for a, b, c, d in graph.get("shift", [])], proj)

    # A bridge is often several ways end to end (Westminster Bridge: four, one
    # of them 7 squares): joined into one run as routed, each run with its
    # ways' real lines, so the corridor has no gap at a join.
    ways = []
    for f in road_bridges(feats, network.CLASSES):
        g = graph["ways"].get(str(f.osm_id))
        if not g or len(g["geometry"]) < 2:
            continue
        line = LineString(_px(proj, g["geometry"]))
        if line.length >= 1:
            ways.append((f.osm_id, line, LineString(_px(proj, f.geometry, move)),
                         float(g["tags"].get("width", 6)) / 2))
    # ...and a road over water OSM did not tag a bridge: where it crosses (_crossings)
    tagged = {w[0] for w in ways}
    inferred_ids: set = set()
    inferred = 0
    for f in feats:
        if f.kind != "way" or f.osm_id in tagged or f.tags.get("tunnel") not in (None, "no"):
            continue
        if (f.tags.get("highway") or "").lower() not in network.CLASSES:
            continue
        g = graph["ways"].get(str(f.osm_id))
        if not g or len(g["geometry"]) < 2:
            continue
        line = LineString(_px(proj, g["geometry"]))
        half = float(g["tags"].get("width", 6)) / 2
        for piece in _crossings(line, half, water):
            if piece.length >= 1:
                ways.append((f.osm_id, piece, piece, half))
                inferred_ids.add(f.osm_id)
                inferred += 1
    if inferred:
        log(f"road crossings of water OSM did not tag a bridge: {inferred}")
    culverts = culvert_rails(feats, graph, proj, move, road, network.CLASSES)
    merged = linemerge([w[1] for w in ways]) if ways else None
    runs = list(getattr(merged, "geoms", [merged])) if merged is not None and not merged.is_empty else []
    street0 = _is_colour(ground, street_c)
    over = []                    # (way ids, routed run, real lines as moved, half width)
    for run in runs:
        mine = [w for w in ways if run.distance(w[1].interpolate(0.5, normalized=True)) < 0.5]
        if not mine:
            continue
        half = max(w[3] for w in mine)
        if run.length < 2 or _wet(run, half, water, street0) < WET_MIN:
            continue
        over.append(({w[0] for w in mine}, run, shapely.union_all([w[2] for w in mine]), half))
    res = Result(*(np.zeros((H, W), bool) for _ in range(4)), water=water)
    res.rails = list(culverts)
    if culverts:
        log(f"culvert parapets: {len(culverts)} railing tiles")
    if not over:
        return res
    res.ways = sorted(w for ids, *_ in over for w in ids)

    # 2. The corridor, the carriageway, and the squares a pier or footbridge of its own keeps.
    corridor = np.zeros((H, W), bool)
    carriage = np.zeros((H, W), bool)
    for _w, line, real, half in over:
        hull = shapely.union_all([line, real]).convex_hull
        _fill(corridor, shapely.union_all([line.buffer(half + REACH_TILES, cap_style="flat"),
                                           real.buffer(half + REACH_TILES, cap_style="flat"), hull]), H, W)
        _fill(carriage, line.buffer(half + 1.0, cap_style="flat"), H, W)
    carriage &= road
    drop = set(graph.get("drop", []))
    protect = np.zeros((H, W), bool)
    for f in feats:
        if f.kind != "way" or len(f.geometry) < 2 or f.osm_id in drop:
            continue
        own = f.tags.get("man_made") == "pier" or (
            f.tags.get("bridge") not in (None, "no")
            and (f.tags.get("highway") or "").lower() in ("footway", "path", "cycleway", "steps", "bridleway", "pedestrian"))
        if not own:
            continue
        pts = _px(proj, f.geometry, move)
        if not any(corridor[int(y), int(x)] for x, y in pts if 0 <= x < W and 0 <= y < H):
            continue
        geom = shapely.Polygon(pts) if len(pts) >= 4 and pts[0] == pts[-1] else LineString(pts)
        _fill(protect, geom.buffer(PROTECT_TILES + 0.5), H, W)

    # The river's thin land, worked in the corridor's box.
    ys, xs = np.nonzero(corridor)
    pad = 2 * THIN_R + 2
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    win = (slice(y0, y1), slice(x0, x1))
    land = ~water[win] & ~carriage[win]
    disc = np.hypot(*np.mgrid[-THIN_R:THIN_R + 1, -THIN_R:THIN_R + 1]) <= THIN_R
    wide = ndimage.binary_opening(land, structure=disc)
    thin = (land & ~wide & corridor[win] & ~_is_colour(ground[win], street_c) & ~built[win] & ~protect[win])
    lab, n = ndimage.label(thin)
    touch = ndimage.binary_dilation(wide) & thin           # thin squares beside the wide bank
    sizes = ndimage.sum(np.ones_like(thin), lab, range(1, n + 1))
    contact = ndimage.sum(touch, lab, range(1, n + 1))
    shore = ndimage.binary_dilation(water[win]) & thin       # thin squares beside the water
    wetness = ndimage.sum(shore, lab, range(1, n + 1))
    junk_ids = [k + 1 for k in range(n) if sizes[k] >= JUNK_MIN and contact[k] * CONTACT_SHARE <= sizes[k]
                and wetness[k] * WATER_SHARE >= sizes[k]]
    wet = np.zeros((H, W), bool)
    wet[win] = np.isin(lab, junk_ids) & (lab > 0)
    ground[wet] = water_colour
    water = water | wet

    # 3. The deck's pavements over the water, each side as wide as the
    # hand-over made that side's pavement (and verge and bays: no grass on a
    # deck) out from the carriageway - none on a side with no pavement - in
    # town (the hand-over's town mask) judged at the bridge's ends, the river
    # itself being outside it.
    links, paths, _p, owner, half_t, town, chosen = pickle.load(open(spath, "rb"))
    town = town[:H, :W]
    hand = roadside.handedness(proj)
    pave = np.zeros((H, W), bool)
    for i, l in enumerate(links):
        if i not in paths or i not in chosen:
            continue
        mine = [o for o in over if o[0] & set(l.ways)]
        sides = [sum(s) if s[1] else 0 for s in chosen[i]]     # (left, right) tiles of deck past the kerb
        if not mine or not any(sides):
            continue
        band = np.zeros((H, W), bool)
        for _ids, line, _real, half in mine:
            _fill(band, line.buffer(half + max(sides) + 1.0, cap_style="flat"), H, W)
        if not (ndimage.binary_dilation(band, iterations=2) & town).any():
            continue
        carriage_i = band & (owner[:H, :W] == i + 1)
        for (x, y) in half_t:
            if 0 <= y < H and 0 <= x < W and band[y, x]:
                carriage_i[y, x] = True
        dist = ndimage.distance_transform_edt(~carriage_i)
        cand = band & water & ~road & ~built & (dist > 0) & (dist <= max(sides) + 0.5)
        ys, xs = np.nonzero(cand)
        if not len(ys):
            continue
        # Which side of the road each square is, as roadside.draw tells it.
        path = LineString(paths[i])
        tx, ty = xs + 0.5, ys + 0.5
        s = shapely.line_locate_point(path, shapely.points(tx, ty))
        a = shapely.line_interpolate_point(path, np.clip(s - 0.5, 0, path.length))
        b = shapely.line_interpolate_point(path, np.clip(s + 0.5, 0, path.length))
        ax, ay, bx, by = shapely.get_x(a), shapely.get_y(a), shapely.get_x(b), shapely.get_y(b)
        cross = (bx - ax) * (ty - (ay + by) / 2) - (by - ay) * (tx - (ax + bx) / 2)
        reach = np.where(cross * hand > 0, sides[0], sides[1])
        ok = dist[ys, xs] <= reach + 0.5
        pave[ys[ok], xs[ok]] = True
    ground[pave] = pave_colour
    water &= ~pave

    # 4. The deck, for its railings: the street within each bridge's band.
    # Water left in a gap narrower than GAP_R across within it - between the
    # two carriageways of one bridge (Waterloo Bridge), in a step of the
    # deck's edge - is deck too, paved (a central reservation).
    band = np.zeros((H, W), bool)
    for _w, line, _real, half in over:
        # (an inferred crossing's way can end at the water's edge, the road going on as another
        # way - London Road at the canal: its deck's band round past the ends, for the railing)
        cap = "round" if set(_w) & inferred_ids else "flat"
        _fill(band, line.buffer(half + 4.0, cap_style=cap), H, W)
    disc_g = np.hypot(*np.mgrid[-GAP_R:GAP_R + 1, -GAP_R:GAP_R + 1]) <= GAP_R
    gap = band & water & ~ndimage.binary_opening(water, structure=disc_g)
    gap &= ndimage.binary_dilation(band & _is_colour(ground, street_c))
    # And the water between two runs of bridge side by side (a dual
    # carriageway routed apart: Waterloo Bridge's 6 squares): where their
    # bands, PAIR_TILES past each carriageway, overlap.
    seen = np.zeros((H, W), bool)
    for _w, line, _real, half in over:
        one = np.zeros((H, W), bool)
        _fill(one, line.buffer(half + PAIR_TILES, cap_style="flat"), H, W)
        gap |= one & seen & water
        seen |= one
    ground[gap] = pave_colour
    pave |= gap
    water &= ~gap
    deck = band & _is_colour(ground, street_c)
    res.corridor, res.deck, res.pave, res.wet, res.water = corridor, deck, pave, wet, water
    res.rails = rails(deck, water) + list(culverts)
    res.bridges = len(over)
    return res


def rails(deck: np.ndarray, water: np.ndarray) -> list:
    """generator/structures.py's railing along every edge of `deck` that
    meets water, as its rail_water lays one along a bridge over water."""
    from generator.structures import RAIL_N, RAIL_NW, RAIL_W
    H, W = deck.shape
    sides: dict = {}
    ys, xs = np.nonzero(deck)
    for x, y in zip(xs.tolist(), ys.tolist()):
        for nx, ny, ex, ey, side in ((x - 1, y, x, y, "W"), (x + 1, y, x + 1, y, "W"),
                                     (x, y - 1, x, y, "N"), (x, y + 1, x, y + 1, "N")):
            if 0 <= nx < W and 0 <= ny < H and water[ny, nx] and not deck[ny, nx]:
                sides.setdefault((ex, ey), set()).add(side)
    return [[x, y, 0, "Furniture", RAIL_NW if len(s) == 2 else RAIL_W if "W" in s else RAIL_N]
            for (x, y), s in sorted(sides.items())]


def drop_old_rails(rows: list, corridor: np.ndarray) -> list:
    """Generate's railings in the corridor taken out (laid along its own deck,
    on ground the hand-over painted again)."""
    from generator.structures import RAIL_N, RAIL_NW, RAIL_W
    H, W = corridor.shape
    old = {RAIL_N, RAIL_NW, RAIL_W}
    return [r for r in rows if not (r[2] == 0 and r[3] == "Furniture" and r[4] in old
                                    and 0 <= r[1] < H and 0 <= r[0] < W and corridor[r[1], r[0]])]


def set_aside(squares: list, res: Result) -> bool:
    """A boundary line (its sampled squares) standing on the water or a deck
    in a bridge's corridor: at least 3 of its squares in the corridor, and
    half of those on water or deck."""
    H, W = res.corridor.shape
    inside = [(x, y) for x, y in squares if 0 <= y < H and 0 <= x < W and res.corridor[y, x]]
    if len(inside) < 3:
        return False
    on = sum(1 for x, y in inside if res.water[y, x] or res.deck[y, x])
    return 2 * on >= len(inside)


PATH_HALF_M = 1.5     # half a footbridge's deck (a path's own bridge beside a road's: Hook Interchange's)


class Decks:
    """Road and path bridges' decks in BNG metres (blocks.py): a LiDAR-only shape
    on one is the deck and its parapets, not a building (over water or over a
    road: the M3's overbridges at Hook Interchange came out as brick "works")."""

    def __init__(self, feats):
        from roadgraph import network
        from buildings.rail_kit import TO_BNG
        decks = []
        for f in road_bridges(feats, set(network.CLASSES) | PATHS):
            line = LineString([TO_BNG(lo, la) for la, lo in f.geometry])
            hw = f.tags["highway"].lower()
            half = network.CLASSES[hw][1] / 2 if hw in network.CLASSES else PATH_HALF_M
            try:
                half = max(half, float(f.tags.get("lanes", 0)) * 3.3 / 2)
            except ValueError:
                pass
            decks.append(line.buffer(half + DECK_M, cap_style="flat"))
        self.decks = shapely.union_all(decks) if decks else None

    def __bool__(self):
        return self.decks is not None

    def lidar_on(self, bng) -> bool:
        if self.decks is None:
            return False
        return bng.representative_point().within(self.decks) or \
            bng.intersection(self.decks).area >= 0.5 * bng.area


def under_decks(map_dir: str, ground: np.ndarray, road_colours, pave_colour, grass) -> int:
    """The ground under a lifted deck (Generate's structures: a way OSM puts over a road
    or railway, one storey up on ramps): the road graph's hand-over paints every routed
    carriageway on the ground, the lifted one too, so the deck's road ran across the
    motorway below as well as over it (M3 junction 5, 2026-11-01). Its own carriageway and
    pavement there come off - grass, as under an overbridge - unless another road lies
    there (the road beneath). Returns the squares taken off."""
    from generator import osm
    from generator.structures import level_of
    from roadgraph import raster
    name = os.path.basename(os.path.normpath(map_dir))
    sp = os.path.join(map_dir, f"{name}_structures.json")
    spath = os.path.join(map_dir, f"{name}_roadgraph_state.pkl")
    if not (os.path.exists(sp) and os.path.exists(spath)):
        return 0
    H, W = ground.shape[:2]
    deck = np.zeros((H, W), bool)
    for x, y, z, layer, _tile in json.load(open(sp, encoding="utf-8")).get("tiles") or []:
        if z >= 1 and layer == "Floor" and 0 <= x < W and 0 <= y < H:
            deck[y, x] = True
    if not deck.any():
        return 0
    links, paths = pickle.load(open(spath, "rb"))[:2]
    info = json.load(open(os.path.join(map_dir, f"{name}_info.json"), encoding="utf-8"))
    feats = osm.load_cache(os.path.join(map_dir, info["osm_cache"]), tuple(info["osm_bbox"])) or []
    lifted_ways = {f.osm_id for f in feats if f.kind == "way" and level_of(f.tags) >= 1}
    lifted = {i for i in paths if lifted_ways.intersection(links[i].ways)}
    if not lifted:
        return 0
    owner, half = raster.rasterise({i: p for i, p in paths.items() if i not in lifted}, links, H, W)
    below = owner != 0
    for x, y in half:
        if 0 <= y < H and 0 <= x < W:
            below[y, x] = True
    street = _is_colour(ground, tuple(road_colours) + (pave_colour,))
    off = deck & ~below & street
    if off.any():
        # the land beside it carried in (the nearest square that is not street), `grass` failing that
        ys, xs = np.nonzero(off)
        y0, y1 = max(0, ys.min() - 40), min(H, ys.max() + 41)
        x0, x1 = max(0, xs.min() - 40), min(W, xs.max() + 41)
        land = ~street[y0:y1, x0:x1]
        if land.any():
            _d, (iy, ix) = ndimage.distance_transform_edt(~land, return_indices=True)
            win = ground[y0:y1, x0:x1]
            sub = off[y0:y1, x0:x1]
            win[sub] = win[iy[sub], ix[sub]]
        else:
            ground[off] = grass
    return int(off.sum())

