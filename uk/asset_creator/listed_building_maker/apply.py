"""Listed buildings into a map: each built to its listing, LiDAR and outline.

    python apply.py <map dir> <area data dir> [--entries N ...] [--dry-run]

Run after roof_plan.py (Building_types README step 8), before Build. For each
list entry of the area (listing.py's cache; fetched if missing):

1. **Which buildings it is.** The map's own outlines inside its box
   (`<map>_buildings.geojson`, real coordinates: OSM or LiDAR outlines that
   blocks.py registered on the LiDAR, a unit by its own outline) are the
   polygons built: the LiDAR is the truth for shape and place (PLAN principle
   1). Historic England's polygon picks them where it is a real outline
   (overlap of 30% of either); most are a marker at the grid reference, which
   picks the outline it falls in, else the nearest within POINT_M (`match`).
   An outline two entries reach goes to the nearer.
2. **What it is.** The text read (lexicon.py), the LiDAR's storeys for the
   building (`<area>/roofs.csv`, by OSM id or a unit's parent), the design
   (design.py): style (wall and roof), storeys, front door.
3. **Into regional.json** (Knoxmap/knoxbuild/regional_uk.py reads it): each
   matched building's `style`, `levels` (buildings of at least MAIN_SHARE of
   the entry's biggest only: not its sheds), `door`, and `listed` (entry,
   grade, name: a record, Build ignores it); the new styles into the palette's
   `add` with `by_id_only` (kept off other buildings). The roof ranges,
   attics and dormers roof_plan.py drew from the LiDAR are left as they are.
   The file as it was is kept as `regional.prelisted.json` the first time.

Structures (walls, bridges, a memorial...) are listed in the report, not built
here. Writes `<map>/listed_buildings.json` (matches, designs, what each needs).
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import shutil
import sys
from collections import Counter

from shapely.geometry import box, shape
from shapely.strtree import STRtree

import design as D
import lexicon as L
import listing as LI

# KnoxMap's generator (its projection, the road graph's shift): one path for the whole run
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # asset_creator: acpaths
import acpaths  # noqa: E402
sys.path.insert(0, acpaths.KNOX)
# Building_types' packages: the area's data level (area/area_conf.py)
sys.path.insert(0, os.path.join(acpaths.UK, "src"))
from area import area_conf  # noqa: E402

POINT_M = 5.0
OUTLINE_M2 = 20.0
OVERLAP = 0.3
MAIN_SHARE = 0.5
M_PER_DEG = 111320.0


# A painted or rendered Georgian front (the listing's wall read as painted brick or white
# render) takes one of the palette's Georgian painted colours (colour_sets
# uk_georgian_painted, english.json), by its list entry (crc32), so a street of them
# varies as Odiham's and Alresford's do (build round 6, 2026-11-16).
PAINTED_GEORGIAN = ("uk_brick_painted__", "uk_render_white__")


@functools.lru_cache(maxsize=1)
def _colour_sets() -> dict:
    path = os.path.join(acpaths.UK, "palettes", "english.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("colour_sets") or {}
    except (OSError, ValueError):
        return {}


def georgian_painted(style: str, reading, entry) -> str:
    """`style`, or for a Georgian-era painted or rendered front a member of
    colour_sets.uk_georgian_painted picked by its list entry."""
    era = getattr(reading, "era", None)
    if not style.startswith(PAINTED_GEORGIAN) or not era or not (D.GEORGIAN[0] <= era <= D.GEORGIAN[1]):
        return style
    members = _colour_sets().get("uk_georgian_painted") or []
    if not members:
        return style
    import zlib
    return members[zlib.crc32(str(entry).encode()) % len(members)]


# The keys of a regional.json entry this script sets (a rerun puts them back first),
# and those a landmark's description may set besides.
OWNED = ("quoins", "plaque", "doorstep", "style", "levels", "door", "door_surround", "wall_trim", "drains", "hip", "listed", "landmark",
         "extend", "join", "footprint", "blank", "full_height",
         # SR4 (style review, 2026-11-16): its listed style's own parts (listed_parts)
         "gutter", "window_heads", "window_heads_upper", "cills", "eaves_course", "bargeboards",
         "soil_stack",
         "eaves_overhang")               # its listed style's roof overhang
LANDMARK_OWNED = ("roof", "hall", "bay", "upper_wall")   # a landmark drops the last two (below)
LANDMARKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "landmarks")
BUILT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipes", "built")


def _parent(oid: str) -> str:
    return oid.split("u")[0].split("p")[0]


def _tile_box(proj, g) -> tuple[int, int, int, int]:
    pts = [proj.to_px(lat, lon) for p in getattr(g, "geoms", [g]) for lon, lat in p.exterior.coords]
    xs, ys = zip(*pts)
    return int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))


def units_here(desc: dict, map_dir: str, blds) -> dict:
    """{a unit id in the map the description was written on (`described_on`): the same
    unit here}. split_units numbers a building's units in the map's tile order, so a map
    turned otherwise numbers them otherwise (The George: Odiham_town_graph's u1 is
    Odiham_wide's u3). The real outlines lie a few metres apart from map to map (each
    registered on its own grid), so the units are matched by their tile boxes: the
    building's units there, turned with the map (quarter_turns) in their joint box,
    against its units here in theirs."""
    src = desc.get("described_on")
    if not src or not desc.get("osm_id") or os.path.basename(os.path.normpath(map_dir)) == src:
        return {}
    src_dir = os.path.join(os.path.dirname(os.path.normpath(map_dir)), src)
    if not os.path.isdir(src_dir):
        return {}
    parent = _parent(str(desc["osm_id"]))
    here = [(oid, g) for oid, g, _ in blds if _parent(oid) == parent]
    there = [(oid, g) for oid, g, _ in map_buildings(src_dir) if _parent(oid) == parent]
    if not here or not there:
        return {}
    k = quarter_turns(desc, here[0][1], map_dir)
    pt, ph = map_projector(src_dir), map_projector(map_dir)
    tb = {oid: _tile_box(pt, g) for oid, g in there}
    hb = {oid: _tile_box(ph, g) for oid, g in here}
    x0, y0 = min(r[0] for r in tb.values()), min(r[1] for r in tb.values())
    W, H = max(r[2] for r in tb.values()) - x0, max(r[3] for r in tb.values()) - y0
    rel = {oid: (r[0] - x0, r[1] - y0, r[2] - x0, r[3] - y0) for oid, r in tb.items()}
    for _ in range(k):                        # clockwise in the joint box
        rel = {oid: (H - r[3], r[0], H - r[1], r[2]) for oid, r in rel.items()}
        W, H = H, W
    hx, hy = min(r[0] for r in hb.values()), min(r[1] for r in hb.values())

    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
        return ix / (area(a) + area(b) - ix) if ix else 0.0
    out = {}
    for oid in [str(desc["osm_id"])] + [str(j) for j in desc.get("join") or ()]:
        if oid not in rel:
            continue
        best = max(((iou(rel[oid], (r[0] - hx, r[1] - hy, r[2] - hx, r[3] - hy)), h) for h, r in hb.items()),
                   default=(0.0, None))
        if best[0] >= 0.5:
            out[oid] = best[1]
    return out


def landmark(entry, osm_id, map_dir: str | None = None, blds=()) -> dict | None:
    """A landmark's description (landmarks/<entry>_*.json) and the tile records
    of every recipe sheet (recipes/built/, recipe_kit.py), by item name. Its unit
    ids (`osm_id`, `join`) are this map's (units_here)."""
    import glob
    paths = sorted(glob.glob(os.path.join(LANDMARKS, f"{entry}_*.json")))
    if not paths:
        return None
    desc = load_json(paths[0])
    if map_dir and desc.get("osm_id"):
        here = units_here(desc, map_dir, blds)
        if here:
            desc = dict(desc, osm_id=here.get(str(desc["osm_id"]), desc["osm_id"]))
            if desc.get("join"):
                desc["join"] = [here.get(str(j), j) for j in desc["join"]]
    if str(desc.get("osm_id", osm_id)) != str(osm_id):
        return None
    items, sheet_of = {}, {}
    for path in sorted(glob.glob(os.path.join(BUILT, "*.json"))):
        for k, v in load_json(path)["items"].items():
            # an item name is the landmark's only handle on it: two sheets with one name and
            # the later (by file name) won, silently - All Saints, Odiham drew Westminster's
            # Gothic pinnacle, and Odiham needed the Westminster pack (2026-10-25)
            if k in sheet_of:
                raise SystemExit(f"apply.py: item {k!r} is in {sheet_of[k]} and {os.path.basename(path)}: "
                                 f"rename one in its recipe")
            sheet_of[k] = os.path.basename(path)
            items[k] = v
    used = {p[1] for p in desc.get("pieces", []) + desc.get("furniture", []) + desc.get("windows", [])}
    used |= {r["floor"] for r in desc.get("rooms", []) if r.get("floor")}
    missing = sorted(used - set(items))
    if missing:
        print(f"  landmark {entry}: no tiles for {missing} (run makers/recipe_kit.py)")
    return {"desc": desc, "items": {k: v for k, v in items.items() if k in used}}


TURN_CW = {"N": "E", "E": "S", "S": "W", "W": "N"}


def quarter_turns(d: dict, geom, map_dir: str) -> int:
    """Quarter turns clockwise (in map tiles) from the map the description was written on
    (`described_on`) to this one: the real east at the building, as each map draws it.
    0 when the description does not say, or it is this map."""
    src = d.get("described_on")
    if not src or os.path.basename(os.path.normpath(map_dir)) == src:
        return 0
    src_dir = os.path.join(os.path.dirname(os.path.normpath(map_dir)), src)
    if not os.path.isdir(src_dir):
        return 0
    c = geom.centroid
    east = 50.0 / (M_PER_DEG * math.cos(math.radians(c.y)))

    def angle(proj):
        (ax, ay), (bx, by) = proj.to_px(c.y, c.x), proj.to_px(c.y, c.x + east)
        return math.degrees(math.atan2(by - ay, bx - ax))
    return int(round((angle(map_projector(map_dir)) - angle(map_projector(src_dir))) / 90.0)) % 4


def turned(lm: dict, k: int) -> dict:
    """The description turned k quarter turns clockwise in its own box (origin and the
    map-tile parts left to the caller's move). A building drawn on a map turned
    otherwise (Odiham_wide, north up, against Odiham_town_graph turned 69 degrees:
    All Saints 19x35 there, 35x19 here). Its squares, edges and runs are turned; an
    edge piece or window takes its recipe's other side (W <-> N, the run's order kept
    as the recipe draws it); an object its turned facing where its recipe has it, else
    the facing it was drawn with, on its turned squares."""
    d, items = dict(lm["desc"]), lm["items"]
    sys.path.insert(0, acpaths.KNOX)
    from knoxbuild.layout import STAIR_RUN
    for _ in range(k):
        W, H = d["size"]

        def sq(x, y):
            return H - 1 - y, x

        def edge(x, y, side):                 # a square's W or N edge
            return (H - 1 - y, x, "N") if side == "W" else (H - y, x, "W")

        def run(x, y, side, n):
            units = [edge(x, y + i, side) if side == "W" else edge(x + i, y, side) for i in range(n)]
            return min(u[0] for u in units), min(u[1] for u in units), units[0][2]

        def rect(r):
            (ax, ay), (bx, by) = sq(r[0], r[1]), sq(r[2], r[3])
            return [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]

        def painted(rec, x, y, orient):
            return [(x + ox, y + oy) for o in rec["tiles"].values()
                    for key in (o.get(orient) or {}) for ox, oy in [map(int, key.split(","))]]

        def offsets(rec, orient):
            keys = [tuple(map(int, key.split(","))) for o in rec["tiles"].values() for key in (o.get(orient) or {})]
            return (min(p[0] for p in keys), min(p[1] for p in keys)) if keys else (0, 0)

        def piece(p):
            lvl, name, x, y, turn = p
            rec = items.get(name)
            if not rec or "tiles" not in rec:
                return p
            if rec["kind"] == "edge":
                cells = painted(rec, x, y, turn) or [(x, y)]
                units = [edge(cx, cy, turn) for cx, cy in cells]
                new = units[0][2]
                ox, oy = offsets(rec, new)
                return [lvl, name, min(u[0] for u in units) - ox, min(u[1] for u in units) - oy, new]
            orient = OPPOSITE[turn]
            cells = [sq(cx, cy) for cx, cy in (painted(rec, x, y, orient) or [(x, y)])]
            new = TURN_CW[turn]
            if any(o.get(OPPOSITE[new]) for o in rec["tiles"].values()):
                ox, oy = offsets(rec, OPPOSITE[new])
                return [lvl, name, min(c[0] for c in cells) - ox, min(c[1] for c in cells) - oy, new]
            # Its recipe has no tiles for the turned facing (the altar and font are drawn
            # facing S only, the organ N and S: recipe_kit's `facings`): drawn as it was,
            # centred on its turned squares and kept inside the box - a 2-square altar against
            # the east wall would otherwise stand one square out through it.
            keys = [tuple(map(int, kk.split(","))) for o in rec["tiles"].values() for kk in (o.get(orient) or {})]
            keys = keys or [(0, 0)]
            cx = (min(c[0] for c in cells) + max(c[0] for c in cells)) / 2
            cy = (min(c[1] for c in cells) + max(c[1] for c in cells)) / 2
            kx0, kx1 = min(q[0] for q in keys), max(q[0] for q in keys)
            ky0, ky1 = min(q[1] for q in keys), max(q[1] for q in keys)
            ax = int(math.floor(cx - (kx0 + kx1) / 2 + 0.5))
            ay = int(math.floor(cy - (ky0 + ky1) / 2 + 0.5))
            ax = min(max(ax, -kx0), H - 1 - kx1)          # the turned box is H wide, W deep
            ay = min(max(ay, -ky0), W - 1 - ky1)
            return [lvl, name, ax, ay, turn]

        def window(w_):
            lvl, name, x, y, side = w_
            rec = items.get(name)
            n = len(rec["squares"]) if rec and rec.get("squares") else 1
            return [lvl, name, *run(x, y, side, n)]

        out = dict(d, size=[H, W])
        if d.get("rooms"):
            out["rooms"] = [dict(r, rects=[rect(q) for q in r["rects"]]) for r in d["rooms"]]
        if d.get("keep_clear"):
            out["keep_clear"] = [[q[0], *rect(q[1:])] for q in d["keep_clear"]]
        if d.get("clear_roof"):
            out["clear_roof"] = rect(d["clear_roof"])
        if (d.get("walls") or {}).get("parts"):
            out["walls"] = dict(d["walls"], parts=[dict(p, rects=[rect(q) for q in p["rects"]])
                                                   for p in d["walls"]["parts"]])
        if d.get("doors"):
            out["doors"] = [[q[0], *edge(*q[1:4])] for q in d["doors"]]
        if d.get("openings"):
            out["openings"] = [[q[0], *run(q[1], q[2], q[3], q[4]), q[4]] for q in d["openings"]]
        if d.get("windows"):
            out["windows"] = [window(q) for q in d["windows"]]
        for key in ("pieces", "furniture"):
            if d.get(key):
                out[key] = [piece(q) for q in d[key]]
        if d.get("vanilla"):
            out["vanilla"] = [[q[0], q[1], *sq(q[2], q[3])] for q in d["vanilla"]]
        if d.get("stairs"):
            st = []
            for lvl, x, y, sdir in d["stairs"]:
                cells = [sq(x + i, y) if sdir == "W" else sq(x, y + i) for i in range(STAIR_RUN)]
                st.append([lvl, min(c[0] for c in cells), min(c[1] for c in cells), "N" if sdir == "W" else "W"])
            out["stairs"] = st
        # map-tile rectangles [x, y, w, h, (ridge), ...] about the old origin
        ox0, oy0 = d["origin"]
        for key in ("roof", "extend"):
            if d.get(key):
                rows = []
                for r in d[key]:
                    a = rect([r[0] - ox0, r[1] - oy0, r[0] - ox0 + r[2] - 1, r[1] - oy0 + r[3] - 1])
                    rest = list(r[4:])
                    if rest and rest[0] in ("WE", "NS"):
                        rest[0] = "NS" if rest[0] == "WE" else "WE"
                    rows.append([a[0] + ox0, a[1] + oy0, a[2] - a[0] + 1, a[3] - a[1] + 1, *rest])
                out[key] = rows
        d = out
    return dict(lm, desc=d)


OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
STRETCH_MAX = 2      # squares a building may have grown each way and its description still be moved (stretched)


def stretched(lm: dict, axis: int, e: int) -> dict | None:
    """The description with e squares put in along an axis (0: x, 1: y), for a building the
    blocks came out e squares longer than where it was described (the George on Odiham_cut,
    2026-11-02: 20x13 against 18x13, its back piece taken in). The squares go in as a strip
    near the back (the side with fewer doors, windows and pieces on its outer edge), on a line
    no window run, opening, stair or piece of several squares crosses, and where fewest room
    and wall rectangles end - those it crosses grow over the strip, so it is never left out;
    everything past it moves on, so the front keeps its doors, windows and signs as drawn.
    None when no line will do."""
    sys.path.insert(0, acpaths.KNOX)
    from knoxbuild.layout import STAIR_RUN
    d, items = lm["desc"], lm.get("items") or {}
    L_ = d["size"][axis]
    along = "N" if axis == 0 else "W"            # an edge whose runs go along this axis

    def cells(p):
        lvl, name, x, y, turn = p
        rec = items.get(name)
        if not rec or "tiles" not in rec:
            return [(x, y)]
        orient = turn if rec.get("kind") == "edge" else OPPOSITE[turn]
        got = [(x + ox, y + oy) for o in rec["tiles"].values()
               for key in (o.get(orient) or {}) for ox, oy in [map(int, key.split(","))]]
        return got or [(x, y)]

    spans = []                                    # (first, last) squares a cut may not fall inside
    for q in d.get("windows") or []:
        rec = items.get(q[1])
        n = len(rec["squares"]) if rec and rec.get("squares") else 1
        if q[4] == along:
            spans.append((q[2 + axis], q[2 + axis] + n - 1))
    for q in d.get("openings") or []:
        if q[3] == along:
            spans.append((q[1 + axis], q[1 + axis] + q[4] - 1))
    for lvl, x, y, sdir in d.get("stairs") or []:
        if (sdir == "W") == (axis == 0):
            v = (x, y)[axis]
            spans.append((v, v + STAIR_RUN - 1))
    for key in ("pieces", "furniture"):
        for p in d.get(key) or []:
            vs = [c[axis] for c in cells(p)]
            spans.append((min(vs), max(vs)))
    rects = [q for r in d.get("rooms") or [] for q in r["rects"]]
    rects += [q for p in (d.get("walls") or {}).get("parts") or [] for q in p["rects"]]
    rects += [q[1:] for q in d.get("keep_clear") or []]
    # the front: outer edges with the most on them
    side = "W" if axis == 0 else "N"
    ends = Counter()
    for q in d.get("doors") or []:
        if q[3] == side and q[1 + axis] in (0, L_):
            ends[q[1 + axis]] += 1
    for key, at in (("windows", 2), ("pieces", 2)):
        for q in d.get(key) or []:
            if q[4] == side and q[at + axis] in (0, L_):
                ends[q[at + axis]] += 1
    back = 0 if ends[0] <= ends[L_] else L_
    best = None
    for c in range(1, L_):
        if any(lo < c <= hi for lo, hi in spans):
            continue
        cost = sum((q[2 + axis] == c - 1) + (q[axis] == c) for q in rects)
        key_ = (cost, c if back == 0 else L_ - c)
        best = min(best, (key_, c)) if best else (key_, c)
    if best is None:
        return None
    c = best[1]

    def s(v):
        return v + e if v >= c else v

    def rect(q):
        q = list(q)
        lo, hi = q[axis], q[2 + axis]
        q[axis], q[2 + axis] = s(lo), (hi + e if hi >= c else hi)
        return q

    def at(q, i):
        q = list(q)
        q[i + axis] = s(q[i + axis])
        return q

    out = dict(d, size=[L_ + e if k == axis else v for k, v in enumerate(d["size"])])
    if d.get("rooms"):
        out["rooms"] = [dict(r, rects=[rect(q) for q in r["rects"]]) for r in d["rooms"]]
    if (d.get("walls") or {}).get("parts"):
        out["walls"] = dict(d["walls"], parts=[dict(p, rects=[rect(q) for q in p["rects"]]) for p in d["walls"]["parts"]])
    if d.get("keep_clear"):
        out["keep_clear"] = [[q[0], *rect(q[1:])] for q in d["keep_clear"]]
    if d.get("clear_roof"):
        out["clear_roof"] = rect(d["clear_roof"])
    for key, i in (("doors", 1), ("openings", 1), ("windows", 2), ("pieces", 2), ("furniture", 2),
                   ("vanilla", 2), ("stairs", 1)):
        if d.get(key):
            out[key] = [at(q, i) for q in d[key]]
    o = d["origin"][axis]
    for key in ("roof", "extend"):                # map-tile rectangles [x, y, w, h, ...]
        if d.get(key):
            rows = []
            for r in d[key]:
                r = list(r)
                lo = r[axis] - o
                hi = lo + r[2 + axis] - 1
                nlo, nhi = s(lo), (hi + e if hi >= c else hi)
                r[axis], r[2 + axis] = o + nlo, nhi - nlo + 1
                rows.append(r)
            out[key] = rows
    return dict(lm, desc=out)


MISPLACED: list[str] = []   # descriptions moved_with could not place: main stops the run on them


def moved_with(lm: dict, geom, map_dir: str, joined=()) -> dict:
    """The description moved with its building: a box of the described size placed
    elsewhere (blocks.py on another routing, 2026-10-25: St Lawrence, Alton, 2 east and 3
    south) has its map-tile parts - origin, extend, roof - moved as far; the rest is
    the building's own squares from its origin, and goes with it. On a map turned
    otherwise than the one it was written on (`described_on`) it is first turned with
    the map (turned). The box is the building's with its `join` units (`joined`). One
    with its own `footprint` stands on those squares, and is left."""
    d = lm["desc"]
    if not d.get("origin") or not d.get("size") or d.get("footprint"):
        return lm
    proj = map_projector(map_dir)
    pts = [proj.to_px(lat, lon) for g0 in (geom, *joined) for g in getattr(g0, "geoms", [g0])
           for lon, lat in g.exterior.coords]
    x0, y0 = (int(round(min(v))) for v in zip(*pts))
    x1, y1 = (int(round(max(v))) for v in zip(*pts))
    k = quarter_turns(d, geom, map_dir)
    if k:
        size = list(d["size"]) if k % 2 == 0 else [d["size"][1], d["size"][0]]
        if [x1 - x0, y1 - y0] != size:
            print(f"  landmark {d.get('entry')}: on a map turned {90 * k} degrees from {d['described_on']}, "
                  f"{x1 - x0}x{y1 - y0} against {size[0]}x{size[1]} turned: left as it is (describe it on this map)")
            MISPLACED.append(f"{d.get('entry')} {d.get('name')}: {x1 - x0}x{y1 - y0} on this map, "
                             f"{size[0]}x{size[1]} described (turned)")
            return lm
        lm = turned(lm, k)
        d = lm["desc"]
        print(f"  landmark {d.get('entry')}: turned {90 * k} degrees with the map (described on {d['described_on']})")
    dx, dy = x0 - d["origin"][0], y0 - d["origin"][1]
    if not dx and not dy:
        return lm
    grow = [x1 - x0 - d["size"][0], y1 - y0 - d["size"][1]]
    if grow != [0, 0] and all(0 <= g <= STRETCH_MAX for g in grow):
        # a little bigger here (its pieces fitted otherwise): the description stretched to it
        s_ = lm
        for axis, g in enumerate(grow):
            if g and s_ is not None:
                s_ = stretched(s_, axis, g)
        if s_ is not None:
            print(f"  landmark {d.get('entry')}: {x1 - x0}x{y1 - y0} against {d['size'][0]}x{d['size'][1]} "
                  f"described: stretched to it")
            lm, d = s_, s_["desc"]
            dx, dy = x0 - d["origin"][0], y0 - d["origin"][1]
    if [x1 - x0, y1 - y0] != list(d["size"]):
        # placed elsewhere, but not the box described (a building joined to its units -
        # `join` - or trimmed by a tile): its map-tile parts are left where they were
        print(f"  landmark {d.get('entry')}: its building placed {dx:+d},{dy:+d} from where it was described, "
              f"{x1 - x0}x{y1 - y0} against {d['size'][0]}x{d['size'][1]}: not moved with it - its roof and "
              f"extend may stand off it (run its description again on this map)")
        MISPLACED.append(f"{d.get('entry')} {d.get('name')}: {x1 - x0}x{y1 - y0} on this map, "
                         f"{d['size'][0]}x{d['size'][1]} described")
        return lm
    d = dict(d, origin=[x0, y0])
    if d.get("extend"):
        d["extend"] = [[r[0] + dx, r[1] + dy, *r[2:]] for r in d["extend"]]
    if d.get("roof"):
        d["roof"] = [[r[0] + dx, r[1] + dy, *r[2:]] for r in d["roof"]]
    print(f"  landmark {d.get('entry')}: its building placed {dx:+d},{dy:+d} from where it was described: moved with it")
    return dict(lm, desc=d)


@functools.lru_cache(maxsize=None)
def map_projector(map_dir: str):
    """The map's tile projection (its info.json)."""
    from generator.renderer import Projector
    name = os.path.basename(os.path.normpath(map_dir))
    info = load_json(os.path.join(map_dir, f"{name}_info.json"))
    b = info["bbox"]
    return Projector.build(b["south"], b["west"], b["north"], b["east"], info["meters_per_tile"],
                           info.get("rotation") or 0.0, warp=info.get("warp"))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def map_box(map_dir: str):
    name = os.path.basename(os.path.normpath(map_dir))
    bb = load_json(os.path.join(map_dir, f"{name}_info.json"))["bbox"]
    return box(bb["west"], bb["south"], bb["east"], bb["north"])


def map_buildings(map_dir: str) -> list[tuple[str, object, dict]]:
    """The map's outlines Build will build: those inside the map's box (the
    buildings file also holds the ones round it, which nothing places)."""
    name = os.path.basename(os.path.normpath(map_dir))
    inside = map_box(map_dir)
    out = []
    for ft in load_json(os.path.join(map_dir, f"{name}_buildings.geojson"))["features"]:
        if ft["geometry"]["type"] not in ("Polygon", "MultiPolygon"):
            continue
        g = shape(ft["geometry"])
        if g.is_valid and not g.is_empty and inside.contains(g.centroid):
            out.append((str(ft["properties"].get("osm_id")), g, ft["properties"]))
    return out


def nhle_shapes(area: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for kind, fname in (("polygon", "nhle_polygons.geojson"), ("point", "nhle_points.geojson")):
        for ft in load_json(os.path.join(area, fname))["features"]:
            g = shape(ft["geometry"]).buffer(0) if kind == "polygon" else shape(ft["geometry"])
            out.setdefault(ft["properties"]["ListEntry"], {})[kind] = g
    return out


def area_m2(g) -> float:
    return g.area * M_PER_DEG ** 2 * math.cos(math.radians(g.centroid.y))


def match(entry_shapes: dict, blds, tree) -> list[tuple[int, float, float, float]]:
    """(index into blds, share of the building covered, IoU, metres from the
    entry's point) of the buildings an entry is.

    Historic England's polygon is the building's outline only where the entry
    has been mapped as one; most old entries' "polygon" is a 2.7 m2 marker at
    the grid reference (all 167 of Odiham's, 2026-10-18). A real outline
    (OUTLINE_M2 or more) is matched by overlap; a marker by the outline it
    falls in, else the nearest within POINT_M."""
    poly, pt = entry_shapes.get("polygon"), entry_shapes.get("point")
    if pt is None and poly is not None:
        pt = poly.centroid
    if pt is None:
        return []
    pt = pt.centroid
    deg = M_PER_DEG * math.cos(math.radians(pt.y))
    hits = []
    if poly is not None and not poly.is_empty and area_m2(poly) >= OUTLINE_M2:
        for i in tree.query(poly):
            g = blds[i][1]
            inter = g.intersection(poly).area
            if inter >= OVERLAP * g.area or inter >= OVERLAP * poly.area:
                hits.append((int(i), inter / g.area, inter / g.union(poly).area, g.distance(pt) * deg))
        return hits
    inside = [int(i) for i in tree.query(pt) if blds[i][1].contains(pt)]
    if inside:
        return [(i, 0.0, 0.0, 0.0) for i in inside]
    r = POINT_M / deg
    near = sorted((blds[i][1].distance(pt) * deg, int(i)) for i in tree.query(pt.buffer(r)))
    return [(near[0][1], 0.0, 0.0, near[0][0])] if near and near[0][0] <= POINT_M else []


def lidar_levels(area: str) -> dict[str, int]:
    path = os.path.join(area, "roofs.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["osm_id"]: int(r["storeys_lidar"]) for r in csv.DictReader(f) if r.get("storeys_lidar")}


# Structures (makers/structure_kit.py, sheet listed_structures_uk_01): kind ->
# [(z, tile)]. Listed walls are Build's boundaries (from OSM), not placed here.
STRUCTURE_TILES = {"memorial": [(0, "listed_structures_uk_01_0"), (1, "listed_structures_uk_01_1")],
                   "stocks": [(0, "listed_structures_uk_01_2")],
                   "milestone": [(0, "listed_structures_uk_01_3")]}
CARRIAGEWAY = [(150, 150, 150), (100, 100, 100), (80, 80, 80)]   # handover COLOUR_OF: asphalt
STAND_REACH = 6


def place_structures(map_dir: str, shapes: dict, structures: list[dict], dry: bool) -> list[dict]:
    """Each structure at its list entry's point, moved with the roads as the
    rest of the town was (the road graph's shift samples), on the nearest
    square within STAND_REACH that is neither a building nor carriageway.
    Written at the front of <map>_structures.json (Build lays them), counted
    as `listed_added` so a rerun replaces them; kerbs.py's own tiles are the
    ones at the end."""
    import numpy as np
    from PIL import Image
    from generator import octilinear
    name = os.path.basename(os.path.normpath(map_dir))
    proj = map_projector(map_dir)
    graph = os.path.join(map_dir, f"{name}_roadgraph.json")
    move = None
    if os.path.exists(graph):
        shift = load_json(graph).get("shift") or []
        move = octilinear.displacement([(np.array(proj.to_px(a, b_)), np.subtract(proj.to_px(c, d), proj.to_px(a, b_)))
                                        for a, b_, c, d in shift], proj)
    ground = np.asarray(Image.open(os.path.join(map_dir, f"{name}_ground_base.bmp")).convert("RGB"))
    H, Wd = ground.shape[:2]
    blocked = np.zeros((H, Wd), bool)
    for c in CARRIAGEWAY:
        blocked |= (ground == c).all(-1)
    placements = os.path.join(map_dir, f"{name}_placements.csv")
    if os.path.exists(placements):
        with open(placements, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                x, y, w, h = (int(r[k]) for k in ("tile_x", "tile_y", "width", "height"))
                blocked[max(0, y):y + h, max(0, x):x + w] = True
    else:
        # A map not built yet (a new hand-over, 2026-10-25): its buildings as blocks.py
        # placed them, which Build draws as they are.
        from PIL import ImageDraw
        img = Image.new("1", (Wd, H), 0)
        d = ImageDraw.Draw(img)
        for ft in load_json(os.path.join(map_dir, f"{name}_buildings.geojson"))["features"]:
            g = ft["geometry"]
            if not ft["properties"].get("placed") or g["type"] not in ("Polygon", "MultiPolygon"):
                continue                     # (what blocks.py left to KnoxMap: Build places it later)
            for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
                d.polygon([proj.to_px(lat, lon) for lon, lat in poly[0]], fill=1)
        blocked |= np.array(img, bool)
    placed = []
    for st in structures:
        tiles = STRUCTURE_TILES.get(st["kind"])
        pt = (shapes.get(st["entry"]) or {}).get("point")
        if not tiles or pt is None:
            st["placed"] = None
            continue
        lat, lon = pt.centroid.y, pt.centroid.x
        if move is not None:
            lat, lon = move(lat, lon)
        x0, y0 = (int(round(v)) for v in proj.to_px(lat, lon))
        spot = None
        for r in range(STAND_REACH + 1):
            ring = [(x0 + dx, y0 + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if max(abs(dx), abs(dy)) == r]
            ok = [(x, y) for x, y in ring if 0 <= x < Wd and 0 <= y < H and not blocked[y, x]]
            if ok:
                spot = min(ok, key=lambda q: (q[0] - x0) ** 2 + (q[1] - y0) ** 2)
                break
        st["placed"] = list(spot) if spot else None
        if spot:
            placed += [[spot[0], spot[1], z, "Furniture", t] for z, t in tiles]
    sp = os.path.join(map_dir, f"{name}_structures.json")
    if not dry and os.path.exists(sp):
        data = load_json(sp)
        rows = data.get("tiles") or []
        rows = rows[int(data.get("listed_added") or 0):]          # this script's last run's, at the front
        data["tiles"] = placed + rows
        data["listed_added"] = len(placed)
        with open(sp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(sp + ".tmp", sp)
    return structures


# KnoxMap UK ED34 (2026-11-16): quoins, plaques and doorsteps from the listing
import re  # noqa: E402
import zlib  # noqa: E402

ED34_BLUE_SHARE = 0.10        # listed homes and inns with a blue plaque (by a hash of the entry)
ED34_QUOIN_WORDS = re.compile(r"\b(brick|stone|ashlar|rusticated|stucco|rendered|painted|flint)?\s*"
                              r"(?:long-and-short\s+|long and short\s+|toothed\s+|raised\s+)?quoins\b", re.I)
ED34_DATED = re.compile(r"\b(date ?stone|datestone|date panel|date plaque|dated (?:1[5-9]\d\d|c1[5-9]))", re.I)
ED34_FIREMARK = re.compile(r"\b(fire ?mark|fire insurance|insurance (?:mark|plaque|plate))", re.I)
ED34_ASSOCIATION = re.compile(r"\b(lived here|was born here|birthplace of|home of the|residence of)\b", re.I)


# SR4 (style review, 2026-11-16): a listed building takes its listed style's parts (design.listed_parts,
# in its palette spec: the gutter "missing" on listed brick and lime render, a Georgian brick front's
# dressings, a tarred weatherboard's white trims) in place of those export_regional.house_parts gave
# it for its old style, as house_parts gives a palette style's house them.
STYLE_PARTS = ("gutter", "window_heads", "cills", "bargeboards")


def style_fields(name: str, palette: dict) -> dict:
    """A style's palette fields: a listed style's spec (design.style_spec), else the palette's own."""
    own = [s for s in palette.get("add", []) if not (s.get("by_id_only") and "__" in s["name"])]
    if "__" in name:
        return D.style_spec(name, {"add": own})
    return next((s for s in own if s["name"] == name), {})


def listed_parts(e: dict, s: dict, entry, main: bool, home: bool, surround=None, trims=None) -> list:
    """Sets a listed building's style parts from its style's fields `s`, as export_regional.house_parts
    does a house's: its gutter, window heads (none over an upper wall of its own), cills, bargeboards
    and eaves course (a share, drawn by its list entry; white dentils only under a white cornice), the
    style's wall trims and plinth under the listing's own (`trims`), and on a home's main building the
    style's doorcase where the listing names none (`surround`). The keys it set."""
    got = []
    for k in STYLE_PARTS:
        if s.get(k):
            e[k] = s[k]
            got.append(k)
    # SR5 (2026-11-17): the listed style's roof overhang (timber frame, thatch), or none (its old
    # style's, from export_regional.house_parts, goes)
    if s.get("eaves_overhang"):
        e["eaves_overhang"] = s["eaves_overhang"]
        got.append("eaves_overhang")
    else:
        e.pop("eaves_overhang", None)
    # (drains package, 2026-11-17) a soil stack on a home only: its listed style's (cast iron)
    if home and s.get("soil_stack"):
        e["soil_stack"] = s["soil_stack"]
        got.append("soil_stack")
    else:
        e.pop("soil_stack", None)
    if s.get("window_heads") and e.get("upper_wall"):
        e["window_heads_upper"] = s.get("window_heads_upper", "none")
    style_trims = dict(s.get("wall_trim") or {})
    if s.get("plinth"):
        style_trims.setdefault("plinth", s["plinth"])
    if style_trims:
        e["wall_trim"] = {**style_trims, **(trims or {})}
        got.append("wall_trim")
    shares = s.get("eaves_course") or {}
    if shares:
        u, acc = zlib.crc32(f"eaves:{entry}".encode()) % 10000 / 10000, 0.0
        for kind, share in shares.items():
            acc += share
            if u < acc:
                if kind != "dentil_white" or (e.get("wall_trim") or {}).get("cornice") == "cornice_white":
                    e["eaves_course"] = kind
                    got.append("eaves_course")
                break
    if main and home and not surround and s.get("porch"):
        e["door_surround"] = s["porch"]
        got.append("door_surround")
    return got


def listed_ed34(e: dict, entry, text: str, main: bool, landmark: bool, era=None, home: bool = True) -> list:
    """Sets `quoins`, `plaque`, `doorstep` on a listed building's entry from its listing (KnoxMap UK
    ED34); the keys it set. Quoins where the listing names them (their material from its words, else
    the wall's: render white, flint brick; none of brick on a brick wall); a date stone or fire mark
    where it names one; else a blue plaque on a share of the main homes and inns, or where the
    listing names someone who lived there. Not on a landmark (its description has its pieces)."""
    got = []
    if landmark:
        return got
    style = str(e.get("style") or "")
    m = ED34_QUOIN_WORDS.search(text or "")
    if m:
        word = (m.group(1) or "").lower()
        kind = ("stone" if word in ("stone", "ashlar") else "white" if word in ("rusticated", "stucco", "rendered", "painted")
                else "brick" if word == "brick" else
                "white" if "render" in style or "painted" in style else "brick" if "flint" in style else None)
        if kind == "stone" and "flint" in style:
            kind = "brick"                                # flint's corners: brick (its kit's own dressings)
        if kind == "brick" and "brick" in style.split("__")[0] and "painted" not in style:
            kind = None                                   # brick quoins on a brick wall: the wall's own
        if kind:
            e["quoins"] = kind
            got.append("quoins")
    if not main:
        return got
    h = zlib.crc32(f"blue:{entry}".encode()) % 1000 / 1000
    if ED34_DATED.search(text or ""):
        e["plaque"] = "datestone"
    elif ED34_FIREMARK.search(text or ""):
        e["plaque"] = "firemark"
    elif home and (ED34_ASSOCIATION.search(text or "") or h < ED34_BLUE_SHARE):
        e["plaque"] = "blue"
    if "plaque" in e:
        got.append("plaque")
    if home and e.get("door") and (era is None or era < 1840):
        e["doorstep"] = {"steps": "stone1" if "cottage" in style or "mullion" in style or "leaded" in style
                         else "stone2"}
        if zlib.crc32(f"scraper:{entry}".encode()) % 100 < 40:
            e["doorstep"]["scraper"] = True
        got.append("doorstep")
    return got


def place_rings(map_dir: str, dry: bool) -> list[str]:
    """Each structure description with a `ring` (landmarks/*.json: OSM's barrier=wall ring it stands
    on, by its place and its centre in the description) on this map: its pieces moved so the two
    centres meet, laid at the front of <map>_structures.json after the listed ones, the ring taken
    out of the fences and the plants off its box. A rerun replaces its own; where the ring went on
    an earlier run, at the place that run recorded (`landmark_at`). Returns the names laid."""
    import glob
    import numpy as np
    from PIL import Image
    import landmark as LM
    name = os.path.basename(os.path.normpath(map_dir))
    sp, fp = (os.path.join(map_dir, f"{name}_{k}") for k in ("structures.json", "fences.geojson"))
    if dry or not (os.path.exists(sp) and os.path.exists(fp)):
        return []
    proj = map_projector(map_dir)
    info = load_json(os.path.join(map_dir, f"{name}_info.json"))
    W, H = info["width_tiles"], info["height_tiles"]
    laid = []
    for path in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "landmarks", "*.json"))):
        d = load_json(path)
        ring = d.get("ring")
        if d.get("kind") != "structure" or not ring:
            continue
        key = os.path.splitext(os.path.basename(path))[0]
        x0, y0 = proj.to_px(ring["lat"], ring["lon"])
        if not (0 <= x0 < W and 0 <= y0 < H):
            continue
        fences = load_json(fp)
        at, rest = (load_json(sp).get("landmark_at") or {}).get(key), []
        for ft in fences["features"]:
            c = ft["geometry"]["coordinates"]
            if (ft.get("properties") or {}).get("barrier") == "wall" and ft["geometry"]["type"] == "LineString" and len(c) > 7:
                px = np.array([proj.to_px(la, lo) for lo, la in c])
                mid = (px.min(0) + px.max(0)) / 2
                if np.hypot(*(mid - (x0, y0))) <= ring["radius"] and np.ptp(px, axis=0).max() <= ring["radius"]:
                    at = [int(round(v)) for v in mid]
                    continue
            rest.append(ft)
        if at is None:
            print(f"  {d['name']}: its wall ring is not on this map, not laid")
            continue
        dx, dy = at[0] - ring["centre"][0], at[1] - ring["centre"][1]
        moved = dict(d, pieces=[[lv, item, x + dx, y + dy, turn] for lv, item, x, y, turn in d["pieces"]])
        moved.pop("clear_fences", None)
        n = LM.place_structure(moved, map_dir, key, fences=False)
        with open(fp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(dict(fences, features=rest), f)
        os.replace(fp + ".tmp", fp)
        data = load_json(sp)
        data.setdefault("landmark_at", {})[key] = at
        with open(sp + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(sp + ".tmp", sp)
        bx0, by0, bx1, by1 = d["box"]
        for veg in (f"{name}_veg_base.bmp", f"{name}_veg.bmp"):
            vp = os.path.join(map_dir, veg)
            img = np.array(Image.open(vp).convert("RGB"))
            img[max(0, by0 + dy):by1 + dy + 1, max(0, bx0 + dx):bx1 + dx + 1] = 0
            Image.fromarray(img).save(vp + ".tmp.bmp", format="BMP")
            os.replace(vp + ".tmp.bmp", vp)
        laid.append(f"{d['name']} at {at} ({n} tiles)")
    return laid


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("map_dir")
    ap.add_argument("area")
    ap.add_argument("--entries", type=int, nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    # Always from the file as export_regional / roof_plan left it: a fresh
    # regional.json (no `listed` entries) becomes the new starting point, else
    # the one kept from before the last run - so a rerun starts clean.
    reg_path = os.path.join(a.map_dir, "regional.json")
    pre_path = os.path.join(a.map_dir, "regional.prelisted.json")
    regional = load_json(reg_path)
    before = json.loads(json.dumps(regional))   # as it is now (--entries keeps the other entries' work)
    fresh = not any("listed" in e for e in regional["buildings"].values())
    if not fresh:
        # Start from regional.json as it is now - a later roof_plan.py or
        # export_regional run stays - with what this script set taken back to
        # what it was before it ran (regional.prelisted.json): only its own keys.
        pre = load_json(pre_path)["buildings"]
        for oid, e in regional["buildings"].items():
            if "listed" not in e:
                continue
            was = pre.get(oid) or {}
            keys = OWNED + (LANDMARK_OWNED if "landmark" in e else ())
            for k in keys:
                if k in was:
                    e[k] = was[k]
                else:
                    e.pop(k, None)
    palette = regional["palette"]
    blds = map_buildings(a.map_dir)
    tree = STRtree([b[1] for b in blds])
    # No NHLE (the osm_lidar data level, or none fetched): no listed builds, the
    # Grade I / II* buildings built by the general rules - regional.json as
    # export_regional and roof_plan left it (a rerun's listed work taken back above).
    nhle = all(area_conf.extra(a.area, f) for f in ("nhle_polygons.geojson", "nhle_points.geojson"))
    if not nhle:
        print(f"no NHLE for {a.area} ({area_conf.level(a.area)}): no listed buildings")
    shapes = nhle_shapes(a.area) if nhle else {}
    seen_levels = lidar_levels(a.area)
    # Every entry is matched (who owns a building two entries reach, and every
    # structure, as a full run has them); only the --entries ones are designed.
    rows = LI.load(a.area) if nhle else []
    selected = {str(x) for x in a.entries} if a.entries else None

    report, styles_used, unmatched, structures = [], Counter(), [], []
    changed = {}
    # Match every entry first: a building two entries reach (two markers in
    # one terrace outline) goes to the entry whose point is nearest.
    readings, hits_of, owner = {}, {}, {}
    for row in rows:
        r = readings[row["entry"]] = L.read(row["text"], row["name"])
        if r.group != "building":
            structures.append({"entry": row["entry"], "name": row["name"], "kind": r.kind})
            continue
        hits_of[row["entry"]] = match(shapes.get(row["entry"], {}), blds, tree)
        for i, _c, _u, d in hits_of[row["entry"]]:
            if i not in owner or d < owner[i][0]:
                owner[i] = (d, row["entry"])
    shared = sum(1 for e, hs in hits_of.items() for h in hs if owner[h[0]][1] != e)
    for row in rows:
        if row["entry"] not in hits_of:
            continue
        if selected is not None and str(row["entry"]) not in selected:
            continue
        r = readings[row["entry"]]
        hits = [h for h in hits_of[row["entry"]] if owner[h[0]][1] == row["entry"]]
        if not hits:
            pt = shapes.get(row["entry"], {}).get("point")
            why = ("its building went to a nearer entry" if hits_of[row["entry"]] else
                   "outside the map" if pt is not None and not map_box(a.map_dir).contains(pt.centroid) else
                   f"no outline within {POINT_M:g} m")
            unmatched.append({"entry": row["entry"], "name": row["name"], "why": why})
            continue
        biggest = max(blds[i][1].area for i, _c, _u, _d in hits)
        for i, cover, iou, _d in hits:
            oid, geom, props = blds[i]
            main = geom.area >= MAIN_SHARE * biggest
            parent = str(props.get("parent_osm_id") or oid)
            prior = dict(regional["buildings"].get(oid) or {})
            if prior.get("loading"):
                # an industrial unit's look (export_regional.uk_units) is not a listed
                # building's: its style was read as the listing's wall (uk_uk_unit_grey__...)
                for k in ("style", "blank_upper", "blank", "loading", "flat_roof", "upper_wall", "upper_sides"):
                    prior.pop(k, None)
                regional["buildings"][oid] = prior
            lidar = {"levels": seen_levels.get(oid) or seen_levels.get(parent),
                     "style": prior.get("style")}
            spec = D.design(r, row, lidar, palette)
            e = dict(prior)
            # A landmark's description may set its style and redraw its roof plan
            # where the LiDAR's reading is wrong (lean-tos for two gabled ranges).
            lm = landmark(row["entry"], oid, a.map_dir, blds) if main else None
            if lm:
                joins = {str(j) for j in lm["desc"].get("join") or ()}
                lm = moved_with(lm, geom, a.map_dir, [b[1] for b in blds if b[0] in joins])
            if lm and lm["desc"].get("style"):
                spec["style"] = lm["desc"]["style"]
            if lm and lm["desc"].get("roof"):
                e["roof"] = lm["desc"]["roof"]
                e["hall"] = lm["desc"].get("hall", True)
            if lm and lm["desc"].get("extend"):
                e["extend"] = lm["desc"]["extend"]      # parts its outline misses (map tiles)
            if lm and lm["desc"].get("footprint"):
                e["footprint"] = lm["desc"]["footprint"]  # its own squares, in place of its outline
            if lm and lm["desc"].get("join"):
                e["join"] = lm["desc"]["join"]          # its other units, joined into it by Build
            if lm and lm["desc"].get("full_height"):
                e["full_height"] = True                 # its towers past the map's max_levels (Parliament's)
            if lm and lm["desc"].get("blank"):
                e["blank"] = True                       # no windows of Build's own: the description gives them all
            if spec.get("style"):
                e["style"] = georgian_painted(spec["style"], r, row["entry"])
                styles_used[e["style"]] += 1
            if spec.get("blank") and props.get("knox_dwelling") not in ("house", "flats"):
                e["blank"] = True                        # no windows (design: a barn's listing names none; a conversion has them)
            # A landmark the roof planner drew from the LiDAR (a church's nave
            # and tower: `hall`) keeps its storeys: they are its tower's height.
            if main and spec.get("levels") and not e.get("hall"):
                e["levels"] = spec["levels"]
            elif e.get("hall"):
                if lm and lm["desc"].get("roof"):    # the description's roof: its tallest part's storeys
                    e["levels"] = max(int(p[5]) for p in lm["desc"]["roof"])
                spec["levels"], spec["levels_from"] = e.get("levels"), "roof plan (landmark)"
            # a wall style with its own upper storey (a granary's staddles only at its foot:
            # the palette's upper_wall, as export_regional.house_parts gives a house's), its
            # storeys now known
            base = {x["name"]: x for x in palette.get("add", [])}.get((spec.get("style") or "")[3:].split("__")[0])
            if base and base.get("upper_wall") and (e.get("levels") or 1) >= 2:
                e["upper_wall"] = [f"{base['upper_wall']}_000", f"{base['upper_wall']}_016"]
            if spec.get("attic") and not e.get("attic"):
                spec["notes"].append("the listing names an attic; the roof plan made none")
            if main:
                e["door"] = spec["door"]
                if spec.get("door_surround"):
                    e["door_surround"] = spec["door_surround"]
            if spec.get("wall_trim"):
                e["wall_trim"] = spec["wall_trim"]
            if main:
                e["drains"] = True                       # every one of them has downpipes (user, 2026-10-18)
            # SR4: its listed style's parts (gutter, heads, cills, cornice, plinth, doorcase), not its old style's
            if not lm and e.get("style"):
                listed_parts(e, style_fields(e["style"], palette), row["entry"], main, r.kind in L.HOME_KINDS,
                             spec.get("door_surround"), spec.get("wall_trim"))
            # Hipped where the listing says so (regional_uk._gable makes a
            # 30-degree hip where the game can build one; else the gable stays).
            if r.has("roof.hipped") and not r.has("roof.half_hipped"):
                e["hip"] = True
            e["listed"] = {"entry": row["entry"], "grade": row["grade"], "name": row["name"]}
            # KnoxMap UK ED34: its quoins and plaque from the listing's words, a blue plaque on a
            # share of the homes and inns, a doorstep on the old ones (listed_ed34)
            listed_ed34(e, row["entry"], row["text"], main, bool(lm), r.era, r.kind in L.HOME_KINDS)
            # A landmark with a description of its own (landmarks/<entry>_*.json): it,
            # and the tiles its recipes drew, for Build (knoxbuild/landmark_uk.py).
            if lm:
                e["landmark"] = lm
                spec["notes"].append(f"built to its description ({len(lm['desc'].get('pieces', []))} pieces)")
                # The regional step's parts for an ordinary house of its style (a bay,
                # an upper floor in a wall of its own, a porch: export_regional
                # house_parts) are not a landmark's: it has only what its listing or
                # its description names (a Victorian bay on a 1672 meeting house).
                for k in ("bay", "upper_wall"):
                    e.pop(k, None)
                surround = lm["desc"].get("door_surround", spec.get("door_surround"))
                spec["door_surround"] = surround          # the report says what Build gets
                if surround:
                    e["door_surround"] = surround
                else:
                    e.pop("door_surround", None)
            changed[oid] = e
            report.append({**spec, "osm_id": oid, "main": main, "nhle_cover": round(cover, 2),
                           "nhle_iou": round(iou, 2), "lidar_levels": lidar["levels"],
                           "was": {k: (regional["buildings"].get(oid) or {}).get(k) for k in ("style", "levels")}})

    # A landmark Build would lay out off its own building stops a whole run here, before anything
    # is written. Single entries (--entries: one being described) are only warned.
    if MISPLACED and not a.entries:
        print(f"FAILED: {len(MISPLACED)} listed buildings are not the size their description was written for "
              f"(nothing written):")
        for line in MISPLACED:
            print(f"  {line}")
        print("  If the building should be that size, its outline went wrong in an earlier step; "
              "else describe it again on this map.")
        return 1

    # The palette's own styles stay; a rerun's listed-only styles are made afresh.
    # (Ours are "uk_<wall>__<roof>__<window>"; another by-id style - housing_kit's
    # uk_estate_70s, 2026-10-19 - is the palette's own.)
    own = [s for s in palette.get("add", []) if not (s.get("by_id_only") and "__" in s["name"])]
    own_names = {s["name"] for s in own}
    new_styles = [D.style_spec(n, {"add": own}) for n in sorted(styles_used) if n not in own_names]
    print(f"{len(rows)} entries: {len(report)} map buildings matched to "
          f"{len({x['entry'] for x in report})} entries; no building found for {len(unmatched)}; "
          f"{len(structures)} structures (not built here); {shared} buildings two entries reached, "
          f"given to the nearer")
    print("  not matched:", dict(Counter(u["why"] for u in unmatched)))
    print("  styles:", dict(styles_used.most_common()))
    print("  new styles in the palette:", [s["name"] for s in new_styles])
    print("  levels from:", dict(Counter(x.get("levels_from", "-").split(" (")[0] for x in report if x["main"])))
    print("  doors:", dict(Counter((x["door"], x["door_from"]) for x in report if x["main"]).most_common(8)))
    print("  storeys changed:", sum(1 for x in report if x["main"] and x.get("levels")
                                     and x["was"]["levels"] not in (None, x["levels"])),
          " style changed:", sum(1 for x in report if x.get("style") and x["was"]["style"] != x["style"]))
    report_path = os.path.join(a.map_dir, "listed_buildings.json")
    if a.entries and not fresh and os.path.exists(report_path):
        # only some entries redone: the rest of the report as the last run left it
        done = {str(x) for x in a.entries}
        last = load_json(report_path)
        report = [x for x in last.get("buildings", []) if str(x["entry"]) not in done] + report
        unmatched = [x for x in last.get("unmatched", []) if str(x.get("entry")) not in done] + unmatched
    out = {"map": os.path.basename(os.path.normpath(a.map_dir)), "buildings": report,
           "unmatched": unmatched, "structures": structures, "new_styles": new_styles}
    with open(os.path.join(a.map_dir, "listed_buildings.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    place_structures(a.map_dir, shapes, structures, a.dry_run)
    print("  structures:", [(x["kind"], x["name"][:30], x.get("placed")) for x in structures if x.get("placed") is not None],
          f"({sum(1 for x in structures if x.get('placed') is None)} not placed: walls, bridges, or off the map)")
    print("  ruins:", place_rings(a.map_dir, a.dry_run) or "none")
    with open(os.path.join(a.map_dir, "listed_buildings.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if a.dry_run:
        print("dry run: regional.json and structures.json not changed")
        return 0
    if fresh:
        shutil.copyfile(reg_path, pre_path)
    if a.entries and not fresh:
        # Only some entries were redone: every other listed building stays as the
        # last run left it, with the styles it uses.
        done = {str(x) for x in a.entries}
        kept = {oid: e for oid, e in before["buildings"].items()
                if "listed" in e and str(e["listed"]["entry"]) not in done and oid not in changed}
        changed = {**kept, **changed}
        used = {e.get("style") for e in kept.values()}
        names = {s["name"] for s in own + new_styles}
        new_styles += [s for s in before["palette"].get("add", [])
                       if s.get("by_id_only") and s["name"] in used and s["name"] not in names]
    regional["buildings"].update(changed)
    palette["add"] = own + new_styles
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(regional, f, indent=1)
    print(f"wrote {reg_path}: {len(changed)} buildings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
