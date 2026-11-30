"""Car parks laid out from their polygon (PLAN K; design agreed with the user, 2026-11-10).

    python car_parks.py <map dir> [--only osm_id,...] [--pictures] [--dry]

Each surface car park OSM maps (amenity=parking, not multi-storey, underground, a lay-by or
street-side) is laid out by carparks/car_park_layout.py - up to three rectangles on the grid,
bay rows, aisles, islands and a supermarket's own zones by CP-SAT - and written into the map:

- the ground (`<map>_ground_base.bmp`, which Build reads): tarmac (DARK_ASPHALT), footway
  (PAVING), the islands and the squares the rectangles left over grass (MEDIUM_GRASS), a
  left-over square beside a building or a pavement footway; the vegetation cleared off them, one
  of our English trees (island_tree) on each island. Both files as they were before this step are kept
  beside them (*.precarparks.bmp) and taken afresh whenever another step has written them since;
- `<map>_car_parks.json`: {"tiles": [[x, y, z, layer, tile], ...]} - bay lines, the hatched
  spaces and zebras, lamps, trolley parks and shelters, recycling bins - which Build lays
  (knoxbuild/car_parks_uk.py); "stalls": the bays, Build's ParkingStall zones in place of its
  own grid over these car parks ("solved": their boxes); "lots": what was made of each.

Runs after listed (the roads, kerbs and regional fronts final), before Build. --pictures draws
each car park's plan (out/car_parks/<map>/<osm_id>.png); --dry writes nothing into the map.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # src: our packages
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ground"))   # plotlib: OSM where Generate put it

import car_park_layout as CL  # noqa: E402
from generator import pz_colors as C  # noqa: E402

# A multi-storey's ground level is laid as a surface car park (LOG 2026-11-13: Sainsbury's deck
# in Alton, building=roof, no building placed, was bare tarmac); one Build places as a building
# keeps its squares (the mask leaves buildings out).
SKIP_PARKING = {"underground", "layby", "lane", "street_side", "rooftop", "sheds", "carports"}
PUBLIC = {None, "yes", "public", "permissive"}
STORE_REACH_M = 80          # a superstore this near a car park, facing it, has it as its own (export_regional)
FOOT_NEAR = 2               # a left-over square this near a building is footway, not grass
LINES = "street_trafficlines_01_"
WHITE, YELLOW = 8, 24       # street_trafficlines_01: fresh white / fresh yellow blocks (markings.py)
EDGE = {"W": 0, "N": 2, "E": 4, "S": 6}
LAMP_UK = {"N": "street_lighting_uk_01_0", "E": "street_lighting_uk_01_1",
           "S": "street_lighting_uk_01_2", "W": "street_lighting_uk_01_3"}
LAMP_VANILLA = {"N": "lighting_outdoor_01_8", "E": "lighting_outdoor_01_9",
                "S": "lighting_outdoor_01_10", "W": "lighting_outdoor_01_11"}
RAIL = {"W": "fixtures_railings_01_48", "N": "fixtures_railings_01_49"}   # superstore_uk's trolley rails
BOTTLE_BANK = "trashcontainers_01_18"   # with UK assets off (ours: OBJECTS)
CACHE = os.path.join(ukpaths.KNOX, "cache", "car_parks", "plans.json")
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


ISLAND_TREES = ("sycamore", "ash", "beech", "horse_chestnut")   # amenity trees, our English sheets


def island_tree(x: int, y: int, uk: bool) -> tuple:
    """An island's tree on the vegetation bitmap: one of our English trees (asset_creator
    uk_trees, its normal size), the species turning with the square; vanilla's plain tree with UK
    assets off or without asset_creator (Rules.txt has that rule on any ground)."""
    if uk:
        try:
            sys.path.insert(0, os.path.join(ukpaths.ASSETS or "", "Tile_creator", "src"))
            import uk_trees as UKT
            return UKT.rule_colour(ISLAND_TREES[(x * 7 + y * 3) % len(ISLAND_TREES)], "n")
        except Exception:        # noqa: BLE001
            pass
    return C.TREES


def _digest(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _is(img, colours) -> np.ndarray:
    out = np.zeros(img.shape[:2], bool)
    for c in colours:
        out |= np.all(img == c, axis=-1)
    return out


# ---------------------------------------------------------------- the map's car parks

def car_parks(map_dir, info, proj) -> list:
    """[(osm_id, tags, polygon in tiles)] for the surface car parks, moved with the roads."""
    from shapely.geometry import Polygon
    import plotlib as P
    out = []
    for f in P.osm_features(map_dir, info, proj):
        t = f.tags
        if t.get("amenity") != "parking" or t.get("parking") in SKIP_PARKING or f.kind != "way":
            continue
        if len(f.geometry) < 4 or f.geometry[0] != f.geometry[-1]:
            continue
        poly = Polygon([proj.to_px(la, lo) for la, lo in f.geometry]).buffer(0)
        if poly.is_empty or poly.area < CL.MIN_SIDE * CL.MIN_SIDE:
            continue
        out.append((f.osm_id, t, poly))
    # a superstore's car park deck its outline had in OSM (buildings/decks.py)
    name = os.path.basename(os.path.normpath(map_dir))
    bpath = os.path.join(map_dir, f"{name}_buildings.geojson")
    if os.path.exists(bpath):
        for ft in json.load(open(bpath, encoding="utf-8"))["features"]:
            p = ft["properties"]
            for k, ring in enumerate(p.get("knox_deck") or []):
                poly = Polygon([proj.to_px(la, lo) for lo, la in ring]).buffer(0)
                if not poly.is_empty:
                    out.append((f"{p.get('osm_id')}deck{k}", {
                        "amenity": "parking", "parking": "surface", "access": "customers",
                        "name": f"{p.get('name') or ''} car park".strip(), "knox_deck_of": str(p.get("osm_id"))}, poly))
    return out


def _raster(polys, W, H) -> np.ndarray:
    img = Image.new("1", (W, H), 0)
    d = ImageDraw.Draw(img)
    for p in polys:
        for g in getattr(p, "geoms", [p]):
            d.polygon([(x, y) for x, y in g.exterior.coords], fill=1)
    return np.array(img, bool)


def buildings_mask(map_dir, name, proj, W, H) -> tuple[np.ndarray, dict]:
    """The squares under any building outline, and {osm id: outline in tiles}. A roof on posts
    (building=roof: a canopy, a car park's deck) is no building here - Build lays none, and
    Sainsbury's multi-storey deck in Alton was left bare tarmac under it (LOG 2026-11-13)."""
    from shapely.geometry import Polygon
    data = json.load(open(os.path.join(map_dir, f"{name}_buildings.geojson"), encoding="utf-8"))
    outlines = {}
    for ft in data.get("features", []):
        if (ft.get("properties") or {}).get("building") == "roof":
            continue
        g = ft.get("geometry") or {}
        rings = g.get("coordinates") or []
        if g.get("type") == "MultiPolygon":
            rings = [r[0] for r in rings]
        elif g.get("type") == "Polygon":
            rings = rings[:1]
        else:
            continue
        for ring in rings:
            if len(ring) >= 4:
                p = Polygon([proj.to_px(la, lo) for lo, la in ring]).buffer(0)
                if not p.is_empty:
                    outlines.setdefault(str(ft["properties"].get("osm_id")), []).append(p)
    mask = _raster([p for ps in outlines.values() for p in ps], W, H)
    return mask, outlines


def superstores(map_dir, outlines, mpt) -> list:
    """[(outline, front, door square)] for the superstores regional.json marked: the door the
    middle of the outline's front side, a square outside it (Build's own door is the middle of the
    longest unbroken run of that wall, superstore_uk.store_front - near enough to aim at)."""
    path = os.path.join(map_dir, "regional.json")
    if not os.path.exists(path):
        return []
    from shapely.ops import unary_union
    reg = json.load(open(path, encoding="utf-8")).get("buildings", {})
    out = []
    for oid, e in reg.items():
        if not e.get("superstore") or not e.get("front"):
            continue
        base = oid.split("u")[0]
        ps = outlines.get(oid) or outlines.get(base)
        if not ps:
            continue
        o = unary_union(ps)
        x0, y0, x1, y1 = o.bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        door = {"N": (cx, y0 - 1), "S": (cx, y1), "W": (x0 - 1, cy), "E": (x1, cy)}[e["front"]]
        out.append((o, e["front"], (int(door[0]), int(door[1])), str(oid)))
    return out


def _store_for(poly, stores, mpt, deck_of=None, decked=frozenset()):
    """The superstore whose front faces this car park within reach, or None. A store with a deck of
    its own (buildings/decks.py: `decked`) has that one only - Waitrose, facing its deck, took the
    industrial estate's car park beyond it too (LOG 2026-11-13 #4)."""
    best = None
    for o, front, door, oid in stores:
        if oid in decked and oid != deck_of:
            continue
        d = o.distance(poly)
        if d * mpt > STORE_REACH_M:
            continue
        c, s = poly.centroid, o.centroid
        faces = {"N": c.y < s.y, "S": c.y > s.y, "W": c.x < s.x, "E": c.x > s.x}[front]
        if faces and (best is None or d < best[0]):
            best = (d, door)
    return best[1] if best else None


LINK_MAX = 16               # squares: a car park's way in this near the street network is joined to it
LINK_WIDTH = 3
LINK_TRIES = 200            # aisle squares tried, nearest the street first, for a clear way out
NARROW_GAP = 3              # squares: the last pass's lane a square wide joins a gap this short


def _gardens(map_dir, name, H, W) -> np.ndarray:
    """The squares of homes' plots (plots2.py): no lane is laid across a garden."""
    path = os.path.join(map_dir, f"{name}_plots.npz")
    if not os.path.exists(path):
        return np.zeros((H, W), bool)
    z = np.load(path)
    plot, home = z["plot"], z["home"]
    if plot.shape != (H, W) or not len(home):
        return np.zeros((H, W), bool)
    return (plot > 0) & home[np.clip(plot - 1, 0, len(home) - 1)]


def _street_links(ground, solid, parks_mask, gardens=None, net=None, width=LINK_WIDTH, reach=LINK_MAX):
    """link(x, y, taken, veg) -> squares painted: from a car park's way in (map square x, y) a
    straight tarmac lane LINK_WIDTH wide to the nearest of the street network - carriageway, an OSM
    lane outside the car parks (worn tarmac), or the pavement beside a road (a dropped kerb, as
    streets/tidy.py joins a lane) - when it is more than a square and no more than LINK_MAX away
    and no building, water or home's garden stands in the way (LOG 2026-11-13: lanes the
    straightening left a few squares short, verges and pavements between car parks and their
    street; 24 of Alton's 47 car parks had no tarmac way to a street). `net`: what counts as the
    street network instead (the last pass: leading()); `width`, `reach`: the lane's width and
    longest run (the last pass's narrow join over a short gap)."""
    H, W = ground.shape[:2]
    if net is None:
        carriage = _is(ground, (C.MEDIUM_ASPHALT,))
        net = carriage | (_is(ground, (C.DARKEST_ASPHALT,)) & ~parks_mask)
        net |= _is(ground, (C.PALE_CONCRETE,)) & ndimage.binary_dilation(carriage, iterations=4)
    dist, (iy, ix) = ndimage.distance_transform_edt(~net, return_indices=True)
    blocked = solid | _is(ground, (C.WATER,))
    paved = _is(ground, (C.DARKEST_ASPHALT, C.MEDIUM_ASPHALT))
    if gardens is not None:
        blocked = blocked | gardens

    def link(x, y, taken, veg, own=None) -> int:
        """`own`: (x0, y0, mask) the car park's own left-over squares, which the lane may cross."""
        if not (0 <= x < W and 0 <= y < H) or not 1.5 < dist[y, x] <= reach:
            return 0

        def free(px, py):
            if not taken[py, px]:
                return True
            if own is None:
                return False
            ox, oy, m = own
            lx, ly = px - ox, py - oy
            return 0 <= ly < m.shape[0] and 0 <= lx < m.shape[1] and bool(m[ly, lx])
        tx, ty = int(ix[y, x]), int(iy[y, x])
        steps = max(abs(tx - x), abs(ty - y))
        line = {(round(x + (tx - x) * t / steps), round(y + (ty - y) * t / steps)) for t in range(steps + 1)}
        half = width // 2
        along_y = abs(ty - y) >= abs(tx - x)
        wide = {(px + (k if along_y else 0), py + (0 if along_y else k))
                for px, py in line for k in range(-half, width - half)}
        path = [(px, py) for px, py in wide if 0 <= px < W and 0 <= py < H
                and not net[py, px] and free(px, py)]
        if any(blocked[py, px] for px, py in path):
            return 0
        for px, py in path:
            if not paved[py, px]:                    # a worn lane or carriageway it starts from stays
                ground[py, px] = C.DARK_ASPHALT
            if veg[py, px][0] != 12:                 # lamps, bins and kerbs stay
                veg[py, px] = C.VEG_NOTHING
            taken[py, px] = True
        return len(path)
    link.dist, link.reach = dist, reach
    return link


def leading(ground, poly_mask) -> np.ndarray:
    """Tarmac outside the car park (poly_mask) that leads to a street: carriageway, the pavement
    beside it (a dropped kerb), and every piece of tarmac - worn, a car park's laid out before this
    one - joined to them."""
    road = _is(ground, (C.MEDIUM_ASPHALT,))
    tarmac = _is(ground, (C.DARK_ASPHALT, C.DARKEST_ASPHALT, C.MEDIUM_ASPHALT))
    tarmac |= _is(ground, (C.PALE_CONCRETE,)) & ndimage.binary_dilation(road, iterations=4)
    tarmac &= ~poly_mask
    lab, _n = ndimage.label(tarmac)
    keep = np.unique(lab[road & tarmac])
    return np.isin(lab, keep[keep > 0])


def _link_aisles(link, plan, x0, y0, taken, veg, own=None) -> int:
    """From the plan's aisle squares nearest the street, the nearest first, a lane by `link` from
    the first that has a clear way; squares painted."""
    aisle = plan.squares == CL.TARMAC
    for bb in plan.bays:
        aisle[bb.y:bb.y + bb.h, bb.x:bb.x + bb.w] = False
    ys, xs = np.nonzero(aisle)
    return _link_from(link, xs + x0, ys + y0, taken, veg, own)


def _link_from(link, xs, ys, taken, veg, own=None) -> int:
    """A lane by `link` from the first of these map squares, nearest the street first, that has a
    clear way; squares painted."""
    d = link.dist[ys, xs]
    for i in np.argsort(d, kind="stable")[:LINK_TRIES]:
        if d[i] > link.reach:
            break
        made = link(int(xs[i]), int(ys[i]), taken, veg, own)
        if made:
            return made
    return 0


def _last_links(placed, ground, veg, solid, parks_mask, gardens, taken) -> int:
    """Once every car park is laid out: a piece whose tarmac still leads to no street gets a lane
    from that tarmac - its aisles and any lane or yard joined to them - to the nearest tarmac that
    does, across other car parks' left-over grass too (`taken` without it). Whether a lane leads
    anywhere is known only now (LOG 2026-11-14: an Odiham car park met an OSM lane stub that ended
    at a later car park's grass corner, a building between its aisles and that car park). Failing
    a lane LINK_WIDTH wide, one a square wide over a gap of NARROW_GAP squares or less (that stub's
    end was two squares from the car park, between two homes' gardens). Again while a pass joins
    one: a car park joined late may be what an earlier one was waiting for (that Odiham car park
    came before the one its stub ends at)."""
    made, again, joined = 0, True, set()
    while again:
        again, leads = False, None
        for n, (_oid, plan, x0, y0) in enumerate(placed):
            if n in joined:                  # one lane each, so a lane that leads nowhere ends it
                continue
            if leads is None:
                leads = leading(ground, np.zeros(ground.shape[:2], bool))
                lab, _n = ndimage.label(_is(ground, (C.DARK_ASPHALT, C.DARKEST_ASPHALT, C.MEDIUM_ASPHALT)))
            h, w = plan.squares.shape
            own = plan.squares == CL.TARMAC
            if (leads[y0:y0 + h, x0:x0 + w] & own).any():
                continue
            ks = np.unique(lab[y0:y0 + h, x0:x0 + w][own])
            ys, xs = np.nonzero(np.isin(lab, ks[ks > 0]))
            if not len(xs):
                continue
            got = _link_from(_street_links(ground, solid, parks_mask, gardens, net=leads), xs, ys, taken, veg) \
                or _link_from(_street_links(ground, solid, parks_mask, gardens, net=leads, width=1, reach=NARROW_GAP),
                              xs, ys, taken, veg)
            if got:
                made += got
                joined.add(n)
                again, leads = True, None
    return made


def entrances(mask, ground, inside_poly, leads=None) -> list:
    """Squares of the mask where a way in meets it: beside carriageway (MEDIUM or DARKEST
    asphalt) or car-park tarmac outside the polygon (an aisle OSM maps running out to the road);
    one per run of them, the two longest runs - those meeting tarmac that leads to a street
    (`leads`, from leading()) first (LOG 2026-11-14: Sainsbury's multi-storey took the two stubs
    of ramp aisle OSM runs out of its north side, dead ends, over its way in from the car park
    below). Failing any, the mask square nearest a road."""
    road = _is(ground, (C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT)) | (_is(ground, (C.DARK_ASPHALT,)) & ~inside_poly)
    cross = ndimage.generate_binary_structure(2, 1)
    near = ndimage.binary_dilation(road, structure=cross) & mask
    goes = ndimage.binary_dilation(road & leads, structure=cross) if leads is not None else near
    lab, n = ndimage.label(near, structure=np.ones((3, 3)))
    runs = []
    for k in range(1, n + 1):
        here = lab == k
        ys, xs = np.nonzero(here)
        cx, cy = xs.mean(), ys.mean()
        i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        runs.append((bool((here & goes).any()), len(xs), int(xs[i]), int(ys[i])))
    runs.sort(reverse=True)
    if runs:
        return [(x, y) for _g, _n, x, y in runs[:2]]
    if not road.any():
        return []
    dist, (iy, ix) = ndimage.distance_transform_edt(~road, return_indices=True)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    i = int(np.argmin(dist[ys, xs]))
    return [(int(xs[i]), int(ys[i]))]


# ---------------------------------------------------------------- plan cache

def _plan_to_json(p: CL.Plan) -> dict:
    return {"rects": p.rects, "shape": list(p.squares.shape), "squares": p.squares.ravel().tolist(),
            "bays": [b.__dict__ for b in p.bays], "zebra": p.zebra, "objects": p.objects, "note": p.note}


def _plan_from_json(d: dict) -> CL.Plan:
    sq = np.array(d["squares"], np.int8).reshape(d["shape"])
    return CL.Plan(rects=[tuple(r) for r in d["rects"]], squares=sq, bays=[CL.Bay(**b) for b in d["bays"]],
                   zebra=[tuple(z) for z in d["zebra"]], objects=[tuple(o) for o in d["objects"]], note=d["note"])


def _load_cache() -> dict:
    try:
        return json.load(open(CACHE, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict):
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    tmp = f"{CACHE}.{os.getpid()}.tmp"
    json.dump(cache, open(tmp, "w", encoding="utf-8"), default=lambda o: o.item())   # numpy ints
    os.replace(tmp, CACHE)


# ---------------------------------------------------------------- written into the map

def _bay_lines(bays, x0, y0) -> list:
    """Each bay's lines: both sides along its depth and its back, on squares of the bay
    (a line two bays share drawn once); accessible bays in yellow."""
    seen = {}
    for b in bays:
        if b.kind in ("hatch", "recycling"):      # the recycling point is a paved pad, not bays
            continue
        colour = YELLOW if b.kind == "accessible" else WHITE
        X, Y = b.x + x0, b.y + y0
        if b.aisle in "NS":
            sides = [(X, y, "W") for y in range(Y, Y + b.h)] + [(X + b.w - 1, y, "E") for y in range(Y, Y + b.h)]
            back_y = Y + b.h - 1 if b.aisle == "N" else Y
            sides += [(x, back_y, OPPOSITE[b.aisle]) for x in range(X, X + b.w)]
        else:
            sides = [(x, Y, "N") for x in range(X, X + b.w)] + [(x, Y + b.h - 1, "S") for x in range(X, X + b.w)]
            back_x = X + b.w - 1 if b.aisle == "W" else X
            sides += [(back_x, y, OPPOSITE[b.aisle]) for y in range(Y, Y + b.h)]
        for x, y, e in sides:
            key = (x + 1, y, "W") if e == "E" else (x, y + 1, "N") if e == "S" else (x, y, e)
            if key not in seen or colour == YELLOW:
                seen[key] = (x, y, e, colour)
    # one line a layer on a square: a second (a side line meeting the back line) on another layer, or
    # the game keeps only one of them (sports.py does the same with its pitch lines)
    layers = ("FloorGrime2", "FloorOverlay", "FloorGrime")
    used: dict = {}
    out = []
    for x, y, e, colour in seen.values():
        k = used.get((x, y), 0)
        if k < len(layers):
            out.append([x, y, 0, layers[k], LINES + str(colour + EDGE[e])])
            used[(x, y)] = k + 1
    return out


OBJECTS = "car_park_uk_01_"                 # asset_creator src/car_park_objects.py
SHELTER = {"NS": [0, 1, 2], "EW": [3, 4, 5]}  # the trolley shelter's pieces, north / west end first
IGLOOS = [6, 7, 8]                           # bottle banks: green, brown, clear
CLOTHES = {"S": 9, "E": 10, "N": 11, "W": 12}  # the clothes bank, its chute facing that way
MARKS = "car_park_markings_uk_01_"           # asset_creator src/car_park_markings.py
SYMBOL = (3, 2)                              # a bay symbol: 3 squares across the bay, 2 along it


def _mark_slots() -> dict:
    """The bay markings' name -> slot (asset_creator's car_park_markings_slots.json); {} without it."""
    try:
        path = os.path.join(ukpaths.ASSETS or "", "src", "car_park_markings_slots.json")
        return json.load(open(path, encoding="utf-8"))["slots"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _symbol(slots, name, X, Y, aisle) -> list:
    """A bay symbol's pieces, one square in from the bay's aisle end, read from the aisle."""
    sx, sy = {"N": (X, Y + 1), "S": (X, Y + 2), "W": (X + 1, Y), "E": (X + 2, Y)}[aisle]
    w, l = SYMBOL
    mw, mh = (w, l) if aisle in "NS" else (l, w)
    out = []
    for gy in range(mh):
        for gx in range(mw):
            k = slots.get(f"{name}_{aisle}_{gx}{gy}")
            if k is not None:
                out.append([sx + gx, sy + gy, 0, "FloorGrime", MARKS + str(k)])
    return out


def _recycling_point(bays, x0, y0) -> list:
    """The banks in one row a square in from the back of the recycling pad, a square apart, facing the aisle:
    the clothes bank first, then the igloos (green, brown, clear) while there is room."""
    if not bays:
        return []
    aisle = bays[0].aisle
    back = []
    for b in bays:
        X, Y = b.x + x0, b.y + y0
        if aisle in "NS":
            y = Y + b.h - 2 if aisle == "N" else Y + 1
            back += [(x, y) for x in range(X, X + b.w)]
        else:
            x = X + b.w - 2 if aisle == "W" else X + 1
            back += [(x, y) for y in range(Y, Y + b.h)]
    back = sorted(set(back))[1::2]                # every other square, one in from the end
    sprites = [CLOTHES[aisle]] + IGLOOS * len(back)
    return [[x, y, 0, "Furniture", OBJECTS + str(k)] for (x, y), k in zip(back, sprites)]


def tiles_for(plan: CL.Plan, x0, y0, uk: bool) -> list:
    from roadgraph import decals
    out = _bay_lines(plan.bays, x0, y0)
    slots = _mark_slots() if uk else {}
    for b in plan.bays:
        X, Y = b.x + x0, b.y + y0
        cells = [(x, y) for x in range(X, X + b.w) for y in range(Y, Y + b.h)]
        along = b.aisle in "NS"              # the bay's depth runs along y
        cx, cy = X + b.w // 2, Y + b.h // 2
        if b.kind in ("accessible", "parent") and slots:
            out += _symbol(slots, "accessible" if b.kind == "accessible" else "parent_child", X, Y, b.aisle)
        elif b.kind == "hatch" and uk:
            if slots:
                # the transfer zone's hatching; its sides are the bays' own lines, its ends a box line
                for x, y in cells:
                    end = ("N" if y == Y else "S" if y == Y + b.h - 1 else "fill") if along else                         ("W" if x == X else "E" if x == X + b.w - 1 else "fill")
                    out.append([x, y, 0, "FloorGrime", MARKS + str(slots[f"hatch_{end}"])])
            else:
                out += [[x, y, 0, "FloorGrime", decals.tile("box_fill")] for x, y in cells]
        elif b.kind == "trolley":
            if uk:
                # the trolley shelter down the bay's middle, three squares, one in from each end
                run = [(cx, Y + k) for k in (1, 2, 3)] if along else [(X + k, cy) for k in (1, 2, 3)]
                out += [[x, y, 0, "Furniture", OBJECTS + str(k)]
                        for (x, y), k in zip(run, SHELTER["NS" if along else "EW"])]
            else:
                rail = RAIL["W"] if along else RAIL["N"]
                run = [(cx, cy + k) for k in (-1, 0, 1)] if along else [(cx + k, cy) for k in (-1, 0, 1)]
                out += [[x, y, 0, "Furniture", rail] for x, y in run]
        elif b.kind == "recycling" and not uk:
            out.append([cx, cy, 0, "Furniture", BOTTLE_BANK])
    if uk:
        out += _recycling_point([b for b in plan.bays if b.kind == "recycling"], x0, y0)
    if uk:
        for x, y, ax in plan.zebra:
            out.append([x + x0, y + y0, 0, "FloorGrime", decals.tile("zebra_EW" if ax == "EW" else "zebra_NS")])
    lamps = LAMP_UK if uk else LAMP_VANILLA
    for kind, x, y, facing in plan.objects:
        if kind == "lamp":
            out.append([x + x0, y + y0, 0, "Furniture", lamps[facing or "N"]])
        elif kind == "trolley_park":
            out.append([x + x0, y + y0, 0, "Furniture", RAIL["W"]])
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    map_dir = args[0]
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    pictures, dry = "--pictures" in sys.argv, "--dry" in sys.argv
    name = os.path.basename(os.path.normpath(map_dir))
    info = json.load(open(os.path.join(map_dir, f"{name}_info.json"), encoding="utf-8"))
    from buildings import blocks as B
    from knoxbuild import assets_uk
    b = info["bbox"]
    proj = B.Projector.build(b["south"], b["west"], b["north"], b["east"], info["meters_per_tile"],
                             info.get("rotation") or 0.0, warp=info.get("warp"))
    mpt = info["meters_per_tile"]
    uk = not assets_uk.off(map_dir)

    gpath = os.path.join(map_dir, f"{name}_ground_base.bmp")
    vpath = os.path.join(map_dir, f"{name}_veg_base.bmp")
    state_path = os.path.join(map_dir, f"{name}_car_parks_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    for f in (gpath, vpath):             # each as it was before this step (kerbs.py's way)
        keep = f.replace(".bmp", ".precarparks.bmp")
        if not os.path.exists(keep) or state.get(os.path.basename(f)) != _digest(f):
            if not dry:
                shutil.copy(f, keep)
    src = lambda f: f.replace(".bmp", ".precarparks.bmp") if os.path.exists(f.replace(".bmp", ".precarparks.bmp")) else f
    ground = np.array(Image.open(src(gpath)).convert("RGB"))
    veg = np.array(Image.open(src(vpath)).convert("RGB"))
    H, W = ground.shape[:2]

    built, outlines = buildings_mask(map_dir, name, proj, W, H)
    solid = built
    built = ndimage.binary_dilation(built, iterations=1)
    stores = superstores(map_dir, outlines, mpt)
    # carriageway and pavement; worn tarmac (DARKEST) is a street outside a car park, but inside one
    # it is the aisles OSM maps as service ways - the car park's own
    street = _is(ground, (C.MEDIUM_ASPHALT, C.PALE_CONCRETE))
    worn = _is(ground, (C.DARKEST_ASPHALT,))
    tarmac = _is(ground, (C.DARK_ASPHALT,))
    pavement = _is(ground, (C.PALE_CONCRETE, C.PAVING))
    cache = _load_cache()
    tiles, stalls, solved, lots = [], [], [], []
    taken = np.zeros((H, W), bool)       # squares an earlier car park already laid out
    t0 = time.time()
    parks = car_parks(map_dir, info, proj)
    parks_mask, gardens = _raster([p for _o, _t, p in parks], W, H), _gardens(map_dir, name, H, W)
    link = _street_links(ground, solid, parks_mask, gardens)
    soft = np.zeros((H, W), bool)        # squares car parks left over as grass or footway
    placed = []                          # (osm_id, plan, x0, y0) of each piece laid out
    decked = frozenset(t["knox_deck_of"] for _o, t, _p in parks if t.get("knox_deck_of"))
    linked = 0
    for oid, tags, poly in sorted(parks, key=lambda p: -p[2].area):
        if only and str(oid) not in only:
            continue
        x0, y0, x1, y1 = (int(v) for v in poly.bounds)
        x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
        x1, y1 = min(W, x1 + 3), min(H, y1 + 3)
        if x1 - x0 < CL.MIN_SIDE or y1 - y0 < CL.MIN_SIDE:
            continue
        inside_all = _raster([poly], W, H)
        inside = inside_all[y0:y1, x0:x1]
        leads = leading(ground, inside_all)[y0:y1, x0:x1]
        meets_lead = ndimage.binary_dilation(leads, structure=ndimage.generate_binary_structure(2, 1))
        g = ground[y0:y1, x0:x1]
        whole = inside & ~built[y0:y1, x0:x1] & ~street[y0:y1, x0:x1] & ~(worn[y0:y1, x0:x1] & ~inside) \
            & ~taken[y0:y1, x0:x1]
        if tags.get("knox_deck_of"):
            # a deck (buildings/decks.py) stood inside its store's outline, which Generate floored
            # with pale concrete - the pavement's colour: its squares are its own all the same
            whole = inside & ~built[y0:y1, x0:x1] & ~taken[y0:y1, x0:x1]
        door = _store_for(poly, stores, mpt, tags.get("knox_deck_of"), decked)
        v = veg[y0:y1, x0:x1]
        street_piece = v[..., 0] == 12   # lamps, bins and kerbs on the vegetation bitmap stay
        # the left-over squares: footway beside a building or a pavement, grass elsewhere
        near_b = ndimage.binary_dilation(built[y0:y1, x0:x1], iterations=FOOT_NEAR)
        near_p = ndimage.binary_dilation(pavement[y0:y1, x0:x1] & ~inside, iterations=1)
        # Each piece of the car park a footpath, building or street cuts it into, laid out as a car
        # park of its own, with its own ways in (LOG 2026-11-13): the rectangles keep to the first
        # one's piece, and Turk Street's lower half, where its lanes come in, was left as grass.
        lab, n = ndimage.label(whole)
        sizes = ndimage.sum(whole, lab, range(1, n + 1)) if n else []
        pieces = [lab == k + 1 for k in sorted(range(n), key=lambda k: -sizes[k])
                  if sizes[k] >= CL.MIN_SIDE * CL.MIN_SIDE] or [whole]
        laid = np.zeros_like(whole)
        for pi, mask in enumerate(pieces):
            # what a row of bays may be reached straight from: carriageway, or tarmac outside the polygon
            road = (_is(g, (C.MEDIUM_ASPHALT,)) | ((worn[y0:y1, x0:x1] | tarmac[y0:y1, x0:x1]) & ~inside)) & ~mask
            lot = CL.Lot(mask=mask, entrances=entrances(mask, g, inside, leads), road=road,
                         door=(door[0] - x0, door[1] - y0) if door else None,
                         supermarket=door is not None,
                         pay=tags.get("access") in PUBLIC and door is None)
            key = CL.shape_key(lot)
            if key in cache:
                plan = _plan_from_json(cache[key]) if cache[key] else None
            else:
                plan = CL.layout(lot)
                cache[key] = _plan_to_json(plan) if plan else None
            if plan is None:
                continue
            if pictures:
                out_dir = os.path.join(ukpaths.UK, "out", "car_parks", name)
                os.makedirs(out_dir, exist_ok=True)
                CL.picture(plan, lot, os.path.join(out_dir, f"{oid}{'_' + str(pi) if pi else ''}.png"))
            sq = plan.squares
            here = sq != CL.NONE
            laid |= here
            taken[y0:y1, x0:x1] |= here
            left = sq == CL.LEFT
            paint = {CL.TARMAC: C.DARK_ASPHALT, CL.FOOTWAY: C.PAVING, CL.ISLAND_SQ: C.MEDIUM_GRASS}
            for code, colour in paint.items():
                g[sq == code] = colour
            g[left & (near_b | near_p)] = C.PAVING
            g[left & ~(near_b | near_p)] = C.MEDIUM_GRASS
            for b in plan.bays:
                if b.kind == "recycling" and uk:
                    g[b.y:b.y + b.h, b.x:b.x + b.w] = C.PAVING     # the recycling point's pad
            v[here & ~street_piece] = C.VEG_NOTHING
            own = (x0, y0, left)
            # a way in at the street, or at tarmac leading to one (a car park laid out before this)
            near = any(link.dist[ey + y0, ex + x0] <= 1.5 or meets_lead[ey, ex] for ex, ey in lot.entrances)
            got = sum(link(ex + x0, ey + y0, taken, veg, own) for ex, ey in lot.entrances)
            if not near:
                # no way in at the street (a way in's lane may have found only a yard's or an
                # estate's lane): from the car park's aisle squares nearest the street too, the
                # nearest first, until one has a clear way (Waitrose's deck: its nearest corner
                # looked out across a garden)
                got += _link_aisles(link, plan, x0, y0, taken, veg, own)
            linked += got
            soft[y0:y1, x0:x1] |= left
            placed.append((oid, plan, x0, y0))
            for kind, x, y, _f in plan.objects:
                if kind == "tree":
                    v[y, x] = island_tree(x + x0, y + y0, uk)
            tiles += tiles_for(plan, x0, y0, uk)
            stalls += [{"x": bb.x + x0, "y": bb.y + y0, "w": bb.w, "h": bb.h}
                       for bb in plan.bays if bb.kind in ("bay", "accessible", "parent")]
            solved.append([x0, y0, x1, y1])
            kinds = {}
            for bb in plan.bays:
                kinds[bb.kind] = kinds.get(bb.kind, 0) + 1
            lots.append({"osm_id": oid, "laid_out": True, "rects": len(plan.rects), "bays": kinds,
                         "supermarket": lot.supermarket, "box": [x0, y0, x1, y1],
                         "left_over": int(left.sum()), "name": tags.get("name"), "piece": pi})
        if not laid.any():
            lots.append({"osm_id": oid, "laid_out": False})
            continue
        # the crumbs no piece took (smaller than a bay row and its aisle), left over as before
        rest = whole & ~laid
        g[rest & (near_b | near_p)] = C.PAVING
        g[rest & ~(near_b | near_p)] = C.MEDIUM_GRASS
        v[rest & ~street_piece] = C.VEG_NOTHING
        taken[y0:y1, x0:x1] |= rest
        soft[y0:y1, x0:x1] |= rest
    linked += _last_links(placed, ground, veg, solid, parks_mask, gardens, taken & ~soft)
    _save_cache(cache)
    for l in lots:
        if l.get("supermarket"):
            print(f"  supermarket car park : {l['osm_id']} {l.get('name') or ''} {l['bays']}")
    done = [l for l in lots if l["laid_out"]]
    ids = {l["osm_id"] for l in lots}
    print(f"car parks             : {len({l['osm_id'] for l in done})} laid out of {len(ids)} ({len(parks)} surface in OSM; "
          f"{len(done)} pieces), "
          f"{sum(sum(l['bays'].values()) for l in done)} bay slots, "
          f"{len({l['osm_id'] for l in done if l['supermarket']})} supermarkets, "
          f"{sum(l['left_over'] for l in done)} squares to grass or footway, {linked} squares of way in "
          f"to the street, {time.time() - t0:.0f}s")
    if dry:
        return 0
    # the tiles first, then the ground and the state together: a run stopped half way must not leave
    # painted ground with no state, or the next run would take it for the ground before this step
    json.dump({"tiles": tiles, "stalls": stalls, "solved": solved, "lots": lots},
              open(os.path.join(map_dir, f"{name}_car_parks.json"), "w", encoding="utf-8"),
              default=lambda o: o.item())   # numpy ints
    Image.fromarray(ground).save(gpath + ".tmp", format="BMP")
    Image.fromarray(veg).save(vpath + ".tmp", format="BMP")
    os.replace(gpath + ".tmp", gpath)
    os.replace(vpath + ".tmp", vpath)
    json.dump({os.path.basename(f): _digest(f) for f in (gpath, vpath)}, open(state_path, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
