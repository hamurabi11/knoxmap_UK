"""KnoxMap UK: every home's back garden laid out (Building_types/src/gardens, PLAN P) in Build.

On a UK map with its UK assets on, in place of yards.py's Knox County back yard: each home's garden gets an
English early-1990s type and a CP-SAT layout (gardens/garden_run.plan_gardens), its ground painted into the
map's ground and vegetation bitmaps and its pieces laid as loose tiles of their own lots. A greenhouse is a
small building of its own (a .tbx: one room named "greenhouse", which the game's farming takes as under
glass - SFarmingSystem - and its loot tables fill with gardening goods; glass walls and roof from the
walls_greenhouse_uk_01 kit, a slab floor, staging with pots down one side), and so is an old terrace's
outside WC (room "bathroom", against the house, whose wall closes it). `gardens_uk.off`
in the map's folder keeps the old back yards. Each home's type and zones go to <map>_gardens.json.
"""
from __future__ import annotations

import os
import random
import sys
from xml.sax.saxutils import escape, quoteattr

import knoxfiles

from . import catalog as C

GARDENS_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "Building_types", "src", "gardens")


# The greenhouse kit (asset_creator listed_building_maker/makers/greenhouse_kit.py): its slots
GH = "walls_greenhouse_uk_01_"
GH_WALLS = {"West": 0, "North": 1, "NorthWest": 2, "SouthEast": 3, "WestDoor": 4, "NorthDoor": 5,
            "WestWindow": 0, "NorthWindow": 1}
GH_DWARF = {**GH_WALLS, "West": 6, "North": 7, "NorthWest": 14, "SouthEast": 15, "WestWindow": 6, "NorthWindow": 7}
GH_DOORS = {"West": 8, "North": 9, "WestOpen": 10, "NorthOpen": 11}
GH_ROOF = {"y": 12, "x": 13}                   # by the greenhouse's length: its bars across the span, as a ridged roof's
GH_FLOOR = "floors_garden_uk_01_004"           # grey slabs
STAGING = {"y": ("furniture_tables_high_01_55", "furniture_tables_high_01_54"),     # north, south
           "x": ("furniture_tables_high_01_52", "furniture_tables_high_01_53")}     # west, east
POTS = ("vegetation_indoor_01_0", "vegetation_indoor_01_2", "vegetation_indoor_01_21", "vegetation_indoor_01_33")


def on(out_dir: str) -> bool:
    """Gardens laid out here: a UK map (regional.json), its UK assets on, no gardens_uk.off, the code present."""
    from .assets_uk import off as assets_off
    return (os.path.exists(os.path.join(out_dir, "regional.json")) and not assets_off(out_dir)
            and not os.path.exists(os.path.join(out_dir, "gardens_uk.off"))
            and os.path.exists(os.path.join(GARDENS_SRC, "garden_run.py")))


def place(out_dir: str, map_name: str, bdir: str, occupied, rows: list, lights: list = ()) -> list:
    """The gardens laid out and dressed: the ground and vegetation bitmaps painted, the pieces' lots
    returned as placements; a piece (all of one object's tiles) only on squares nothing stands on yet.
    Greenhouses and outside WCs take their squares in `occupied`; the pieces do not (the fences, written
    after, leave out its squares). `lights`: Build's porch lights (x, y, z, layer, tile), laid over everything after."""
    if not on(out_dir):
        return []
    cons = conservatories(out_dir, map_name, bdir, occupied, rows)      # KnoxMap UK detail batch B
    from PIL import Image

    from .bitmaps import read_rgb
    from .structures import pack_loose
    if GARDENS_SRC not in sys.path:
        sys.path.insert(0, GARDENS_SRC)
    import garden_run
    bmp = os.path.join(out_dir, f"{map_name}.bmp")
    vegp = os.path.join(out_dir, f"{map_name}_veg.bmp")
    ground = read_rgb(bmp)
    veg = read_rgb(vegp)
    g_paint, v_paint, tiles, houses, records = garden_run.plan_gardens(out_dir, map_name, rows, occupied, ground, veg)
    H, W = occupied.shape
    for (x, y), c in g_paint.items():
        if 0 <= x < W and 0 <= y < H and not occupied[y, x]:
            ground[y, x] = c
    for (x, y), c in v_paint.items():
        if 0 <= x < W and 0 <= y < H and not occupied[y, x]:
            veg[y, x] = c
    knoxfiles.save(Image.fromarray(ground), bmp, format="BMP")
    knoxfiles.save(Image.fromarray(veg), vegp, format="BMP")
    # A building's east and south walls (and their drainpipes) stand on the squares beyond its footprint, as
    # do other lots' edge pieces: a piece of furniture there was replaced by them in the compiled map (half
    # tables and benches: multitile_check, 2026-11-11). So no furniture east, south or south-east (the corner
    # post) of what stood before.
    beyond = occupied.copy()
    beyond[:, 1:] |= occupied[:, :-1]
    beyond[1:, :] |= occupied[:-1, :]
    beyond[1:, 1:] |= occupied[:-1, :-1]
    for t in lights:                               # a porch light, laid last, took a table's half (Odiham)
        if 0 <= t[0] < W and 0 <= t[1] < H:
            beyond[t[1], t[0]] = True
    from .world import Placement
    built = []
    for h in houses:                               # the small buildings first, where nothing stands yet
        x0, y0, w, hh = h["x"], h["y"], h["w"], h["h"]
        if not (0 <= x0 and 0 <= y0 and x0 + w < W and y0 + hh < H) or occupied[y0:y0 + hh, x0:x0 + w].any():
            continue
        # its east and south walls stand on the column and row beyond it: those free too (an outside WC
        # has none on the house's side; it stands beside the house, as much in `beyond` as its own walls)
        east = h.get("house") != "E" and occupied[y0:y0 + hh + 1, x0 + w].any()
        south = h.get("house") != "S" and occupied[y0 + hh, x0:x0 + w + 1].any()
        if east or south or (h["kind"] != "wc" and beyond[y0:y0 + hh, x0:x0 + w].any()):
            continue
        occupied[y0:y0 + hh, x0:x0 + w] = True
        beyond[y0:y0 + hh + 1, x0:x0 + w + 1] = True       # its own east and south walls too
        fname = f"{map_name}_{'greenhouse' if h['kind'] == 'greenhouse' else 'wc'}_{x0}_{y0}.tbx"
        with open(os.path.join(bdir, fname), "w", encoding="utf-8") as f:
            f.write(greenhouse_tbx(w, hh, h["door"], random.Random(x0 * 7919 + y0), dwarf=h.get("dwarf", False))
                    if h["kind"] == "greenhouse" else wc_tbx(w, hh, h["door"], h["house"]))
        built.append(Placement(f"buildings/{fname}", x0, y0, w, hh, levels=2, on_top=h["kind"] == "wc"))
    laid, objects = [], 0
    # The pieces take squares of their own, not Build's occupied map: the fences are written after
    # the gardens and leave out every square that map holds, as a building's - a flowerbed or bush
    # on a boundary square cost it its fence (user 2026-11-12: "tiles override fences"). A piece
    # shares its square with the fence (dress.F, Furniture4: a square holds one tile a layer), but no
    # square with the map's other loose pieces (structures.json: sports kit, rails, listed pieces; a
    # rose took a playground slide's other half, Odiham 2026-11-12).
    taken = occupied.copy()
    st_path = os.path.join(out_dir, f"{map_name}_structures.json")
    if os.path.exists(st_path):
        import json
        with open(st_path, encoding="utf-8") as f:
            for x, y, z, layer, _tile in json.load(f).get("tiles", []):
                if z == 0 and 0 <= x < W and 0 <= y < H:      # (a kerb too: a patio table on one lost its half)
                    taken[y, x] = True
    for piece in tiles:                            # an object's tiles, laid whole or not at all
        if all(0 <= t[0] < W and 0 <= t[1] < H and not taken[t[1], t[0]]
               and (t[3] == "Floor" or not beyond[t[1], t[0]]) for t in piece):
            for t in piece:
                if t[3] != "Floor":                # paving: under the pieces, as the ground
                    taken[t[1], t[0]] = True
            laid += piece
            objects += piece[0][3] != "Floor"
    knoxfiles.write(os.path.join(out_dir, f"{map_name}_gardens.json"), {"gardens": records}, indent=1)
    print(f"gardens              : {objects} pieces, {len(laid) - sum(t[3] == 'Floor' for t in laid)} tiles of them, "
          f"{sum('_greenhouse_' in p.tbx_path for p in built)} greenhouses, {sum('_wc_' in p.tbx_path for p in built)} "
          f"outside WCs, {len(g_paint)} squares of ground")
    return cons + (pack_loose(bdir, map_name, "gardens", laid) if laid else []) + built


def greenhouse_tbx(w: int, h: int, door: str, rng, dwarf: bool = False) -> str:
    """A greenhouse w x h: one room "greenhouse", the kit's glass walls (the building's exterior wall entry)
    with a glazed door on its `door` side (N, S, W, E: the middle of that side), a slab floor, no ceiling, the
    kit's glass roof on the level above (RoofTop), staging (vanilla's potting tables) with pots down the long
    side away from the door's line; the other side left for the player's own planting. `dwarf`: the walls
    glazed over a brick dwarf wall (an older house's)."""
    # the glass is the room's interior wall too: Build draws a room's north and west walls (and a door
    # there) from its interior wall entry, the face the camera sees; with none they were missing
    walls = {k: f"{GH}{v:03d}" for k, v in (GH_DWARF if dwarf else GH_WALLS).items()}
    along = "y" if door in "NS" else "x"           # the greenhouse's length, from its door
    user: dict[tuple[int, str], dict] = {}

    def put(z, layer, x, y, tile):
        user.setdefault((z, layer), {})[(x, y)] = tile
    # staging down the side away from the door's line (the door in the middle of its end), in pairs
    steps = list(range(h if along == "y" else w))
    for a in range(0, len(steps) - 1, 2):
        for k, t in enumerate((steps[a], steps[a] + 1)):
            x, y = (0, t) if along == "y" else (t, 0)
            put(0, "Furniture", x, y, STAGING[along][k])
            put(0, "Furniture2", x, y, rng.choice(POTS))
    for y in range(h):
        for x in range(w):
            put(1, "RoofTop", x, y, f"{GH}{GH_ROOF[along]}")     # a roof, not a storey (as pumps.py's canopy)
    return _one_room_tbx(w, h, "greenhouse", walls, walls, {k: f"{GH}{v:03d}" for k, v in GH_DOORS.items()},
                         GH_FLOOR, ceiling=False, door=door, user=user)


# KnoxMap UK detail batch B (2026-11-16): a conservatory on a house's back, over a back door (the
# house's door is its door from the house), where the garden has room: one room of
# walls_conservatory_uk_01 (asset_creator/housing_kit/roof_porch.py, greenhouse_kit's layout: glazing
# over a brick dwarf wall, white uPVC or painted timber), its own glazed door in the middle of its far
# side, a lean-to roof on the level above falling from the house, the glazed triangle under it at both
# ends. Only south or east of the house (the open side against the house is its north or west, as the
# outside WC's: a south or east one would stand its walls on the house's squares). Which houses: the
# building's `conservatory` (export_regional.house_parts: the style's share, by OSM id).
# (SR9 2026-11-17) On any back: north or west of the house too (its open side then its south or
# east, a wall object of no tile on the house's own wall line, so the house's wall and back door
# stand), wherever the sheet has that fall's roof: CONS_ROOF and CONS_CHEEK by the way the lean-to
# falls. walls_conservatory_uk_01 has the S and E falls (roof_porch.py cons_tiles), and
# walls_conservatory_uk_02 the N and W ones (cons2_tiles, 16 a kind: the roof falling N and W, eaves
# row, middle row, top row of a two-deep and of a three-deep roof; the glazed triangles under them,
# a N-falling roof's at its ends as West walls, a W-falling one's as North walls, rows 1-3).
CONS = "walls_conservatory_uk_01_"
CONS_BASE = {"upvc": 0, "victorian": 32}
CONS2 = "walls_conservatory_uk_02_"            # (SR9) the N and W falls' roof and triangles
CONS2_BASE = {"upvc": 0, "victorian": 16}
CONS_WIDE, CONS_DEEP = 3, (3, 2)               # across the house's wall; out from it, the deeper first
CONS_FLOOR = "floors_interior_tilesandwood_01_011"
CONS_ROOF = {("S", 3): (16, 17, 19), ("S", 2): (16, 18), ("E", 3): (20, 21, 23), ("E", 2): (20, 22),
             ("N", 3): (0, 1, 3), ("N", 2): (0, 2), ("W", 3): (4, 5, 7), ("W", 2): (4, 6)}   # N, W: CONS2
CONS_CHEEK = {"S": 24, "E": 27, "N": 8, "W": 11}   # the end triangles' first piece (row 1 from the eaves)
CONS_FALL_OF = {(0, 1): "S", (1, 0): "E", (0, -1): "N", (-1, 0): "W"}     # outside - inside square


def conservatories(out_dir: str, map_name: str, bdir: str, occupied, rows: list) -> list:
    """Each house Build marked (`conservatory` in its row) gets one where it fits: its rectangle and
    the squares its east and south walls stand on free (no building, no tree), in the house's own plot, on the side away
    from the street, its whole house side against the house, and two squares of garden past its
    door; on whichever side the back door is, where the sheet has that fall's roof (CONS_ROOF, SR9).
    The squares go into `occupied` (the garden is laid out round it). Returns placements."""
    want = [r for r in rows if r.get("conservatory") in CONS_BASE and r.get("kind") == "house"]
    path = os.path.join(out_dir, f"{map_name}_plots.npz")
    if not want or not os.path.exists(path):
        return []
    import numpy as np
    from scipy import ndimage

    from .world import Placement
    from .yards_uk import _outside_doors
    z = np.load(path)
    plot, street = z["plot"], z["street"]
    H, W = plot.shape
    to_street = ndimage.distance_transform_edt(~street)
    from .bitmaps import read_rgb
    vegp = os.path.join(out_dir, f"{map_name}_veg.bmp")
    tree = np.zeros((H, W), bool)
    if os.path.exists(vegp):                   # a tree on the ground (as garden_run.gardens_of reads them)
        v = read_rgb(vegp)[:H, :W]
        tree[:v.shape[0], :v.shape[1]] = (v[..., 0] >= 64) & (v[..., 2] == 0) & (v[..., 0] != 12)
    built = []
    for r in want:
        x0, y0, w, h = int(r["tile_x"]), int(r["tile_y"]), int(r["width"]), int(r["height"])
        if not (0 < x0 and 0 < y0 and x0 + w + 6 < W and y0 + h + 6 < H):
            continue
        house = occupied[y0:y0 + h, x0:x0 + w]
        if not house.any():
            continue
        labels = plot[y0:y0 + h, x0:x0 + w][house]
        labels = labels[labels > 0]
        ring = plot[max(0, y0 - 1):y0 + h + 1, max(0, x0 - 1):x0 + w + 1]
        k = int(np.bincount(ring[ring > 0]).argmax()) if (ring > 0).any() else (
            int(np.bincount(labels).argmax()) if labels.size else 0)
        front = float(np.median(to_street[y0:y0 + h, x0:x0 + w][house]))

        def mine(xa, ya, xb, yb):          # a rectangle of free squares of this plot, at the back
            if xa < 0 or ya < 0 or xb > W or yb > H:
                return False
            return (not occupied[ya:yb, xa:xb].any() and not tree[ya:yb, xa:xb].any()
                    and (plot[ya:yb, xa:xb] == k).all()
                    and (to_street[ya:yb, xa:xb] > front + 0.5).all())

        def ours(x, y):                    # a square of this house
            return x0 <= x < x0 + w and y0 <= y < y0 + h and bool(occupied[y, x])
        done = False
        for ox, oy, ix, iy in _outside_doors(os.path.join(bdir, r["file"]))[1:]:      # not the front door
            fall = CONS_FALL_OF.get((ox - ix, oy - iy))
            if fall is None:
                continue
            gx, gy = x0 + ox, y0 + oy
            for deep in CONS_DEEP:
                if (fall, deep) not in CONS_ROOF:
                    continue                    # (SR9) no roof art for this fall yet
                if fall == "S":
                    cx, cy, cw, ch = gx - 1, gy, CONS_WIDE, deep
                    against = all(ours(x, cy - 1) for x in range(cx, cx + cw))
                    room = mine(cx, cy, cx + cw + 1, cy + ch + 1) and mine(cx, cy + ch + 1, cx + cw, cy + ch + 2)
                elif fall == "E":
                    cx, cy, cw, ch = gx, gy - 1, deep, CONS_WIDE
                    against = all(ours(cx - 1, y) for y in range(cy, cy + ch))
                    room = mine(cx, cy, cx + cw + 1, cy + ch + 1) and mine(cx + cw + 1, cy, cx + cw + 2, cy + ch)
                elif fall == "N":               # (SR9) its far (north) wall on its own squares' edge
                    cx, cy, cw, ch = gx - 1, gy - deep + 1, CONS_WIDE, deep
                    against = all(ours(x, cy + ch) for x in range(cx, cx + cw))
                    room = mine(cx, cy, cx + cw + 1, cy + ch) and mine(cx, cy - 2, cx + cw, cy)
                else:                           # W: its far (west) wall on its own squares' edge
                    cx, cy, cw, ch = gx - deep + 1, gy - 1, deep, CONS_WIDE
                    against = all(ours(cx + cw, y) for y in range(cy, cy + ch))
                    room = mine(cx, cy, cx + cw, cy + ch + 1) and mine(cx - 2, cy, cx, cy + ch)
                if not (against and room):
                    continue
                occupied[cy:cy + ch, cx:cx + cw] = True
                fname = f"{map_name}_conservatory_{cx}_{cy}.tbx"
                with open(os.path.join(bdir, fname), "w", encoding="utf-8") as f:
                    f.write(conservatory_tbx(cw, ch, fall, r["conservatory"]))
                built.append(Placement(f"buildings/{fname}", cx, cy, cw, ch, levels=2, on_top=True))
                done = True
                break
            if done:
                break
    print(f"conservatories       : {len(built)} of {len(want)} houses that want one")
    return built


def conservatory_tbx(w: int, h: int, fall: str, kind: str) -> str:
    """A conservatory w x h on the house's south (fall "S": the house along its north side) or
    east (fall "E": along its west side) - or (SR9) north ("N": the house along its south side) or
    west ("W": along its east side): its glazed walls over a dwarf wall, its door in the
    middle of the far side, no wall of its own on the house's side (the house's wall, its back door
    in it), the lean-to roof and its end triangles on the level above."""
    b = CONS_BASE[kind]
    tile = lambda i: f"{CONS}{b + i:03d}"                                  # noqa: E731
    walls = {k: tile(v) for k, v in GH_DWARF.items()}
    doors = {k: tile(v) for k, v in GH_DOORS.items()}
    deep = h if fall in "SN" else w
    roof = CONS_ROOF[(fall, deep)]
    if fall in "NW":                           # (SR9) the roof and its triangles on the second sheet
        tile_r = lambda i: f"{CONS2}{CONS2_BASE[kind] + i:03d}"            # noqa: E731
    else:
        tile_r = tile

    def eaves_row(x, y):                       # rows from the eaves (the far side), 1 first
        return {"S": h - y, "E": w - x, "N": y + 1, "W": x + 1}[fall]
    user: dict[tuple[int, str], dict] = {}
    for y in range(h):
        for x in range(w):
            user.setdefault((1, "RoofTop"), {})[(x, y)] = tile_r(roof[eaves_row(x, y) - 1])
    if fall in "SN":
        for y in range(h):
            for x in (0, w):
                user.setdefault((1, "Roof2"), {})[(x, y)] = tile_r(CONS_CHEEK[fall] + eaves_row(0, y) - 1)
    else:
        for x in range(w):
            for y in (0, h):
                user.setdefault((1, "Roof2"), {})[(x, y)] = tile_r(CONS_CHEEK[fall] + eaves_row(x, 0) - 1)
    return _one_room_tbx(w, h, "livingroom", walls, walls, doors, CONS_FLOOR, ceiling=False,
                         door=fall, user=user, open_side={"S": "N", "E": "W", "N": "S", "W": "E"}[fall],
                         open_from=0)


# The outside WC (a terraced house's, in its yard): Flemish-bond brick (listed_building_maker's wall kit,
# its A set: wall_kit.py), plain plaster in, a concrete floor, vanilla's door, its flat roof on the level
# above and its toilet against the far wall; room "bathroom" (the game's loot for one).
WC_KIT = "walls_house_uk_01_brick_flemish_"
WC_WALLS = {"West": 0, "North": 1, "NorthWest": 2, "SouthEast": 3, "WestWindow": 8, "NorthWindow": 9,
            "WestDoor": 10, "NorthDoor": 11}
WC_FLOOR = "floors_garden_uk_01_008"           # brushed concrete
WC_ROOF = "roofs_01_054"                       # vanilla's flat roof (catalog's roof tops)
TOILET = {"N": "fixtures_bathroom_01_000", "W": "fixtures_bathroom_01_001",     # against that wall
          "E": "fixtures_bathroom_01_002", "S": "fixtures_bathroom_01_003"}
FAR = {"N": "S", "S": "N", "W": "E", "E": "W"}


def wc_tbx(w: int, h: int, door: str, house: str) -> str:
    """An outside WC w x h against the house on its `house` side (N or W: no wall of its own there but
    the corner, the house's is it), its door on the `door` side, the toilet against the wall opposite."""
    inner = next(e for e in C.TILE_ENTRIES if e["category"] == "interior_walls")["tiles"]
    user: dict[tuple[int, str], dict] = {}
    fx, fy = {"N": (w // 2, h - 1), "S": (w // 2, 0), "W": (w - 1, h // 2), "E": (0, h // 2)}[door]
    user[(0, "Furniture")] = {(fx, fy): TOILET[FAR[door]]}
    user[(1, "RoofTop")] = {(x, y): WC_ROOF for y in range(h) for x in range(w)}
    return _one_room_tbx(w, h, "bathroom", {k: f"{WC_KIT}{v:03d}" for k, v in WC_WALLS.items()}, inner,
                         next(e for e in C.TILE_ENTRIES if e["category"] == "doors")["tiles"], WC_FLOOR,
                         ceiling=True, door=door, user=user, open_side=house)


def _one_room_tbx(w: int, h: int, room: str, walls: dict, inner: dict, doors: dict, floor: str, ceiling: bool,
                  door: str, user: dict, open_side: str | None = None, open_from: int = 1) -> str:
    """A one-storey building of one room w x h (its own tile entries after the catalog's), its door in the
    middle of its `door` side, user tiles {(level, layer): {(x, y): tile}} (level 1: its roof), and on
    `open_side` no wall of its own: a wall object with no tile there (the building beside it has one)."""
    entries = list(C.TILE_ENTRIES) + [
        {"category": "exterior_walls", "tiles": walls},
        {"category": "interior_walls", "tiles": inner},
        {"category": "doors", "tiles": doors},
        {"category": "floors", "tiles": {"Floor": floor}}]
    i_wall, i_inner, i_door, i_floor = len(entries) - 3, len(entries) - 2, len(entries) - 1, len(entries)
    if door in "NS":
        door_obj = (w // 2, 0 if door == "N" else h, "N")
    else:
        door_obj = (0 if door == "W" else w, h // 2, "W")
    names = sorted({t for grid in user.values() for t in grid.values()})
    number = {n: i + 1 for i, n in enumerate(names)}

    out = ['<?xml version="1.0" encoding="UTF-8"?>']
    attrs = [("version", 4), ("width", w), ("height", h),
             ("ExteriorWall", i_wall), ("ExteriorWallTrim", 0), ("Door", i_door), ("DoorFrame", C.DOOR_FRAME),
             ("Window", C.WINDOW), ("Curtains", C.CURTAINS), ("Shutters", 0), ("Stairs", C.STAIRS),
             ("RoofCap", C.ROOF_CAP), ("RoofSlope", C.ROOF_SLOPE), ("RoofTop", C.ROOF_TOP), ("GrimeWall", 0)]
    out.append("<building" + "".join(f" {k}={quoteattr(str(v))}" for k, v in attrs) + ">")
    for entry in entries:
        out.append(f' <tile_entry category={quoteattr(entry["category"])}>')
        for enum_name, tile in entry["tiles"].items():
            out.append(f'  <tile enum={quoteattr(enum_name)} tile={quoteattr(tile)}/>')
        out.append(" </tile_entry>")
    out.append(" <user_tiles>")
    out.extend(f"  <tile tile={quoteattr(n)}/>" for n in names)
    out.append(" </user_tiles>")
    out.append(" <used_tiles>" + " ".join(str(i) for i in range(1, len(entries) + 1)) + "</used_tiles>")
    out.append(" <used_furniture></used_furniture>")
    out.append(f' <room Name="{room}" InternalName="{room}" Color="120 190 120" InteriorWall="{i_inner}"'
               f' InteriorWallTrim="0" Floor="{i_floor}" GrimeFloor="0" GrimeWall="0"'
               f' Ceiling="{C.CEILING if ceiling else 0}"/>')
    for z in (0, 1):
        out.append(" <floor>")
        if z == 0:
            x, y, d = door_obj
            out.append(f'  <object type="door" FrameTile="0" x="{x}" y="{y}" dir="{d}" Tile="{i_door}"/>')
            # the open side (N or W only: on a S or E one its walls and post would stand on the house's
            # squares): a wall object with no tile from the square past the corner (buildtiles: "W" runs
            # along x, "N" along y); the corner keeps its north-west piece, the house's wall's there
            # replaced by it, the building laid after the house (gardens_uk.place: on_top)
            # (open_from 0: from the corner itself - a conservatory, glass, keeps the house's wall there)
            # (SR9: a north or west conservatory's open S or E side: on the house's own wall line, the
            # house's wall and back door kept, as on the N or W one)
            x, y, d, n = {"N": (open_from, 0, "W", w - open_from), "W": (0, open_from, "N", h - open_from),
                          "S": (open_from, h, "W", w - open_from), "E": (w, open_from, "N", h - open_from)}.get(
                open_side or "", (0, 0, "", 0))
            if n:
                out.append(f'  <object type="wall" length="{n}" InteriorTile="0" ExteriorTrim="0" InteriorTrim="0"'
                           f' x="{x}" y="{y}" dir="{d}" Tile="0"/>')
        v = "1" if z == 0 else "0"
        out.append("  <rooms>\n" + "\n".join(",".join(v for _ in range(w)) + ("," if y < h - 1 else "")
                                            for y in range(h)) + "\n</rooms>")
        for (zz, layer), cells in sorted(user.items()):
            if zz != z:
                continue
            text = ["\n"]
            for y in range(h + 1):
                text.append(",".join(str(number[cells[(x, y)]]) if (x, y) in cells else "0"
                                     for x in range(w + 1)) + ("," if y < h else "") + "\n")
            out.append(f"  <tiles layer={quoteattr(layer)}>" + escape("".join(text)) + "</tiles>")
        out.append(" </floor>")
    out.append("</building>")
    return "\n".join(out) + "\n"
