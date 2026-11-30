"""Regional overlay: house styles and per-building choices from outside KnoxMap.

A map folder may hold `regional.json`, written by a regional data pipeline
(for England: EPC, listing, LiDAR). Without it nothing here changes a build.

    {
      "palette": {
        "drop": ["clapboard", "logs"],
        "add": [{"name": "red_brick", "like": "brick",
                 "wall": "walls_exterior_house_01_004",
                 "shaped": "walls_exterior_house_05_032",
                 "window": "fixtures_windows_white_024",
                 "roof_from": "brick"}]
      },
      "buildings": {"624047339": {"style": "red_brick", "levels": 2}}
    }

A style is made from an existing one (`like`) with its outside wall swapped:
`wall` is the West tile of a full wall set on walls_exterior_house_01/02,
whose corner, window and door tiles follow it in the sheet's order (+1..+3,
+8..+11), and `shaped` is the first of the 32 window-shaped pieces that go
with it on sheets 05-14. A building with a special kind (shop, church...)
keeps its own rooms and inside walls and takes only the outside.

A borrowed roof (`roof_from`) brings the donor's gable caps, the wall-coloured
triangles at a gable end. `caps`, `caps_shallow` and `caps_30` give the first
tile of a cap set in the same layout (walls_exterior_roofs_NN, its shallow
pieces, walls_exterior_roofs_30_NN) to match the new wall; the gap pieces under
a cap take the wall of the caps' own kit (walls_house_uk_*), else the style's
own wall. `chimney` is its chimney stack
(fixtures_fireplaces_01 64-70).
"""
from __future__ import annotations

import collections
import copy
import json
import math
import os
import re

FILE = "regional.json"


def load(out_dir: str) -> dict | None:
    path = os.path.join(out_dir, FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        regional = json.load(f)
    # UK assets off (uk_assets.off in the map's folder): no UK tile, vanilla stand-ins
    from . import assets_uk
    return assets_uk.vanilla(regional) if assets_uk.off(out_dir) else regional


def _tile(name: str, offset: int) -> str:
    sheet, idx = re.match(r"^(.*)_(\d+)$", name).groups()
    return f"{sheet}_{int(idx) + offset:03d}"


def wall_entry(wall: str, shaped: str | None = None) -> dict:
    """An exterior wall tile entry from a full wall set's West tile (and the
    first of its 32 window-shaped pieces), as make_style builds one."""
    tiles = {"West": wall, "North": _tile(wall, 1), "NorthWest": _tile(wall, 2),
             "SouthEast": _tile(wall, 3), "WestWindow": _tile(wall, 8),
             "NorthWindow": _tile(wall, 9), "WestDoor": _tile(wall, 10),
             "NorthDoor": _tile(wall, 11)}
    if shaped:
        for k in range(1, 17):
            tiles[f"WestWindow{k}"] = _tile(shaped, 2 * (k - 1))
            tiles[f"NorthWindow{k}"] = _tile(shaped, 2 * (k - 1) + 1)
    return {"category": "exterior_walls", "tiles": tiles}


def _recap(caps: dict, spec: dict, exterior: dict) -> None:
    """Move a style's gable caps onto the cap sets its spec names, in place:
    each tile keeps its place in its set, so only the first tile is needed."""
    groups = {"caps": lambda k: not k.startswith(("CapShallow", "CapGap")) and "30" not in k,
              "caps_shallow": lambda k: k.startswith("CapShallow"),
              "caps_30": lambda k: "30" in k}
    for field, member in groups.items():
        first = spec.get(field)
        keys = [k for k in caps if member(k)]
        if not first or not keys:
            continue
        index = {k: int(caps[k].rsplit("_", 1)[1]) for k in keys}
        base = min(index.values())
        for k in keys:
            caps[k] = _tile(first, index[k] - base)
    # The gap pieces (the storey-high middle of a wide gable) in the caps' own
    # material: a wall kit (walls_house_uk_*) has its caps at 48 and its West
    # and North wall at 0 and 1. With the ground floor's wall, a roughcast,
    # pebbledash or mock-Tudor gable had a brick slab up its middle.
    kit = spec.get("caps")
    base = (exterior["West"], exterior["North"])
    if kit and re.match(r"^walls_house_uk_.*_0*48$", kit):
        base = (_tile(kit, -48), _tile(kit, -47))
    if "CapGapE3" in caps:
        caps["CapGapE3"] = base[0]
    if "CapGapS3" in caps:
        caps["CapGapS3"] = base[1]


def make_style(spec: dict, styles: dict[str, dict]) -> dict:
    style = copy.deepcopy(styles[spec.get("like", "brick")])
    style["name"] = spec["name"]
    if spec.get("wall"):
        w = spec["wall"]
        tiles = {"West": w, "North": _tile(w, 1), "NorthWest": _tile(w, 2),
                 "SouthEast": _tile(w, 3), "WestWindow": _tile(w, 8),
                 "NorthWindow": _tile(w, 9), "WestDoor": _tile(w, 10),
                 "NorthDoor": _tile(w, 11)}
        if spec.get("shaped"):
            for k in range(1, 17):
                tiles[f"WestWindow{k}"] = _tile(spec["shaped"], 2 * (k - 1))
                tiles[f"NorthWindow{k}"] = _tile(spec["shaped"], 2 * (k - 1) + 1)
        style["exterior"] = {"category": "exterior_walls", "tiles": tiles}
    if spec.get("window"):
        style["window"] = {"category": "windows",
                           "tiles": {"West": spec["window"], "North": _tile(spec["window"], 1)}}
    for part in ("roof", "interior", "trim", "shutters", "curtains", "grime"):
        donor = spec.get(f"{part}_from")
        if donor:
            style[part] = copy.deepcopy(styles[donor][part])
    caps = ((style.get("roof") or {}).get("caps") or {}).get("tiles")
    if caps:
        _recap(caps, spec, style["exterior"]["tiles"])
    # A roof covering of its own (listed_building_maker's roof_kit.py): the
    # donor's slopes and tops with these sheets in place of its roofs_NN and
    # roofs_30_NN (every vanilla roof set has its pieces in the same slots).
    for key, pattern in (("roof_sheet", r"^roofs_\d+_(\d+)$"), ("roof_sheet_30", r"^roofs_30_\d+_(\d+)$")):
        if spec.get(key) and style.get("roof"):
            for group in ("slopes", "tops"):
                tiles = (style["roof"].get(group) or {}).get("tiles") or {}
                for k, v in tiles.items():
                    m = re.match(pattern, v)
                    if m:
                        tiles[k] = f"{spec[key]}_{int(m.group(1)):03d}"
    if spec.get("flat_tops") and style.get("roof"):
        # One tile for every flat top: a superstore's flat roof is the tar vanilla's
        # commercial buildings have, not its pitched parts' covering laid flat.
        tops = (style["roof"].get("tops") or {}).get("tiles") or {}
        for k in tops:
            tops[k] = spec["flat_tops"]
    # (build round 6) wide windows on the front, a low 30-degree pitch, stacks by kind
    for key in ("wide_windows", "low_pitch", "stacks"):
        if spec.get(key):
            style[key] = spec[key]
    if spec.get("chimney"):
        style["chimney"] = spec["chimney"]
    elif spec.get("chimney") is False:
        style["no_chimney"] = True       # no stack (a superstore): build.py lays none
    if spec.get("grime") is False:
        # No soot at the foot of each storey: lost on brick, a black line on
        # white render or paint (listed_building_maker's light wall kits).
        style["grime"] = None
    if spec.get("shutters") is False:
        style["shutters"] = None         # English sashes have no outside shutters
    if spec.get("steep") and style.get("roof"):
        # Without its 30-degree tiles a style's roofs are built at 45 degrees
        # (tbx.py picks Peak30 only when they are there): steep, like an
        # English tiled roof, and no flat strip on an even width.
        for group in ("slopes", "caps", "tops"):
            tiles = (style["roof"].get(group) or {}).get("tiles")
            if tiles:
                for key in [k for k in tiles if "30" in k]:
                    del tiles[key]
    return style


def apply_palette(overlay: dict | None) -> None:
    """Add and drop house styles, in place, before any building is styled."""
    if not overlay or not overlay.get("palette"):
        return
    from . import catalog as C
    pal = overlay["palette"]
    by_name = {s["name"]: s for s in C.HOUSE_STYLES}
    added = [make_style(spec, by_name) for spec in pal.get("add", [])]
    by_name.update({s["name"]: s for s in added})
    overlay["_styles"] = by_name
    if pal.get("shutters") is False:
        # No outside shutters on any style, the stand-ins too (QA, 2026-10-19:
        # American shutters on every stand-in house were the worst of the look).
        for s in by_name.values():
            s["shutters"] = None
    keep = [s for s in C.HOUSE_STYLES if s["name"] not in set(pal.get("drop", []))]
    # A style only for the buildings that name it (a listed building's own
    # wall and roof, listed_building_maker) stays out of the pool Build picks
    # other buildings' styles from.
    C.HOUSE_STYLES[:] = keep + [s for s, spec in zip(added, pal.get("add", [])) if not spec.get("by_id_only")]


def _entry(overlay, osm_id):
    if not overlay or osm_id is None:
        return None
    return (overlay.get("buildings") or {}).get(str(osm_id))


# Build 42's storeys above ground are levels 0-31; the top one is left for the
# roof floor (a spire's or a parapet's pieces), so a building has at most 31.
B42_MAX_STOREYS = 31


def levels_for(overlay, osm_id, levels: int, max_levels: int) -> int:
    """The overlay's storeys, held to the map's max_levels - or, for a building
    marked full_height (a landmark tower: Parliament's, user 2026-10-21), to
    the game's own ceiling."""
    e = _entry(overlay, osm_id)
    if e and e.get("levels"):
        top = B42_MAX_STOREYS if e.get("full_height") else max_levels
        return max(1, min(int(e["levels"]), top))
    return levels


_SLOPE_DEPTHS = {1: "One", 2: "Two"}
FULL_PEAK = 6      # a 45-degree gable peaks fully up to this many tiles across
PEAK30_MAX = 13    # a 30-degree gable, up to this (tbx.PEAK30_MAX_ACROSS + 2)
PEAK30_DRAWN = 11  # ...of which the game's pieces draw this many across; the rest is a flat strip
SLIVER = 2         # a roof strip this narrow cannot pitch along its length
LEAN_BACKED = 0.9  # a lean-to's high edge must stand against something this much of its length
ATTIC_EAVES = 3    # an attic's roof slopes run this far in from each eave: a storey high at depth Three
DORMER_EVERY = 4   # an attic's dormers: one per this many tiles of its street eave,
DORMER_WIDE = 2    # each this wide along the eave, a room pocket ATTIC_EAVES - 1 deep
DORMER_DEPTH = "Two"
# Dormers by kind (Building_types roof_plan.py `attic` [x, y, w, h, side, kind]; Mapping
# BACKLOG C2): a gabled one is one tile wide, as vanilla's (Muldraugh 6,35) and as a
# cottage's small tile-roofed dormer is; a flat-roofed box two. The kind's tiles:
# asset_creator/housing_kit/dormers.py (roofs_dormer_uk_01_<covering>: the gabled roof,
# four squares per facing; roofs_dormer_uk_01_flat: a box's top, felt with a white or a
# dark fascia, or lead). Its cheeks and front are walls of their own (dormer_walls).
# (review 2026-11-16, round 7) The pitched dormer is a SMALL one, two squares along the eave as
# the Church St dormers are, hipped by default or gabled: its pocket one square deep (the row by
# the attic wall), so its front stands where the slope is already 2 m up and what shows of it
# is a third of a storey of window (dormers.py small_tiles, roofs_dormer_uk_02_<covering>); the
# game's own wall and wide window are there behind the sprites. Only on the eaves the camera
# sees (S, E): on a far eave its cheeks stood out of a roof half the game does not draw.
DORMER_KINDS = ("hipped", "gabled", "box", "box_dark", "box_lead")
DORMER_SMALL = ("hipped", "gabled")
DORMER_WIDE_OF = {"hipped": 2, "gabled": 2, "box": 2, "box_dark": 2, "box_lead": 2}
DORMER_DEEP_OF = {"hipped": 1, "gabled": 1, "box": 2, "box_dark": 2, "box_lead": 2}
DORMER_PITCH_OF = {"hipped": 4, "gabled": 4, "box": 4, "box_dark": 4, "box_lead": 4}   # one per this many tiles of eave
DORMER_MARGIN = 2  # tiles clear of each end of the eave (the gable, a hip, the party wall)
DORMER_FLAT_BASE = {"box": 0, "box_dark": 4, "box_lead": 8}
# The covering's dormer sheet, from the main roof's slope tile (roofs_uk_01_tile_000 ->
# tile); a covering without one takes the nearest.
DORMER_COVERINGS = ("tile", "slate", "concrete_plain", "concrete_brown")
DORMER_NEAREST = {"thatch": "tile", "iron_plate": "slate", "concrete_grey": "concrete_plain",
                  "pantile_brown": "concrete_brown", "corrugated_iron": "slate", "fibre_cement": "slate",
                  "tile_moss": "tile", "slate_moss": "slate"}
# Rooflights on a house the data says has rooms in its roof but whose range is too narrow
# for the game's attic (roof_plan.py `rooflights`): one per this many tiles of the camera's
# slope, on its second row (its first where it has one row).
ROOFLIGHT_EVERY = 4


# A box dormer's front is one wide window across its two squares (fixtures_windows_uk_03: a
# shape-14 window pairs over two neighbouring squares, its wall piece every kit's shape-14 cut,
# WestWindow14 / NorthWindow14): a 1930s casement, a 1960s-70s uPVC; a gabled dormer's (one
# square) and a lead-topped box's are the house's own window.
DORMER_WIDE_WINDOW = {"box": "fixtures_windows_uk_03_008", "box_dark": "fixtures_windows_uk_03_012",
                      "box_lead": "fixtures_windows_uk_03_010",
                      "hipped": "fixtures_windows_uk_03_008", "gabled": "fixtures_windows_uk_03_008"}


# The wide windows a style lays in pairs on its front (`wide_windows`; tbx._compose_front):
# fixtures_windows_uk_03, shape 14, the west face, the north face at +1.
WIDE_WINDOWS = {"casement_wide_30s": "fixtures_windows_uk_03_008", "crittall_wide": "fixtures_windows_uk_03_010",
                "upvc_wide_70s": "fixtures_windows_uk_03_012",
                "stained_wide_70s": "fixtures_windows_uk_04_000"}


def wide_window_entry(name) -> dict | None:
    """The window entry of a style's wide windows, or None."""
    west = WIDE_WINDOWS.get(name or "")
    if not west:
        return None
    return {"category": "windows", "tiles": {"West": west, "North": _tile(west, 1)}}


def dormer_window_entry(kind: str, width: int) -> dict | None:
    """The window entry of a dormer's front, or None for the house's own."""
    west = DORMER_WIDE_WINDOW.get(kind)
    if not west or width % 2:
        return None
    n = int(west.rsplit("_", 1)[1])
    return {"category": "windows", "tiles": {"West": west, "North": f"{west.rsplit('_', 1)[0]}_{n + 1:03d}"}}


def dormer_spots(along: int, kind: str) -> list[int]:
    """Where an eave `along` tiles long has its dormers (their first tile from the eave's
    start): evenly spaced, DORMER_MARGIN clear of each end, one per DORMER_PITCH_OF tiles."""
    wide, pitch = DORMER_WIDE_OF[kind], DORMER_PITCH_OF[kind]
    # A terrace house's eave (a unit four or five wide) ends at party walls, not gables:
    # one tile clear there is enough.
    margin = DORMER_MARGIN if along >= 8 else 1
    usable = along - 2 * margin
    n = max(0, (usable + pitch - wide) // pitch)
    spots = []
    for k in range(n):
        s0 = margin + int(round((k + 0.5) * usable / n - wide / 2))
        s0 = max(margin, min(along - margin - wide, s0))
        if not spots or s0 >= spots[-1] + wide + 1:
            spots.append(s0)
    return spots


def dormer_covering(slope_tile: str) -> str:
    """The dormer sheet's covering for a main roof whose SlopeS1 tile is `slope_tile`."""
    m = re.match(r"^roofs_(?:30_)?uk_0\d_([a-z_]+?)_\d+$", slope_tile or "")
    if m:
        cov = m.group(1)
        return cov if cov in DORMER_COVERINGS else DORMER_NEAREST.get(cov, "tile")
    # The game's own roofs: roofs_01 / 03 grey slates, roofs_02 / 04 / 05 brown and red.
    v = re.match(r"^roofs_(?:30_)?0(\d)_", slope_tile or "")
    return "slate" if v and v.group(1) in "13" else "tile"


def dormer_walls(kind: str, covering: str) -> tuple[str, str]:
    """(front, cheeks) wall sheets of a dormer: a full set at _000, its window-shaped pieces
    from _016. A small (hipped or gabled) dormer is white at the front, its cheeks hung in the
    roof's own covering and colour (small cheeks, not white wedges: review 2026-11-16); a box
    dormer in the roof's covering all round."""
    if kind in DORMER_SMALL:
        # a white front (its window fills it; the sprites draw it) and cheeks hung with the
        # roof's own covering, lead under slate (dormers.py cheek_sheet)
        return ("walls_house_uk_01_render_white", "walls_house_uk_dormer_" + covering)
    # a box dormer's cheeks in the roof's covering too (review 2026-11-16: the 1930s clay
    # tile-hanging read as orange brick on a slate or concrete roof), its front white render -
    # all glass and a white lining under the fascia, no roof tile over the window (review 2)
    return ("walls_house_uk_01_render_white", "walls_house_uk_dormer_" + covering)


# A far eave's dormer (N, W): its near cheek (the east one of a north-facing dormer, the south
# one of a west-facing) stands on the roof's far half, which the game does not draw, so it is
# cut to the part above that slope (dormers.py cut_sheet: walls_house_uk_dormer_cuts, four
# pieces per wall in this order - West over rows 1 and 2 from the eave, then North).
DORMER_CUT_WALLS = ["walls_house_uk_dormer_tile", "walls_house_uk_dormer_slate",
                    "walls_house_uk_dormer_concrete_plain", "walls_house_uk_dormer_concrete_brown",
                    "walls_house_uk_02_tilehung_clay_30s", "walls_house_uk_02_tilehung_concrete_70s",
                    "walls_house_uk_02_weatherboard_white_70s"]


def dormer_cut_entry(wall: str, edge) -> dict | None:
    """The wall entry of a far dormer's near-cheek edge (x, y, dir, row): its cut piece."""
    if wall not in DORMER_CUT_WALLS:
        return None
    _x, _y, d, row = edge
    north = d == "W"                        # a north wall ("W" in the .tbx's wall terms)
    k = 4 * DORMER_CUT_WALLS.index(wall) + (2 if north else 0) + (row - 1)
    tile = f"walls_house_uk_dormer_cuts_{k}"
    return {"category": "exterior_walls", "tiles": {"North" if north else "West": tile}}


def dormer_near_cheek(side: str, pocket) -> list:
    """A far dormer's near cheek edges, [(x, y, dir, row)] (row 1 the one by the eave); [] for
    a dormer on a near eave."""
    px, py, pw, ph = pocket
    first = ATTIC_EAVES - (ph if side == "N" else pw)          # its first row's depth from the eave
    if side == "N":
        return [(px + pw, py + k, "N", first + k) for k in range(ph)]
    if side == "W":
        return [(px + k, py + ph, "W", first + k) for k in range(pw)]
    return []


def dormer_edges(side: str, pocket) -> tuple[list, list]:
    """A dormer's front and cheek wall edges, [(x, y, dir)] in the .tbx's terms (dir "N"
    puts a west wall on square x, y; "W" a north one), from its pocket and facing."""
    px, py, pw, ph = pocket
    if side in ("S", "N"):
        fy = py + ph if side == "S" else py
        front = [(x, fy, "W") for x in range(px, px + pw)]
        cheeks = [(x, y, "N") for y in range(py, py + ph) for x in (px, px + pw)]
    else:
        fx = px + pw if side == "E" else px
        front = [(fx, y, "N") for y in range(py, py + ph)]
        cheeks = [(x, y, "W") for x in range(px, px + pw) for y in (py, py + ph)]
    return front, cheeks


def dormer_roof_tiles(side: str, kind: str, pocket) -> dict:
    """{(x, y): tile} of a dormer's roof, on the floor above its attic floor. A gabled
    dormer's four squares from the eave square back (`{cov}`: the covering, filled in by
    tbx.py); a box's top over its pocket, a fascia on each south and east edge that is the
    box's front or side."""
    px, py, pw, ph = pocket
    out = {}
    if kind in DORMER_SMALL:
        # (review 2 2026-11-16) roofs_dormer_uk_03 (dormers.py small3_tiles): a dormer one or two
        # squares wide, its eaves raised to 3.3 m for a 2:3 casement; on the attic floor (offset
        # 0) three rows - the front row (in front of the pocket), the pocket's, the one behind -
        # on the floor above (offset 1) four rows, each along the eave; `{cov}` the covering,
        # filled in by tbx.py
        w = pw if side == "S" else ph
        base = (0 if kind == "hipped" else 42) + (0 if w == 2 else 28) + (0 if side == "S" else 7 * w)
        if side == "S":
            sq = lambda a, r: (px + a, py + 1 + r)
        else:
            sq = lambda a, r: (px + 1 + r, py + a)
        low = [(a, r) for r in (0, -1, -2) for a in range(w)]
        up = [(a, r) for r in (0, -1, -2, -3) for a in range(w)]
        lv0 = {sq(a, r): "roofs_dormer_uk_03_{cov}_%d" % (base + j) for j, (a, r) in enumerate(low)}
        lv1 = {sq(a, r): "roofs_dormer_uk_03_{cov}_%d" % (base + 3 * w + j) for j, (a, r) in enumerate(up)}
        return {0: lv0, 1: lv1}
    base = DORMER_FLAT_BASE.get(kind, 0)
    for y in range(py, py + ph):
        for x in range(px, px + pw):
            south = y == py + ph - 1 and side != "N"
            east = x == px + pw - 1 and side != "W"
            out[(x, y)] = "roofs_dormer_uk_01_flat_%d" % (base + (1 if south else 0) + (2 if east else 0))
    return {1: out}


def eave_pieces(kind: str, strip, along_ns: bool, side: str, spots, dkind: str, level: int,
                cap_start: dict, cap_end: dict):
    """An attic eave's slope (`kind` SlopeN/E/S/W over `strip`, on the attic floor `level`)
    in runs between its dormers at `spots` (their first square along the eave): each dormer a
    Dormer piece over its pocket and a low slope over the eave rows in front. Returns
    (pieces, dormers, painted {floor: {(x, y): tile}}). `cap_start`/`cap_end` the caps of
    the runs at the eave's two ends. roof_plan builds the same; tbx._resite_dormers rebuilds
    an eave with its dormers over the windows below."""
    from .tbx import _NO_CAPS
    bx, by, bw, bh = strip
    wide, deep = DORMER_WIDE_OF.get(dkind, DORMER_WIDE), DORMER_DEEP_OF.get(dkind, ATTIC_EAVES - 1)
    eave_d = ATTIC_EAVES - deep
    length = bh if along_ns else bw
    cuts = [0]
    for s0, sw in (sorted(dormer_spot(s, dkind) for s in spots) if kind[-1] == side else []):
        cuts += [s0, s0 + sw]
    cuts.append(length)
    pieces, dormers, painted = [], [], {}
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        if b <= a:
            continue
        seg = (bx, by + a, bw, b - a) if along_ns else (bx + a, by, b - a, bh)
        if k % 2 == 0:
            cap = dict(_NO_CAPS)
            if a == 0:
                cap.update({d: v for d, v in cap_start.items() if v})
            if b == length:
                cap.update({d: v for d, v in cap_end.items() if v})
            pieces.append((kind, "Three", cap, seg))
            continue
        sx, sy, sw, sh = seg
        eave = {"E": (sx + deep, sy, eave_d, sh), "W": (sx, sy, eave_d, sh),
                "S": (sx, sy + deep, sw, eave_d), "N": (sx, sy, sw, eave_d)}[side]
        pocket = {"E": (sx, sy, deep, sh), "W": (sx + eave_d, sy, deep, sh),
                  "S": (sx, sy, sw, deep), "N": (sx, sy + eave_d, sw, deep)}[side]
        pieces.append((kind, _SLOPE_DEPTHS[eave_d], dict(_NO_CAPS), eave))
        pieces.append(("Dormer" + side, DORMER_DEPTH, dict(_NO_CAPS), pocket))
        front, cheeks = dormer_edges(side, pocket)
        cut = dormer_near_cheek(side, pocket)
        cheeks = [c for c in cheeks if c not in {e[:3] for e in cut}]
        dormers.append({"level": level, "side": side, "kind": dkind, "pocket": pocket,
                        "front": front, "cheeks": cheeks, "cut": cut})
        for off, tiles in dormer_roof_tiles(side, dkind, pocket).items():
            painted.setdefault(level + off, {}).update(tiles)
    return pieces, dormers, painted


def dormer_spot(spot, dkind: str) -> tuple:
    """(first square along the eave, width) of a dormer spot: an int (the kind's own width) or
    a (start, width) pair (tbx._dormer_spots_over: a small dormer one or two squares wide)."""
    if isinstance(spot, (tuple, list)):
        return int(spot[0]), int(spot[1])
    return int(spot), DORMER_WIDE_OF.get(dkind, DORMER_WIDE)


def dormer_cells(side: str, strip, spot, dkind: str) -> list:
    """A dormer's pocket squares in an eave strip (its rows by the attic wall)."""
    bx, by, bw, bh = strip
    s0, wide = dormer_spot(spot, dkind)
    deep = DORMER_DEEP_OF.get(dkind, ATTIC_EAVES - 1)
    out = []
    for t in range(s0, s0 + wide):
        for d in range(deep):
            out.append({"S": (bx + t, by + d), "N": (bx + t, by + bh - 1 - d),
                        "E": (bx + d, by + t), "W": (bx + bw - 1 - d, by + t)}[side])
    return out


def rear_lid_hidden(across: int, deep: int) -> bool:
    """Whether a box dormer on an attic's far eave (N, W) stays under the ridge as the camera
    sees it (review 2 2026-11-16: rear lids stood up over the ridge, Alton 2580, 2758, 4905). Its
    lid's far edge (3.12 m over the attic floor, `ATTIC_EAVES - deep` squares from the eave) is
    hidden where the ridge in front of it is high enough: on screen a point a square nearer
    the camera and so much lower draws lower, so the ridge hides what is less than twice its
    height above the lid behind it."""
    inner = across - 2 * ATTIC_EAVES
    if inner <= FULL_PEAK + 1:
        ridge = 3.0 + min(inner / 2, 3.0)                # 45 degrees: a metre a square
    else:
        ridge = 3.0 + min(inner, PEAK30_DRAWN) / 2 * math.tan(math.radians(30))
    behind = deep + inner / 2                            # squares from the lid's far edge to the ridge
    return behind <= 2 * (ridge - 3.12)


def rooflight_tiles(pieces: dict, mask) -> dict:
    """{floor: {(x, y): tile}}: rooflights on the camera's slope of the biggest pitched
    range (a loft room the range is too narrow to hold as the game's attic)."""
    best = None
    for z, ps in pieces.items():
        for p in ps:
            kind, depth, _cap, (rx, ry, rw, rh) = p
            if kind in ("PeakWE", "PeakNS", "Peak30WE", "Peak30NS"):
                along = rw if kind.endswith("WE") else rh
                if best is None or along > best[0]:
                    best = (along, z, p)
    if best is None:
        return {}
    along, z, (kind, depth, _cap, (rx, ry, rw, rh)) = best
    we = kind.endswith("WE")
    across = rh if we else rw
    if kind.startswith("Peak30"):
        rows, base = min(2, (min(across, PEAK30_DRAWN) - 1) // 2), 8
    else:
        k = {"Point5": 0, "One": 1, "OnePoint5": 1, "Two": 2, "TwoPoint5": 2}.get(depth)
        if k is None:
            k = min(3, across // 2)
        rows, base = min(3, k), 0
    if rows < 1 or along < 2 * DORMER_MARGIN + 1:
        return {}
    row = 2 if rows >= 2 else 1
    n = max(1, (along - 2 * DORMER_MARGIN + 1) // ROOFLIGHT_EVERY)
    out = {}
    for t in range(n):
        a = DORMER_MARGIN + int(round((t + 0.5) * (along - 2 * DORMER_MARGIN) / n - 0.5))
        # A 30-degree range is drawn from its north (west) edge, eleven across at most.
        far = min(across, PEAK30_DRAWN) if kind.startswith("Peak30") else across
        if we:
            x, y, slot = rx + a, ry + far - row, base + row - 1
        else:
            x, y, slot = rx + far - row, ry + a, base + (3 if base == 0 else 2) + row - 1
        out[(x, y)] = "roofs_rooflight_uk_01_%d" % slot
    return {z: out}


def _gable(pieces, kind, box, st, open_end, roof30, hip=False, low_pitch=False):
    """A gable over `box` whose ridge runs `kind` (WE or NS): 45 degrees while
    it peaks across (up to FULL_PEAK + 1 tiles), else 30 degrees on an odd
    width with a flat strip on the north or west side, as tbx.py does.
    `hip` (a listed building whose listing says hipped: listed_building_maker):
    a 30-degree hip (Peak30Quad) instead where the game can build one - both
    ends free, at most HIP_MAX_ACROSS across (odd), an odd length (tbx.py's
    rule for the lot compiler).
    `low_pitch` (a 1960s-70s style's `low_pitch`): 30 degrees on a narrow range too,
    wherever it is at least three across."""
    from .tbx import _NO_CAPS, _peak_depth, HIP_MAX_ACROSS
    bx, by, bw, bh = box
    across = bh if kind == "WE" else bw

    def caps(x, y, w, h):
        cap = dict(_NO_CAPS)
        if kind == "WE":
            cap["cappedW"] = open_end([(x - 1, yy) for yy in range(y, y + h)])
            cap["cappedE"] = open_end([(x + w, yy) for yy in range(y, y + h)])
        else:
            cap["cappedN"] = open_end([(xx, y - 1) for xx in range(x, x + w)])
            cap["cappedS"] = open_end([(xx, y + h) for xx in range(x, x + w)])
        return cap

    odd = across if across % 2 else across - 1
    if hip and roof30 and 3 <= odd <= HIP_MAX_ACROSS and (bw if kind == "WE" else bh) % 2 == 1:
        free = caps(*box)
        if all(free.get(k) for k in (("cappedW", "cappedE") if kind == "WE" else ("cappedN", "cappedS"))):
            peak = (bx, by + across - odd, bw, odd) if kind == "WE" else (bx + across - odd, by, odd, bh)
            strip = (bx, by, bw, across - odd) if kind == "WE" else (bx, by, across - odd, bh)
            pieces.setdefault(st, []).append(("Peak30Quad", "Zero", dict(_NO_CAPS), peak))
            if strip[2] and strip[3]:
                pieces.setdefault(st - 1, []).append(("FlatTop", "Three", dict(_NO_CAPS), strip))
            return
    if (across <= FULL_PEAK + 1 and not (low_pitch and odd >= 3)) or not roof30:
        pieces.setdefault(st, []).append(
            ("PeakWE" if kind == "WE" else "PeakNS", _peak_depth(across), caps(*box), box))
        return
    # The game's 30-degree pieces stop at eleven across (Slope30*1-5 and the
    # peak, buildroofs.py): a 13-wide piece was drawn 11 wide from its north
    # or west edge, its last two rows on the camera's side left open. The
    # rest goes into the flat strip on the far side.
    odd = min(odd, PEAK30_DRAWN)
    if kind == "WE":
        peak = (bx, by + across - odd, bw, odd)
        strip = (bx, by, bw, across - odd)
    else:
        peak = (bx + across - odd, by, odd, bh)
        strip = (bx, by, across - odd, bh)
    pieces.setdefault(st, []).append(
        ("Peak30WE" if kind == "WE" else "Peak30NS", "Zero", caps(*peak), peak))
    if strip[2] and strip[3]:
        pieces.setdefault(st - 1, []).append(("FlatTop", "Three", dict(_NO_CAPS), strip))


# A lean-to is named for the way it faces, downhill; its high edge is the
# other side.
_FLIP = {"SlopeN": "SlopeS", "SlopeS": "SlopeN", "SlopeE": "SlopeW", "SlopeW": "SlopeE"}


def _high_edge(kind, x, y, w, h):
    """The tiles just past a lean-to's high edge."""
    if kind == "SlopeE":
        return [(x - 1, yy) for yy in range(y, y + h)]
    if kind == "SlopeW":
        return [(x + w, yy) for yy in range(y, y + h)]
    if kind == "SlopeS":
        return [(xx, y - 1) for xx in range(x, x + w)]
    return [(xx, y + h) for xx in range(x, x + w)]


# Gable caps from the roofs' own heights (settle_caps). A gable end is capped
# where any of it stands above what is beyond it: the outside, a lower or
# flat part, a narrower range, or a cross range whose ridge is lower. It is
# left open where it runs into a roof as high (a cross range's slope, the
# same roof going on next door). A cap there stood loose in front of the
# other roof (the end of a terrace house's range at every party line, a rear
# wing's end against the main roof), and the old rule - most of the squares
# beyond are outside, lower or flat - left the rest of an end open (a range
# meeting a narrower cross wing, half of its end past the building's edge).
_DEPTH_TILES = {"Point5": 0.5, "One": 1, "OnePoint5": 1.5, "Two": 2, "TwoPoint5": 2.5, "Three": 3}
_CAP_RISE30 = math.tan(math.radians(30)) / 3     # storeys a 30-degree roof rises a tile
CAP_EPS = 0.05                                    # storeys: higher than this is above


def _roof_height(piece, z, x, y):
    """How high (in storeys, from the ground) a roof piece listed on floor z
    stands at its square (x, y), at that square's far edge: a slope tile's top.
    None where it draws nothing that closes the roof (a dormer)."""
    kind, depth, _cap, (rx, ry, rw, rh) = piece
    if kind == "FlatTop":
        return z + 1
    if kind in ("PeakWE", "PeakNS"):
        n = rh if kind == "PeakWE" else rw
        i = (y - ry) if kind == "PeakWE" else (x - rx)
        d = min(i + 1, n - i)
        return z + min(d, n / 2, _DEPTH_TILES.get(depth, 3)) / 3
    if kind in ("Peak30WE", "Peak30NS"):
        n = min(rh if kind == "Peak30WE" else rw, PEAK30_DRAWN)
        i = (y - ry) if kind == "Peak30WE" else (x - rx)
        d = min(i + 1, n - i)
        return z + max(0, min(d, n / 2)) * _CAP_RISE30
    if kind == "Peak30Quad":
        d = min(x - rx, y - ry, rx + rw - 1 - x, ry + rh - 1 - y) + 1
        return z + d * _CAP_RISE30
    if kind in _FLIP:
        k = _DEPTH_TILES.get(depth, 3)
        i = {"SlopeS": y - ry, "SlopeN": ry + rh - 1 - y,
             "SlopeE": x - rx, "SlopeW": rx + rw - 1 - x}[kind]
        return z + max(0, k - i) / 3
    return None


def _ridge_axis(kind):
    if kind in ("PeakWE", "Peak30WE", "SlopeN", "SlopeS"):
        return "WE"
    if kind in ("PeakNS", "Peak30NS", "SlopeE", "SlopeW"):
        return "NS"
    return None


def _ridge_height(z, piece):
    rx, ry, rw, rh = piece[3]
    return max(_roof_height(piece, z, x, y) or z for y in range(ry, ry + rh) for x in range(rx, rx + rw))


def _back_half(piece):
    """How many rows (a WE range) or columns (NS) of a pitched range lie on its
    north (west) side of the ridge: the half that faces away from the camera."""
    kind, depth, _cap, (_x, _y, w, h) = piece
    n = h if kind in ("PeakWE", "Peak30WE") else w
    if kind.startswith("Peak30"):
        return (min(n, PEAK30_DRAWN) - 1) // 2
    return min(n // 2, int(_DEPTH_TILES.get(depth, 3)))


OUTSHOT_MAX = 3    # a strip beside a range's eave this deep or less is a lean-to off it (the slope pieces stop at three)


def outshot(main, rect, form):
    """The lean-to a rectangle of a pitched part's footprint becomes when it lies
    along the eave of the part's main range (its largest rectangle, roof_plan),
    falling away from it, or None. Roofed as a range of its own, the strip got a
    ridge and gable of its own beside the main one: a stepped ridge, its caps
    standing on the next range's slope (Alton 3025: three ranges 11, 9 and 7
    wide down one part, their tile-hung caps read as redder hip slopes)."""
    mx, my, mw, mh = main
    rx, ry, rw, rh = rect
    if form == "NS" and my <= ry and ry + rh <= my + mh and rw <= OUTSHOT_MAX:
        if rx + rw == mx:
            return "SlopeW"
        if rx == mx + mw:
            return "SlopeE"
    if form == "WE" and mx <= rx and rx + rw <= mx + mw and rh <= OUTSHOT_MAX:
        if ry + rh == my:
            return "SlopeN"
        if ry == my + mh:
            return "SlopeS"
    return None


def flatten_unbacked(pieces, leans, level_of, mask) -> int:
    """A lean-to whose high edge does not run up against anything as high as
    its top, by the roofs as planned (not only by storeys: roof_plan's `backed`
    lets an equal part's pitched roof back it, but along that part's eave or
    gable end that roof is lower than the lean-to's top), is laid flat at its
    storey's top instead, in place. Left pitched, its high edge was open: a
    lean-to falling away from the camera (SlopeN / SlopeW) draws nothing, and
    its whole attic floor showed (Alton 4682: a 2-wide SlopeW along a range's
    back eave, the "missing west slope"; 4218: a 1-row SlopeN against a 30-degree
    gable end, the roof "a row short" of the house behind). One facing the
    camera (SlopeS / SlopeE) is left be: its own slope hides its high edge, as
    a peaked roof's near half hides the far one. Returns how many were laid flat."""
    h, w = len(mask), len(mask[0])
    flat = 0
    for st, p in leans:
        kind, depth, cap, (rx, ry, rw, rh) = p
        if kind not in ("SlopeN", "SlopeW"):
            continue      # one facing the camera hides its own high edge, as a peak's near half does
        top = st + _DEPTH_TILES.get(depth, 3) / 3
        edge = _high_edge(kind, rx, ry, rw, rh)
        good = 0
        for x, y in edge:
            cover = int(level_of[y][x]) if 0 <= x < w and 0 <= y < h and mask[y][x] else 0
            for z2, ps in pieces.items():
                for q in ps:
                    if q is p or q[0].startswith("Dormer"):
                        continue
                    qx, qy, qw, qh = q[3]
                    if qx <= x < qx + qw and qy <= y < qy + qh:
                        cover = max(cover, _near_height(q, z2, x, y, kind) or 0)
            good += cover >= top - CAP_EPS
        if good >= LEAN_BACKED * len(edge):
            continue
        ps = pieces[st]
        ps.remove(p)
        pieces.setdefault(st - 1, []).append(("FlatTop", "Three", dict(cap), (rx, ry, rw, rh)))
        flat += 1
    return flat


def _near_height(piece, z, x, y, lean):
    """How high a roof piece stands on the side of its square (x, y) that a
    lean-to of kind `lean` runs up to (the lean-to's high edge is that side).
    Along a gable end (or a lean-to's end) that is the roof's cross-section
    there; along an eave the roof's floor; along a lean-to's high edge its top."""
    kind, depth = piece[0], piece[1]
    here = _roof_height(piece, z, x, y)
    if here is None or kind == "FlatTop":
        return here
    across_x = lean in ("SlopeE", "SlopeW")      # the side faces west or east
    if kind == "Peak30Quad":
        return z                                  # a hip's every side is an eave
    if kind in _FLIP:
        high = {"SlopeE": "W", "SlopeW": "E", "SlopeS": "N", "SlopeN": "S"}[kind]
        side = {"SlopeE": "E", "SlopeW": "W", "SlopeS": "S", "SlopeN": "N"}[lean]   # q's side the lean-to is on
        if (high in "WE") != across_x:
            return here                           # along its end: its cross-section
        return z + _DEPTH_TILES.get(depth, 3) / 3 if side == high else z
    axis = _ridge_axis(kind)
    return here if (axis == "WE") == across_x else z


def run_into_cross(pieces) -> int:
    """A range whose camera-side end (the east end of a WE range, the south end
    of an NS one) meets the back half of a cross range at least as high is run
    on over that half, to the cross range's ridge, in place, as BuildingEd
    builds a valley: two roofs overlapping (the lot compiler lays both). Left
    to stop at the cross range's eave, its gable end stood over the cross
    range's back half, which draws nothing (buildroofs.py): an open triangle
    in the roof at the junction, or with settle_caps a wall-coloured one
    (building 1791: an Edwardian end house's main range meeting its front
    cross wing, KnoxMap UK 2026-11-15). Only the ends' front halves (ridge to
    camera-side eave) need the cross range beyond them; the back half may
    end over a yard or a lean-to. Returns how many ranges were run on."""
    peaks = ("PeakWE", "PeakNS", "Peak30WE", "Peak30NS")
    run = 0
    for z, ps in pieces.items():
        for i, p in enumerate(ps):
            kind, depth, cap, (rx, ry, rw, rh) = p
            # A lean-to too (2026-11-16): one along a wing's side whose end met the
            # wing's back half stood its capped end up in front of the wing's slope.
            lean = kind in ("SlopeS", "SlopeN", "SlopeE", "SlopeW")
            if kind not in peaks and not lean:
                continue
            we = kind.endswith("WE") or kind in ("SlopeS", "SlopeN")
            n = rh if we else rw
            front = range(0, n) if lean else range(n // 2, n)   # the ridge (an odd range's middle) to the camera-side eave
            for q in ps:
                if q is p or q[0] not in peaks or q[0].endswith("WE") == we:
                    continue
                qx, qy, qw, qh = q[3]
                if we:
                    meets = qx == rx + rw and all(qy <= ry + k < qy + qh for k in front)
                else:
                    meets = qy == ry + rh and all(qx <= rx + k < qx + qw for k in front)
                d = _back_half(q)
                if not meets or d < 1 or _ridge_height(z, q) < _ridge_height(z, p) - CAP_EPS:
                    continue
                box = (rx, ry, rw + d, rh) if we else (rx, ry, rw, rh + d)
                if lean:
                    ps[i] = (kind, depth, dict(cap), box)
                    run += 1
                    break
                # The new end is judged on its front half only (settle_caps): its back
                # half may stand over a yard or a lean-to (building 1791), and capped
                # for that, a wall-coloured wedge stood two tiles out past the real
                # gable. Left open, the back slope's last tiles end it.
                ps[i] = (kind, depth, dict(cap, front_only="E" if we else "S"), box)
                run += 1
                break
    return run


_NO_FLAT_CAPS = {"cappedW": False, "cappedN": False, "cappedE": False, "cappedS": False}
ROW_STEP = 2      # terrace neighbours' ranges this many rows apart in depth are evened (even_rows)


def even_rows(plans) -> int:
    """Terrace houses in one joined row whose ranges meet end to end with their
    camera-side eaves in line (the south eave of a west-east range, the east
    eave of a north-south one) but differ in depth by up to ROW_STEP rows: the
    deeper range is cut back to its neighbour's depth, the same piece as the
    neighbour's, and the rows left over on its far side are laid flat at the
    storey's top. Left as they were, the deeper range's ridge stood higher and
    its gable stood up over the next roof at every such party line (Alton 1856
    beside 1857, 9 and 7 rows: a tile-hung triangle through the terrace roof).
    `plans` as settle_caps takes them, changed in place, repeated until nothing
    changes (a row of three evens to its shallowest). Returns how many ranges
    were cut back."""
    peaks = ("PeakWE", "PeakNS", "Peak30WE", "Peak30NS")
    cut = 0
    for _ in range(8):
        ranges = []
        for k, (x0, y0, roof) in enumerate(plans):
            for z, ps in ((roof or {}).get("pieces") or {}).items():
                for i, p in enumerate(ps):
                    if p[0] in peaks:
                        rx, ry, rw, rh = p[3]
                        ranges.append((k, z, i, p[0].endswith("WE"), (x0 + rx, y0 + ry, rw, rh)))
        by_end = collections.defaultdict(list)
        for r in ranges:
            k, z, i, we, (wx, wy, ww, wh) = r
            by_end[(z, we, wx if we else wy)].append(r)       # its west (north) end line
        changed = 0
        done = set()
        for a in ranges:
            ka, z, ia, we, (ax, ay, aw, ah) = a
            for b in by_end.get((z, we, ax + aw if we else ay + ah), ()):
                kb, _z, ib, _we, (bx, by, bw, bh) = b
                if kb == ka or (ka, z, ia) in done or (kb, z, ib) in done:
                    continue
                for deep, shallow in ((a, b), (b, a)):
                    kd, _, idd, _, (dx, dy, dw, dh) = deep
                    ks, _, iss, _, (sx, sy, sw, sh) = shallow
                    if we and not (dy + dh == sy + sh and 0 < dh - sh <= ROW_STEP and sh >= 3):
                        continue
                    if not we and not (dx + dw == sx + sw and 0 < dw - sw <= ROW_STEP and sw >= 3):
                        continue
                    x0, y0, roof = plans[kd]
                    ps = roof["pieces"][z]
                    old = ps[idd]
                    src = plans[ks][2]["pieces"][z][iss]
                    lx, ly = dx - x0, dy - y0
                    if we:
                        keep, rest = (lx, ly + dh - sh, dw, sh), (lx, ly, dw, dh - sh)
                    else:
                        keep, rest = (lx + dw - sw, ly, sw, dh), (lx, ly, dw - sw, dh)
                    ps[idd] = (src[0], src[1], dict(old[2]), keep)
                    roof["pieces"].setdefault(z - 1, []).append(("FlatTop", "Three", dict(_NO_FLAT_CAPS), rest))
                    done.update({(kd, z, idd), (ks, z, iss)})
                    changed += 1
                    break
        if not changed:
            break
        cut += changed
    return cut


def settle_caps(plans) -> int:
    """Cap each gable end of these planned roofs by how high it stands against
    what is beyond it (see CAP_EPS above), in place. `plans` are (x0, y0, roof)
    with roof as roof_plan returns it, all in one tile grid: one building's
    alone (roof_plan), or every building of a map at once (build.py), so a
    terrace house's ends see the roofs and walls next door. Returns how many
    ends changed."""
    walls: dict = {}                      # (x, y) -> storeys of wall
    over: dict = collections.defaultdict(list)   # (x, y) -> [(plan, z, piece)]
    for k, (x0, y0, roof) in enumerate(plans):
        if not roof:
            continue
        for lvl, lm in enumerate(roof.get("level_masks") or ()):
            for y, row in enumerate(lm):
                for x, v in enumerate(row):
                    if v:
                        key = (x0 + x, y0 + y)
                        walls[key] = max(walls.get(key, 0), lvl + 1)
        for z, ps in (roof.get("pieces") or {}).items():
            for p in ps:
                if p[0].startswith("Dormer"):
                    continue
                rx, ry, rw, rh = p[3]
                for y in range(ry, ry + rh):
                    for x in range(rx, rx + rw):
                        over[(x0 + x, y0 + y)].append((k, z, p))
    peaks = {}

    def ridge(z, p):
        key = id(p)
        if key not in peaks:
            rx, ry, rw, rh = p[3]
            peaks[key] = max(_roof_height(p, z, x, y) or z
                             for y in range(ry, ry + rh) for x in range(rx, rx + rw))
        return peaks[key]

    changed = 0
    for k, (x0, y0, roof) in enumerate(plans):
        if not roof:
            continue
        for z, ps in (roof.get("pieces") or {}).items():
            for p in ps:
                kind, _depth, cap, (rx, ry, rw, rh) = p
                axis = _ridge_axis(kind)
                # Lean-tos' ends too (buildroofs draws their caps): a lean-to wing's end
                # at the outside was never capped and showed its attic floor (Alton 4075).
                if kind not in ("PeakWE", "PeakNS", "Peak30WE", "Peak30NS") and kind not in _FLIP:
                    continue
                if axis == "WE":
                    ends = {"W": [((rx, y), (rx - 1, y)) for y in range(ry, ry + rh)],
                            "E": [((rx + rw - 1, y), (rx + rw, y)) for y in range(ry, ry + rh)]}
                else:
                    ends = {"N": [((x, ry), (x, ry - 1)) for x in range(rx, rx + rw)],
                            "S": [((x, ry + rh - 1), (x, ry + rh)) for x in range(rx, rx + rw)]}
                for side, cells in ends.items():
                    if cap.get("front_only") == side:     # a range run on (run_into_cross)
                        cells = cells[len(cells) // 2:]
                    exposed = False
                    for (ox, oy), (bx, by) in cells:
                        mine = _roof_height(p, z, ox, oy)
                        here = (x0 + bx, y0 + by)
                        if here not in walls and here not in over:
                            exposed = True              # the outside
                            break
                        cover = walls.get(here, 0)
                        for k2, z2, q in over.get(here, ()):
                            if q is p:
                                continue
                            other = _ridge_axis(q[0])
                            qx, qy = here[0] - plans[k2][0], here[1] - plans[k2][1]
                            # a roof running across a far (west, north) end hides it up to its
                            # ridge, its near half standing between the end and the camera; at a
                            # camera-side (east, south) end the roof beyond starts with its far
                            # half, which hides nothing above its own slope: the end stood open
                            # over it, an open triangle down to the attic floor (audit, 2026-11-16)
                            far_end = side in ("W", "N")
                            h = ridge(z2, q) if other and other != axis and far_end else _roof_height(q, z2, qx, qy)
                            cover = max(cover, h or 0)
                        if mine > cover + CAP_EPS:
                            exposed = True
                            break
                    key = "capped" + side
                    if bool(cap.get(key)) != exposed:
                        cap[key] = exposed
                        changed += 1
    return changed


def join_units(geo: dict, overlay) -> dict:
    """KnoxMap UK: units a landmark is made of joined into one building (an inn the
    address step split into its hotel and its restaurant). A regional entry's
    `join` lists the other units' OSM ids: their outlines are unioned into its
    own, their uses added to its, and they are not built on their own."""
    joins = {oid: e["join"] for oid, e in ((overlay or {}).get("buildings") or {}).items() if e.get("join")}
    if not joins:
        return geo
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
    feats = geo["features"]
    by = {str(f.get("properties", {}).get("osm_id")): f for f in feats}
    dropped, new = set(), {}
    for oid, others in joins.items():
        f = by.get(oid)
        parts = [by[o] for o in others if o in by]
        if not f or not parts:
            continue
        eps = 1e-7                                       # a hair, in degrees: units that only touch
        g = unary_union([shape(x["geometry"]).buffer(eps) for x in [f] + parts]).buffer(-eps)
        if g.geom_type != "Polygon":
            continue                                    # not touching: left as they are (a landmark
                                                        # laid apart gives its `footprint` instead)
        props = dict(f["properties"])
        props["knox_uses"] = list(props.get("knox_uses") or []) + [
            u for x in parts for u in (x["properties"].get("knox_uses") or [])]
        new[oid] = dict(f, geometry=mapping(g), properties=props)
        dropped |= {o for o in others if o in by}
    return dict(geo, features=[new.get(str(x.get("properties", {}).get("osm_id")), x) for x in feats
                               if str(x.get("properties", {}).get("osm_id")) not in dropped])


def extend_outlines(geo: dict, overlay, proj) -> dict:
    """KnoxMap UK: parts of a landmark its outline misses (St Lawrence's north
    chapel, which neither OSM nor the LiDAR outline has): a regional entry's
    `extend`, rectangles [x, y, w, h] in map tiles, unioned into its outline.
    Or its `footprint`: rectangles that are its outline, in place of the one
    the block step laid; its `join`ed pieces are then not built."""
    entries = (overlay or {}).get("buildings") or {}
    ext = {oid: e["extend"] for oid, e in entries.items() if e.get("extend")}
    # `footprint`: the landmark's own squares, in place of the outline the block
    # step laid (the Quaker meeting house: its range and its wing)
    own = {oid: e["footprint"] for oid, e in entries.items() if e.get("footprint")}
    if not ext and not own:
        return geo
    from shapely.geometry import Polygon, mapping, shape
    from shapely.ops import unary_union

    def boxes(rects):
        out = []
        for x, y, w, h in rects:
            corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            out.append(Polygon([tuple(reversed(proj.to_latlon(px, py))) for px, py in corners]))
        return out
    applied = set()
    feats = []
    for f in geo["features"]:
        oid = str(f.get("properties", {}).get("osm_id"))
        if oid in own:
            g = unary_union([b.buffer(1e-7) for b in boxes(own[oid])]).buffer(-1e-7)
            if g.geom_type == "MultiPolygon":
                # a speck the buffering leaves where two rectangles meet at a corner
                # (no wider than the buffer); a real part is kept, and then refused
                g = unary_union([p for p in g.geoms if p.minimum_rotated_rectangle.length > 1e-5])
            if g.geom_type == "Polygon":
                f = dict(f, geometry=mapping(g))
                applied.add(oid)
                if ext.get(oid):
                    print(f"landmark {oid}: its footprint is its outline - its `extend` is not used")
            else:
                print(f"landmark {oid}: its footprint's rectangles do not touch - the outline is kept")
        elif ext.get(oid):
            g = unary_union([shape(f["geometry"]).buffer(1e-7)] + [b.buffer(1e-7) for b in boxes(ext[oid])]).buffer(-1e-7)
            if g.geom_type == "Polygon":
                f = dict(f, geometry=mapping(g))
        feats.append(f)
    joined = {o for oid in applied for o in entries[oid].get("join") or ()}
    return dict(geo, features=[f for f in feats if str(f.get("properties", {}).get("osm_id")) not in joined])


def landmark_of(overlay, osm_id, x0: int, y0: int) -> dict | None:
    """A landmark's description and its tiles (listed_building_maker apply.py,
    from landmarks/<entry>_*.json), with where Build put its box (landmark_uk.py)."""
    e = _entry(overlay, osm_id)
    if not e or not e.get("landmark"):
        return None
    return dict(e["landmark"], at=[x0, y0])


def roof_plan(overlay, osm_id, x0: int, y0: int, mask, roof30: bool = True,
              low_pitch: bool = False, front: str | None = None) -> dict | None:
    """Storeys per part and the roof pieces over them, for one placed building.

    The overlay's "roof" list holds parts in map tiles, [x, y, w, h, form,
    storeys], form one of WE / NS (a gable whose ridge runs that way), flat,
    or SlopeN/E/S/W (a lean-to). Returned, in this building's own tiles:
      levels       the most storeys any part has
      level_masks  per storey, the tiles that storey covers
      pieces       {floor: [(RoofType, Depth, caps, (x, y, w, h))]}
    Pitched roofs sit on the floor above their part's top storey, flat ones on
    that storey itself, as tbx.py places KnoxMap's own.
    """
    import numpy as np
    from .layout import roof_rects
    from .tbx import _NO_CAPS, _peak_depth

    e = _entry(overlay, osm_id)
    if e and e.get("lockup"):
        # KnoxMap UK (garages package): a garage's one storey, flat or pitched by its lookup
        # (export_regional.uk_lockups), not the LiDAR's parts (a 2.5 m lock-up read as gables)
        e = dict(e, roof=lockup_roof(e["lockup"], x0, y0, mask), attic=[], dormers=[], hip=False)
    if e and e.get("tower") and e.get("roof"):
        # KnoxMap UK (tower package): a council tower's flat roof and its lift motor room on top
        e = dict(e, roof=tower_roof(e, x0, y0, mask), attic=[], dormers=[], hip=False)
    if not e or not e.get("roof"):
        return None
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    owner = np.full((h, w), -1, dtype=int)
    parts = e["roof"]
    for i, (px, py, pw, ph, _form, _st) in enumerate(parts):
        xa, ya = max(0, px - x0), max(0, py - y0)
        xb, yb = min(w, px - x0 + pw), min(h, py - y0 + ph)
        if xa < xb and ya < yb:
            owner[ya:yb, xa:xb] = np.where(m[ya:yb, xa:xb], i, owner[ya:yb, xa:xb])
    if (owner[m] < 0).all():
        return None
    # Tiles no part covers go with their nearest part. (Shifted without
    # wrapping round: np.roll would hand the top row the bottom row's part.)
    def shifted(a, dy, dx):
        out = np.full_like(a, -1)
        ys = slice(max(dy, 0), h + min(dy, 0))
        xs = slice(max(dx, 0), w + min(dx, 0))
        yo = slice(max(-dy, 0), h + min(-dy, 0))
        xo = slice(max(-dx, 0), w + min(-dx, 0))
        out[ys, xs] = a[yo, xo]
        return out

    for _ in range(h + w):
        todo = m & (owner < 0)
        if not todo.any():
            break
        grown = owner.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = shifted(owner, dy, dx)
            grown = np.where(todo & (grown < 0) & (sh >= 0), sh, grown)
        if (grown == owner).all():
            break
        owner = grown
    # A gable or flat part no more than SLIVER tiles across, beside a part
    # of the same storeys, is the LiDAR's eaves and belongs to that part.
    # Left alone, two side by side (Odiham's High Street rows) became a
    # lean-to running up into a one-tile flat strip: open along its top.
    # Folded into the neighbour with the longest shared edge, repeatedly, so
    # a run of slivers ends up in the range they lie along.
    from collections import Counter
    folding = True
    while folding:
        folding = False
        for i, p in enumerate(parts):
            if p[4] not in ("WE", "NS", "flat"):
                continue
            reg = (owner == i) & m
            if not reg.any():
                continue
            ys, xs = np.nonzero(reg)
            if min(xs.max() - xs.min(), ys.max() - ys.min()) + 1 > SLIVER:
                continue
            edge = Counter()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                beside = shifted(owner, dy, dx)[reg]
                edge.update(int(j) for j in beside[(beside >= 0) & (beside != i)])
            near = [j for j, _n in edge.most_common()
                    if int(parts[j][5]) == int(p[5]) and parts[j][4] in ("WE", "NS", "flat")]
            if near:
                owner[reg] = near[0]
                folding = True
    # Parts of one form and height meeting end to end (one beyond the other
    # along their ridge) are one range: the planner splits a range at a change
    # of width, and each piece roofed alone got its own ridge and caps - a
    # stepped ridge with a gable standing on the next piece's slope (Alton
    # 3025: NS parts 11, 9 and 7 wide in a row). Side by side they stay apart:
    # that is a valley between two ranges.
    merging = True
    while merging:
        merging = False
        for i, p in enumerate(parts):
            if p[4] not in ("WE", "NS") or not (owner == i).any():
                continue
            ends = (1, 0) if p[4] == "NS" else (0, 1)      # (dy, dx) along the ridge
            sides = (0, 1) if p[4] == "NS" else (1, 0)
            mine = (owner == i) & m
            for j, q in enumerate(parts):
                if j == i or q[4] != p[4] or int(q[5]) != int(p[5]):
                    continue
                theirs = (owner == j) & m
                if not theirs.any():
                    continue
                end = int((mine & shifted(theirs.astype(int), -ends[0], -ends[1]).astype(bool)).sum()
                          + (mine & shifted(theirs.astype(int), ends[0], ends[1]).astype(bool)).sum())
                side = int((mine & shifted(theirs.astype(int), -sides[0], -sides[1]).astype(bool)).sum()
                           + (mine & shifted(theirs.astype(int), sides[0], sides[1]).astype(bool)).sum())
                if end and end > side:
                    owner[theirs] = i
                    merging = True
    level_of = np.zeros((h, w), dtype=int)
    for i, p in enumerate(parts):
        level_of[owner == i] = int(p[5])
    # Attics (Building_types roof_plan.py `attic`): rooms in the roof, the
    # way vanilla B42 builds them (a house in Muldraugh, cell 6,35). The
    # part's top storey is the attic: the roof slopes from both eaves lie on
    # the attic floor and are a storey high ATTIC_EAVES in, where the attic's
    # own walls stand, hidden behind them; the peak over the middle is on the
    # floor above. The eave strips' top storey is the one below.
    attics = {}
    pockets = {}
    for rect in e.get("attic") or []:
        for i, p in enumerate(parts):
            if list(p[:4]) == list(rect[:4]) and p[4] in ("WE", "NS"):
                reg = (owner == i) & m
                if not reg.any():
                    continue
                ys, xs = np.nonzero(reg)
                ax, ay, aw, ah = int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
                if int(reg.sum()) != aw * ah:
                    # Not solid: the part's own box (roof_plan.py) reached
                    # past the real mask here (an L-shaped or notched
                    # building). The slopes and dormers below assume a solid
                    # rectangle, so this part skips the attic and is roofed
                    # the plain way, through roof_rects below as usual.
                    continue
                across = aw if p[4] == "NS" else ah
                # roof_plan.py's ATTIC_MIN_ACROSS (2*ATTIC_EAVES + 5) already
                # gates this before an attic is planned; this is only a floor
                # against the inner gable going empty or negative (>= 1 wide)
                # if a plan from an older run ever supplies a narrower one.
                if across < 2 * ATTIC_EAVES + 3:
                    continue
                eaves = np.zeros_like(m)
                if p[4] == "NS":
                    eaves[:, ax:ax + ATTIC_EAVES] = True
                    eaves[:, ax + aw - ATTIC_EAVES:ax + aw] = True
                else:
                    eaves[ay:ay + ATTIC_EAVES, :] = True
                    eaves[ay + ah - ATTIC_EAVES:ay + ah, :] = True
                level_of[reg & eaves] = int(p[5]) - 1
                attics[i] = (ax, ay, aw, ah)
                # Dormers on the street eave: pockets of the attic out into
                # the slope, the eave's last tile left as roof in front.
                side = rect[4] if len(rect) > 4 else ""
                dkind = rect[5] if len(rect) > 5 and rect[5] in DORMER_KINDS else "box"
                if dkind in DORMER_SMALL and side in ("N", "W"):
                    side = ""                   # no small dormer on a far eave (review 2026-11-16)
                wide, deep = DORMER_WIDE_OF[dkind], DORMER_DEEP_OF[dkind]
                along = ah if p[4] == "NS" else aw
                if side in ("N", "W") and not rear_lid_hidden(across, deep):
                    side = ""                   # a rear box whose lid would show over the ridge (review 2)
                spots = dormer_spots(along, dkind) if side else []
                cells = []
                for s0 in spots:
                    for t in range(s0, s0 + wide):
                        for d in range(deep):
                            if side == "E":
                                cells.append((ax + aw - ATTIC_EAVES + d, ay + t))
                            elif side == "W":
                                cells.append((ax + ATTIC_EAVES - 1 - d, ay + t))
                            elif side == "S":
                                cells.append((ax + t, ay + ah - ATTIC_EAVES + d))
                            else:
                                cells.append((ax + t, ay + ATTIC_EAVES - 1 - d))
                if cells and all(0 <= x < w and 0 <= y < h and m[y, x] for x, y in cells):
                    for x, y in cells:
                        level_of[y, x] = int(p[5])
                    pockets[i] = (side, spots, wide, dkind)
    levels = int(level_of[m].max())
    level_masks = [(m & (level_of > lvl)).tolist() for lvl in range(levels)]
    # An arch (KnoxMap UK, Building_types/src/regional/passages.py): where a
    # road or path passes through the building, the ground floor is left out
    # and the floors above bridge it - only with a floor above to bridge it.
    passage = [(x - x0, y - y0) for x, y in e.get("passage") or ()]
    passage = [(x, y) for x, y in passage if 0 <= x < w and 0 <= y < h and m[y, x] and level_of[y, x] >= 2]
    if passage and levels >= 2:
        ground = m & (level_of > 0)
        for x, y in passage:
            ground[y, x] = False
        level_masks[0] = ground.tolist()
    if e.get("tower") and levels >= 3:
        # (tower package) a council tower's ground floor set back behind columns along its front
        level_masks[0] = tower_recess(level_masks[0], front)

    def covered(x, y):
        return 0 <= x < w and 0 <= y < h and m[y, x]

    pieces: dict[int, list] = {}
    leans: list = []          # the parts' lean-tos, (floor, piece): checked against the roofs round them below
    dormers: list = []        # each dormer's walls and roof, for tbx.py (dormer_edges, dormer_roof_tiles)
    dormer_eaves: list = []   # each eave with dormers: tbx._resite_dormers sets them over the windows below
    painted: dict = {}        # {floor: {(x, y): tile}}: the dormers' roofs and rooflights, laid over the roof

    def outside(cells):
        return sum(1 for x, y in cells if not covered(x, y)) * 2 > len(cells)

    def backed(cells, st):
        """Most of these tiles hold something a lean-to roofed at storey
        `st` can run up against: a taller part, or an equal pitched one."""
        good = sum(1 for x, y in cells if covered(x, y) and owner[y, x] >= 0 and (
            level_of[y, x] > st or (level_of[y, x] == st and parts[owner[y, x]][4] in ("WE", "NS"))))
        return good >= LEAN_BACKED * len(cells)

    for i, (_px, _py, _pw, _ph, form, st) in enumerate(parts):
        region = (owner == i) & m
        if not region.any():
            continue
        st = int(st)

        def open_end(cells):
            # Capped where the roof ends at the outside, or over a lower part,
            # or over a flat or lean-to part as high (in game, 2026-10-19: left
            # open, the gable showed the ceiling through it).
            return sum(1 for x, y in cells
                       if not covered(x, y) or level_of[y, x] < st
                       or (level_of[y, x] == st and owner[y, x] >= 0 and parts[owner[y, x]][4] not in ("WE", "NS"))
                       ) * 2 > len(cells)

        if i in attics:
            ax, ay, aw, ah = attics[i]
            side, spots, wide, dkind = pockets.get(i, ("", [], DORMER_WIDE, "box"))
            deep = DORMER_DEEP_OF.get(dkind, ATTIC_EAVES - 1)
            eave_d = ATTIC_EAVES - deep
            ends = (lambda cells: sum(1 for x, y in cells
                                      if not covered(x, y) or level_of[y, x] < st - 1) * 2 > len(cells))
            def slope(kind, box, along_ns):
                """The slope along one eave, in runs between its dormers:
                each dormer a Dormer piece over its pocket and a low slope
                over the eave tile in front of it."""
                bx, by, bw, bh = box
                length = bh if along_ns else bw
                cuts = [0]
                for s0 in (sorted(spots) if kind[-1] == side else []):
                    cuts += [s0, s0 + wide]
                cuts.append(length)
                for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
                    if b <= a:
                        continue
                    seg = (bx, by + a, bw, b - a) if along_ns else (bx + a, by, b - a, bh)
                    cap = dict(_NO_CAPS)
                    if k % 2 == 0:
                        if along_ns:
                            cap["cappedN"] = a == 0 and ends([(x, ay - 1) for x in range(bx, bx + bw)])
                            cap["cappedS"] = b == length and ends([(x, ay + ah) for x in range(bx, bx + bw)])
                        else:
                            cap["cappedW"] = a == 0 and ends([(ax - 1, y) for y in range(by, by + bh)])
                            cap["cappedE"] = b == length and ends([(ax + aw, y) for y in range(by, by + bh)])
                        pieces.setdefault(st - 1, []).append((kind, "Three", cap, seg))
                        continue
                    # A dormer: its roof over the pocket (`deep` rows by the attic wall), the
                    # eave's rows in front of it a low slope of their own.
                    sx, sy, sw, sh = seg
                    eave = {"E": (sx + deep, sy, eave_d, sh), "W": (sx, sy, eave_d, sh),
                            "S": (sx, sy + deep, sw, eave_d), "N": (sx, sy, sw, eave_d)}[side]
                    pocket = {"E": (sx, sy, deep, sh), "W": (sx + eave_d, sy, deep, sh),
                              "S": (sx, sy, sw, deep), "N": (sx, sy + eave_d, sw, deep)}[side]
                    pieces.setdefault(st - 1, []).append((kind, _SLOPE_DEPTHS[eave_d], dict(_NO_CAPS), eave))
                    pieces.setdefault(st - 1, []).append(("Dormer" + side, DORMER_DEPTH, dict(_NO_CAPS), pocket))
                    front, cheeks = dormer_edges(side, pocket)
                    cut = dormer_near_cheek(side, pocket)
                    cheeks = [c for c in cheeks if c not in {e[:3] for e in cut}]
                    dormers.append({"level": st - 1, "side": side, "kind": dkind, "pocket": pocket,
                                    "front": front, "cheeks": cheeks, "cut": cut})
                    for off, tiles in dormer_roof_tiles(side, dkind, pocket).items():
                        painted.setdefault(st - 1 + off, {}).update(tiles)
                if kind[-1] == side and spots:
                    dormer_eaves.append({"level": st - 1, "kind": kind, "strip": box, "along_ns": along_ns,
                                         "side": side, "dkind": dkind, "spots": list(spots)})

            if form == "NS":
                slope("SlopeW", (ax, ay, ATTIC_EAVES, ah), True)
                slope("SlopeE", (ax + aw - ATTIC_EAVES, ay, ATTIC_EAVES, ah), True)
                inner = (ax + ATTIC_EAVES, ay, aw - 2 * ATTIC_EAVES, ah)
            else:
                slope("SlopeN", (ax, ay, aw, ATTIC_EAVES), False)
                slope("SlopeS", (ax, ay + ah - ATTIC_EAVES, aw, ATTIC_EAVES), False)
                inner = (ax, ay + ATTIC_EAVES, aw, ah - 2 * ATTIC_EAVES)
            _gable(pieces, form, inner, st, open_end, roof30, low_pitch=low_pitch)
            continue

        rects = roof_rects(region.astype(int).tolist(), keep_greedy=True)
        for n_rect, (rx, ry, rw, rh, _c) in enumerate(rects):
            kind = form
            if n_rect and form in ("WE", "NS"):
                kind = outshot(rects[0][:4], (rx, ry, rw, rh), form) or form
            if kind in ("WE", "NS", "flat") and min(rw, rh) <= SLIVER:
                # A strip too narrow to pitch along its length: a lean-to
                # down to the outside if it is on the building's edge.
                if rh <= SLIVER and rw > rh:
                    kind = ("SlopeN" if outside([(x, ry - 1) for x in range(rx, rx + rw)]) else
                            "SlopeS" if outside([(x, ry + rh) for x in range(rx, rx + rw)]) else "flat")
                elif rw <= SLIVER:
                    kind = ("SlopeW" if outside([(rx - 1, y) for y in range(ry, ry + rh)]) else
                            "SlopeE" if outside([(rx + rw, y) for y in range(ry, ry + rh)]) else "flat")
            if kind in ("WE", "NS"):
                # One crest per range: the planner has already split a range
                # wherever the LiDAR shows a valley. Narrow ranges are 45-degree
                # gables; one too wide to peak at 45 is a 30-degree gable, which
                # peaks across up to 13 tiles. Only wider than that is it split
                # into gables side by side.
                across = rh if kind == "WE" else rw
                n = 1 if across <= PEAK30_MAX else math.ceil(across / PEAK30_MAX)
                cuts = [across * k // n for k in range(n + 1)]
                for a, b in zip(cuts, cuts[1:]):
                    if kind == "WE":
                        box = (rx, ry + a, rw, b - a)
                    else:
                        box = (rx + a, ry, b - a, rh)
                    _gable(pieces, kind, box, st, open_end, roof30, hip=bool(e.get("hip")), low_pitch=low_pitch)
                continue
            cap = dict(_NO_CAPS)
            if kind.startswith("Slope"):
                # A lean-to is open along its high edge: it must run up
                # against something taller - a taller part, or the slope of
                # an equal part's pitched roof. Otherwise it faces the other
                # way if that side is backed, else it becomes a gable (it
                # closes its own ends), or, too narrow to pitch, flat.
                if not backed(_high_edge(kind, rx, ry, rw, rh), st):
                    flipped = _FLIP[kind]
                    if backed(_high_edge(flipped, rx, ry, rw, rh), st):
                        kind = flipped
                    elif min(rw, rh) > SLIVER:
                        _gable(pieces, "NS" if kind in ("SlopeE", "SlopeW") else "WE",
                               (rx, ry, rw, rh), st, open_end, roof30, low_pitch=low_pitch)
                        continue
                    else:
                        pieces.setdefault(st - 1, []).append(("FlatTop", "Three", cap, (rx, ry, rw, rh)))
                        continue
                across = rw if kind in ("SlopeE", "SlopeW") else rh
                piece = (kind, _SLOPE_DEPTHS.get(across, "Three"), cap, (rx, ry, rw, rh))
                pieces.setdefault(st, []).append(piece)
                leans.append((st, piece))
            else:
                pieces.setdefault(st - 1, []).append(("FlatTop", "Three", cap, (rx, ry, rw, rh)))
    flatten_unbacked(pieces, leans, level_of, m)
    # A hall (a church's nave and aisles) is open from the ground floor to
    # its roof: its storeys above the ground are walls with no floor. The
    # tower - the tallest flat part - keeps its floors and stairs, and may be
    # built in a wall of its own (a brick tower on a flint church).
    void: dict[int, set] = {}
    accent = None
    if e.get("hall"):
        for i, p in enumerate(parts):
            if p[4] == "flat" and int(p[5]) >= levels:
                if e.get("tower_wall"):
                    ys, xs = np.nonzero((owner == i) & m)
                    accent = {"cells": set(zip(xs.tolist(), ys.tolist())),
                              "entry": wall_entry(*e["tower_wall"])}
                continue
            ys, xs = np.nonzero((owner == i) & m)
            cells = set(zip(xs.tolist(), ys.tolist()))
            for lvl in range(1, int(p[5])):
                void.setdefault(lvl, set()).update(cells)
    # Dormers sit on the top roof's slopes, on the same floor as that roof.
    for dx, dy, dw, dh, kind in e.get("dormers") or []:
        bx, by = dx - x0, dy - y0
        if 0 <= bx and 0 <= by and bx + dw <= w and by + dh <= h and m[by:by + dh, bx:bx + dw].all():
            pieces.setdefault(levels, []).append((kind, "Two", dict(_NO_CAPS), (bx, by, dw, dh)))
    # A house's upper floors in a wall of their own (export_regional
    # house_parts `upper_wall`: brick below, roughcast or tile-hanging above),
    # and its bays (`bay`).
    upper = None
    if e.get("upper_wall"):
        ys, xs = np.nonzero(m)
        cells = set(zip(xs.tolist(), ys.tolist()))
        # Part by part: an L-shaped house's wing runs the other way (one ridge
        # for the whole house put its panel on the wing's gable end).
        ridges = []
        for i, p in enumerate(parts):
            if p[4] in ("WE", "NS"):
                py_, px_ = np.nonzero((owner == i) & m)
                ridges.append((set(zip(px_.tolist(), py_.tolist())), p[4]))
        ridges = ridges or tower_ridges(e, m, x0, y0)   # (tower package) a flat-roofed tower's long sides
        upper = upper_accents(wall_entry(*e["upper_wall"]), cells,
                              ridges if e.get("upper_sides") == "long" else None)
    # A joined row built as one building (export_regional house_colours `render`, a colour
    # style per home in row order): each home's squares, a slice along the row's long side,
    # in its own colour - the style's ground wall (its painted plinth) on the ground floor
    # and its upper wall above, as accents (tbx.py) in place of the row's upper wall there.
    accents = home_accents(overlay, e, m, upper, levels, front)
    # Each part's squares as they ended up, in this building's tiles: its box,
    # form, storeys and how many squares (garage_for finds the garage wing).
    shapes = []
    for i, p in enumerate(parts):
        py_, px_ = np.nonzero((owner == i) & m)
        if len(px_):
            shapes.append((int(px_.min()), int(py_.min()), int(px_.max()), int(py_.max()), p[4], int(p[5]),
                           int(len(px_))))
    # Each gable end capped by the heights round it, within the building
    # (build.py settles them again with the buildings next door).
    plan = {"levels": levels, "level_masks": level_masks, "pieces": pieces}
    run_into_cross(pieces)
    settle_caps([(0, 0, plan)])
    if e.get("rooflights") and not dormers:
        for z, tiles in rooflight_tiles(pieces, m).items():
            painted.setdefault(z, {}).update(tiles)
    return {"levels": levels, "level_masks": level_masks, "pieces": pieces, "void": void,
            "accent": accent, "accents": accents, "upper": upper, "bay": bay_tiles(e.get("bay"), e.get("bay_wall")), "parts": shapes,
            "dormers": dormers, "painted": painted, "dormer_eaves": dormer_eaves}


def home_slices(m, n: int, front: str | None = None) -> list:
    """A row's footprint `m` cut into `n` homes side by side along its street front (west
    to east, north to south; with no front known, along its longer side): [set of (x, y)]."""
    import numpy as np
    ys, xs = np.nonzero(m)
    along_x = front in ("S", "N") if front in ("S", "N", "E", "W") else         (xs.max() - xs.min()) >= (ys.max() - ys.min())
    lo, hi = (int(xs.min()), int(xs.max()) + 1) if along_x else (int(ys.min()), int(ys.max()) + 1)
    cuts = [lo + round(k * (hi - lo) / n) for k in range(n + 1)]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        out.append({(int(x), int(y)) for x, y in zip(xs, ys) if a <= (x if along_x else y) < b})
    return out


def home_accents(overlay, e, m, upper, levels: int, front: str | None = None) -> list:
    """Accents for a joined row's homes in colours of their own (`render`); `upper` (the
    row's upper-wall accents) loses those homes' squares, in place. And a tower's roof range in
    a wall of its own (`tower` "plant_wall", a wall set's West tile and window pieces:
    export_regional.SLAB_PLANT_WALL): tower_roof's part over the main roof, from its storey up."""
    homes = e.get("render")
    out = []
    if isinstance(homes, list) and len(homes) >= 2 and overlay:
        made = overlay.get("_styles") or {}
        specs = {s["name"]: s for s in (overlay.get("palette") or {}).get("add", [])}
        for name, cells in zip(homes, home_slices(m, len(homes), front)):
            if not cells or name == e.get("style") or name not in made:
                continue
            spec = specs.get(name) or {}
            ground = made[name].get("exterior")
            if not ground:
                continue
            up_wall = spec.get("upper_wall")
            if up_wall and levels >= 2:
                out.append({"cells": cells, "entry": ground, "levels": [0]})
                out.append({"cells": cells, "entry": wall_entry(f"{up_wall}_000", f"{up_wall}_016"), "from_level": 1})
            else:
                out.append({"cells": cells, "entry": ground})
            for a in upper or []:
                a["cells"] = set(a["cells"]) - cells
    wall = (e.get("tower") or {}).get("plant_wall") if isinstance(e.get("tower"), dict) else None
    parts = e.get("roof") or []
    if not wall or not parts:
        return out
    x0, y0 = min(int(p[0]) for p in parts), min(int(p[1]) for p in parts)
    top = min(int(p[5]) for p in parts)
    cells = {(x - x0, y - y0) for px, py, pw, ph, _f, st in parts if int(st) > top
             for x in range(int(px), int(px) + int(pw)) for y in range(int(py), int(py) + int(ph))}
    if cells:
        out.append({"cells": cells, "entry": wall_entry(*wall), "from_level": top})
    return out


# Chimney stacks: the game's own, as Riverside has them (B42): one tile, a
# stack a little over a storey tall standing on the roof's floor, with a pair
# of pots on top of it, above the fireplace. fixtures_fireplaces_01 64-70 are
# the stack in seven bricks and stones, 72 and 73 the pots. A palette style
# names its stack (`chimney`); others take CHIMNEY_FOR their name, else red.
CHIMNEY_STACK = "fixtures_fireplaces_01_64"     # pink-red brick
CHIMNEY_FOR = {"brick": "fixtures_fireplaces_01_67", "render": "fixtures_fireplaces_01_66",
               "panel": "fixtures_fireplaces_01_65", "stucco": "fixtures_fireplaces_01_69"}
CHIMNEY_POTS = ("fixtures_fireplaces_01_72", "fixtures_fireplaces_01_73")
STACK_LONG = 9                                  # a range this long gets a stack at each end
STACK_APART = 5                                 # tiles between stacks, at least
STACK_MAX = 3                                   # stacks on one building, at most
STACK_MAIN_SHARE = 0.5                          # a style's own stacks only on ranges this share of the biggest
# How high a ridge stands, in storeys: a 45-degree gable by its BuildingEd
# depth (thirds of a storey), a 30-degree one by its width (a 45-degree roof
# rises a third of a storey a tile; a 30-degree one tan 30 of that).
_DEPTH_STOREYS = {"Point5": 1 / 6, "One": 1 / 3, "OnePoint5": 1 / 2, "Two": 2 / 3,
                  "TwoPoint5": 5 / 6, "Three": 1.0}
_RISE30 = math.tan(math.radians(30)) / 3
STACK_HIGH_RIDGE = 1.0   # over a ridge higher than this the stack stands a floor up


def chimney_for(style: dict | None) -> str:
    """The stack tile for a house style."""
    style = style or {}
    return style.get("chimney") or CHIMNEY_FOR.get(style.get("name") or "", CHIMNEY_STACK)


def chimney_tiles(roof: dict | None, x0: int, y0: int, stack: str = CHIMNEY_STACK,
                  stacks: str | None = None, party=None) -> list:
    """Stacks on the ridges of a planned roof's top ranges, in map tiles, as
    (x, y, level, layer, tile) for structures.pack_loose.
    A style's `stacks` (build round 6): "gable_ends" a stack on the ridge at each end of
    a range (a Georgian house's end stacks); "party_walls" one on the ridge at each end
    that meets the house next door, `party(map_x, map_y)` saying whether a square is
    another building's (build.py lays one of each such pair: the house across the wall
    makes the same stack), a free-standing house's as usual."""
    if not roof:
        return []
    top = roof["levels"]
    spots = []
    if stacks in ("gable_ends", "party_walls"):
        mains = sorted(roof["pieces"].get(top, []), key=lambda p: -p[3][2] * p[3][3])
        biggest = mains[0][3][2] * mains[0][3][3] if mains else 0
        for roof_type, depth, _cap, (rx, ry, rw, rh) in mains:
            if rw * rh < STACK_MAIN_SHARE * biggest:
                continue                    # the main ranges only: not a back wing's
            if roof_type in ("PeakWE", "Peak30WE") and rw >= 3 and rh >= 3:
                n = min(rh, PEAK30_DRAWN) if roof_type == "Peak30WE" else rh
                ridge = ry + (n - 1) // 2
                ends = [((rx, ridge), (rx - 1, ridge)), ((rx + rw - 1, ridge), (rx + rw, ridge))]
                across = rh
            elif roof_type in ("PeakNS", "Peak30NS") and rh >= 3 and rw >= 3:
                n = min(rw, PEAK30_DRAWN) if roof_type == "Peak30NS" else rw
                ridge = rx + (n - 1) // 2
                ends = [((ridge, ry), (ridge, ry - 1)), ((ridge, ry + rh - 1), (ridge, ry + rh))]
                across = rw
            else:
                continue
            high = (min(across, PEAK30_DRAWN) / 2 * _RISE30) if roof_type.startswith("Peak30")                 else _DEPTH_STOREYS.get(depth, 1.0)
            for s, beyond in ends:
                if stacks == "party_walls" and not (party and party(x0 + beyond[0], y0 + beyond[1])):
                    continue
                if len(spots) < STACK_MAX + 1 and all(abs(s[0] - q[0]) + abs(s[1] - q[1]) > 1 for q, _h in spots):
                    spots.append((s, high))
        if not spots and stacks == "party_walls":
            return chimney_tiles(roof, x0, y0, stack)        # a house standing alone: as usual
    if stacks in ("gable_ends", "party_walls"):
        return _stack_tiles(spots, top, x0, y0, stack, roof["pieces"].get(top, []))
    # Longest ranges first, so the main roof gets its stacks before a wing.
    ranges = sorted(roof["pieces"].get(top, []), key=lambda p: -p[3][2] * p[3][3])
    for roof_type, depth, _cap, (rx, ry, rw, rh) in ranges:
        if roof_type in ("PeakWE", "Peak30WE") and rw >= 4 and rh >= 3:
            ridge = ry + (rh - 1) // 2
            here = [(rx + 1, ridge)] + ([(rx + rw - 2, ridge)] if rw >= STACK_LONG else [])
            across = rh
        elif roof_type in ("PeakNS", "Peak30NS") and rh >= 4 and rw >= 3:
            ridge = rx + (rw - 1) // 2
            here = [(ridge, ry + 1)] + ([(ridge, ry + rh - 2)] if rh >= STACK_LONG else [])
            across = rw
        else:
            continue
        high = (across / 2 * _RISE30) if roof_type.startswith("Peak30") else _DEPTH_STOREYS.get(depth, 1.0)
        for s in here:
            # Side-by-side gables of a double-pile roof share their stacks.
            if len(spots) < STACK_MAX and all(abs(s[0] - t[0]) + abs(s[1] - t[1]) > STACK_APART
                                              for t, _h in spots):
                spots.append((s, high))
    return _stack_tiles(spots, top, x0, y0, stack, ranges)


def _on_band(pieces, sx, sy) -> bool:
    """Whether a square is on the flat band of a depth Three 45-degree roof more than six
    across: its top tiles lie on the level above the roof (buildroofs.band_squares)."""
    for roof_type, depth, _cap, (rx, ry, rw, rh) in pieces:
        if depth == "Three" and roof_type == "PeakWE" and rx <= sx < rx + rw and ry + 3 <= sy < ry + rh - 3:
            return True
        if depth == "Three" and roof_type == "PeakNS" and ry <= sy < ry + rh and rx + 3 <= sx < rx + rw - 3:
            return True
    return False


def _stack_tiles(spots, top, x0, y0, stack, pieces=()) -> list:
    # The stack stands on the roof's floor, as in the game's own towns, and
    # clears a ridge up to a storey high; over a higher ridge (a wide
    # 30-degree roof) it stands a floor up, its foot hidden in the roof.
    # (It was a box of brick walls, the same red on every house.)
    # On a depth Three roof's flat band (a 45-degree gable seven or more across) it stands
    # on the band, a floor up: the band's top tiles, on the level above, buried a stack on
    # the roof's floor and left its TV aerial floating (showcase 2026-11-16).
    out = []
    for n, ((sx, sy), high) in enumerate(spots):
        z = top if high <= STACK_HIGH_RIDGE and not _on_band(pieces, sx, sy) else top + 1
        out.append((x0 + sx, y0 + sy, z, "Furniture", stack))
        out.append((x0 + sx, y0 + sy, z, "Furniture2", CHIMNEY_POTS[(sx + sy + n) % 2]))
    return out


# Plinths, bands and cornices (listed_building_maker/makers/trim_kit.py, sheet
# wall_trim_uk_01): each a west and a north piece, at these slots.
TRIM_SHEET = "wall_trim_uk_01"
TRIMS = {"plinth_black": 0, "plinth_brick": 2, "band_white": 4, "band_stone": 6, "cornice_white": 8,
         "cornice_stone": 10, "parapet_brick": 12, "parapet_white": 14}
# The housing styles' plinths (asset_creator/housing_kit/plinths.py; a style's
# `plinth`, export_regional house_parts), each in its own wall kit's brick.
HOUSE_TRIM_SHEET = "wall_trim_uk_02"
# Four pieces each: west wall, north wall, both (inside corner), outside corner's post.
HOUSE_TRIMS = {"dpc_buff70": 0, "dpc_orange80": 4, "dpc_red50": 8, "dpc_rededw": 12, "plinth_rededw": 16,
               "plinth_flemish": 20,
               # council housing, flats, bungalows, 1980s terraces (2026-10-19)
               "dpc_iwc": 24, "dpc_fletton": 28, "dpc_brown70": 32, "dpc_buff80": 36, "dpc_red80": 40}


# Downpipes (listed_building_maker/makers/drain_kit.py, sheet drains_uk_01):
# [side: west, north][end of the wall run: start, end][foot, middle, top, one storey].
DRAIN_SHEET = "drains_uk_01"
DRAINS = [[[f"{DRAIN_SHEET}_{4 * (2 * s + a) + p:03d}" for p in range(4)] for a in range(2)] for s in range(2)]
# Eaves gutters (asset_creator/housing_kit/gutters.py, sheet trims_gutter_uk_01: eight pieces a
# variant, tbx._lay_gutters) by a style's `gutter` (palette field, export_regional.house_parts):
# cast-iron ogee (Georgian to Edwardian), black plastic half-round, white uPVC square-line, each
# bare or on a white fascia board. The downpipes go with it: cast iron with hopper heads
# (drains_uk_01), or plastic (drains_uk_02: black 0-15, white 16-31, drains_uk_01's layout).
GUTTER_SHEET = "trims_gutter_uk_01"
GUTTER_KINDS = ("cast_iron", "cast_iron_fascia", "black", "black_fascia", "white", "white_fascia")
PLASTIC_DRAIN_SHEET = "drains_uk_02"


def _drain_set(sheet: str, base: int) -> list:
    return [[[f"{sheet}_{base + 4 * (2 * s + a) + p:03d}" for p in range(4)] for a in range(2)] for s in range(2)]


def gutter_kit(kind: str | None) -> tuple[dict, list] | None:
    """({"main": eight gutter tiles, "dormer": the same gutter with no fascia (a box dormer has
    its own)}, its downpipes) for a style's `gutter`, or None ("none", unknown)."""
    if kind not in GUTTER_KINDS:
        return None
    v = GUTTER_KINDS.index(kind)
    tiles = lambda k: [f"{GUTTER_SHEET}_{8 * k + i:03d}" for i in range(8)]
    pipes = (DRAINS if kind.startswith("cast_iron")
             else _drain_set(PLASTIC_DRAIN_SHEET, 0 if kind.startswith("black") else 16))
    return {"main": tiles(v), "dormer": tiles(v - v % 2)}, pipes


# Soil stacks (drains package, 2026-11-17; asset_creator/housing_kit/soil_stacks.py, sheet
# drains_uk_03: kind k's pieces at 10 k + 5 side + part): one a house, on a back or side wall
# (tbx._lay_soil_stack), from a style's `soil_stack` (palette field, export_regional.house_parts):
# a kind ("cast_iron" to the 1950s, "grey" PVC 1960s-70s, "black" PVC from the 1980s), or
# {"kind": ..., "prefer": "extension"} where the bathroom is in a lower back part (Victorian
# and Edwardian terraces' back extensions).
SOIL_SHEET = "drains_uk_03"
SOIL_KINDS = ("cast_iron", "grey", "black")
SOIL_PARTS = ("foot", "mid", "top", "single", "vent")


def soil_kit(spec) -> dict | None:
    """{"tiles": [side W, N][foot, mid, top, single, vent], "prefer": None | "extension"} for a
    style's `soil_stack`, or None (none, unknown)."""
    kind = spec.get("kind") if isinstance(spec, dict) else spec
    if kind not in SOIL_KINDS:
        return None
    base = 10 * SOIL_KINDS.index(kind)
    return {"tiles": [[f"{SOIL_SHEET}_{base + 5 * s + p:03d}" for p in range(len(SOIL_PARTS))] for s in range(2)],
            "prefer": spec.get("prefer") if isinstance(spec, dict) else None}


# KnoxMap UK wall details (2026-11-16): window heads and cills by period (asset_creator/
# housing_kit/window_dress.py, sheet wall_trim_uk_03) and climbers (climbers.py, sheet
# wall_climbers_uk_01), from a building's `window_heads` / `window_heads_upper` / `cills` /
# `climbers` (export_regional.house_parts, from the palette style's fields); laid by
# tbx._lay_window_dress and tbx._lay_climbers.
DRESS_SHEET = "wall_trim_uk_03"
HEAD_KINDS = ("gauged_red", "keystone_stone", "keystone_white", "segmental_red", "segmental_buff",
              "segmental_poly", "lintel_stone", "lintel_painted", "soldier_red", "soldier_brown",
              "soldier_dark", "tile_creasing", "lintel_concrete")
CILL_KINDS = ("stone", "painted", "tile", "concrete", "brick_on_edge")
DRESS_SHAPES = (9, 13, 14)          # window shapes with pieces (buildtiles.UK_WINDOW_SHAPES)
DRESS_CILL_BASE = 84
# Eaves heads (window_dress.py EAVES_BASE): a top storey's tall window (shape 9) under a gutter,
# whose full head the gutter hides - each head kind squashed to 4 px under the gutter's lip,
# slot DRESS_EAVES_BASE + 4 k + 2 d + side (d 0 a bare gutter, 1 one on a fascia board).
DRESS_EAVES_BASE = 114
CLIMBER_SHEET = "wall_climbers_uk_01"
CLIMBER_KINDS = ("wisteria", "ivy", "virginia", "rose")
CLIMBER_PIECES = ("foot", "solo", "upper", "spread")


def window_dress_tiles(heads, cills, heads_upper=None) -> dict | None:
    """{"heads": {shape: (west, north)}, "heads_upper": ..., "cills": ...} for a building's
    head and cill kinds (None or "none": no piece; an unknown kind is none)."""
    def kit(kind, kinds, base):
        if kind not in kinds:
            return None
        k = kinds.index(kind)
        return {shape: tuple(f"{DRESS_SHEET}_{base + 6 * k + 2 * s + side:03d}" for side in (0, 1))
                for s, shape in enumerate(DRESS_SHAPES)}
    out = {"heads": kit(heads, HEAD_KINDS, 0), "cills": kit(cills, CILL_KINDS, DRESS_CILL_BASE)}
    out["heads_upper"] = kit(heads_upper, HEAD_KINDS, 0) if heads_upper else out["heads"]

    def eaves(kind):
        if kind not in HEAD_KINDS:
            return None
        k = HEAD_KINDS.index(kind)
        return {d: tuple(f"{DRESS_SHEET}_{DRESS_EAVES_BASE + 4 * k + 2 * d + side:03d}" for side in (0, 1))
                for d in (0, 1)}
    out["heads_eaves"] = eaves(heads)
    out["heads_upper_eaves"] = eaves(heads_upper) if heads_upper else out["heads_eaves"]
    return out if out["heads"] or out["cills"] or out["heads_upper"] else None


def climber_tiles(spec) -> dict | None:
    """A building's climber ({"kind": "ivy", "front": bool}): {piece: (west, north)} and
    whether it may grow on the street front (a house set back from the pavement)."""
    spec = spec if isinstance(spec, dict) else {"kind": spec}
    if spec.get("kind") not in CLIMBER_KINDS:
        return None
    c = CLIMBER_KINDS.index(spec["kind"])
    out = {p: tuple(f"{CLIMBER_SHEET}_{8 * c + 2 * k + side:03d}" for side in (0, 1))
           for k, p in enumerate(CLIMBER_PIECES)}
    return dict(out, kind=spec["kind"], front=bool(spec.get("front")))


# Moss and lichen on an old roof (export_regional house_parts `roof_moss`, 2026-11-17): the
# covering's roof_kit `_moss` sheets in place of its own, on its slopes and tops, 45 and 30 degrees.
ROOF_MOSS = {"roofs_uk_01_tile": "roofs_uk_01_tile_moss", "roofs_30_uk_01_tile": "roofs_30_uk_01_tile_moss",
             "roofs_uk_01_slate": "roofs_uk_01_slate_moss", "roofs_30_uk_01_slate": "roofs_30_uk_01_slate_moss"}


def roof_moss_style(e, style: dict) -> dict:
    """The style with its roof's clay tile or slate swapped for the mossy sheets where the
    building's entry says `roof_moss` (any other covering left alone)."""
    if not (e or {}).get("roof_moss") or not style.get("roof"):
        return style
    roof, hit = copy.deepcopy(style["roof"]), False
    for group in ("slopes", "tops"):
        tiles = (roof.get(group) or {}).get("tiles") or {}
        for k, v in tiles.items():
            sheet, _sep, i = str(v).rpartition("_")
            if sheet in ROOF_MOSS:
                tiles[k], hit = f"{ROOF_MOSS[sheet]}_{i}", True
    return dict(style, roof=roof) if hit else style


def _wall_details(e, style: dict) -> dict:
    """A building's window heads, cills and climber (above) into its style for tbx.py."""
    e = e or {}
    if e.get("window_heads") or e.get("cills"):
        dress = window_dress_tiles(e.get("window_heads"), e.get("cills"), e.get("window_heads_upper"))
        if dress:
            style = dict(style, window_dress=dress)
    if e.get("climbers") and (kit := climber_tiles(e["climbers"])):
        style = dict(style, climbers=kit)
    return style


UNIT_KEYS = ("style", "blank_upper", "blank", "loading", "upper_wall", "upper_sides")


def style_for(overlay, osm_id, kind: str | None, style: dict) -> dict:
    e = _entry(overlay, osm_id)
    if e and e.get("loading") and (e["loading"].get("kind") or "industrial") not in ("*", kind):
        # an industrial unit's look only where Build builds a works (a school's or a
        # hospital's buildings are works to the shops step too: Alton College's were clad),
        # a farm building's where it builds a barn
        e = {k: v for k, v in e.items() if k not in UNIT_KEYS}
    style = _shop_front(overlay, e, _styled(overlay, e, kind, style))
    # A building's own wall trims (a listed building's: `wall_trim`
    # {"plinth": "plinth_black", ...}), as (west, north) sprites for tbx.py.
    trims = {}
    for k, v in ((e or {}).get("wall_trim") or {}).items():
        sheet, i, n = (TRIM_SHEET, TRIMS[v], 2) if v in TRIMS else (HOUSE_TRIM_SHEET, HOUSE_TRIMS.get(v), 4)
        if i is not None:
            trims[k] = tuple(f"{sheet}_{i + j:03d}" for j in range(n))
    if trims:
        style = dict(style)
        style["wall_trim"] = trims
    # A house's upper wall and bays (export_regional house_parts) for tbx.py
    # when the building has no roof plan of its own (a unit split from a
    # terrace: QA, 2026-10-19, 861 of Alton's had neither).
    if (e or {}).get("upper_wall") or (e or {}).get("bay"):
        style = dict(style)
        if e.get("upper_wall"):
            style["house_upper"] = {"entry": wall_entry(*e["upper_wall"]), "sides": e.get("upper_sides")}
        if e.get("bay"):
            style["house_bay"] = bay_tiles(e["bay"], e.get("bay_wall"))
    if (e or {}).get("drains") and e.get("gutter") != "none":     # (thatch: no gutter, no downpipes)
        style = dict(style)
        style["drains"] = DRAINS
    if (e or {}).get("gutter") and (kit := gutter_kit(e["gutter"])):
        style = dict(style, gutters=kit[0])
        if e.get("drains"):
            style["drains"] = kit[1]
    if (e or {}).get("soil_stack") and (soil := soil_kit(e["soil_stack"])):
        style = dict(style, soil_stack=soil)
    if (e or {}).get("wide_windows"):
        style = dict(style, wide_windows=e["wide_windows"])
    style = _wall_details(e, style)
    if (e or {}).get("rooms"):
        # what the room solver needs (rooms_uk.py): its look, form, EPC rooms
        style = dict(style, uk_rooms=dict(e["rooms"], osm_id=str(osm_id)))
    style = detail_b_style(e, style)         # KnoxMap UK detail batch B: bargeboards, pent roof, conservatory
    style = ed2_style(e, style)              # KnoxMap UK external details batch ED2: roof and gables
    style = ed34_style(e, style, kind)       # KnoxMap UK ED34: quoins, plaques, doorstep
    style = ed5_style(e, style)              # KnoxMap UK ED5: alarm, meters, dish, baskets, window boxes
    style = overhang_style(e, style)         # SR5: eaves and verge overhangs (timber frame, thatch)
    style = roof_moss_style(e, style)        # KnoxMap UK: moss and lichen on an old roof (roof_moss)
    style = tower_style(e, style)            # (tower package) a council tower's plant room: no windows
    style = flats_style(e, style, kind)      # (flats package) a block's balconies, Juliets, entry panel
    if overlay is not None:
        style = dict(style, uk_map=True)      # a UK map's building (pillars_uk, build._make_one)
    return style


def _styled(overlay, e, kind: str | None, style: dict) -> dict:
    if not e or not e.get("style"):
        return style
    chosen = (overlay.get("_styles") or {}).get(e["style"])
    if chosen is None:
        return style
    if kind is None:
        return chosen
    # A shop or church keeps its rooms and inside; only the outside changes.
    mixed = dict(style)
    # (Grime is the outside too: a light wall kit has none - listed_building_maker.)
    for part in ("exterior", "window", "roof", "trim", "shutters", "grime", "chimney", "no_chimney",
                 "wide_windows", "low_pitch", "stacks"):
        if part in chosen:
            mixed[part] = chosen[part]
    mixed["name"] = f"{style.get('name', kind)}+{e['style']}"
    return mixed


def pub_kind_of(e) -> str | None:
    """A pub's kind for its front outside: export_regional's `pub_kind` ("inn" / "estate"),
    else "inn" for a building with a pub's fascia or beer garden; None for no pub."""
    e = e or {}
    sign = (e.get("fascia") or {}).get("sign") if isinstance(e.get("fascia"), dict) else None
    if e.get("pub_kind") in ("inn", "estate"):
        return e["pub_kind"]
    if (sign or "").startswith("pub_") or e.get("beer_garden") or e.get("trade") == "pub":
        return "inn"
    return None


def _shop_front(overlay, e, style: dict) -> dict:
    """A shop's storefront (with Erika's Tiles): the colour's sheet the data
    picked (`shopfront`, Building_types export_regional.py) and, when the
    palette says so, no signs (Erika's are American shop names)."""
    front = (e or {}).get("shopfront")
    signs = ((overlay or {}).get("palette") or {}).get("shop_signs", True)
    uk = (e or {}).get("uk_front")
    pub = pub_kind_of(e)
    if (not front and signs and not uk and not (e or {}).get("blank_upper") and not (e or {}).get("superstore")
            and not (e or {}).get("blank") and not pub):
        return style
    style = dict(style)                  # never the shared catalogue style itself
    # KnoxMap UK: what the front outside is dressed for (shopfront_uk.py): the fascia's
    # trade (export_regional `trade`: fish_chips, newsagent...) and a pub's kind
    if (e or {}).get("trade"):
        style["uk_trade"] = e["trade"]
    if pub:
        style["uk_pub"] = pub
    if front:
        style["storefront"] = front
    if not signs:
        style["shop_signs"] = False
    if (e or {}).get("blank_upper"):
        style["blank_upper"] = True      # a superstore's upper walls: cladding, no windows
    if (e or {}).get("blank"):
        style["blank"] = True            # a farm building: no windows at all (tbx.py)
    if (e or {}).get("superstore"):
        style["superstore"] = True       # ...and its glass only round its entrance (tbx.py)
    if uk:
        # KnoxMap UK: a British shop front and its fascia (asset_creator/commercial_kit:
        # shopfronts.py, fascias.py; chosen by export_regional.uk_shopfronts), laid by
        # tbx.py in place of Erika's whether or not her tiles are installed.
        style["uk_storefront"] = uk_storefront_entries(uk)
        style["uk_fascia"] = (e or {}).get("fascia")
    return style


def front_of(overlay, osm_id) -> str | None:
    """The side a regional step chose for a building's front, over its street side
    (a superstore's faces its car park: export_regional.uk_shopfronts `front`)."""
    return (_entry(overlay, osm_id) or {}).get("front")


# The trade on a shop's fascia (asset_creator/commercial_kit/names.py: from its name,
# its tags or a 1993 market town's mix) as the OSM tags uses.py makes its rooms from,
# so the sign and the loot agree. Trades with no entry (pub, spiffos, fuel) keep theirs.
TRADE_TAGS = {
    "baby": {"shop": "clothes"}, "bakery": {"shop": "bakery"}, "bank": {"amenity": "bank"},
    "bookmaker": {"office": "bookmaker"}, "butcher": {"shop": "butcher"}, "cafe": {"amenity": "cafe"},
    "car_parts": {"shop": "car_parts"}, "car_repair": {"shop": "car_repair"}, "charity": {"shop": "clothes"},
    "chemist": {"shop": "chemist"}, "chinese": {"amenity": "fast_food", "cuisine": "chinese"},
    "clothes": {"shop": "clothes"}, "convenience": {"shop": "convenience"}, "electrical": {"shop": "electronics"},
    "estate_agent": {"office": "estate_agent"}, "fast_food": {"amenity": "fast_food", "cuisine": "burger"},
    "fish_chips": {"amenity": "fast_food", "cuisine": "fish_and_chips"}, "florist": {"shop": "florist"},
    "frozen_food": {"shop": "grocery"}, "general": {"shop": "general"}, "gift": {"shop": "gift"},
    "greengrocer": {"shop": "greengrocer"}, "hairdresser": {"shop": "hairdresser"},
    "hardware": {"shop": "hardware"}, "health_food": {"shop": "deli"},
    "indian": {"amenity": "restaurant", "cuisine": "indian"}, "italian": {"amenity": "restaurant", "cuisine": "italian"},
    "jewelry": {"shop": "jewelry"}, "kebab": {"amenity": "fast_food", "cuisine": "kebab"},
    "laundry": {"shop": "laundry"}, "music": {"shop": "music"}, "newsagent": {"shop": "newsagent"},
    "off_licence": {"shop": "alcohol"}, "office": {"office": "yes"},
    "pizza": {"amenity": "fast_food", "cuisine": "pizza"}, "post_office": {"amenity": "post_office"},
    "restaurant": {"amenity": "restaurant"}, "shoes": {"shop": "shoes"}, "supermarket": {"shop": "supermarket"},
    "thai": {"amenity": "restaurant", "cuisine": "thai"}, "travel_agency": {"office": "travel_agent"},
    "variety": {"shop": "variety_store"}, "video": {"shop": "video"},
}
# Uses from business rates (EPC) and food hygiene (FSA) records say little ("retail",
# "office"); the fascia's trade was read from the same records' names.
VAGUE_SOURCES = ("epc", "fsa")


HEALTH = {"doctors", "dentist", "clinic", "veterinary", "hospital", "pharmacy"}


def _family(tags: dict) -> str:
    """What sort of business a use is, for telling one business's records from
    another's: health, a stay (hotel, guest house), else trade (shops, offices,
    eateries, banks: the business rates' A1/A2/A3 and B1)."""
    if tags.get("healthcare") or tags.get("amenity") in HEALTH:
        return "health"
    if tags.get("tourism"):
        return "stay"
    return "trade"


def _vague(tags: dict) -> bool:
    """A shop, office or eatery use from those records (not a surgery's, pub's or hotel's)."""
    return tags.get("knox_source") in VAGUE_SOURCES and bool(
        tags.get("shop") or tags.get("office") or tags.get("amenity") in ("restaurant", "fast_food", "cafe"))


def uses_with(overlay, osm_id, inside: list[dict]) -> list[dict]:
    """A building's use tags, with a Spiffo's first where the regional step made it
    the town's (export_regional.uk_shopfronts `spiffos`: a town with no McDonald's),
    and its vague uses (business rates, food hygiene) as its fascia's trade
    (export_regional `trade`) - or dropped where its own tags (inside[0], the
    building's) give its use."""
    from .uses import use_of
    entry = _entry(overlay, osm_id) or {}
    inside = list(inside)
    trade = TRADE_TAGS.get(entry.get("trade"))
    # A business named in OSM - its building's own tags (a building society mapped
    # on its outline) or a point - and its business rates or food hygiene record
    # are one business, not two (shops.py's rule, which did not see the building's
    # own tags): as many records go as there are named uses.
    # Only one of the same family (a shop and "retail", a vet and "doctors"): a
    # doctors' record in a florist's building is another business.
    named = collections.Counter(_family(t) for t in inside
                                if t.get("knox_source") not in VAGUE_SOURCES and use_of(t))
    gone = set()
    for i, t in enumerate(inside):
        fam = _family(t)
        if t.get("knox_source") in VAGUE_SOURCES and named[fam] > 0:
            named[fam] -= 1
            gone.add(i)
    inside = [t for i, t in enumerate(inside) if i not in gone]
    if trade:
        inside = [dict(trade, knox_source="fascia") if _vague(t) else t for t in inside]
    if entry.get("spiffos"):
        return [{"amenity": "fast_food", "brand": "Spiffo's"}] + inside
    return inside


def fascia_level(fascia: dict | None, run_length: int) -> int:
    """The storey a run's sign hangs on: the ground floor's, or the version's own
    `level` (the game's Spiffo's neon, drawn to hang a storey up)."""
    fits = [v for v in (fascia or {}).get("versions", []) if v["length"] <= run_length]
    return max(fits, key=lambda v: v["length"]).get("level", 0) if fits else 0


def uk_storefront_entries(uk: dict) -> dict:
    """A UK front's BuildingEd entries: the wall entries for a run's first, middle and
    last squares (each with the door frame for a door in it, and the corner and post),
    and its door."""
    def wall(piece, category="exterior_walls"):
        t = {"West": uk[piece]["West"], "North": uk[piece]["North"],
             "WestDoor": uk["door_frame"]["West"], "NorthDoor": uk["door_frame"]["North"],
             "NorthWest": uk["corner"], "SouthEast": uk["post"],
             "WestWindow": uk[piece]["West"], "NorthWindow": uk[piece]["North"]}
        return {"category": category, "tiles": t}
    # the glass's inside face is the same pieces, as an interior wall entry (as Erika's sets are)
    out = {p: wall(p) for p in ("start", "pane", "end")}
    out.update({f"{p}_in": wall(p, "interior_walls") for p in ("start", "pane", "end")})
    out["door"] = {"category": "doors", "tiles": dict(uk["door"])}
    return out


def fascia_tiles(fascia: dict | None, run_length: int) -> list[tuple[str, str]] | None:
    """A sign's (W, N) sprites for each square of a shop front run, in run order (low x or
    y first): its longest version that fits, centred, the plain board either side; None
    where no version fits. (The storey it hangs on: fascia_level.)"""
    if not fascia:
        return None
    fits = [v for v in fascia.get("versions", []) if v["length"] <= run_length]
    if not fits:
        return None
    v = max(fits, key=lambda v: v["length"])
    first = (run_length - v["length"]) // 2
    # (a sign with no board of its own - the game's Spiffo's neon - leaves the rest bare)
    plain = (fascia["plain"]["W"], fascia["plain"]["N"]) if fascia.get("plain") else (None, None)
    out = [plain] * run_length
    for j in range(v["length"]):
        out[first + j] = (v["W"][j], v["N"][j])
    return out


# --- 1990s English homes' front doors and TV aerials (asset_creator's art) ---------------------
# Front doors: doors_uk_01, four sprites a door as vanilla's doors are
# (closed W, closed N, open W, open N), a home's outside doors on its
# ground floor (tbx.py). How often each, by the user's brief of a 1990s
# town: most homes refitted with white uPVC or a stained hardwood door with
# a fanlight, the rest the painted panelled doors of older houses and a
# cottage's ledged oak door. A lookup by the building's id, not a guess at
# its age (no data says which door a house has).
DOOR_SHEET = "doors_uk_01"
DOOR_STYLES = ("black_victorian", "red_victorian", "blue_edwardian", "green_victorian", "cream_victorian",
               "white_upvc", "hardwood_fanlight", "oak_cottage")          # the sheet's order
DOOR_SHARE = {"white_upvc": 30, "hardwood_fanlight": 14, "black_victorian": 12, "blue_edwardian": 10,
              "red_victorian": 8, "green_victorian": 8, "oak_cottage": 12, "cream_victorian": 6}
HOMES = (None, "house", "apartment")


# Doorcases, hoods and porches (listed_building_maker/makers/doorway_kit.py,
# sheet doorways_uk_01): each a west and a north piece, at these slots.
SURROUND_SHEET = "doorways_uk_01"
SURROUNDS = {"doorcase": 0, "hood": 2, "porch": 4, "porch_timber": 6}


def surround_of(overlay, osm_id) -> tuple[str, str] | None:
    """The doorcase, hood or porch a regional step chose for this building's
    front door (a listed building's from its listing), as its (west, north) sprites."""
    name = (_entry(overlay, osm_id) or {}).get("door_surround")
    if name in PORCHES3:                     # KnoxMap UK detail batch B: a wide porch, the narrow one else
        return porch3_tiles(name, _surround_pair((_entry(overlay, osm_id) or {}).get("porch_narrow")))
    return _surround_pair(name)


def _surround_pair(name) -> tuple[str, str] | None:
    if name in HOUSE_PORCHES:
        k = HOUSE_PORCHES[name]
        return f"{HOUSE_PORCH_SHEET}_{k:03d}", f"{HOUSE_PORCH_SHEET}_{k + 1:03d}"
    k = SURROUNDS.get(name)
    return None if k is None else (f"{SURROUND_SHEET}_{k:03d}", f"{SURROUND_SHEET}_{k + 1:03d}")


# The housing styles' porches and bays (asset_creator/housing_kit/parts.py; a
# style's `porch` and `bay`, export_regional house_parts): each a west-wall
# sprite and the north-wall one after it. A bay is one storey (`single`, with
# its roof) or two (`lower` under `upper`, which has the roof); tbx.py
# `_lay_bays` lays it in front of the street front's windows.
HOUSE_PORCH_SHEET = "doorways_uk_02"
HOUSE_PORCHES = {"canopy_bracket": 0, "porch_30s": 2, "canopy_flat": 4, "canopy_tiled": 6}
# (SR1 2026-11-17, SR3) porches and canopies drawn wider than their door's square (the 1930s brick
# porch's pier, the flat and tiled canopies): a bay keeps a square of wall from them and a front of
# wide windows a pier by their door (tbx._bay_clear; the review: a porch cut into a window)
BAY_CLEAR_PORCHES = ("porch_30s", "canopy_flat", "canopy_tiled")
BAY_CLEAR_TILES = {f"{HOUSE_PORCH_SHEET}_{HOUSE_PORCHES[n] + k:03d}" for n in BAY_CLEAR_PORCHES for k in (0, 1)}
BAY_SHEET = "bays_uk_01"
# A two-square bay ("wide_...") has four sprites: west first square, west
# second, north first, north second (the second a square on along the wall).
BAYS = {"vic": {"single": 0, "wide_single": 16},
        "edw": {"lower": 2, "upper": 4, "single": 6, "wide_lower": 20, "wide_upper": 24, "wide_single": 28},
        "iw": {"lower": 8, "upper": 10, "single": 12, "wide_lower": 32, "wide_upper": 36, "wide_single": 40},
        "e80": {"single": 14, "wide_single": 44}}
# (SR7 2026-11-17: "bay bricks must match the wall") the same pieces drawn in a house's ground wall
# (housing_kit/parts.py BAY_WALLS, a sheet each, the slots as BAYS'), by its entry's `bay_wall`
# (export_regional house_parts: the style's `bay_wall`, else its ground wall's set); any other
# wall keeps bays_uk_01 (the Edwardian red, the Victorian's Flemish red, the 1980s orange).
BAY_WALL_SHEETS = {f"walls_house_uk_02_{w}": f"bays_uk_02_{w}" for w in (
    "roughcast_white", "pebbledash_cream", "brick_orange_80s", "brick_buff_80s", "brick_red_50s",
    "brick_red_poly", "brick_red_80s_band")}

# KnoxMap UK detail batch B (2026-11-16; asset_creator/housing_kit/roof_porch.py): porches wider
# than the door's square (doorways_uk_03: a West and a North piece on the square before the door's
# along its wall, the door's own, the one after; tbx._lay_porch), bargeboards and finials on the
# gables the camera sees (trims_barge_uk_01; tbx._lay_barges), the Edwardian pent roof from a bay
# to the door (roofs_pent_uk_01; tbx._lay_pent) and conservatories (walls_conservatory_uk_01;
# gardens_uk.conservatories). Each from the building's regional entry (export_regional.house_parts:
# `door_surround`, `bargeboards`, `pent`, `conservatory`).
PORCH3_SHEET = "doorways_uk_03"
PORCHES3 = {"timber_gable": 0, "brick_gable": 1, "hood_curved": 2, "flat_60s": 3, "upvc": 4}
PORCH3_SPAN = {"hood_curved": (False, True, False)}       # the rest take all three squares
BARGE_SHEET = "trims_barge_uk_01"
BARGES = {"fret_white": (0, True), "scallop_white": (1, True), "plain_white": (2, False),
          "plain_black": (3, False)}                      # (variant, a turned finial at the apex)
PENT_SHEET = "roofs_pent_uk_01"
PENTS = {"tile": 0, "slate": 1}
PENT_PIECES = ("mid", "start", "end", "single", "start_post", "end_post")
CONSERVATORIES = ("upvc", "victorian")


def porch3_tiles(name, narrow=None) -> dict | None:
    """A wide porch's pieces {"W": (before, door, after), "N": (...), "else": the narrow
    surround (west, north) laid where it does not fit}; None for an unknown name."""
    k = PORCHES3.get(name)
    if k is None:
        return None
    span = PORCH3_SPAN.get(name, (True, True, True))
    t = lambda i: f"{PORCH3_SHEET}_{6 * k + i:03d}"                         # noqa: E731
    return {"W": tuple(t(i) if span[i] else None for i in range(3)),
            "N": tuple(t(3 + i) if span[i] else None for i in range(3)), "else": narrow}


def barge_kit(name) -> dict | None:
    if name not in BARGES:
        return None
    v, finial = BARGES[name]
    return {"sheet": BARGE_SHEET, "base": 80 * v, "finial": 320 if finial else None}


def pent_kit(covering) -> dict:
    """{"W": {piece: tile}, "N": {...}} of the pent roof in `covering` (tile, slate)."""
    c = PENTS.get(covering, 0)
    return {side: {p: f"{PENT_SHEET}_{12 * c + 6 * s + i:03d}" for i, p in enumerate(PENT_PIECES)}
            for s, side in enumerate("WN")}


def detail_b_style(e, style: dict) -> dict:
    """Batch B's parts from a building's regional entry into its style, for tbx.py and gardens_uk."""
    add = {}
    if (kit := barge_kit((e or {}).get("bargeboards"))):
        add["bargeboards"] = kit
    if (e or {}).get("pent"):
        add["pent"] = pent_kit(e["pent"] if isinstance(e["pent"], str) else "tile")
    if (e or {}).get("conservatory") in CONSERVATORIES:
        add["conservatory"] = e["conservatory"]
    return dict(style, **add) if add else style



# KnoxMap UK external details batch ED2 (2026-11-16; asset_creator/housing_kit/roof_details.py):
# crested ridge tiles and terracotta finials (roofs_crest_uk_01; tbx._ed2_lay_crest), chimney pot
# variety (fixtures_chimney_pots_uk_01; ed2_pots in build.py's chimney pass), eaves courses on
# brick fronts (trims_eaves_uk_01; tbx._ed2_lay_eaves) and gable panels apart from the upper floor
# (a wall kit's caps on the gables facing the street: ed2_gable_caps, tbx._ed2_gable_entry). Each
# from the building's regional entry (export_regional.house_parts: `ridge_crest`, `chimney_pots`,
# `eaves_course`, `gable_panel`).
ED2_CREST_SHEET = "roofs_crest_uk_01"
ED2_CREST_KINDS = ("red", "dark")
ED2_CREST_BLOCK, ED2_CREST_UP = 144, 72       # a kind's slots; its pieces' parts a level up at +72
ED2_CREST_UP_H = (2,)                         # the heights whose pieces have a part a level up (depth Three)
ED2_POT_SHEET = "fixtures_chimney_pots_uk_01"
ED2_POT_COLOURS = ("buff", "red", "grey")
ED2_EAVES_SHEET = "trims_eaves_uk_01"
ED2_EAVES_KINDS = ("dentil_red", "dentil_buff", "dentil_white", "corbel_red", "corbel_buff")
ED2_GABLE_KITS = {"tilehung_edw": "walls_house_uk_02_tilehung_clay_edw",
                  "tilehung_30s": "walls_house_uk_02_tilehung_clay_30s",
                  "tilehung_concrete": "walls_house_uk_02_tilehung_concrete_70s",
                  "mocktudor": "walls_house_uk_02_mocktudor",
                  "boards_stained": "walls_house_uk_02_boards_stained_70s"}


def ed2_crest_kit(kind) -> dict | None:
    if kind not in ED2_CREST_KINDS:
        return None
    return {"sheet": ED2_CREST_SHEET, "base": ED2_CREST_BLOCK * ED2_CREST_KINDS.index(kind),
            "up": ED2_CREST_UP, "up_h": ED2_CREST_UP_H}


def ed2_eaves_kit(kind) -> dict | None:
    """{"W": [run, end, run under a window, end under one], "N": [...]} for an eaves course."""
    if kind not in ED2_EAVES_KINDS:
        return None
    e = ED2_EAVES_KINDS.index(kind)
    return {side: [f"{ED2_EAVES_SHEET}_{8 * e + 2 * p + s:03d}" for p in range(4)] for s, side in enumerate("WN")}


def ed2_gable_caps(style: dict, kind) -> dict | None:
    """The style's cap tiles moved onto a gable panel's wall kit (its caps at 48, 66, 74 and its
    storey-high gap pieces), or None."""
    kit = ED2_GABLE_KITS.get(kind)
    caps = (((style or {}).get("roof") or {}).get("caps") or {}).get("tiles")
    if not kit or not caps:
        return None
    caps = dict(caps)
    _recap(caps, {"caps": f"{kit}_048", "caps_shallow": f"{kit}_066", "caps_30": f"{kit}_074"},
           ((style.get("exterior") or {}).get("tiles") or {}))
    return caps


def ed2_pot_kit(spec) -> dict | None:
    """An entry's `chimney_pots` {"colour": "red", "n": [lo, hi], "cowl": share} for Build."""
    if not isinstance(spec, dict) or spec.get("colour") not in ED2_POT_COLOURS:
        return None
    lo, hi = (list(spec.get("n") or [2, 2]) + [2])[:2]
    lo, hi = max(1, min(4, int(lo))), max(1, min(4, int(hi)))
    return {"colour": ED2_POT_COLOURS.index(spec["colour"]), "n": (min(lo, hi), max(lo, hi)),
            "cowl": float(spec.get("cowl") or 0.0)}


def ed2_pots(rows: list, style, roof, x0: int, y0: int, seed) -> list:
    """Chimney stacks' rows (chimney_tiles) with the house's own pots (`chimney_pots`) in place of
    vanilla's pair: its colour; per stack 1-4 pots - the most where the stack is a big one (on a
    party wall or a gable end, its style's `stacks`), else drawn between the kit's least and most
    - in a row along the ridge under it, some with cowls, each by a hash of the stack's square."""
    kit = (style or {}).get("chimney_pots")
    if not kit or not rows:
        return rows
    import zlib
    big = (style or {}).get("stacks") in ("party_walls", "gable_ends")
    pieces = [p for ps in ((roof or {}).get("pieces") or {}).values() for p in ps]
    lo, hi = kit["n"]
    out = []
    for x, y, z, layer, tile in rows:
        if layer == "Furniture2" and tile in CHIMNEY_POTS:
            u = zlib.crc32(f"{seed}:{x}:{y}".encode())
            n = hi if big else lo + u % (hi - lo + 1)
            along_y = any(k.endswith("NS") and rx <= x - x0 < rx + rw and ry <= y - y0 < ry + rh
                          for k, _d, _c, (rx, ry, rw, rh) in pieces)
            cowl = (u >> 8) % 1000 < 1000 * kit["cowl"]
            tile = f"{ED2_POT_SHEET}_{16 * kit['colour'] + 8 * cowl + 2 * (n - 1) + (1 if along_y and n > 1 else 0):03d}"
        out.append((x, y, z, layer, tile))
    return out


def ed2_style(e, style: dict) -> dict:
    """Batch ED2's parts from a building's regional entry into its style, for tbx.py and build.py."""
    e = e or {}
    add = {}
    if (kit := ed2_crest_kit(e.get("ridge_crest"))):
        add["ridge_crest"] = kit
    if (kit := ed2_pot_kit(e.get("chimney_pots"))):
        add["chimney_pots"] = kit
    if (kit := ed2_eaves_kit(e.get("eaves_course"))):
        add["eaves_course"] = kit
    if e.get("gable_panel") and (caps := ed2_gable_caps(style, e["gable_panel"])):
        add["gable_caps"] = caps
    return dict(style, **add) if add else style


def upper_accents(entry: dict, cells: set, ridges: list | None = None) -> list[dict]:
    """A house's upper floors in a wall of their own (export_regional
    `upper_wall`), as tbx.py accents from the first floor up: over every cell,
    or with `ridges` [(cells, "WE" | "NS")] (a style's `upper_sides` "long")
    only the walls along each ridge, its gable ends left in the ground floor's
    brick, and a brick pier at each end of those walls (the end square of each
    row along the ridge) - the 1960s-70s estate house's panel between brick
    ends (user, 2026-10-19). Every cell when no ridge leaves any (QA: a house
    of flat or one-square parts lost its panel)."""
    out = []
    for part, ridge in ridges or []:
        along = 0 if ridge == "WE" else 1
        ends = {}
        for c in part:
            k = c[1 - along]
            lo, hi = ends.get(k, (c[along], c[along]))
            ends[k] = (min(lo, c[along]), max(hi, c[along]))
        inner = {c for c in part if c[along] not in ends[c[1 - along]]}
        if inner:
            out.append({"cells": inner, "entry": entry, "from_level": 1, "faces": "NS" if ridge == "WE" else "WE"})
    return out or [{"cells": set(cells), "entry": entry, "from_level": 1}]


# A bay's house window stays (to open, smash and climb through: QA, 2026-10-19),
# drawn with an invisible window (housing_kit `bay_hidden`) so the bay shows.
BAY_WINDOW = {"category": "windows", "tiles": {"West": "fixtures_windows_uk_02_012",
                                                "North": "fixtures_windows_uk_02_013"}}


# Integrated garages (to-do K09.24; asset_creator/housing_kit/garages.py, sheet
# garage_doors_uk_01): a block of 16 a wall kit, in vanilla's walls_garage_01
# layout - a west wall's right, middle, left pieces (0-2), a north wall's
# left, middle, right (3-5), the same open at +8. Laid as furniture on the
# Walls layer, three squares in place of the garage's street wall
# (buildtiles.py), as vanilla's BuildingEd furniture "Walls - Garage" is.
GARAGE_SHEET = "garage_doors_uk_01"
GARAGE_KITS = {"brick_buff_70s": 0, "brick_brown_70s": 1, "brick_orange_80s": 2, "brick_red_50s": 3,
               "brick_buff_80s": 4, "brick_red_80s_band": 5}
GARAGE_ACROSS = (3, 4)           # a garage wing this many squares along the street (2.5-4 m)
GARAGE_DEEP = (4, 8)             # and this deep
INTEGRAL = (3, 5)                # a garage built into a detached house: 3 squares wide, 5 deep
INTEGRAL_FRONT, INTEGRAL_DEPTH = 8, 7   # in a house at least this wide along the street and deep


# Industrial units' roller shutters (asset_creator/commercial_kit/industrial.py, sheet
# commercial_doors_uk_01) and the farm buildings' doors (farm.py, commercial_doors_uk_02):
# kit: (sheet, its block of 16 slots in vanilla's garage door layout).
LOADING_KITS = {"unit_juniper": ("commercial_doors_uk_01", 0), "unit_grey": ("commercial_doors_uk_01", 1),
                "barn_black": ("commercial_doors_uk_02", 0), "shed_yorkshire": ("commercial_doors_uk_02", 1),
                "superstore_brick": ("commercial_doors_uk_01", 2), "superstore_buff": ("commercial_doors_uk_01", 3),
                "garage_brick": ("commercial_doors_uk_01", 4), "exchange_buff": ("commercial_doors_uk_01", 5)}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def loading_role(kit: str) -> str | None:
    """A unit's shutter as a furniture role, as garage_role makes a garage door's."""
    from . import catalog as C
    if kit not in LOADING_KITS:
        return None
    sheet, k = LOADING_KITS[kit]
    role = f"uk_loading_{kit}"
    if role not in C.FURNITURE:
        t = lambda i: f"{sheet}_{16 * k + i:03d}"                   # noqa: E731
        C.FURNITURE[role] = {"W": {"0,0": t(2), "0,1": t(1), "0,2": t(0)},
                             "N": {"0,0": t(3), "1,0": t(4), "2,0": t(5)}}
        C.FURNITURE_LAYERS[role] = "Walls"
    return role


def loading_for(overlay, osm_id, mask, street: str | None) -> dict | None:
    """An industrial unit's roller shutter (export_regional.uk_units `loading`): three
    squares in the middle of the longest straight stretch of its street wall, laid as a
    garage door is (lay_garage), in garage_for's record shape (`rect`: the squares inside)."""
    g = (_entry(overlay, osm_id) or {}).get("loading")
    if not g or mask is None:
        return None
    # its street side first, else the faces the camera sees (S, E), else the others: the
    # first with a straight stretch long enough (many units face a yard, not a road);
    # a superstore's lorry dock (`back`) its back first, its front (the car park) never
    order = [street] + [s for s in ("S", "E", "N", "W") if s != street]
    if g.get("back") and street in OPPOSITE:
        order = [OPPOSITE[street]] + [s for s in ("S", "E", "N", "W") if s not in (street, OPPOSITE[street])]
    if g.get("seen"):
        # a repair garage's door and signs where the camera sees them (S, E: a north or west
        # wall's outside is never seen), its street side first if that is one of them
        order = [s for s in [street] if s in ("S", "E")]
        order += [s for s in ("S", "E", "N", "W") if s not in order]
    for side in order:
        got = _loading_on(g, mask, side) if side in ("N", "S", "E", "W") else None
        if got:
            if g.get("signs"):
                got["signs"] = g["signs"]
            return got
    return None


def _loading_on(g, mask, street: str) -> dict | None:
    role = loading_role(g.get("kit"))
    if role is None:
        return None
    m = [list(map(bool, row)) for row in mask]
    h, w = len(m), len(m[0]) if m else 0

    def inside(x, y):
        return 0 <= x < w and 0 <= y < h and m[y][x]
    # every straight stretch of outside wall facing that side, anywhere along the
    # footprint (an L-shaped unit's outermost row was a stub), the longest kept
    best = []
    if street in ("N", "S"):
        step = 1 if street == "S" else -1
        for y in range(h):
            cur = []
            for x in range(w + 1):
                if x < w and inside(x, y) and not inside(x, y + step):
                    cur.append((x, y + 1 if street == "S" else y, "N"))
                    continue
                if len(cur) > len(best):
                    best = cur
                cur = []
    else:
        step = 1 if street == "E" else -1
        for x in range(w):
            cur = []
            for y in range(h + 1):
                if y < h and inside(x, y) and not inside(x + step, y):
                    cur.append((x + 1 if street == "E" else x, y, "W"))
                    continue
                if len(cur) > len(best):
                    best = cur
                cur = []
    if len(best) < 5:
        return None
    k = (len(best) - 3) // 2
    if g.get("signs"):
        # room for the signs after the door (the MOT board's 3, the exchange's 5) where the
        # stretch allows: the door nearer its start
        after = max((len(s["tiles"]["N"]) for s in g["signs"] if s.get("where") == "after"), default=0)
        k = min(k, max(0, len(best) - 3 - after))
    door = best[k:k + 3]
    if street in ("N", "S"):
        y = door[0][1] - (1 if street == "S" else 0)
        rect = (door[0][0], y, door[-1][0], y)
    else:
        x = door[0][0] - (1 if street == "E" else 0)
        rect = (x, door[0][1], x, door[-1][1])
    return {"rect": rect, "door": door, "anchor": door[0], "role": role, "run": best, "at": k}


def _lay_signs(st, garage: dict) -> None:
    """A garage's wall signs (`signs`: tiles W and N in run order, `where` after or before
    the door) on the squares of its door's wall run beside it, where they hold no door;
    the windows under them taken out. Kept on the record as `sign_at` [x, y, dir, tile]
    for tbx.py (its user tiles, the ground floor's)."""
    run, k = garage.get("run") or [], garage.get("at", 0)
    doors = {tuple(dd) for dd in st.doors} | {tuple(e) for e in garage["door"]}
    out = []
    for sign in garage.get("signs") or ():
        n = len(sign["tiles"]["N"])
        squares = run[k + 3:k + 3 + n] if sign.get("where") == "after" else run[max(0, k - n):k]
        if len(squares) < n or any(tuple(e) in doors for e in squares):
            continue
        for j, (x, y, d) in enumerate(squares):
            out.append([x, y, d, sign["tiles"][d][j]])
    taken = {(x, y, d) for x, y, d, _t in out}
    st.windows = [ww for ww in st.windows if tuple(ww) not in taken]
    garage["sign_at"] = out


def garage_role(kit: str) -> str | None:
    """The furniture role of a kit's garage door, put in the catalogue the
    first time it is asked for (in every worker process: tbx.py writes its
    tiles from catalog.FURNITURE)."""
    from . import catalog as C
    if kit and "+" in kit:                          # KnoxMap UK ED5: a kit with an ED5 door
        return ed5_garage_role(kit)
    k = GARAGE_KITS.get(kit)
    if k is None:
        return None
    role = f"uk_garage_{kit}"
    if role not in C.FURNITURE:
        t = lambda i: f"{GARAGE_SHEET}_{16 * k + i:03d}"            # noqa: E731
        C.FURNITURE[role] = {"W": {"0,0": t(2), "0,1": t(1), "0,2": t(0)},
                             "N": {"0,0": t(3), "1,0": t(4), "2,0": t(5)}}
        C.FURNITURE_LAYERS[role] = "Walls"
    return role


def garage_for(overlay, osm_id, roof: dict | None, mask, street: str | None) -> dict | None:
    """Where a house's garage is, in its own tiles: {"rect": (x0, y0, x1, y1)
    inclusive, "door": [(x, y, dir) x 3], "anchor": (x, y, dir), "role"}.

    A garage wing: a part of the roof plan one storey high, flat or a
    lean-to, GARAGE_ACROSS squares along the street and GARAGE_DEEP deep, on
    the street side of a house of two storeys or more - the flat-roofed wing
    beside the front door that the LiDAR and the outline show (the user's
    1970s references, 2026-10-19). Else, where the style builds them in and
    the house is detached (export_regional `garage`), an integral garage at a
    front corner of a house wide and deep enough. None where neither fits."""
    g = (_entry(overlay, osm_id) or {}).get("garage")
    if not g or street not in ("N", "S", "E", "W") or mask is None:
        return None
    role = garage_role(ed5_garage_kit(g))          # (KnoxMap UK ED5: with its door, where it has one)
    if role is None:
        return None
    m = [list(map(bool, row)) for row in mask]
    h, w = len(m), len(m[0]) if m else 0

    def inside(x, y):
        return 0 <= x < w and 0 <= y < h and m[y][x]

    def front_of(x0, y0, x1, y1):
        """The rect's street wall as edges (x, y, dir), if every square beyond it is outside."""
        if street == "S":
            edges = [(x, y1 + 1, "N") for x in range(x0, x1 + 1)]
            out = all(not inside(x, y1 + 1) for x in range(x0, x1 + 1))
        elif street == "N":
            edges = [(x, y0, "N") for x in range(x0, x1 + 1)]
            out = all(not inside(x, y0 - 1) for x in range(x0, x1 + 1))
        elif street == "E":
            edges = [(x1 + 1, y, "W") for y in range(y0, y1 + 1)]
            out = all(not inside(x1 + 1, y) for y in range(y0, y1 + 1))
        else:
            edges = [(x0, y, "W") for y in range(y0, y1 + 1)]
            out = all(not inside(x0 - 1, y) for y in range(y0, y1 + 1))
        return edges if out else None

    def full(x0, y0, x1, y1):
        return all(inside(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1))

    along_x = street in ("N", "S")
    found = None
    parts = (roof or {}).get("parts") or []
    if parts and max(p[5] for p in parts) >= 2:
        for x0, y0, x1, y1, form, storeys, n in parts:
            if storeys != 1 or not (form == "flat" or form.startswith("Slope")):
                continue
            across, deep = (x1 - x0 + 1, y1 - y0 + 1) if along_x else (y1 - y0 + 1, x1 - x0 + 1)
            if not (GARAGE_ACROSS[0] <= across <= GARAGE_ACROSS[1] and GARAGE_DEEP[0] <= deep <= GARAGE_DEEP[1]):
                continue
            if n < 0.85 * across * deep or not full(x0, y0, x1, y1):
                continue
            if front_of(x0, y0, x1, y1):
                found = (x0, y0, x1, y1)
                break
    if found is None and g.get("integral"):
        ys = [y for y in range(h) if any(m[y])]
        xs = [x for x in range(w) if any(m[y][x] for y in range(h))]
        if ys and xs:
            bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
            front, depth = (bx1 - bx0 + 1, by1 - by0 + 1) if along_x else (by1 - by0 + 1, bx1 - bx0 + 1)
            if front >= INTEGRAL_FRONT and depth >= INTEGRAL_DEPTH:
                a, d = INTEGRAL
                # the two front corners, the east or south end first (the side the camera sees)
                if street == "S":
                    tries = [(bx1 - a + 1, by1 - d + 1, bx1, by1), (bx0, by1 - d + 1, bx0 + a - 1, by1)]
                elif street == "N":
                    tries = [(bx1 - a + 1, by0, bx1, by0 + d - 1), (bx0, by0, bx0 + a - 1, by0 + d - 1)]
                elif street == "E":
                    tries = [(bx1 - d + 1, by1 - a + 1, bx1, by1), (bx1 - d + 1, by0, bx1, by0 + a - 1)]
                else:
                    tries = [(bx0, by1 - a + 1, bx0 + d - 1, by1), (bx0, by0, bx0 + d - 1, by0 + a - 1)]
                for r in tries:
                    if full(*r) and front_of(*r):
                        found = r
                        break
    if found is None:
        return None
    edges = front_of(*found)
    k = (len(edges) - 3) // 2                       # the door's three squares, centred on the front
    door = edges[k:k + 3]
    if len(door) < 3:
        return None
    return {"rect": found, "door": door, "anchor": door[0], "role": role}


def _loading_in_one_room(st, garage: dict) -> bool:
    """A unit's shutter is three squares of one room's wall (validate_tbx: a door object
    may not reach into another room): slid along its wall, in place, to the nearest
    three squares inside one room; False where there are none."""
    grid = st.grid
    h, w = len(grid), len(grid[0]) if grid else 0

    def room(x, y):
        return grid[y][x] if 0 <= x < w and 0 <= y < h else 0
    x0, y0, d = garage["door"][0]
    # the square inside the wall for an edge (x, y, d): the edge's own square, or the one
    # before it where the building lies on that side
    def inner(x, y):
        if d == "N":
            return (x, y) if room(x, y) else (x, y - 1)
        return (x, y) if room(x, y) else (x - 1, y)
    along = [(x0 + k, y0) if d == "N" else (x0, y0 + k) for k in range(-w - h, w + h)]
    starts = sorted(range(len(along) - 2), key=lambda i: abs(i - (w + h)))
    for i in starts:
        sq = [inner(*along[i + j]) for j in range(3)]
        rooms = {room(*s) for s in sq}
        outside = [along[i + j] for j in range(3)]
        # the same wall: each edge has the building on exactly one side
        def wall(e):
            ex, ey = e
            a, b = (room(ex, ey), room(ex, ey - 1)) if d == "N" else (room(ex, ey), room(ex - 1, ey))
            return bool(a) != bool(b)
        if len(rooms) == 1 and 0 not in rooms and all(wall(e) for e in outside):
            garage["door"] = [(ex, ey, d) for ex, ey in outside]
            garage["anchor"] = garage["door"][0]
            if garage.get("run"):
                run = [tuple(e) for e in garage["run"]]
                if garage["door"][0] in run:
                    garage["at"] = run.index(garage["door"][0])
                else:
                    garage.pop("signs", None)           # slid off its stretch: no room known for them
            garage["rect"] = (min(s[0] for s in sq), min(s[1] for s in sq), max(s[0] for s in sq), max(s[1] for s in sq))
            return True
    return False


def lay_garage(building, garage: dict) -> None:
    """The garage door on the garage's street wall (garage_for): no door or
    window left on its three edges, nothing furnished across it inside, its
    pieces as one furniture object on the Walls layer."""
    from .layout import _cells_for
    st = building.storeys[0]
    if garage["role"].startswith("uk_loading_") and not _loading_in_one_room(st, garage):
        return                           # no stretch of the wall in one room: no shutter
    door = {tuple(e) for e in garage["door"]}
    st.doors = [dd for dd in st.doors if tuple(dd) not in door]
    st.windows = [ww for ww in st.windows if tuple(ww) not in door]
    if garage.get("signs"):
        _lay_signs(st, garage)
    # the squares just inside the door, kept clear for the car
    x0, y0, x1, y1 = garage["rect"]
    clear = set()
    for x, y, d in door:
        clear |= ({(x, y), (x, y - 1)} if d == "N" else {(x, y), (x - 1, y)})
    clear = {(x, y) for x, y in clear if x0 <= x <= x1 and y0 <= y <= y1}
    keep = []
    for role, fx, fy, orient in st.furniture:
        try:
            cells = set(_cells_for(role, fx, fy, orient))
        except Exception:  # noqa: BLE001
            cells = {(fx, fy)}
        if not (cells & clear):
            keep.append((role, fx, fy, orient))
    ax, ay, ad = garage["anchor"]
    keep.append((garage["role"], ax, ay, ad))
    st.furniture = keep


def bay_tiles(name, wall=None) -> dict | None:
    """A bay's pieces as {part: (west sprite, north sprite)}; a wide part's
    as {part: ((west first, west second), (north first, north second))};
    in the sheet of `wall` (a wall set, BAY_WALL_SHEETS) where it has one."""
    b = BAYS.get(name)
    if b is None:
        return None
    sheet = BAY_WALL_SHEETS.get(wall, BAY_SHEET)
    t = lambda k: f"{sheet}_{k:03d}"                                       # noqa: E731
    tiles = {part: ((t(k), t(k + 1)), (t(k + 2), t(k + 3))) if part.startswith("wide_") else (t(k), t(k + 1))
             for part, k in b.items()}
    tiles["window"] = BAY_WINDOW
    return tiles


def door_of(overlay, osm_id) -> str | None:
    """The door a regional step chose for this building (a listed building's
    from its listing: listed_building_maker), else None."""
    door = (_entry(overlay, osm_id) or {}).get("door")
    return door if door in DOOR_STYLES else None


def front_door(seed, door: str | None = None) -> dict:
    """A tile entry (category doors) for a home's front door: `door` where one
    is chosen, else by seed."""
    import random
    names = sorted(DOOR_SHARE)
    style = door or random.Random(f"door:{seed}").choices(names, weights=[DOOR_SHARE[n] for n in names])[0]
    base = 4 * DOOR_STYLES.index(style)
    return {"category": "doors", "tiles": {k: f"{DOOR_SHEET}_{base + i:03d}" for i, k in
                                           enumerate(("West", "North", "WestOpen", "NorthOpen"))}}


def with_front_door(style: dict, special, seed, door: str | None = None, surround=None) -> dict:
    if special not in HOMES:
        return style
    style = dict(style)                  # never the shared catalogue style itself
    style["front_door"] = front_door(seed, door)
    if surround:
        style["door_surround"] = surround
    return style


# TV aerials: street_furniture_uk_02_0-3 (pointing S, E, N, W), on the first
# stack of most homes, a level over it (the mast reaches down to the stack's
# top). Every aerial in a town points at its transmitter: Hannington, north
# Hampshire's (51.307 N, 1.198 W), north-west of Odiham and Alton.
AERIAL_SHEET = "street_furniture_uk_02_"
AERIAL_SHARE = 0.85
TRANSMITTER = (51.307, -1.198)


def aerial_facing(proj) -> str:
    """The way to the transmitter on this map (its turn and mirroring in proj)."""
    cx, cy = proj.width / 2, proj.height / 2
    tx, ty = proj.to_px(*TRANSMITTER)
    dx, dy = tx - cx, ty - cy
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "S" if dy > 0 else "N"


def aerial_tiles(stacks: list, special, seed, facing: str) -> list:
    """An aerial over the first of a home's stacks (chimney_tiles' rows), or none."""
    import random
    rows = [r for r in stacks if r[3] == "Furniture"]
    if special not in HOMES or not rows or random.Random(f"aerial:{seed}").random() >= AERIAL_SHARE:
        return []
    x, y, z, _layer, _tile = rows[0]
    return [(x, y, z + 1, "Furniture", AERIAL_SHEET + str("SENW".index(facing)))]


# KnoxMap UK ED34 (2026-11-16; asset_creator/housing_kit/ed34_details.py): quoins and wall plaques
# (sheet wall_details_uk_01; tbx._ed34_paint) and the front door's doorstep - steps, a tiled path,
# a boot scraper, carriage lamps, milk bottles (doorsteps_uk_01, floors_path_uk_01; laid by Build's
# doorsteps_uk.place). From a building's regional entry: `quoins`, `plaque`, `doorstep`
# (export_regional.house_parts from the palette style; the listed step's from the listing).
ED34_WALL_SHEET = "wall_details_uk_01"
ED34_QUOINS = ("brick", "stone", "white")
ED34_PLAQUES = {"datestone": "top", "datestone_vic": "top", "firemark": "top", "blue": "top", "name": "door"}
ED34_PLAQUE_BASE = 16


def ed34_style(e, style: dict, kind: str | None = None) -> dict:
    """The entry's quoins, plaque and doorstep into its style (`ed34_quoins` {"W": (start, end),
    "N": ...}, `ed34_plaque` {"place", "W": (centred, first half, second half), "N": ...},
    `ed34_doorstep` "steps:stone2;path:rb;scraper;milk;lamps" for Build's row)."""
    add = {}
    e = e or {}
    if kind not in HOMES and not e.get("listed"):
        # (KnoxMap UK fixes 2026-11-16) a house style's quoins and plaque on its homes only, as the
        # doorsteps (doorsteps_uk.HOME_KINDS): not on a shop or an office built in it - a listed
        # building's own (from its listing) stay
        e = {k: v for k, v in e.items() if k not in ("quoins", "plaque")}
    if e.get("quoins") in ED34_QUOINS:
        k = ED34_QUOINS.index(e["quoins"])
        t = lambda i: f"{ED34_WALL_SHEET}_{4 * k + i:03d}"                                    # noqa: E731
        add["ed34_quoins"] = {"W": (t(0), t(1)), "N": (t(2), t(3))}
    if e.get("plaque") in ED34_PLAQUES:
        k = list(ED34_PLAQUES).index(e["plaque"])
        t = lambda i: f"{ED34_WALL_SHEET}_{ED34_PLAQUE_BASE + 6 * k + i:03d}"                  # noqa: E731
        add["ed34_plaque"] = {"kind": e["plaque"], "place": ED34_PLAQUES[e["plaque"]],
                              "W": (t(0), t(1), t(2)), "N": (t(3), t(4), t(5))}
    d = e.get("doorstep")
    if isinstance(d, dict) and d:
        add["ed34_doorstep"] = ";".join(k if v is True else f"{k}:{v}" for k, v in sorted(d.items()) if v)
    return dict(style, **add) if add else style


# KnoxMap UK ED5 (2026-11-16; asset_creator/housing_kit/ed5_details.py): the later additions -
# burglar alarm boxes, meter boxes, satellite dishes (a wall or a chimney), hanging baskets and
# window boxes (sheet wall_details_uk_02; tbx._ed5_paint, the chimney dish build.py's chimney
# pass), and more garage doors (garage_doors_uk_02: 1970s coloured up-and-over, timber side-hung
# on the older garages). From a building's regional entry: `alarm`, `meters`, `satellite`,
# `basket`, `window_boxes`, `ed5_front` and the garage's `door` (export_regional.house_parts).
ED5_SHEET = "wall_details_uk_02"
ED5_ALARMS = ("yellow", "red", "blue", "white", "bell")
ED5_METERS = ("elec", "gas", "pair", "gas_low")
ED5_BOXES = ("geranium", "mixed")
ED5_BOX_SHAPES = (9, 13, 14)                 # window_dress.SHAPES: the window shapes with a box
ED5_BASKETS = ("red", "pastel")
ED5_DISHES = ("sky", "squarial")
ED5_FACINGS = "SENW"
ED5_METER_BASE, ED5_BOX_BASE, ED5_BASKET_BASE, ED5_DISH_BASE, ED5_CHIMNEY_BASE = 32, 40, 52, 56, 60
ED5_ASTRA_AZIMUTH = 145.0                    # Astra 1 (28.2 E) from north Hampshire, degrees from north
ED5_GARAGE_SHEET = "garage_doors_uk_02"
# (kit, door): its block of 16 in garage_doors_uk_02 (ed5_details.GARAGE_DOORS' order)
ED5_GARAGE_DOORS = {("brick_buff_70s", "updown_brown"): 0, ("brick_buff_70s", "updown_cathedral_blue"): 1,
                    ("brick_buff_70s", "updown_chevron"): 2, ("brick_brown_70s", "updown_georgian_green"): 3,
                    ("brick_brown_70s", "updown_cathedral_blue"): 4, ("brick_red_50s", "sidehung_green"): 5,
                    ("brick_red_50s", "sidehung_stained"): 6, ("brick_red_50s", "sidehung_cream"): 7}
# The lock-ups' doors: faded galvanised steel and faded paint
ED5_GARAGE_DOORS.update({("brick_red_50s", "updown_galv"): 8, ("brick_red_50s", "updown_faded_green"): 9,
                         ("brick_buff_70s", "updown_galv"): 10, ("concrete_panel_garage", "updown_galv"): 11,
                         ("concrete_panel_garage", "updown_faded_green"): 12,
                         ("concrete_panel_garage", "updown_faded_blue"): 13})


def _ed5_kind(spec):
    return spec.get("kind") if isinstance(spec, dict) else spec


# SR5 roof overhang (2026-11-17): a timber-frame or thatched house's eaves and verges carried a
# little past its walls (asset_creator/housing_kit/overhangs.py, sheet trims_overhang_uk_01;
# tbx._lay_overhangs), from its `eaves_overhang` (export_regional.house_parts, from the palette
# style's field; a listed style's from design.style_spec): "tile" (a plain-tile roof; with a
# gutter, the gutter hung at the overhang's lip, drawn with it: "tile_gutter") or "thatch" (the
# thatch's own eave pieces laid without their thick eaves band: the overhang's lip is the eave).
OVERHANG_SHEETS = ("trims_overhang_uk_01", "trims_overhang_uk_02", "trims_overhang_uk_03")   # overhangs.SHEETS
OVERHANG_KINDS = ("tile", "tile_gutter", "thatch")       # overhangs.COVERINGS, OVERHANG_BLOCK slots each
OVERHANG_BLOCK = 192
OVERHANG_CLEAN = {"SlopeS1": 82, "SlopeE1": 83, "Slope30S1": 84, "Slope30E1": 85}
# The far gables' verges (overhangs.FAR_KINDS, in its order, from slot 88: four slots a kind - a West
# wall's gable, its part a level up, a North wall's, its part a level up): (row, i, tail, pitch).
OVERHANG_FAR = 88
OVERHANG_FAR_KINDS = (tuple(("rise", i, "t", 45) for i in (1, 2)) + tuple(("rise", i, "n", 45) for i in (1, 2, 3))
                      + (("rise", 3, "f", 45),) + tuple(("peak", i, "", 45) for i in (1, 2, 3))
                      + (("gap", 3, "f", 45), ("gap", 3, "n", 45), ("corner", 0, "", 45))
                      + tuple(("rise", i, "t", 30) for i in range(1, 7)) + tuple(("peak", i, "", 30) for i in range(1, 7))
                      + (("corner", 0, "", 30),))
OVERHANG_FAR_HIGH = frozenset({1, 3, 4, 5, 8, 9, 10, 15, 16, 17, 22, 23})      # (overhangs.far_high())


def overhang_kit(kind, gutter=None) -> dict | None:
    """The overhang's slots for an entry's `eaves_overhang` (and its `gutter`), or None."""
    if kind == "tile" and gutter and gutter != "none":
        kind = "tile_gutter"
    if kind not in OVERHANG_KINDS:
        return None
    # (2026-11-17, found in game) a sheet a covering (overhangs.SHEETS), each from slot 0: the one
    # 576-tile sheet was past the game's limits and stopped the tile pack loading there
    b = 0
    return {"sheet": OVERHANG_SHEETS[OVERHANG_KINDS.index(kind)], "kind": kind, "eaves45": b, "eaves30": b + 8, "verge": b + 16,
            "far": b + OVERHANG_FAR, "far_kinds": {k: i for i, k in enumerate(OVERHANG_FAR_KINDS)},
            "far_high": OVERHANG_FAR_HIGH}


def overhang_style(e, style: dict) -> dict:
    """The entry's overhang into its style for tbx.py: `eaves_overhang` (overhang_kit), and under
    thatch the eave pieces with no eaves band in the roof's slopes."""
    kit = overhang_kit((e or {}).get("eaves_overhang"), (e or {}).get("gutter"))
    if kit is None:
        return style
    style = dict(style, eaves_overhang=kit)
    if kit["kind"] == "thatch" and style.get("roof"):
        slopes = dict((style["roof"].get("slopes") or {}))
        tiles = dict(slopes.get("tiles") or {})
        for enum, slot in OVERHANG_CLEAN.items():
            if re.match(r"^roofs_(?:30_)?uk_01_thatch_\d+$", tiles.get(enum, "")):
                tiles[enum] = f"{kit['sheet']}_{kit['eaves45'] + slot:03d}"
        style["roof"] = dict(style["roof"], slopes=dict(slopes, tiles=tiles))
    return style


def ed5_style(e, style: dict) -> dict:
    """The entry's ED5 parts into its style for tbx.py and build.py: `ed5_alarm` {"W": (centred,
    first half, second half), "N": ...}, `ed5_meters` {"W", "N", "place": "door" | "side"},
    `ed5_basket` {"W", "N"}, `ed5_boxes` {"W": {shape: tile}, "N": ..., "upper"}, `ed5_dish`
    {"place": "wall" | "chimney", "W", "N", "chimney": (S, E, N, W)}, and `ed5_front` (the house
    stands back from the pavement: a basket, a window box or a meter box on its street front)."""
    e = e or {}
    t = lambda i: f"{ED5_SHEET}_{i:03d}"                                              # noqa: E731
    add = {}
    if (k := _ed5_kind(e.get("alarm"))) in ED5_ALARMS:
        a = ED5_ALARMS.index(k)
        add["ed5_alarm"] = {"kind": k, "W": tuple(t(6 * a + i) for i in range(3)),
                            "N": tuple(t(6 * a + 3 + i) for i in range(3))}
    m = e.get("meters")
    if (k := _ed5_kind(m)) in ED5_METERS:
        i = ED5_METER_BASE + 2 * ED5_METERS.index(k)
        add["ed5_meters"] = {"kind": k, "W": t(i), "N": t(i + 1),
                             "place": (m.get("place") if isinstance(m, dict) else None) or "door"}
    if (k := _ed5_kind(e.get("basket"))) in ED5_BASKETS:
        i = ED5_BASKET_BASE + 2 * ED5_BASKETS.index(k)
        add["ed5_basket"] = {"kind": k, "W": t(i), "N": t(i + 1)}
    b = e.get("window_boxes")
    if (k := _ed5_kind(b)) in ED5_BOXES:
        i = ED5_BOX_BASE + 6 * ED5_BOXES.index(k)
        add["ed5_boxes"] = {"kind": k, "W": {s: t(i + 2 * j) for j, s in enumerate(ED5_BOX_SHAPES)},
                            "N": {s: t(i + 2 * j + 1) for j, s in enumerate(ED5_BOX_SHAPES)},
                            "upper": bool(isinstance(b, dict) and b.get("upper"))}
    d = e.get("satellite")
    if (k := _ed5_kind(d)) in ED5_DISHES:
        v = ED5_DISHES.index(k)
        add["ed5_dish"] = {"kind": k, "place": (d.get("place") if isinstance(d, dict) else None) or "wall",
                           "W": t(ED5_DISH_BASE + 2 * v), "N": t(ED5_DISH_BASE + 2 * v + 1),
                           "chimney": tuple(t(ED5_CHIMNEY_BASE + 4 * v + f) for f in range(4))}
    if add:
        add["ed5_front"] = bool(e.get("ed5_front"))
    return dict(style, **add) if add else style


def ed5_dish_facing(proj) -> str:
    """The way to the satellite (Astra, south-south-east) on this map, its turn and mirroring in
    proj: S, E, N or W."""
    import math
    cx, cy = proj.width / 2, proj.height / 2
    lat, lon = proj.to_latlon(cx, cy)
    az, step = math.radians(ED5_ASTRA_AZIMUTH), 0.01
    tx, ty = proj.to_px(lat + step * math.cos(az), lon + step * math.sin(az) / math.cos(math.radians(lat)))
    dx, dy = tx - cx, ty - cy
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "S" if dy > 0 else "N"


def ed5_dish_tiles(stacks: list, style, facing: str) -> list:
    """A chimney dish (`ed5_dish` place "chimney") on the level over the first of a home's stacks
    (chimney_tiles' rows), beside its TV aerial (aerial_tiles: that square's Furniture layer)."""
    kit = (style or {}).get("ed5_dish") or {}
    rows = [r for r in stacks if r[3] == "Furniture"]
    if kit.get("place") != "chimney" or not rows or facing not in ED5_FACINGS:
        return []
    x, y, z, _layer, _tile = rows[0]
    return [(x, y, z + 1, "Furniture2", kit["chimney"][ED5_FACINGS.index(facing)])]


def ed5_garage_kit(g: dict) -> str | None:
    """A garage's kit with its ED5 door ("brick_red_50s+sidehung_green"), where the pair has a
    block; else the kit alone (its own door, garage_doors_uk_01)."""
    kit, door = (g or {}).get("kit"), (g or {}).get("door")
    return f"{kit}+{door}" if (kit, door) in ED5_GARAGE_DOORS else kit


def ed5_garage_role(kit: str) -> str | None:
    """garage_role for an ED5 kit+door: its block in garage_doors_uk_02, in the same layout."""
    from . import catalog as C
    k = ED5_GARAGE_DOORS.get(tuple(kit.split("+", 1)))
    if k is None:
        return None
    role = f"uk_garage_{kit}"
    if role not in C.FURNITURE:
        t = lambda i: f"{ED5_GARAGE_SHEET}_{16 * k + i:03d}"        # noqa: E731
        C.FURNITURE[role] = {"W": {"0,0": t(2), "0,1": t(1), "0,2": t(0)},
                             "N": {"0,0": t(3), "1,0": t(4), "2,0": t(5)}}
        C.FURNITURE_LAYERS[role] = "Walls"
    return role


# ==== lock-up garages ==============================================================================
# A domestic garage or a row of lock-ups (export_regional.uk_lockups `lockup`: {"kit": its wall's
# garage-door kit, "doors": {door: share} ("" the kit's own door), "row": a row of bays or one
# garage, "roof": "flat" or "pitched"}): one storey (lockup_roof); a row cut into bays
# LOCKUP_BAY squares along its access walls (the long walls with the paved court, lane or road
# outside them), each bay a room of its own (the game's "garage": its loot) behind its own
# up-and-over door; a single garage one door, on its access side. Laid as mapped rooms
# (build.py) and garage doors (lay_garage).
LOCKUP_BAY = 3                 # squares along the access wall a bay (a 2.6-3 m lock-up): its door's
LOCKUP_DEEP = 7                # a bay reaches at most this far in from its door
LOCKUP_MIN_DEEP = 3            # ...and at least this far, else no bay there
LOCKUP_PAVED = 0.5             # an access wall: at least this share of the squares outside it paved
LOCKUP_SEEN = ("S", "E")       # with nothing paved, the walls the camera sees first
_STEP = {"N": (0, -1), "S": (0, 1), "W": (-1, 0), "E": (1, 0)}


def lockup_roof(lock: dict, x0: int, y0: int, mask) -> list:
    """A garage's roof plan (roof_plan's parts, map tiles; roof_plan reads it in place of the
    LiDAR's): one storey, flat - or, where its lookup says pitched and it is a plain rectangle
    at least 3 across, a gable whose ridge runs along its long side."""
    m = [list(map(bool, row)) for row in mask]
    h, w = len(m), len(m[0]) if m else 0
    form = "flat"
    if lock.get("roof") == "pitched" and m and all(all(row) for row in m) and min(w, h) >= 3:
        form = "WE" if w >= h else "NS"
    return [[x0, y0, w, h, form, 1]]


# ==== council tower blocks =========================================================================
# A 1960s-70s local-authority tower (export_regional.council_towers: flats of TOWER_MIN_LEVELS
# storeys or more; style uk_council_tower): a flat roof on every part at the tower's top storey,
# and the lift motor room and tank room - a box a storey high in the middle of the roof (photos:
# Harbour and Seaward Towers, Gosport; Redbridge Towers, Southampton). The entry's `tower`
# {"plant": [w, h]} gives the box's size along and across the long side.
TOWER_PLANT = (8, 7)          # the motor/tank room, squares along x across the long side (7 deep: room for the lift shaft)
TOWER_PLANT_MARGIN = 2        # at least this many roof squares round it


def tower_roof(e: dict, x0: int, y0: int, mask) -> list:
    """A tower's roof plan (roof_plan's parts, map tiles): its parts flat at its top storey, the
    plant room a part one storey higher where it fits with TOWER_PLANT_MARGIN all round."""
    parts = [list(p) for p in e["roof"]]
    top = max(int(p[5]) for p in parts)
    out = [p[:4] + ["flat", top] for p in parts]
    m = [list(map(bool, row)) for row in mask]
    h, w = len(m), len(m[0]) if m else 0
    plant = e["tower"].get("plant", True) if isinstance(e.get("tower"), dict) else True
    if not plant:
        return out
    along, across = plant if isinstance(plant, (list, tuple)) else TOWER_PLANT
    pw, ph = (along, across) if w >= h else (across, along)
    pw, ph = min(pw, w - 2 * TOWER_PLANT_MARGIN), min(ph, h - 2 * TOWER_PLANT_MARGIN)
    if pw >= 2 and ph >= 2:
        px, py = (w - pw) // 2, (h - ph) // 2
        if all(m[y][x] for y in range(py - TOWER_PLANT_MARGIN, py + ph + TOWER_PLANT_MARGIN)
               for x in range(px - TOWER_PLANT_MARGIN, px + pw + TOWER_PLANT_MARGIN)):
            out.append([x0 + px, y0 + py, pw, ph, "flat", top + 1])
    return out


TOWER_PIER_EVERY = 3          # the recessed ground floor's columns: one every this many squares (tbx)


def tower_recess(ground, front) -> list:
    """A tower's ground floor (a storey mask) set back a square along its front (photos 01, 06:
    the entrance storey recessed under the floors above, on columns): the front row's squares left
    out but its two ends (brick piers at the corners), the floors above bridging them as an arch's
    do. The row stays one straight wall, so Build still puts the communal door in it (columns
    between the piers broke it into short runs, and the door went round the side); the columns
    are posts on the outer line (tbx._tower_columns). Unchanged where the front is not known or
    too short (5)."""
    if front not in ("N", "E", "S", "W"):
        return ground
    g = [list(map(bool, row)) for row in ground]
    h, w = len(g), len(g[0]) if g else 0
    if front in ("N", "S"):
        lines = [[(x, y) for y in range(h)] for x in range(w)]
    else:
        lines = [[(x, y) for x in range(w)] for y in range(h)]
    edge = []                      # each line's outermost ground square on the front
    for line in lines:
        cells = [c for c in line if g[c[1]][c[0]]]
        if cells:
            edge.append(cells[-1] if front in ("S", "E") else cells[0])
    if len(edge) < 5:
        return ground
    for x, y in edge[1:-1]:
        g[y][x] = False
    return g


def tower_style(e, style: dict) -> dict:
    """A tower's plant room storey has no windows (louvred motor and tank rooms: the photos):
    `blank_from`, the first storey tbx.py lays no window on (its main roof's storeys); and its
    windows composed on every face as on a house's front (`tower_faces`: the wide pairs, one
    rhythm up the storeys, as the photos' regular grid of windows)."""
    if not (e or {}).get("tower"):
        return style
    top = max((int(p[5]) for p in e.get("roof") or []), default=int(e.get("levels") or 0))
    return dict(style, blank_from=top, tower_faces=("S", "E", "N", "W")) if top else style


def tower_ridges(e: dict, m, x0: int = 0, y0: int = 0) -> list:
    """A tower's long sides for its `upper_wall` (upper_accents' ridges): its panels along the
    long faces, the end walls left in the style's own wall (Gosport's dark brick ends), and the
    plant room (tower_roof's part over the main roof's storeys) all in it too, as the photos' dark
    motor rooms. A tower's parts are flat, so they give no ridge of their own; [] for any other
    building."""
    if not (e or {}).get("tower"):
        return []
    ys, xs = m.nonzero()
    ridge = "WE" if xs.max() - xs.min() >= ys.max() - ys.min() else "NS"
    cells = set(zip(xs.tolist(), ys.tolist()))
    parts = e.get("roof") or []
    top = min((int(p[5]) for p in parts), default=0)
    for px, py, pw, ph, _form, st in parts:
        if int(st) > top:
            cells -= {(x, y) for x in range(px - x0, px - x0 + pw) for y in range(py - y0, py - y0 + ph)}
    return [(cells, ridge)]


def _wall_runs(m) -> list:
    """Every straight run of outside wall: [(side, [(x, y) the squares inside it, in order])]."""
    h, w = len(m), len(m[0]) if m else 0

    def inside(x, y):
        return 0 <= x < w and 0 <= y < h and m[y][x]
    runs = []
    for side, (dx, dy) in _STEP.items():
        lines = ([[(x, y) for x in range(w)] for y in range(h)] if dx == 0 else
                 [[(x, y) for y in range(h)] for x in range(w)])
        for line in lines:
            cur = []
            for sq in line + [None]:
                if sq is not None and inside(*sq) and not inside(sq[0] + dx, sq[1] + dy):
                    cur.append(sq)
                    continue
                if cur:
                    runs.append((side, cur))
                cur = []
    return runs


def _wall_edge(side: str, x: int, y: int) -> tuple:
    """The wall edge (x, y, "N" / "W") of square (x, y) on its `side`."""
    return {"S": (x, y + 1, "N"), "N": (x, y, "N"), "E": (x + 1, y, "W"), "W": (x, y, "W")}[side]


def _bay_widths(n: int) -> list:
    """A run of n squares cut into bays LOCKUP_BAY wide, the one or two left over on the end bays."""
    k = max(1, n // LOCKUP_BAY)
    widths = [LOCKUP_BAY] * k
    left = n - LOCKUP_BAY * k
    if k == 1:
        widths[0] += left
    elif left:
        widths[-1] += 1
        if left == 2:
            widths[0] += 1
    return widths


def _lockup_door_role(lock: dict, key: str):
    """The garage door role for one bay: a door drawn by its share (lock `doors`, by the key's
    hash), on the kit's wall; the kit's own door where that pair has no block."""
    import hashlib
    doors = lock.get("doors") or {"": 1.0}
    total = sum(doors.values()) or 1.0
    u = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc, pick = 0.0, None
    for door, share in sorted(doors.items()):
        acc += share / total
        if u <= acc:
            pick = door
            break
    for kit in ([f"{lock['kit']}+{pick}"] if pick else []) + [lock["kit"]] + \
            [f"{lock['kit']}+{d}" for d in sorted(doors) if d]:
        role = garage_role(kit)
        if role:
            return role
    return None


def lockup_layout(overlay, osm_id, mask, front: str | None = None, paved=()) -> dict | None:
    """A garage's rooms and doors in its own tiles (export_regional `lockup`), or None:
    {"rooms": [(x0, y0, x1, y1) inclusive], "doors": [garage_for's records, one a bay],
    "inner": [(x, y, dir)] a door from a store left behind the bays into the bay beside it}.

    `paved`: the surfaced squares round it ([x, y], build.py's surfaced_near: two squares out). The access walls: a
    row's long runs of outside wall (a run at least as long as the building is deep behind it)
    with at least LOCKUP_PAVED of the squares outside them paved - every such run, so an L's
    arms and a back-to-back block's two sides each have their doors - else its best run (its
    street side, then a side the camera sees, the longest). A single garage: one bay, its door on
    its best run (paved, then the street side, then seen). A bay is LOCKUP_BAY squares along
    its wall (_bay_widths), LOCKUP_MIN_DEEP to LOCKUP_DEEP in (half the depth where the far
    side is an access wall too); squares no bay takes are stores behind them."""
    lock = (_entry(overlay, osm_id) or {}).get("lockup")
    if not lock or mask is None or not lock.get("kit"):
        return None
    from .layout import roof_rects
    m = [list(map(bool, row)) for row in mask]
    h, w = len(m), len(m[0]) if m else 0

    def inside(x, y):
        return 0 <= x < w and 0 <= y < h and m[y][x]
    paved = {tuple(p) for p in paved or ()}

    def share(side, run):
        dx, dy = _STEP[side]
        return sum((x + dx, y + dy) in paved or (x + 2 * dx, y + 2 * dy) in paved for x, y in run) / len(run)

    def reach(side, x, y):
        dx, dy = _STEP[side]
        n = 0
        while inside(x - dx * n, y - dy * n):
            n += 1
        return n

    def rank(sr):
        s, r = sr
        return (share(s, r) >= LOCKUP_PAVED, s == front, s in LOCKUP_SEEN, len(r))
    runs = [(s, r) for s, r in _wall_runs(m) if len(r) >= LOCKUP_BAY]
    if not runs:
        return None
    if lock.get("row"):
        long_ = [(s, r) for s, r in runs if len(r) >= reach(s, *r[len(r) // 2])] or runs
        access = [sr for sr in long_ if share(*sr) >= LOCKUP_PAVED] or [max(long_, key=rank)]
        access.sort(key=lambda sr: (-share(*sr), -len(sr[1]), sr[0]))
    else:
        access = [max(runs, key=rank)]
    taken: dict = {}
    rooms, doors = [], []
    for side, run in access:
        dx, dy = _STEP[side]
        limit = LOCKUP_DEEP if lock.get("row") else h + w
        depth = reach(side, *run[len(run) // 2])
        if lock.get("row") and depth > LOCKUP_DEEP and any(s == OPPOSITE[side] for s, _r in access):
            limit = min(LOCKUP_DEEP, (depth + 1) // 2)
        # the run's squares no bay has yet, in stretches
        stretches, cur = [], []
        for sq in run + [None]:
            if sq is not None and sq not in taken:
                cur.append(sq)
                continue
            if len(cur) >= LOCKUP_BAY:
                stretches.append(cur)
            cur = []
        for stretch in stretches:
            at = 0
            for width in _bay_widths(len(stretch)) if lock.get("row") else [len(stretch)]:
                wall = stretch[at:at + width]
                at += width
                d = limit
                for x, y in wall:
                    k = 0
                    while k < d and inside(x - dx * k, y - dy * k) and (x - dx * k, y - dy * k) not in taken:
                        k += 1
                    d = k
                if d < (LOCKUP_MIN_DEEP if lock.get("row") else 1):
                    continue
                cells = [(x - dx * k, y - dy * k) for x, y in wall for k in range(d)]
                if not lock.get("row"):
                    cells = [(x, y) for y in range(h) for x in range(w) if m[y][x]]
                for c in cells:
                    taken[c] = len(rooms)
                xs, ys = [c[0] for c in cells], [c[1] for c in cells]
                rooms.append((min(xs), min(ys), max(xs), max(ys)))
                edges = [_wall_edge(side, x, y) for x, y in wall]
                k = (len(edges) - 3) // 2
                door = edges[k:k + 3]
                role = _lockup_door_role(lock, f"{osm_id}:{len(doors)}")
                if role and len(door) == 3:
                    doors.append({"rect": rooms[-1], "door": door, "anchor": door[0], "role": role})
            if not lock.get("row"):
                break
        if not lock.get("row"):
            break
    if not doors:
        return None
    # what no bay took: stores behind them, each with a door into the room beside it
    inner = []
    left = [[1 if m[y][x] and (x, y) not in taken else 0 for x in range(w)] for y in range(h)]
    for rx, ry, rw, rh, _c in (roof_rects(left, keep_greedy=True) if any(map(any, left)) else []):
        cells = {(x, y) for y in range(ry, ry + rh) for x in range(rx, rx + rw)}
        best = None
        for x, y in sorted(cells):
            for side, (dx, dy) in _STEP.items():
                nb = (x + dx, y + dy)
                if nb in taken and nb not in cells:
                    best = best or (x, y, side)
        for c in cells:
            taken[c] = len(rooms)
        rooms.append((rx, ry, rx + rw - 1, ry + rh - 1))
        if best:
            x, y, side = best
            inner.append(_wall_edge(side, x, y))
    return {"rooms": rooms, "doors": doors, "inner": inner}


def lay_lockups(building, lock: dict) -> None:
    """A garage's doors (lockup_layout): no plain door or window on its ground floor but the
    stores' inner doors (where they still part two rooms), each bay's up-and-over door laid
    as a house's garage door is (lay_garage)."""
    st = building.storeys[0]
    grid = st.grid
    h, w = len(grid), len(grid[0]) if grid else 0

    def room(x, y):
        return grid[y][x] if 0 <= x < w and 0 <= y < h else 0
    inner = []
    for x, y, d in lock.get("inner") or ():
        a, b = room(x, y), (room(x - 1, y) if d == "W" else room(x, y - 1))
        if a and b and a != b:
            inner.append((x, y, d))
    st.doors = inner
    st.windows = []
    if getattr(st, "garage_door_tiles", None):
        st.garage_door_tiles = ()
    for g in lock.get("doors") or ():
        garage_role(g["role"][len("uk_garage_"):])      # (registered in this worker too)
        lay_garage(building, dict(g, door=[tuple(e) for e in g["door"]], anchor=tuple(g["anchor"])))


# ==== blocks of flats ==============================================================================
# A block's balconies, Juliet guards and door-entry panel (asset_creator/housing_kit/balconies.py,
# sheet fixtures_balconies_uk_01), from its regional entry's `flats` {"balcony": kind or None,
# "juliet": kind or None, "panel": bool} (export_regional.flats_parts, by the style's period). Only
# on what Build builds as flats (kind "apartment"); laid by tbx._lay_flats_parts: a balcony (or a
# Juliet guard) at each flat's living-room window on the upper storeys' camera-facing fronts,
# never over a road or pavement, the panel beside the communal door.
FLATS_SHEET = "fixtures_balconies_uk_01"
FLAT_BALCONIES = ("pw_steel", "e80_white", "period_iron")       # balconies.BALCONIES
FLAT_BALCONY_PIECES = ("mid", "start", "end", "single")
FLAT_JULIETS = ("black", "iron")
FLAT_JULIET_BASE, FLAT_PANEL_BASE = 24, 28


def flats_kit(f) -> dict | None:
    """{"balcony": {"W": {piece: tile}, "N": {...}} | None, "juliet": {"W": tile, "N": tile} |
    None, "panel": {"W": (before, after), "N": (...)} | None} for an entry's `flats`; None for none.
    The balcony may be a period block's solid-fronted one (FLATSTYLE_BALCONIES)."""
    if not isinstance(f, dict):
        return None
    t = lambda i: f"{FLATS_SHEET}_{i:03d}"                                              # noqa: E731
    kit = {"balcony": None, "juliet": None, "panel": None}
    if f.get("balcony") in FLAT_BALCONIES:
        b = 8 * FLAT_BALCONIES.index(f["balcony"])
        kit["balcony"] = {side: {p: t(b + 4 * s + i) for i, p in enumerate(FLAT_BALCONY_PIECES)}
                          for s, side in enumerate("WN")}
    if (own := flatstyle_balcony(f.get("balcony"))):
        kit["balcony"] = own
    if f.get("juliet") in FLAT_JULIETS:
        j = FLAT_JULIET_BASE + 2 * FLAT_JULIETS.index(f["juliet"])
        kit["juliet"] = {"W": t(j), "N": t(j + 1)}
    if f.get("panel"):
        kit["panel"] = {"W": (t(FLAT_PANEL_BASE), t(FLAT_PANEL_BASE + 2)),
                        "N": (t(FLAT_PANEL_BASE + 1), t(FLAT_PANEL_BASE + 3))}
    return kit if any(kit.values()) else None


# The purpose-built period blocks' balconies with solid fronts (asset_creator/housing_kit/flatstyles.py,
# sheet fixtures_balconies_uk_03, its slots as fixtures_balconies_uk_01's balconies'), keyed by a
# style's `flats` {"balcony": {kind: share}} as those are: flats_kit gives these too, and Build lays
# them as it lays those.
FLATSTYLE_SHEET = "fixtures_balconies_uk_03"
FLATSTYLE_BALCONIES = ("iw_cream", "moderne", "festival", "precast")      # flatstyles.BALCONIES


def flatstyle_balcony(kind) -> dict | None:
    """{"W": {piece: tile}, "N": {...}} for one of FLATSTYLE_BALCONIES, else None."""
    if kind not in FLATSTYLE_BALCONIES:
        return None
    b = 8 * FLATSTYLE_BALCONIES.index(kind)
    return {side: {p: f"{FLATSTYLE_SHEET}_{b + 4 * s + i:03d}" for i, p in enumerate(FLAT_BALCONY_PIECES)}
            for s, side in enumerate("WN")}


# A block's period details (asset_creator/housing_kit/flatart.py), each opted into by its style's
# `flats` (export_regional.flats_parts copies them, FLATART_KEYS) and laid by tbx._lay_flatart;
# galleries ride on the deck mechanism (tbx._lay_flats_deck):
#   "bay_tower": canted | square   the mansion block's bay towers on every storey of its street front
#   "turret": true                 ...and its octagonal corner turret under a spire
#   "corner": drum | wrap          the 1930s moderne block's curved corner drum (and corner windows at
#                                  the faces' far ends), or Crittall corner windows only
#   "stair_window": true           the 1950s block's tall stair window over its communal entrance
#   "deck": vic_gallery | iw_gallery   gallery access: Victorian iron railings, an inter-war brick
#                                  parapet (sheet fixtures_balconies_uk_04, as the deck pieces)
FLATART_SHEET = "fixtures_flatart_uk_01"
FLATART_TOWERS = ("canted", "square")                   # flatart.TOWERS: 12 a kind at 12 t
FLATART_TURRET, FLATART_WRAP, FLATART_DRUM, FLATART_STAIR = 24, 30, 33, 39
FLATART_CORNER_SQUARES = ("corner", "west", "north")    # flatart.TURRET_SQUARES / DRUM_SQUARES: 3 a piece
FLATART_GALLERY_SHEET = "fixtures_balconies_uk_04"
FLATART_GALLERIES = ("vic_gallery", "iw_gallery")       # flatart.GALLERIES: 8 a kind at 8 d


def flatart_kit(f, kit: dict | None) -> dict | None:
    """`kit` (flats_kit + flats2_kit's) with the flatart parts of an entry's `flats`: "bay_tower"
    {"W"/"N": {"shaft"/"top": (before, window's, after)}}, "turret" / "drum" {"shaft" (a storey's)
    / "top" (the roof floor's): {square: tile}} (the corner square and the wall squares west and
    north of it), "wrap" {"se", "s", "e"}, "stair_window" {"W"/"N": (bottom, mid, top, single)},
    "bay_window" (the invisible window behind them), "deck" and "deck_door" for a gallery; and
    "stairs3" where the entry's `flats` asks and it has a deck: {"order": the designs to try (the
    block's own, the others, "inner"), "levels" (storeys a walkway needs), "deck" (stairs3_deck),
    "ends", "roof" (a stair tower's flat top), "tower_door" (its door at the foot)}. A block whose
    "stairs" names a mirrored tower tries it first, then what its tower would have been followed by."""
    if not isinstance(f, dict):
        return kit
    mirror = f.get("stairs") if f.get("stairs") in STAIRS3_MIRRORED else None
    if mirror:
        tower = STAIRS3_MIRRORED[mirror]
        f = dict(f, stairs=tower, stairs_ok=[tower if d == mirror else d for d in (f.get("stairs_ok") or [])] or None)
    t = lambda i: f"{FLATART_SHEET}_{i:03d}"                                            # noqa: E731
    add = {}
    if f.get("bay_tower") in FLATART_TOWERS:
        b = 12 * FLATART_TOWERS.index(f["bay_tower"])
        add["bay_tower"] = {side: {part: tuple(t(b + 6 * s + 3 * p + k) for k in range(3))
                                   for p, part in enumerate(("shaft", "top"))} for s, side in enumerate("WN")}
    corner = lambda b: {part: {sq: t(b + 3 * p + k) for k, sq in enumerate(FLATART_CORNER_SQUARES)}  # noqa: E731
                        for p, part in enumerate(("shaft", "top"))}
    if f.get("turret"):
        add["turret"] = corner(FLATART_TURRET)
    if f.get("corner") in ("drum", "wrap"):
        if f["corner"] == "drum":
            add["drum"] = corner(FLATART_DRUM)
        add["wrap"] = {k: t(FLATART_WRAP + i) for i, k in enumerate(("se", "s", "e"))}
        add["wrap_window"] = wide_window_entry("crittall_wide")    # its glass over the Crittall pair's hole
    if f.get("stair_window"):
        add["stair_window"] = {side: tuple(t(FLATART_STAIR + 4 * s + p) for p in range(4))
                               for s, side in enumerate("WN")}
    if add:
        add["bay_window"] = BAY_WINDOW
    if f.get("deck") in FLATART_GALLERIES:
        d = 8 * FLATART_GALLERIES.index(f["deck"])
        add["deck"] = {side: {p: f"{FLATART_GALLERY_SHEET}_{d + 4 * s + i:03d}" for i, p in enumerate(FLAT_DECK_PIECES)}
                       for s, side in enumerate("WN")}
        add["deck_door"] = flat_door(FLAT_DECK_DOOR)
    if add:
        kit = dict(kit or {"balcony": None, "juliet": None, "panel": None}, **add)
    if not (kit and kit.get("deck") and f.get("stairs3")):
        return kit
    deck = stairs3_deck(f.get("deck"))
    if deck is None:
        return kit
    own = f.get("stairs") if f.get("stairs") in STAIRS3_DESIGNS + ("inner",) else "inner"
    order = [own] + [d for d in STAIRS3_DESIGNS if d != own and d in (f.get("stairs_ok") or STAIRS3_DESIGNS)]
    order = order + ([] if own == "inner" else ["inner"])
    if mirror:
        order = [mirror] + order[1:]
    return dict(kit, stairs3={"order": order, "levels": int(f.get("deck_levels") or 3), "deck": deck,
                              "ends": {side: (stairs3_end(f["deck"], s, 0), stairs3_end(f["deck"], s, 1))
                                       for s, side in enumerate("WN")},
                              "roof": "roofs_flat_uk_01_000",
                              "tower_door": flat_door(f.get("entrance") or FLAT_DECK_DOOR)})


def flats_style(e, style: dict, kind) -> dict:
    """The entry's `flats` parts into its style (`flats_parts`) where Build builds flats."""
    if kind != "apartment" or not (e or {}).get("flats"):
        return style
    kit = flats_kit(e["flats"])
    kit = flats2_kit(e["flats"], kit)        # doors, solid balconies, deck, roof, bands
    kit = flatart_kit(e["flats"], kit)       # bay towers, turret, corners, stair window, galleries, stairs
    if kit and kit.get("roof_flat") and not e.get("roof") and (style.get("roof") or {}).get("peaked"):
        style = dict(style, roof=dict(style["roof"], peaked=False))     # no LiDAR plan: Build's own, flat
    return dict(style, flats_parts=kit) if kit else style


# ==== blocks of flats, part 2 ======================================================================
# More of a block's parts, each opted into by a palette style's `flats` (export_regional.flats_parts
# copies or draws them into the entry's `flats`; a new style opts in by its palette entry alone):
#   "solid": {kind: share}  solid-fronted balconies (FLAT_SOLIDS, sheet fixtures_balconies_uk_02),
#                           drawn with the balcony and Juliet shares, laid as the balconies are;
#   "deck": {kind: share}   deck access (FLAT_DECKS): a walkway along the longest front the camera
#                           sees at every upper storey, stairs at its ends (tbx._lay_flats_deck);
#                           where it does not fit, the style's first solid balcony;
#   "door": kind            a French / balcony door (FLAT_DOORS, sheet doors_balcony_uk_01) in place
#                           of the window at every balcony and Juliet guard, and a flat's door on a
#                           deck; a Juliet guard then stands at the door's foot (full height);
#   "entrance": kind        the communal entrance door (FLAT_DOORS);
#   "roof": "flat"          a flat roof where the LiDAR reads no pitch (export_regional `flat_roof`;
#                           with no LiDAR plan, Build's own roof laid flat here);
#   "bands": "every"        the style's band course at every floor, not the first only (tbx._lay_trims);
#   "green": garden type    the block's back garden (Building_types gardens.json types: a drying
#                           green, a communal green), through Build's rows to gardens/garden_run.py.
# The balconies, Juliets and decks carry their wall edge's collision (their slots.json): a door
# behind one opens, but nobody steps off an upper storey (the outer rail would stand on the square
# beyond the building's tile layers, so the balconies are drawn, not walked on).
FLATS2_SHEET = "fixtures_balconies_uk_02"
FLAT_SOLIDS = ("pw_panel", "pw_brick")                  # balconies.SOLIDS: 8 a kind at 8 s
FLAT_DOOR_JULIET_BASE = 16                              # a Juliet guard at a door's foot: 16 + 2 j + side
FLAT_DECKS = ("pw_deck",)                               # balconies.DECKS: 8 a kind at 24 + 8 d
FLAT_DECK_PIECES = ("mid", "mid_top", "stair", "stair_top")
FLAT_DOOR_SHEET = "doors_balcony_uk_01"
FLAT_DOORS = ("french_upvc", "french_timber", "balcony_pw", "communal_glazed", "flat_green",
              "french_stained")                          # 4 a door (flats2_parts.DOORS)
FLAT_DECK_DOOR = "flat_green"                           # a flat's own door onto its deck
# The council balcony door (balcony_pw, dark green timber) read near-black in the recesses at game
# scale: a 1960s-70s council block's own, white-framed, pale glass with a soft sky reflection, a light
# infill panel at its foot (asset_creator/housing_kit/balcony_doors.py, 4 a door as on FLAT_DOOR_SHEET).
# Named by a style's `flats` "door" (the point tower and both slabs); with a "recess_front" a recess's
# door where the style names none (the system-built low-rise: RECESS_DOOR).
FLAT_DOOR_SHEET_2 = "doors_balcony_uk_02"
FLAT_DOORS_2 = ("balcony_60s",)                 # 4 a door (balcony_doors.DOORS): closed W, N, open W, N
# a balcony or Juliet guard always has a door behind it (on a window they hung under its cill): a
# style's own `door`, else its kind's
FLAT_KIND_DOOR = {"pw_steel": "balcony_pw", "pw_panel": "balcony_pw", "pw_brick": "balcony_pw",
                  "e80_white": "french_upvc", "period_iron": "french_timber", "black": "french_upvc",
                  "iron": "french_timber",
                  # the period blocks' solid balconies: inter-war and 1950s timber, moderne white
                  # metal, system-built council steel
                  "iw_cream": "french_timber", "festival": "french_timber",
                  "moderne": "french_upvc", "precast": "balcony_pw"}


def flat_door(kind) -> dict | None:
    """A doors tile entry (as front_door's) for a FLAT_DOORS or FLAT_DOORS_2 kind, else None."""
    if kind in FLAT_DOORS_2:
        base = 4 * FLAT_DOORS_2.index(kind)
        return {"category": "doors", "tiles": {k: f"{FLAT_DOOR_SHEET_2}_{base + i:03d}" for i, k in
                                               enumerate(("West", "North", "WestOpen", "NorthOpen"))}}
    if kind not in FLAT_DOORS:
        return None
    base = 4 * FLAT_DOORS.index(kind)
    return {"category": "doors", "tiles": {k: f"{FLAT_DOOR_SHEET}_{base + i:03d}" for i, k in
                                           enumerate(("West", "North", "WestOpen", "NorthOpen"))}}


def flats2_kit(f, kit: dict | None) -> dict | None:
    """flats_kit's kit with the part-2 parts of an entry's `flats` (above) added: "balcony" from a
    solid kind (where flats_kit gave none), "deck" {"W": {piece: tile}, "N": ...}, "door" and
    "deck_door" (tile entries), the Juliet's door-height pieces where there is a door, "entrance",
    "roof_flat", "band_every", "green"; "walkable" where the entry's `flats` asks and the kit has
    balconies; "recess" (slab_recess_kit) where the entry's `flats` drew it (then no projecting
    balconies, Juliet guards or walkable pieces) and "canopy" (the roof edge's parapet pieces, W and
    N, for a tower's near faces: tbx._slab_canopy) where it asks for one."""
    if not isinstance(f, dict):
        return kit
    t = lambda i: f"{FLATS2_SHEET}_{i:03d}"                                             # noqa: E731
    add = {}
    if f.get("solid") in FLAT_SOLIDS and not (kit or {}).get("balcony"):
        b = 8 * FLAT_SOLIDS.index(f["solid"])
        add["balcony"] = {side: {p: t(b + 4 * s + i) for i, p in enumerate(FLAT_BALCONY_PIECES)}
                          for s, side in enumerate("WN")}
    if f.get("deck") in FLAT_DECKS:
        d = 24 + 8 * FLAT_DECKS.index(f["deck"])
        add["deck"] = {side: {p: t(d + 4 * s + i) for i, p in enumerate(FLAT_DECK_PIECES)}
                       for s, side in enumerate("WN")}
        add["deck_door"] = flat_door(FLAT_DECK_DOOR)
    drawn = f.get("balcony") or f.get("solid") or f.get("juliet")
    if (door := flat_door(f.get("door") or FLAT_KIND_DOOR.get(drawn))):
        add["door"] = door
        if (kit or {}).get("juliet") and f.get("juliet") in FLAT_JULIETS:
            j = FLAT_DOOR_JULIET_BASE + 2 * FLAT_JULIETS.index(f["juliet"])
            add["juliet"] = {"W": t(j), "N": t(j + 1)}
    if (door := flat_door(f.get("entrance"))):
        add["entrance"] = door
    if f.get("roof") == "flat":
        add["roof_flat"] = True
    if f.get("bands") == "every":
        add["band_every"] = True
    if f.get("green"):
        add["green"] = str(f["green"])
    if add:
        kit = dict(kit or {"balcony": None, "juliet": None, "panel": None}, **add)
    if kit and kit.get("balcony") and f.get("walkable"):
        kit = dict(kit, walkable=True)
    recess = slab_recess_kit(f)
    if recess and not (kit or {}).get("deck"):
        kit = dict(kit or {"balcony": None, "juliet": None, "panel": None}, recess=recess,
                   balcony=None, juliet=None, walkable=False)
    if f.get("canopy"):
        kit = dict(kit or {"balcony": None, "juliet": None, "panel": None},
                   canopy=(f"{SLAB_SHEET}_{SLAB_CANOPY:03d}", f"{SLAB_SHEET}_{SLAB_CANOPY + 1:03d}"))
    return kit


# ==== real outside stairs and walkable walkways ====================================================
# A style's `flats` "stairs3": true (palette; export_regional.flats_parts copies it with the block's
# stair design, "stairs", drawn by a hash of the block from the style's {design: share}, the rest
# "inner", and "deck_levels") makes its deck or gallery real: tbx._stairs3_deck lays a walkable walkway
# (the walkable balconies' mechanism) reached by one of STAIRS3_DESIGNS (asset_creator/housing_kit/
# stairs3.py, sheets STAIRS3_SHEETS) or by a door from the communal stair inside ("inner"). Off:
# "stairs3" false or absent (merge_stairs3_palette.py --off): the drawn deck.
STAIRS3_SHEETS = ("fixtures_stairs_uk_01", "fixtures_stairs_uk_02", "fixtures_stairs_uk_03")
STAIRS3_DESIGNS = ("front_flight", "central_iron", "out_flight", "tower_open", "tower_brick")
# A stair tower (tower_open, tower_brick) has a mirror image, the same tower beyond the walkway's -a end
# (its art is drawn one way round: tbx._s3_module's lanes and walls mirrored along the front; its
# flights still climb north or west, away from the walkway, as the game's stairs must), drawn on the
# third of STAIRS3_SHEETS: every square re-rendered from the mirrored scene, the brick tower's glass-block
# slot moved to the tower's front (its outer side faces away from the camera there). Build tries a mirror
# right after its tower's own places (tbx._stairs3_deck); a block's `flats` "stairs" may also name one
# (the showcase's exhibit). The mirrors are not in STAIRS3_DESIGNS: the palette's shares and the order
# of the other designs leave them out.
STAIRS3_MIRROR = {"tower_open": "tower_open_m", "tower_brick": "tower_brick_m"}
STAIRS3_MIRRORED = {m: d for d, m in STAIRS3_MIRROR.items()}
# the walkway's pieces: collision-free copies of the deck kinds' mid / mid_top, and the same slab with
# no parapet (open / open_top: where a landing joins it), 8 a kind at 8 k + 4 side + piece
STAIRS3_DECKS = ("pw_deck", "vic_gallery", "iw_gallery")
STAIRS3_DECK_PIECES = ("mid", "mid_top", "open", "open_top")
# each design's art squares by role (g the ground storey, m a middle one, t the top), as (da, do) from
# its anchor (tbx._s3_module); the maker draws one sprite for each, side 0 (an east front) then side 1
_FF_ART = {"g": [(-4, 1), (-3, 1), (-2, 1), (-1, 1), (0, 1)], "m": [(-4, 1), (-3, 1), (-2, 1), (-1, 1), (0, 1)],
           "t": [(-4, 1), (-3, 1), (-2, 1), (-1, 1)]}
_TOWER = [(da, o) for o in range(-4, 1) for da in (0, 1)]
# (a mirror's squares: each of its tower's at -da (the lanes 0, -1), the brick one's slot on its front)
STAIRS3_ART = {"front_flight": _FF_ART, "central_iron": _FF_ART,
               "out_flight": {"g": [(0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (1, 4)],
                              "m": [(0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (1, 2), (1, 3), (1, 4)],
                              "t": [(0, 1), (0, 2), (0, 3)]},
               "tower_open": {r: list(_TOWER) for r in "gmt"},
               "tower_brick": {r: list(_TOWER) + [(2, -2)] for r in "gmt"},
               **{m: {r: [(-da, do) for da, do in _TOWER] + ([(0, 1)] if d == "tower_brick" else []) for r in "gmt"}
                  for d, m in STAIRS3_MIRROR.items()}}
# the flight's squares (roles g and m): (axis it climbs against, part: T top, M, B bottom)
_FF_FLIGHT = {(-3, 1): ("a", "T"), (-2, 1): ("a", "M"), (-1, 1): ("a", "B")}
_TOWER_FLIGHT = {(1, -3): ("o", "T"), (1, -2): ("o", "M"), (1, -1): ("o", "B")}
STAIRS3_FLIGHTS = {"front_flight": _FF_FLIGHT,
                   "out_flight": {(0, 1): ("o", "T"), (0, 2): ("o", "M"), (0, 3): ("o", "B")},
                   "tower_open": _TOWER_FLIGHT, "central_iron": _FF_FLIGHT, "tower_brick": _TOWER_FLIGHT,
                   **{m: {(-da, do): f for (da, do), f in _TOWER_FLIGHT.items()} for m in STAIRS3_MIRROR.values()}}
# (sheet, first slot) of each design: the deck pieces first on _01, then the designs in this order
STAIRS3_BASE = {}
_at = {STAIRS3_SHEETS[0]: 8 * len(STAIRS3_DECKS), STAIRS3_SHEETS[1]: 0, STAIRS3_SHEETS[2]: 0}
for _d, _sh in (("front_flight", 0), ("central_iron", 0), ("out_flight", 0), ("tower_open", 1), ("tower_brick", 1),
                ("tower_open_m", 2), ("tower_brick_m", 2)):
    STAIRS3_BASE[_d] = (STAIRS3_SHEETS[_sh], _at[STAIRS3_SHEETS[_sh]])
    _at[STAIRS3_SHEETS[_sh]] += 2 * sum(len(v) for v in STAIRS3_ART[_d].values())
# the walkway's end returns (the deck kind's parapet across its end), after the designs on the first sheet:
# 4 k + 2 side + end (0 its low end, 1 its high end)
STAIRS3_END_BASE = _at[STAIRS3_SHEETS[0]]


def stairs3_end(kind: str, side: int, end: int) -> str:
    return f"{STAIRS3_SHEETS[0]}_{STAIRS3_END_BASE + 4 * STAIRS3_DECKS.index(kind) + 2 * side + end:03d}"


def stairs3_keys(design: str) -> list:
    """A design's sprites in sheet order for one side: (role, da, do)."""
    return [(r, da, do) for r in "gmt" for da, do in STAIRS3_ART[design][r]]


def stairs3_tile(design: str, side: int, role: str, da: int, do: int) -> str:
    sheet, base = STAIRS3_BASE[design]
    keys = stairs3_keys(design)
    return f"{sheet}_{base + side * len(keys) + keys.index((role, da, do)):03d}"


def stairs3_deck(kind: str) -> dict | None:
    """{"W"/"N": {piece: tile}} for a deck kind's walkway pieces, else None."""
    if kind not in STAIRS3_DECKS:
        return None
    k = STAIRS3_DECKS.index(kind)
    return {side: {p: f"{STAIRS3_SHEETS[0]}_{8 * k + 4 * s + i:03d}" for i, p in enumerate(STAIRS3_DECK_PIECES)}
            for s, side in enumerate("WN")}


# ==== walkable balconies ===========================================================================
# A style's `flats` "walkable": true (palette; export_regional.flats_parts copies it) makes its
# balconies walkable on (not its Juliet guards, not deck access). tbx._walkbal_lay swaps each balcony
# piece for its copy on WALK_SHEET (the same picture, without the wall edge's collision: the door
# opens onto the slab), gives the square an invisible floor (WALK_FLOOR, vanilla's invisible_01_0:
# solidfloor) and puts invisible rails (WALK_SHEET, collideN / collideW, not hoppable) on its outer
# edge and its ends. The outer rail stands on the next square (an edge blocks through the collideN /
# collideW of the square south or east of it), past the building's tile layers on a block's south or
# east side: tbx._walkbal_pad then draws the building's rectangle a square bigger there, as vanilla's
# balconied buildings are (its rooms and position unchanged). A balcony kind with no copy here stays
# drawn only. Off: the style's "walkable" dropped or false (merge_walkbal_palette.py --off).
WALK_SHEET = "fixtures_balconies_walk_uk_01"
WALK_FLOOR = "invisible_01_000"
# the balcony kinds copied, 8 slots a kind as on their own sheet (4 a side: mid, start, end, single),
# at 8 k on WALK_SHEET (asset_creator/housing_kit/walk_balconies.py KINDS: the same table)
WALK_KINDS = ((FLATS_SHEET, 0), (FLATS_SHEET, 8), (FLATS_SHEET, 16),         # pw_steel, e80_white, period_iron
              (FLATS2_SHEET, 0), (FLATS2_SHEET, 8),                          # pw_panel, pw_brick
              (FLATSTYLE_SHEET, 0), (FLATSTYLE_SHEET, 8), (FLATSTYLE_SHEET, 16),
              (FLATSTYLE_SHEET, 24))                                         # iw_cream, moderne, festival, precast
WALK_RAILS = 8 * len(WALK_KINDS)        # the rails: +0 collideN, +1 collideW, +2 both


def walk_tile(tile: str) -> str | None:
    """A balcony piece's walkable copy on WALK_SHEET, None for a piece with none."""
    sheet, _, n = (tile or "").rpartition("_")
    if not n.isdigit():
        return None
    for k, (src, base) in enumerate(WALK_KINDS):
        if sheet == src and base <= int(n) < base + 8:
            return f"{WALK_SHEET}_{8 * k + int(n) - base:03d}"
    return None


def walk_rail(edges) -> str:
    """The invisible rail for a square's edges ("N", "W" or both)."""
    return f"{WALK_SHEET}_{WALK_RAILS + (2 if len(set(edges)) > 1 else 0 if 'N' in edges else 1):03d}"


# ==== recessed balconies ===========================================================================
# A balcony set into the building, as a 1960s council slab block's: a square (two, behind a wide
# window) of the flat's living room on a camera-facing front (S, E) left out of the room on every
# upper storey (tbx._slab_recess), so it is outside, as vanilla's balconies are; its back and sides
# are the building's own walls (BuildingEd draws them round the rooms), the living room's window
# becomes a door onto it (and a window beside it on a two-square one), and at its open front a solid
# concrete upstand with a rail (SLAB_SHEET, collideN / collideW, not hoppable) stands on the square
# beyond, inside the building's tile layers. Its floor is vanilla's invisible floor (WALK_FLOOR, as
# walkbal's balconies; solidfloor) under a drawn concrete slab with the recess's shadow on its walls
# (one picture a square). Keyed by a style's `flats` "recess": a share (export_regional.flats_parts
# draws it by the block's hash); a block with it has no projecting balconies or Juliet guards.
SLAB_SHEET = "fixtures_slab_uk_01"          # asset_creator/housing_kit/slab_tower.py
SLAB_UPSTANDS = ("plain", "washing_a", "washing_b", "dish", "boarded")   # 2 a kind at 2 k: W (an east front), N
SLAB_RECESS = 10                             # +0 E front first square, +1 S first, +2 E next, +3 S next
SLAB_CANOPY = 14                             # the roof edge's projecting canopy over a parapet: W, N
SLAB_WASHING = 0.12                          # a balcony's share hung with washing (the art review: 1 in 8)
SLAB_DISHES = 2                              # early Sky dishes on a block, at most (1993)
SLAB_BOARDED = 1                             # a void flat's balcony boarded up, at most, on a block


def slab_recess_kit(f) -> dict | None:
    """The recess kit for an entry's `flats` with "recess" (export_regional drew it): {"upstand":
    {kind: {"W": tile, "N": tile}}, "recess": {"W"/"N": (first square's, next squares')}, "door"
    (the balcony door, a tile entry), "faces" (the wall edges it is on: "N" a south front, "W" an
    east one; the style's `flats` "recess_faces", "S" / "E" / "SE"), "washing", "dishes",
    "boarded"}; None without one. With a "recess_front" (RECESS_FRONTS: the blocks whose balcony
    front is in their own material) the upstands in that material, the lighter recess pieces
    (RECESS_SHADE), the door RECESS_DOOR where the style's `flats` names none (a slab names its own
    door in the palette and keeps its shade), and with one the far faces (N, W in "recess_faces":
    "far", the wall edges, and "far_pieces" {"W"/"N": (first square's, next squares')}: tbx._recess_far,
    for the flats the camera's fronts gave none)."""
    if not isinstance(f, dict) or not f.get("recess"):
        return None
    t = lambda i: f"{SLAB_SHEET}_{i:03d}"                                               # noqa: E731
    kit = {"upstand": {k: {"W": t(2 * i), "N": t(2 * i + 1)} for i, k in enumerate(SLAB_UPSTANDS)},
           "recess": {"W": (t(SLAB_RECESS), t(SLAB_RECESS + 2)), "N": (t(SLAB_RECESS + 1), t(SLAB_RECESS + 3))},
           "door": flat_door(f.get("door") or "balcony_pw"),
           "faces": tuple("N" if c == "S" else "W" for c in (f.get("recess_faces") or "SE") if c in "SE"),
           "washing": SLAB_WASHING, "dishes": SLAB_DISHES, "boarded": SLAB_BOARDED}
    front = f.get("recess_front")
    if front in RECESS_FRONTS:
        m = RECESS_FRONTS.index(front)
        r = lambda i: f"{RECESS_SHEET}_{i:03d}"                                         # noqa: E731
        kit["upstand"] = dict(kit["upstand"], **{k: {"W": r(8 * m + 2 * i), "N": r(8 * m + 2 * i + 1)}
                                                 for i, k in enumerate(RECESS_KINDS)})
        far = tuple(c for c in (f.get("recess_faces") or "") if c in "NW")
        if far:
            b = RECESS_FAR + 4 * m
            kit["far"] = far
            kit["far_pieces"] = {"W": (r(b), r(b + 2)), "N": (r(b + 1), r(b + 3))}
        if not f.get("door"):
            kit["door"] = flat_door(RECESS_DOOR)
        b = RECESS_SHADE + 4 * m
        kit["recess"] = {"W": (r(b), r(b + 2)), "N": (r(b + 1), r(b + 3))}
    return kit


# ==== recessed balconies on the point tower and the low-rise blocks ================================
# The slab's recessed balconies (above) on the point tower (uk_council_tower) and the 1960s-70s
# system-built low-rise (uk_flats_60s_system), drawn as a share of their blocks (the palette's
# `flats` "recess"). The solid front under the rail in the block's own material, the style's `flats`
# "recess_front" (asset_creator/housing_kit/recess_parts.py, RECESS_SHEET at 8 m + 2 k + side):
# "panel" the tower's exposed-aggregate panel, "spandrel" the system-built block's sage spandrel band;
# without it the slab's cream upstand. A block with a planned flat roof over its top storey has a
# balcony there too (tbx._recess_roofed), the roof's cornice across its open front (tbx._recess_trims).
RECESS_SHEET = "fixtures_recess_uk_01"
RECESS_FRONTS = ("panel", "spandrel")
RECESS_KINDS = ("plain", "washing_a", "washing_b", "dish")    # (a void flat's boarded front: the slab's)
RECESS_FAR = 16             # the far faces' balcony squares: + 4 m + 2 n (0 first, 1 next) + 0 W / 1 N
RECESS_DOOR = "balcony_60s"         # a recess's door where the style names none (FLAT_DOORS_2)
# With a "recess_front" (the tower's panel, the low-rise's spandrel) the balcony square's floor and
# shade are recess_parts.py's lighter ones (RECESS_SHEET at 24 + 4 m + n: as SLAB_RECESS's four), so
# the recess's side and back walls read in the face's own wall (tbx._recess_sides) and the door shows.
RECESS_SHADE = 24
