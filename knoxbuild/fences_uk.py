# KnoxMap UK: the fence builder of a UK map (knoxbuild/build.py picks it when the map has regional.json).
# Split from fences.py at the 1.8.7 merge (2026-11-28), when upstream rewrote its own: fences.py is
# upstream's again, so its changes come in clean and a UK map's do not move with them.
"""Turn OSM fence and wall lines into Project Zomboid fence tiles.

A fence in the game is a tile on a tile's west or north edge, the way a wall
is. The styles below are copied from the mapping tools' Fences.txt, which is
what WorldEd's own fence tool draws with, and placed by the same rule that
tool uses (FenceTool::getWestEdgeTiles and its north twin in TileZed): along a
west edge, west1 and west2 alternate; along a north edge, north1 and north2;
a tile carrying both takes the corner piece; a loose end gets a post.

The fences are written as furniture in a building with no rooms, one per map
cell, so they compile into the lots like anything else in a .tbx.
"""
from __future__ import annotations

import collections
import math
import os
from xml.sax.saxutils import quoteattr

import knoxfiles

from . import catalog as C

CELL = 300

# From PZ_Mapping_Tools/config/Fences.txt. Names are zero-padded to three
# digits, the form BuildingFurniture.txt uses; both parse to the same tile.
STYLES = {
    "short_wooden": dict(west1=35, west2=34, north1=32, north2=33, nw=36, post=37),
    "tall_wooden": dict(west1=11, west2=10, north1=8, north2=9, nw=12, post=13),
    "short_chainlink": dict(west1=27, west2=26, north1=24, north2=25, nw=28, post=29),
    "tall_chainlink": dict(west1=59, west2=58, north1=56, north2=57, nw=60, post=61),
    "white_picket": dict(west1=4, west2=4, north1=5, north2=5, nw=6, post=7),
    "cattle": dict(west1=20, west2=20, north1=21, north2=21, nw=18, post=19),
    "black_metal": dict(west1=2, west2=2, north1=1, north2=1, nw=3, post=0),
    # The full-height bars of the Rosewood base wall. The game has both and
    # OSM says which: metal bars two metres tall came out half that, because
    # a fence's height was never read.
    "tall_metal": dict(west1=67, west2=66, north1=64, north2=65, nw=68, post=69),
    "short_picket": dict(west1=121, west2=121, north1=120, north2=120,
                         nw=122, post=123),
    "tall_concrete": dict(west1=40, west2=40, north1=41, north2=41, nw=42, post=43),
    # Red brick garden walls, from the house wall sets rather than Fences.txt
    # (an English town's boundaries are brick): a third of a storey, the
    # front garden wall; and a full storey, the high wall round a yard. The
    # pieces follow a wall set's order: west face, north face, corner, post.
    "brick_low": dict(west1="walls_exterior_house_low_01_012", west2="walls_exterior_house_low_01_012",
                      north1="walls_exterior_house_low_01_013", north2="walls_exterior_house_low_01_013",
                      nw="walls_exterior_house_low_01_014", post="walls_exterior_house_low_01_015"),
    "brick_tall": dict(west1="walls_exterior_house_01_004", west2="walls_exterior_house_01_004",
                       north1="walls_exterior_house_01_005", north2="walls_exterior_house_01_005",
                       nw="walls_exterior_house_01_006", post="walls_exterior_house_01_007"),
    # English garden walls from the KnoxMap UK tile pack (KnoxMapUK_Tiles,
    # asset_creator/Tile_creator/src/walls.py): red brick with a brick-on-edge
    # coping, low (front, about 0.95 m) and tall (side and back, 1.8 m).
    "uk_brick_low": dict(west1="walls_garden_uk_01_0", west2="walls_garden_uk_01_1",
                         north1="walls_garden_uk_01_2", north2="walls_garden_uk_01_3",
                         nw="walls_garden_uk_01_4", post="walls_garden_uk_01_5"),
    "uk_brick_tall": dict(west1="walls_garden_uk_01_8", west2="walls_garden_uk_01_9",
                          north1="walls_garden_uk_01_10", north2="walls_garden_uk_01_11",
                          nw="walls_garden_uk_01_12", post="walls_garden_uk_01_13"),
    # An old town house's front: black railings on a brick dwarf wall, a brick pier at a run's end
    # and beside its gate (asset_creator/Tile_creator/src/uk_railings.py, 2026-11-16: Church
    # Street, Alton; plots2 gives it to old houses' fronts in town).
    "uk_brick_railing": dict(west1="walls_garden_uk_02_0", west2="walls_garden_uk_02_1",
                             north1="walls_garden_uk_02_2", north2="walls_garden_uk_02_3",
                             nw="walls_garden_uk_02_4", post="walls_garden_uk_02_5"),
    # Hedges, as boundary pieces rather than bushes on the vegetation map:
    # vanilla's clipped hedge (vegetation_ornamental_01), tall and low, in
    # the order north, west, corner, end.
    "hedge_tall": dict(west1="vegetation_ornamental_01_001", west2="vegetation_ornamental_01_001",
                       north1="vegetation_ornamental_01_000", north2="vegetation_ornamental_01_000",
                       nw="vegetation_ornamental_01_002", post="vegetation_ornamental_01_003"),
    "hedge_low": dict(west1="vegetation_ornamental_01_005", west2="vegetation_ornamental_01_005",
                      north1="vegetation_ornamental_01_004", north2="vegetation_ornamental_01_004",
                      nw="vegetation_ornamental_01_006", post="vegetation_ornamental_01_007"),
    # English fences from the KnoxMap UK tile pack (asset_creator/Tile_creator/src/uk_fences.py,
    # 2026-10-28): 1.8 m close-board and waney-lap panels, a 0.95 m white picket, a 1.0 m
    # close-board - solid
    # posts, gravel boards and caps; the second of a pair has no post (a post every 2 m).
    **{st: dict(west1=f"fences_uk_01_{b}", west2=f"fences_uk_01_{b + 1}", north1=f"fences_uk_01_{b + 2}",
                north2=f"fences_uk_01_{b + 3}", nw=f"fences_uk_01_{b + 4}", post=f"fences_uk_01_{b + 5}")
       for st, b in (("uk_closeboard", 0), ("uk_lap", 8), ("uk_picket", 16), ("uk_closeboard_low", 24))},
}
# English field hedges and the stock fence (KnoxMap UK, asset_creator/Tile_creator/src/
# countryside.py), laid by Building_types/src/ground/hedgerows.py (source=hedgerows): per hedge
# style 16 slots of countryside_hedges_uk_01 - west1, west2, north1, north2, nw, post, then a run's
# rounded last square (west_end: its south end, north_end: its east end) and first (west_start:
# its north end, north_start: its west end), laid where a run stops; the stock fence from
# countryside_furniture_uk_01 (the second of a pair without its post).
HEDGE_SHEET = "countryside_hedges_uk_01"
HEDGE_STYLES = ["field_tall", "field_low", "flailed", "gappy", "holly", "bank"]     # countryside.STRAIGHT_STYLES
HEDGE_PIECES = ["west1", "west2", "north1", "north2", "nw", "post", "west_end", "north_end", "west_start", "north_start"]
HEDGE_SLOTS = 16
STYLES.update({st: {k: f"{HEDGE_SHEET}_{i * HEDGE_SLOTS + j}" for j, k in enumerate(HEDGE_PIECES)}
               for i, st in enumerate(HEDGE_STYLES)})
STYLES["stock"] = dict(west1="countryside_furniture_uk_01_0", west2="countryside_furniture_uk_01_1",
                       north1="countryside_furniture_uk_01_2", north2="countryside_furniture_uk_01_3",
                       nw="countryside_furniture_uk_01_4", post="countryside_furniture_uk_01_5")
# A brick wall this tall (metres, its height= tag) or more is the high one.
BRICK_TALL_M = 1.6

# Which of a pair is the taller, and the height in metres at which a fence
# becomes it. OSM fence heights are mostly 0.9 to 2.4; the game's short
# fences are waist high and its tall ones are over your head.
TALLER = {
    "short_wooden": ("tall_wooden", 1.4),
    "short_chainlink": ("tall_chainlink", 1.7),
    "black_metal": ("tall_metal", 1.7),
    "short_picket": ("white_picket", 1.0),
}
SHORTER = {tall: short for short, (tall, _m) in TALLER.items()}


def height_m(tags: dict) -> float | None:
    """A fence's height in metres, from however the mapper wrote it.

    "2", "2 m", "2.5m" and "6'" all occur; anything else is no answer rather
    than a guess.
    """
    raw = str(tags.get("height") or tags.get("est_height") or "").strip().lower()
    if not raw:
        return None
    if "'" in raw or "ft" in raw:
        feet = raw.replace("ft", "").split("'")[0].strip()
        try:
            return float(feet) * 0.3048
        except ValueError:
            return None
    for suffix in (" m", "m", " metres", " meters"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)].strip()
            break
    try:
        metres = float(raw.replace(",", "."))
    except ValueError:
        return None
    return metres if 0.2 <= metres <= 12.0 else None


def by_height(style: str, metres: float | None) -> str:
    """The same fence at the height the mapper gave it."""
    if metres is None:
        return style
    short = SHORTER.get(style, style)
    taller, at = TALLER.get(short, (None, 0.0))
    if taller is None:
        return style
    return taller if metres >= at else short


# Gates, for the fences drawn round back yards: (west-edge tile, north-edge tile).
GATES = {
    "short_wooden": ("fixtures_doors_fences_01_004", "fixtures_doors_fences_01_005"),
    "tall_wooden": ("fixtures_doors_fences_01_012", "fixtures_doors_fences_01_013"),
    "white_picket": ("fixtures_doors_fences_01_008", "fixtures_doors_fences_01_009"),
    "short_chainlink": ("fixtures_doors_fences_01_016", "fixtures_doors_fences_01_017"),
    "black_metal": ("fixtures_doors_fences_01_000", "fixtures_doors_fences_01_001"),
    "uk_railing_gate": ("walls_garden_uk_02_8", "walls_garden_uk_02_9"),     # uk_railings.py: closed W, N
}
RAILING_PIER = "walls_garden_uk_02_5"      # a brick pier each side of a railing gate (uk_brick_railing)
# The UK boundaries' gates: vanilla has none for brick or hedges - an iron
# gate in a low front wall, a wooden one in a hedge or a tall wall.
UK_GATES = {"uk_brick_low": "black_metal", "hedge_low": "short_wooden",
            "uk_brick_tall": "tall_wooden", "hedge_tall": "tall_wooden",
            "uk_closeboard": "tall_wooden", "uk_lap": "tall_wooden", "uk_picket": "white_picket",
            "uk_closeboard_low": "short_wooden", "uk_brick_railing": "uk_railing_gate"}
# On a UK map with its UK assets on: vanilla's American garden fences -> ours (one of a
# pair by the line's place, so a street has both). The short wooden fence stays: in the
# country it is the field fence (UK_WAY_FOR).
UK_FENCE_FOR = {"tall_wooden": ("uk_closeboard", "uk_lap"), "white_picket": ("uk_picket",),
                "short_picket": ("uk_picket",)}
# On a KnoxMap UK map, the way through a boundary OSM maps as a point
# (barrier=...), in a hedge or rural fence (UK_WAY_FOR): ours (asset_creator
# streetscape.py, countryside_uk_01), each (west-edge tile, north-edge tile).
# One with no boundary near (a gate across an unfenced track) stands nowhere:
# alone in a field it is a gate to nothing. A field gate
# opens (vanilla's fence gate's door, four sprites as its) and is climbed; a
# stile is climbed; a kissing gate is walked through. A cattle grid, a lift
# gate or an entrance stays a gap.
UK_WAYS = {"gate": ("countryside_uk_01_0", "countryside_uk_01_1"),
           "swing_gate": ("countryside_uk_01_0", "countryside_uk_01_1"),
           "metal_gate": ("countryside_uk_01_4", "countryside_uk_01_5"),
           "stile": ("countryside_uk_01_8", "countryside_uk_01_9"),
           "kissing_gate": ("countryside_uk_01_10", "countryside_uk_01_11"),
           # a track's galvanised five-bar standing open (hedgerows.py, by a seeded rule)
           "metal_gate_open": ("countryside_uk_01_6", "countryside_uk_01_7")}
METAL_SHARE = 3          # one field gate in this many galvanised (by its place), the rest timber
# What goes through a boundary by its style (user, 2026-10-14: a gate must
# suit what it stands in): a hedge or a rural timber fence takes ours, by the
# OSM kind ("field"); a garden or town boundary its own kind of gate (a GATES
# style), whatever OSM calls it - an iron gate in a low brick wall, a timber
# door in a tall wall or fence; a stile only where ours goes. A style with no
# gate here keeps its line whole: no gap, no misfit gate.
UK_WAY_FOR = {"hedge_low": "field", "hedge_tall": "field", "short_wooden": "field",
              "uk_brick_low": "black_metal", "uk_brick_tall": "tall_wooden", "tall_wooden": "tall_wooden",
              "white_picket": "white_picket", "short_chainlink": "short_chainlink", "black_metal": "black_metal",
              "uk_closeboard": "tall_wooden", "uk_lap": "tall_wooden", "uk_picket": "white_picket",
              "uk_closeboard_low": "short_wooden", "uk_brick_railing": "uk_railing_gate",
              "stock": "field", **{st: "field" for st in HEDGE_STYLES}}


def uk_fence(style: str, pts) -> str:
    """On a UK map: vanilla's garden fence `style` as ours (UK_FENCE_FOR), the pair's one by
    the line's first point; any other style as it is."""
    pair = UK_FENCE_FOR.get(style)
    if not pair:
        return style
    x, y = pts[0]
    return pair[(int(x) * 7 + int(y) * 13) % len(pair)]


def _tile(n) -> str:
    """A Fences.txt style's piece number, or a whole tile name as it is."""
    return n if isinstance(n, str) else f"fencing_01_{n:03d}"


# Land uses that are fenced off in real life, and their smallest size in
# tiles - a hundred-tile "base" is a war memorial, not a barracks.
FENCED_SITES = {"military": 400}


def _fenced_sites(areas) -> list:
    """The land-use polygons that get a fence of their own."""
    out = []
    for shape, props in getattr(areas, "_items", []) or ():
        least = FENCED_SITES.get((props.get("category") or ""))
        if least is None or shape.is_empty or shape.area < least:
            continue
        if getattr(shape, "exterior", None) is not None:
            out.append(shape)
    return out


def _mapped_lines(runs: list[list]):
    """The fences somebody put there, as one geometry to ask about."""
    if not runs:
        return None
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    kept = [LineString(pts) for pts in runs if len(pts) >= 2]
    return unary_union(kept) if kept else None


def _crosses(pts: list, drawn) -> bool:
    """Whether this run of fence meets one that was mapped or drawn."""
    if drawn is None or len(pts) < 2:
        return False
    from shapely.geometry import LineString

    try:
        return LineString(pts).intersects(drawn)
    except Exception:          # noqa: BLE001 - a line that is not a line
        return False


def style_for(tags: dict, area: str | None) -> str:
    """Which fence a line gets: from its own tags first, its surroundings next.

    Where the mapper gave a height, that decides between the short and the
    tall version of the fence they asked for - the game has both of most of
    them, and two-metre metal bars used to come out as the waist-high railing.
    """
    if tags.get("knox_style") in STYLES:
        # Chosen already, by whoever drew the line (a regional data step).
        return tags["knox_style"]
    barrier = tags.get("barrier")
    material = (tags.get("material") or tags.get("wall") or "").lower()
    if barrier in {"wall", "retaining_wall", "city_wall"} and material in {"brick", "masonry", "stone", "flint"}:
        try:
            tall = float(str(tags.get("height") or 0).split()[0]) >= BRICK_TALL_M
        except ValueError:
            tall = False
        # The brick pieces are house walls - a storey high, or a third of one
        # - not garden walls; hedges stand in until there are proper ones.
        return "hedge_tall" if tall else "hedge_low"
    if barrier in {"wall", "retaining_wall", "city_wall"}:
        return "tall_concrete"
    metres = height_m(tags)
    kind = (tags.get("fence_type") or tags.get("material") or "").lower()
    if kind in {"chain_link", "chain", "mesh"}:
        if metres is not None:
            return by_height("short_chainlink", metres)
        return "tall_chainlink" if area in {"industrial", "military"} else "short_chainlink"
    if kind in {"wood", "wooden", "split_rail", "board", "panel"}:
        return by_height("tall_wooden", metres)
    if kind in {"picket", "pales"}:
        return by_height("white_picket", metres)
    if kind in {"metal", "railing", "metal_bars", "bars", "iron", "steel"}:
        return by_height("black_metal", metres)
    if kind in {"barbed_wire", "electric", "wire"}:
        return "cattle"
    if kind in {"concrete", "brick", "stone", "masonry"}:
        return "tall_concrete"
    return by_height({
        "industrial": "tall_chainlink", "military": "tall_chainlink",
        "schoolyard": "short_chainlink", "sports": "short_chainlink",
        "residential": "tall_wooden", "cemetery": "black_metal",
        "worship_grounds": "black_metal", "hospital_grounds": "black_metal",
    }.get(area or "", "short_wooden"), metres)


# Boundaries along angled roads (KnoxMap UK, user 2026-10-12): the game has
# only west and north edges, so a garden front along a 45-degree or 2:1 street
# is a staircase. Where a run of edges steps regularly (DIAG_MIN_MOVES or
# more), the staircase stays as invisible pieces with the style's collision,
# and pictures of the boundary are laid along the straight line through its
# down the middle of the staircase (user, 2026-10-12: through its corners
# the picture stood up to 0.7 of a square off the collision; down the middle
# at most a third), from the UK tile pack's sheet (asset_creator/
# Tile_creator/src/diag_walls.py): per style 24 slots, 0-13 a picture per way
# such a line crosses a square (DIAG_CUTS), 16-18 invisible west, north, both. Only on maps with a regional.json (our
# UK maps, which ship the pack).
# KnoxMap UK's own walls -> vanilla's, for a map with its UK assets off (assets_uk.py)
VANILLA_FOR = {"uk_brick_low": "brick_low", "uk_brick_tall": "brick_tall", "uk_brick_railing": "black_metal",
               "uk_closeboard": "tall_wooden", "uk_lap": "tall_wooden", "uk_picket": "white_picket",
               "uk_closeboard_low": "short_wooden", "stock": "cattle",
               "field_tall": "hedge_tall", "holly": "hedge_tall", "bank": "hedge_tall",
               "field_low": "hedge_low", "flailed": "hedge_low", "gappy": "hedge_low"}

DIAG_SHEET = "boundaries_diag_uk_01"
DIAG_STYLES = ["uk_brick_low", "uk_brick_tall", "hedge_low", "hedge_tall",
               "short_wooden", "tall_wooden", "black_metal",
               "uk_closeboard", "uk_lap", "uk_picket", "uk_closeboard_low"]   # (diag_walls.py's STYLE_ORDER)
DIAG_CUTS = [((0, 1), (1, 0)), ((0, 0), (1, 1)),
             ((0, 1), (1, .5)), ((0, .5), (1, 0)), ((0, 0), (1, .5)), ((0, .5), (1, 1)),
             ((0, 1), (.5, 0)), ((.5, 1), (1, 0)), ((0, 0), (.5, 1)), ((.5, 0), (1, 1)),
             ((.5, 0), (0, .5)), ((1, .5), (.5, 1)), ((.5, 0), (1, .5)), ((0, .5), (.5, 1))]
DIAG_SLOTS, DIAG_INVISIBLE = 24, 16       # slots a style; its invisible W, N, NW from here
DIAG_MIN_MOVES = 4
DIAG_GAP = 3                               # steps of a path or gate a front is joined across
# The field hedges' angled pieces (countryside_hedges_uk_02): diag_walls' 24-slot layout, a block
# a and a block b per style (the same cut one step on along the line: laid in turn, they halve the
# repeat); a hedge style with no angled pieces of its own takes the nearest's.
HEDGE_DIAG_SHEET = "countryside_hedges_uk_02"
HEDGE_DIAG_STYLES = ["field_tall", "field_low"]                    # countryside.DIAG_STYLES
HEDGE_DIAG_FOR = {"field_tall": "field_tall", "field_low": "field_low", "flailed": "field_low", "gappy": "field_low",
                  "holly": "field_tall", "bank": "field_tall"}
# The stock fence's angled pieces (countryside_fences_uk_02): block a (with a post) and block b
# (none), each diag_walls' 24-slot layout, laid a, b, a... square by square along a line.
STOCK_DIAG_SHEET = "countryside_fences_uk_02"
# A style with no angled pieces of its own laid as one that has: the railings' angled runs as the
# low brick wall (an angled railing would need its own sheet).
DIAG_AS = {"uk_brick_railing": "uk_brick_low"}
ANGLED = set(DIAG_STYLES) | set(HEDGE_DIAG_FOR) | {"stock"} | set(DIAG_AS)   # styles laid as angled lines


def _diag_tile(style: str, slot: int, variant: int = 0) -> str:
    if style == "stock":
        return f"{STOCK_DIAG_SHEET}_{(variant % 2) * DIAG_SLOTS + slot}"
    if style in HEDGE_DIAG_FOR:
        block = HEDGE_DIAG_STYLES.index(HEDGE_DIAG_FOR[style]) * 2 + variant % 2
        return f"{HEDGE_DIAG_SHEET}_{block * DIAG_SLOTS + slot}"
    return f"{DIAG_SHEET}_{DIAG_STYLES.index(DIAG_AS.get(style, style)) * DIAG_SLOTS + slot}"


def is_invisible(tile: str) -> bool:
    """An angled boundary's invisible collision piece (its staircase), of either sheet."""
    for sheet in (DIAG_SHEET, HEDGE_DIAG_SHEET, STOCK_DIAG_SHEET):
        if tile.startswith(sheet + "_"):
            return int(tile.rsplit("_", 1)[1]) % DIAG_SLOTS >= DIAG_INVISIBLE
    return False


def _hedge_piece(style: str, x: int, y: int, side: str, squares: dict, ways=()) -> str:
    """A field hedge's straight piece on a square's W or N edge: the rounded end or start
    where its run stops (no boundary carries on from that corner, or a way through - `ways`,
    the squares a gate or stile takes: its neighbours rounded off, so the hedge does not
    hide it), a post alone, else the pair by its place."""
    def has(sq, sd):
        return sd in squares.get(sq, {}) and sq not in ways
    if side == "W":
        top = has((x, y - 1), "W") or has((x, y), "N") or has((x - 1, y), "N")
        bottom = has((x, y + 1), "W") or has((x, y + 1), "N") or has((x - 1, y + 1), "N")
        key = "post" if not (top or bottom) else "west_end" if not bottom else "west_start" if not top else \
            ("west1" if y % 2 == 0 else "west2")
    else:
        west = has((x - 1, y), "N") or has((x, y), "W") or has((x, y - 1), "W")
        east = has((x + 1, y), "N") or has((x + 1, y), "W") or has((x + 1, y - 1), "W")
        key = "post" if not (west or east) else "north_end" if not east else "north_start" if not west else \
            ("north1" if x % 2 == 0 else "north2")
    return _tile(STYLES[style][key])


def _cut_slot(p0, p1) -> int | None:
    """Which picture a line from p0 to p1 (square-local) is, either way round."""
    a = (round(p0[0] * 2) / 2, round(p0[1] * 2) / 2)
    b = (round(p1[0] * 2) / 2, round(p1[1] * 2) / 2)
    for i, (c, d) in enumerate(DIAG_CUTS):
        if (a, b) in ((c, d), (d, c)):
            return i
    return None


def _staircase_runs(moves: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(start, end) move ranges stepping as a 45-degree (A B A B) or 2:1
    (A A B A A B) staircase, the longest from each start, at least DIAG_MIN_MOVES."""
    runs, i = [], 0
    while i < len(moves):
        best = i
        for period in (2, 3):
            pat = moves[i:i + period]
            if len(pat) < period or len({abs(m[0]) for m in pat}) < 2:
                continue                                   # needs both axes
            if period == 3 and len(set(pat)) != 2:
                continue
            j = i
            while j < len(moves) and moves[j] == pat[(j - i) % period]:
                j += 1
            # Whole repeats only: a run ending part-way through its pattern
            # gave a line off the 45-degree and 2:1 angles (4 across to 10
            # down), drawn askew to the road (user, 2026-10-12).
            j = i + (j - i) // period * period
            if j - i >= DIAG_MIN_MOVES and j > best:
                best = j
        if best > i:
            runs.append((i, best))
            i = best
        else:
            i += 1
    return runs


def diagonal_lines(edges: dict, styles=None) -> list:
    """The straight lines angled boundaries are drawn along: for each regular
    staircase of edges of one style (A B A B or A A B, DIAG_MIN_MOVES moves or
    more), (style, a, b, edge keys, gap step midpoints, wall step midpoints) -
    a and b the ends of the line down the staircase's middle, in tile
    coordinates."""
    styles = list(ANGLED) if styles is None else styles
    seg = {}                                           # (style, vertex) -> [(other vertex, (square, side))]
    for (x, y), sides in edges.items():
        for side, style in sides.items():
            if style not in styles:
                continue
            a, b = ((x, y), (x, y + 1)) if side == "W" else ((x, y), (x + 1, y))
            seg.setdefault((style, a), []).append((b, ((x, y), side)))
            seg.setdefault((style, b), []).append((a, ((x, y), side)))
    # Pieces of one front broken by garden paths and gates (a gap of up to
    # DIAG_GAP steps) are bridged by stand-in edges, so the front is found as
    # one staircase (user, 2026-10-12: two- and three-step pieces between
    # paths were left zig-zagging); the stand-ins are no wall - the gaps stay.
    ends, piece_of = {}, {}
    for key in seg:                                    # each vertex's piece (its connected run of edges)
        if key in piece_of:
            continue
        stack, piece_of[key] = [key], key
        while stack:
            st, v = stack.pop()
            for w, _e in seg[(st, v)]:
                if (st, w) not in piece_of:
                    piece_of[(st, w)] = key
                    stack.append((st, w))
    for (style, v), links in seg.items():
        if len(links) == 1:
            ends.setdefault(style, []).append(v)
    for style, vs in ends.items():
        taken = set()
        for p in vs:
            if p in taken:
                continue
            cands = [q for q in vs if q != p and q not in taken and 1 <= abs(q[0] - p[0]) + abs(q[1] - p[1]) <= DIAG_GAP
                     and piece_of[(style, q)] != piece_of[(style, p)]
                     and q[0] != p[0] and q[1] != p[1]]           # a gap in a straight run is no staircase
            if not cands:
                continue
            q = min(cands, key=lambda q: abs(q[0] - p[0]) + abs(q[1] - p[1]))
            o = seg[(style, p)][0][0]
            came_x = o[1] == p[1]                       # p's own last step was along x
            sx = 1 if q[0] > p[0] else -1
            sy = 1 if q[1] > p[1] else -1
            path, v = [p], p
            order = ("y", "x") if came_x else ("x", "y")
            while v != q:                               # alternate axes, starting on the other one
                for ax in order + order:
                    if ax == "x" and v[0] != q[0]:
                        v = (v[0] + sx, v[1])
                        break
                    if ax == "y" and v[1] != q[1]:
                        v = (v[0], v[1] + sy)
                        break
                order = order[::-1]
                path.append(v)
            if any((style, w) in seg for w in path[1:-1]):
                continue                                # through another boundary
            for u, w in zip(path, path[1:]):
                sq, side = ((min(u[0], w[0]), u[1]), "N") if u[1] == w[1] else ((u[0], min(u[1], w[1])), "W")
                key = (sq, side, "gap")
                seg.setdefault((style, u), []).append((w, key))
                seg.setdefault((style, w), []).append((u, key))
            taken.update((p, q))
    lines, used = [], set()
    # Chains are walked from their ends (a vertex without exactly two links);
    # then any ring left (a plot fenced all round in one style: every vertex
    # has two) from any of its vertices.
    starts = [(k, links) for k, links in seg.items() if len(links) != 2] +         [(k, links) for k, links in seg.items() if len(links) == 2]
    for (style, start), links in starts:
        if (len(links) == 2 and any(e in used for _o, e in links)) or all(e in used for _o, e in links):
            continue
        for first in links:
            if first[1] in used:
                continue
            chain, keys, v, nxt = [start], [], start, first
            while nxt and nxt[1] not in used:
                used.add(nxt[1])
                keys.append(nxt[1])
                v = nxt[0]
                chain.append(v)
                ahead = [l for l in seg.get((style, v), []) if l[1] not in used]
                nxt = ahead[0] if len(seg.get((style, v), [])) == 2 and ahead else None
            moves = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(chain, chain[1:])]
            for i, j in _staircase_runs(moves):
                pts = chain[i:j + 1]
                dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
                level = [dx * p[1] - dy * p[0] for p in pts]          # which parallel line each corner is on
                size = math.hypot(dx, dy)
                n = (dy / size, -dx / size)                         # level falls by `size` a unit along n
                mid = (min(level) + max(level)) / 2                 # the line down the staircase's middle
                a, b = [(p[0] + n[0] * (lv - mid) / size, p[1] + n[1] * (lv - mid) / size)
                        for p, lv in ((pts[0], level[0]), (pts[-1], level[-1]))]
                run = keys[i:j]
                gaps = [((chain[i + k][0] + chain[i + k + 1][0]) / 2, (chain[i + k][1] + chain[i + k + 1][1]) / 2)
                        for k, key in enumerate(run) if len(key) == 3]
                real = [((chain[i + k][0] + chain[i + k + 1][0]) / 2, (chain[i + k][1] + chain[i + k + 1][1]) / 2)
                        for k, key in enumerate(run) if len(key) == 2]
                if real:
                    lines.append((style, a, b, [k for k in run if len(k) == 2], gaps, real))
    return lines


def line_squares(a, b):
    """Each square the line a-b crosses and the part of the line in it,
    square-local: [((x, y), p0, p1)]."""
    lo_x, hi_x = math.floor(min(a[0], b[0])), math.ceil(max(a[0], b[0]))
    lo_y, hi_y = math.floor(min(a[1], b[1])), math.ceil(max(a[1], b[1]))
    cuts = sorted({0.0, 1.0}
                  | {(k - a[0]) / (b[0] - a[0]) for k in range(lo_x, hi_x + 1)
                     if b[0] != a[0] and 0 < (k - a[0]) / (b[0] - a[0]) < 1}
                  | {(k - a[1]) / (b[1] - a[1]) for k in range(lo_y, hi_y + 1)
                     if b[1] != a[1] and 0 < (k - a[1]) / (b[1] - a[1]) < 1})
    out = []
    for t0, t1 in zip(cuts, cuts[1:]):
        if t1 - t0 < 1e-6:
            continue
        p0 = (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0)
        p1 = (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)
        sx, sy = math.floor((p0[0] + p1[0]) / 2), math.floor((p0[1] + p1[1]) / 2)
        out.append(((sx, sy), (p0[0] - sx, p0[1] - sy), (p1[0] - sx, p1[1] - sy)))
    return out


def _diagonals(edges: dict, map_w: int, map_h: int, given: list | None = None) -> tuple[dict, set]:
    """Pictures along the regular staircases of edges in DIAG_STYLES:
    ({(x, y): tile} for the second layer, {((x, y), side)} edges they stand
    for), each on its own line - a plot line is on the street's edge, and the
    wall stands there (user, 2026-10-14). (Until then a wall with the street
    on the viewer's side was moved a square towards it, picture and collision
    together, as asked on 2026-10-12 when fronts were found staircases off
    the street's line; on plots2's exact lines that put 28-38% of Alton's
    angled fronts 0.7-0.9 of a square onto the pavement.)"""
    pictures, covered = {}, set()
    # Lines given exactly (plot lines), then the staircases found among the
    # rest of the edges.
    taken = {k for line in (given or []) for k in line[3]}
    rest: dict = {}
    for sq, sides in edges.items():
        for side, style in sides.items():
            if (sq, side) not in taken:
                rest.setdefault(sq, {})[side] = style
    for style, a, b, keys, gaps, real in list(given or []) + diagonal_lines(rest):
        # Onto the lattice the pictures are drawn for (lines through tile
        # corners and edge middles): the staircase's middle can sit a quarter
        # square off it, and then every other square's cut has no picture
        # (seen as a dashed wall, 2026-10-12). Both ends moved alike.
        off = (round(a[0] * 2) / 2 - a[0], round(a[1] * 2) / 2 - a[1])
        a2 = (a[0] + off[0], a[1] + off[1])
        b2 = (b[0] + off[0], b[1] + off[1])
        placed = 0
        seen = collections.Counter()                      # each cut's turn along the line (a, b, a...)
        for (sx, sy), p0, p1 in line_squares(a2, b2):
            slot = _cut_slot(p0, p1)
            if slot is None or not (0 <= sx < map_w and 0 <= sy < map_h):
                continue
            if gaps:                                      # nearest step a gap: no picture (the path's way through)
                mx, my = sx + (p0[0] + p1[0]) / 2, sy + (p0[1] + p1[1]) / 2
                near = lambda pts: min((px - mx) ** 2 + (py - my) ** 2 for px, py in pts)  # noqa: E731
                if not real or near(gaps) < near(real):       # (a line all mouths: no picture)
                    continue
            # a hedge's a and b by each cut's turn; the stock fence's square by square (its posts)
            pictures[(sx, sy)] = _diag_tile(style, slot, placed if style == "stock" else seen[slot])
            seen[slot] += 1
            placed += 1
        if placed:
            covered.update(keys)
    return pictures, covered


def _stock_lanes(out_dir: str, map_name: str, width: int, height: int, tarmac, street, building_at) -> dict:
    """The paving Build laid inside a stocked field's ring (hedgerows.py, <map>_stock_fields.npz):
    a drive or yard across a pasture, fenced off as a lane - stock fence on each edge between it
    and the field - with one galvanised gate from each piece of it into the field. {"edges":
    [(square, side)], "gates": [(square, side)]}."""
    import numpy as np
    from scipy import ndimage

    out = {"edges": [], "gates": []}
    path = os.path.join(out_dir, f"{map_name}_stock_fields.npz")
    if not os.path.exists(path) or (tarmac is None and street is None):
        return out
    with np.load(path) as z:
        inside = z["inside"][:height, :width]
    paved = np.zeros((height, width), bool)
    for m in (tarmac, street):
        if m is not None and m.shape == paved.shape:
            paved |= m
    lane = paved & (inside > 0)
    if not lane.any():
        return out
    field = (inside > 0) & ~lane
    lab, n = ndimage.label(lane)
    per = {}
    for (dx, dy, side, own) in ((-1, 0, "W", 0), (0, -1, "N", 0), (1, 0, "W", 1), (0, 1, "N", 1)):
        ys, xs = np.nonzero(lane)
        nx, ny = xs + dx, ys + dy
        ok = (nx >= 0) & (ny >= 0) & (nx < width) & (ny < height)
        xs, ys, nx, ny = xs[ok], ys[ok], nx[ok], ny[ok]
        hit = field[ny, nx]
        for x, y, ax, ay in zip(xs[hit], ys[hit], nx[hit], ny[hit]):
            sq = (int(ax), int(ay)) if own else (int(x), int(y))      # the edge's own square (W / N of it)
            other = (sq[0] - 1, sq[1]) if side == "W" else (sq[0], sq[1] - 1)
            if building_at(*sq) or building_at(*other):
                continue
            out["edges"].append((sq, side))
            per.setdefault(int(lab[y, x]), []).append((sq, side))
    for _comp, edges in sorted(per.items()):
        out["gates"].append(edges[len(edges) // 2])
    return out


def _hedge_nogo(out_dir: str, map_name: str, width: int, height: int, tarmac, street):
    """Squares no field hedge touches (the street as Build has it): road and pavement from the
    ground, and the road graph's verge, pavement, parking and paved surfaces (roadside.npz)."""
    import numpy as np

    out = np.zeros((height, width), dtype=bool)
    for m in (tarmac, street):
        if m is not None and m.shape == out.shape:
            out |= m
    rs = os.path.join(out_dir, f"{map_name}_roadside.npz")
    if os.path.exists(rs):
        with np.load(rs) as z:
            for k in ("verge", "pavement", "parking", "surface"):
                if k in z.files:
                    a = z[k][:height, :width].astype(bool)
                    out[:a.shape[0], :a.shape[1]] |= a
    return out


def _hedge_clear(pts, nogo) -> list:
    """A field hedge's line (tile corners) without the steps that touch `nogo` squares: the
    pieces left, each still on tile corners (its angled stretches whole steps: 45 degrees, 2:1)."""
    h, w = nogo.shape
    steps = []
    for p, q in zip(pts, pts[1:]):
        p = (int(round(p[0])), int(round(p[1])))
        q = (int(round(q[0])), int(round(q[1])))
        d = (q[0] - p[0], q[1] - p[1])
        if d == (0, 0):
            continue
        g = math.gcd(abs(d[0]), abs(d[1]))
        u = (d[0] // g, d[1] // g)
        if sorted((abs(u[0]), abs(u[1]))) not in ([0, 1], [1, 1], [1, 2]):
            walk = _grid_path([p, q])
            steps += list(zip(walk, walk[1:]))
            continue
        steps += [((p[0] + u[0] * k, p[1] + u[1] * k), (p[0] + u[0] * (k + 1), p[1] + u[1] * (k + 1))) for k in range(g)]

    def bad(a, b):
        walk = [a, b] if abs(b[0] - a[0]) + abs(b[1] - a[1]) == 1 else _grid_path([a, b])
        for u, v in zip(walk, walk[1:]):
            if u[1] == v[1]:
                x, y = min(u[0], v[0]), u[1]
                sq = ((x, y), (x, y - 1))
            else:
                x, y = u[0], min(u[1], v[1])
                sq = ((x, y), (x - 1, y))
            if any(0 <= sx < w and 0 <= sy < h and nogo[sy, sx] for sx, sy in sq):
                return True
        return False
    out, cur = [], []
    for a, b in steps:
        if bad(a, b):
            if len(cur) >= 2:
                out.append(cur)
            cur = []
            continue
        if not cur:
            cur = [a]
        cur.append(b)
    if len(cur) >= 2:
        out.append(cur)
    merged = []
    for piece in out:                                  # collinear steps back into segments
        m = [piece[0]]
        for q in piece[1:]:
            if len(m) >= 2:
                a, b = m[-2], m[-1]
                if (b[0] - a[0]) * (q[1] - b[1]) == (b[1] - a[1]) * (q[0] - b[0]) and \
                        (b[0] - a[0]) * (q[0] - b[0]) + (b[1] - a[1]) * (q[1] - b[1]) > 0:
                    m[-1] = q
                    continue
            m.append(q)
        merged.append(m)
    return merged


def _grid_path(points: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """A polyline as a walk along tile corners, one grid step at a time.

    Diagonal runs become staircases along tile edges - a fence can only stand
    on an edge - choosing at each corner the step that keeps closer to the
    real line.
    """
    path: list[tuple[int, int]] = []
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        steps = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) * 4)))
        for i in range(steps + 1):
            t = i / steps
            v = (int(round(ax + (bx - ax) * t)), int(round(ay + (by - ay) * t)))
            if not path:
                path.append(v)
                continue
            px, py = path[-1]
            if v == (px, py):
                continue
            if v[0] != px and v[1] != py:
                # Two corners apart diagonally: go through whichever of the two
                # in-between corners sits nearer the true line.
                opt1, opt2 = (v[0], py), (px, v[1])
                mx, my = ax + (bx - ax) * t, ay + (by - ay) * t
                mid = min((opt1, opt2), key=lambda o: math.hypot(o[0] - mx, o[1] - my))
                path.append(mid)
            path.append(v)
    return path


def _tarmac_mask(bmp_path: str, width: int, height: int):
    """True where the ground is a road, service lane or car park."""
    import numpy as np
    from generator import pz_colors as C

    from .bitmaps import read_rgb

    if not os.path.exists(bmp_path):
        return None
    ground = read_rgb(bmp_path)
    if ground.shape[:2] != (height, width):
        return None
    mask = np.zeros((height, width), dtype=bool)
    for colour in (C.LIGHT_ASPHALT, C.MEDIUM_ASPHALT, C.DARK_ASPHALT,
                   C.DARKEST_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE):
        same = ground[:, :, 0] == colour[0]
        same &= ground[:, :, 1] == colour[1]
        same &= ground[:, :, 2] == colour[2]
        mask |= same
    return mask


PAVEMENT_REACH = 4      # tiles from a road's tarmac that pale paving counts as its pavement


def _street_mask(bmp_path: str, width: int, height: int, tarmac):
    """True on road and pavement: the tarmac, and pale concrete within
    PAVEMENT_REACH of a road's (not a car park's) tarmac. Paving further off
    is a yard or a forecourt, where a fence may stand."""
    import numpy as np
    from scipy import ndimage
    from generator import pz_colors as C

    from .bitmaps import read_rgb

    if tarmac is None or not os.path.exists(bmp_path):
        return None
    ground = read_rgb(bmp_path)
    if ground.shape[:2] != (height, width):
        return None

    def colour(c):
        return (ground[:, :, 0] == c[0]) & (ground[:, :, 1] == c[1]) & (ground[:, :, 2] == c[2])

    road = np.zeros((height, width), dtype=bool)
    for c in (C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE):
        road |= colour(c)
    near = ndimage.binary_dilation(road, iterations=PAVEMENT_REACH) if road.any() else road
    return tarmac | (colour(C.PALE_CONCRETE) & near)


def _path_masks(bmp_path: str, width: int, height: int):
    """(footpath, anything a footpath carries on into, drive) masks of the ground."""
    import numpy as np
    from PIL import Image

    from generator import pz_colors as C

    if not os.path.exists(bmp_path):
        return None, None, None
    ground = np.asarray(Image.open(bmp_path).convert("RGB"))
    if ground.shape[:2] != (height, width):
        return None, None, None

    def match(colours):
        m = np.zeros((height, width), dtype=bool)
        for c in colours:
            m |= np.all(ground == c, axis=2)
        return m
    path = match((C.PAVING_STONE,))
    walk = path | match((C.PALE_CONCRETE, C.PAVING, C.LIGHT_ASPHALT, C.MEDIUM_ASPHALT,
                         C.DARK_ASPHALT, C.DARKEST_ASPHALT))
    return path, walk, match((C.DARK_ASPHALT,))


# How far either side of a gate or a crossing path the fence is looked at, in
# tiles: the fence line and the node or path it meets rarely land on the same
# tile once both are on the grid.
OPENING_REACH = 1


def _openings(out_dir: str, map_name: str, proj):
    """Where people get through a fence: gate nodes, and the paths that cross
    one. Points in tiles, with the paths as lines to be crossed with each
    fence where it is built, and each point's OSM barrier (gate, stile...)."""
    path = os.path.join(out_dir, f"{map_name}_fence_openings.geojson")
    feats = (knoxfiles.read(path, "the gates and paths through the fences",
                            default={}) or {}).get("features", [])
    if not feats:
        return [], [], []
    gates, paths, kinds = [], [], []
    for feat in feats:
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if geom.get("type") == "Point" and len(coords) == 2:
            gates.append(proj.to_px(coords[1], coords[0]))
            kinds.append((feat.get("properties") or {}).get("barrier") or "gate")
        elif (feat.get("properties") or {}).get("opening") == "road":
            continue        # upstream 1.8.7 lists the roads as well: ours are read from the ground
        elif geom.get("type") == "LineString" and len(coords) >= 2:
            paths.append([proj.to_px(lat, lon) for lon, lat in coords])
    return gates, paths, kinds


def _path_crossings(fence: list, paths) -> list:
    """Where a footpath or a track crosses this fence, in tiles."""
    if paths is None or len(fence) < 2:
        return []
    from shapely.geometry import LineString

    try:
        line = LineString(fence)
        hit = line.intersection(paths)
    except Exception:          # a fence that is not a line: nothing crosses it
        return []
    if hit.is_empty:
        return []
    out = []
    for part in getattr(hit, "geoms", [hit]):
        if part.geom_type == "Point":
            out.append((part.x, part.y))
        elif not part.is_empty:
            middle = part.centroid
            out.append((middle.x, middle.y))
    return out


WAYS_LAID: collections.Counter = collections.Counter()   # what each UK way through came to (Build reports it)


def _uk_way(kind: str, style: str, x: int, y: int, side: str, squares: dict) -> str | None:
    """The piece for OSM's way through (`kind`) in a boundary of `style` on a
    square's W or N edge (UK_WAY_FOR), or None to keep the boundary whole.
    Ours (a field gate - a third galvanised, by the square - stile or
    kissing gate) only with the same boundary running on beside it along
    the line on both sides, not at a corner or a loose end; a garden or town
    gate with its wall or fence on one side at least (by the house, the
    other side is often the house's wall), never standing alone (review,
    2026-10-14: a gate on a one-square stub of wall)."""
    use = UK_WAY_FOR.get(style)
    if use is None:
        return None
    along = ((x, y - 1), (x, y + 1)) if side == "W" else ((x - 1, y), (x + 1, y))
    runs = [side in squares.get(sq, {}) and squares[sq][side][0] == style for sq in along]
    if use != "field":
        return None if kind == "stile" or not any(runs) else GATES[use][0 if side == "W" else 1]
    if not all(runs):
        return None
    if kind in ("gate", "swing_gate") and (x * 7 + y * 13) % METAL_SHARE == 0:
        kind = "metal_gate"
    return UK_WAYS[kind][0 if side == "W" else 1]


FIELD_GATE_MAX = 2          # squares of field gate side by side in one opening, at most


def _field_gate_rows(gates: dict, squares: dict, lone_gates: dict) -> None:
    """Field gates (a stocked ring's, a hedge's across a track) as a gate hangs: an opening's
    gates side by side along the boundary are one gateway; wider than FIELD_GATE_MAX squares (a
    drive, a yard) it stands open, and so does one the boundary does not run on from at both ends
    (KnoxMap UK, user 2026-11-03: rows of three or four galvanised gates across a house's drive,
    with nothing either side). A lone gate (across a track in an angled hedge's opening) stands
    only with the boundary within two squares either side of it."""
    swing = ("gate", "swing_gate", "metal_gate", "metal_gate_open")
    field = {(sq, g[3]) for sq, g in gates.items()
             if isinstance(g, tuple) and len(g) > 3 and g[2] == "field" and g[1] in swing}
    seen: set = set()
    for sq, side in sorted(field):
        if (sq, side) in seen:
            continue
        step = (0, 1) if side == "W" else (1, 0)
        row = [sq]
        while ((row[-1][0] + step[0], row[-1][1] + step[1]), side) in field:
            row.append((row[-1][0] + step[0], row[-1][1] + step[1]))
        seen.update((s_, side) for s_ in row)
        ends = ((row[0][0] - step[0], row[0][1] - step[1]), (row[-1][0] + step[0], row[-1][1] + step[1]))
        held = all(side in squares.get(e, {}) for e in ends)
        if len(row) <= FIELD_GATE_MAX and held:
            continue
        for s_ in row:                                     # an open gateway
            gates.pop(s_, None)
            sides = squares.get(s_)
            if sides is not None:
                sides.pop(side, None)
                if not sides:
                    del squares[s_]
        WAYS_LAID["field gate rows left open"] += 1
    for (x, y) in list(lone_gates):
        near = [squares.get((x + d, y)) or squares.get((x, y + d)) for d in (-2, -1, 1, 2)]
        if not (any(near[:2]) and any(near[2:])):
            del lone_gates[(x, y)]
            WAYS_LAID["lone gates with no boundary by them"] += 1


def _way_through(openings: dict, gated: set, gates: dict,
                 at: tuple[int, int], style: str, uk_kinds: dict | None = None) -> bool:
    """Whether the fence is built on this tile at all.

    True builds it as usual, False leaves a hole. A gate node hangs one gate
    on the first tile of its opening the fence actually reaches and the fence
    carries on either side of it, so a gate is a gate and not a gateway; a
    fence the game has no gate for gets the hole instead.
    """
    mark = openings.get(at)
    if mark is None:
        return True
    if mark and uk_kinds is not None:         # a UK map: our way through, by its kind
        kind = uk_kinds.get(mark)
        if kind not in UK_WAYS:
            return False                      # a cattle grid, a lift gate: a gap
        if mark not in gated:
            gated.add(mark)
            gates[at] = ("uk", kind, mark)    # swapped for ours below
        return True
    if mark:                                  # a gate the mapper put there
        if style not in GATES:
            return False                      # no gate for this fence: a gap
        if mark not in gated:
            gated.add(mark)
            gates[at] = style                 # swapped for the gate below
        return True
    return False                              # a path through: a gap


# KnoxMap UK: a home its boundaries wall in from every way out (a rural house in its plot among
# fields, a door into a fenced yard): the cheapest walk to a way, a gate in each boundary it crosses.
WAY_OUT_FLOOD = 3000     # squares a door's open ground is flooded for a way before the full search
WAY_OUT_CROSS = 20       # a boundary crossed, in squares of walk (a gate where the gate piece can stand)
WAY_OUT_CROSS_HARD = 45  # one where it cannot (a corner, an angled line): an opening
WAY_OUT_MAX = 250        # no further than this (squares, crossings counted): left as it is


GATE_RUN_MAX = 6         # a garden mouth this wide or less gets one gate, the rest of it fenced
GATE_STEP = 2            # squares a gate may move along its line to a square it can stand on
GATE_PATHS: list = []    # squares a stepped gate's path jogs over: Build paints them paving (after the jobs)


def _step_gate(sq, side, squares, gates, path_mask, walkway, building_at, map_w, map_h) -> bool:
    """A garden path's gate that cannot stand on sq (a corner, a hidden side): moved up to GATE_STEP
    squares along the line to a square with that one straight side, opening onto the way out, the
    garden-side squares between it and the path's end clear of any other boundary. The gate is set,
    the path's jog added to GATE_PATHS, True; or False."""
    if path_mask is None or walkway is None:
        return False
    along = (1, 0) if side == "N" else (0, 1)
    back = (0, -1) if side == "N" else (-1, 0)           # the square on the other side of the edge
    other = (sq[0] + back[0], sq[1] + back[1])
    if not all(0 <= v[0] < map_w and 0 <= v[1] < map_h for v in (sq, other)):
        return False
    inside, outside = (sq, other) if path_mask[sq[1], sq[0]] else (other, sq)
    style = squares[sq][side][0]
    gate_as = UK_GATES.get(style, style)
    if gate_as not in GATES:
        return False
    for d in (1, -1, 2, -2)[:2 * GATE_STEP]:
        n = (sq[0] + along[0] * d, sq[1] + along[1] * d)
        if not (0 <= n[0] < map_w and 0 <= n[1] < map_h) or n in gates:
            continue
        ns = squares.get(n)
        if not ns or set(ns) != {side} or ns[side][1] or ns[side][0] != style:
            continue
        n_out = (outside[0] + along[0] * d, outside[1] + along[1] * d)
        if not (0 <= n_out[0] < map_w and 0 <= n_out[1] < map_h) or not walkway[n_out[1], n_out[0]]:
            continue
        # the jog: the garden-side squares from the path's end to the gate, no boundary across them
        sgn = 1 if d > 0 else -1
        jog = [(inside[0] + along[0] * k * sgn, inside[1] + along[1] * k * sgn) for k in range(1, abs(d) + 1)]
        ok, prev = True, inside
        for j in jog:
            if building_at(*j):
                ok = False
                break
            # the edge between prev and j: the W side of the eastern square, the N side of the southern
            e_sq, e_side = ((max(prev[0], j[0]), j[1]), "W") if along == (1, 0) else ((j[0], max(prev[1], j[1])), "N")
            if e_side in squares.get(e_sq, {}):
                ok = False
                break
            prev = j
        if not ok:
            continue
        gates[n] = gate_as
        GATE_PATHS.extend(jog)
        WAYS_LAID["garden gate stepped along its line"] += 1
        return True
    return False


def _ways_mask(bmp_path: str, plots_npz: str, width: int, height: int):
    """Where a walk out of a garden may end: road, pavement, lane, track or footpath, in no plot."""
    import numpy as np
    from PIL import Image

    from generator import pz_colors as C
    if not os.path.exists(bmp_path) or not os.path.exists(plots_npz):
        return None
    g = np.asarray(Image.open(bmp_path).convert("RGB"))
    if g.shape[:2] != (height, width):
        return None
    with np.load(plots_npz) as z:
        if "plot" not in z or z["plot"].shape != (height, width):
            return None
        free = z["plot"] == 0
    ways = np.zeros((height, width), bool)
    for c in (C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE, C.PALE_CONCRETE,
              C.DIRT, C.LIGHT_ASPHALT, C.PAVING):
        ways |= np.all(g == c, axis=2)
    return ways & free


def _ways_out(homes, squares, gates, overlay, building_at, ways, map_w, map_h) -> int:
    """Each home (its doors' outside squares) that reaches no way out without crossing a boundary:
    a gate in each boundary on its cheapest walk out (squares edited, gates added). Returns homes opened."""
    import heapq
    from collections import deque

    def blocked(x, y, nx, ny):
        """The side between two neighbouring squares: (square, side) if a boundary stands there, else None."""
        sq, side = ((max(x, nx), y), "W") if nx != x else ((x, max(y, ny)), "N")
        sides = squares.get(sq)
        if not sides or side not in sides or (sq in gates and len(sides) == 1):
            return None
        return sq, side

    opened = 0
    for doors in homes:
        starts = [(x, y) for x, y in doors if 0 <= x < map_w and 0 <= y < map_h]
        if not starts:
            continue
        seen, q, out = set(starts), deque(starts), False
        while q and len(seen) < WAY_OUT_FLOOD:
            x, y = q.popleft()
            if ways[y, x]:
                out = True
                break
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < map_w and 0 <= ny < map_h and (nx, ny) not in seen and not building_at(nx, ny) \
                        and blocked(x, y, nx, ny) is None:
                    seen.add((nx, ny))
                    q.append((nx, ny))
        if out:
            continue                                   # out already
        # (a big plot - a farmhouse's paddocks - fills the flood and still has no way: searched too)
        best = {s: 0 for s in starts}
        prev = {}
        heap = [(0, s) for s in starts]
        end = None
        while heap:
            c, (x, y) = heapq.heappop(heap)
            if c > best.get((x, y), 1e9) or c > WAY_OUT_MAX:
                continue
            if ways[y, x]:
                end = (x, y)
                break
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if not (0 <= nx < map_w and 0 <= ny < map_h) or building_at(nx, ny):
                    continue
                b = blocked(x, y, nx, ny)
                step = 1
                if b is not None:
                    sides = squares[b[0]]
                    step += WAY_OUT_CROSS if len(sides) == 1 and not sides[b[1]][1] else WAY_OUT_CROSS_HARD
                if c + step < best.get((nx, ny), 1e9):
                    best[(nx, ny)] = c + step
                    prev[(nx, ny)] = ((x, y), b)
                    heapq.heappush(heap, (c + step, (nx, ny)))
        if end is None:
            WAYS_LAID["home walled in, no way out found"] += 1
            continue
        node = end
        crossed = 0
        while node in prev:
            node, b = prev[node]
            if b is None:
                continue
            crossed += 1
            sq, side = b
            sides = squares[sq]
            style, hidden = sides[side]
            if len(sides) == 1 and not hidden and sq not in gates:
                if style in HEDGE_STYLES or style == "stock":
                    gates[sq] = ("uk", "gate", "field", side)
                    WAYS_LAID["home's way out: field gate"] += 1
                    continue
                gate_as = UK_GATES.get(style, style)
                if gate_as in GATES:
                    gates[sq] = gate_as
                    WAYS_LAID["home's way out: garden gate"] += 1
                    continue
            del sides[side]                            # a corner or an angled line: an opening
            if not sides:
                del squares[sq]
            overlay.pop(sq, None)
            WAYS_LAID["home's way out: opening"] += 1
        opened += bool(crossed)
    if opened:
        WAYS_LAID["homes walled in given a way out"] += opened
    return opened


def build_fences(out_dir: str, map_name: str, proj, occupied, areas,
                 bdir: str, extra: list | None = None,
                 keep_clear: set | None = None, diagonals: bool | None = None,
                 homes: list | None = None) -> tuple[list, int]:
    """Write one fence .tbx per map cell that has fences. Returns placements.

    `keep_clear` is a set of (x, y) tiles - the ground in front of each door - that no fence
    edge may touch: a fence across a doorway is a gap in the fence instead. `homes`: each home's
    doors' outside squares (KnoxMap UK: one walled in from every way gets a gate out, _ways_out)."""
    clear = keep_clear or ()
    GATE_PATHS.clear()
    from .world import Placement

    path = os.path.join(out_dir, f"{map_name}_fences.geojson")
    lines = (knoxfiles.read(path, "the fences", default={}) or {}).get("features", [])
    sites = _fenced_sites(areas)
    # Property boundaries drawn by a regional step (marked source=inspire or
    # source=plots) already fence every garden: the back-yard fences
    # knoxbuild/yards.py makes up would be a second set inside them.
    if any((ft.get("properties") or {}).get("source") in ("inspire", "plots") for ft in lines):
        extra = []
    if not lines and not extra and not sites:
        return [], 0

    map_h, map_w = occupied.shape

    def building_at(x: int, y: int) -> bool:
        return 0 <= x < map_w and 0 <= y < map_h and bool(occupied[y, x])

    # Mappers draw a fence as one line and put the gate in as a separate point,
    # so a schoolyard fence crosses its own driveway and a factory fence the
    # road into the works. Built as drawn, the fence walls the road off. An
    # edge with tarmac on both sides is a road crossing, and is left open; a
    # fence along the side of a car park has tarmac on one side only and stays.
    tarmac = _tarmac_mask(os.path.join(out_dir, f"{map_name}.bmp"), map_w, map_h)
    # And the footpaths knoxbuild/yards.py lays from front doors to the
    # pavement: a garden wall across one is a gate's worth left open, or the
    # front door is walled in.
    path_mask, walkway, drive = _path_masks(os.path.join(out_dir, f"{map_name}.bmp"), map_w, map_h)
    # Drives as plots2.py found and made them (a feature of their own, not a
    # colour): their mouths stay open.
    plots_npz = os.path.join(out_dir, f"{map_name}_plots.npz")
    if drive is not None and os.path.exists(plots_npz):
        import numpy as np
        with np.load(plots_npz) as z:
            if "drive" in z:
                d_ = z["drive"]
                drive[:min(map_h, d_.shape[0]), :min(map_w, d_.shape[1])] |= d_[:map_h, :map_w]

    # Nothing stands on the street (KnoxMap UK, user rule 2026-10-09): an
    # edge with road or pavement on both sides gets no fence, wall or hedge,
    # whichever step drew the line. Along the back of the pavement (street
    # one side only) a boundary stays.
    street = _street_mask(os.path.join(out_dir, f"{map_name}.bmp"), map_w, map_h, tarmac)

    def crossing(ax: int, ay: int, bx: int, by: int, ours: bool = False) -> bool:
        inside = (0 <= ax < map_w and 0 <= ay < map_h and
                  0 <= bx < map_w and 0 <= by < map_h)
        if not inside:
            return False
        # A plot's own boundary (plots2.py) is drawn on the street's exact
        # edge: an angled front's staircase runs through road and pavement
        # squares. Its edges with tarmac or street on both sides are only
        # held back (on_street), and dropped later unless they are part of an
        # angled front (2026-10-13 review: exempting plot lines from every
        # rule walled up 780 path and drive mouths).
        both_tarmac = tarmac is not None and bool(tarmac[ay, ax]) and bool(tarmac[by, bx])
        both_street = street is not None and bool(street[ay, ax]) and bool(street[by, bx])
        if (both_tarmac or both_street) and not ours:
            return True
        # Road tarmac both sides (neither a drive): a plot line along an
        # angled lane's edge squares, not a mouth. Taken for one by the rule
        # below, every other step of the staircase went and the front was
        # laid as separate panels (PLAN K "dashed angled fronts", 2026-10-13).
        if both_tarmac and not (drive is not None and (drive[ay, ax] or drive[by, bx])):
            return "held"
        # A path or a drive meeting the pavement or the road: the way in. A
        # garden path's (no tarmac either side) may get a gate (below).
        way_a = (path_mask is not None and path_mask[ay, ax]) or (tarmac is not None and tarmac[ay, ax])
        way_b = (path_mask is not None and path_mask[by, bx]) or (tarmac is not None and tarmac[by, bx])
        if walkway is not None and ((way_a and walkway[by, bx]) or (way_b and walkway[ay, ax])):
            on_foot = not (tarmac is not None and (tarmac[ay, ax] or tarmac[by, bx]))
            # KnoxMap UK: a garden path onto a lane or road (tarmac, not a drive) is a gate's way
            # too - a back gate onto the lane between two rows (265 left open, Alton 2026-11-10)
            if not on_foot and ours and path_mask is not None and (path_mask[ay, ax] or path_mask[by, bx]) \
                    and not (drive is not None and (drive[ay, ax] or drive[by, bx])):
                on_foot = True
            return "mouth" if on_foot else True
        return "held" if (both_tarmac or both_street) else False

    # (x, y) -> {"W": style, "N": style}
    edges: dict[tuple[int, int], dict[str, str]] = {}
    ends: dict[tuple[int, int], str] = {}
    held: set = set()                    # plot edges kept only if part of an angled front
    # Mapped fences, then the ones drawn round back yards (knoxbuild/yards.py),
    # which come as tile points with their style. Each carries whether it is a
    # fence somebody put there - mapped in OpenStreetMap or drawn in the
    # editor - or one made up here, because where the two meet the real one
    # wins.
    # KnoxMap UK: each also carries whether it is one of our plot lines (plots2.py,
    # source=plots: exact, laid as given) - a real one too, from the data, not a guess.
    todo: list[tuple[list, str, bool, bool]] = []
    for feat in lines:
        coords = feat.get("geometry", {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        props_ = feat.get("properties") or {}
        # A plot line carries its exact line in tiles (plots2.py): lon/lat back
        # came 0.01 tile off the lattice.
        pts = [tuple(p_) for p_ in props_["tiles"]] if props_.get("tiles") else \
            [proj.to_px(lat, lon) for lon, lat in coords]
        mid = pts[len(pts) // 2]
        todo.append((pts, style_for(props_, areas.category_at(*mid) if areas else None),
                     True, props_.get("source") in ("plots", "hedgerows")))
    # Sites that are fenced in the world whether or not anyone drew the fence.
    # OpenStreetMap maps an army base as landuse=military far more often than
    # it maps the wire round it, so a base was open ground you could walk
    # across; the outline of the site is the fence. Road crossings are left
    # open by the rule above, which is what makes the gates.
    for shape in sites:
        ring = list(shape.exterior.coords)
        if len(ring) >= 4:
            todo.append(([(float(x), float(y)) for x, y in ring],
                         "tall_chainlink", True, False))
    gates: dict[tuple[int, int], str] = {}
    # A yard fence is this program's guess at what is round a house. Where
    # somebody has mapped or drawn a fence or a hedge that crosses it, theirs
    # is what is there, and the guess is dropped rather than laid over it.
    drawn = _mapped_lines([pts for pts, _style, real, _ours in todo if real])
    for item in extra or ():
        pts, style = item[0], item[1]
        if _crosses(pts, drawn):
            continue
        todo.append((pts, style, False, False))
        for gx, gy in (item[2] if len(item) > 2 else ()):
            gates[(gx, gy)] = style
    # KnoxMap UK, its UK assets off (assets_uk.py): the garden walls vanilla's brick walls,
    # and no angled pieces (their sheet is ours): the fences step as vanilla's do
    from .assets_uk import off as _uk_off
    if not _uk_off(out_dir) and os.path.exists(os.path.join(out_dir, "regional.json")):
        todo = [(pts, uk_fence(st, pts), real, plot) for pts, st, real, plot in todo]
        gates = {k: uk_fence(v, [k]) for k, v in gates.items()}
    if _uk_off(out_dir):
        todo = [(pts, VANILLA_FOR.get(st, st), real, plot) for pts, st, real, plot in todo]
        gates = {k: VANILLA_FOR.get(v, v) for k, v in gates.items()}
        diagonals = False

    # A gate on the fence, or a footpath through it: the mapper drew the way
    # in, and a fence built from the line alone stood across it. Each opening
    # takes its tiles out of the fence; where the game has a gate for that
    # fence, one of those tiles becomes the gate rather than a hole.
    gate_points, path_lines, gate_kinds = _openings(out_dir, map_name, proj)
    from . import regional_uk
    uk_kinds = {} if regional_uk.load(out_dir) is not None else None   # mark -> OSM barrier, on a UK map
    paths = None
    if path_lines:
        from shapely.geometry import LineString
        from shapely.ops import unary_union
        paths = unary_union([LineString(line) for line in path_lines
                             if len(line) >= 2])
    openings: dict[tuple[int, int], int] = {}

    def open_up(points, kind_gate: bool, kinds=()) -> None:
        for n, (px, py) in enumerate(points):
            mark = len(openings) + 1 if kind_gate else 0
            if mark and uk_kinds is not None:
                uk_kinds[mark] = kinds[n] if n < len(kinds) else "gate"
            for dx in range(-OPENING_REACH, OPENING_REACH + 1):
                for dy in range(-OPENING_REACH, OPENING_REACH + 1):
                    key = (int(round(px)) + dx, int(round(py)) + dy)
                    openings.setdefault(key, mark)

    open_up(gate_points, True, gate_kinds)
    gated: set[int] = set()
    given: list = []                     # plot lines' exact 45-degree and 2:1 segments, as diagonal_lines gives them
    mouths: dict = {}                    # (square, side) -> style: a path through the line, left open for now
    angled_gates: dict = {}              # square -> (gate, side): a garden path's gate in an angled front

    stock_ring: set = set()               # every edge of a stocked field's ring (hedgerows.py): all of it stands

    def lay(walk, style, ours, real) -> list:
        """The edges of a walk along tile corners, by the crossing rules: their keys. A
        made-up fence (not real) takes no edge a real one already has."""
        keys = []
        for (x1, y1), (x2, y2) in zip(walk, walk[1:]):
            if style == "stock" and ours:
                sq_ = ((min(x1, x2), y1), "N") if y1 == y2 else ((x1, min(y1, y2)), "W")
                if 0 <= sq_[0][0] < map_w and 0 <= sq_[0][1] < map_h:
                    stock_ring.add(sq_)
            if y1 == y2:                      # along a north edge
                x = min(x1, x2)
                # A fence never runs through a building: that edge is a wall.
                if building_at(x, y1) or building_at(x, y1 - 1):
                    continue
                c = crossing(x, y1, x, y1 - 1, ours)
                if c == "mouth" and uk_kinds is not None:
                    mouths[((x, y1), "N")] = style    # a gate stands even before a door (KnoxMap UK)
                    continue
                if (x, y1) in clear or (x, y1 - 1) in clear:
                    continue
                if c is True:
                    continue
                if c == "mouth":
                    mouths[((x, y1), "N")] = style
                    continue
                if style not in HEDGE_STYLES and not _way_through(openings, gated, gates, (x, y1), style, uk_kinds):
                    continue
                if c == "held":
                    held.add(((x, y1), "N"))
                side = edges.setdefault((x, y1), {})
                if style == "stock" and side.get("N") in HEDGE_STYLES:
                    keys.append(((x, y1), "N"))       # a stocked field's ring along its hedge: the hedge stays
                elif real or "N" not in side:
                    side["N"] = style
                    keys.append(((x, y1), "N"))
            else:                             # along a west edge
                y = min(y1, y2)
                if building_at(x1, y) or building_at(x1 - 1, y):
                    continue
                c = crossing(x1, y, x1 - 1, y, ours)
                if c == "mouth" and uk_kinds is not None:
                    mouths[((x1, y), "W")] = style    # a gate stands even before a door (KnoxMap UK)
                    continue
                if (x1, y) in clear or (x1 - 1, y) in clear:
                    continue
                if c is True:
                    continue
                if c == "mouth":
                    mouths[((x1, y), "W")] = style
                    continue
                if style not in HEDGE_STYLES and not _way_through(openings, gated, gates, (x1, y), style, uk_kinds):
                    continue
                if c == "held":
                    held.add(((x1, y), "W"))
                side = edges.setdefault((x1, y), {})
                if style == "stock" and side.get("W") in HEDGE_STYLES:
                    keys.append(((x1, y), "W"))
                elif real or "W" not in side:
                    side["W"] = style
                    keys.append(((x1, y), "W"))
        return keys

    # A field hedge (hedgerows.py) stands nowhere on the street as Build has it: kerbs.py and the
    # road graph's passes move roads after hedgerows.py ran (review 2026-10-31: a run along a
    # redrawn diagonal lane, Odiham 536-552,1283-1315). Each step of its line touching road,
    # pavement, verge, a parking bay or a paved surface goes; the rest is laid as before.
    nogo = _hedge_nogo(out_dir, map_name, map_w, map_h, tarmac, street)
    if nogo is not None:
        cleared = []
        for pts, style, real, ours in todo:
            if style in HEDGE_STYLES:
                cleared += [(piece, style, real, ours) for piece in _hedge_clear(pts, nogo)]
            else:
                cleared.append((pts, style, real, ours))
        todo = cleared

    for pts, style, real, ours in todo:
        if paths is not None and style not in HEDGE_STYLES:   # a field hedge's ways through: hedgerows.py's
            open_up(_path_crossings(pts, paths), False)
        walk = _grid_path(pts)
        if ours and style in ANGLED:
            # A plot line (plots2.py) is already exact: each 45-degree or 2:1
            # segment is an angled line as it stands - its staircase the
            # collision, the picture on the segment - not found again from
            # tile edges (review 2026-10-13: staircases were reconstructed,
            # bridged and held back only to be drawn where they already were).
            for a, b in zip(pts, pts[1:]):
                dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
                seg_walk = _grid_path([a, b])
                keys = lay(seg_walk, style, ours, real)
                # its garden paths' mouths (a gate goes in each, below): part of the line still
                walk_keys = [(((min(p_[0], q_[0]), p_[1]), "N") if p_[1] == q_[1] else ((p_[0], min(p_[1], q_[1])), "W"))
                             for p_, q_ in zip(seg_walk, seg_walk[1:])]
                mouth_keys = [k_ for k_ in walk_keys if k_ in mouths and k_ not in keys]
                lo_, hi_ = sorted((dx, dy))
                corners = all(abs(v - round(v)) < 1e-6 for v in (*a, *b))
                # Given only whole: ends on tile corners (else the pictures'
                # cuts miss every other square) and every edge laid or a path's
                # mouth (else a picture stands where a door front or a crossing
                # took its collision); otherwise found again from its edges as before.
                if corners and len(keys) + len(mouth_keys) == len(seg_walk) - 1 and lo_ > 1e-6 \
                        and min(abs(lo_ / hi_ - r) for r in (0.5, 1.0)) < 1e-6 and hi_ >= 2:
                    mid = lambda ks: [(sq[0] + (0.5 if sd == "N" else 0.0), sq[1] + (0.5 if sd == "W" else 0.0))  # noqa: E731
                                      for sq, sd in ks]
                    given.append((style, tuple(a), tuple(b), keys + mouth_keys, mid(mouth_keys), mid(keys)))
        else:
            lay(walk, style, ours, real)
        if walk:
            ends[walk[0]] = style
            ends[walk[-1]] = style

    # Along angled streets: pictures on the line, the staircase invisible
    # (found first: held plot edges stay only if part of one).
    if diagonals is None:
        diagonals = os.path.exists(os.path.join(out_dir, "regional.json"))
    overlay: dict[tuple[int, int], str] = {}
    covered: set = set()
    if diagonals:
        # A garden path's mouth is part of its angled line: found with it, so the line is one run
        # with a gate in it, not short pieces between the paths (each too short to be angled, its
        # edges on the street then dropped: a terrace's whole front gone, LOG 2026-11-10 #6).
        with_mouths = {sq: dict(sides) for sq, sides in edges.items()}
        for (sq, side), style in mouths.items():
            with_mouths.setdefault(sq, {}).setdefault(side, style)
        overlay, covered = _diagonals(with_mouths, map_w, map_h, given)
        overlay = {k: v for k, v in overlay.items() if not building_at(*k)}
    for (sq, side) in held - covered:
        sides = edges.get(sq)
        if sides and side in sides:
            del sides[side]
            if not sides:
                del edges[sq]
    # A garden path through a front one square wide: a gate in the line (one
    # in a low brick wall is iron, UK_GATES), not a gap. Wider - a footpath,
    # paving to the door all along - stays open.
    closed_mouths: set = set()               # the second square of a two-wide garden mouth: fenced
    for (sq, side), style in mouths.items():
        step = (1, 0) if side == "N" else (0, 1)
        nxt = ((sq[0] + step[0], sq[1] + step[1]), side)
        prv = ((sq[0] - step[0], sq[1] - step[1]), side)
        if nxt in mouths or prv in mouths:
            # KnoxMap UK: a garden mouth two to GATE_RUN_MAX wide (a path beside a stoop, paving
            # along the line): one gate in its middle, the rest fenced (a gap with no gate, Alton
            # 2026-11-10); wider - a footpath's width of paving - stays open. Each run once, from
            # its first square.
            if uk_kinds is None or prv in mouths:
                continue
            run = [(sq, side)]
            while len(run) <= GATE_RUN_MAX:
                q_ = run[-1][0]
                k_ = ((q_[0] + step[0], q_[1] + step[1]), side)
                if k_ not in mouths:
                    break
                run.append(k_)
            if len(run) > GATE_RUN_MAX or any(k in covered for k in run):
                continue
            mid = run[len(run) // 2]
            gate_as = UK_GATES.get(mouths[mid], mouths[mid])
            if gate_as in GATES:
                for k in run:
                    edges.setdefault(k[0], {})[side] = mouths[k]
                    if k != mid:
                        closed_mouths.add(k)
                gates[mid[0]] = gate_as
            continue
        gate_as = UK_GATES.get(style, style)
        # After the angled fronts are found: an angled line's staircase. KnoxMap UK: the gate
        # stands in it anyway, its square's picture giving way (as a field gateway's does) - a
        # front path at an angled front was walled in or left a gap (LOG 2026-11-10 #6).
        if any((k, sd) in covered for k, sd in ((sq, "N"), (sq, "W"))):
            if uk_kinds is not None and gate_as in GATES:
                angled_gates[sq] = (gate_as, side)
            continue
        if gate_as in GATES:
            edges.setdefault(sq, {})[side] = style
            gates[sq] = gate_as
    # A path's way through an angled line with no gate in it (two wide, or not a UK map): no
    # picture across it (the line was found with its mouths, above).
    for (sq, side) in mouths:
        if (sq, side) in covered and sq not in angled_gates:
            overlay.pop(sq, None)

    # Each square's sides: (style, invisible).
    squares: dict = {}
    for (x, y), sides in edges.items():
        for side, style in sides.items():
            # Hidden only behind a picture its style has (the UK sets).
            squares.setdefault((x, y), {})[side] = (style, ((x, y), side) in covered and style in ANGLED)
    invisible = lambda style, sides: _diag_tile(style, DIAG_INVISIBLE + (2 if len(sides) == 2 else  # noqa: E731
                                                                  (0 if "W" in sides else 1)))

    # A garden path's gate goes only where the gate piece can stand (a square
    # with that one side, seen); anywhere else the mouth is left open - each
    # side of it: a path's end square meeting the pavement on two sides is a
    # mouth twice, and once the first side's gate went the second stayed as a
    # fence across the path (Alton, 2026-10-14: 24 walled mouths). A mouth's
    # side is laid only by the gate rule above.
    for (sq, side) in mouths:
        sides = squares.get(sq)
        if not sides or side not in sides or (sq, side) in closed_mouths:
            continue
        if sq not in gates or len(sides) != 1 or sides[side][1]:
            # KnoxMap UK: the gate stepped along its line to a square where it can stand (one
            # straight side), the path jogging to it, this mouth fenced - not a gap (user,
            # 2026-11-10: a step to place the gates properly)
            if sq in gates and uk_kinds is not None and _step_gate(sq, side, squares, gates, path_mask,
                                                                   walkway, building_at, map_w, map_h):
                gates.pop(sq, None)
                continue
            del sides[side]
            gates.pop(sq, None)
            if not sides:
                del squares[sq]

    lone_gates: dict = {}
    open_ways: set = set()                    # a field gateway left open (on an angled run): no hedge on it
    # The field hedges' gateways (hedgerows.py, <map>_field_gateways.json: a record per field a
    # gateway opens onto, its square's `edge` W or N): ours on that edge, where a hedge stands
    # there (a "gap" is left as hedgerows.py left it).
    field_gws = knoxfiles.read(os.path.join(out_dir, f"{map_name}_field_gateways.json"), "the field gateways",
                               default=[]) or []
    for gw in (field_gws.get("gateways", []) if isinstance(field_gws, dict) else field_gws):
        sq, side, kind = (gw.get("x"), gw.get("y")), gw.get("edge") or gw.get("side"), gw.get("kind")
        if kind == "gap":
            open_ways.add(sq)
        if kind not in UK_WAYS or side not in ("W", "N"):
            continue
        if side in squares.get(sq, {}) and squares[sq][side][0] in HEDGE_STYLES + ["stock"]:
            gates[sq] = ("uk", kind, "field", side)
        elif not squares.get(sq):
            lone_gates[sq] = UK_WAYS[kind][0 if side == "W" else 1]   # across a track in an opening

    # A stocked field's ring is stock-proof closed (review 2026-11-01: every herd leaked): any edge
    # of it a rule above left out - a mouth, a held edge, the hedge it gave way to that then went -
    # stands as stock fence, unless the hedge or another boundary holds it already.
    restored = 0
    for sq, side in stock_ring:
        other = (sq[0] - 1, sq[1]) if side == "W" else (sq[0], sq[1] - 1)
        if building_at(*sq) or building_at(*other):
            continue                                          # a wall is the boundary there
        if side not in squares.get(sq, {}):
            squares.setdefault(sq, {})[side] = ("stock", False)
            restored += 1
        # a path or drive Build laid across the ring: its gate (timber off a path, galvanised off a drive)
        if other[0] < 0 or other[1] < 0 or sq in gates:
            continue
        on_tar = tarmac is not None and bool(tarmac[sq[1], sq[0]] or tarmac[other[1], other[0]])
        on_path = path_mask is not None and bool(path_mask[sq[1], sq[0]] or path_mask[other[1], other[0]])
        if on_tar or on_path:
            gates[sq] = ("uk", "metal_gate" if on_tar else "gate", "field", side)
    if restored:
        WAYS_LAID["stock ring edges restored"] += restored
    lanes = _stock_lanes(out_dir, map_name, map_w, map_h, tarmac, street, building_at)
    for sq, side in lanes["edges"]:
        if side not in squares.get(sq, {}):
            squares.setdefault(sq, {})[side] = ("stock", False)
    for sq, side in lanes["gates"]:
        if sq not in gates:
            gates[sq] = ("uk", "metal_gate", "field", side)
    if lanes["edges"]:
        WAYS_LAID["paving in a stocked field fenced off (edges)"] += len(lanes["edges"])
    if homes and uk_kinds is not None:
        ways = _ways_mask(os.path.join(out_dir, f"{map_name}.bmp"), plots_npz, map_w, map_h)
        if ways is not None:
            _ways_out(homes, squares, gates, overlay, building_at, ways, map_w, map_h)
    _field_gate_rows(gates, squares, lone_gates)
    field_ways = {sq for sq, g in gates.items() if isinstance(g, tuple) and g[2] == "field"}

    # Tile pieces, by the same rules as WorldEd's fence tool.
    pieces: dict[tuple[int, int], str] = {}
    for (x, y), sides in squares.items():
        if not (0 <= x < map_w and 0 <= y < map_h):
            continue
        straight = {sd: st for sd, (st, inv) in sides.items() if not inv}
        if not straight:                                    # only an angled front's collision
            style = (sides.get("N") or sides["W"])[0]
            pieces[(x, y)] = invisible(style, sides)
            continue
        # A straight piece; where an angled front's collision shares the
        # square it takes the corner, so both sides block (one side lost was
        # a walk-through gap: 102 of them, 2026-10-13).
        if len(sides) == 2:
            st = straight.get("N") or straight["W"]
            pieces[(x, y)] = _tile(STYLES[st]["nw"])
        elif "W" in straight:
            s_ = STYLES[straight["W"]]
            pieces[(x, y)] = _hedge_piece(straight["W"], x, y, "W", squares, field_ways) if straight["W"] in HEDGE_STYLES else \
                _tile(s_["west1"] if y % 2 == 0 else s_["west2"])
        else:
            s_ = STYLES[straight["N"]]
            pieces[(x, y)] = _hedge_piece(straight["N"], x, y, "N", squares, field_ways) if straight["N"] in HEDGE_STYLES else \
                _tile(s_["north1"] if x % 2 == 0 else s_["north2"])
    for (x, y), style in ends.items():
        if (x, y) in pieces or not (0 <= x < map_w and 0 <= y < map_h) or style in HEDGE_STYLES:
            continue                                        # (a field hedge's run ends rounded: no post)
        if building_at(x, y) or (x, y) in clear:
            continue
        touching = [(key, side) for key, side in (((x, y), "W"), ((x, y), "N"),
                                                  ((x, y - 1), "W"), ((x - 1, y), "N"))
                    if side in squares.get(key, {})]
        # A post only at a straight boundary's loose end (none at an angled
        # front's: its picture is the end).
        if len(touching) == 1 and not squares[touching[0][0]][touching[0][1]][1]:
            pieces[(x, y)] = _tile(STYLES[style]["post"])

    # A gate replaces the fence piece on its square, facing the same way.
    for (x, y), style in gates.items():
        # On the map, like every other piece: a back yard's gate on the map's
        # far edge went into a cell past it, and WorldEd would not open the
        # project at all.
        if not (0 <= x < map_w and 0 <= y < map_h):
            continue
        sides = squares.get((x, y), {})
        # Not on an angled line's hidden staircase: the picture is the fence there.
        if any(inv for _st, inv in sides.values()) or len(sides) != 1:
            if isinstance(style, tuple) and style[2] == "field":
                # a field gateway decided by hedgerows.py keeps its gate wherever it is: on an angled
                # run (a stock fence's, a hedge's) the picture there gives way - a gap in the angled
                # fence with the gate in it - and at a corner the gate takes the edge named
                edge = style[3] if len(style) > 3 and style[3] in sides else next(iter(sides))
                pieces[(x, y)] = UK_WAYS[style[1]][0 if edge == "W" else 1]
                overlay.pop((x, y), None)
                WAYS_LAID["field gate on an angled run or a corner: ours"] += 1
                continue
            if isinstance(style, tuple):
                WAYS_LAID["at a corner or an angled line"] += 1
            continue
        if isinstance(style, tuple) and style[2] == "field" and \
                overlay.get((x, y), "").startswith((HEDGE_DIAG_SHEET + "_", STOCK_DIAG_SHEET + "_")):
            del overlay[(x, y)]                   # an angled hedge's picture over the gate (review 2026-11-01)
        if isinstance(style, tuple):              # a UK map: by what it stands in
            side = next(iter(sides))
            # a field gateway hedgerows.py decided: its gate, hung on the hedge one side or none
            # (a track's gate between its blended edges); an OSM point's by the boundary round it
            piece = UK_WAYS[style[1]][0 if side == "W" else 1] if style[2] == "field" else \
                _uk_way(style[1], sides[side][0], x, y, side, squares)
            WAYS_LAID[f"{style[1]} in {sides[side][0]}: " + ("none (the line kept whole)" if piece is None else
                                                              "ours" if piece.startswith("countryside") else "its gate")] += 1
            if piece is not None:
                pieces[(x, y)] = piece
            elif style[2] == "field":
                pieces.pop((x, y), None)              # a field gateway the gate cannot hang in: open, never hedge
            continue
        if style in GATES:
            pieces[(x, y)] = GATES[style][0 if "W" in sides else 1]

    # KnoxMap UK: a garden path's gate in an angled front (above), in place of the picture and the
    # hidden collision on its square
    for (x, y), (gate_as, side) in angled_gates.items():
        if not (0 <= x < map_w and 0 <= y < map_h) or building_at(x, y):
            continue
        pieces[(x, y)] = GATES[gate_as][0 if side == "W" else 1]
        overlay.pop((x, y), None)
        other = "N" if side == "W" else "W"
        WAYS_LAID["garden gate in an angled front"] += 1
        if other in squares.get((x, y), {}):
            # the square's other side (the angled line's staircase turning there) stays shut: its
            # piece on the picture layer, which the gate's square no longer uses (a square holds one
            # piece a layer: 140 gaps beside the gates, Alton 2026-11-10)
            # (an invisible piece is written on the walls layer, the gate on the furniture layer)
            ost, hidden = squares[(x, y)][other]
            if hidden and ost in ANGLED:
                overlay[(x, y)] = invisible(ost, {other: 1})
                WAYS_LAID["garden gate in an angled front: its square's other side kept shut"] += 1
            else:
                WAYS_LAID["garden gate in an angled front: its square's other side left open"] += 1

    # A railing gate between two brick piers (uk_railings.py): a pier at each end of its edge,
    # on the square of that corner (where a post stands), as a second piece on that square.
    gate_w, gate_n = GATES["uk_railing_gate"]
    for (x, y), tile in list(pieces.items()):
        if tile not in (gate_w, gate_n):
            continue
        for sq in ((x, y), (x, y + 1) if tile == gate_w else (x + 1, y)):
            if 0 <= sq[0] < map_w and 0 <= sq[1] < map_h and sq not in overlay and not building_at(*sq)                     and pieces.get(sq) != _tile(STYLES["uk_brick_railing"]["post"]):
                # KnoxMap UK H1: a stone ball or lion on some gates' piers (fronts_uk.pier_tile)
                from .fronts_uk import pier_tile
                overlay[sq] = pier_tile(x, y, tile == gate_w)
                WAYS_LAID["railing gate: its piers"] += 1

    for sq in open_ways - set(lone_gates):
        for layer in (pieces, overlay):
            if layer.get(sq, "").startswith((HEDGE_SHEET + "_", HEDGE_DIAG_SHEET + "_")):
                del layer[sq]
    for (x, y), tile in lone_gates.items():
        if (x, y) not in pieces and 0 <= x < map_w and 0 <= y < map_h and not building_at(x, y):
            pieces[(x, y)] = tile
            WAYS_LAID["field gate in an opening: ours"] += 1

    by_cell: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
    over_cell: dict[tuple[int, int], dict[tuple[int, int], str]] = {}
    for (x, y), tile in pieces.items():
        by_cell.setdefault((x // CELL, y // CELL), {})[(x, y)] = tile
    for (x, y), tile in overlay.items():
        by_cell.setdefault((x // CELL, y // CELL), {})
        over_cell.setdefault((x // CELL, y // CELL), {})[(x, y)] = tile

    placements = []
    for (cx, cy), cell_pieces in sorted(by_cell.items()):
        cell_over = over_cell.get((cx, cy), {})
        xs = [x for x, _ in list(cell_pieces) + list(cell_over)]
        ys = [y for _, y in list(cell_pieces) + list(cell_over)]
        x0, y0 = min(xs), min(ys)
        w, h = max(xs) - x0 + 1, max(ys) - y0 + 1
        fname = f"{map_name}_fences_{cx}_{cy}.tbx"
        with open(os.path.join(bdir, fname), "w", encoding="utf-8") as f:
            f.write(render_fence_tbx(w, h, {(x - x0, y - y0): t for (x, y), t in cell_pieces.items()},
                                     {(x - x0, y - y0): t for (x, y), t in cell_over.items()}))
        placements.append(Placement(f"buildings/{fname}", x0, y0, w, h))
    print(f"  garden path mouths: {len(mouths)} edges, gated: {sum(1 for sq, _ in mouths if sq in gates and sq in squares)}")
    return placements, len(pieces) + len(overlay)


def render_fence_tbx(width: int, height: int,
                     pieces: dict[tuple[int, int], str],
                     overlay: dict[tuple[int, int], str] | None = None) -> str:
    """A building with no rooms whose only contents are fence tiles.

    Each distinct fence tile is its own single-tile furniture piece, defined for
    all four facings so the reader accepts it, and placed facing west.
    `overlay` tiles share a square with an invisible collision piece (an angled boundary's
    picture over the staircase that carries its collision).
    """
    overlay = overlay or {}
    tiles = sorted(set(pieces.values())) + sorted(set(overlay.values()))
    index = {t: i for i, t in enumerate(tiles)}
    # Pictures on the furniture layer, as every boundary piece; the invisible
    # collision under them on the walls layer (on WallFurniture, WorldEd moved
    # the pictures a square or two off their line).
    second = {t for t in tiles if is_invisible(t)}       # (one under a gate is in the overlay: still the walls layer)
    out = ['<?xml version="1.0" encoding="UTF-8"?>']
    attrs = [("version", 4), ("width", width), ("height", height),
             ("ExteriorWall", C.EXTERIOR_WALL), ("ExteriorWallTrim", 0),
             ("Door", C.DOOR), ("DoorFrame", C.DOOR_FRAME), ("Window", C.WINDOW),
             ("Curtains", C.CURTAINS), ("Shutters", 0), ("Stairs", C.STAIRS),
             ("RoofCap", C.ROOF_CAP), ("RoofSlope", C.ROOF_SLOPE),
             ("RoofTop", C.ROOF_TOP), ("GrimeWall", 0)]
    out.append("<building" + "".join(f" {k}={quoteattr(str(v))}" for k, v in attrs) + ">")
    for entry in C.TILE_ENTRIES:
        out.append(f' <tile_entry category={quoteattr(entry["category"])}>')
        for enum_name, tile in entry["tiles"].items():
            out.append(f'  <tile enum={quoteattr(enum_name)} tile={quoteattr(tile)}/>')
        out.append(" </tile_entry>")
    for tile in tiles:
        out.append(' <furniture layer="Walls">' if tile in second else " <furniture>")
        for orient in ("W", "N", "E", "S"):
            out.append(f'  <entry orient="{orient}">')
            out.append(f'   <tile x="0" y="0" name={quoteattr(tile)}/>')
            out.append("  </entry>")
        out.append(" </furniture>")
    out.append(" <used_tiles>" + " ".join(str(i) for i in range(1, len(C.TILE_ENTRIES) + 1))
               + "</used_tiles>")
    out.append(" <used_furniture>" + " ".join(str(i) for i in range(len(tiles)))
               + "</used_furniture>")
    out.append(" <floor>")
    for (x, y), tile in sorted(pieces.items()) + sorted(overlay.items()):
        out.append(f'  <object type="furniture" FurnitureTiles="{index[tile]}" '
                   f'orient="W" x="{x}" y="{y}"/>')
    grid = "\n" + "\n".join(",".join("0" for _ in range(width)) + ("," if y < height - 1 else "")
                            for y in range(height)) + "\n"
    out.append("  <rooms>" + grid + "</rooms>")
    out.append(" </floor>")
    out.append("</building>")
    return "\n".join(out) + "\n"
