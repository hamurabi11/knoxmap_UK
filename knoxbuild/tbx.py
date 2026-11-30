"""Serialise a Plan to BuildingEd's .tbx format.

Schema taken from BuildingWriter in timbaker/buildinged. Two index conventions
differ and are easy to get backwards:

    tile entries   1-based, and 0 means "none"   (entryIndex)
    furniture      0-based, no null form         (furnitureIndex)

Element order inside <building> follows the writer: tile entries, furniture,
user_tiles, used_tiles, used_furniture, the <room> list, then <floor>.
"""
from __future__ import annotations

import math
import random
import zlib
from xml.sax.saxutils import quoteattr

from . import catalog as C
from .layout import ROOM_STYLE, STAIR_RUN, Building, Plan, _erika_ready, _melos_ready, roof_rects


def _stable_seed(*parts) -> int:
    """A seed that is the same in every process. hash() of a string is not:
    Python randomises it per process, so two builds of one map picked
    different floors and trims, and the build could not be repeated."""
    return zlib.crc32(repr(parts).encode("utf-8"))


# Version 4 is the first that carries a per-room Ceiling tile. Writing 3 still
# loads - the reader accepts 1..7 - but then it silently back-fills ceilings
# itself, so we may as well state them.
VERSION = 4


def _attrs(pairs: list[tuple[str, object]]) -> str:
    # Nearly every value is a coordinate or an index. Quoting those through
    # quoteattr, nine million calls for a town, was 40% of the time spent
    # writing buildings; numbers never need escaping.
    return "".join(f' {k}="{v}"' if type(v) is int else f" {k}={quoteattr(str(v))}"
                   for k, v in pairs)


def _roomless_tbx_header(width: int, height: int, extra_entries=(),
                         roof_idx: tuple[int, int, int] | None = None) -> list[str]:
    """Write the standard header and tile entries for a roomless TBX. A roofed
    one adds `extra_entries` (its roof kit) and names their `roof_idx`."""
    cap, slope, top = roof_idx or (C.ROOF_CAP, C.ROOF_SLOPE, C.ROOF_TOP)
    attrs = [("version", VERSION), ("width", width), ("height", height),
             ("ExteriorWall", C.EXTERIOR_WALL), ("ExteriorWallTrim", 0),
             ("Door", C.DOOR), ("DoorFrame", C.DOOR_FRAME), ("Window", C.WINDOW),
             ("Curtains", C.CURTAINS), ("Shutters", 0), ("Stairs", C.STAIRS),
             ("RoofCap", cap), ("RoofSlope", slope),
             ("RoofTop", top), ("GrimeWall", 0)]
    out = ['<?xml version="1.0" encoding="UTF-8"?>', f"<building{_attrs(attrs)}>"]
    for entry in list(C.TILE_ENTRIES) + list(extra_entries):
        out.append(f' <tile_entry category={quoteattr(entry["category"])}>')
        for enum_name, tile in entry["tiles"].items():
            out.append(f'  <tile enum={quoteattr(enum_name)} tile={quoteattr(tile)}/>')
        out.append(" </tile_entry>")
    return out


# A pitched roof needs room for two slopes; a narrower strip of a house (a
# porch, one step of a turned footprint) keeps a flat roof.
PEAK_MIN_TILES = 4
# A room on an upper storey with this share of its tiles over a hall's open
# space has no floor (knoxbuild/regional_uk.py, "void").
VOID_SHARE = 0.6
# The 30-degree roofs the game's own houses wear, which BuildingEd sizes to an
# odd number of tiles across, 3 to 11; a house up to two tiles wider takes an
# 11 and a flat strip. Wider than that, the steep 45-degree gable with a flat
# top in the middle is all the editor offers.
PEAK30_MAX_ACROSS = 11
HIP_MAX_ACROSS = 7
_PEAK_DEPTHS = {1: "Point5", 2: "One", 3: "OnePoint5", 4: "Two", 5: "TwoPoint5"}
_NO_CAPS = {"cappedW": False, "cappedN": False, "cappedE": False, "cappedS": False}


_SHALLOW_DEPTH = "OnePoint5"


def _peak_depth(across: int, shallow: bool = False) -> str:
    """BuildingEd's depth for a 45-degree peaked roof this many tiles across.

    `shallow` lowers it: on a garage the full depth is a roof taller than the
    walls beneath it.
    """
    depth = _PEAK_DEPTHS.get(across, "Three")
    if shallow and depth in ("Three", "TwoPoint5", "Two"):
        return _SHALLOW_DEPTH
    return depth


# A one-storey part of a two-storey house is pitched too (it was always flat); only a strip
# narrower than NARROW_PEAK_MIN stays flat. Set PITCH_LOWER_ROOFS = False for the old roofs.
PITCH_LOWER_ROOFS = True
NARROW_PEAK_MIN = 2
# A footprint of many wings gives each its own roof, and a steep 30-degree one over a wide
# block rises twice as high as the 45-degree roofs of the wings beside it. Past
# MANY_WING_RECTS pieces a block wider than MANY_WING_PEAK30_MAX across takes the 45-degree
# roof too, whose height stops at three levels.
MANY_WING_RECTS = 3
MANY_WING_PEAK30_MAX = 7
# On a diagonal edge the same footprint breaks into many tiny rectangles, and a gable on each
# reads as a row of teeth along the eave. In such a footprint a piece under this many tiles
# stays flat, level with the wall top, so the eave is one line.
MANY_WING_MIN_PITCHED_AREA = 8


def _roof_pieces(rects, peaked: bool, roof30: bool = True, shallow: bool = False,
                 gable_only: bool = False, hip_only: bool = False,
                 low_pitch: bool = False):
    """(RoofType, Depth, caps, (x, y, w, h)) for each roof over a footprint.

    Flat roofs are never capped: at depth three a cap is a storey-high wall of
    roof tiles laid over the top storey's own walls. A pitched roof is capped
    at its gable ends where they are the outside of the house, and left open
    where it runs into the next roof.

    30-degree roofs need an odd width across their slopes. On an even one the
    roof covers one tile less and a flat strip takes the last row, on the side
    away from the camera (north or west) where it shows least. A house that is
    a single rectangle gets a hip roof about half the time, as Knox County's
    do; an L-shape keeps gables, whose ends meet cleanly.

    `low_pitch` (KnoxMap UK, a 1960s-70s style): 30 degrees wherever it can be (three
    or more across), even and narrow ranges too; only one wider than eleven keeps 45.
    """
    out = []
    single = len(rects) == 1
    for rx, ry, rw, rh, caps in rects:
        across = min(rw, rh)
        tooth = len(rects) >= MANY_WING_RECTS and rw * rh < MANY_WING_MIN_PITCHED_AREA
        if not peaked or across < NARROW_PEAK_MIN or tooth:
            out.append(("FlatTop", "Three", dict(_NO_CAPS), (rx, ry, rw, rh)))
            continue
        if hip_only:
            odd = across if across % 2 else across - 1
            if not roof30 or not single or odd < 3 or odd > 11:
                out.append(("FlatTop", "Three", dict(_NO_CAPS), (rx, ry, rw, rh)))
                continue
            along_x = rw >= rh
            box = ((rx, ry + (rh - odd), rw, odd) if along_x
                   else (rx + (rw - odd), ry, odd, rh))
            if along_x and rh != odd:
                out.append(("FlatTop", "Three", dict(_NO_CAPS), (rx, ry, rw, rh - odd)))
            elif not along_x and rw != odd:
                out.append(("FlatTop", "Three", dict(_NO_CAPS), (rx, ry, rw - odd, rh)))
            out.append(("Peak30Quad", "Zero", dict(_NO_CAPS), box))
            continue
        along_x = rw >= rh
        # a narrow wing (2-3 across) takes a low 45-degree roof rather than a flat one
        steep_block = len(rects) >= MANY_WING_RECTS and across > MANY_WING_PEAK30_MAX
        if not roof30 or across < 3 or (not gable_only and (
                across > PEAK30_MAX_ACROSS or (not low_pitch and (
                    steep_block or across % 2 == 0 or across < PEAK_MIN_TILES)))):
            cap = dict(_NO_CAPS)
            if along_x:
                cap["cappedW"], cap["cappedE"] = caps["cappedW"], caps["cappedE"]
                out.append(("PeakWE", _peak_depth(rh, shallow), cap, (rx, ry, rw, rh)))
            else:
                cap["cappedN"], cap["cappedS"] = caps["cappedN"], caps["cappedS"]
                out.append(("PeakNS", _peak_depth(rw, shallow), cap, (rx, ry, rw, rh)))
            continue
        odd = across if across % 2 else across - 1
        # Stock shallow gables stop at eleven; surplus stays behind the far eave.
        # (KnoxMap UK, 2026-11-15: for every 30-degree gable, not only gable_only: a
        # 13-wide one was drawn 11 wide from its north or west edge, buildroofs.py,
        # and its last two rows on the camera's side were open.)
        odd = min(odd, PEAK30_MAX_ACROSS)
        # Hips only on small houses: across a wide one the four slopes meet
        # in a tall point that looks like a hat.
        hip = (not gable_only and single and odd <= HIP_MAX_ACROSS
               and (rx * 31 + ry * 17 + rw * 7 + rh) % 2 == 0)
        # ...and only with an odd long side too: WorldEd lays an even one on
        # the next odd square past the roof, which the lot compiler's roof
        # builder (buildroofs.py) does not (KnoxMap UK, 2026-10-13: 22 hips,
        # 956 squares different between the two compilers).
        hip = hip and (rw if along_x else rh) % 2 == 1
        cap = dict(_NO_CAPS)
        if along_x:
            box = (rx, ry + (rh - odd), rw, odd)
            if rh != odd:
                out.append(("FlatTop", "Three", dict(_NO_CAPS), (rx, ry, rw, rh - odd)))
            if not hip:
                cap["cappedW"], cap["cappedE"] = caps["cappedW"], caps["cappedE"]
            out.append(("Peak30Quad" if hip else "Peak30WE", "Zero", cap, box))
        else:
            box = (rx + (rw - odd), ry, odd, rh)
            if rw != odd:
                out.append(("FlatTop", "Three", dict(_NO_CAPS), (rx, ry, rw - odd, rh)))
            if not hip:
                cap["cappedN"], cap["cappedS"] = caps["cappedN"], caps["cappedS"]
            out.append(("Peak30Quad" if hip else "Peak30NS", "Zero", cap, box))
    return out


def floor_options(kind: str, of_kind: dict, mansion: bool = False) -> list[str]:
    """The finishes a room of `kind` may be laid in: a mansion's own where it
    has them for that room, the building kind's or the room kind's otherwise.
    Only names the catalogue has a tile entry for."""
    from .layout import FLOOR_CHOICES, MANSION_FLOORS

    if mansion:
        own = [o for o in MANSION_FLOORS.get(kind, ()) if o in C.EXTRA_FLOORS]
        if own:
            return own
    return [o for o in of_kind.get(kind, FLOOR_CHOICES.get(kind, ()))
            if o in C.EXTRA_FLOORS]


# Flat roofs carry a few rooftop AC units, kept off the edges and well spaced.
ROOF_MIN_TILES = 60
ROOF_AC_EVERY = 300


def _rooftop(grid: list[list[int]], width: int, height: int,
             seed: str | int = 0) -> list[tuple[str, int, int, str]]:
    import random

    tiles = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1)
             if all(grid[y + dy][x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))]
    area = sum(1 for row in grid for v in row if v)
    if area < ROOF_MIN_TILES or not tiles:
        return []
    rng = random.Random(f"{seed}:{width}:{height}:{area}")
    # Only the air-conditioning unit stands on a roof (vents/hatches in
    # rooftop_furniture are attachedCeiling/wall-mounted and floated above the
    # roof). Keep the count sparse so roofs look realistic rather than cluttered.
    wanted = ["roof_ac"] * max(1, area // ROOF_AC_EVERY)
    taken: set[tuple[int, int]] = set()
    out = []
    rng.shuffle(tiles)
    for role in wanted:
        for x, y in tiles:
            if any(abs(x - ox) <= 3 and abs(y - oy) <= 3 for ox, oy in taken):
                continue
            taken.add((x, y))
            out.append((role, x, y, rng.choice(("W", "N"))))
            break
    return out


ENTRANCE = 8      # KnoxMap UK: a superstore's glazed entrance bay, squares


LOBBY_DEPTH = 2          # KnoxMap UK: a superstore's entrance lobby stands this many squares proud, at least
LOBBY_LONG = (4, 30)     # ...and is this many squares along its front


def _lobby(grid, side: str):
    """A superstore's entrance lobby, read from its footprint (user, 2026-10-20: the big
    glazed entrance that stands out of the front): on the front `side` (S or E, the faces
    the camera sees), the main wall line is where most of the front stands; a stretch of
    LOBBY_LONG squares standing LOBBY_DEPTH or more proud of it, all at one depth, is the
    lobby, where the main line runs on either side of it (not an L-shaped store's wing).
    Returns its glazed runs - its front, then the returns where they are outside walls -
    and the entrance door in the middle of its front (the door step lays its pair beside
    it); None if there is none."""
    from collections import Counter
    h, w = len(grid), len(grid[0]) if grid else 0

    def cell(x, y):
        return 0 <= x < w and 0 <= y < h and bool(grid[y][x])
    if side == "S":
        outer = {x: max(y for y in range(h) if grid[y][x]) for x in range(w) if any(grid[y][x] for y in range(h))}
    else:
        outer = {y: max(x for x in range(w) if grid[y][x]) for y in range(h) if any(grid[y])}
    if not outer:
        return None
    main = Counter(outer.values()).most_common(1)[0][0]
    best, run = None, []
    keys = sorted(outer)
    for k in keys + [None]:
        same = run and k is not None and k == run[-1] + 1 and outer[k] == outer[run[-1]]
        if run and not same:
            depth = outer[run[-1]] - main
            flanked = outer.get(run[0] - 1) == main and outer.get(run[-1] + 1) == main
            if depth >= LOBBY_DEPTH and LOBBY_LONG[0] <= len(run) <= LOBBY_LONG[1] and flanked:
                score = len(run) * depth
                if best is None or score > best[0]:
                    best = (score, run[0], run[-1], outer[run[-1]])
            run = []
        if k is not None:
            run.append(k)
    if best is None:
        return None
    _s, a, b, far = best
    length = b - a + 1
    mid = a + (length - 1) // 2
    if side == "S":
        front = ("N", far + 1, a, length)
        returns = [("W", a, main + 1, far - main), ("W", b + 1, main + 1, far - main)]
        returns = [r for r, outside in zip(returns, (a - 1, b + 1))
                   if all(not cell(outside, y) for y in range(main + 1, far + 1))]
        doors = [(mid, far + 1, "N")]                   # its pair: the door step's partner
    else:
        front = ("W", far + 1, a, length)
        returns = [("N", a, main + 1, far - main), ("N", b + 1, main + 1, far - main)]
        returns = [r for r, outside in zip(returns, (a - 1, b + 1))
                   if all(not cell(x, outside) for x in range(main + 1, far + 1))]
        doors = [(far + 1, mid, "W")]
    return [front] + returns, doors


def _run_edges(run) -> set:
    """A run's (d, fixed, start, length) edges as (x, y, d)."""
    d, fixed, start, length = run
    return {(fixed, t, d) if d == "W" else (t, fixed, d) for t in range(start, start + length)}


def _window_bays(windows, taken: set) -> list:
    """KnoxMap UK: a storey's windows as shop-window runs (d, fixed, start, length), each
    unbroken line of two or more along one wall, clear of the squares already glazed."""
    lines: dict = {}
    for x, y, d in windows:
        if (x, y, d) not in taken:
            lines.setdefault((d, x if d == "W" else y), []).append(y if d == "W" else x)
    bays = []
    for (d, fixed), along in sorted(lines.items()):
        along = sorted(set(along))
        start = prev = along[0]
        for t in along[1:] + [None]:
            if t is not None and t == prev + 1:
                prev = t
                continue
            if prev - start + 1 >= 2:
                bays.append((d, fixed, start, prev - start + 1))
            if t is not None:
                start = prev = t
    return bays


def _entrance(run, doors) -> tuple[str, int, int, int]:
    """A superstore's glazed bay: ENTRANCE squares of a shop front run, centred on its
    shop door where it has one (else on the run's middle), kept inside the run."""
    d, fixed, start, length = run
    if length <= ENTRANCE:
        return run
    at = [y if d == "W" else x for x, y, dd in doors
          if dd == d and (x if d == "W" else y) == fixed and start <= (y if d == "W" else x) < start + length]
    mid = at[len(at) // 2] if at else start + length // 2
    first = max(start, min(start + length - ENTRANCE, mid - ENTRANCE // 2))
    return (d, fixed, first, ENTRANCE)


CHIMNEY_MIN_TILES = 30
CHIMNEY_SECOND_AT = 220


def _chimneys(grid: list[list[int]], width: int, height: int,
              seed: str | int = 0) -> list[tuple[str, int, int, str]]:
    """Chimneys on a pitched roof, where the camera sees every one.

    A gabled roof came out as a bare slope of tiles. Build 42 has no chimney
    of its own in the roof sets, but the brick stacks on rooftop_furniture
    (024/025) stand on a floor like the air-conditioning unit does, and on the
    roof floor that is where a chimney belongs. The big houses get two.
    """
    import random

    tiles = [(x, y) for y in range(1, height - 1) for x in range(1, width - 1)
             if all(grid[y + dy][x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))]
    area = sum(1 for row in grid for value in row if value)
    if area < CHIMNEY_MIN_TILES or not tiles:
        return []
    rng = random.Random(f"{seed}:chimney:{width}:{height}:{area}")
    rng.shuffle(tiles)
    wanted = 1 + (1 if area >= CHIMNEY_SECOND_AT else 0)
    out = []
    for _ in range(wanted):
        for x, y in tiles:
            if any(abs(x - ox) <= 1 and abs(y - oy) <= 1 for _r, ox, oy, _o in out):
                continue
            out.append(("roof_chimney", x, y, rng.choice(("W", "N"))))
            break
    return out


def _edge_runs(edges) -> list[tuple[str, int, int, int]]:
    """Collapse contiguous `(x, y, "W"|"N")` wall edges into `(dir, fixed, start, length)` runs."""
    lines: dict[tuple[str, int], list[int]] = {}
    for x, y, d in edges:
        lines.setdefault((d, x if d == "W" else y), []).append(y if d == "W" else x)
    runs: list[tuple[str, int, int, int]] = []
    for (d, fixed), along in sorted(lines.items()):
        along = sorted(set(along))
        start = prev = along[0]
        for pos in along[1:]:
            if pos == prev + 1:
                prev = pos
            else:
                runs.append((d, fixed, start, prev - start + 1))
                start = prev = pos
        runs.append((d, fixed, start, prev - start + 1))
    return runs


def _storefront_runs(storey, doors) -> list[tuple[str, int, int, int]]:
    """The ground floor's shop glass as straight runs of wall: (edge dir,
    fixed coordinate, first tile along, length). A run spans from its first
    glazed tile to its last, taking in the doors and the bits of wall beside
    them, and stops wherever the line is no longer an outside wall."""
    grid = storey.grid
    h, w = len(grid), len(grid[0])

    def cell(x, y):
        return grid[y][x] if 0 <= x < w and 0 <= y < h else 0

    def outside(d, fixed, t):
        x, y = (fixed, t) if d == "W" else (t, fixed)
        a, b = (cell(x - 1, y), cell(x, y)) if d == "W" else (cell(x, y - 1), cell(x, y))
        return bool(a) != bool(b)

    lines: dict[tuple[str, int], list[int]] = {}
    for x, y, d in storey.shop_front:
        lines.setdefault((d, x if d == "W" else y), []).append(y if d == "W" else x)
    door_at = {(d, x if d == "W" else y, y if d == "W" else x) for x, y, d in doors}
    runs = []
    for (d, fixed), along in sorted(lines.items()):
        lo, hi = min(along), max(along)
        # A shop door just past the last pane belongs to the shop front too.
        for step in (-1, 1):
            end = lo if step < 0 else hi
            for k in (1, 2):
                if (d, fixed, end + k * step) in door_at and all(
                        outside(d, fixed, end + i * step) for i in range(1, k + 1)):
                    end += k * step
                    break
            lo, hi = (end, hi) if step < 0 else (lo, end)
        start = None
        for t in range(lo, hi + 2):
            if t <= hi and outside(d, fixed, t):
                start = t if start is None else start
            elif start is not None:
                runs.append((d, fixed, start, t - start))
                start = None
    return runs


def _outside(grid, x, y, back) -> bool:
    """Whether a door at (x, y) with `back` the square behind it has a room on one side only."""
    def room(sx, sy):
        return 0 <= sy < len(grid) and 0 <= sx < len(grid[0]) and bool(grid[sy][sx])
    return room(x, y) != room(*back)


def _faces(grid, x, y, d) -> str:
    """The side of the building an outside door opens on (N, S, W or E)."""
    def room(sx, sy):
        return 0 <= sy < len(grid) and 0 <= sx < len(grid[0]) and bool(grid[sy][sx])
    if d == "N":
        return "N" if room(x, y) else "S"
    return "W" if room(x, y) else "E"


def shopfront_dressing(storey, rng) -> tuple[dict, dict]:
    """Tiles for a shop's awnings and its sign, for maps without Erika's Tiles.

    The game's own shop furniture has both: awnings to sit over the glass and
    four-tile signboards to hang on the wall a storey up. Without them a shop
    is windows in brick, which from across the road is a row of boxes with
    doors. Returns ((x, y) -> sign tile, (x, y) -> awning tile): the sign on
    the squares a floor above the glass, the awnings over the glass itself,
    skipping the door.
    """
    runs = [r for r in _storefront_runs(storey, storey.doors) if r[3] >= 2]
    if not runs:
        return {}, {}
    grid = storey.grid
    # Only a south or east wall is seen from the street: a sign on the other
    # side of the building hangs on its inner face.
    visible = [r for r in runs
               if (r[0] == "N" and (r[1] >= len(grid) or not grid[r[1]][r[2]]))
               or (r[0] == "W" and (r[1] >= len(grid[0]) or not grid[r[2]][r[1]]))]
    if not visible:
        return {}, {}
    door_at = {(x, y) for x, y, _d in storey.doors}
    awning = rng.choice(C.AWNINGS)
    awnings = {}
    for d, fixed, start, length in visible:
        for t in range(start, start + length):
            x, y = (fixed, t) if d == "W" else (t, fixed)
            if (x, y) not in door_at:
                awnings[(x, y)] = awning[d]
    d, fixed, start, length = max(visible, key=lambda r: r[3])
    fits = [s for s in C.GAME_SIGNS.get(d, ()) if len(s) <= length]
    sign = {}
    if fits:
        strip = rng.choice(fits)
        first = start + (length - len(strip)) // 2
        sign = {((fixed, first + j) if d == "W" else (first + j, fixed)): tile
                for j, tile in enumerate(strip)}
    return sign, awnings


# Tall, full-height, or wide storefront windows that standard 1-tile curtains
# and blinds do not fit (they float in the middle or hang past the glass).
_NO_CURTAIN_WINDOWS = frozenset({
    "fixtures_windows_01_048", "fixtures_windows_01_050",
    "fixtures_windows_metal_010", "fixtures_windows_metal_011",
    "fixtures_windows_white_016", "fixtures_windows_white_017",
    "fixtures_windows_white_020", "fixtures_windows_white_021",
    "fixtures_windows_white_022", "fixtures_windows_white_023",
    "fixtures_windows_wood_016", "fixtures_windows_wood_017",
})


def _window_allows_curtains(entry: dict | None) -> bool:
    if not entry:
        return True
    tiles = entry.get("tiles") or {}
    return not any(t in _NO_CURTAIN_WINDOWS for t in tiles.values())


def _add(entries: list[dict], entry: dict | None) -> int:
    """The 1-based index of `entry` in the tile-entry table, appending it if it
    is not there yet; 0, BuildingEd's "none", for no entry."""
    if not entry:
        return 0
    C._complete_window_cutouts(entry)
    if entry in entries:
        return entries.index(entry) + 1
    entries.append(entry)
    return len(entries)


# How many room kinds in a building carry wall trim. Knox County's schools
# How many different interior wall sets one building uses. Knox County's
# figure, measured over 77 buildings in Muldraugh, is 4.48.
#
# A mall is the exception: every unit in it is let to somebody else and
# painted to suit, and the game's own runs to 117 different wall tiles in the
# one building where an ordinary house has a dozen. It gets one per room kind
# instead, out of the whole list.
INTERIOR_WALLS_PER_BUILDING = 4
# One per storey for a mall concourse, so the ground floor seen through the
# atrium is plainly a different floor from the gallery you are standing on.
CONCOURSE_FLOORS = ("tile_cream", "tile_grey", "civic_pale", "tile_white")
WALLS_PER_KIND = {"mall": 99}
# run to 0.25 pieces of walls_interior_detailing per 10 m2 and ours to 2.43
# with every room trimmed, so about one kind in ten keeps it.
TRIM_SHARE = 0.12


def _roof_object(roof_type, depth, cap, rx, ry, rw, rh, cap_idx, slope_idx, top_idx) -> str:
    attrs = [
        ("type", "roof"), ("width", rw), ("height", rh),
        ("RoofType", roof_type), ("Depth", depth),
        ("cappedW", str(cap["cappedW"]).lower()), ("cappedN", str(cap["cappedN"]).lower()),
        ("cappedE", str(cap["cappedE"]).lower()), ("cappedS", str(cap["cappedS"]).lower()),
        ("CapTiles", cap_idx), ("SlopeTiles", slope_idx), ("TopTiles", top_idx),
        ("x", rx), ("y", ry),
    ]
    return f"  <object{_attrs(attrs)}/>"


def _settle_planned(planned: dict, storeys: list, width: int, height: int) -> dict:
    """KnoxMap UK: a planned roof piece over a storey the layout took out after
    the plan was made (a part walled off by a lift shaft: layout's
    _cut_off_by_the_shaft, upstream 1.7.6) comes down onto the storey that is
    there - a pitched one to the floor above the top storey with rooms under
    it, a flat one onto that storey. Never moved up; dormers stay."""
    def top_under(rx, ry, rw, rh):
        for lv in range(len(storeys) - 1, -1, -1):
            grid = storeys[lv].grid
            if any(grid[y][x] for y in range(max(0, ry), min(height, ry + rh))
                   for x in range(max(0, rx), min(width, rx + rw))):
                return lv
        return None
    out: dict = {}
    for lv, pieces in planned.items():
        for piece in pieces:
            roof_type, depth, _cap, rect = piece
            to = lv
            if not roof_type.startswith("Dormer"):
                top = top_under(*rect)
                if top is not None:
                    # A flat roof lies on its storey; a parapet (flat, Point5)
                    # and a pitched roof on the floor above.
                    want = top if roof_type == "FlatTop" and depth != "Point5" else top + 1
                    to = min(lv, want)
            out.setdefault(to, []).append(piece)
    return out


def render_tbx(plan: Plan | Building, name: str,
               style: dict | None = None, roof_plan: dict | None = None,
               roof: bool = True) -> str:
    """Return the complete .tbx document for a plan or a stack of them.

    `roof=False` leaves the roof out, and the roof floor with it: a basement's
    top storey has the building above it for a ceiling.

    `style` supplies this building's own exterior and interior wall materials,
    and optionally a floor that overrides the usual per-room palette. Each .tbx
    carries its own tile-entry table, so styles cost nothing globally: the
    style's entries are simply appended after the shared ones and referenced by
    their new indices.
    """
    building = plan if isinstance(plan, Building) else Building(
        width=plan.width, height=plan.height, storeys=[plan], profile=plan.profile,
        grand=plan.grand)
    storeys = building.storeys
    # A roof planned part by part, used only if the storeys really step the
    # way it was planned for (the layout falls back to one height when the
    # tallest part has no room for stairs).
    planned = (roof_plan or {}).get("pieces") if getattr(building, "stepped", False) else None
    if planned is not None:
        planned = _settle_planned(planned, storeys, building.width, building.height)

    entries = list(C.TILE_ENTRIES)
    exterior_idx = C.EXTERIOR_WALL
    interior_idx = C.INTERIOR_WALL
    floor_override = None
    window_idx = C.WINDOW
    roof_cap_idx = C.ROOF_CAP
    curtains_idx = C.CURTAINS
    front_idx = front_curtains = None
    slope_idx, top_idx, peaked = C.ROOF_SLOPE, C.ROOF_TOP, False
    trim_idx = shutters_idx = grime_idx = 0
    roof30 = False

    if style:
        C._complete_window_cutouts(style["exterior"])
        C._complete_window_cutouts(style["interior"])
        entries.append(style["exterior"])
        exterior_idx = len(entries)
        entries.append(style["interior"])
        interior_idx = len(entries)
        if style.get("floor"):
            entries.append(style["floor"])
            floor_override = len(entries)
        if style.get("window"):
            entries.append(style["window"])
            window_idx = len(entries)
        curtains_idx = _add(entries, style.get("curtains")) if "curtains" in style else C.CURTAINS
        if not _window_allows_curtains(style.get("window")):
            curtains_idx = 0
        # Taller buildings of a kind take bigger windows: the last row whose
        # storey count this building reaches.
        for levels, entry, curtains in style.get("windows_by_levels") or ():
            if len(storeys) >= levels and levels > 1:
                window_idx = _add(entries, entry)
                curtains_idx = _add(entries, curtains) if _window_allows_curtains(entry) else 0
        trim_idx = _add(entries, style.get("trim"))
        shutters_idx = _add(entries, style.get("shutters"))
        grime_idx = _add(entries, style.get("grime"))
        if style.get("roof"):
            kit = style["roof"]
            if kit.get("slopes"):
                slope_idx = _add(entries, kit["slopes"])
            top_idx = _add(entries, kit["tops"])
            peaked = bool(kit.get("peaked"))
            # 30-degree roofs only where the gable ends have 30-degree tiles.
            roof30 = "CapPeak30S1" in ((kit.get("caps") or {}).get("tiles") or {})                 and "Slope30S1" in ((kit.get("slopes") or {}).get("tiles") or {})
        if style.get("shop_front"):
            entry, curtains = style["shop_front"]
            front_idx = _add(entries, entry)
            front_curtains = _add(entries, curtains) if _window_allows_curtains(entry) else 0
    # Garages use the stock low shingled gable, independent of their wall style.
    garage_only = bool(building.rooms) and all(r.kind == "garage"
                                               for r in building.rooms) and not (style or {}).get("lockups")
    # A hangar keeps the flat roof but not what usually stands on one. The
    # game's own airfield roofs its hangar in shallow pale metal and its
    # terminal flat; a house gable kit over a twenty-six tile span is
    # thirteen tiles tall, which is a barn. Flat and bare is the nearer of
    # the two, and the air handling units are what made it read as a
    # distribution shed.
    hangar = bool(building.rooms) and any(r.kind == "hangar"
                                          for r in building.rooms)
    garage_kit = next(s["roof"] for s in C.HOUSE_STYLES if s["name"] == "brick") if garage_only else None
    if garage_kit:
        # The gable ends are the garage's own wall, not white clapboard: the caps
        # of the style its walls are made of, when it has the low-pitch tiles.
        # A house style built of the same wall wins: the industrial kit's own
        # gable tiles are cream whatever the walls are (cream gables on brick).
        wall = entries[exterior_idx - 1]["tiles"].get("West")
        own_caps = next((s["roof"]["caps"] for s in C.HOUSE_STYLES
                         if wall and s["exterior"]["tiles"].get("West") == wall
                         and "CapPeak30S1" in ((s.get("roof") or {}).get("caps") or {}).get("tiles", {})),
                        None) or ((style or {}).get("roof") or {}).get("caps") or {}
        if "CapPeak30S1" not in (own_caps.get("tiles") or {}):
            own_caps = next(s["roof"]["caps"] for s in C.HOUSE_STYLES if s["name"] == "clapboard")
        garage_kit = dict(garage_kit, caps=own_caps)
        slope_idx = _add(entries, garage_kit["slopes"])
        top_idx = _add(entries, garage_kit["tops"])
        peaked = roof30 = True
    # With Erika's Tiles, a shop front is a wall of glass in a painted frame,
    # not windows set in brick, and a sign hangs over it.
    runs: list[tuple[str, int, int, int]] = []
    glazed: set[tuple[int, int, str]] = set()
    user_tiles: dict[int, dict[tuple[int, int], str]] = {}
    store_ext = store_int = store_door = 0
    # KnoxMap UK: a home's own front door (regional_uk.front_door) in its one
    # front door (front_door_at, below); back doors and inside doors stay vanilla's.
    home_door = _add(entries, ((style or {}).get("flats_parts") or {}).get("entrance")   # (flats2) a block's
                     or (style or {}).get("front_door"))                                # communal door
    # A part in a wall of its own (a church's brick tower): every outside edge
    # of it, on every storey, as a one-tile wall in that wall.
    accent = (roof_plan or {}).get("accent") if planned is not None else None
    # KnoxMap UK: more parts in walls of their own (a landmark's timber-framed rear
    # wings, landmark_uk.py `walls.parts`), each as the tower's accent.
    accents = ([accent] if accent else []) + list((roof_plan or {}).get("accents") or [])
    # KnoxMap UK: a house's upper floors in a wall of their own (regional_uk
    # `upper`; with no roof plan, from its style: the ridge along its longer side).
    up = (roof_plan or {}).get("upper")
    house_upper = (style or {}).get("house_upper")
    if not up and house_upper and len(storeys) > 1:
        from . import regional_uk
        cells = {(x, y) for y, row in enumerate(storeys[0].grid) for x, v in enumerate(row) if v}
        ridge = "WE" if building.width >= building.height else "NS"
        up = regional_uk.upper_accents(house_upper["entry"], cells,
                                       [(cells, ridge)] if house_upper.get("sides") == "long" else None)
    if up:
        accents.extend(up if isinstance(up, list) else [up])
    accent_ids = [_add(entries, a["entry"]) for a in accents]
    # KnoxMap UK: a British shop front (regional_uk `uk_storefront`, asset_creator's
    # commercial_kit): the run square by square - a pilaster at its first and last
    # square, panes between, the door frame where the shop door is - and its fascia
    # (regional_uk.fascia_tiles) on the wall furniture of every run the street sees.
    uk_front = (style or {}).get("uk_storefront")
    uk_ids: dict = {}
    # A British shop front takes the place of Erika's and of the game's awnings and signs.
    uk_shop = bool(uk_front and storeys and storeys[0].shop_front)
    erika = _erika_ready()
    melos = _melos_ready()
    storefronts = (
        (list(C.ERIKA_STOREFRONTS) if erika else [])
        + (list(getattr(C, "MELOS_STOREFRONTS", ())) if melos else [])
    )
    erika_front = bool(not uk_shop and front_idx and storefronts and storeys[0].shop_front)
    if uk_shop:
        from . import regional_uk
        uk_ids = {k: _add(entries, uk_front[k]) for k in ("start", "pane", "end", "start_in", "pane_in", "end_in")}
        store_door = _add(entries, uk_front["door"])
        runs = [r for r in _storefront_runs(storeys[0], storeys[0].doors) if r[3] >= 2]
        grid = storeys[0].grid

        def seen(d, fixed, start):
            return ((d == "N" and (fixed >= len(grid) or not grid[fixed][start]))
                    or (d == "W" and (fixed >= len(grid[0]) or not grid[start][fixed])))
        fascia = (style or {}).get("uk_fascia")
        # The sign on the longest run the street sees; the others the board alone
        # (a front that steps back read as two shops of the same name).
        signed = max((r for r in runs if seen(*r[:3])), key=lambda r: r[3], default=None)
        signs_on = list(runs)
        if (style or {}).get("superstore"):
            # A superstore is brick with one glazed entrance bay (review 2026-10-20: 40
            # squares of glass read as a car showroom): the glass ENTRANCE squares round
            # the shop door, the sign still over the whole front.
            # One entrance: the lobby that stands out of the front where the footprint has
            # one (_lobby: glass round its three sides, the pair of doors in its front, the
            # sign over it); else the signed run's bay; the store's other front runs brick.
            side = None if not signed else ("S" if signed[0] == "N" else "E")
            lobby = _lobby(grid, side) if side else None
            if lobby:
                runs, lobby_doors = lobby
                signed = runs[0]
                signs_on = list(runs)
                for dd in lobby_doors:
                    if dd not in storeys[0].doors:
                        storeys[0].doors.append(dd)
            else:
                signs_on = [signed] if signed else []
                runs = [_entrance(signed, storeys[0].doors)] if signed else []
            # KnoxMap UK (2026-10-26): the shop windows superstore_uk set along the front, each
            # run of them a framed bay of its own between brick piers; no fascia over them
            bays = _window_bays(storeys[0].windows, glazed | {e for r in runs for e in _run_edges(r)})
            runs = runs + bays
            signs_on = signs_on + [None] * len(bays)
        for (d, fixed, start, length), full in zip(runs, signs_on):
            glazed.update((fixed, t, d) if d == "W" else (t, fixed, d)
                          for t in range(start, start + length))
            if not seen(d, fixed, start) or full is None:
                continue
            d, fixed, start, length = full                  # the sign along the whole front
            level = 0
            if full == signed:
                board = regional_uk.fascia_tiles(fascia, length)
                level = regional_uk.fascia_level(fascia, length)
            else:
                board = ([(fascia["plain"]["W"], fascia["plain"]["N"])] * length
                         if fascia and fascia.get("plain") else None)
            for j, (west, north) in enumerate(board or ()):
                if not (west if d == "W" else north):
                    continue
                t = start + j
                user_tiles.setdefault(level, {})[(fixed, t) if d == "W" else (t, fixed)] = west if d == "W" else north
    elif erika_front:
        rng = random.Random(name)
        # KnoxMap UK: a colour the building's data chose (regional_uk.py
        # `storefront`, the colour's sheet); any of its frames.
        sheet = (style or {}).get("storefront")
        pool = [s for s in storefronts
                if sheet and s[0]["tiles"]["West"].startswith(sheet + "_")]
        ext, inte, door = rng.choice(pool or storefronts)
        store_ext, store_int, store_door = _add(entries, ext), _add(entries, inte), _add(entries, door)
        # A one-tile run is a step in a slanted wall, not a shop window.
        runs = [r for r in _storefront_runs(storeys[0], storeys[0].doors) if r[3] >= 2]
        for d, fixed, start, length in runs:
            glazed.update((fixed, t, d) if d == "W" else (t, fixed, d)
                          for t in range(start, start + length))
        # The sign goes on the longest run the street can see, one storey up
        # so it hangs above the glass. Only the south and east faces are
        # seen: a sign on a north or west wall is drawn on its inner side.
        grid = storeys[0].grid
        seen = [r for r in runs
                if (r[0] == "N" and (r[1] >= len(grid) or not grid[r[1]][r[2]]))
                or (r[0] == "W" and (r[1] >= len(grid[0]) or not grid[r[2]][r[1]]))]
        if seen and (style or {}).get("shop_signs", True):
            d, fixed, start, length = max(seen, key=lambda r: r[3])
            signs = (
                (list(C.ERIKA_SIGNS.get(d, ())) if erika else [])
                + (list(getattr(C, "MELOS_SIGNS", {}).get(d, ())) if melos else [])
            )
            fits = [s for s in signs if len(s) <= length]
            if fits:
                sign = rng.choice(fits)
                first = start + (length - len(sign)) // 2
                user_tiles[1] = {((fixed, first + j) if d == "W" else (first + j, fixed)): tile
                                 for j, tile in enumerate(sign)}
    # Without Erika's Tiles a shop front is windows in brick. The game's own
    # shop furniture has an awning to hang over the glass and a signboard to
    # hang a storey up; both are painted tiles, so they cost the file nothing
    # but their names.
    if storeys[0].shop_front and not erika_front and not uk_shop:
        sign, awnings = shopfront_dressing(storeys[0],
                                           random.Random(f"{name}:shopfront"))
        # A signboard hangs one storey up, over the glass. A single-storey shop
        # has no storey there to hang it on, and the roof floor is not a wall -
        # the sign would be painted on the slates.
        # (KnoxMap UK: no sign where the palette says none, as for Erika's.)
        if sign and len(storeys) > 1 and (style or {}).get("shop_signs", True):
            user_tiles[1] = sign
        if awnings:
            user_tiles.setdefault(0, {}).update(awnings)
    # KnoxMap UK: a repair garage's MOT board and fascia on the wall beside its shutter
    # (regional_uk._lay_signs `sign_at`; a north wall's tile in its run's square, as a fascia's)
    for x, y, d, tile in (((style or {}).get("garage") or {}).get("sign_at") or ()):
        user_tiles.setdefault(0, {}).setdefault((x, y), tile)
    # KnoxMap UK (SR1 2026-11-17; user: symmetric fronts): a detached house's front door slid
    # along its own room's wall towards the middle of its front, before the porch and the windows
    if (style and style.get("uk_map") and home_door and storeys and not uk_shop and not erika_front
            and not storeys[0].shop_front and getattr(storeys[0], "kind", None) in FRONT_KINDS
            and not style.get("blank") and not style.get("superstore") and not style.get("landmark")):
        _centre_front_door(building, style, glazed)
    # The one front door: the ground floor's outside door on the street's side
    # (build.py's street_side), else its first outside door (the layout's front).
    front_door_at = None
    if home_door and storeys:
        outside = [(x, y, d) for x, y, d in storeys[0].doors if (x, y, d) not in glazed
                   and _outside(storeys[0].grid, x, y, (x - 1, y) if d == "W" else (x, y - 1))]
        street = (style or {}).get("street_side")
        facing = [door for door in outside if _faces(storeys[0].grid, *door) == street]
        front_door_at = (facing or outside or [None])[0]
    # KnoxMap UK: a doorcase, hood or porch round it (regional_uk `door_surround`,
    # a listed building's from its listing): on the door's own square, where
    # that square is outside the house - the wall's outside then faces east
    # or south, the faces the camera sees (on a west or north front the
    # outside is the hidden side of the wall).
    surround = (style or {}).get("door_surround")
    if surround and front_door_at:
        x, y, d = front_door_at
        grid0 = storeys[0].grid
        inside = 0 <= y < len(grid0) and 0 <= x < len(grid0[0]) and grid0[y][x]
        if not inside:
            if isinstance(surround, dict):   # KnoxMap UK detail batch B: a wide porch, else the narrow one
                if not _lay_porch(storeys[0], front_door_at, surround[d], user_tiles) and surround.get("else"):
                    user_tiles.setdefault(0, {})[(x, y)] = surround["else"][0 if d == "W" else 1]
            else:
                user_tiles.setdefault(0, {})[(x, y)] = surround[0 if d == "W" else 1]
    # KnoxMap UK: bays in front of the street front's ground-floor windows
    # (regional_uk `bay`), laid as the door surround is, on a layer of their
    # own (Curtains2). The house window behind a bay stays, to open and climb
    # through (QA, 2026-10-19: taken out, it left the front a solid wall),
    # drawn invisible: the lot compiler stacks a window over every tile on its
    # square, and the vanilla one stood in front of the bay.
    # KnoxMap UK: the house's street front as one elevation (_compose_front), before the
    # bays are laid in front of its windows; its wide windows' entry (`wide_windows`).
    wide_at: set = set()
    wide_idx = 0
    roofed_at: dict = {}
    for lvl, ps in ((planned or {}).items() if planned is not None else ()):
        for rt, _d, _c, (rx, ry, rw, rh) in ps:
            if rt != "FlatTop" and not rt.startswith("Dormer"):
                roofed_at.setdefault(int(lvl), set()).update(
                    (x, y) for y in range(ry, ry + rh) for x in range(rx, rx + rw))
    if (style and style.get("uk_map") and storeys and not uk_shop and not erika_front
            and not storeys[0].shop_front and getattr(storeys[0], "kind", None) in FRONT_KINDS
            and not style.get("blank") and not style.get("superstore") and not style.get("landmark")):
        def _front_skip(lvl):
            st = storeys[lvl]
            return (set(glazed) if lvl == 0 else set()) | set(st.shop_front or ())                 | set(st.open_edge or ()) | set(st.railing or ())
        _bay = (roof_plan or {}).get("bay") or style.get("house_bay")
        _clear = bool(front_door_at and _bay_clear(user_tiles.get(0, {}).get(front_door_at[:2])))
        wide_at = _compose_front(storeys, style, _front_skip, roofed_at, _bay, _clear)
        _side_windows(storeys, style, _front_skip, roofed_at)
        for side in style.get("tower_faces") or ():
            # (tower package) a council tower's every face in the same wide windows, one rhythm
            if side != style.get("street_side"):
                wide_at |= _compose_front(storeys, dict(style, street_side=side), _front_skip, roofed_at)
        if style.get("tower_faces"):
            wide_at = _tower_rhythm(storeys, wide_at, style.get("blank_from") or len(storeys))
        if wide_at:
            from . import regional_uk
            wide_idx = _add(entries, regional_uk.wide_window_entry(style.get("wide_windows")))
            if not wide_idx:
                wide_at = set()
    if (style or {}).get("blank_from"):
        # (tower package) a council tower's plant room storey: no windows, its walls whole
        for st in storeys[style["blank_from"]:]:
            st.windows = type(st.windows)()
    tower_door = _tower_roof_door(building, style, roof_plan, entries)   # (tower package) onto the roof
    # (slabtower) recessed balconies: cut out of their rooms now, before the trims, drains and bays
    slab = _slab_recess(building, style, wide_at, (style or {}).get("blank_from") or len(storeys),
                        _recess_roofed(storeys, planned))   # (recessbal) a low-rise block's flat roof over its top storey
    slab = _recess_far(building, style, wide_at, slab, _recess_roofed(storeys, planned))   # (recessbal) far faces
    recess_sides = _recess_sides(slab)      # (recessart) a recess's side walls in its face's wall (accents)
    # KnoxMap UK: an attic's dormers over the windows of the storey below (as the front was just
    # composed), one rhythm with them (user, 2026-11-16: symmetric fronts)
    if planned is not None and (roof_plan or {}).get("dormer_eaves"):
        roof_plan = _resite_dormers(storeys, planned, roof_plan)
    bays: dict[int, dict[tuple[int, int], str]] = {}
    bay = (roof_plan or {}).get("bay") or (style or {}).get("house_bay")
    if bay and storeys:
        _lay_bays(storeys, bay, (style or {}).get("street_side"), front_door_at, user_tiles, bays,
                  bool(front_door_at and _bay_clear(user_tiles.get(0, {}).get(front_door_at[:2]))))
    # (flatart package, 2026-11-17) a block's bay towers, turret, curved corner, corner windows and
    # stair window (regional_uk.flatart_kit), with the bays: the gutters, downpipes and trims keep off
    flatart_at = (_lay_flatart(storeys, (style or {}).get("flats_parts") or {}, style, front_door_at,
                               user_tiles, bays) if not (style or {}).get("landmark") else {})
    pents: dict[int, dict[tuple[int, int], str]] = {}     # KnoxMap UK detail batch B: the pent roof
    if (style or {}).get("pent") and bays.get(0) and front_door_at:
        _lay_pent(storeys[0], style["pent"], front_door_at, user_tiles, bays, pents)
    # KnoxMap UK: a plinth, a first-floor band and an eaves cornice along the
    # outside walls the camera sees (regional_uk `wall_trim`: a listed
    # building's from its listing): one wall piece serves every storey, so
    # what belongs to one storey is laid over it, square by square - the
    # plinth on the ground floor, the band at the first floor's foot, the
    # cornice on each square's top storey, a parapet on the roof's floor
    # beside it. A square already holding a doorway or a sign keeps it.
    # KnoxMap UK: drains (regional_uk `drains`; a listed building's): a
    # downpipe at each end of every outside wall run the camera sees, from the
    # gully grate on the ground to the hopper under the eaves - on a layer of
    # its own (WallFurniture2), beside the trims on WallFurniture.
    # KnoxMap UK: eaves gutters (regional_uk `gutter`: housing_kit/gutters.py's sheet) along
    # every eave the camera sees, on the top storey under it (WallOverlay4); the downpipes
    # then stand at the gutter runs' ends and party lines, none on a gable wall.
    drains: dict[int, dict[tuple[int, int], str]] = {}
    gutters: dict[int, dict[tuple[int, int], str]] = {}
    bands: dict[int, dict[tuple[int, int], str]] = {}       # SR7: a band under a cornice (_lay_trims)
    underground = bool(storeys and (storeys[0].kind or "").startswith("basement_"))   # a basement's own .tbx
    pipes = None if underground else (style or {}).get("drains")
    gutter_kit = (style or {}).get("gutters")
    gutter_runs: list = []
    if gutter_kit and storeys and roof and not (style or {}).get("landmark"):
        pieces_by_floor = planned if planned is not None else _own_roof_pieces(
            storeys, peaked, roof30, garage_only, bool((style or {}).get("low_pitch")))
        # SR5 (2026-11-17): under an eaves overhang the gutter hangs at the overhang's lip, drawn
        # with it (_lay_overhangs): the runs only, for the downpipes
        gutter_runs = _lay_gutters(storeys, building.width, building.height, pieces_by_floor, gutter_kit,
                            {} if (style or {}).get("eaves_overhang") else gutters, bays,
                            (roof_plan or {}).get("dormers") if planned is not None else None)
    if pipes and storeys:
        if gutter_runs:
            _lay_gutter_drains(storeys, gutter_runs, pipes, drains, bays)
        else:
            _lay_drains(storeys, building.width, building.height, pipes, drains, bays)
    # KnoxMap UK (drains package, 2026-11-17): the house's soil stack (regional_uk `soil_stack`)
    # on a back or side wall, on the drains' layer, its vent on the floor over its top storey.
    # Its eaves: the gutters' squares, or where a house has none (thatch) the squares they would take.
    if (style or {}).get("soil_stack") and storeys and not underground and not (style or {}).get("landmark"):
        eaves = gutters
        if not any(gutters.values()) and roof:
            eaves = {}
            _lay_gutters(storeys, building.width, building.height, planned if planned is not None else
                         _own_roof_pieces(storeys, peaked, roof30, garage_only, bool(style.get("low_pitch"))),
                         {"main": ["-"] * 8, "dormer": ["-"] * 8}, eaves, bays, None)
        _lay_soil_stack(storeys, style["soil_stack"], style.get("street_side"), style.get("paved_near"),
                        eaves, user_tiles, bays, drains, name, bool(style.get("conservatory")))
    _flatart_hold(flatart_at, drains)       # (flatart package) its squares kept from the balconies
    # KnoxMap UK (flats package, 2026-11-17): a block's balconies or Juliet guards on its upper storeys'
    # camera-facing fronts and the door-entry panel by its communal door (regional_uk.flats_style)
    flats_at: dict[int, dict[tuple[int, int], str]] = {}
    flat_door_ids: dict = {}
    walk = None                             # (walkbal) walkable balconies: floors and rails (_walkbal_lay)
    if (style or {}).get("flats_parts") and storeys and not (style or {}).get("landmark"):
        flat_doors: dict = {}               # (flats2) {(level, x, y, d): door entry}: balcony and deck doors
        s3 = _s3_context(plan, style)       # an outside stair's surroundings, and its plan (_stairs3_deck)
        _lay_flats_parts(storeys, style["flats_parts"], style.get("paved_near"), front_door_at, user_tiles,
                         drains, flats_at, flat_doors, s3)
        flat_door_ids = {k: _add(entries, v) for k, v in flat_doors.items()}
        walk = _walkbal_lay(storeys, style["flats_parts"], flats_at, s3)
    _flatart_release(drains)
    walk = _slab_lay(slab, flats_at, flat_door_ids, entries, walk)   # (slabtower) recessed balconies' pieces
    walk = _recess_far_lay(slab, flats_at, flat_door_ids, entries, walk)   # (recessbal) the far faces' ones
    # KnoxMap UK wall details (regional_uk._wall_details): window heads and cills, a climber
    dress_heads, dress_cills, climbers_at = _wall_details(
        storeys, building, name, style, entries, window_idx, wide_at, glazed, roof_plan, planned, up,
        front_door_at, user_tiles, bays, drains, uk_shop or erika_front, gutters)
    trims = (style or {}).get("wall_trim") or {}
    if trims.get("band") and ((style or {}).get("flats_parts") or {}).get("band_every"):
        trims = dict(trims, band_every=True)       # (flats2) a mansion block's band at every floor
    if trims and storeys:
        # KnoxMap UK: squares a pitched roof listed on a storey covers (an attic's eave slopes,
        # regional_uk.roof_plan): a wall behind one is inside the roof, so it has no cornice or
        # parapet on top (they stood out of an attic's slopes as white strips, Odiham 637)
        roofed: dict = {}
        for lvl, ps in ((planned or {}).items() if planned is not None else ()):
            for rt, _d, _c, (rx, ry, rw, rh) in ps:
                if rt != "FlatTop" and not rt.startswith("Dormer"):
                    roofed.setdefault(int(lvl), set()).update(
                        (x, y) for y in range(ry, ry + rh) for x in range(rx, rx + rw))
        # (KnoxMap UK fixes 2026-11-16) the cornice along the eaves only: not up a gable wall nor
        # on an attic's gable (two white strips at two heights on the showcase's Georgian house)
        verges = _verge_edges(storeys, planned if planned is not None else _own_roof_pieces(
            storeys, peaked, roof30, garage_only, bool((style or {}).get("low_pitch")))) if roof else set()
        _lay_trims(storeys, building.width, building.height, trims, user_tiles, bays, roofed, verges, bands)
    # A depth-three flat roof walls in its storey with the cap entry's
    # CapGap tiles, which BuildingTemplates.txt sets to stucco - every top
    # floor came out stucco whatever the building was made of. Give each
    # building a cap entry whose gaps are its own exterior wall. The same gap
    # tiles are the storey-high middle of a wide gable, which regional_uk._recap
    # sets to the caps' own wall kit (a render gable over brick): keep those,
    # and with an upper wall of its own (render, tile-hanging above brick) a
    # house's gaps are that upper wall (review 2026-11-15: a buff brick strip
    # up the middle of a rendered gable).
    ext_tiles = entries[exterior_idx - 1]["tiles"]
    if ext_tiles.get("West") and ext_tiles.get("North"):
        base = (garage_kit or (style or {}).get("roof") or {}).get("caps") or entries[C.ROOF_CAP - 1]
        cap = dict(base["tiles"])
        first_up = (up[0] if isinstance(up, list) else up) if up else {}
        upper_tiles = first_up.get("entry", {}).get("tiles", {})
        if upper_tiles.get("West") and upper_tiles.get("North"):
            cap["CapGapE3"], cap["CapGapS3"] = upper_tiles["West"], upper_tiles["North"]
        elif not (garage_kit is None and str(cap.get("CapGapE3", "")).startswith("walls_house_uk_")):
            cap["CapGapE3"], cap["CapGapS3"] = ext_tiles["West"], ext_tiles["North"]
        entries.append({"category": "roof_caps", "tiles": cap})
        roof_cap_idx = len(entries)

    ed2_gable = _ed2_gable_entry(entries, style, roof_cap_idx)    # KnoxMap UK ED2: gable panels
    # KnoxMap UK: a roof planned from regional data has its own stacks (build.py: uk.chimney_tiles,
    # laid as loose tiles), and a planned stepped roof no plant: no game chimney on either.
    uk_stacks = bool((roof_plan or {}).get("pieces")) or bool((style or {}).get("no_chimney"))
    if peaked and not garage_only and planned is None and not uk_stacks:
        rooftop = _chimneys(storeys[-1].grid, building.width, building.height, name)
    elif peaked or garage_only or planned is not None or hangar:
        # A hangar keeps its flat roof bare: the air handling units a flat
        # roof usually gets are what made it read as a distribution shed.
        rooftop = []
    else:
        rooftop = _rooftop(storeys[-1].grid, building.width, building.height, name)
    # Which furniture roles this building actually uses, in first-use order.
    roles: list[str] = []
    for storey in storeys:
        for role, _x, _y, _o in storey.furniture:
            if role not in roles:
                roles.append(role)
    for role, _x, _y, _o in rooftop:
        if role not in roles:
            roles.append(role)

    out: list[str] = ['<?xml version="1.0" encoding="UTF-8"?>']

    b_kind = (
        next((s.kind for s in storeys if s.kind and not s.kind.startswith("basement_")), None)
        or next((s.kind for s in storeys if s.kind), None)
    )
    stairs_rng = random.Random(f"stairs:{name}")
    uk_map = bool((style or {}).get("uk_map"))
    stairs_idx = C.STAIRS if uk_map else C.stairs_for_kind(b_kind, stairs_rng)     # KnoxMap UK: one flight
    building_attrs = [
        ("version", VERSION),
        ("width", building.width),
        ("height", building.height),
        ("ExteriorWall", exterior_idx),
        ("ExteriorWallTrim", trim_idx),
        ("Door", C.DOOR),
        ("DoorFrame", C.DOOR_FRAME),
        ("Window", window_idx),
        ("Curtains", curtains_idx),
        ("Shutters", shutters_idx),
        ("Stairs", stairs_idx),
        ("RoofCap", roof_cap_idx),
        ("RoofSlope", slope_idx),
        ("RoofTop", top_idx),
        ("GrimeWall", grime_idx),
    ]
    # A floor per room kind, drawn once for this building from the shares the
    # game lays them in (layout.FLOOR_CHOICES). One house keeps one floor per
    # kind so it reads as one house; the next house down the street draws
    # again. A style's own floor still overrides the lot. This has to happen
    # before the tile entries are written out below, and before used_tiles is
    # counted, or the new entries never reach the file.
    from .layout import KIND_FLOOR_CHOICES

    # What sort of building this is, for the rooms it floors differently: a
    # station's corridor is not somebody's hallway.
    of_kind = KIND_FLOOR_CHOICES.get(
        next((s.kind for s in storeys if s.kind), None) or "", {})
    # The style's floor is the building's default, not its whole story. It
    # used to override every room, which meant a school, a shop, a civic
    # building and a block of flats each had one floor throughout - a shop
    # tile down a school corridor, one carpet over a flat's bathroom and its
    # kitchen alike - and none of the per-room floors below ever applied to
    # them. Knox County gives a bathroom 18 different floors and a kitchen 35.
    # A room with a floor of its own takes it; the rest fall back to the
    # style's.
    # Which room kinds this building trims (see InteriorWallTrim below).
    trim_rng = random.Random(
        _stable_seed(name, building.width, building.height, 'trim'))
    trimmed = {k for k in sorted({r.kind for r in building.rooms})
               if trim_rng.random() < TRIM_SHARE}
    room_floor: dict[str, int] = {}
    pick_rng = random.Random(
        _stable_seed(name, len(building.rooms), building.width,
                     building.height))
    for kind in sorted({r.kind for r in building.rooms}):
        options = floor_options(kind, of_kind, getattr(building, "grand", False))
        if not options:
            continue
        if building.profile:
            choice = pick_rng.choices(
                options, weights=[building.profile.floor_weight(option)
                                  for option in options], k=1)[0]
        else:
            choice = pick_rng.choice(options)
        entries.append(C.floor_entry(choice))
        room_floor[kind] = len(entries)

    # A mall's concourse runs the same floor on every storey in Knox County,
    # which reads as one surface when two of them are in view at once and the
    # opening is all that tells them apart. Each storey gets its own here, so
    # a glance down the atrium shows which floor is which.
    storey_floor: dict[int, int] = {}
    if any(r.kind == "concourse" for r in building.rooms):
        for level in range(len(storeys)):
            name_ = CONCOURSE_FLOORS[level % len(CONCOURSE_FLOORS)]
            entries.append(C.floor_entry(name_))
            storey_floor[level] = len(entries)
    level_of = {id(r): lvl for lvl, st in enumerate(storeys) for r in st.rooms}

    # Interior walls, room by room. InteriorWall has always been a per-room
    # attribute here and every room was given the same one, so a building was
    # one colour throughout however many its style could have used. Knox
    # County paints 4.48 different sets into a single building - a kitchen is
    # not the colour of the bedroom next door - over 9 in all. A few are dealt
    # out per room kind rather than per room, so two bedrooms match and the
    # kitchen does not, the way the floors above already work.
    room_wall: dict[str, int] = {}
    palette = [interior_idx]
    spare = [e for e in C.INTERIOR_WALLS
             if not style or e != style.get("interior")]
    # KnoxMap UK (in game, 2026-10-19): not a shop's glass walls inside a home.
    if getattr(storeys[0], "kind", None) in (None, "house", "apartment", "shed", "barn"):
        spare = [e for e in spare
                 if not str((e.get("tiles") or {}).get("West", "")).startswith("walls_commercial")]
    pick_rng.shuffle(spare)
    kinds_here = sorted({r.kind for r in building.rooms})
    want = min(WALLS_PER_KIND.get(getattr(storeys[0], "kind", None) or "",
                                  INTERIOR_WALLS_PER_BUILDING),
               len(kinds_here))
    if (style or {}).get("one_interior"):
        want = 1                                # KnoxMap UK: a landmark's one plaster (landmark_uk.py)
    for entry in spare[:max(0, want - 1)]:
        entries.append(entry)
        palette.append(len(entries))
    for i, kind in enumerate(kinds_here):
        # A mall gives each trade its own; everywhere else they share a few.
        room_wall[kind] = (palette[i % len(palette)] if want >= len(kinds_here)
                           else pick_rng.choice(palette))

    # KnoxMap UK: a landmark's own floors, room by room, and its windows,
    # window by window (landmark_uk.py).
    own_floor = {id(r): _add(entries, {"category": "floors", "tiles": {"Floor": r.landmark_floor}})
                 for r in building.rooms if getattr(r, "landmark_floor", None)}
    # KnoxMap UK: a room's own interior walls (fitout_uk.dress: a pub's flock, a chippy's
    # tiles), each set once; the set has its own skirting, so the room takes no trim
    own_wall = {id(r): _add(entries, r.interior_wall)
                for r in building.rooms if getattr(r, "interior_wall", None)}
    own_window = {(lvl, at): _add(entries, entry) for lvl, st in enumerate(storeys)
                  for at, entry in (getattr(st, "window_entries", None) or {}).items()}
    # KnoxMap UK: an attic's dormers (regional_uk.roof_plan `dormers`): their cheeks and
    # fronts walls of their own (regional_uk.dormer_walls), a window in each front square,
    # and their roofs laid over the roof (`painted`, the covering the main roof's).
    dormer_plan = list((roof_plan or {}).get("dormers") or []) if planned is not None else []
    dormer_cov = "tile"
    dormer_ids: dict = {}
    if dormer_plan or (roof_plan or {}).get("painted"):
        from . import regional_uk
        slope_tiles = (entries[slope_idx - 1].get("tiles") or {}) if 0 < slope_idx <= len(entries) else {}
        dormer_cov = regional_uk.dormer_covering(slope_tiles.get("SlopeS1", ""))
        if dormer_plan:
            # the pockets' inside faces: white plaster, an interior wall entry (validate_tbx)
            dormer_ids["plaster"] = _add(entries, dict(regional_uk.wall_entry(
                "walls_house_uk_01_render_white_000", "walls_house_uk_01_render_white_016"),
                category="interior_walls"))
        for d in dormer_plan:
            for name in regional_uk.dormer_walls(d["kind"], dormer_cov):
                if name not in dormer_ids:
                    dormer_ids[name] = _add(entries, regional_uk.wall_entry(name + "_000", name + "_016"))
            cheek_wall = regional_uk.dormer_walls(d["kind"], dormer_cov)[1]
            wide = regional_uk.dormer_window_entry(d["kind"], len(d["front"]))
            dormer_ids[("window", d["kind"], len(d["front"]))] = _add(entries, wide) if wide else window_idx
            for edge in d.get("cut") or ():
                cut = regional_uk.dormer_cut_entry(cheek_wall, edge)
                dormer_ids[tuple(edge)] = _add(entries, cut) if cut else dormer_ids[cheek_wall]

    flat_floors, flat_walls = {}, {}
    apartment_floors = KIND_FLOOR_CHOICES.get("apartment", {})
    for storey in storeys:
        if storey.flat_furnishing_seed is None:
            continue
        for room in storey.rooms:
            if not room.unit:
                continue
            seed = f"{storey.flat_furnishing_seed}:{room.unit}"
            # Two rooms of the same kind share a finish within a flat.
            flat_walls[id(room)] = random.Random(f"{seed}:walls").choice(palette)
            options = floor_options(room.kind, apartment_floors)
            if options:
                floor_rng = random.Random(f"{seed}:{room.kind}:floor")
                if building.profile:
                    chosen = floor_rng.choices(options, weights=[
                        building.profile.floor_weight(option) for option in options], k=1)[0]
                else:
                    chosen = floor_rng.choice(options)
                flat_floors[id(room)] = _add(entries, C.floor_entry(chosen))

    # Every tile entry has to be in the table before the table is written:
    # one added later indexes past the end of it.
    rails = any(st.railing for st in storeys)
    rail_idx = _add(entries, C.RAILING) if rails else 0
    rail_ext_idx = _add(entries, C.RAILING_EXT) if rails else 0
    balcony_floor = (_add(entries, C.floor_entry("concrete"))
                     if any(r.is_balcony for r in building.rooms) else 0)
    stalls = any(st.stalls for st in storeys)
    stall_wall = _add(entries, {"category": "interior_walls", "tiles": {
        "West": "fixtures_bathroom_01_040", "North": "fixtures_bathroom_01_044",
        "WestDoor": "fixtures_bathroom_01_043", "NorthDoor": "fixtures_bathroom_01_042"}}) if stalls else 0
    stall_door = _add(entries, {"category": "doors", "tiles": {
        "West": "fixtures_bathroom_01_048", "North": "fixtures_bathroom_01_049",
        "WestOpen": "fixtures_bathroom_01_050", "NorthOpen": "fixtures_bathroom_01_051"}}) if stalls else 0

    out.append(f"<building{_attrs(building_attrs)}>")

    for entry in entries:
        out.append(f' <tile_entry category={quoteattr(entry["category"])}>')
        for enum_name, tile in entry["tiles"].items():
            out.append(f'  <tile enum={quoteattr(enum_name)} tile={quoteattr(tile)}/>')
        out.append(" </tile_entry>")

    for role in roles:
        # BuildingWriter only writes a layer when it is not the default. Leaving
        # it off a wall piece drops it onto the floor layer, which is how light
        # switches, paintings and mirrors ended up standing mid-room.
        layer = C.FURNITURE_LAYERS.get(role, "Furniture")
        out.append(" <furniture>" if layer == "Furniture"
                   else f" <furniture layer={quoteattr(layer)}>")
        # All four facings, in the order BuildingWriter emits them. Writing only
        # W and N leaves the E/S slots empty, so any object facing that way
        # renders as nothing at all.
        for orient in ("W", "N", "E", "S"):
            tiles = C.FURNITURE[role].get(orient)
            if not tiles:
                continue
            out.append(f'  <entry orient="{orient}">')
            for key, tile in tiles.items():
                dx, dy = key.split(",")
                out.append(f'   <tile x="{dx}" y="{dy}" name={quoteattr(tile)}/>')
            out.append("  </entry>")
        out.append(" </furniture>")

    painted = getattr(building, "painted", None) or {}         # KnoxMap UK: landmark_uk.py's pieces
    if (roof_plan or {}).get("painted") and planned is not None:
        # The dormers' roofs and rooflights (regional_uk.roof_plan), on the roof layer of
        # their floor: laid after that floor's roof tiles.
        painted = {lvl: {name: dict(tiles) for name, tiles in layers.items()} for lvl, layers in painted.items()}
        for lvl, tiles in roof_plan["painted"].items():
            layer = painted.setdefault(int(lvl), {}).setdefault("RoofTop", {})
            for at, tile in tiles.items():
                layer.setdefault(tuple(at), tile.replace("{cov}", dormer_cov))
    # KnoxMap UK detail batch B: bargeboards and finials on the gables the camera sees, as painted roof layers
    barge = (style or {}).get("bargeboards")
    if barge and roof and storeys and not (style or {}).get("landmark"):
        laid = _lay_barges(storeys, planned if planned is not None else _own_roof_pieces(
            storeys, peaked, roof30, garage_only, bool((style or {}).get("low_pitch"))), barge)
        if laid:
            painted = {lvl: {n: dict(t) for n, t in layers.items()} for lvl, layers in painted.items()}
            for lvl, layers in laid.items():
                for lname, tiles in layers.items():
                    painted.setdefault(lvl, {}).setdefault(lname, {}).update(tiles)
    # SR5 (2026-11-17): eaves and verge overhangs (regional_uk.overhang_kit), on roof layers
    if (style or {}).get("eaves_overhang") and roof and storeys and not (style or {}).get("landmark"):
        laid = _lay_overhangs(storeys, building.width, building.height, planned if planned is not None else
                              _own_roof_pieces(storeys, peaked, roof30, garage_only,
                                               bool((style or {}).get("low_pitch"))), style["eaves_overhang"], bays)
        if laid:
            painted = {lvl: {n: dict(t) for n, t in layers.items()} for lvl, layers in painted.items()}
            for lvl, layers in laid.items():
                for lname, tiles in layers.items():
                    painted.setdefault(lvl, {}).setdefault(lname, {}).update(tiles)
    # KnoxMap UK external details batch ED2: crested ridges and finials, eaves courses
    if (style or {}).get("ridge_crest") or (style or {}).get("eaves_course"):
        from .buildtiles import _window_variant
        from . import regional_uk as _ed2_ruk
        _ed2_main = ((entries[window_idx - 1] if 0 < window_idx <= len(entries) else {}).get("tiles") or {})
        _ed2_wide = (_ed2_ruk.wide_window_entry((style or {}).get("wide_windows")) or {}).get("tiles") or {}

        def _ed2_shape(level, edge):
            tiles = _ed2_wide if (level, edge) in wide_at else _ed2_main
            return _window_variant(tiles.get("West" if edge[2] == "W" else "North", "") or "")
        painted = _ed2_details(painted, storeys, building.width, building.height, style,
                               (planned if planned is not None else _own_roof_pieces(
                                   storeys, peaked, roof30, garage_only, bool((style or {}).get("low_pitch"))))
                               if roof else None, bays, _ed2_shape, roof_plan)
    # KnoxMap UK ED34: quoins and a wall plaque (regional_uk.ed34_style), painted under the trims
    painted = _ed34_paint(painted, storeys, style, front_door_at, user_tiles, bays)
    # KnoxMap UK ED5: an alarm box, meter boxes, a satellite dish, hanging baskets, window boxes
    painted = _ed5_paint(painted, storeys, style, front_door_at, user_tiles, bays, drains, climbers_at, pents,
                         _ed5_shape_fn(entries, window_idx, wide_at, style), glazed, roofed_at)
    painted = _tower_rooftop(painted, roof_plan, style, tower_door)   # (tower package) a tower's roof plant
    _tower_columns(storeys, style, user_tiles)             # (tower package) its recessed ground floor's columns
    painted = _tower_parapet(painted, roof_plan, style, user_tiles)   # (tower package) a parapet that holds
    painted = _slab_canopy(painted, roof_plan, style, user_tiles, slab)   # (slabtower) a slab's roof edge
    _recess_trims(user_tiles, bands, slab, (style or {}).get("wall_trim") or {}, len(storeys))   # (recessbal)
    names = sorted({t for layer in (user_tiles, drains, bays, gutters, dress_heads, dress_cills, climbers_at, pents,
                                    bands, flats_at)
                    for tiles in layer.values() for t in tiles.values()}
                   | {t for layers in painted.values() for tiles in layers.values() for t in tiles.values()})
    name_idx = {t: str(i + 1) for i, t in enumerate(names)}
    role_idx = {r: i for i, r in enumerate(roles)}
    if names:
        out.append(" <user_tiles>")
        out.extend(f"  <tile tile={quoteattr(t)}/>" for t in names)
        out.append(" </user_tiles>")

    def user_tile_layer(level: int, which=None, layer="WallFurniture") -> str | None:
        tiles = (user_tiles if which is None else which).get(level)
        if not tiles:
            return None
        cols, rows = building.width + 1, building.height + 1
        text = ["\n"]
        for y in range(rows):
            row = [name_idx[tiles[(x, y)]] if (x, y) in tiles else "0"
                   for x in range(cols)]
            text.append(",".join(row) + ("," if y < rows - 1 else "") + "\n")
        return f'  <tiles layer="{layer}">' + "".join(text) + "</tiles>"

    used = " ".join(str(i) for i in range(1, len(entries) + 1))
    out.append(f" <used_tiles>{used}</used_tiles>")
    used_f = " ".join(str(i) for i in range(len(roles)))
    out.append(f" <used_furniture>{used_f}</used_furniture>")

    # A hall open to its roof (knoxbuild/regional_uk.py): rooms on the upper
    # storeys that lie over it get no floor - their walls stand, the inside
    # is one tall space - and the rooms under them no ceiling.
    voids = (roof_plan or {}).get("void") if planned is not None else None
    void_ids, open_ids = set(), set()
    if voids:
        for lvl, st in enumerate(storeys):
            cells_of: dict[int, list] = {}
            for y, row in enumerate(st.grid):
                for x, v in enumerate(row):
                    if v:
                        cells_of.setdefault(v, []).append((x, y))
            here, above = voids.get(lvl, set()), voids.get(lvl + 1, set())
            for v, cells in cells_of.items():
                room = st.rooms[v - 1]
                if here and sum(c in here for c in cells) >= VOID_SHARE * len(cells):
                    void_ids.add(id(room))
                if above and sum(c in above for c in cells) >= VOID_SHARE * len(cells):
                    open_ids.add(id(room))

    def open_tile(level, x, y):
        """A tile of an upper storey that is part of the hall's open space."""
        if not void_ids or (x, y) not in voids.get(level, ()):
            return False
        v = storeys[level].grid[y][x] if 0 <= y < building.height and 0 <= x < building.width else 0
        return bool(v) and id(storeys[level].rooms[v - 1]) in void_ids

    for room in building.rooms:
        floor_idx, _label, _ = ROOM_STYLE[room.kind]
        floor_idx = room_floor.get(room.kind, floor_idx)
        # The shipped templates set Name identical to InternalName; the room
        # name is what reaches the game's room definitions, so don't get
        # creative with it.
        # An open-plan flat's one room is ours; the game knows it as a living
        # room, and the name is what its loot tables key off (layout.ROOM_NAME).
        from .layout import ROOM_NAME
        game_name = ROOM_NAME.get(room.kind, room.kind)
        room_attrs = [
            ("Name", game_name),
            ("InternalName", game_name),
            ("Color", C.ROOM_COLORS[room.kind]),
            ("InteriorWall", own_wall.get(id(room)) or flat_walls.get(id(room), room_wall.get(room.kind, interior_idx))),
            # Skirting and picture rail. Set on every room it came to 2.43
            # pieces per 10 m2 against Knox County's 0.25 - a band of
            # detailing round every wall of every room, which at a distance
            # reads as fittings hung all the way along. Only some rooms get
            # it, drawn once per building per kind so one room is not
            # trimmed and the one next door bare.
            ("InteriorWallTrim",
             C.INTERIOR_WALL_TRIM if room.kind in trimmed and id(room) not in own_wall else 0),
            # A room with a floor of its own first, then the style's, then
            # the room kind's own default.
            ("Floor", 0 if id(room) in void_ids else (
             (balcony_floor if room.is_balcony else 0)
             or (storey_floor.get(level_of.get(id(room)), 0)
              if room.kind == "concourse" else 0)
             or own_floor.get(id(room)) or flat_floors.get(id(room)) or room_floor.get(room.kind)
             or floor_override or floor_idx)),
            ("GrimeFloor", 0),
            ("GrimeWall", 0),
            # A concourse has no ceiling: it is open to the storey above, and
            # BuildingEd draws a room's ceiling on the floor above it - which
            # laid a lid straight across the hole and hid the ground floor
            # the hole is cut to show. Nor has a hall's, open to its roof.
            ("Ceiling", 0 if room.kind == "concourse" or id(room) in void_ids
             or id(room) in open_ids or room.is_balcony else C.CEILING),
        ]
        out.append(f" <room{_attrs(room_attrs)}/>")

    attic: list[str] = []
    # pitched roofs over a lower storey's exposed part stand on the floor above that storey,
    # as the top storey's stand on the roof floor
    above_roofs: dict[int, list[str]] = {}
    for level, storey in enumerate(storeys):
        out.append(" <floor>")
        out.extend(above_roofs.pop(level, []))
        for sx, sy, facing in storey.stalls:
            if facing == "N":
                walls = [(sx, sy + 1, "W")]
                if sx > 0 and storey.grid[sy][sx - 1] == storey.grid[sy][sx]:
                    walls.append((sx, sy, "N"))
                if sx + 1 < storey.width and storey.grid[sy][sx + 1] == storey.grid[sy][sx]:
                    walls.append((sx + 1, sy, "N"))
                door_x, door_y = sx, sy + 1
            else:
                walls = [(sx + 1, sy, "N")]
                if sy > 0 and storey.grid[sy - 1][sx] == storey.grid[sy][sx]:
                    walls.append((sx, sy, "W"))
                if sy + 1 < storey.height and storey.grid[sy + 1][sx] == storey.grid[sy][sx]:
                    walls.append((sx, sy + 1, "W"))
                door_x, door_y = sx + 1, sy
            for x, y, d in walls:
                out.append("  <object" + _attrs([
                    ("type", "wall"), ("length", 1), ("InteriorTile", stall_wall),
                    ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", x), ("y", y),
                    ("dir", d), ("Tile", 0)]) + "/>")
            out.append("  <object" + _attrs([
                ("type", "door"), ("FrameTile", 0), ("x", door_x), ("y", door_y),
                ("dir", facing), ("Tile", stall_door)]) + "/>")
        
        # The three doors _widen_vehicle_entry cut into one wide opening are
        # still three door objects - BuildingEd has no object that spans more
        # than one tile - but each takes its own third of the garage door
        # tile instead of all three using the plain house door.
        garage_tiles = sorted(getattr(storey, "garage_door_tiles", ()),
                              key=lambda edge: edge[0] if edge[2] == "N" else -edge[1])

        for x, y, direction in storey.doors:
            # No door out into a hall's open space: it would open onto a drop.
            back = (x - 1, y) if direction == "W" else (x, y - 1)
            if open_tile(level, x, y) or open_tile(level, *back):
                continue
            # In the shop glass: a glass door, framed by the glass wall itself.
            shop_door = level == 0 and (x, y, direction) in glazed
            garage_pos = (garage_tiles.index((x, y, direction))
                          if (x, y, direction) in garage_tiles else None)
            if garage_pos is not None:
                # IsoDoor links panels along +x for N walls and -y for W walls.
                garage_slot = garage_pos % len(C.GARAGE_DOOR)
                # Garage sprites supply their own frame; clear the single-door jambs.
                out.append("  <object" + _attrs([
                    ("type", "wall"), ("length", 1), ("InteriorTile", 0),
                    ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", x), ("y", y),
                    ("dir", "N" if direction == "W" else "W"), ("Tile", 0)]) + "/>")
                attrs = [("type", "door"), ("FrameTile", 0),
                         ("x", x), ("y", y), ("dir", direction),
                         ("Tile", C.GARAGE_DOOR[garage_slot])]
            else:
                tile = store_door if shop_door else C.DOOR
                if level == 0 and (x, y, direction) == front_door_at:
                    tile = home_door
                elif (level, x, y, direction) in flat_door_ids:
                    tile = flat_door_ids[(level, x, y, direction)]     # (flats2) a balcony's or deck's door
                elif home_door and not shop_door and (style or {}).get("doors_all_front"):
                    tile = home_door            # KnoxMap UK: a landmark's doors are all its own (landmark_uk.py)
                attrs = [("type", "door"), ("FrameTile", 0 if shop_door else C.DOOR_FRAME),
                         ("x", x), ("y", y), ("dir", direction),
                         ("Tile", tile)]
            if tower_door and (level, x, y, direction) == tower_door[:4]:
                attrs = [(k, tower_door[4] if k == "Tile" else v) for k, v in attrs]   # (tower package) steel door
            out.append(f"  <object{_attrs(attrs)}/>")
            if shop_door and garage_pos is None and (style or {}).get("superstore"):
                # KnoxMap UK: a superstore's entrance is a pair of doors (review 2026-10-20):
                # the next square of the glass along the wall gets the second
                nx, ny = (x, y + 1) if direction == "W" else (x + 1, y)
                if (nx, ny, direction) in glazed and (nx, ny, direction) not in storey.doors:
                    out.append("  <object" + _attrs([("type", "door"), ("FrameTile", 0), ("x", nx), ("y", ny),
                                                     ("dir", direction), ("Tile", tile)]) + "/>")

        # The railing round the hole in this floor, one run per edge. A wall
        # object overrides what the room adjacency would have drawn, which is
        # how the shop glass below works too.
        # Nothing at all where an escalator arrives: a wall object with no
        # tile on it, which is what stops the exterior wall coming back.
        for x, y, d in sorted(storey.open_edge):
            out.append("  <object" + _attrs([
                ("type", "wall"), ("length", 1), ("InteriorTile", 0),
                ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", x), ("y", y),
                ("dir", "N" if d == "W" else "W"), ("Tile", 0)]) + "/>")
        # A party wall on this building's south or east side is drawn on the square
        # beyond it - the next house's - over that house's own north or west wall there,
        # which faces into its rooms and carries its wallpaper; ours, the outside brick,
        # won (user, 2026-10-20: in a terrace each party wall was the neighbour's
        # brick from inside). So none of ours there: the neighbour's wall is the
        # one wall on that edge, as far up as the neighbour stands (`party`).
        pgrid = storey.grid

        def ours(gx, gy):
            return 0 <= gy < len(pgrid) and 0 <= gx < len(pgrid[0]) and bool(pgrid[gy][gx])
        for x, y, d in sorted(getattr(storey, "party", ())):
            if (ours(x, y - 1) if d == "N" else ours(x - 1, y)) and not ours(x, y):
                out.append("  <object" + _attrs([
                    ("type", "wall"), ("length", 1), ("InteriorTile", 0),
                    ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", x), ("y", y),
                    ("dir", "N" if d == "W" else "W"), ("Tile", 0)]) + "/>")

        if storey.railing and rail_idx:
            for d, fixed, start, length in _edge_runs(storey.railing):
                x, y = (fixed, start) if d == "W" else (start, fixed)
                rail_attrs = [("type", "wall"), ("length", length),
                              ("InteriorTile", rail_idx), ("ExteriorTrim", 0),
                              ("InteriorTrim", 0), ("x", x), ("y", y),
                              ("dir", "N" if d == "W" else "W"),
                              ("Tile", rail_ext_idx)]
                out.append(f"  <object{_attrs(rail_attrs)}/>")

        if level == 0 and uk_ids:
            for d, fixed, start, length in runs:
                for j in range(length):
                    t = start + j
                    x, y = (fixed, t) if d == "W" else (t, fixed)
                    piece = "start" if j == 0 else "end" if j == length - 1 else "pane"
                    tile = uk_ids[piece]
                    out.append("  <object" + _attrs([
                        ("type", "wall"), ("length", 1), ("InteriorTile", uk_ids[piece + "_in"]),
                        ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", x), ("y", y),
                        ("dir", "N" if d == "W" else "W"), ("Tile", tile)]) + "/>")
        elif level == 0:
            for d, fixed, start, length in runs:
                x, y = (fixed, start) if d == "W" else (start, fixed)
                # A wall object runs along y when its dir is N, placing west
                # walls, and along x when it is W.
                attrs = [("type", "wall"), ("length", length), ("InteriorTile", store_int),
                         ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", x), ("y", y),
                         ("dir", "N" if d == "W" else "W"), ("Tile", store_ext)]
                out.append(f"  <object{_attrs(attrs)}/>")

        def room_here(x, y):
            return 0 <= y < building.height and 0 <= x < building.width and storey.grid[y][x]
        for accent, accent_idx in zip(accents, accent_ids):
            if level < accent.get("from_level", 0) or level not in accent.get("levels", range(level + 1)):
                continue
            side_off, side_on = _recess_side_walls(accent, recess_sides, level, room_here)   # (recessart)
            for x, y in sorted(accent["cells"]):
                if not room_here(x, y):
                    continue
                # (tile the wall stands on, dir): "N" puts a west wall, "W" a north one.
                # KnoxMap UK: an accent's `faces` keeps it to those sides of the
                # building (a house's upper-floor panel on its front and back only).
                faces = accent.get("faces")
                for face, (nx, ny, wx, wy, d) in zip("WENS", ((x - 1, y, x, y, "N"), (x + 1, y, x + 1, y, "N"),
                                                            (x, y - 1, x, y, "W"), (x, y + 1, x, y + 1, "W"))):
                    if faces and face not in faces or (x, y, face) in side_off:
                        continue
                    if not room_here(nx, ny):
                        out.append("  <object" + _attrs([
                            ("type", "wall"), ("length", 1), ("InteriorTile", interior_idx),
                            ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", wx), ("y", wy),
                            ("dir", d), ("Tile", accent_idx)]) + "/>")
                        for sx, sy, sd in side_on.get((x, y, face), ()):     # (recessart) the recess's sides
                            out.append("  <object" + _attrs([
                                ("type", "wall"), ("length", 1), ("InteriorTile", interior_idx),
                                ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", sx), ("y", sy),
                                ("dir", sd), ("Tile", accent_idx)]) + "/>")

        dormer_edges = set()
        if dormer_plan:
            from . import regional_uk
            for d in dormer_plan:
                if d["level"] != level:
                    continue
                front_wall, cheek_wall = regional_uk.dormer_walls(d["kind"], dormer_cov)
                # (a far dormer's near cheek, `cut`, in its piece cut to the slope it stands on)
                walls_here = ([(e[:3], dormer_ids[cheek_wall]) for e in d["cheeks"]]
                              + [(tuple(e[:3]), dormer_ids[tuple(e)]) for e in d.get("cut") or ()]
                              + [(e[:3], dormer_ids[front_wall]) for e in d["front"]])
                # the inside face white plaster (a pocket's own walls): the house's wallpaper or
                # brick at a cheek's end stood as a sliver by the window (review 2026-11-16)
                plaster = dormer_ids.get("plaster", interior_idx)
                for (wx, wy, wd), tile_id in walls_here:
                    dormer_edges.add((wx, wy, "N" if wd == "W" else "W"))
                    out.append("  <object" + _attrs([
                        ("type", "wall"), ("length", 1), ("InteriorTile", plaster),
                        ("ExteriorTrim", 0), ("InteriorTrim", 0), ("x", wx), ("y", wy),
                        ("dir", wd), ("Tile", tile_id), ("EndPost", 1)]) + "/>")
                # A window in each square of its front (a window's dir names its edge: "N"
                # the north one, where a wall's "W" does).
                # (a box's two squares one wide window, regional_uk.dormer_window_entry)
                win = dormer_ids.get(("window", d["kind"], len(d["front"])), window_idx)
                for wx, wy, wd in d["front"]:
                    # (no curtains: the house's did not fit the wide window, its rail and pelmet
                    # stood over the window head - review 2026-11-16, Alton 2689, 4377)
                    out.append("  <object" + _attrs([
                        ("type", "window"), ("CurtainsTile", 0), ("ShuttersTile", 0),
                        ("x", wx), ("y", wy), ("dir", "N" if wd == "W" else "W"),
                        ("Tile", win)]) + "/>")

        for x, y, direction in storey.windows:
            if (x, y, direction) in dormer_edges:
                continue                        # a dormer's walls have their own window (above)
            if level == 0 and (x, y, direction) in glazed:
                continue                        # the glass wall is the window
            if level >= 1 and (style or {}).get("blank_upper"):
                continue                        # KnoxMap UK: a superstore's cladding has no windows
            if (style or {}).get("superstore") and level >= 1:
                continue                        # ...and its brick none but its entrance glass and the
                                                # ground floor's windows superstore_uk set (2026-10-26:
                                                # windows in the brick, posters in them; not a glass wall)
            own = (level, (x, y, direction)) in own_window
            if (style or {}).get("blank") and not own:
                continue                        # ...nor a barn's or a farm shed's boarding (a landmark's
                                                # own windows stay: Parliament's are all described)
            tile, curtains = window_idx, curtains_idx
            if own:
                tile, curtains = own_window[(level, (x, y, direction))], 0
            if front_idx and (x, y, direction) in getattr(storey, "shop_front", ()):
                tile, curtains = front_idx, front_curtains
            elif not own and (level, (x, y, direction)) in wide_at:
                tile = wide_idx                 # one of a wide pair (_compose_front)
            attrs = [("type", "window"), ("CurtainsTile", curtains),
                     ("ShuttersTile", 0 if tile in (front_idx, wide_idx) or own else shutters_idx),
                     ("x", x), ("y", y),
                     ("dir", direction), ("Tile", tile)]
            out.append(f"  <object{_attrs(attrs)}/>")

        for role, x, y, orient in storey.furniture:
            if open_tile(level, x, y):
                continue                        # nothing to stand on
            attrs = [("type", "furniture"),
                     ("FurnitureTiles", role_idx[role]),
                     ("orient", orient), ("x", x), ("y", y)]
            out.append(f"  <object{_attrs(attrs)}/>")

        # A staircase belongs to the storey it rises from; the reader puts the
        # opening in the floor above by itself. Only N and W are valid
        # directions - Stairs::bounds returns an empty rect for anything else,
        # and an empty rect is treated as an invalid object.
        for sx, sy, sdir in building.stairs_at(level):
            dx, dy = (0, 1) if sdir == "N" else (1, 0)
            is_basement = bool(storey.kind and storey.kind.startswith("basement_"))
            # KnoxMap UK: a UK map's plans say where their stairs go (attics, landmarks)
            if not roof or is_basement or uk_map:
                has_upper = True
            elif level + 1 < len(storeys):
                above_grid = storeys[level + 1].grid
                tx, ty = sx - dx, sy - dy
                has_upper = (
                    0 <= ty < len(above_grid)
                    and 0 <= tx < len(above_grid[0])
                    and above_grid[ty][tx] > 0
                    and all(
                        0 <= sy + dy * i < len(above_grid)
                        and 0 <= sx + dx * i < len(above_grid[0])
                        and above_grid[sy + dy * i][sx + dx * i] > 0
                        for i in range(STAIR_RUN)
                    )
                )
            else:
                has_upper = False
            if has_upper:
                flight_stairs_idx = (
                    C.stairs_for_kind(storey.kind, stairs_rng)
                    if is_basement
                    else stairs_idx
                )
                attrs = [("type", "stairs"), ("x", sx), ("y", sy),
                         ("dir", sdir), ("Tile", flight_stairs_idx)]
                out.append(f"  <object{_attrs(attrs)}/>")
        for hx, hy in sorted(getattr(storey, "holes", ())):   # a plan cached before holes
            out.append(f"  <object{_attrs([('type', 'hole'), ('x', hx), ('y', hy)])}/>")

        # Roofs on the top storey only - one on each would bury every floor
        # below under a ceiling of roof tiles - and shaped to the footprint
        # rather than its bounding box, so an L-shaped building does not carry
        # a roof over its own back yard.
        # A roof over whatever of this storey has no storey above it: the
        # whole top floor, and the ledge where a tower steps back.
        above = storeys[level + 1].grid if level + 1 < len(storeys) else None
        # A square left open in the storey above - the hole down the middle of
        # a mall's upper floor - has no room there, but it is still built
        # over: roofing it would put a ceiling across the concourse and hide
        # the floor the hole exists to show.
        open_above = (storeys[level + 1].void
                      if level + 1 < len(storeys) else set())
        exposed = [[v if v and not storey.rooms[v - 1].is_balcony
                    and (above is None or not (above[y][x] or (x, y) in open_above)) else 0
                    for x, v in enumerate(row)] for y, row in enumerate(storey.grid)]
        if roof and planned is not None:
            # A roof planned part by part (knoxbuild/regional_uk.py): each part's
            # pieces on their own floor. A pitched piece on the floor above
            # its part's top storey stands among the taller part's rooms on
            # that floor, as a lower wing's roof does.
            for roof_type, depth, cap, (rx, ry, rw, rh) in planned.get(level, []):
                out.append(_roof_object(roof_type, depth, cap, rx, ry, rw, rh,
                                        _ed2_cap(roof_type, roof_cap_idx, ed2_gable), slope_idx, top_idx))
        elif roof and any(any(row) for row in exposed):
            rects = roof_rects(exposed)
            sname = str(style.get("name", "")) if style else ""
            hip_only = bool(style and not garage_only
                            and ("melos_tiles_walls_" in sname or "erika_" in sname))
            for roof_type, depth, cap, (rx, ry, rw, rh) in _roof_pieces(
                    rects, peaked and (above is None or PITCH_LOWER_ROOFS), roof30,
                    gable_only=garage_only, hip_only=hip_only,
                    low_pitch=bool((style or {}).get("low_pitch"))):
                roof_attrs = [
                    ("type", "roof"),
                    ("width", rw),
                    ("height", rh),
                    ("RoofType", roof_type),
                    ("Depth", depth),
                    ("cappedW", str(cap["cappedW"]).lower()),
                    ("cappedN", str(cap["cappedN"]).lower()),
                    ("cappedE", str(cap["cappedE"]).lower()),
                    ("cappedS", str(cap["cappedS"]).lower()),
                    ("CapTiles", roof_cap_idx),
                    ("SlopeTiles", slope_idx),
                    ("TopTiles", top_idx),
                    ("x", rx), ("y", ry),
                ]
                line = f"  <object{_attrs(roof_attrs)}/>"
                # BuildingEd measures a roof's height up from the floor it is
                # on. A flat roof at depth three on the top storey ends level
                # with its ceiling, which is right; a pitched roof there rose
                # through the top storey, its gable ends covering the upstairs
                # walls. Pitched roofs go on the roof floor above instead.
                if roof_type == "FlatTop":
                    out.append(line)
                elif above is None:
                    attic.append(line)
                else:
                    above_roofs.setdefault(level + 1, []).append(line)

        # Match BuildingWriter byte for byte: a comma follows every value
        # except the very last one, and each row ends with a newline.
        grid = building.grid_for(level)
        rooms_csv = ",\n".join(",".join(map(str, row)) for row in grid)
        out.append(f"  <rooms>\n{rooms_csv}\n</rooms>")
        for lname, which in ((DRESS_LAYERS[0], dress_heads), (DRESS_LAYERS[1], dress_cills)):
            if (layer := user_tile_layer(level, which, lname)):
                out.append(layer)
        if (layer := user_tile_layer(level)):
            out.append(layer)
        if (layer := user_tile_layer(level, bands, BAND_LAYER)):
            out.append(layer)
        if (layer := user_tile_layer(level, climbers_at, CLIMBER_LAYER)):
            out.append(layer)
        if (layer := user_tile_layer(level, drains, "WallFurniture2")):
            out.append(layer)
        if (layer := user_tile_layer(level, bays, "Curtains2")):
            out.append(layer)
        if (layer := user_tile_layer(level, gutters, GUTTER_LAYER)):
            out.append(layer)
        if (layer := user_tile_layer(level, pents, PENT_LAYER)):
            out.append(layer)
        if (layer := user_tile_layer(level, flats_at, FLATS_LAYER)):
            out.append(layer)
        for lname, tiles in (painted.get(level) or {}).items():
            if (layer := user_tile_layer(0, {0: tiles}, lname)):
                out.append(layer)

        out.append(" </floor>")

    if not roof:
        out.append("</building>")
        return "\n".join(out) + "\n"
    if planned is not None:
        for roof_type, depth, cap, (rx, ry, rw, rh) in planned.get(len(storeys), []):
            attic.append(_roof_object(roof_type, depth, cap, rx, ry, rw, rh,
                                      _ed2_cap(roof_type, roof_cap_idx, ed2_gable), slope_idx, top_idx))
    # The roof floor: no rooms. It holds the pitched roofs, and the flat roof
    # tops BuildingEd places here from the depth-three roofs below.
    zero_row = ",".join(["0"] * building.width)
    empty_csv = ",\n".join([zero_row] * building.height)
    out.append(" <floor>")
    out.extend(attic)
    for role, x, y, orient in rooftop:
        attrs = [("type", "furniture"), ("FurnitureTiles", role_idx[role]),
                 ("orient", orient), ("x", x), ("y", y)]
        out.append(f"  <object{_attrs(attrs)}/>")
    out.append(f"  <rooms>\n{empty_csv}\n</rooms>")
    if (layer := user_tile_layer(len(storeys))):
        out.append(layer)
    if (layer := user_tile_layer(len(storeys), drains, "WallFurniture2")):     # a soil stack's vent
        out.append(layer)
    for lname, tiles in (painted.get(len(storeys)) or {}).items():
        if (layer := user_tile_layer(0, {0: tiles}, lname)):
            out.append(layer)
    out.append(" </floor>")
    # KnoxMap UK: a landmark's pieces above the roof floor (a spire, landmark_uk.py)
    # go on floors of their own, as many as they reach.
    top = max([lvl for lvl, layers in painted.items() if any(layers.values())] or [0])
    for lvl in range(len(storeys) + 1, max(top, len(storeys) + (1 if attic else 0)) + 1):
        # A pitched roof's top rises a full storey above the roof floor, and
        # BuildingEd lays what is up there on the floor above that.
        out.append(" <floor>")
        out.append(f"  <rooms>\n{empty_csv}\n</rooms>")
        for lname, tiles in (painted.get(lvl) or {}).items():
            if (layer := user_tile_layer(0, {0: tiles}, lname)):
                out.append(layer)
        out.append(" </floor>")
    out.append("</building>")
    return _walkbal_pad("\n".join(out) + "\n", walk)     # (walkbal) a balconied block padded S / E



# ==== walkable balconies ============================================================================
WALK_FLOOR_LAYER = "Floor"            # the balcony's invisible floor (BuildingEd's floor layer)
WALK_RAIL_LAYER = "Furniture4"        # its invisible rails (no flats piece uses this layer)


def _walkbal_lay(storeys, kit: dict | None, flats_at: dict, s3: dict | None = None) -> dict | None:
    """Walkable balconies (regional_uk WALK_*; a kit's `walkable`): each balcony piece in flats_at
    (levels 1 up) swapped for its collision-free copy, its square given WALK_FLOOR and rails on its
    outer edge and its ends: a south front's (wall "N") outer edge is the N edge of the square south
    of it, its ends the W edges of its own square and the one east of its last; an east front's
    (wall "W") the W edge of the square east of it, its ends N edges. {"floor": {lvl: {sq: tile}},
    "rails": {lvl: {sq: tile}}} for _walkbal_pad, None where nothing is walkable. An outside stair's
    plan (s3["plan"], _stairs3_deck's) rides along in it as "stairs3", for _stairs3_pad."""
    walk = None
    if (kit or {}).get("walkable") and kit.get("balcony"):
        from .regional_uk import WALK_FLOOR, walk_rail, walk_tile
        piece_of = {t: (d, p) for d, ps in kit["balcony"].items() for p, t in ps.items()}
        floor: dict = {}
        edges: dict = {}
        for lvl, here in flats_at.items():
            if lvl < 1:
                continue
            for (x, y), t in sorted(here.items()):
                got, walked = piece_of.get(t), walk_tile(t)
                if not got or not walked:
                    continue
                d, piece = got
                here[(x, y)] = walked
                floor.setdefault(lvl, {})[(x, y)] = WALK_FLOOR
                e = edges.setdefault(lvl, {})
                if d == "N":                    # a south front: along x
                    e.setdefault((x, y + 1), set()).add("N")
                    if piece in ("single", "start"):
                        e.setdefault((x, y), set()).add("W")
                    if piece in ("single", "end"):
                        e.setdefault((x + 1, y), set()).add("W")
                else:                           # an east front: along y
                    e.setdefault((x + 1, y), set()).add("W")
                    if piece in ("single", "start"):
                        e.setdefault((x, y), set()).add("N")
                    if piece in ("single", "end"):
                        e.setdefault((x, y + 1), set()).add("N")
        if floor:
            walk = {"floor": floor,
                    "rails": {lvl: {sq: walk_rail(es) for sq, es in e.items()} for lvl, e in edges.items()}}
    plan = (s3 or {}).get("plan")
    return dict(walk or {"floor": {}, "rails": {}}, stairs3=plan) if plan else walk


def _walkbal_pad(text: str, walk: dict | None) -> str:
    """The .tbx text with walkable balconies' floors and rails (_walkbal_lay) painted in, the
    building's rectangle a square wider (east) and / or taller (south) where a rail stands past its
    tile layers (they reach one square past its walls: width + 1 by height + 1). Padded on those
    sides only, with no rooms: its rooms, walls, objects and position on the map stay as they are
    (a lot is placed by its north-west corner); every floor's rooms and tile layers get the empty
    column / row. Vanilla's balconied buildings are drawn so, their rectangle bigger than their rooms.
    An outside stair in it ("stairs3": _walkbal_lay) is painted after the balconies (_stairs3_pad)."""
    if not walk:
        return text
    if "stairs3" in walk:
        rest = {k: v for k, v in walk.items() if k != "stairs3"}
        if rest.get("floor") or rest.get("rails"):
            text = _walkbal_pad(text, rest)
        return _stairs3_pad(text, walk["stairs3"])
    import re
    head = re.search(r'(<building version="[^"]*" width=")(\d+)(" height=")(\d+)(")', text)
    w, h = int(head.group(2)), int(head.group(4))
    squares = [sq for layer in (walk["floor"], walk["rails"]) for tiles in layer.values() for sq in tiles]
    pe, ps = int(any(x > w for x, _ in squares)), int(any(y > h for _, y in squares))
    w2, h2 = w + pe, h + ps
    text = text[:head.start()] + f"{head.group(1)}{w2}{head.group(3)}{h2}{head.group(5)}" + text[head.end():]
    names = re.findall(r'  <tile tile="([^"]*)"/>', text[text.find(" <user_tiles>"):text.find(" </user_tiles>")]) \
        if " <user_tiles>" in text else []
    add = [t for t in sorted({t for layer in (walk["floor"], walk["rails"]) for tiles in layer.values()
                              for t in tiles.values()}) if t not in names]
    if add:
        lines = "".join(f'\n  <tile tile="{t}"/>' for t in add)
        if " </user_tiles>" in text:
            at = text.find(" </user_tiles>")
            text = text[:at].rstrip("\n") + lines + "\n" + text[at:]
        else:
            at = text.find(" <used_tiles>")
            text = text[:at] + " <user_tiles>" + lines + "\n </user_tiles>\n" + text[at:]
    index = {t: i + 1 for i, t in enumerate(names + add)}

    def rooms(m):
        rows = [r + ",0" * pe for r in m.group(1).split(",\n")] + [",".join(["0"] * w2)] * ps
        return "<rooms>\n" + ",\n".join(rows) + "\n</rooms>"

    def grid_text(rows):
        return "\n" + "".join(",".join(r) + ("," if i < len(rows) - 1 else "") + "\n" for i, r in enumerate(rows))

    def tiles(m):
        vals = [v for v in re.split(r"[,\s]+", m.group(2).strip()) if v]
        if len(vals) != (w + 1) * (h + 1):
            raise ValueError(f"_walkbal_pad: a tile layer has {len(vals)} values, expected {(w + 1) * (h + 1)}")
        rows = [vals[y * (w + 1):(y + 1) * (w + 1)] + ["0"] * pe for y in range(h + 1)] + [["0"] * (w2 + 1)] * ps
        return m.group(1) + grid_text(rows) + m.group(3)

    text = re.sub(r"<rooms>\n(.*?)\n</rooms>", rooms, text, flags=re.S)
    text = re.sub(r'(<tiles layer="[^"]*">)(.*?)(</tiles>)', tiles, text, flags=re.S)

    def layer(name, tiles_at):
        rows = [[str(index[tiles_at[(x, y)]]) if (x, y) in tiles_at else "0" for x in range(w2 + 1)]
                for y in range(h2 + 1)]
        return f'  <tiles layer="{name}">' + grid_text(rows) + "</tiles>"

    parts = text.split(" </floor>")
    for lvl in range(len(parts) - 1):
        extra = [layer(name, walk[key][lvl]) for key, name in (("floor", WALK_FLOOR_LAYER), ("rails", WALK_RAIL_LAYER))
                 if walk[key].get(lvl)]
        if extra:
            parts[lvl] = parts[lvl] + "\n".join(extra) + "\n"
    return " </floor>".join(parts)


# ==== recessed balconies ===========================================================================
SLAB_MIN_ROOM = 6           # squares a room keeps once its balcony is cut out of it
SLAB_ROOMS = ("livingroom", "openplan", "dining", "bedroom", "kidsbedroom", "kitchen")   # in this order
SLAB_VOID_FROM = 24         # balconies on a block before one may be boarded up (a void flat)
SLAB_CORNER = 2             # squares of wall at least between a balcony and the building's corner


def _slab_recess(building, style: dict | None, wide_at: set, top: int, roofed: bool = False) -> dict | None:
    """(slabtower) Recessed balconies (regional_uk.slab_recess_kit, a kit's `recess`): on storeys 1 up
    to `top` (a tower's plant room storey), on the camera's fronts (S, E), one a flat: the square
    inside a window of its living room (else SLAB_ROOMS' next), both squares of a wide pair, cut out
    of the room - outside, as vanilla's balconies are, its back and sides the building's own walls
    (BuildingEd draws them round the rooms). Its window becomes the balcony door (the second square's
    a window), the furniture on it and in the doorway goes. A square is cut only where its room keeps
    SLAB_MIN_ROOM squares in one piece, the square behind it is the same room (the door's inside),
    rooms stand both sides of it (its side walls), and no door, stair or lift touches it; on an end
    wall only the opening nearest its middle. Each flat takes the opening whose column is free on
    the most storeys, so the balconies stack.
    {"recess": [(level, [squares], d)], "kit": kit}, None for none. First, a slab's roof range
    (_slab_plant)."""
    _slab_plant(building, style)
    kit = ((style or {}).get("flats_parts") or {}).get("recess")
    storeys = building.storeys
    if not kit or len(storeys) < 2:
        return None
    from .layout.furnishing import _cells_for
    top = min(top, len(storeys))
    W, H = building.width, building.height

    def room_at(st, x, y):
        return st.grid[y][x] if 0 <= y < len(st.grid) and 0 <= x < len(st.grid[0]) else 0

    def cells(f):
        try:
            return _cells_for(f[0], f[1], f[2], f[3])
        except (KeyError, IndexError, ValueError):
            return [(f[1], f[2])]

    def options(lvl):
        st = storeys[lvl]
        doors = {tuple(e) for e in st.doors}
        flight = set()
        for s in (lvl, lvl - 1):                                # its own flight and the one arriving
            if 0 <= s < len(building.stairs):
                sx, sy, sd = building.stairs[s]
                flight |= {(sx, sy + i) if sd == "N" else (sx + i, sy) for i in range(5)}
        wins = {tuple(e) for e in st.windows}
        shaft = getattr(st, "shaft", None)
        got = []
        for x, y, d in sorted(wins):
            if not ((d == "N" and y == H) or (d == "W" and x == W)) or d not in kit.get("faces", "NW"):
                continue                                         # the camera's fronts only (the kit's)
            step = (1, 0) if d == "N" else (0, 1)
            if (x - step[0], y - step[1], d) in wins:
                continue                                         # the second of a pair
            n = 2 if (x + step[0], y + step[1], d) in wins else 1
            back = (0, -1) if d == "N" else (-1, 0)
            sqs = [(x + k * step[0] + back[0], y + k * step[1] + back[1]) for k in range(n)]
            v = room_at(st, *sqs[0])
            if not v or any(room_at(st, *s) != v for s in sqs):
                continue
            room = st.rooms[v - 1]
            if room.kind not in SLAB_ROOMS or getattr(room, "is_shaft", False) or getattr(room, "is_core", False):
                continue
            if any(room_at(st, s[0] + back[0], s[1] + back[1]) != v for s in sqs):
                continue                                         # the door's inside: the same room
            if not room_at(st, sqs[0][0] - step[0], sqs[0][1] - step[1]) \
                    or not room_at(st, sqs[-1][0] + step[0], sqs[-1][1] + step[1]):
                continue                                         # its side walls: rooms both sides
            along = [s[0] if d == "N" else s[1] for s in sqs]
            if min(along) < SLAB_CORNER or max(along) > (W if d == "N" else H) - 1 - SLAB_CORNER:
                continue                                         # a window bay between it and the corner
            edges = {e for sx, sy in sqs for e in ((sx, sy, "N"), (sx, sy + 1, "N"), (sx, sy, "W"), (sx + 1, sy, "W"))}
            if edges & doors or any(s in flight for s in sqs):
                continue
            if shaft and any(shaft[0] <= sx <= shaft[2] and shaft[1] <= sy <= shaft[3] for sx, sy in sqs):
                continue
            left = {(cx, cy) for cy, row in enumerate(st.grid) for cx, c in enumerate(row) if c == v} - set(sqs)
            if len(left) < SLAB_MIN_ROOM:
                continue
            seen, todo = set(), [min(left)]
            while todo:
                c = todo.pop()
                if c in seen or c not in left:
                    continue
                seen.add(c)
                todo += [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
            if seen != left:
                continue                                         # the room would fall in two
            flat = getattr(room, "unit", 0) or -v
            got.append((flat, SLAB_ROOMS.index(room.kind), tuple(sqs), d,
                        [(x + k * step[0], y + k * step[1], d) for k in range(n)]))
        # an end wall (the shorter face) takes one balcony, the opening nearest its middle: a column
        # of balconies between two of windows, as the photos' slab ends
        short = "W" if W > H else "N" if H > W else None

        def off_mid(o):
            along = [s[1] if o[3] == "W" else s[0] for s in o[2]]
            return abs(sum(along) / len(along) - ((H if o[3] == "W" else W) - 1) / 2)
        ends = [o for o in got if o[3] == short]
        if ends:
            best = min(ends, key=lambda o: (off_mid(o), o[2]))
            got = [o for o in got if o[3] != short or o is best]
        return got
    if not (style or {}).get("blank_from") and not roofed:
        top = min(top, len(storeys) - 1)  # (not a tower: Build's roof follows the top storey's rooms, so a
                                          # balcony there was open to the sky: review 2) none on the top
    opts = {lvl: options(lvl) for lvl in range(1, top)}
    column: dict = {}
    for got in opts.values():
        for o in got:
            column[(o[2], o[3])] = column.get((o[2], o[3]), 0) + 1
    out = []
    for lvl in range(1, top):
        st = storeys[lvl]
        taken = set()
        for flat, _rank, sqs, d, wins in sorted(opts[lvl], key=lambda o: (o[1], -column[(o[2], o[3])], o[2])):
            if flat in taken:
                continue
            taken.add(flat)
            st.grid = [list(row) for row in st.grid]
            for e in wins:                                      # the window out; a door in its place
                st.windows.remove(e)
                wide_at.discard((lvl, e))
            for sx, sy in sqs:
                st.grid[sy][sx] = 0
            st.doors.append((sqs[0][0], sqs[0][1], d))
            for sx, sy in sqs[1:]:
                st.windows.append((sx, sy, d))
            if getattr(st, "furniture", None):
                st.furniture = [f for f in st.furniture if not set(cells(f)) & set(sqs)]
                back = (0, -1) if d == "N" else (-1, 0)
                inner = (sqs[0][0] + back[0], sqs[0][1] + back[1])
                st.furniture = _clear_for_door(st, inner, inner, set())
            out.append((lvl, list(sqs), d))
    return {"recess": out, "kit": kit} if out else None


def _slab_plant(building, style: dict | None) -> None:
    """(slabtower) A slab's roof range (export_regional.SLAB_PLANT: long enough for the flats'
    corridor) is the lift motor and tank room, not a flat: on the tower's plant room storey
    (`blank_from`) of a style with recessed balconies or a canopy, the rooms Build cut beside its
    corridor are folded into the corridor (the lift shaft kept), their furniture and the doors
    between them taken out."""
    parts = (style or {}).get("flats_parts") or {}
    top = (style or {}).get("blank_from")
    storeys = building.storeys
    if not (parts.get("recess") or parts.get("canopy")) or not top or top >= len(storeys):
        return
    st = storeys[top]
    hall = next((v for v, r in enumerate(st.rooms, 1) if r.unit == 0 and not getattr(r, "is_shaft", False)), None)
    fold = {v for v, r in enumerate(st.rooms, 1) if r.unit != 0 and not getattr(r, "is_shaft", False)}
    if not hall or not fold:
        return
    cells = {(x, y) for y, row in enumerate(st.grid) for x, v in enumerate(row) if v in fold}
    st.grid = [[hall if v in fold else v for v in row] for row in st.grid]

    def room_at(x, y):
        return st.grid[y][x] if 0 <= y < len(st.grid) and 0 <= x < len(st.grid[0]) else 0
    st.doors = [e for e in st.doors if not (room_at(e[0], e[1]) == hall and
                                             room_at(*((e[0], e[1] - 1) if e[2] == "N" else (e[0] - 1, e[1]))) == hall)]
    st.furniture = [f for f in st.furniture if (f[1], f[2]) not in cells]


def _slab_lay(slab: dict | None, flats_at: dict, flat_door_ids: dict, entries: list, walk: dict | None):
    """(slabtower) The recessed balconies' pieces (_slab_recess): on each balcony square its drawn
    concrete floor and shadowed walls (flats_at), on the square beyond its open front the upstand
    and rail (collision on that edge, not hoppable; now and then hung with washing, one or two with
    an early Sky dish), its door (flat_door_ids), and its invisible walkable floor (walkbal's `walk`,
    which paints the Floor layer). The walk dict, with the floors added."""
    if not slab:
        return walk
    from .regional_uk import WALK_FLOOR
    kit = slab["kit"]
    door_idx = _add(entries, kit.get("door"))
    walk = walk or {"floor": {}, "rails": {}}
    fronts = []
    for r, (lvl, sqs, d) in enumerate(slab["recess"]):
        here = flats_at.setdefault(lvl, {})
        first, rest = kit["recess"][d]
        for i, sq in enumerate(sqs):
            here[sq] = first if i == 0 else rest
            walk["floor"].setdefault(lvl, {})[sq] = WALK_FLOOR
            fronts.append((lvl, (sq[0], sq[1] + 1) if d == "N" else (sq[0] + 1, sq[1]), d, r))
        if door_idx:
            flat_door_ids[(lvl, sqs[0][0], sqs[0][1], d)] = door_idx
    # one or two early Sky dishes, a void flat or so boarded up (a whole balcony), on the block
    def by(salt):
        return sorted(range(len(slab["recess"])), key=lambda r: _stable_seed(salt, slab["recess"][r][0],
                                                                             *slab["recess"][r][1][0]))
    n = len(slab["recess"])                # (a small block: fewer, a void flat only on a big one)
    boarded = set(by("slab-void")[:kit.get("boarded", 0) if n >= SLAB_VOID_FROM else 0])
    dishes = []                            # (review 2: two dishes a storey apart read as a cluster)
    for r in by("slab-dish"):
        lvl, sqs, _d = slab["recess"][r]
        if r not in boarded and len(dishes) < min(kit.get("dishes", 0), max(1, n // 8)) and all(
                slab["recess"][o][1][0] != sqs[0] or abs(slab["recess"][o][0] - lvl) >= 4 for o in dishes):
            dishes.append(r)
    dish_at = {r: max(f[1] for f in fronts if f[3] == r) for r in dishes}     # (its last square)
    for lvl, at, d, r in fronts:
        first = min(f[1] for f in fronts if f[3] == r) == at          # washing on a balcony's first square
        u = (_stable_seed("slab-wash", lvl, *slab["recess"][r][1][0]) % 1000) / 1000.0
        kind = ("boarded" if r in boarded else "dish" if dish_at.get(r) == at else
                "plain" if not first else
                "washing_a" if u < kit.get("washing", 0) / 2 else "washing_b" if u < kit.get("washing", 0) else "plain")
        flats_at.setdefault(lvl, {})[at] = kit["upstand"][kind][d]
    return walk


# ==== recessed balconies on the point tower and the low-rise blocks ================================
def _recess_roofed(storeys, planned: dict | None) -> bool:
    """(recessbal) Whether a block's top storey is under one planned flat roof (regional_uk.roof_plan:
    FlatTop pieces only, over every square of the top storey), so a recessed balcony there has the
    roof slab over it (the flat top is laid over the part, not the rooms). A pitched or unplanned
    roof follows the top storey's rooms: there the top storey keeps its windows (slabtower)."""
    if not storeys or not planned:
        return False
    top = len(storeys) - 1
    pieces = planned.get(top) or planned.get(str(top)) or []
    if not pieces or any(p[0] != "FlatTop" for p in pieces):
        return False
    covered = {(x, y) for _k, _d, _c, (rx, ry, rw, rh) in pieces
               for y in range(ry, ry + rh) for x in range(rx, rx + rw)}
    g = storeys[top].grid
    return all((x, y) in covered for y, row in enumerate(g) for x, v in enumerate(row) if v)


def _recess_far(building, style: dict | None, wide_at: set, slab: dict | None, roofed: bool = False):
    """(recessbal) Recessed balconies on the far faces (N, W: the kit's `far`) for the flats that got
    none on the camera's fronts (_slab_recess: one a flat, the living room first), so each flat has
    its balcony on its living room's side. The same rules: storeys 1 up (the top one under a planned
    flat roof, or a tower's below its plant room), the square inside a window (both of a wide pair)
    cut out of its room, the room keeping SLAB_MIN_ROOM squares in one piece, rooms both sides, a bay
    from the corner, no door, stair or lift touching it, the column free on the most storeys. Its
    open front is its own N or W edge (the upstand there: _recess_far_lay), the door on its back
    edge (the room's wall). slab's dict with "far": [(level, [squares], d)] added (made if None)."""
    kit = ((style or {}).get("flats_parts") or {}).get("recess")
    storeys = building.storeys
    if not kit or not kit.get("far") or len(storeys) < 2:
        return slab
    from .layout.furnishing import _cells_for
    W, H = building.width, building.height
    top = (style or {}).get("blank_from") or len(storeys)
    if not (style or {}).get("blank_from") and not roofed:
        top = len(storeys) - 1
    top = min(top, len(storeys))

    def room_at(st, x, y):
        return st.grid[y][x] if 0 <= y < len(st.grid) and 0 <= x < len(st.grid[0]) else 0

    def unit(st, x, y):
        v = room_at(st, x, y)
        return (getattr(st.rooms[v - 1], "unit", 0) or -v) if v else None
    had = {}                                    # the flats the camera's fronts gave one, by level
    for lvl, sqs, d in (slab or {}).get("recess") or ():
        bx, by = (sqs[0][0], sqs[0][1] - 1) if d == "N" else (sqs[0][0] - 1, sqs[0][1])
        had.setdefault(lvl, set()).add(unit(storeys[lvl], bx, by))

    def options(lvl):
        st = storeys[lvl]
        doors = {tuple(e) for e in st.doors}
        flight = set()
        for s_ in (lvl, lvl - 1):
            if 0 <= s_ < len(building.stairs):
                sx, sy, sd = building.stairs[s_]
                flight |= {(sx, sy + i) if sd == "N" else (sx + i, sy) for i in range(5)}
        wins = {tuple(e) for e in st.windows}
        shaft = getattr(st, "shaft", None)
        got = []
        for x, y, d in sorted(wins):
            if not ((d == "N" and y == 0) or (d == "W" and x == 0)) or d not in kit["far"]:
                continue                                         # the far faces only (the kit's)
            step = (1, 0) if d == "N" else (0, 1)
            if (x - step[0], y - step[1], d) in wins:
                continue                                         # the second of a pair
            n = 2 if (x + step[0], y + step[1], d) in wins else 1
            back = (0, 1) if d == "N" else (1, 0)
            sqs = [(x + k * step[0], y + k * step[1]) for k in range(n)]
            v = room_at(st, *sqs[0])
            if not v or any(room_at(st, *s_) != v for s_ in sqs):
                continue
            room = st.rooms[v - 1]
            if room.kind not in SLAB_ROOMS or getattr(room, "is_shaft", False) or getattr(room, "is_core", False):
                continue
            if any(room_at(st, s_[0] + back[0], s_[1] + back[1]) != v for s_ in sqs):
                continue                                         # the door's inside: the same room
            if not room_at(st, sqs[0][0] - step[0], sqs[0][1] - step[1]) \
                    or not room_at(st, sqs[-1][0] + step[0], sqs[-1][1] + step[1]):
                continue                                         # its side walls: rooms both sides
            along = [s_[0] if d == "N" else s_[1] for s_ in sqs]
            if min(along) < SLAB_CORNER or max(along) > (W if d == "N" else H) - 1 - SLAB_CORNER:
                continue
            edges = {e for sx, sy in sqs for e in ((sx, sy, "N"), (sx, sy + 1, "N"), (sx, sy, "W"), (sx + 1, sy, "W"))}
            if edges & doors or any(s_ in flight for s_ in sqs):
                continue
            if shaft and any(shaft[0] <= sx <= shaft[2] and shaft[1] <= sy <= shaft[3] for sx, sy in sqs):
                continue
            left = {(cx, cy) for cy, row in enumerate(st.grid) for cx, c in enumerate(row) if c == v} - set(sqs)
            if len(left) < SLAB_MIN_ROOM:
                continue
            seen, todo = set(), [min(left)]
            while todo:
                c = todo.pop()
                if c in seen or c not in left:
                    continue
                seen.add(c)
                todo += [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
            if seen != left:
                continue                                         # the room would fall in two
            got.append((getattr(room, "unit", 0) or -v, SLAB_ROOMS.index(room.kind), tuple(sqs), d,
                        [(x + k * step[0], y + k * step[1], d) for k in range(n)]))
        return got
    opts = {lvl: options(lvl) for lvl in range(1, top)}
    column: dict = {}
    for got in opts.values():
        for o in got:
            column[(o[2], o[3])] = column.get((o[2], o[3]), 0) + 1

    def cells(f):
        try:
            return _cells_for(f[0], f[1], f[2], f[3])
        except (KeyError, IndexError, ValueError):
            return [(f[1], f[2])]
    out = []
    for lvl in range(1, top):
        st = storeys[lvl]
        taken = set(had.get(lvl, ()))
        for flat, _rank, sqs, d, wins in sorted(opts[lvl], key=lambda o: (o[1], -column[(o[2], o[3])], o[2])):
            if flat in taken:
                continue
            taken.add(flat)
            st.grid = [list(row) for row in st.grid]
            back = (0, 1) if d == "N" else (1, 0)
            for e in wins:                                      # the window out; a door on the back edge
                st.windows.remove(e)
                wide_at.discard((lvl, e))
            for sx, sy in sqs:
                st.grid[sy][sx] = 0
            st.doors.append((sqs[0][0] + back[0], sqs[0][1] + back[1], d))
            for sx, sy in sqs[1:]:
                st.windows.append((sx + back[0], sy + back[1], d))
            if getattr(st, "furniture", None):
                st.furniture = [f for f in st.furniture if not set(cells(f)) & set(sqs)]
                inner = (sqs[0][0] + back[0], sqs[0][1] + back[1])
                st.furniture = _clear_for_door(st, inner, inner, set())
            out.append((lvl, list(sqs), d))
    if not out:
        return slab
    slab = slab or {"recess": [], "kit": kit}
    slab["far"] = out
    return slab


def _recess_far_lay(slab: dict | None, flats_at: dict, flat_door_ids: dict, entries: list, walk: dict | None):
    """(recessbal) The far faces' balconies (_recess_far): on each square its drawn floor with the
    upstand and rail on its own open edge (one picture: the kit's `far_pieces`, collideN / collideW),
    its door (on the back edge) and walkbal's invisible walkable floor."""
    if not slab or not slab.get("far"):
        return walk
    from .regional_uk import WALK_FLOOR
    kit = slab["kit"]
    door_idx = _add(entries, kit.get("door"))
    walk = walk or {"floor": {}, "rails": {}}
    for lvl, sqs, d in slab["far"]:
        here = flats_at.setdefault(lvl, {})
        first, rest = kit["far_pieces"][d]
        for i, sq in enumerate(sqs):
            here[sq] = first if i == 0 else rest
            walk["floor"].setdefault(lvl, {})[sq] = WALK_FLOOR
        if door_idx:
            bx, by = (sqs[0][0], sqs[0][1] + 1) if d == "N" else (sqs[0][0] + 1, sqs[0][1])
            flat_door_ids[(lvl, bx, by, d)] = door_idx
    return walk


def _recess_trims(user_tiles: dict, bands: dict, slab: dict | None, trims: dict, levels: int) -> None:
    """(recessbal) The cornice round a low-rise block's recessed balconies: _lay_trims takes the
    lowest balcony for a roof over the storey below, so it laid the cornice on that storey's wall
    under the open front (a white ledge across the ground floor's window head); it goes (the band it
    displaced, if any, back). On the top storey the roof's cornice runs across the open front, the
    roof slab's edge (slabtower's trims took it off the recess's back wall)."""
    cornice = trims.get("cornice")
    if not slab or not cornice:
        return
    front = lambda x, y, d: (x, y + 1) if d == "N" else (x + 1, y)        # noqa: E731
    cut = {(lvl, sq) for lvl, sqs, _d in slab["recess"] for sq in sqs}
    for lvl, sqs, d in slab["recess"]:
        side = 1 if d == "N" else 0
        for x, y in sqs:
            at = front(x, y, d)
            if lvl >= 1 and (lvl - 1, (x, y)) not in cut and user_tiles.get(lvl - 1, {}).get(at) == cornice[side]:
                band = (bands or {}).get(lvl - 1, {}).pop(at, None)
                if band:
                    user_tiles[lvl - 1][at] = band
                else:
                    user_tiles[lvl - 1].pop(at)
            if lvl == levels - 1:
                user_tiles.setdefault(lvl, {})[at] = cornice[side]


# ==== a recess's side walls in the wall of its face ================================================
def _recess_sides(slab: dict | None) -> list:
    """(recessart) Each recessed balcony's side walls (_slab_recess, _recess_far), with the back wall
    beside them: [(level, (back cell x, y, face), (side cell x, y, face), (wall x, y, dir))], cells
    and faces as the accent loop names them (a face of a room's cell; the wall's dir as BuildingEd's).
    The accents go by a wall's own side of the building (a tower's upper panel on its long faces
    only, `upper_sides` "long"), so a recess in the panel face had the base brick on its side walls,
    which run across the face: _recess_side_walls gives them the back wall's."""
    out = []
    for far, rows in ((False, (slab or {}).get("recess") or ()), (True, (slab or {}).get("far") or ())):
        for lvl, sqs, d in rows:
            sqs = sorted(sqs)
            if far:
                back, face = ((0, 1), "N") if d == "N" else ((1, 0), "W")
            else:
                back, face = ((0, -1), "S") if d == "N" else ((-1, 0), "E")
            for (qx, qy), k in ((sqs[0], -1), (sqs[-1], 1)):
                if d == "N":                    # along x: the cells west and east of it
                    cx, cy = qx + k, qy
                    side = (cx, cy, "E", qx, qy, "N") if k < 0 else (cx, cy, "W", cx, cy, "N")
                else:                           # along y: the cells north and south of it
                    cx, cy = qx, qy + k
                    side = (cx, cy, "S", qx, qy, "W") if k < 0 else (cx, cy, "N", cx, cy, "W")
                out.append((lvl, (qx + back[0], qy + back[1], face), side[:3], side[3:]))
    return out


def _recess_side_walls(accent: dict, sides: list, level: int, room_here) -> tuple:
    """(recessart) For one accent at `level`: (side walls it would lay but the recess's back wall does
    not have, {(x, y, face)}; side walls to lay with a back wall it lays, {(x, y, face): [(wall x, y,
    dir)]}). Where the two agree nothing changes."""
    off, on = set(), {}
    faces = accent.get("faces")

    def lays(x, y, f):
        return (x, y) in accent["cells"] and bool(room_here(x, y)) and not (faces and f not in faces)
    for lvl, back, side, wall in sides:
        if lvl != level:
            continue
        mine, theirs = lays(*side), lays(*back)
        if mine and not theirs:
            off.add(side)
        elif theirs and not mine and room_here(side[0], side[1]):
            on.setdefault(back, []).append(wall)
    return off, on


def _slab_canopy(painted: dict, roof_plan: dict | None, style: dict | None, user_tiles: dict,
                 slab: dict | None = None) -> dict:
    """(slabtower) The trim kit's pieces _lay_trims put round the recessed balconies taken off: it
    takes a balcony for a roof, so it laid a parapet at its open front over the ground floor and on
    the roof floor along the top storey's balconies (set back, inside the roof's own parapet). Then a
    slab's roof canopy (the flats kit's `canopy`): the parapet _tower_parapet laid on the main roof's
    near faces (its east and south edges) in the piece with a thin projecting canopy under its
    coping; the far faces keep the plain one."""
    for lvl, sqs, d in (slab or {}).get("recess") or ():
        for x, y in sqs:
            for at in ((lvl, (x, y)), (lvl, (x, y + 1) if d == "N" else (x + 1, y)), (lvl + 1, (x, y))):
                if str(user_tiles.get(at[0], {}).get(at[1], "")).startswith("wall_trim_"):
                    user_tiles[at[0]].pop(at[1])
    canopy = ((style or {}).get("flats_parts") or {}).get("canopy")
    top = (style or {}).get("blank_from")
    masks = (roof_plan or {}).get("level_masks") or []
    if not canopy or not top or top > len(masks):
        return painted
    main = masks[top - 1]
    h, w = len(main), len(main[0]) if main else 0
    on = lambda x, y: 0 <= y < h and 0 <= x < w and bool(main[y][x])                   # noqa: E731
    north = (painted.get(top) or {}).get(TOWER_PARAPET_LAYER, {})
    for y in range(h + 1):
        for x in range(w + 1):
            if on(x - 1, y) and not on(x, y) and user_tiles.get(top, {}).get((x, y)) == TOWER_PARAPET[0]:
                user_tiles[top][(x, y)] = canopy[0]
            if on(x, y - 1) and not on(x, y) and north.get((x, y)) == TOWER_PARAPET[1]:
                north[(x, y)] = canopy[1]
    return painted


# KnoxMap UK (build round 6, 2026-11-16; user: "windows top and bottom"): a house's
# street front composed as one elevation. The layout (Build's own or the room solver)
# glazes room by room, so the front's windows fell wherever each room wanted one and
# the floors did not line up. Here, per straight run of the street front: the ground
# floor's doors stay where the layout put them (they open into its hall); its windows
# are laid evenly between the doors and the run's ends, each stretch mirror-symmetric
# about its middle (a detached house with its door near the middle: the whole front
# mirror-symmetric about the door; a Georgian front: windows two squares apart outwards
# from the door, 3 or 5 bays with piers a window wide); every floor above repeats the
# ground floor's openings - a window over each window and over each door. Units of a
# terrace are laid by the same rule, so equal fronts repeat (or mirror, with the door
# at the other end). A style's wide windows (`wide_windows`) go in two neighbouring
# squares of one room as one window, where they fit; one square over a door.
FRONT_MARGIN = 1        # squares of plain wall at each end of a front run
FRONT_PIER = 1          # squares of wall between two openings, at least (none beside a door
                        # on a front of wide windows)
FRONT_KINDS = (None, "house", "apartment")


def _front_edges(grid, street: str, skip=()) -> dict:
    """The outside edges of a storey's street front, {edge: room index of the square inside}."""
    h, w = len(grid), len(grid[0]) if grid else 0

    def room(x, y):
        return grid[y][x] if 0 <= y < h and 0 <= x < w else 0
    out = {}
    if street in ("S", "N"):
        for y in range(h + 1):
            for x in range(w):
                inner, outer = ((x, y - 1), (x, y)) if street == "S" else ((x, y), (x, y - 1))
                if room(*inner) and not room(*outer) and (x, y, "N") not in skip:
                    out[(x, y, "N")] = room(*inner)
    elif street in ("E", "W"):
        for x in range(w + 1):
            for y in range(h):
                inner, outer = ((x - 1, y), (x, y)) if street == "E" else ((x, y), (x - 1, y))
                if room(*inner) and not room(*outer) and (x, y, "W") not in skip:
                    out[(x, y, "W")] = room(*inner)
    return out


def _edge_at(d: str, fixed: int, t: int) -> tuple:
    return (t, fixed, "N") if d == "N" else (fixed, t, "W")


def _front_runs(edges) -> list:
    """Straight unbroken runs of front edges: (d, fixed, lo, hi), hi inclusive."""
    lines: dict = {}
    for x, y, d in edges:
        lines.setdefault((d, y if d == "N" else x), []).append(x if d == "N" else y)
    runs = []
    for (d, fixed), ts in sorted(lines.items()):
        ts = sorted(ts)
        lo = prev = ts[0]
        for t in ts[1:] + [None]:
            if t is not None and t == prev + 1:
                prev = t
                continue
            runs.append((d, fixed, lo, prev))
            if t is not None:
                lo = prev = t
    return runs


def _fill(a: int, b: int, g: int) -> list:
    """First squares of groups `g` wide laid evenly over squares a..b (inclusive), at
    least FRONT_PIER apart, mirror-symmetric about the stretch's middle."""
    n_len = b - a + 1
    if n_len < g:
        return []
    most = (n_len + FRONT_PIER) // (g + FRONT_PIER)
    # as many as fit, evenly spaced and centred exactly: the middle gap a square wider
    # where the parity asks (four windows in eight squares: 0, 2, 5, 7), one fewer where
    # an odd count cannot be centred
    for n in (most, most - 1):
        if n < 1:
            continue
        gap = (n_len - n * g) // (n - 1) if n > 1 else 0
        if n > 1 and gap < FRONT_PIER:
            continue
        rest = n_len - n * g - (n - 1) * gap
        extra = 0
        if rest % 2:
            if n % 2:
                continue
            extra, rest = 1, rest - 1
        out, at = [], a + rest // 2
        for k in range(n):
            out.append(at)
            at += g + gap + (extra if k == n // 2 - 1 else 0)
        return out
    return [a + (n_len - g) // 2]          # one, half a square off the middle


# KnoxMap UK (SR1 2026-11-17; the user's style review: "window symmetry", "windows need a rework
# in terms of spacing"). The room solver puts a house's front door by its stairs, often on the
# front's corner square, and a front composed round a door on its corner could not be symmetric:
# the door slides along the front wall towards the middle of the front: on a front an odd number
# of squares long onto its middle square or as near it as it will go (any door off the corners
# then has the floor above symmetric: _compose_front), on an even one onto the nearest of the places _fill
# spaces symmetrically. Only along its own room's wall, or on into the hall or living room an
# inside door joins it to (a cottage's front door straight into its living room), clear of the
# stairs and of standing furniture. A unit of a terrace or a semi (a party wall on the storey)
# keeps its door: the row keeps the layout's rhythm.
# (SR7 2026-11-17) ...but for its rhythm square (_row_door_at): the room solver put each unit's
# door on its middle square, so in a row of 5-wide units the end unit's window stood on the gable
# corner. Every unit's door one square in from its first (west or north) end (two on an even
# unit), its windows every second square from it to its last square but one: both ends of every
# unit plain wall, the row one rhythm (5 wide: ..D.w -> .D.w.), no window at a gable. And a
# Georgian or wide-window front an even number of squares long: its door onto a middle square (it
# stayed on any of _fill's four places, three squares from a 10-wide dormer house's corner), the
# windows mirrored about it (_compose_front).
# (SR10 2026-11-17, the user's answers) A semi (a row of two: build._row_sizes, style `row_units`)
# mirrors about its party wall: each house's door one square from the party wall (SEMI_DOORS:
# paired in the middle) or one from its outer corner, so the two doors, and the windows every
# second square from them, are each other's mirror image; both ends of each house plain wall. By
# the reference photos (asset_creator/reference/housing_periods): Victorian and Edwardian semis
# pair their doors in the middle (edwardian 01, 03), with the bays at the outer ends; inter-war
# and later ones have theirs at the outer ends (interwar 02, 04; postwar council 03), the bays in
# the middle. And every front an even number of squares long (not only a Georgian or wide-window
# one): its door onto a middle square, else the nearest of _fill's places.
FRONT_DOOR_ROOMS = ("hall", "livingroom")
# style-name prefixes whose semis pair their doors by the party wall (the rest: at the outer ends);
# a listed kit style ("uk_<wall>__<roof>__<window>") is pre-Victorian too
SEMI_DOORS = ("uk_vern", "uk_georgian", "uk_town_cottage", "uk_victorian", "uk_edwardian")


def _semi_door_at(lo: int, hi: int, party_at_lo: bool, by_party: bool):
    """(SR10) A semi's door square on its front run lo..hi: one from its party wall end (by_party)
    or one from its outer corner; None on a front under five squares."""
    if hi - lo + 1 < 5:
        return None
    return lo + 1 if party_at_lo == by_party else hi - 1


def _semi(style: dict):
    """(SR10) None for a house that is not a semi, else whether its doors pair by the party wall."""
    if (style or {}).get("row_units") != 2:
        return None
    name = str(style.get("name") or "")
    return name.startswith(SEMI_DOORS) or "__" in name


def _row_door_at(lo: int, hi: int):
    """(SR7) A row unit's door square on its front run lo..hi: one in from its start (two on an
    even run), so its windows every second square end on its last square but one; None on a
    front under five squares (no room for both ends)."""
    n = hi - lo + 1
    return lo + 1 + (n - 3) % 2 if n >= 5 else None


def _centre_front_door(building, style: dict, glazed=()) -> None:
    street = (style or {}).get("street_side")
    storeys = building.storeys
    if street not in ("S", "N", "E", "W") or not storeys:
        return
    st = storeys[0]
    grid = st.grid
    party = set(getattr(st, "party", None) or ())
    semi = _semi(style)                     # (SR10) None, else its doors by the party wall?
    h, w = len(grid), len(grid[0]) if grid else 0

    def inner_sq(e):
        x, y, d = e
        if d == "N":
            return (x, y - 1) if street == "S" else (x, y)
        return (x - 1, y) if street == "E" else (x, y)

    def row_end(d, fixed, lo, hi):
        """(SR7) a party wall at (its start, its end) of this front run: a row unit's run"""
        line = inner_sq(_edge_at(d, fixed, lo))[1 if d == "N" else 0]
        if d == "N":
            return (lo, line, "W") in party, (hi + 1, line, "W") in party
        return (line, lo, "N") in party, (line, hi + 1, "N") in party

    def room(sq):
        x, y = sq
        return grid[y][x] if 0 <= y < h and 0 <= x < w else 0
    blocked = set()
    for sx, sy, sd in (getattr(building, "stairs", None) or [])[:1]:
        blocked |= {(sx, sy + i) if sd == "N" else (sx + i, sy) for i in range(-1, 4)}
    if getattr(st, "core", None):
        x0, y0, x1, y1 = st.core
        blocked |= {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
    standing = {(f[1], f[2]) for f in st.furniture if C.FURNITURE_LAYERS.get(f[0], "Furniture") == "Furniture"}
    doors = [tuple(dr) for dr in st.doors]
    rooms = list(getattr(st, "rooms", None) or [])

    def kind(r):
        return getattr(rooms[r - 1], "kind", None) if 0 < r <= len(rooms) else None
    joined: dict = {}                       # room -> rooms an inside door opens it into
    for x, y, dd in doors:
        a, b = room((x, y - 1) if dd == "N" else (x - 1, y)), room((x, y))
        if a and b and a != b:
            joined.setdefault(a, set()).add(b)
            joined.setdefault(b, set()).add(a)
    front = _front_edges(grid, street)
    for d, fixed, lo, hi in _front_runs(front):
        mine = [t for t in range(lo, hi + 1) if _edge_at(d, fixed, t) in doors]
        if len(mine) != 1:
            continue
        t0 = mine[0]
        r0 = room(inner_sq(_edge_at(d, fixed, t0)))
        ok_rooms = {r0} | ({r for r in joined.get(r0, ()) if kind(r) in FRONT_DOOR_ROOMS}
                           if kind(r0) in FRONT_DOOR_ROOMS else set())
        mid = (lo + hi) / 2
        if party:                           # (SR7) a row unit: its rhythm square, else it stays
            ends = row_end(d, fixed, lo, hi)
            if semi is not None and ends[0] != ends[1]:
                at = _semi_door_at(lo, hi, ends[0], semi)     # (SR10) a semi: mirrored
            else:
                at = _row_door_at(lo, hi) if any(ends) else None
            if at is None:
                continue
            places = [at]
        elif (hi - lo) % 2:                 # (SR10) even: a middle square, else _fill's symmetric places
            places = [int(mid), int(mid) + 1] + _fill(lo + FRONT_MARGIN, hi - FRONT_MARGIN, 1)
        else:                               # odd: the middle, else as near it as will do
            places = list(range(lo + FRONT_MARGIN, hi - FRONT_MARGIN + 1))
        if t0 in places:
            places = [t for t in places if abs(t - mid) < abs(t0 - mid)]
        for t in sorted(places, key=lambda t: (abs(t - mid), t)):
            e = _edge_at(d, fixed, t)
            sq = inner_sq(e)
            between = range(min(t, t0), max(t, t0) + 1)
            # (SR10) a semi's door may take a square furniture stands on: a piece covering that
            # square alone moves to where the door was, a bigger one goes, so the pair mirror
            cleared = (_clear_for_door(st, sq, inner_sq(_edge_at(d, fixed, t0)), blocked)
                       if semi is not None and party and sq in standing else None)
            if (sq in blocked or (sq in standing and cleared is None) or e in glazed or e in doors
                    or any(room(inner_sq(_edge_at(d, fixed, k))) not in ok_rooms for k in between)):
                continue
            if cleared is not None:
                st.furniture = cleared
            old = _edge_at(d, fixed, t0)
            st.doors = [e if tuple(dr) == old else dr for dr in st.doors]
            st.windows = [wn for wn in st.windows if tuple(wn) != e]
            # what hung on the wall there (a picture, a switch) taken down: a door now
            st.furniture = [f for f in st.furniture
                            if (f[1], f[2]) != sq or C.FURNITURE_LAYERS.get(f[0], "Furniture") == "Furniture"]
            break


def _clear_for_door(st, sq, to, blocked):
    """(SR10) The storey's furniture with square `sq` cleared of standing pieces for a door: the one
    piece anchored there moved to `to` where it covers its square alone and `to` is clear of every
    standing piece and of the stairs, else every standing piece covering `sq` taken out."""
    from .layout.furnishing import _cells_for

    def cells(f):
        try:
            return _cells_for(f[0], f[1], f[2], f[3])
        except (KeyError, IndexError, ValueError):
            return [(f[1], f[2])]
    sq, to = tuple(sq), tuple(to)
    stand = [f for f in st.furniture if C.FURNITURE_LAYERS.get(f[0], "Furniture") == "Furniture"]
    here = [f for f in stand if sq in cells(f)]
    taken = {c for f in stand for c in cells(f)}
    if len(here) == 1 and cells(here[0]) == [sq] and to not in blocked and to not in taken:
        f = here[0]
        return [(f[0], to[0], to[1]) + tuple(f[3:]) if g is f else g for g in st.furniture]
    return [g for g in st.furniture if not any(g is f for f in here)]


def _bay_pairs(openings, dt, fits, two_storey, detached=False, outer=False):
    """(SR3 2026-11-17) A front of single windows whose house has a bay (always two squares
    wide): the window nearest the door - and its mirror about the door, where there is one - made
    a pair, so the bay stands in front of glass on both its squares (the user: no half bays).
    The pair takes the square beside the window away from the door, else the one towards it;
    `fits(t)` says a square may take a window. Returns (openings, {pair start: the window it grew
    from}) - the floor above a one-storey bay keeps the single window (a two-storey bay's pair
    goes up with it). On a detached house's front only a mirrored pair, else none (one bay beside
    an off-middle door left the front lopsided). (SR10) `outer`, a semi's house: the window farthest
    from the door that takes a pair, so the pair's bays stand at the outer ends where their doors
    pair by the party wall (Victorian, Edwardian), together in the middle where the doors are at
    the ends (inter-war on); the nearest where none farther does."""
    taken = {t + k for t, g, _dr in openings for k in range(g)}
    glass = {t + k for t, g, dr in openings if not dr for k in range(g)}
    singles = sorted((t for t, g, dr in openings if g == 1 and not dr), key=lambda t: (abs(t - dt), t))
    if not singles:
        return openings, {}

    def grow(wt):
        out = 1 if wt > dt else -1
        for c in (wt + out, wt - out):
            if fits(c) and c not in taken and all(n == wt or n not in glass for n in (c - 1, c + 1)):
                return c
        return None
    first = singles[0]
    if outer:
        first = next((t for t in sorted(singles, key=lambda t: (-abs(t - dt), t)) if grow(t) is not None), first)
    c0 = grow(first)
    if c0 is None:
        return openings, {}
    plan = [(first, c0)]
    mirror = 2 * dt - first
    if mirror != first and mirror in singles and grow(mirror) == 2 * dt - c0:
        plan.append((mirror, 2 * dt - c0))
    elif detached:
        return openings, {}
    src = {}
    out = [o for o in openings if not any(o[0] == wt and o[1] == 1 and not o[2] for wt, _c in plan)]
    for wt, c in plan:
        s = min(wt, c)
        out.append((s, 2, False))
        if not two_storey:
            src[s] = wt
    return out, src


def _compose_front(storeys, style: dict, skip_of, roofed: dict, bay=None, bay_clear=False) -> set:
    """Lay the street front's windows of a house as one elevation (above), in place.
    `skip_of(level)` the edges no window may take (glazing, party walls...); `roofed`
    {level: squares a planned pitched roof covers}. Returns {(level, edge)} of the
    windows laid as one of a wide pair."""
    street = (style or {}).get("street_side")
    if street not in ("S", "N", "E", "W") or not storeys:
        return set()
    wide = bool((style or {}).get("wide_windows"))
    georgian = "georgian" in str((style or {}).get("name") or "")
    g_main = 2 if wide else 1
    wide_set: set = set()
    ground_openings: dict = {}      # (d, fixed) -> [(t, g, is_door)]
    bay_up: dict = {}               # (SR3) (d, fixed) -> the starts of two-storey bays' pairs
    for level, st in enumerate(storeys):
        grid = st.grid
        skip = set(skip_of(level)) | set(getattr(st, "party", ()) or ())
        all_front = _front_edges(grid, street, set(getattr(st, "party", ()) or ()))
        if not all_front:
            continue
        door_edges = {tuple(e) for e in st.doors} if level == 0 else set()
        valid = {e: r for e, r in all_front.items() if e not in skip and e not in door_edges}
        covered = roofed.get(level, set())

        def inner_sq(e):
            x, y, d = e
            if d == "N":
                return (x, y - 1) if street == "S" else (x, y)
            return (x - 1, y) if street == "E" else (x, y)
        new_windows: list = []
        composed: set = set()
        for d, fixed, lo, hi in _front_runs(all_front):
            run_edges = [_edge_at(d, fixed, t) for t in range(lo, hi + 1)]
            if any(inner_sq(e) in covered for e in run_edges):
                continue                     # an attic's wall, behind the roof's slope
            if hi - lo + 1 < 2:
                continue
            openings = []                    # (t, g, door?)
            bay_src: dict = {}               # (SR3) a bay's pair: the single window it grew from
            below = ground_openings.get((d, fixed)) if level else None
            doors = sorted(t for t in range(lo, hi + 1) if _edge_at(d, fixed, t) in door_edges)
            if below is not None and any(lo <= t <= hi for t, _g, _dr in below):
                # every opening below, repeated: a window over a door only where it does
                # not stand against a window beside it (a narrow terrace house's door
                # between two: the floor above has its two windows, not three in a row)
                # (SR3 2026-11-17) a two-storey bay beside the door is no window against it: the
                # door keeps its window over it (an Edwardian terrace house's)
                wins = [(t, g) for t, g, is_door in below if not is_door and t not in bay_up.get((d, fixed), ())]
                for t, g, is_door in below:
                    if not lo <= t <= hi:
                        continue
                    if is_door and any(s + gg == t or s == t + g for s, gg in wins):
                        continue
                    openings.append((t, g, False))
            else:
                # plain wall at an outside corner; none needed against a party wall (a
                # terrace house's window may stand by the next house's)
                party_here = set(getattr(st, "party", ()) or ())
                inner_line = inner_sq(run_edges[0])[1 if d == "N" else 0]
                if d == "N":
                    ends = ((lo, inner_line, "W") in party_here, (hi + 1, inner_line, "W") in party_here)
                else:
                    ends = ((inner_line, lo, "N") in party_here, (inner_line, hi + 1, "N") in party_here)
                a = lo + (0 if ends[0] else FRONT_MARGIN)
                b = hi - (0 if ends[1] else FRONT_MARGIN)
                # (SR1 2026-11-17) a unit of a row (a party wall at an end) of single windows: never
                # a window on its first square (west or north), always one allowed on its last,
                # party wall or corner - every unit of a row alike, so the row keeps one rhythm and
                # no two windows meet across a party wall
                row = g_main == 1 and any(ends) and len(doors) == 1
                if row:
                    a, b = lo + 1, hi
                    # (SR7 2026-11-17) its door on the row's rhythm square (_centre_front_door): its
                    # last square plain wall too, so no end unit's window stands at the gable
                    if doors[0] == _row_door_at(lo, hi):
                        b = hi - 1
                    # (SR10) a semi's house, its door on its mirrored square: both ends plain too
                    semi = _semi(style)
                    if semi is not None and ends[0] != ends[1] and doors[0] == _semi_door_at(lo, hi, ends[0], semi):
                        b = hi - 1
                # (layout3 2026-11-17) a semi's house of wide windows: both its ends plain wall too
                # (a corner, the party wall), so the pair's windows mirror (the wide pair's pier from
                # a party wall at the run's start only stood the two houses' pairs a square apart)
                if g_main == 2 and len(doors) == 1 and ends[0] != ends[1] and _semi(style) is not None:
                    a, b = lo + 1, hi - 1
                # (a wide window may stand right by the door, as a 1960s-80s front's big
                # window does: a pier there left a narrow front no room for one)
                pier = 0 if wide and not (bay_clear and level == 0) else FRONT_PIER
                near_door = {t + k for t in doors for k in range(-pier, pier + 1)}
                usable = [p for p in range(a, b + 1) if p not in near_door and _edge_at(d, fixed, p) in valid]
                # the stretches of plain wall a window may take, between the doors, the
                # corners and whatever else (a garage door, glazing) breaks the wall
                stretches: list = []
                for p in usable:
                    if stretches and p == stretches[-1][1] + 1:
                        stretches[-1][1] = p
                    else:
                        stretches.append([p, p])

                def fill(s0, s1):
                    g = g_main
                    # a wide pair keeps a pier from the party wall at the run's start (west or
                    # north): the house beyond may end in a pair too, and the two read as one
                    # long ribbon across the party line; the pier keeps them a row's rhythm
                    if g == 2 and ends[0] and s0 == lo:
                        s0 = s0 + 1 if _fill(s0 + 1, s1, 2) else s0
                        if s0 == lo:
                            g = 1
                    got = _fill(s0, s1, g)
                    if not got and g == 2:
                        g = 1
                        got = _fill(s0, s1, g)
                    return [(s, g) for s in got]
                bays_g = []
                # (SR1 2026-11-17) every front of single windows so, not only a Georgian one: one
                # rhythm with the door, the floors over it alike (the user's style review)
                if (georgian or g_main == 1) and len(doors) == 1:
                    # a Georgian front's bays: windows two squares apart outwards from the
                    # door (a pier a window wide), as far as the wall runs each side - 3 or 5
                    # bays, symmetric, where the door stands in the middle
                    dt = doors[0]
                    bays_g = [(p, 1, False) for p in usable if p != dt and (p - dt) % 2 == 0]
                    sym = _fill(a, b, 1) if not any(ends) and (b - a) % 2 else []
                    if dt in sym:
                        # an even front, its door on one of _fill's symmetric places: those
                        bays_g = [(p, 1, False) for p in sym if p != dt and p in usable]
                    elif not any(ends) and (hi - lo) % 2 and abs(dt - (lo + hi) / 2) < 1:
                        # (SR7; SR10 every style) an even front, its door on a middle square
                        # (_centre_front_door): only the windows mirrored about it
                        ts = {p for p, _g, _dr in bays_g}
                        bays_g = [o for o in bays_g if 2 * dt - o[0] in ts]
                if bays_g:
                    openings += bays_g
                elif len(doors) == 1 and len(stretches) == 2 and stretches[0][1] < doors[0] < stretches[1][0]                         and not (wide and ends[0] and stretches[0][0] == lo)                         and (stretches[1][1] - doors[0] == doors[0] - stretches[0][0]
                             or (not party_here and abs(doors[0] - (lo + hi) / 2) <= 1)):
                    # one door between two stretches as long as each other (a detached house's
                    # door near its middle: the shorter one's length): mirror-symmetric about it
                    dt = doors[0]
                    reach = min(stretches[1][1] - dt, dt - stretches[0][0])
                    near = max(stretches[1][0] - dt, dt - stretches[0][1])
                    for s, g in (fill(dt + near, dt + reach) if reach >= near else []):
                        openings += [(s, g, False), (2 * dt - (s + g - 1), g, False)]
                else:
                    for s0, s1 in stretches:
                        openings += [(s, g, False) for s, g in fill(s0, s1)]
                # a window over each door; over a run of doors side by side (a garage's
                # wide door, three door objects) one, over its middle (a pair over a wide one)
                runs_d: list = []
                for t in doors:
                    if runs_d and t == runs_d[-1][-1] + 1:
                        runs_d[-1].append(t)
                    else:
                        runs_d.append([t])
                for rd in runs_d:
                    if len(rd) == 1:
                        openings.append((rd[0], 1, True))
                    else:
                        gg = 2 if wide and len(rd) % 2 == 0 else 1
                        openings.append((rd[0] + (len(rd) - gg) // 2, gg, True))
                if bay and level == 0 and g_main == 1 and len(doors) == 1:
                    dt = doors[0]

                    def fits(c):
                        return (a <= c <= b and _edge_at(d, fixed, c) in valid and c not in doors
                                and not (bay_clear and abs(c - dt) <= 1))
                    openings, bay_src = _bay_pairs(openings, dt, fits, "upper" in bay, not any(ends),
                                                   _semi(style) is not None)
            composed.update(run_edges)
            laid = []                        # the openings as laid: (t, g, door?)
            for t, g, is_door in sorted(openings):
                if is_door:
                    laid.append((t, g, True))
                    continue
                group = [_edge_at(d, fixed, t + k) for k in range(g)]
                ok = [e for e in group if e in valid]
                # (a pair may straddle an inside wall: each half is a framed window of its
                # own, and upstairs the bedrooms' partition so often met the pair's middle
                # that the floors stopped lining up)
                if g == 2 and len(ok) == 2:
                    new_windows += group
                    wide_set.update((level, e) for e in group)
                    laid.append((t, 2, False))
                elif ok:
                    new_windows.append(ok[0])
                    laid.append((t if ok[0] == group[0] else t + 1, 1, False))
            if level == 0:
                ground_openings[(d, fixed)] = [(bay_src[t], 1, dr) if g == 2 and t in bay_src else (t, g, dr)
                                               for t, g, dr in laid]
                if bay and "upper" in bay:
                    bay_up[(d, fixed)] = {t for t, g, dr in laid if g == 2 and not dr}
        if not composed:
            continue
        keep = [w for w in st.windows if tuple(w) not in composed]
        st.windows = keep + [e for e in new_windows if e not in set(keep)]
        # pictures, clocks and switches hung where a window now is: taken down
        new_sq = {inner_sq(e) for e in new_windows}
        st.furniture = [f for f in st.furniture
                        if (f[1], f[2]) not in new_sq or C.FURNITURE_LAYERS.get(f[0], "Furniture") == "Furniture"]
    return wide_set


def _dormer_spots_over(storeys, ev) -> list | None:
    """Where an attic eave's dormers go to stand over the windows of the storey below it: one
    over each window, or pair, on that side's wall under the eave, centred on it (a single
    window's half square goes outwards from the middle of the eave, so a front stays mirror
    symmetric), clear of the eave's ends and of each other. None where that wall has none."""
    from . import regional_uk as R
    lvl = ev["level"] - 1
    if lvl < 0 or lvl >= len(storeys):
        return None
    bx, by, bw, bh = ev["strip"]
    side, along_ns = ev["side"], ev["along_ns"]
    length = bh if along_ns else bw
    if side in ("S", "N"):
        line, d = (by + bh if side == "S" else by), "N"
        ts = sorted(x - bx for x, y, dd in storeys[lvl].windows if dd == d and y == line and bx <= x < bx + bw)
    else:
        line, d = (bx + bw if side == "E" else bx), "W"
        ts = sorted(y - by for x, y, dd in storeys[lvl].windows if dd == d and x == line and by <= y < by + bh)
    if not ts:
        return None
    groups = []
    for t in ts:
        if groups and t == groups[-1][-1] + 1 and len(groups[-1]) < 2:
            groups[-1].append(t)
        else:
            groups.append([t])
    small = ev["dkind"] in R.DORMER_SMALL
    # (KnoxMap UK fixes 2026-11-16) a square clear of the eave's ends (a gable, a party wall) is
    # enough over a window: DORMER_MARGIN's two left the outer window of a 10-wide Georgian front
    # without its dormer (three dormers over four windows)
    margin = 1
    centres = [(g[0] + g[-1] + 1) / 2 for g in groups]
    axis = (centres[0] + centres[-1]) / 2        # the windows' own middle: the front's axis
    spots: list = []
    # (review 2 2026-11-16) A small dormer exactly over its window: two squares over a wide pair
    # or two windows side by side, one square over a single window - so it never drifts off the
    # bay. A box (two squares) over a single window has its half square towards the axis. From
    # the axis outwards, so a front stays mirror symmetric; clear of the eave's ends and a
    # square clear of the next. (fixes 2026-11-16) The windows at the same distance from the
    # axis (a mirrored pair) get their dormers together or not at all: one side's alone tipped
    # the row off the front's middle.
    by_dist: dict = {}
    for g, c in zip(groups, centres):
        by_dist.setdefault(round(abs(c - axis) * 2), []).append((g, c))
    # (SR1 2026-11-17; user: "dormers are a bit too close") small dormers at least DORMER_GAP
    # squares apart, the mirrored pairs from the outside in: over a five-bay front the second and
    # fourth windows' dormers, not three in a row a square apart
    gap = DORMER_GAP if small else 1
    best = None
    for outside_in in (False, True):
        spots = []
        _dormer_rows(spots, by_dist, outside_in, small, ev, axis, length, margin, gap)
        if best is None or len(spots) > len(best):
            best = spots
    return sorted(best) or None


def _dormer_rows(spots, by_dist, outside_in, small, ev, axis, length, margin, gap):
    """(SR1) _dormer_spots_over's mirrored pairs, from the middle out or the outside in, into
    `spots`: the one with more dormers is kept, the middle-out one where they tie."""
    from . import regional_uk as R
    for _k, members in sorted(by_dist.items(), reverse=outside_in):
        mine: list = []
        for g, c in members:
            if small:
                wide, s0 = len(g), g[0]
            else:
                wide = R.DORMER_WIDE_OF.get(ev["dkind"], 2)
                s0 = c - wide / 2
                s0 = int(math.ceil(s0)) if c < axis else int(math.floor(s0)) if c > axis else int(round(s0))
                s0 = max(margin, min(length - margin - wide, s0))
            if s0 < margin or s0 + wide > length - margin:
                break
            lo_t, hi_t = g[0], g[-1]
            if not (s0 <= hi_t and lo_t < s0 + wide):
                break                                 # nudged off its window
            if any(not (s0 + wide + gap <= q or q + qw + gap <= s0) for q, qw in spots + mine):
                break
            mine.append((s0, wide))
        else:
            spots += mine
    return sorted(spots) or None


DORMER_GAP = 2          # (SR1) squares of roof between two small dormers, at least


# KnoxMap UK (SR1 2026-11-17; user: "needs windows on all sides", "just missing a few windows"):
# the side wall the camera sees (east of a front to the south or north, south of one to the east
# or west) gets windows where a storey has none on it: over or under the windows another storey
# has on that wall, else one in its middle (two, a quarter in from each end, on a wall of 8 or
# more). Not on a party wall, an attic's wall behind the roof, glazing, or a wall under 3 long.
def _side_windows(storeys, style: dict, skip_of, roofed: dict) -> None:
    street = (style or {}).get("street_side")
    side = {"S": "E", "N": "E", "E": "S", "W": "S"}.get(street)
    if side is None or not storeys:
        return

    def inner_sq(e):
        x, y, d = e
        if d == "N":
            return (x, y - 1) if side == "S" else (x, y)
        return (x - 1, y) if side == "E" else (x, y)
    runs: dict = {}
    for level, st in enumerate(storeys):
        party = set(getattr(st, "party", ()) or ())
        covered = roofed.get(level, set())
        for d, fixed, lo, hi in _front_runs(_front_edges(st.grid, side, party)):
            edges = [_edge_at(d, fixed, t) for t in range(lo, hi + 1)]
            if hi - lo + 1 < 3 or any(inner_sq(e) in covered for e in edges):
                continue
            have = {tuple(o) for o in list(st.windows) + list(st.doors)}
            runs.setdefault((d, fixed, lo, hi), []).append(
                (level, [t for t, e in zip(range(lo, hi + 1), edges) if e in have]))
    for (d, fixed, lo, hi), levels in runs.items():
        length = hi - lo + 1
        template = next((ts for _lvl, ts in levels if ts), None)
        if template is None:
            template = [lo + length // 2] if length < 8 else [lo + length // 4, hi - length // 4]
        for level, ts in levels:
            if ts:
                continue
            st = storeys[level]
            skip = set(skip_of(level)) | set(getattr(st, "party", ()) or ())
            new = [_edge_at(d, fixed, t) for t in template if lo <= t <= hi]
            new = [e for e in new if e not in skip]
            if not new:
                continue
            st.windows = list(st.windows) + new
            sqs = {inner_sq(e) for e in new}
            st.furniture = [f for f in st.furniture
                            if (f[1], f[2]) not in sqs or C.FURNITURE_LAYERS.get(f[0], "Furniture") == "Furniture"]


def _tower_rhythm(storeys, wide_at: set, top: int) -> set:
    """(tower package) A council tower's upper storeys (2 up to `top`, its plant room's storey)
    take the first floor's windows, so every face is one grid up the tower, as the photos'
    (a window over a window, the wide pairs with them); a wall-hung thing in a new window's
    square goes, as _side_windows does. The wide windows' (level, edge) set, made to match."""
    if len(storeys) < 3:
        return wide_at

    def inside(st, x, y):
        g = st.grid
        return 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])

    def inner(st, e):
        """The edge's square in the building, or None where it is not an outside wall."""
        x, y, d = e
        other = (x, y - 1) if d == "N" else (x - 1, y)
        if inside(st, x, y) == inside(st, *other):
            return None
        return (x, y) if inside(st, x, y) else other
    template = [tuple(e) for e in storeys[1].windows]
    wide = {e for lvl, e in wide_at if lvl == 1}
    out = {(lvl, e) for lvl, e in wide_at if lvl < 2 or lvl >= top}
    for level in range(2, min(top, len(storeys))):
        st = storeys[level]
        doors = {tuple(e) for e in st.doors}
        new = [e for e in template if inner(st, e) and e not in doors]
        sqs = {inner(st, e) for e in new}
        st.windows = type(st.windows)(new)
        st.furniture = [f for f in st.furniture
                        if (f[1], f[2]) not in sqs or C.FURNITURE_LAYERS.get(f[0], "Furniture") == "Furniture"]
        out |= {(level, e) for e in new if e in wide}
    return out


TOWER_ROOF_UNIT = "rooftop_furniture_001"     # vanilla's roof air-handling box (tools/make_catalog roof_ac)
TOWER_TANK = "rooftop_furniture_000"          # ...and its taller box: the tank on the motor room
TOWER_ROOF_EVERY = 50                         # a unit for this many squares of open roof
TOWER_ROOF_GAP = 4                            # units at least this far apart


def _tower_columns(storeys, style: dict | None, user_tiles: dict) -> None:
    """(tower package) The columns of a tower's recessed ground floor (regional_uk.tower_recess):
    the wall set's corner post (its "SouthEast" piece) standing on the recess's outer line, under
    the floors above, every regional_uk.TOWER_PIER_EVERY squares between the corner piers."""
    from .regional_uk import TOWER_PIER_EVERY
    post = (((style or {}).get("exterior") or {}).get("tiles") or {}).get("SouthEast")
    if not (style or {}).get("tower_faces") or not post or len(storeys) < 2:
        return

    def inside(lvl, x, y):
        g = storeys[lvl].grid
        return 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])
    g1 = storeys[1].grid
    recess = [(x, y) for y in range(len(g1)) for x in range(len(g1[0])) if inside(1, x, y) and not inside(0, x, y)]
    lines: dict = {}
    for x, y in recess:
        for (dx, dy), pts in (((0, 1), ((x, y + 1), (x + 1, y + 1))), ((0, -1), ((x, y), (x + 1, y))),
                              ((1, 0), ((x + 1, y), (x + 1, y + 1))), ((-1, 0), ((x, y), (x, y + 1)))):
            if not inside(1, x + dx, y + dy):                 # the recess's outer side
                key = (dx, dy, pts[0][1] if dy else pts[0][0])
                lines.setdefault(key, set()).update(pts)
    for (dx, dy, _fixed), pts in lines.items():
        run = sorted(pts, key=lambda p: p[0] if dy else p[1])
        for i, (px, py) in enumerate(run[1:-1], 1):
            if i % TOWER_PIER_EVERY == 0:
                user_tiles.setdefault(0, {}).setdefault((px, py), post)


TOWER_ROOF_DOOR = {"category": "doors",            # vanilla's plain grey steel door (a plant room's)
                   "tiles": {"West": "fixtures_doors_01_052", "North": "fixtures_doors_01_053",
                             "WestOpen": "fixtures_doors_01_054", "NorthOpen": "fixtures_doors_01_055"}}
TOWER_PARAPET = ("fixtures_tower_uk_01_0", "fixtures_tower_uk_01_1")   # trim_kit's parapet, with collision
TOWER_PARAPET_LAYER = "WallFurniture2"           # its north pieces (a corner square takes both)


def _tower_roof_door(building, style: dict | None, roof_plan: dict | None, entries: list):
    """(tower package) A steel door from the lift motor room out onto the tower's main roof:
    (level, x, y, d, tile index), the edge put in that storey's doors; None for another building.
    On the motor room's south wall, else its east, north or west (the camera's faces first), the
    square nearest the wall's middle whose inside is a floor of the room the stair comes up into
    (not the lift shaft, not on the flight or its landing) and whose outside is open roof with a
    square of roof beyond it; a standing piece in the doorway moved off (_clear_for_door)."""
    top = (style or {}).get("blank_from")
    masks = (roof_plan or {}).get("level_masks") or []
    storeys = building.storeys
    if not (style or {}).get("tower_faces") or not top or top >= len(masks) or top >= len(storeys):
        return None
    main, plant, st = masks[top - 1], masks[top], storeys[top]
    h, w = len(main), len(main[0]) if main else 0
    on = lambda g, x, y: 0 <= y < h and 0 <= x < w and bool(g[y][x])                   # noqa: E731
    roof = lambda x, y: on(main, x, y) and not on(plant, x, y)                          # noqa: E731
    cells = [(x, y) for y in range(h) for x in range(w) if on(plant, x, y)]
    if not cells:
        return None
    x0, y0 = min(x for x, _ in cells), min(y for _, y in cells)
    x1, y1 = max(x for x, _ in cells), max(y for _, y in cells)
    stair = building.stairs[top - 1] if len(building.stairs) >= top else None
    flight, landing = set(), None
    if stair:
        sx, sy, sd = stair
        flight = {(sx, sy + i) if sd == "N" else (sx + i, sy) for i in range(5)}
        landing = (sx, sy - 1) if sd == "N" else (sx - 1, sy)
    shaft = getattr(st, "shaft", None)
    in_shaft = lambda x, y: bool(shaft) and shaft[0] <= x <= shaft[2] and shaft[1] <= y <= shaft[3]   # noqa: E731
    grid = st.grid
    room = grid[landing[1]][landing[0]] if landing and on(plant, *landing) and grid[landing[1]][landing[0]] else None
    walls = ([((x, y1 + 1, "N"), (x, y1), (x, y1 + 1), (x, y1 + 2)) for x in range(x0, x1 + 1)],
             [((x1 + 1, y, "W"), (x1, y), (x1 + 1, y), (x1 + 2, y)) for y in range(y0, y1 + 1)],
             [((x, y0, "N"), (x, y0), (x, y0 - 1), (x, y0 - 2)) for x in range(x0, x1 + 1)],
             [((x0, y, "W"), (x0, y), (x0 - 1, y), (x0 - 2, y)) for y in range(y0, y1 + 1)])
    for run in walls:
        mid = (len(run) - 1) / 2
        for k in sorted(range(len(run)), key=lambda k: (abs(k - mid), k)):
            edge, inner, outer, beyond = run[k]
            if not (on(plant, *inner) and grid[inner[1]][inner[0]] and roof(*outer) and roof(*beyond)):
                continue
            if in_shaft(*inner) or inner in flight or inner == landing or edge in st.doors:
                continue
            if room is not None and grid[inner[1]][inner[0]] != room:
                continue
            st.doors.append(edge)
            if getattr(st, "furniture", None):
                st.furniture = _clear_for_door(st, inner, inner, set())
            return (top,) + edge + (_add(entries, TOWER_ROOF_DOOR),)
    return None


def _tower_parapet(painted: dict, roof_plan: dict | None, style: dict | None, user_tiles: dict) -> dict:
    """(tower package) The main roof's edge all round (the floor the motor room stands on): the
    trim kit's white parapet with its wall edge's collision (TOWER_PARAPET, housing_kit/tower_parts.py)
    on every outside edge of the roof, the far faces too, in place of the plain trim piece
    _lay_trims put on the near ones - so the walkable roof is closed in. West pieces on the wall
    furniture layer, north ones on TOWER_PARAPET_LAYER (a corner square takes both)."""
    top = (style or {}).get("blank_from")
    masks = (roof_plan or {}).get("level_masks") or []
    if not (style or {}).get("tower_faces") or not top or top > len(masks):
        return painted
    main = masks[top - 1]
    h, w = len(main), len(main[0]) if main else 0
    on = lambda x, y: 0 <= y < h and 0 <= x < w and bool(main[y][x])                   # noqa: E731
    lay = user_tiles.setdefault(top, {})
    out = {lvl: {n: dict(t) for n, t in layers.items()} for lvl, layers in painted.items()}
    north = out.setdefault(top, {}).setdefault(TOWER_PARAPET_LAYER, {})
    for y in range(h + 1):
        for x in range(w + 1):
            west, nth = on(x - 1, y) != on(x, y), on(x, y - 1) != on(x, y)
            if not (west or nth):
                continue
            lay.pop((x, y), None)                           # the plain trim piece, if any
            if west:
                lay[(x, y)] = TOWER_PARAPET[0]
            if nth:
                north[(x, y)] = TOWER_PARAPET[1]
    return out


def _tower_rooftop(painted: dict, roof_plan: dict | None, style: dict | None, door=None) -> dict:
    """(tower package) A council tower's roof plant (photos 01, 07): vanilla's floor-standing roof
    boxes (the vents and hatches of rooftop_furniture hang from a ceiling, tbx._rooftop) on the main
    roof round the lift motor room, two squares or more in from the parapet (they may stand against
    the motor room's walls), spaced TOWER_ROOF_GAP apart; a tank on the motor room's roof, a square in
    from its edge. Painted on the Furniture layer of the floor each roof is on."""
    top = (style or {}).get("blank_from")
    masks = (roof_plan or {}).get("level_masks") or []
    if not (style or {}).get("tower_faces") or not top or top > len(masks):
        return painted
    main = masks[top - 1]
    plant = masks[top] if top < len(masks) else [[False] * len(main[0]) for _ in main]
    h, w = len(main), len(main[0]) if main else 0
    on = lambda g, x, y: 0 <= y < h and 0 <= x < w and bool(g[y][x])                   # noqa: E731

    def clear(x, y, r, g, plant_gap):
        if not all(on(g, x + dx, y + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)):
            return False
        return not any(on(plant, x + dx, y + dy) for dx in range(-plant_gap, plant_gap + 1)
                       for dy in range(-plant_gap, plant_gap + 1))
    open_roof = [(x, y) for y in range(h) for x in range(w) if clear(x, y, 2, main, 0)]
    if door:                                    # the roof door's way out kept clear (two squares out)
        _lvl, dx, dy, dd = door[:4]
        out_sq = [(dx, dy + k) for k in (-2, -1, 0, 1)] if dd == "N" else [(dx + k, dy) for k in (-2, -1, 0, 1)]
        open_roof = [c for c in open_roof if all(max(abs(c[0] - a), abs(c[1] - b)) > 1 for a, b in out_sq)]
    out = {lvl: {n: dict(t) for n, t in layers.items()} for lvl, layers in painted.items()}
    laid: list = []
    for x, y in sorted(open_roof, key=lambda c: (-(c[0] * 7 + c[1] * 3) % 11, c)):   # spread, stable
        if len(laid) >= max(2, len(open_roof) // TOWER_ROOF_EVERY):
            break
        if all(max(abs(x - a), abs(y - b)) >= TOWER_ROOF_GAP for a, b in laid):
            laid.append((x, y))
            out.setdefault(top, {}).setdefault("Furniture", {})[(x, y)] = TOWER_ROOF_UNIT
    on_plant = [(x, y) for y in range(h) for x in range(w)
                if all(on(plant, x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))]
    if on_plant:
        cx = sum(x for x, _ in on_plant) / len(on_plant)
        cy = sum(y for _, y in on_plant) / len(on_plant)
        x, y = min(on_plant, key=lambda c: (abs(c[0] - cx) + abs(c[1] - cy), c))
        out.setdefault(top + 1, {}).setdefault("Furniture", {})[(x, y)] = TOWER_TANK
    return out


def _resite_dormers(storeys, planned: dict, roof_plan: dict) -> dict:
    """KnoxMap UK: move each attic eave's dormers (regional_uk.roof_plan `dormer_eaves`) over the
    windows of the storey below as _compose_front laid them: the attic storey's pocket squares,
    the eave's slope and Dormer pieces (`planned`, in place) and the dormers' walls and roofs
    (a new roof plan, returned). An eave whose windows give no better places keeps its own."""
    from . import regional_uk as R
    from .layout.furnishing import _cells_for
    dormers = list(roof_plan.get("dormers") or [])
    painted = {lvl: dict(t) for lvl, t in (roof_plan.get("painted") or {}).items()}
    changed = False
    for ev in roof_plan["dormer_eaves"]:
        new = _dormer_spots_over(storeys, ev)
        if not new or new == sorted(R.dormer_spot(s, ev["dkind"]) for s in ev["spots"]):
            continue
        lvl = ev["level"]
        if lvl >= len(storeys):
            continue
        st = storeys[lvl]
        grid = st.grid
        strip, side, dkind = ev["strip"], ev["side"], ev["dkind"]
        bx, by, bw, bh = strip
        inner = {"S": (0, -1), "N": (0, 1), "E": (-1, 0), "W": (1, 0)}[side]
        old_cells = [c for s0 in ev["spots"] for c in R.dormer_cells(side, strip, s0, dkind)]
        new_cells = [c for s0 in new for c in R.dormer_cells(side, strip, s0, dkind)]
        # each new pocket square joins the attic room behind it (the row by the attic wall)
        room_of = {}
        for x, y in new_cells:
            k = 1
            while (x + inner[0] * k, y + inner[1] * k) in new_cells or (x + inner[0] * k, y + inner[1] * k) in old_cells:
                k += 1
            ix, iy = x + inner[0] * k, y + inner[1] * k
            r = grid[iy][ix] if 0 <= iy < len(grid) and 0 <= ix < len(grid[0]) else 0
            if not r:
                break
            room_of[(x, y)] = r
        if len(room_of) != len(new_cells):
            continue
        for x, y in old_cells:
            grid[y][x] = 0
        for (x, y), r in room_of.items():
            grid[y][x] = r
        gone = set(old_cells) - set(new_cells)
        # no window or door left on an old pocket's edges, nor on a new one's (the attic wall's
        # window there would stand inside the room now; the dormer has its own)
        both = set(old_cells) | set(new_cells)
        touch = {(x, y, "N") for x, y in both} | {(x, y + 1, "N") for x, y in both}             | {(x, y, "W") for x, y in both} | {(x + 1, y, "W") for x, y in both}
        st.windows = [w for w in st.windows if tuple(w) not in touch]
        st.doors = [w for w in st.doors if tuple(w) not in touch]
        # every square of a piece, not only its corner: a sofa half in an old pocket hung outside
        st.furniture = [f for f in st.furniture if (f[1], f[2]) not in set(new_cells)
                        and not gone & {(f[1], f[2]), *(_cells_for(*f) if f[0] in C.FURNITURE else ())}]
        # the eave rebuilt: its slope's runs between the dormers, their pieces and roofs
        ps = planned.get(lvl, [])
        in_strip = lambda p: (p[0] == ev["kind"] or p[0] == "Dormer" + side) and bx <= p[3][0] < bx + bw             and by <= p[3][1] < by + bh
        mine = [p for p in ps if in_strip(p)]
        cap_start, cap_end = {}, {}
        start_cap, end_cap = ("cappedN", "cappedS") if ev["along_ns"] else ("cappedW", "cappedE")
        for p in mine:
            if p[2].get(start_cap):
                cap_start[start_cap] = p[2][start_cap]
            if p[2].get(end_cap):
                cap_end[end_cap] = p[2][end_cap]
        pieces, ds, pt = R.eave_pieces(ev["kind"], strip, ev["along_ns"], side, new, dkind, lvl, cap_start, cap_end)
        planned[lvl] = [p for p in ps if not in_strip(p)] + pieces
        old_pockets = {tuple(d["pocket"]) for d in dormers if d["level"] == lvl and d["side"] == side
                       and bx <= d["pocket"][0] < bx + bw and by <= d["pocket"][1] < by + bh}
        dormers = [d for d in dormers if tuple(d["pocket"]) not in old_pockets] + ds
        old_tiles = set()
        for d in [{"pocket": p} for p in old_pockets]:
            for off, tiles in R.dormer_roof_tiles(side, dkind, d["pocket"]).items():
                old_tiles.update((lvl + off, q) for q in tiles)
        for l2, q in old_tiles:
            painted.get(l2, {}).pop(q, None)
        for l2, tiles in pt.items():
            painted.setdefault(l2, {}).update(tiles)
        ev = dict(ev, spots=new)
        changed = True
    if not changed:
        return roof_plan
    return dict(roof_plan, dormers=dormers, painted=painted)


def _lay_drains(storeys, width: int, height: int, pipes, drains: dict, bays: dict | None = None) -> None:
    """KnoxMap UK: a downpipe at each end of every outside wall run the camera
    sees (west walls run along y, north walls along x), from the ground floor
    to the top storey over its square: foot, middle, top, or a one-storey
    piece (regional_uk.DRAINS: [side][end][part]). Not along a party wall (the
    next house's side: QA, 2026-10-19), nor through a bay."""
    def inside(level, x, y):
        g = storeys[level].grid if 0 <= level < len(storeys) else None
        return bool(g) and 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])
    party = set(getattr(storeys[0], "party", ())) if storeys else set()
    in_bay = set((bays or {}).get(0, {}))
    for side in (0, 1):
        edges = [(x, y) for x in range(width + 1) for y in range(height + 1)
                 if inside(0, *((x - 1, y) if side == 0 else (x, y - 1))) and not inside(0, x, y)
                 and (x, y, "WN"[side]) not in party and (x, y) not in in_bay]
        key = (lambda e: (e[0], e[1])) if side == 0 else (lambda e: (e[1], e[0]))
        edges.sort(key=key)
        wall_runs, run = [], []
        for e in edges:
            if run and key(e)[0] == key(run[-1])[0] and key(e)[1] == key(run[-1])[1] + 1:
                run.append(e)
            else:
                if run:
                    wall_runs.append(run)
                run = [e]
        if run:
            wall_runs.append(run)
        for run in wall_runs:
            for end, (x, y) in ((0, run[0]), (1, run[-1])):
                if end == 1 and len(run) == 1:
                    break
                inner = (x - 1, y) if side == 0 else (x, y - 1)
                top = 0
                while inside(top + 1, *inner):
                    top += 1
                for level in range(top + 1):
                    part = 3 if top == 0 else 0 if level == 0 else 2 if level == top else 1
                    drains.setdefault(level, {}).setdefault((x, y), pipes[side][end][part])


# KnoxMap UK soil stacks (drains package, 2026-11-17): which wall a house's stack goes on.
SOIL_FACING = {"W": "E", "N": "S"}            # the way a seen wall's outside faces
SOIL_BACK = {"N": "S", "S": "N", "E": "W", "W": "E"}


SOIL_DOOR_CLEAR = 1                          # squares kept clear each side of a ground-floor door ...
SOIL_CONS_CLEAR = 3                          # ... of each back door where a conservatory is wanted (gardens_uk: 3 wide)


def _lay_soil_stack(storeys, kit: dict, street, paved, eaves: dict, user_tiles: dict, bays: dict,
                    drains: dict, name, conservatory: bool = False) -> None:
    """KnoxMap UK: one soil stack (regional_uk.soil_kit) up an outside wall the camera sees, from
    the ground to the eave of the storeys over it. Never on the
    street front, on a square beyond the wall that is road or pavement (`paved`: the unit's
    squares, build.py's paved_near), a gable wall (only under an eave, `eaves`: the gutters' squares
    or those they would take; a gable's caps on the roof's floor are drawn over the stack's top and
    its vent), a party wall, a window's or a door's square at any storey, a door's neighbour on its
    wall (SOIL_DOOR_CLEAR; SOIL_CONS_CLEAR where the house wants a conservatory: gardens_uk lays it at
    a back door, and the stack came down through it), nor a square already holding a downpipe, a
    porch, a bay or anything else; a house with no such wall has none. Best first: the back (the
    side away from the street) before a side; a lower back part's walls first where the style keeps its bathroom there
    (kit["prefer"] "extension": Victorian back extensions), else the full height; a square with
    plain wall either side (no window, downpipe or corner next to it); then a stable pick."""
    def inside(level, x, y):
        g = storeys[level].grid if 0 <= level < len(storeys) else None
        return bool(g) and 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])
    paved = {tuple(p) for p in paved or ()}
    seen = [_seen_edges(storeys, lvl) for lvl in range(len(storeys))]

    def busy(level, e):
        st = storeys[level]
        return e in (set(getattr(st, "windows", ()) or ()) | set(getattr(st, "doors", ()) or ())
                     | set(getattr(st, "shop_front", None) or ()) | set(getattr(st, "open_edge", None) or ())
                     | set(getattr(st, "railing", None) or ()))

    def taken(level, at):
        return any(at in (src or {}).get(level, {}) for src in (drains, user_tiles, bays))

    doors = set(getattr(storeys[0], "doors", ()) or ()) if storeys else set()   # (a back door's porch, a conservatory)
    eaved = any((eaves or {}).values())          # (no eave at all, a flat roof: no gable either)
    clear = SOIL_CONS_CLEAR if conservatory else SOIL_DOOR_CLEAR
    full = max((lvl for lvl in range(len(storeys)) if any(any(r) for r in storeys[lvl].grid)), default=0)
    cands = []
    for e in seen[0] if storeys else ():
        x, y, d = e
        faces = SOIL_FACING[d]
        if faces == street or (x, y) in paved:
            continue
        top = 0
        while top + 1 < len(storeys) and e in seen[top + 1]:
            top += 1
        if any(busy(lv, e) or taken(lv, (x, y)) for lv in range(top + 1)) or taken(top + 1, (x, y)):
            continue
        if eaved and (x, y) not in eaves.get(top, {}):
            continue                       # a gable wall: its caps would hide the stack's top and vent
        along = [(x, y + k, d) if d == "W" else (x + k, y, d) for k in (-1, 1)]
        # room round it (review): no window jamb, downpipe or corner on the next square along
        crowded = any(a not in seen[0] or any(a in set(getattr(storeys[lv], "windows", ()) or ())
                                              or a[:2] in (drains or {}).get(lv, {}) for lv in range(top + 1))
                      for a in along)
        if any((x, y + k, d) in doors if d == "W" else (x + k, y, d) in doors for k in range(-clear, clear + 1)):
            continue                       # a back door's step, or the conservatory round it
        lower = top < full
        rank = (0 if street is None or faces == SOIL_BACK.get(street) else 1,
                (0 if lower else 1) if kit.get("prefer") == "extension" else (1 if lower else 0),
                1 if crowded else 0,
                _stable_seed(name, x, y, d, "soil") % 997)
        cands.append((rank, e, top))
    if not cands:
        return
    _rank, (x, y, d), top = min(cands)
    pieces = kit["tiles"][0 if d == "W" else 1]
    for lv in range(top + 1):
        part = 3 if top == 0 else 0 if lv == 0 else 2 if lv == top else 1
        drains.setdefault(lv, {})[(x, y)] = pieces[part]
    # (no vent over the eave: 0.9 m of pipe over every roof read as too tall, user 2026-11-29)


GUTTER_LAYER = "WallOverlay4"     # a layer no other house piece uses (drains: WallFurniture2)
# The eaves of a pitched piece the camera sees (buildroofs.py draws only those halves): its
# south edge ("S": the gutter on the North walls of the squares beyond) and its east edge ("E":
# on the West walls). SlopeN / SlopeW fall away from the camera; Dormer pieces have their own.
EAVES_OF = {"PeakWE": "S", "Peak30WE": "S", "SlopeS": "S", "PeakNS": "E", "Peak30NS": "E", "SlopeE": "E",
            "Peak30Quad": "SE"}
# A gutter piece (housing_kit/gutters.py, eight a variant): runs, stop ends, corners.
G_RUN = {"S": 0, "E": 1}
G_START = {"S": 2, "E": 3}
G_CORNER, G_INNER = 4, 7
G_END = {"S": 5, "E": 6}
PEAK30_SPAN = 11                  # buildroofs: a 30-degree peak is drawn eleven squares across at most
LOW_SLOPES = ("One", "Two")       # a lean-to this deep stays under the eave above it


def _own_roof_pieces(storeys, peaked: bool, roof30: bool, garage_only: bool, low_pitch: bool) -> dict:
    """{floor: [(RoofType, Depth, caps, rect)]}: the roofs render_tbx lays itself when no roof
    was planned (as its floor loop does: a pitched roof on the floor above its storey, a flat
    one on the storey)."""
    out: dict = {}
    for level, storey in enumerate(storeys):
        above = storeys[level + 1].grid if level + 1 < len(storeys) else None
        open_above = storeys[level + 1].void if level + 1 < len(storeys) else set()
        exposed = [[v if above is None or not (above[y][x] or (x, y) in open_above) else 0
                    for x, v in enumerate(row)] for y, row in enumerate(storey.grid)]
        if not any(any(row) for row in exposed):
            continue
        for p in _roof_pieces(roof_rects(exposed), peaked and (above is None or PITCH_LOWER_ROOFS), roof30,
                              gable_only=garage_only, low_pitch=low_pitch):
            out.setdefault(level if p[0] == "FlatTop" else level + 1, []).append(p)
    return out


def _lay_gutters(storeys, width: int, height: int, pieces_by_floor: dict, kit: dict, gutters: dict,
                 bays: dict | None = None, dormers=None) -> list:
    """KnoxMap UK: a gutter along each eave the camera sees (EAVES_OF), on the top storey
    under it, on the square beyond the wall (the gutter hangs in front of its North or West
    wall, as the downpipes do): where the eave's wall is an outside wall of that storey, and
    nothing on the square beyond stands up past the eave (an attic's own slopes, a lean-to
    three deep). Each straight run: a stop end where it ends at a gable, plain where it runs on
    across a party wall (the next house's gutter carries on), a mitred corner where a south
    and an east run meet round a hip, the inner corner where one starts from the other's
    wall. A box dormer's front its own short gutter (kit["dormer"], the variant with no fascia:
    the box has its own). `kit` {"main": [8 tiles], "dormer": [8 tiles]}. Returns the main
    runs for the downpipes: [(level, side, [(x, y), ...], (start, end))], start / end one of
    "stop", "party", "inner", "corner", "wall"."""
    def inside(level, x, y):
        g = storeys[level].grid if 0 <= level < len(storeys) else None
        return bool(g) and 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])

    # squares a pitched piece on each floor covers that stand up past an eave beside them
    tall: dict = {}
    for f, ps in pieces_by_floor.items():
        for kind, depth, _cap, (rx, ry, rw, rh) in ps:
            if kind == "FlatTop" or kind.startswith("Dormer") or (kind.startswith("Slope") and depth in LOW_SLOPES):
                continue
            tall.setdefault(int(f), set()).update((x, y) for y in range(ry, ry + rh) for x in range(rx, rx + rw))
    in_bay = {lvl: set(t) for lvl, t in (bays or {}).items()}
    edges = set()
    for f, ps in pieces_by_floor.items():
        level = int(f) - 1
        if not 0 <= level < len(storeys):
            continue
        for kind, _depth, _cap, (rx, ry, rw, rh) in ps:
            sides = EAVES_OF.get(kind, "")
            hh = min(rh, PEAK30_SPAN) if kind == "Peak30WE" else rh
            ww = min(rw, PEAK30_SPAN) if kind == "Peak30NS" else rw
            if "S" in sides:
                edges.update((level, "S", x, ry + hh) for x in range(rx, rx + rw))
            if "E" in sides:
                edges.update((level, "E", rx + ww, y) for y in range(ry, ry + rh))
    keep = set()
    for level, d, x, y in edges:
        inner = (x, y - 1) if d == "S" else (x - 1, y)
        if (inside(level, *inner) and not inside(level, x, y) and (x, y) not in tall.get(level, ())
                and (x, y) not in in_bay.get(level, ())):
            keep.add((level, d, x, y))
    # straight runs
    runs = []
    for d in ("S", "E"):
        key = (lambda e: (e[0], e[3], e[2])) if d == "S" else (lambda e: (e[0], e[2], e[3]))
        run = []
        for e in sorted((e for e in keep if e[1] == d), key=key):
            if run and key(e)[:2] == key(run[-1])[:2] and key(e)[2] == key(run[-1])[2] + 1:
                run.append(e)
            else:
                if run:
                    runs.append(run)
                run = [e]
        if run:
            runs.append(run)
    main = kit["main"]
    starts = {r[0] for r in runs}                  # (level, side, x, y) of each run's first square
    out = []
    for run in runs:
        level, d = run[0][0], run[0][1]
        party = set(getattr(storeys[level], "party", ()) or ())
        squares = [(x, y) for _l, _d, x, y in run]
        (xa, ya), (xb, yb) = squares[0], squares[-1]
        layer = gutters.setdefault(level, {})
        for x, y in squares:
            layer[(x, y)] = main[G_RUN[d]]
        # the start: a party wall, the inner corner (a run of the other side starts here too), a stop
        other = "E" if d == "S" else "S"
        if d == "S" and (xa, ya - 1, "W") in party or d == "E" and (xa - 1, ya, "N") in party:
            start = "party"
        elif (level, other, xa, ya) in starts:
            start = "inner"
            layer[(xa, ya)] = main[G_INNER]
        else:
            start = "stop"
            layer[(xa, ya)] = main[G_START[d]]
        # the end: on the square beyond the run's last
        nx, ny = (xb + 1, yb) if d == "S" else (xb, yb + 1)
        if d == "S" and (nx, ny - 1, "W") in party or d == "E" and (nx - 1, ny, "N") in party:
            end = "party"
        elif inside(level, nx, ny):
            end = "wall"
        elif (level, "E" if d == "S" else "S", *((nx, ny - 1) if d == "S" else (nx - 1, ny))) in keep:
            end = "corner"
            layer[(nx, ny)] = main[G_CORNER]
        else:
            end = "stop"
            if layer.get((nx, ny)) != main[G_CORNER]:
                layer[(nx, ny)] = main[G_END[d]]
        out.append((level, d, squares, (start, end)))
    # a box dormer's front: a short gutter under its fascia (no downpipe: it runs onto the roof)
    for dm in dormers or ():
        if not str(dm.get("kind", "")).startswith("box") or dm.get("side") not in ("S", "E"):
            continue
        d, level = dm["side"], int(dm["level"])
        px, py, pw, ph = dm["pocket"]
        squares = [(x, py + ph) for x in range(px, px + pw)] if d == "S" else [(px + pw, y) for y in range(py, py + ph)]
        layer = gutters.setdefault(level, {})
        tiles = kit.get("dormer") or main
        for k, (x, y) in enumerate(squares):
            layer[(x, y)] = tiles[G_START[d] if k == 0 else G_RUN[d]]
        xb, yb = squares[-1]
        layer.setdefault((xb + 1, yb) if d == "S" else (xb, yb + 1), tiles[G_END[d]])
    return out


def _lay_gutter_drains(storeys, runs, pipes, drains: dict, bays: dict | None = None) -> None:
    """KnoxMap UK: downpipes where the gutters (_lay_gutters' runs) end, from the ground up to
    the gutter, on the wall under it: at a run's two ends, so a front's pipes stand
    symmetrically at its corners; along a terrace one at each party line, the house whose
    run ends there (its east or south end) putting it up and the next house none at its
    start; none at an inner corner, and where a south and an east run meet round a hip, one
    (the south run's). Never on a gable wall: no gutter runs there. A pipe whose wall does
    not reach the ground under it (a jetty, a lower part in front) or that would stand in a
    bay is left out."""
    def inside(level, x, y):
        g = storeys[level].grid if 0 <= level < len(storeys) else None
        return bool(g) and 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])
    in_bay = set((bays or {}).get(0, {}))
    for level, d, squares, (start, end) in runs:
        side = 0 if d == "E" else 1
        spots = []
        if start == "stop":
            spots.append((0, squares[0]))
        if end in ("stop", "party", "corner", "wall") and d == "S" or end in ("stop", "party", "wall") and d == "E":
            if len(squares) > 1 or not spots:
                spots.append((1, squares[-1]))
        for which, (x, y) in spots:
            inner = (x - 1, y) if side == 0 else (x, y - 1)
            if (x, y) in in_bay or not all(inside(lv, *inner) and not inside(lv, x, y) for lv in range(level + 1)):
                continue
            for lv in range(level + 1):
                part = 3 if level == 0 else 0 if lv == 0 else 2 if lv == level else 1
                drains.setdefault(lv, {}).setdefault((x, y), pipes[side][which][part])


# KnoxMap UK detail batch B (2026-11-16): wide porches, the Edwardian pent roof, bargeboards and
# finials (regional_uk.porch3_tiles / pent_kit / barge_kit; asset_creator/housing_kit/roof_porch.py).
PENT_LAYER = "WallOverlay3"       # the pent roof, on the ground floor (bays: Curtains2, gutters: WallOverlay4)
BARGE_LAYER = "Roof2"             # bargeboards over the gable caps (a roof layer: after the caps and slopes)
FINIAL_LAYER = "RoofTop"          # finials, on the same squares
PENT_MAX = 3                      # squares of pent roof at most, the door's included


def _outside_wall(grid, x, y, d) -> bool:
    """(x, y) is outside the storey with the storey behind its West (d "W") or North wall."""
    def inside(px, py):
        return 0 <= py < len(grid) and 0 <= px < len(grid[0]) and bool(grid[py][px])
    return not inside(x, y) and inside(*((x - 1, y) if d == "W" else (x, y - 1)))


def _lay_porch(storey, door, pieces, user_tiles: dict) -> bool:
    """A porch wider than its door's square (doorways_uk_03): `pieces` (before, door's, after)
    along the wall, symmetric about the door; laid only where the squares beside the door are
    plain outside wall of the same front - no window or door in them, no party wall, nothing
    laid there yet - else False (the narrow surround then)."""
    x, y, d = door
    step = (0, 1) if d == "W" else (1, 0)
    squares = [(x - step[0], y - step[1]), (x, y), (x + step[0], y + step[1])]
    openings = {(ox, oy) for ox, oy, od in list(storey.windows) + list(storey.doors) if od == d}
    party = set(getattr(storey, "party", ()) or ())
    for k in (0, 2):
        if pieces[k] is None:
            continue
        sx, sy = squares[k]
        if (not _outside_wall(storey.grid, sx, sy, d) or (sx, sy) in openings or (sx, sy, d) in party
                or (sx, sy) in user_tiles.get(0, {})):
            return False
    for sq, tile in zip(squares, pieces):
        if tile:
            user_tiles.setdefault(0, {})[sq] = tile
    return True


def _lay_pent(storey, kit: dict, door, user_tiles: dict, bays: dict, pents: dict) -> None:
    """The Edwardian pent roof: a tiled lean-to along the street front at the first floor's foot,
    from the side of a bay to the front door, over the door as its porch roof (a post at its
    outer corner); on the squares between, at most PENT_MAX with the door's, each plain outside
    wall of the front with nothing else laid on it. The door's own surround makes way."""
    x, y, d = door
    step = (0, 1) if d == "W" else (1, 0)
    bay_sq = set((bays or {}).get(0, {}))
    party = set(getattr(storey, "party", ()) or ())
    doors = {(ox, oy) for ox, oy, od in storey.doors if od == d and (ox, oy) != (x, y)}
    best = None
    for sgn in (-1, 1):
        run = [(x, y)]
        for n in range(1, PENT_MAX + 1):
            sq = (x + sgn * n * step[0], y + sgn * n * step[1])
            if sq in bay_sq:
                if best is None or len(run) < len(best[1]):
                    best = (sgn, list(run))
                break
            if (len(run) >= PENT_MAX or not _outside_wall(storey.grid, *sq, d) or sq in doors
                    or (*sq, d) in party or sq in user_tiles.get(0, {})):
                break
            run.append(sq)
    if best is None:
        return
    sgn, run = best
    pieces = kit["W" if d == "W" else "N"]
    for sq in run[1:]:
        pents.setdefault(0, {})[sq] = pieces["mid"]
    # the door's square: the open end of the run, its post (the bay closes the other end)
    pents.setdefault(0, {})[(x, y)] = pieces["start_post" if sgn > 0 else "end_post"]
    user_tiles.get(0, {}).pop((x, y), None)


# KnoxMap UK: a block of flats' balconies and Juliet guards (one a flat a
# storey, at its living room's window on a front the camera sees: the square beyond the wall), and
# the door-entry panel beside its communal door; on a layer of their own, drawn after the windows
# (buildtiles ED5_SHEETS). Never over a road or pavement (`paved`: build.py's paved_near), a lower
# roof or a downpipe.
FLATS_LAYER = "Furniture3"
FLAT_LIVING = ("livingroom", "openplan")
# a flat with no living-room window on those fronts: its other rooms', in this order (the review: one
# stack a block read as a token; real blocks have one a flat front)
FLAT_ROOMS = FLAT_LIVING + ("kitchen", "dining", "bedroom", "kidsbedroom")


def _lay_flats_parts(storeys, kit: dict, paved, door, user_tiles: dict, drains: dict, out: dict,
                     doors_out: dict | None = None, s3: dict | None = None) -> None:
    paved = {tuple(p) for p in paved or ()}

    def under(lvl, sq):
        """Over a road or pavement, or over a lower storey (a roof)."""
        if sq in paved:
            return True
        return any(0 <= sq[1] < len(st.grid) and 0 <= sq[0] < len(st.grid[0]) and st.grid[sq[1]][sq[0]]
                   for st in storeys[:lvl])

    balcony, juliet = kit.get("balcony"), kit.get("juliet")
    # deck access along a front, where it fits: then no balconies
    if kit.get("deck") and _lay_flats_deck(storeys, kit, paved, door, drains, out, doors_out, s3):
        balcony = juliet = None
    for lvl in range(1, len(storeys)):
        if not (balcony or juliet):
            break
        st = storeys[lvl]
        grid = st.grid
        openings = {(ox, oy) for ox, oy, od in list(st.windows) + list(st.doors)}
        party = set(getattr(st, "party", ()) or ())
        done = set()            # the flats given one on this storey (a room's unit, else the room)
        seen = []
        for x, y, d in sorted(st.windows, key=lambda e: (e[2], e[1], e[0])):
            if not _outside_wall(grid, x, y, d):
                continue                        # (a north or west front: not seen; the camera's are S and E)
            ix, iy = (x - 1, y) if d == "W" else (x, y - 1)
            v = grid[iy][ix]
            room = st.rooms[v - 1] if v else None
            if room is not None and room.kind in FLAT_ROOMS:
                seen.append((FLAT_ROOMS.index(room.kind) > 1, x, y, d, getattr(room, "unit", 0) or -v))
        for _other, x, y, d, flat in sorted(seen, key=lambda e: (e[0], e[3], e[2], e[1])):
            if flat in done:
                continue
            if under(lvl, (x, y)) or (x, y) in drains.get(lvl, {}) or (x, y) in out.get(lvl, {}):
                continue
            done.add(flat)
            here = out.setdefault(lvl, {})
            # centred on the opening: on the window's own square, or over a pair of windows side by
            # side (a wide window) - never spread onto the plain wall beside it, which set it a square
            # off its opening - with a door in each opening (its slab then meets the door's foot at
            # the floor line)
            step = (0, 1) if d == "W" else (1, 0)
            pair = next((sq for sq in ((x + step[0], y + step[1]), (x - step[0], y - step[1]))
                         if (*sq, d) in st.windows and _flat_of(st, sq, d) == flat and not under(lvl, sq)
                         and sq not in drains.get(lvl, {}) and sq not in here), None)
            squares = sorted([(x, y)] + ([pair] if pair else []))
            for sq in squares:
                _flats_door(st, lvl, (*sq, d), kit.get("door"), doors_out)      # its door
            if not balcony:
                for sq in squares:
                    here[sq] = juliet[d]
                continue
            pieces = balcony[d]
            if pair:
                here[squares[0]], here[squares[1]] = pieces["start"], pieces["end"]
            else:
                here[(x, y)] = pieces["single"]
    panel = kit.get("panel")
    if panel and door and storeys:
        x, y, d = door
        st = storeys[0]
        step = (0, 1) if d == "W" else (1, 0)
        openings = {(ox, oy) for ox, oy, od in list(st.windows) + list(st.doors) if od == d}
        party = set(getattr(st, "party", ()) or ())
        for hand, sq in ((0, (x - step[0], y - step[1])), (1, (x + step[0], y + step[1]))):
            if (_outside_wall(st.grid, *sq, d) and sq not in openings and (*sq, d) not in party
                    and sq not in drains.get(0, {}) and sq not in user_tiles.get(0, {})):
                out.setdefault(0, {})[sq] = panel[d][hand]
                break


def _flat_of(st, sq, d):
    """The flat (a room's unit, else -its index) whose room is behind the outside wall square sq."""
    ix, iy = (sq[0] - 1, sq[1]) if d == "W" else (sq[0], sq[1] - 1)
    if not (0 <= iy < len(st.grid) and 0 <= ix < len(st.grid[0])):
        return None
    v = st.grid[iy][ix]
    return (getattr(st.rooms[v - 1], "unit", 0) or -v) if v else None


# A balcony's or Juliet's French door, and deck access.
FLATS_DECK_MIN = 6           # a deck's front at least this many squares long (stairs at its ends)
FLATS_DECK_LEVELS = 3        # ...on a block of at least this many storeys


def _flats_door(st, lvl: int, opening, door, doors_out) -> None:
    """The window `opening` (x, y, d) of storey `st` made a door (`door`: a tile entry) into
    doors_out[(lvl, x, y, d)], the standing furniture inside it moved off (_clear_for_door)."""
    if not door or doors_out is None or opening not in st.windows or opening in st.doors:
        return
    x, y, d = opening
    st.windows.remove(opening)
    st.doors.append(opening)
    inner = (x - 1, y) if d == "W" else (x, y - 1)
    if getattr(st, "furniture", None):
        st.furniture = _clear_for_door(st, inner, inner, set())
    doors_out[(lvl, x, y, d)] = door


def _lay_flats_deck(storeys, kit: dict, paved: set, door, drains: dict, out: dict, doors_out,
                    s3: dict | None = None) -> bool:
    """Deck access (regional_uk.flats2_kit `deck`): along the longest straight run of outside wall
    the camera sees (an east or south front: the squares beyond the wall) on every upper storey of a
    block of FLATS_DECK_LEVELS or more storeys, FLATS_DECK_MIN squares or longer, a walkway at each
    upper storey (its top one roofed) and a stair at each end of the run that stands clear of road
    and pavement (at least one); never over paving, a lower roof or a doorway, no party wall on it.
    Each flat with a window on the deck gets its own door there (kit `deck_door`), the kitchen's
    first. False where it does not fit (nothing laid). A kit with "stairs3" gets a walkable walkway
    and a real stair instead (_stairs3_deck; `s3` its context, _s3_context)."""
    if kit.get("stairs3"):
        return _stairs3_deck(storeys, kit, paved, door, drains, out, doors_out, s3)
    top = len(storeys) - 1
    if top + 1 < FLATS_DECK_LEVELS:
        return False

    def lower(lvl, sq):
        return any(0 <= sq[1] < len(st.grid) and 0 <= sq[0] < len(st.grid[0]) and st.grid[sq[1]][sq[0]]
                   for st in storeys[:lvl])

    def runs(lvl):
        st = storeys[lvl]
        party = set(getattr(st, "party", ()) or ())
        h, w = len(st.grid), len(st.grid[0]) if st.grid else 0
        found = []
        for d in ("N", "W"):
            for fixed in range((h if d == "N" else w) + 1):
                run = []
                for t in range((w if d == "N" else h) + 1):
                    sq = (t, fixed) if d == "N" else (fixed, t)
                    ok = (_outside_wall(st.grid, *sq, d) and (*sq, d) not in party and sq not in paved
                          and not lower(lvl, sq))
                    if ok:
                        run.append(sq)
                    if not ok or t == (w if d == "N" else h):
                        if len(run) >= FLATS_DECK_MIN:
                            found.append((d, tuple(run)))
                        run = []
        return found
    best = None
    for d, run in runs(1):
        if all((d, run) in runs(lvl) or any(dd == d and set(run) <= set(r) for dd, r in runs(lvl))
               for lvl in range(2, top + 1)):
            if best is None or len(run) > len(best[1]):
                best = (d, run)
    if best is None:
        return False
    d, run = best
    deck = kit["deck"][d]
    ground = storeys[0]
    ground_open = {(ox, oy) for ox, oy, od in list(ground.windows) + list(ground.doors)}

    def stair_ok(sq):              # a stair's foot on the ground: no paving, door or other building
        return (sq not in paved and sq not in ground_open and not lower(1, sq)
                and not (door and sq == tuple(door[:2])))
    ends = [sq for sq in (run[0], run[-1]) if stair_ok(sq)]
    if not ends:
        return False
    for lvl in range(0, top + 1):
        here = out.setdefault(lvl, {})
        for sq in run:
            for k in range(top + 1):                     # the deck takes the wall: no downpipe on it
                drains.get(k, {}).pop(sq, None)
            if sq in ends:
                here[sq] = deck["stair_top" if lvl == top else "stair"]
            elif lvl >= 1:
                here[sq] = deck["mid_top" if lvl == top else "mid"]
        if lvl == 0:
            continue
        st = storeys[lvl]
        mine = set()
        cands = []
        for x, y, wd in list(st.windows):
            if wd != d or (x, y) not in run or (x, y) in ends:
                continue
            ix, iy = (x - 1, y) if d == "W" else (x, y - 1)
            v = st.grid[iy][ix] if 0 <= iy < len(st.grid) and 0 <= ix < len(st.grid[0]) else 0
            room = st.rooms[v - 1] if v else None
            if room is None:
                continue
            flat = getattr(room, "unit", 0) or -v
            cands.append((room.kind != "kitchen", x + y, flat, (x, y, wd)))
        for _k, _o, flat, opening in sorted(cands):
            if flat not in mine:
                mine.add(flat)
                _flats_door(st, lvl, opening, kit.get("deck_door"), doors_out)
    return True


# ==== real outside stairs and walkable walkways ====================================================
# The deck-access and gallery blocks' stairs were scenery (one too-steep picture a storey) and their
# walkways drawn only. With a style's `flats` "stairs3": true (regional_uk.flatart_kit puts "stairs3" in
# the kit) the deck is laid here (_stairs3_deck), not by _lay_flats_deck's drawn deck (which stays as it
# was for every other block):
# - The walkway at every upper storey is walked on as the walkable balconies are: its pieces swapped for
#   collision-free copies (STAIRS3 deck tiles), vanilla's invisible floor on each square, invisible
#   rails (_walkbal_lay's) on its outer edge and ends; each flat on it gets its deck door.
# - It is reached by a real stair, one of the designs below (a lookup, its geometry vanilla's: a
#   flight is three squares climbing north or west, stairsB/M/T on its squares; flights stack on the
#   same squares storey over storey, with a landing at each end and the walkway beside the flight as
#   the way round - Louisville's deck-access blocks), or, where no design fits clear of road, pavement
#   and the building, from the communal stair inside through a door from its landing onto the walkway
#   at every storey ("inner"). Where neither fits, no walkway (the drawn deck's fallback: balconies).
#   Never a drawn stair.
# Designs, in front terms (a along the front, o out from the wall; the walkway is o = 0; a flight
# climbs towards -a or -o, which on a south front is west / north and on an east front north / west):
#   front_flight  an open concrete flight in a lane in front of the walkway (o = 1) near its +a end,
#                 a landing at each end, steel tube rails (1950s-60s council);
#   central_iron  the same at the walkway's middle, York stone treads, cast-iron balusters (Victorian
#                 model dwellings);
#   out_flight    a flight running out at right angles onto the green (o = 1..3), a landing at its foot
#                 and a lane beside it back to the walkway (one flight only on a two-storey block);
#   tower_open    an open concrete stair tower beyond the walkway's +a end, beside the end wall: two
#                 lanes (the way round, the flights) five squares deep, a canopy on top (1960s);
#   tower_brick   the same tower enclosed in the block's own brick (its exterior wall tiles: real
#                 walls), a glass-block slot up its side, a door at its foot, a doorway onto every
#                 walkway, a flat felt roof (inter-war / 1950s);
#   tower_open_m, tower_brick_m   the towers' mirror images, beyond the walkway's -a end (below).
# Everything past the building's tile layers is painted by _stairs3_pad on the finished text, which
# pads the building's rectangle S / E as _walkbal_pad does (rooms, walls, objects and the lot's place
# unchanged). Off (the style's "stairs3" false or absent): nothing here runs.
#
# The stair keeps off the buildings round it: knowing only the road, pavement and tarmac, two brick
# stair towers stood inside the next block and garden fences ran across stairs. Build (build._stairs3_room,
# from its map of which building owns each square) gives a stairs3 block's style "stairs3_taken" (the
# other buildings' squares round it) and "stairs3_blocked" (those, every square touching one or as near
# another building as this one, and every square outside its own plot), in the block's own coordinates;
# render_tbx hands them to _stairs3_deck (_s3_context):
# - a walkway square, or the square past it where its outer rail stands, on another building: not
#   part of a walkway (_s3_taken);
# - a design is placed only where every square it paints or needs, on every level, is clear of
#   "stairs3_blocked", and its foot (the square before the bottom flight on the ground) has a square
#   beside it that is no building's, to come from (_s3_clear);
# - the designs and their places are tried in a fixed order (the block's own design first, at each of
#   its places on its longest front, then its other fronts; then the style's other designs; then
#   "inner"), the places going on along the walkway after the first ones (_stairs3_placements).
# Where nothing fits the block gets no outside stair and no walkway. Without the two keys (the
# showcase's exhibits, a style without stairs3) nothing is kept off.
# stairs3_squares reads a finished .tbx's stair back (Build: the squares go into its occupied map, so
# fences, gardens and props keep off them, and the foot gets a way out through the fences).
STAIRS3_LAYERS = {"floor": "FloorOverlay4", "wall": "WallTrim2", "frame": "Frames", "door": "Doors",
                  "art": "Curtains3", "over": "Curtains4", "rail": "FloorOverlay2", "roof": "FloorOverlay3"}
# (da, o) of each design's foot (the ground square before its bottom flight) from its anchor
_S3_FOOT = {"front_flight": (0, 1), "central_iron": (0, 1), "out_flight": (0, 4),
            "tower_open": (1, 1), "tower_brick": (1, 1), "tower_open_m": (-1, 1), "tower_brick_m": (-1, 1)}


def _s3_context(plan, style) -> dict:
    """What _stairs3_deck needs of the building render_tbx is writing: "stairs" its stairs (an "inner"
    door keeps off their flights), "taken" / "blocked" Build's squares round it (its style's
    stairs3_taken / stairs3_blocked); _stairs3_deck puts its plan in "plan" (for _walkbal_lay)."""
    return {"stairs": list(getattr(plan, "stairs", None) or []),
            "taken": {tuple(s) for s in (style or {}).get("stairs3_taken") or ()},
            "blocked": {tuple(s) for s in (style or {}).get("stairs3_blocked") or ()}}


def _s3_role(lvl: int, top: int) -> str:
    return "g" if lvl == 0 else "t" if lvl == top else "m"


def _s3_module(design: str, top: int, anchor: int) -> dict:
    """A design's squares in front terms, by level: "floor" {lvl: {(a, o)}}, "art" {lvl: {(a, o): (role,
    da, do)}}, "rail" {lvl: {(a, o): {"A"/"O"}}} (an edge on the square's low-a / low-o side), "open"
    {lvl: {a}} (walkway squares drawn without their parapet), "skip" {lvl: {a}} (no outer rail there),
    "hi_open" (the walkway's +a end opens into the design), "ground" (squares on the ground it needs
    clear of paving), "space" (squares it needs outside the building at every level), "wall" {lvl:
    {(a, o): [(edge, kind)]}}, "roof" {(a, o)}, "foot" (the ground square before its bottom flight).
    `anchor`: the foot landing's a (front_flight, central_iron), the flight's lane (out_flight), the
    tower's first lane (towers). A mirrored tower's: _s3_mirror_module."""
    from .regional_uk import STAIRS3_ART, STAIRS3_MIRRORED
    if design in STAIRS3_MIRRORED:
        return _s3_mirror_module(design, top, anchor)
    m = {"floor": {}, "art": {}, "rail": {}, "open": {}, "skip": {}, "hi_open": False, "ground": set(),
         "space": set(), "wall": {}, "roof": set()}

    def put(lvl, key, sq, val=None):
        d = m[key].setdefault(lvl, {} if key in ("art", "rail", "wall") else set())
        if key == "art":
            d[sq] = val
        elif key == "rail":
            d.setdefault(sq, set()).add(val)
        elif key == "wall":
            d.setdefault(sq, []).append(val)
        else:
            d.add(sq)
    art = STAIRS3_ART[design]
    for lvl in range(top + 1):
        role = _s3_role(lvl, top)
        for da, do in art[role]:
            if design == "out_flight" and role == "g" and da == 1 and top < 2:
                continue                                # (the piers under the lane back: none on two storeys)
            put(lvl, "art", (anchor + da, do), (role, da, do))
    A = anchor
    if design in ("front_flight", "central_iron"):
        m["ground"] |= {(A + da, 1) for da in range(-4, 1)} | {(A + da, 2) for da in range(-3, 0)}
        m["space"] |= {(A + da, o) for da in range(-4, 2) for o in (1, 2)}
        for lvl in range(top + 1):
            if lvl == 0:
                for da in range(-3, 0):
                    put(0, "rail", (A + da, 1), "O")
                    put(0, "rail", (A + da, 2), "O")
                continue
            put(lvl, "floor", (A - 4, 1))
            put(lvl, "rail", (A - 4, 1), "A")
            put(lvl, "rail", (A - 4, 2), "O")
            put(lvl, "open", A - 4)
            put(lvl, "skip", A - 4)
            if lvl < top:
                put(lvl, "floor", (A, 1))
                put(lvl, "rail", (A + 1, 1), "A")
                for da in range(-3, 1):
                    put(lvl, "rail", (A + da, 2), "O")
                put(lvl, "open", A)
                put(lvl, "skip", A)
    elif design == "out_flight":
        stacked = top >= 2
        m["ground"] |= {(A, o) for o in range(1, 5)} | {(A + 1, o) for o in range(1, 4)}
        m["space"] |= {(A + da, o) for da in range(0, 3 if stacked else 2) for o in range(1, 6 if stacked else 5)}
        if stacked:
            m["ground"] |= {(A + 1, 4)}
        for lvl in range(top + 1):
            if lvl == 0:
                for o in range(1, 4):
                    put(0, "rail", (A, o), "A")
                    put(0, "rail", (A + 1, o), "A")
                continue
            put(lvl, "skip", A)                      # the arrival from the flight below
            put(lvl, "open", A)
            if lvl < top:
                put(lvl, "skip", A + 1)
                put(lvl, "open", A + 1)
                put(lvl, "floor", (A, 4))
                for o in range(1, 5):
                    put(lvl, "floor", (A + 1, o))
                    put(lvl, "rail", (A, o), "A")
                    put(lvl, "rail", (A + 2, o), "A")
                for o in range(1, 4):
                    put(lvl, "rail", (A + 1, o), "A")
                put(lvl, "rail", (A, 5), "O")
                put(lvl, "rail", (A + 1, 5), "O")
    else:                                               # the towers: lanes A (the way round), A + 1 (flights)
        m["hi_open"] = True
        m["space"] |= {(A + da, o) for da in (0, 1) for o in range(-4, 1)}
        m["ground"] |= m["space"] | {(A + 2, o) for o in range(-4, 1)} | {(A, 1), (A + 1, 1)}
        brick = design == "tower_brick"
        for lvl in range(top + 1):
            if brick:
                for o in range(-4, 1):
                    put(lvl, "wall", (A + 2, o), ("A", "wall"))
                put(lvl, "wall", (A, -4), ("O", "wall"))
                put(lvl, "wall", (A + 1, -4), ("O", "wall"))
                put(lvl, "wall", (A, 1), ("O", "wall"))
                # (an open doorway at the foot: the game locks an outside door at random)
                put(lvl, "wall", (A + 1, 1), ("O", "doorway" if lvl == 0 else "wall"))
                put(lvl, "wall", (A + 2, 1), ("SE", "post"))
                put(lvl, "wall", (A, 0), ("A", "wall" if lvl == 0 else "doorway"))
                for o in range(-4, 0):
                    put(lvl, "wall", (A, o), ("A", "own"))      # where the building has no wall there
            if lvl == 0:
                for o in range(-3, 0):
                    put(0, "rail", (A + 1, o), "A")
                    if not brick:
                        put(0, "rail", (A + 2, o), "A")
                continue
            for o in range(-4, 1):
                put(lvl, "floor", (A, o))
            put(lvl, "floor", (A + 1, -4))
            put(lvl, "floor", (A + 1, 0))
            for o in range(-3, 0):
                put(lvl, "rail", (A + 1, o), "A")              # the way round from the flight / the hole
            if lvl == top:
                put(lvl, "rail", (A + 1, 0), "O")              # the hole's foot end
            if not brick:
                for o in range(-4, 1):
                    put(lvl, "rail", (A + 2, o), "A")
                for da in (0, 1):
                    put(lvl, "rail", (A + da, -4), "O")
                    put(lvl, "rail", (A + da, 1), "O")
        if brick:
            m["roof"] = {(A + da, o) for da in (0, 1) for o in range(-4, 1)}
    fa, fo = _S3_FOOT[design]
    m["foot"] = (anchor + fa, fo)
    return m


# A stair tower's art is drawn one way round, so each tower has a mirror image (regional_uk.STAIRS3_MIRROR,
# sheet fixtures_stairs_uk_03): the same tower beyond the walkway's -a end (a block whose +a end is taken
# keeps its tower), its two lanes, walls, rails, floors and roof mirrored along the front about its way
# round (anchor a0 - 1: the way round beside the walkway's first square, the flights in the lane past
# it). Only the tower's place is mirrored, never the climb: its flights still climb towards -o (north
# or west, the only ways the game's stairs go), stacked on the same three squares, a floored arrival
# past each top, the foot an open doorway in its front. The walkway's -a end then opens into the
# tower ("lo_open": no end rail or end return there, a doorway on its first square's low-a edge) and
# its +a end is closed as usual. The building's own end wall stands on the walkway's side of the
# tower (on the building's squares: "own_in", painted only where the building has no square there),
# and the tower's SE corner post moves to where its front meets that wall. The mirrors are tried right
# after their own tower's places, before the next design (_stairs3_deck), with the same clearance
# (_s3_clear, the foot reached) and read-back (stairs3_squares, _S3_FOOT) as any design.
# A walkway usually starts on the lot's first row or column, so the mirror stands west or north of the
# lot ("neg_ok": squares at x or y < 0), where a lot placed by its NW corner cannot grow: _stairs3_pad
# notes those squares' tiles in the .tbx (_s3_outside) and Build lays them as loose lots beside it
# (stairs3_outside; stairs3_squares reads them back with the rest).
def _s3_mirror_module(design: str, top: int, anchor: int) -> dict:
    """A mirrored tower's module (_s3_module's keys, front terms): its tower's module at anchor 0 with
    every square (a, o) at (anchor - a, o) and every low-a edge on the square past it; its art from
    the mirror's own STAIRS3_ART (the brick tower's slot on its front, (0, 1))."""
    from .regional_uk import STAIRS3_ART, STAIRS3_MIRRORED
    base = _s3_module(STAIRS3_MIRRORED[design], top, 0)
    A = anchor

    def sq(s, e="O"):
        return (A - s[0] + (1 if e == "A" else 0), s[1])
    m = {"floor": {}, "art": {}, "rail": {}, "open": {}, "skip": {}, "hi_open": False, "lo_open": True, "neg_ok": True,
         "ground": {sq(s) for s in base["space"]} | {(A, 1), (A - 1, 1), (A + 1, 1)},
         "space": {sq(s) for s in base["space"]}, "wall": {}, "roof": {sq(s) for s in base["roof"]},
         "foot": (A + _S3_FOOT[design][0], _S3_FOOT[design][1])}
    for lvl, sqs in base["floor"].items():
        m["floor"][lvl] = {sq(s) for s in sqs}
    for lvl, es in base["rail"].items():
        for s, edges in es.items():
            for e in edges:
                m["rail"].setdefault(lvl, {}).setdefault(sq(s, e), set()).add(e)
    for lvl, ws in base["wall"].items():
        for s, walls in ws.items():
            for e, kind in walls:
                if e == "SE":
                    continue                   # the SE post: where the front meets the walkway's wall
                put = m["wall"].setdefault(lvl, {}).setdefault(sq(s, e), [])
                put.append((e, "own_in" if kind == "own" else kind))
        if ws:
            m["wall"][lvl].setdefault((A + 1, 1), []).append(("SE", "post"))
    role = {0: "g", top: "t"}
    for lvl in range(top + 1):
        r = role.get(lvl, "m")
        m["art"][lvl] = {(A + da, do): (r, da, do) for da, do in STAIRS3_ART[design][r]}
    return m


def _stairs3_placements(design: str, a0: int, a1: int, top: int) -> list:
    """Where a design may go on a walkway a0..a1, best first (anchors, see _s3_module): its first
    places, then every other place along the walkway from its +a end; a mirrored tower's beyond the
    walkway's -a end."""
    from .regional_uk import STAIRS3_MIRRORED
    if design in STAIRS3_MIRRORED:
        return [a0 - 1]
    n = a1 - a0 + 1
    first, more = [], ()
    if design == "front_flight" and n >= 5:
        first, more = [a1, a0 + 4], range(a1, a0 + 3, -1)
    elif design == "central_iron" and n >= 5:
        c = (a0 + a1) // 2
        first, more = [c + 2, c + 1, c + 3], range(a1, a0 + 3, -1)
    elif design == "out_flight" and n >= 2:
        first, more = [a1 - 1, a0, (a0 + a1) // 2], range(a1 - 1, a0 - 1, -1)
    elif design in ("tower_open", "tower_brick"):
        first = [a1 + 1]
    return first + [a for a in more if a not in first]


def _s3_taken(sq, d, taken) -> bool:
    """A walkway square, or the square past it (its outer rail's), on another building (`taken`)."""
    if not taken:
        return False
    return sq in taken or ((sq[0], sq[1] + 1) if d == "N" else (sq[0] + 1, sq[1])) in taken


def _s3_clear(mod, xy, built, blocked, taken) -> bool:
    """Every square of a module (_s3_module, front terms; `xy` to the building's squares) off the
    squares Build blocked, and a square beside its foot, no building's, to come from."""
    sqs = set(mod["ground"]) | set(mod["space"]) | set(mod["roof"])
    for key in ("floor", "art", "rail", "wall"):
        for v in mod[key].values():
            sqs |= set(v)
    if blocked and any(xy(*s) in blocked for s in sqs):
        return False
    stand = set(mod["art"].get(0, {})) | set(mod["wall"].get(0, {}))
    fa, fo = mod["foot"]
    return any(s not in stand and (min(xy(*s)) >= 0 or mod.get("neg_ok")) and not built(xy(*s)) and xy(*s) not in taken
               for s in ((fa + 1, fo), (fa, fo + 1), (fa - 1, fo), (fa, fo - 1)))


def _stairs3_deck(storeys, kit: dict, paved: set, door, drains: dict, out: dict, doors_out,
                  ctx: dict | None = None) -> bool:
    """The walkway and its stair (kit "stairs3"); `ctx` (_s3_context) the building's stairs and Build's
    squares round it, and the plan for _stairs3_pad goes into ctx["plan"]. False where no walkway is
    laid (nothing laid). The designs are tried in the kit's order, each stair tower followed by its
    mirror image (unless the kit names that itself)."""
    from .regional_uk import STAIRS3_MIRROR
    s3 = kit["stairs3"]
    order = []
    for name in s3["order"]:
        order.append(name)
        if STAIRS3_MIRROR.get(name) and STAIRS3_MIRROR[name] not in s3["order"]:
            order.append(STAIRS3_MIRROR[name])
    ctx = {} if ctx is None else ctx
    taken, blocked = ctx.get("taken") or (), ctx.get("blocked") or ()
    top = len(storeys) - 1
    if top < 1 or top + 1 < s3.get("levels", FLATS_DECK_LEVELS):
        return False

    def lower(lvl, sq):
        return any(0 <= sq[1] < len(st.grid) and 0 <= sq[0] < len(st.grid[0]) and st.grid[sq[1]][sq[0]]
                   for st in storeys[:lvl])

    def built(sq):                       # a square of the building on any storey
        return any(0 <= sq[1] < len(st.grid) and 0 <= sq[0] < len(st.grid[0]) and st.grid[sq[1]][sq[0]]
                   for st in storeys)

    def runs(lvl):
        st = storeys[lvl]
        party = set(getattr(st, "party", ()) or ())
        h, w = len(st.grid), len(st.grid[0]) if st.grid else 0
        found = []
        for d in ("N", "W"):
            for fixed in range((h if d == "N" else w) + 1):
                run = []
                for t in range((w if d == "N" else h) + 1):
                    sq = (t, fixed) if d == "N" else (fixed, t)
                    ok = (_outside_wall(st.grid, *sq, d) and (*sq, d) not in party and sq not in paved
                          and not lower(lvl, sq) and not _s3_taken(sq, d, taken))
                    if ok:
                        run.append(sq)
                    if not ok or t == (w if d == "N" else h):
                        if len(run) >= FLATS_DECK_MIN:
                            found.append((d, tuple(run)))
                        run = []
        return found
    cands = []
    for d, run in runs(1):
        if all(any(dd == d and set(run) <= set(r) for dd, r in runs(lvl)) for lvl in range(2, top + 1)):
            cands.append((d, run))
    if not cands:
        return False
    cands.sort(key=lambda c: -len(c[1]))

    def geo(d, run):
        fixed = run[0][0] if d == "W" else run[0][1]
        a0, a1 = (run[0][1], run[-1][1]) if d == "W" else (run[0][0], run[-1][0])
        door_a = {(dx if d == "N" else dy) for dx, dy, dd in storeys[0].doors
                  if dd == d and (dy if d == "N" else dx) == fixed and _outside_wall(storeys[0].grid, dx, dy, d)}
        return fixed, a0, a1, door_a

    def fits(mod, d, fixed, door_a) -> bool:
        for a, o in mod["space"]:
            x, y = (fixed + o, a) if d == "W" else (a, fixed + o)
            if (min(x, y) < 0 and not mod.get("neg_ok")) or built((x, y)):     # neg_ok: a mirrored tower
                return False
        for a, o in mod["ground"]:
            if ((fixed + o, a) if d == "W" else (a, fixed + o)) in paved:
                return False
        if any(a in door_a and o in (1, 2) for a, o in mod["ground"]):
            return False                 # never in front of a door on the ground floor (the entrance)
        return _s3_clear(mod, lambda a, o: (fixed + o, a) if d == "W" else (a, fixed + o), built, blocked, taken)
    plan_mod, design, d, run = None, None, None, None
    for name in order:                 # the block's own design first, on its longest front first
        for cd, crun in cands:
            fixed, a0, a1, door_a = geo(cd, crun)
            if name == "inner":
                if _stairs3_inner(storeys, kit, crun, cd, top, doors_out, dry=True, stairs=ctx.get("stairs")):
                    design, d, run = "inner", cd, crun
                    break
                continue
            for anchor in _stairs3_placements(name, a0, a1, top):
                mod = _s3_module(name, top, anchor)
                if fits(mod, cd, fixed, door_a):
                    plan_mod, design, d, run = mod, name, cd, crun
                    break
            if design:
                break
        if design:
            break
    if design is None:
        return False
    side = 0 if d == "W" else 1
    fixed, a0, a1, _door_a = geo(d, run)

    def xy(a, o):
        return (fixed + o, a) if d == "W" else (a, fixed + o)

    def edge(e):
        return {"A": "N", "O": "W"}[e] if d == "W" else {"A": "W", "O": "N"}[e]
    if design == "inner":
        _stairs3_inner(storeys, kit, run, d, top, doors_out, dry=False, stairs=ctx.get("stairs"))
        plan_mod = {"floor": {}, "art": {}, "rail": {}, "open": {}, "skip": {}, "hi_open": False,
                    "ground": set(), "space": set(), "wall": {}, "roof": set()}
    from .regional_uk import WALK_FLOOR, walk_rail, stairs3_tile
    tiles = s3["deck"][d]
    plan = {"design": design, "side": side, "top": top, "layers": {}, "squares": set()}

    def paint(lvl, layer, sq, tile):
        plan["layers"].setdefault(lvl, {}).setdefault(layer, {})[sq] = tile
        plan["squares"].add(sq)
    rails: dict = {}
    for lvl in range(1, top + 1):
        here = out.setdefault(lvl, {})
        opened = plan_mod["open"].get(lvl, set())
        for a in range(a0, a1 + 1):
            sq = xy(a, 0)
            here[sq] = tiles[("open" if a in opened else "mid") + ("_top" if lvl == top else "")]
            paint(lvl, "floor", sq, WALK_FLOOR)
            if a not in plan_mod["skip"].get(lvl, set()):
                rails.setdefault(lvl, {}).setdefault(xy(a, 1), set()).add(edge("O"))
        if not plan_mod.get("lo_open"):                          # (lo_open: a tower at the -a end)
            rails.setdefault(lvl, {}).setdefault(xy(a0, 0), set()).add(edge("A"))
            paint(lvl, "over", xy(a0, 0), s3["ends"][d][0])      # the parapet's return across each end
        if not plan_mod["hi_open"]:
            rails[lvl].setdefault(xy(a1 + 1, 0), set()).add(edge("A"))
            paint(lvl, "over", xy(a1, 0), s3["ends"][d][1])
    for sq in run:
        for k in range(top + 1):
            drains.get(k, {}).pop(sq, None)
    for lvl in range(top + 1):
        for (a, o) in plan_mod["floor"].get(lvl, set()):
            paint(lvl, "floor", xy(a, o), WALK_FLOOR)
        for (a, o), es in plan_mod["rail"].get(lvl, {}).items():
            rails.setdefault(lvl, {}).setdefault(xy(a, o), set()).update(edge(e) for e in es)
        for (a, o), (role, da, do) in plan_mod["art"].get(lvl, {}).items():
            paint(lvl, "art", xy(a, o), stairs3_tile(design, side, role, da, do))
            for k in range(top + 1):
                drains.get(k, {}).pop(xy(a, o), None)
        for (a, o), walls in plan_mod["wall"].get(lvl, {}).items():
            sq = xy(a, o)
            for e, kind in walls:
                if kind in ("own", "own_in"):         # own_in: the building's square is sq itself
                    inner = xy(a - 1, o) if kind == "own" else sq
                    if 0 <= inner[1] < len(storeys[lvl].grid) and 0 <= inner[0] < len(storeys[lvl].grid[0]) \
                            and storeys[lvl].grid[inner[1]][inner[0]]:
                        continue                      # the building's own wall stands there
                    kind = "wall"
                prev = plan["layers"].get(lvl, {}).get("wall", {}).get(sq)
                w = "SouthEast" if e == "SE" else ("North" if edge(e) == "N" else "West")
                if prev and prev in ("@North", "@West") and w in ("North", "West") and prev != "@" + w:
                    w = "NorthWest"
                if kind in ("door", "doorway"):
                    paint(lvl, "wall", sq, f"@{w}Door")
                    paint(lvl, "frame", sq, f"@frame:{w}")
                    if kind == "door":
                        paint(lvl, "door", sq, f"@door:{w}")
                else:
                    paint(lvl, "wall", sq, f"@{w}")
    for sq in plan_mod["roof"]:
        paint(top + 1, "roof", xy(*sq), s3.get("roof") or "roofs_flat_uk_01_000")
    for lvl, es in rails.items():
        for sq, e in es.items():
            paint(lvl, "rail", sq, walk_rail(e))
    plan["door"] = s3.get("tower_door")
    # each flat with a window on the walkway its own door there, the kitchen's first (as on a drawn deck)
    for lvl in range(1, top + 1):
        st = storeys[lvl]
        mine, cands = set(), []
        for x, y, wd in list(st.windows):
            if wd != d or (x, y) not in run:
                continue
            ix, iy = (x - 1, y) if d == "W" else (x, y - 1)
            v = st.grid[iy][ix] if 0 <= iy < len(st.grid) and 0 <= ix < len(st.grid[0]) else 0
            room = st.rooms[v - 1] if v else None
            if room is None or not (getattr(room, "unit", 0) or 0):
                continue
            cands.append((room.kind != "kitchen", x + y, room.unit, (x, y, wd)))
        for _k, _o, flat, opening in sorted(cands):
            if flat not in mine:
                mine.add(flat)
                _flats_door(st, lvl, opening, kit.get("deck_door"), doors_out)
    ctx["plan"] = plan
    return True


def _stairs3_inner(storeys, kit, run, d, top, doors_out, dry: bool, stairs=None) -> bool:
    """"inner": a door from the communal stair's landing (a shared room, unit 0, behind the walkway's
    wall) onto the walkway at every upper storey, never with a flight inside it (`stairs`: the
    building's, a storey's each); True where every storey has one (dry: only checked)."""
    stairs = stairs or []
    picks = []
    for lvl in range(1, top + 1):
        st = storeys[lvl]
        busy = set()
        for k in (lvl - 1, lvl):             # the flight arriving here, the one leaving
            if 0 <= k < len(stairs):
                sx, sy, sd = stairs[k]
                busy |= set(_s3_flight_squares(sx, sy, sd))
        got = None
        for x, y in run:
            ix, iy = (x - 1, y) if d == "W" else (x, y - 1)
            if not (0 <= iy < len(st.grid) and 0 <= ix < len(st.grid[0])) or not st.grid[iy][ix]:
                continue
            room = st.rooms[st.grid[iy][ix] - 1]
            if (getattr(room, "unit", 0) or 0) or room.kind in FLAT_ROOMS or (ix, iy) in busy:
                continue
            got = (x, y, d)
            if got in st.windows or got in st.doors:
                break
        if got is None:
            return False
        picks.append((lvl, got))
    if dry:
        return True
    for lvl, opening in picks:
        st = storeys[lvl]
        if opening in st.doors:
            continue
        if opening in st.windows:
            _flats_door(st, lvl, opening, kit.get("deck_door"), doors_out)
            continue
        x, y, dd = opening
        st.doors.append(opening)
        inner = (x - 1, y) if dd == "W" else (x, y - 1)
        if getattr(st, "furniture", None):
            st.furniture = _clear_for_door(st, inner, inner, set())
        if doors_out is not None and kit.get("deck_door"):
            doors_out[(lvl, x, y, dd)] = kit["deck_door"]
    return True


def _s3_flight_squares(x, y, d):
    """A stairs object's three squares (buildtiles._stair_squares)."""
    return [(x, y + 1 + i) for i in range(3)] if d == "N" else [(x + 1 + i, y) for i in range(3)]


def _stairs3_pad(text: str, plan: dict) -> str:
    """The .tbx text with a stairs3 plan's layers painted in (STAIRS3_LAYERS), the building's rectangle
    grown S / E as far as they reach (as _walkbal_pad: its rooms, objects and place unchanged). Wall,
    frame and door names "@..." are the building's own exterior wall entry, door frame and the plan's
    door."""
    import re
    head = re.search(r'(<building version="[^"]*" width=")(\d+)(" height=")(\d+)(")', text)
    w, h = int(head.group(2)), int(head.group(4))
    squares = plan["squares"]
    # one past the furthest square, as a margin (the plot must also reach it: a showcase plot one row
    # short cut an out_flight's landing rail off)
    w2 = max([w] + [x + 1 for x, _ in squares])
    h2 = max([h] + [y + 1 for _, y in squares])
    pe, ps = w2 - w, h2 - h
    entries = re.findall(r"<tile_entry[^>]*>(.*?)</tile_entry>", text, flags=re.S)

    def entry(attr):
        m = re.search(attr + r'="(\d+)"', text[head.start():text.find(">", head.start())])
        n = int(m.group(1)) if m else 0
        return dict(re.findall(r'<tile enum="([^"]*)" tile="([^"]*)"', entries[n - 1])) if 0 < n <= len(entries) else {}
    ext, frame = entry("ExteriorWall"), entry("DoorFrame")
    door = (plan.get("door") or {}).get("tiles") or {}

    def resolve(t):
        if not t.startswith("@"):
            return t
        if t.startswith("@frame:"):
            return frame.get(t[7:], "")
        if t.startswith("@door:"):
            return door.get(t[6:], "")
        return ext.get(t[1:]) or ext.get(t[1:].replace("Door", ""), "")
    layers = {lvl: {name: {sq: resolve(t) for sq, t in tiles.items() if resolve(t)}
                    for name, tiles in ls.items()} for lvl, ls in plan["layers"].items()}
    text = text[:head.start()] + f"{head.group(1)}{w2}{head.group(3)}{h2}{head.group(5)}" + text[head.end():]
    names = re.findall(r'  <tile tile="([^"]*)"/>', text[text.find(" <user_tiles>"):text.find(" </user_tiles>")]) \
        if " <user_tiles>" in text else []
    add = [t for t in sorted({t for ls in layers.values() for tiles in ls.values() for t in tiles.values()})
           if t not in names]
    if add:
        lines = "".join(f'\n  <tile tile="{t}"/>' for t in add)
        if " </user_tiles>" in text:
            at = text.find(" </user_tiles>")
            text = text[:at].rstrip("\n") + lines + "\n" + text[at:]
        else:
            at = text.find(" <used_tiles>")
            text = text[:at] + " <user_tiles>" + lines + "\n </user_tiles>\n" + text[at:]
    index = {t: i + 1 for i, t in enumerate(names + add)}

    def grid_text(rows):
        return "\n" + "".join(",".join(r) + ("," if i < len(rows) - 1 else "") + "\n" for i, r in enumerate(rows))
    if pe or ps:
        def rooms(m):
            rows = [r + ",0" * pe for r in m.group(1).split(",\n")] + [",".join(["0"] * w2)] * ps
            return "<rooms>\n" + ",\n".join(rows) + "\n</rooms>"

        def tiles(m):
            vals = [v for v in re.split(r"[,\s]+", m.group(2).strip()) if v]
            if len(vals) != (w + 1) * (h + 1):
                raise ValueError(f"_stairs3_pad: a tile layer has {len(vals)} values, expected {(w + 1) * (h + 1)}")
            rows = [vals[y * (w + 1):(y + 1) * (w + 1)] + ["0"] * pe for y in range(h + 1)] + [["0"] * (w2 + 1)] * ps
            return m.group(1) + grid_text(rows) + m.group(3)
        text = re.sub(r"<rooms>\n(.*?)\n</rooms>", rooms, text, flags=re.S)
        text = re.sub(r'(<tiles layer="[^"]*">)(.*?)(</tiles>)', tiles, text, flags=re.S)

    def layer(name, tiles_at):
        rows = [[str(index[tiles_at[(x, y)]]) if (x, y) in tiles_at else "0" for x in range(w2 + 1)]
                for y in range(h2 + 1)]
        return f'  <tiles layer="{name}">' + grid_text(rows) + "</tiles>"
    parts = text.split(" </floor>")
    for lvl in range(len(parts) - 1):
        ls = layers.get(lvl) or {}
        extra = [layer(STAIRS3_LAYERS[key], ls[key]) for key in ("floor", "wall", "frame", "door", "art", "over",
                                                                 "roof", "rail") if ls.get(key)]
        if extra:
            parts[lvl] = parts[lvl] + "\n".join(extra) + "\n"
    padded = " </floor>".join(parts)
    return _s3_outside(padded, layers)         # what stands west or north of the lot


S3_OUTSIDE = "knox_stairs3_outside"


def _s3_outside(text: str, layers: dict) -> str:
    """The .tbx text with what a stairs3 plan paints west or north of the lot (x or y < 0: a mirrored
    tower at the -a end of a walkway on its first row or column) noted in a comment before </building>,
    "level,layer,x,y,tile" a line: the lot is placed by its NW corner and cannot grow that way, so
    Build lays these as loose lots (structures.pack_loose) at the block's corner plus x, y; the text
    unchanged when there are none. A door frame goes on the Windows layer there: a loose lot's layers
    are written in name order (structures.render_tiles_tbx), and its doorway's wall must come first."""
    name = dict(STAIRS3_LAYERS, frame="Windows")
    rows = [f"{lvl},{name[key]},{x},{y},{t}" for lvl, ls in sorted(layers.items())
            for key in ("floor", "wall", "frame", "door", "art", "over", "roof", "rail")
            for (x, y), t in sorted((ls.get(key) or {}).items()) if min(x, y) < 0]
    if not rows:
        return text
    at = text.rfind("</building>")
    return text[:at] + f"<!-- {S3_OUTSIDE}\n" + "\n".join(rows) + "\n-->\n" + text[at:]


def stairs3_outside(text: str) -> list:
    """[(x, y, level, layer, tile)] of the squares _s3_outside noted (building squares, x or y < 0)."""
    import re
    m = re.search(r"<!-- " + S3_OUTSIDE + r"\n(.*?)\n-->", text, re.S)
    out = []
    for line in (m.group(1).splitlines() if m else ()):
        lvl, layer, x, y, tile = line.split(",")
        out.append((int(x), int(y), int(lvl), layer, tile))
    return out


def stairs3_squares(text: str) -> dict | None:
    """A finished .tbx's outside stair, read back from its STAIRS3_LAYERS (building squares): "squares"
    the ones it stands on (its flights, landings and tower: art, walls and roof on any storey, any
    stairs3 layer on the ground), "walkway" every square with a stairs3 floor above the ground, "feet"
    [(x, y)] the ground square before each bottom flight, "design"; with squares west or north of the
    lot (stairs3_outside, a mirrored tower's) those as the rest, and "outside" their tiles for Build's
    loose lots. None where it has no stairs3 layer."""
    from .buildtiles import parse_tbx, tile_name
    from .regional_uk import STAIRS3_DESIGNS, STAIRS3_MIRRORED, stairs3_keys, stairs3_tile
    keys = {tile_name(stairs3_tile(dn, s, *k)): (dn, s, *k) for dn in STAIRS3_DESIGNS + tuple(STAIRS3_MIRRORED)
            for s in (0, 1) for k in stairs3_keys(dn)}
    mine = set(STAIRS3_LAYERS.values())
    stand = {STAIRS3_LAYERS["art"], STAIRS3_LAYERS["wall"], STAIRS3_LAYERS["roof"]}
    out = {"squares": set(), "walkway": set(), "feet": [], "design": None}
    found = False
    for lvl, floor in enumerate(parse_tbx(text).floors):
        for layer, grid in floor.tile_layers:
            if layer not in mine:
                continue
            found = True
            for y, row in enumerate(grid):
                for x, tile in enumerate(row):
                    if not tile:
                        continue
                    if layer == STAIRS3_LAYERS["floor"] and lvl > 0:
                        out["walkway"].add((x, y))
                    if lvl == 0 or layer in stand:
                        out["squares"].add((x, y))
                    if lvl == 0 and layer == STAIRS3_LAYERS["art"] and tile in keys:
                        dn, side, _role, da, do = keys[tile]
                        fa, fo = _S3_FOOT[dn]
                        foot = (x - do + fo, y - da + fa) if side == 0 else (x - da + fa, y - do + fo)
                        out["design"] = dn
                        if foot not in out["feet"]:
                            out["feet"].append(foot)
    if not found:
        return None
    more = stairs3_outside(text)
    for x, y, lvl, layer, tile in more:
        if layer == STAIRS3_LAYERS["floor"] and lvl > 0:
            out["walkway"].add((x, y))
        if lvl == 0 or layer in stand:
            out["squares"].add((x, y))
        if lvl == 0 and layer == STAIRS3_LAYERS["art"] and tile_name(tile) in keys:
            dn, side, _role, da, do = keys[tile_name(tile)]
            fa, fo = _S3_FOOT[dn]
            foot = (x - do + fo, y - da + fa) if side == 0 else (x - da + fa, y - do + fo)
            out["design"] = dn
            if foot not in out["feet"]:
                out["feet"].append(foot)
    if more:
        out["outside"] = more
    return out


# Period details on a block of flats, keyed by its style's `flats` (regional_uk.flatart_kit, sheet
# fixtures_flatart_uk_01): the mansion block's bay towers on every storey of its street front
# and its corner turret, the 1930s moderne block's curved corner drum and corner windows, the
# 1950s block's tall stair window over its communal entrance. Laid with the house bays (on their
# layer, Curtains2, which the gutters, downpipes, trims, heads and cills keep off; the stair window
# with the wall things, user_tiles, under a gutter that runs on), only on the
# faces the camera sees (east and south), never on a road or pavement (`paved`), a party wall or
# a door's square; the windows behind them stay (to open), drawn invisible as a bay's are. The
# turret's spire and the drum's parapet go on the roof's floor (user_tiles). The squares are held
# from the balconies (_flatart_hold / _flatart_release, round _lay_flats_parts).
FLATART_TOWER_GAP = 4        # squares between two bay towers' windows, at least (one rhythm along the front)
FLATART_TOWERS_MAX = 4       # bay towers a front at most
FLATART_HOLD = ""            # a placeholder downpipe: _lay_flats_parts keeps off a square holding one
# a turret's or drum's squares (flatart.TURRET_SQUARES): the one diagonally out from the corner, and
# the wall squares west and north of it (the piece wider than its square, seen from each)
FLATART_SQUARES = {"corner": (0, 0), "west": (-1, 0), "north": (0, -1)}


def _lay_flatart(storeys, kit: dict, style: dict | None, door, user_tiles: dict, bays: dict) -> dict:
    """The flatart pieces into `bays` (and the roof floor's into user_tiles); returns the squares
    they hold, {level: {(x, y)}}."""
    held: dict = {}
    if not kit or not storeys or not any(kit.get(k) for k in ("bay_tower", "turret", "drum", "wrap", "stair_window")):
        return held
    top = len(storeys) - 1
    paved = {tuple(p) for p in (style or {}).get("paved_near") or ()}
    hidden = kit.get("bay_window")
    door_sq = tuple(door[:2]) if door else None

    def inside(lvl, x, y):
        g = storeys[lvl].grid
        return 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])

    def wall(lvl, x, y, d):
        """(x, y) is outside storey lvl's wall d (W or N), no party wall on it."""
        return (_outside_wall(storeys[lvl].grid, x, y, d)
                and (x, y, d) not in set(getattr(storeys[lvl], "party", ()) or ()))

    def free(lvl, sq):
        return sq not in bays.get(lvl, {}) and sq not in user_tiles.get(lvl, {}) and not (lvl == 0 and sq == door_sq)

    def put(lvl, sq, tile):
        bays.setdefault(lvl, {})[sq] = tile
        held.setdefault(lvl, set()).add(sq)

    def hide(lvl, opening, entry=None):
        """The window behind a piece drawn invisible (`entry`: drawn as that window, whose hole the
        piece's glass fills: a corner window's)."""
        st = storeys[lvl]
        if (entry or hidden) and opening in {tuple(w) for w in st.windows}:
            entries = dict(getattr(st, "window_entries", None) or {})
            entries[opening] = entry or hidden
            st.window_entries = entries

    def window(lvl, opening, add=False):
        """Whether storey lvl has a window in `opening`; `add`: put one there where a room is
        behind the wall (a wall-hung thing in its square goes)."""
        st = storeys[lvl]
        if opening in {tuple(w) for w in st.windows}:
            return True
        x, y, d = opening
        if not add or opening in {tuple(e) for e in st.doors} or not wall(lvl, x, y, d):
            return False
        ix, iy = (x - 1, y) if d == "W" else (x, y - 1)
        if not st.grid[iy][ix]:
            return False
        st.windows.append(opening)
        st.furniture = [f for f in st.furniture
                        if (f[1], f[2]) != (ix, iy) or C.FURNITURE_LAYERS.get(f[0], "Furniture") == "Furniture"]
        return True

    # the corner both faces the camera sees meet at: the square diagonally out from it
    corner = None
    for y in range(len(storeys[0].grid), 0, -1):
        for x in range(len(storeys[0].grid[0]), 0, -1):
            if all(inside(lvl, x - 1, y - 1) and not inside(lvl, x, y - 1) and not inside(lvl, x - 1, y)
                   and wall(lvl, x - 1, y, "N") and wall(lvl, x, y - 1, "W") for lvl in range(top + 1)):
                if corner is None or x + y > sum(corner):
                    corner = (x, y)
    beside = set()
    if corner:
        cx, cy = corner
        beside = {(cx - 1, cy), (cx, cy - 1)}
        near_door = door_sq in beside
        piece = kit.get("turret") or kit.get("drum")
        sqs = {(cx + dx, cy + dy): name for name, (dx, dy) in FLATART_SQUARES.items()}
        if piece and corner not in paved and not near_door \
                and all(free(lvl, sq) for lvl in range(top + 1) for sq in sqs) \
                and not any(sq in user_tiles.get(top + 1, {}) for sq in sqs):
            for lvl in range(top + 1):
                for sq, name in sqs.items():
                    put(lvl, sq, piece["shaft"][name])
            for sq, name in sqs.items():
                user_tiles.setdefault(top + 1, {})[sq] = piece["top"][name]
        elif kit.get("wrap") and not near_door:
            # Crittall glass round the corner (the moderne's, where it has no drum)
            for lvl in range(top + 1):
                if free(lvl, corner) and window(lvl, (cx - 1, cy, "N"), True) and window(lvl, (cx, cy - 1, "W"), True):
                    put(lvl, corner, kit["wrap"]["se"])
                    for sq, d in (((cx - 1, cy), "N"), ((cx, cy - 1), "W")):
                        held.setdefault(lvl, set()).add(sq)
                        hide(lvl, (*sq, d), kit.get("wrap_window"))
        if kit.get("wrap"):
            # ...and at the far ends of the two faces: the south face's west end, the east face's north end
            x0 = cx - 1
            while all(wall(lvl, x0 - 1, cy, "N") for lvl in range(top + 1)):
                x0 -= 1
            y0 = cy - 1
            while all(wall(lvl, cx, y0 - 1, "W") for lvl in range(top + 1)):
                y0 -= 1
            for sq, d, tile in (((x0, cy), "N", kit["wrap"]["s"]), ((cx, y0), "W", kit["wrap"]["e"])):
                if sq in beside:
                    continue
                for lvl in range(top + 1):
                    if free(lvl, sq) and window(lvl, (*sq, d), True):
                        put(lvl, sq, tile)
                        hide(lvl, (*sq, d), kit.get("wrap_window"))
    tower = kit.get("bay_tower")
    street = (style or {}).get("street_side")
    if tower and street in ("S", "E") and top >= 1:
        # bay towers in front of the street front's windows: a window on every storey (one over
        # another), the squares either side plain wall of the same front, all clear; from the
        # door outwards, FLATART_TOWER_GAP squares or more apart
        d = "N" if street == "S" else "W"
        step = (1, 0) if d == "N" else (0, 1)
        cands = []
        for x, y, wd in sorted({tuple(w) for w in storeys[0].windows}):
            if wd != d or _faces(storeys[0].grid, x, y, d) != street:
                continue
            sqs = [(x - step[0], y - step[1]), (x, y), (x + step[0], y + step[1])]
            if any(sq in paved or sq in beside or (door_sq and abs(sq[0] - door_sq[0]) + abs(sq[1] - door_sq[1]) <= 1)
                   for sq in sqs):
                continue
            if all(window(lvl, (x, y, d)) and all(wall(lvl, *sq, d) and free(lvl, sq)
                                                     and (*sq, d) not in {tuple(e) for e in storeys[lvl].doors}
                                                     for sq in sqs)
                   for lvl in range(top + 1)) \
                    and not any((*sq, d) in {tuple(w) for w in storeys[0].windows} for sq in (sqs[0], sqs[2])):
                cands.append((x, y))
        along = (lambda sq: sq[0]) if d == "N" else (lambda sq: sq[1])
        mid = along(door_sq) if door_sq else (along(cands[0]) if cands else 0)
        chosen: list = []
        for sq in sorted(cands, key=lambda s: (abs(along(s) - mid), along(s))):
            if len(chosen) < FLATART_TOWERS_MAX and all(abs(along(sq) - along(c)) >= FLATART_TOWER_GAP for c in chosen):
                chosen.append(sq)
        side = tower["W" if d == "W" else "N"]
        for x, y in chosen:
            sqs = [(x - step[0], y - step[1]), (x, y), (x + step[0], y + step[1])]
            for lvl in range(top + 1):
                for k, sq in enumerate(sqs):
                    put(lvl, sq, side["top" if lvl == top else "shaft"][k])
                hide(lvl, (x, y, d))
    stair = kit.get("stair_window")
    if stair and door and top >= 1:
        x, y, d = door
        sq = (x, y)
        if all(wall(lvl, x, y, d) and free(lvl, sq) and (x, y, d) not in {tuple(e) for e in storeys[lvl].doors}
               for lvl in range(1, top + 1)):
            # (a two-storey block: the whole window on its first floor) with the wall things (user_tiles),
            # not the bays: it stops under the eaves, so the gutter runs on over it (the review: as a
            # bay it parted the gutter, and the new run end's downpipe stopped at the entrance canopy)
            for lvl in range(1, top + 1):
                user_tiles.setdefault(lvl, {})[sq] = stair[d][3 if top == 1 else 0 if lvl == 1 else 2 if lvl == top else 1]
                held.setdefault(lvl, set()).add(sq)
                hide(lvl, (x, y, d))
    return held


def _flatart_hold(held: dict, drains: dict) -> None:
    """The squares _lay_flatart laid on, kept from the balconies: a placeholder in `drains` (which
    _lay_flats_parts keeps off), the downpipes there taken out (a pipe ran down a bay tower's front)."""
    squares = {sq for sqs in held.values() for sq in sqs}
    for lvl in list(drains):
        for sq in squares:
            drains[lvl].pop(sq, None)
    for lvl, sqs in held.items():
        for sq in sqs:
            drains.setdefault(lvl, {})[sq] = FLATART_HOLD


def _flatart_release(drains: dict) -> None:
    """The placeholders _flatart_hold set, out again (nothing is drawn there)."""
    for lvl in list(drains):
        for sq in [sq for sq, t in drains[lvl].items() if t == FLATART_HOLD]:
            del drains[lvl][sq]


_BARGE_SLOT = {**{f"CapRiseE{i}": i - 1 for i in (1, 2, 3)}, **{f"CapFallE{i}": 7 + i for i in (1, 2, 3)},
               **{f"CapFallS{i}": 6 - i for i in (1, 2, 3)}, **{f"CapRiseS{i}": 14 - i for i in (1, 2, 3)},
               "PeakOnePt5E": 14, "PeakPt5E": 15, "PeakTwoPt5E": 16, "PeakOnePt5S": 6, "PeakPt5S": 7,
               "PeakTwoPt5S": 17,         # (none over CapGapE3 / S3, a wide gable's flat top: it read as a rail)
               **{f"CapSlope30RiseE{i}": 17 + i for i in range(1, 7)},
               **{f"CapSlope30FallE{i}": 32 - i for i in range(1, 7)},
               **{f"CapSlope30RiseS{i}": 33 + i for i in range(1, 7)},
               **{f"CapSlope30FallS{i}": 48 - i for i in range(1, 7)},
               **{f"CapPeak30E{i}": 49 + i for i in range(1, 7)}, **{f"CapPeak30S{i}": 57 + i for i in range(1, 7)}}
_FINIAL_SLOT = {"PeakPt5E": 0, "PeakOnePt5E": 1, "PeakTwoPt5E": 2, "CapRiseE3": 3,
                **{f"CapPeak30E{i}": 3 + i for i in range(1, 7)},
                "PeakPt5S": 10, "PeakOnePt5S": 11, "PeakTwoPt5S": 12, "CapFallS3": 13,
                **{f"CapPeak30S{i}": 13 + i for i in range(1, 7)},
                "CapRiseE2": 22, "CapFallS2": 23}         # a depth-two gable's apex (four squares across)


class _EchoCaps(dict):
    def get(self, key, default=None):
        return key


def _lay_barges(storeys, pieces_by_floor: dict, kit: dict) -> dict:
    """Bargeboards (and a finial at the apex, where the kit has one) over the caps of every
    gable the camera sees - a PeakWE / Peak30WE's east end, a PeakNS / Peak30NS's south end -
    where that end is an outside wall (no party wall on it), on the cap's own square, a roof
    layer over it. Returns {level: {layer: {(x, y): tile}}} for render_tbx's `painted`."""
    from .buildroofs import roof_squares
    sheet, base, fin = kit["sheet"], kit["base"], kit.get("finial")
    out: dict = {}
    for f, ps in pieces_by_floor.items():
        f = int(f)
        under = storeys[f - 1] if 0 < f <= len(storeys) else None
        party = set(getattr(under, "party", ()) or ()) if under is not None else set()
        for kind, depth, cap, (rx, ry, rw, rh) in ps:
            if kind not in ("PeakWE", "Peak30WE", "PeakNS", "Peak30NS"):
                continue
            we = kind.endswith("WE")
            if not cap.get("cappedE" if we else "cappedS"):
                continue
            o = {"RoofType": kind, "Depth": depth, "x": rx, "y": ry, "width": rw, "height": rh,
                 "CapTiles": 1, "SlopeTiles": 2, **{"capped" + s: "true" if cap.get("capped" + s) else "false"
                                                    for s in "WNES"}}
            sq = roof_squares(lambda n: _EchoCaps() if n == 1 else {}, {}, o)
            end = {pos: names[0] for pos, names in sq.items() if names
                   and (pos[0] == rx + rw if we else pos[1] == ry + rh)}
            if not end or any((x, y, "W" if we else "N") in party for x, y in end):
                continue
            names = set(end.values())
            gap = any(n.startswith("CapGap") for n in names)
            two = not gap and ("CapRiseE2" in names or "CapFallS2" in names) and not (
                {"CapRiseE3", "CapFallS3", "PeakTwoPt5E", "PeakTwoPt5S", "PeakOnePt5E", "PeakOnePt5S"} & names)
            for (x, y), enum in end.items():
                slot = _BARGE_SLOT.get(enum)
                if slot is None:
                    continue
                out.setdefault(f, {}).setdefault(BARGE_LAYER, {})[(x, y)] = f"{sheet}_{base + slot:03d}"
                k = _FINIAL_SLOT.get(enum)
                if fin is None or k is None or (enum in ("CapRiseE3", "CapFallS3") and gap) or (
                        enum in ("CapRiseE2", "CapFallS2") and not two):
                    continue
                out.setdefault(f, {}).setdefault(FINIAL_LAYER, {})[(x, y)] = f"{sheet}_{fin + k:03d}"
                if enum in ("CapRiseE3", "CapFallS3"):      # the depth-three apex: its top a level up
                    out.setdefault(f + 1, {}).setdefault(FINIAL_LAYER, {})[(x, y)] = \
                        f"{sheet}_{fin + (20 if we else 21):03d}"
    return out


# SR5 roof overhang (2026-11-17; user: "a small roof overhang as in the pictures" on the timber-frame
# and thatched styles): the game's roofs stop on the wall line, so the roof's covering is carried a
# little past it by sprites (asset_creator/housing_kit/overhangs.py, sheet trims_overhang_uk_01):
# along every eave the camera sees, on the top storey on the gutters' squares (_lay_gutters' runs:
# the eave's wall, no bay, nothing standing up past it) - a run piece, carried on past a gable at a
# stop end, mitred where a south and an east run meet round a hip, the valley at an inner corner,
# nothing at a party wall or a taller wall; and over the caps of every gable the camera sees (as
# _lay_barges: no party wall). On roof layers, laid after the square's wall, window and downpipe.
# A roof a square bigger than the house was the other way: its eave would stand a whole square
# (a metre) past the wall and a third of a storey over it, open underneath, its gables' caps a
# square off the gable walls (README of the SR5 patch).
OVERHANG_EAVES_LAYER = "RoofTop"  # the eaves pieces, on the top storey (after its walls and windows)
OVERHANG_VERGE_LAYER = "Roof"     # the verges, on the roof floor (bargeboards: Roof2, finials: RoofTop)
OH_RUN = {"S": 0, "E": 1}
OH_START = {"S": 2, "E": 3}
OH_CORNER, OH_INNER = 4, 7
OH_END = {"S": 5, "E": 6}


def _lay_overhangs(storeys, width: int, height: int, pieces_by_floor: dict, kit: dict, bays) -> dict:
    """The eaves and verge overhang pieces of `kit` ({"sheet", "base", "eaves45", "eaves30",
    "verge"}: regional_uk.overhang_kit). Returns {level: {layer: {(x, y): tile}}}."""
    blank = {"main": ["-"] * 8, "dormer": ["-"] * 8}
    runs = _lay_gutters(storeys, width, height, pieces_by_floor, blank, {}, bays, None)
    # each eave's pitch: a 30-degree piece's eaves take the 30-degree slab
    thirty = set()
    for f, ps in pieces_by_floor.items():
        for kind, _depth, _cap, (rx, ry, rw, rh) in ps:
            if not kind.startswith("Peak30"):
                continue
            sides = EAVES_OF.get(kind, "")
            hh = min(rh, PEAK30_SPAN) if kind == "Peak30WE" else rh
            ww = min(rw, PEAK30_SPAN) if kind == "Peak30NS" else rw
            if "S" in sides:
                thirty.update((int(f) - 1, "S", x, ry + hh) for x in range(rx, rx + rw))
            if "E" in sides:
                thirty.update((int(f) - 1, "E", rx + ww, y) for y in range(ry, ry + rh))
    sheet = kit["sheet"]
    out: dict = {}
    far = _lay_far_verges(storeys, pieces_by_floor, kit, out)
    for level, d, squares, (start, end) in runs:
        first = (level, d) + squares[0]
        base = kit["eaves30" if first in thirty else "eaves45"]
        layer = out.setdefault(level, {}).setdefault(OVERHANG_EAVES_LAYER, {})
        for x, y in squares:
            layer[(x, y)] = f"{sheet}_{base + OH_RUN[d]:03d}"
        (xa, ya), face = squares[0], "W" if d == "S" else "N"
        if start == "stop" and (level + 1, face, (xa, ya - 1) if d == "S" else (xa - 1, ya)) in far:
            # past a far gable whose verge is carried out: the slab carried on, the eave's corner
            # on the roof floor over its end (none at a hip's corner: its far eaves stay on the wall)
            layer[squares[0]] = f"{sheet}_{base + OH_START[d]:03d}"
            _lay_far(out, kit, level + 1, squares[0], ("corner", 0, "", 30 if first in thirty else 45), face)
        elif start == "inner":
            layer[squares[0]] = f"{sheet}_{base + OH_INNER:03d}"
        xb, yb = squares[-1]
        beyond = (xb + 1, yb) if d == "S" else (xb, yb + 1)
        if end == "corner":
            layer[beyond] = f"{sheet}_{base + OH_CORNER:03d}"
        elif end == "stop" and layer.get(beyond) != f"{sheet}_{base + OH_CORNER:03d}":
            layer[beyond] = f"{sheet}_{base + OH_END[d]:03d}"
    # the verges: over the caps of the gables the camera sees, as the bargeboards (_lay_barges), a
    # wide gable's flat top too (its band's verge)
    from .buildroofs import roof_squares
    for f, ps in pieces_by_floor.items():
        f = int(f)
        under = storeys[f - 1] if 0 < f <= len(storeys) else None
        party = set(getattr(under, "party", ()) or ()) if under is not None else set()
        for kind, depth, cap, (rx, ry, rw, rh) in ps:
            if kind not in ("PeakWE", "Peak30WE", "PeakNS", "Peak30NS"):
                continue
            we = kind.endswith("WE")
            if not cap.get("cappedE" if we else "cappedS"):
                continue
            o = {"RoofType": kind, "Depth": depth, "x": rx, "y": ry, "width": rw, "height": rh,
                 "CapTiles": 1, "SlopeTiles": 2, **{"capped" + s: "true" if cap.get("capped" + s) else "false"
                                                    for s in "WNES"}}
            sq = roof_squares(lambda n: _EchoCaps() if n == 1 else {}, {}, o)
            end = {pos: names[0] for pos, names in sq.items() if names
                   and (pos[0] == rx + rw if we else pos[1] == ry + rh)}
            if not end or any((x, y, "W" if we else "N") in party for x, y in end):
                continue
            for at, enum in end.items():
                slot = {**_BARGE_SLOT, "CapGapE3": 64, "CapGapS3": 65}.get(enum)
                if slot is not None:
                    out.setdefault(f, {}).setdefault(OVERHANG_VERGE_LAYER, {})[at] = f"{sheet}_{kit['verge'] + slot:03d}"
    return out


_FAR_PEAK = {"Pt5": 1, "OnePt5": 2, "TwoPt5": 3}


def _lay_far(out: dict, kit: dict, f: int, at, key, face: str) -> bool:
    """One far verge piece (regional_uk.OVERHANG_FAR_KINDS `key`) on square `at` of floor f, and its
    part a level up where it has one."""
    k = (kit.get("far_kinds") or {}).get(key)
    if k is None:
        return False
    n = kit["far"] + 4 * k + (2 if face == "N" else 0)
    out.setdefault(f, {}).setdefault(OVERHANG_VERGE_LAYER, {})[at] = f"{kit['sheet']}_{n:03d}"
    if k in kit.get("far_high", ()):
        out.setdefault(f + 1, {}).setdefault(OVERHANG_VERGE_LAYER, {})[at] = f"{kit['sheet']}_{n + 1:03d}"
    return True


def _lay_far_verges(storeys, pieces_by_floor: dict, kit: dict, out: dict) -> set:
    """The far gables' verges (SR5): over the caps of a PeakWE / Peak30WE's west end and a PeakNS /
    Peak30NS's north end, where no party wall stands, on each row of the half the camera sees (the
    south half of a west gable, the east half of a north one): the row's strip and a tail over the
    row beyond it (overhangs.FAR_KINDS). Returns {(floor, face, (x, y))} of the squares laid."""
    import re as _re
    from .buildroofs import roof_squares
    laid = set()
    for f, ps in pieces_by_floor.items():
        f = int(f)
        under = storeys[f - 1] if 0 < f <= len(storeys) else None
        party = set(getattr(under, "party", ()) or ()) if under is not None else set()
        for kind, depth, cap, (rx, ry, rw, rh) in ps:
            if kind not in ("PeakWE", "Peak30WE", "PeakNS", "Peak30NS"):
                continue
            we = kind.endswith("WE")
            if not cap.get("cappedW" if we else "cappedN"):
                continue
            o = {"RoofType": kind, "Depth": depth, "x": rx, "y": ry, "width": rw, "height": rh,
                 "CapTiles": 1, "SlopeTiles": 2, **{"capped" + s: "true" if cap.get("capped" + s) else "false"
                                                    for s in "WNES"}}
            sq = roof_squares(lambda n: _EchoCaps() if n == 1 else {}, {}, o)
            end = {pos: names[0] for pos, names in sq.items() if names
                   and (pos[0] == rx if we else pos[1] == ry)}
            if not end or any((x, y, "W" if we else "N") in party for x, y in end):
                continue
            face, near, gap = ("W", "Rise", "E") if we else ("N", "Fall", "S")
            for (x, y), enum in end.items():
                up = end.get((x, y - 1) if we else (x - 1, y), "")
                key = None
                if (m := _re.match(rf"^Cap{near}{gap}(\d)$", enum)):
                    i = int(m.group(1))
                    tail = ("t" if up == f"Cap{near}{gap}{i + 1}" or up.startswith("Peak") else
                            "f" if up == f"CapGap{gap}3" else "n")
                    key = ("rise", i, tail, 45)
                elif (m := _re.match(rf"^Peak(Pt5|OnePt5|TwoPt5){gap}$", enum)):
                    key = ("peak", _FAR_PEAK[m.group(1)], "", 45)
                elif enum == f"CapGap{gap}3":
                    key = ("gap", 3, "f" if up == enum else "n", 45)
                elif (m := _re.match(rf"^CapSlope30{near}{gap}(\d)$", enum)):
                    key = ("rise", int(m.group(1)), "t", 30)
                elif (m := _re.match(rf"^CapPeak30{gap}(\d)$", enum)):
                    key = ("peak", int(m.group(1)), "", 30)
                if key and _lay_far(out, kit, f, (x, y), key, face):
                    laid.add((f, face, (x, y)))
    return laid


# KnoxMap UK external details batch ED2 (2026-11-16): crested ridges and finials, eaves courses
# and gable panels (regional_uk.ed2_crest_kit / ed2_eaves_kit / ed2_gable_caps;
# asset_creator/housing_kit/roof_details.py).
ED2_CREST_LAYER = "Roof2"         # the ridge pieces (a roof layer: over the slopes, as the bargeboards)
ED2_FINIAL_LAYER = "RoofTop"      # a finial at a ridge's end
ED2_EAVES_LAYER = "WallOverlay"   # the eaves course, on the top storey (a layer no other house piece uses)
_ED2_DEPTHS = {"Point5": (0, True), "One": (1, False), "OnePoint5": (1, True), "Two": (2, False),
               "TwoPoint5": (2, True), "Three": (3, False)}
_ED2_H = {"One": 0, "Two": 1, "Three": 2, "Point5": 3, "OnePoint5": 4, "TwoPoint5": 5}
_ED2_NH = 11                      # crest heights (roof_details.CREST_HEIGHTS)
_ED2_NARROW = {1: "Point5", 2: "One", 3: "OnePoint5", 4: "Two", 5: "TwoPoint5"}


def _ed2_gable_entry(entries: list, style, cap_idx: int):
    """A gable panel (regional_uk.ed2_gable_caps: tile-hanging or timbering on the gable apex, apart
    from the upper floor): a second cap entry, for the pitched pieces whose gables face the street
    (a PeakNS's south end for a south street; any where the street is not known). Returns
    (entry index, those roof types) or None."""
    caps = (style or {}).get("gable_caps")
    if not caps or style.get("landmark") or not 0 < cap_idx <= len(entries):
        return None
    entries.append({"category": "roof_caps", "tiles": dict(entries[cap_idx - 1]["tiles"], **caps)})
    ns, we = ("PeakNS", "Peak30NS"), ("PeakWE", "Peak30WE")
    return len(entries), {"N": ns, "S": ns, "E": we, "W": we}.get(style.get("street_side"), ns + we)


def _ed2_cap(roof_type: str, cap_idx: int, gable) -> int:
    return gable[0] if gable and roof_type in gable[1] else cap_idx


def _ed2_ridge(kind, depth, rect):
    """(along_y, the ridge's row or column, its height index, first square, last square) of a
    pitched piece with a true ridge the camera sees, or None (a hip, a band, a lean-to)."""
    rx, ry, rw, rh = rect
    if kind in ("PeakWE", "PeakNS"):
        across = rh if kind == "PeakWE" else rw
        if depth == "Three" and across < 6:
            depth = _ED2_NARROW.get(across, depth)
        if depth not in _ED2_DEPTHS:
            return None
        k, pt5 = _ED2_DEPTHS[depth]
        if across != 2 * k + pt5:
            return None
        h = _ED2_H[depth]
        if kind == "PeakWE":
            return False, ry + rh - k - pt5, h, rx, rx + rw - 1
        return True, rx + rw - k - pt5, h, ry, ry + rh - 1
    if kind in ("Peak30WE", "Peak30NS"):
        across = min(rh if kind == "Peak30WE" else rw, 11)
        k = (across - 1) // 2
        if across % 2 == 0 or not 1 <= k <= 5:
            return None
        if kind == "Peak30WE":
            return False, ry + k, 5 + k, rx, rx + rw - 1
        return True, rx + k, 5 + k, ry, ry + rh - 1
    return None


def _ed2_stack_squares(storeys, roof_plan, style) -> set:
    """The squares Build's chimney pass will put a stack on (regional_uk.chimney_tiles on this
    house's plan, a party wall where the top storey has one): the crest makes way for them."""
    from . import regional_uk
    if not (roof_plan or {}).get("pieces") or (style or {}).get("no_chimney"):
        return set()
    top = storeys[-1] if storeys else None
    party = set(getattr(top, "party", ()) or ()) if top is not None else set()

    def other(x, y):
        return bool({(x, y, "W"), (x + 1, y, "W"), (x, y, "N"), (x, y + 1, "N")} & party)
    rows = regional_uk.chimney_tiles(roof_plan, 0, 0, stacks=(style or {}).get("stacks"), party=other)
    return {(r[0], r[1]) for r in rows if r[3] == "Furniture"}


def _ed2_lay_crest(storeys, pieces_by_floor: dict, kit: dict, barge, stacks=()) -> dict:
    """Crested ridge tiles on every square of a ridge the camera sees (_ed2_ridge), stopping where
    another roof covers the square (a wing's ridge running into the main roof) or a chimney stack
    stands on it (`stacks`), on across a party wall (a terrace's run on); a terracotta finial at an
    end that is an outside gable (capped, no party wall, nothing built beyond it: a wing's ridge
    meeting the main block's wall has none) - not at the east or south end where the bargeboards
    have their own finial. A
    depth-three ridge's pieces stand partly a level up. Returns {level: {layer: {(x, y): tile}}}."""
    sheet, base, up, up_h = kit["sheet"], kit["base"], kit["up"], kit.get("up_h", (2,))
    barge_fin = bool((barge or {}).get("finial"))
    rects = {int(f): [(i, p[3]) for i, p in enumerate(ps) if p[0] != "FlatTop" and not p[0].startswith("Dormer")]
             for f, ps in pieces_by_floor.items()}
    out: dict = {}

    def put(level, layer, at, slot, h):
        out.setdefault(level, {}).setdefault(layer, {}).setdefault(at, f"{sheet}_{base + slot:03d}")
        if h in up_h:
            out.setdefault(level + 1, {}).setdefault(layer, {}).setdefault(at, f"{sheet}_{base + up + slot:03d}")

    for f, ps in pieces_by_floor.items():
        f = int(f)
        under = storeys[f - 1] if 0 < f <= len(storeys) else None
        party = set(getattr(under, "party", ()) or ()) if under is not None else set()
        for i, (kind, depth, cap, rect) in enumerate(ps):
            ridge = _ed2_ridge(kind, depth, rect)
            if ridge is None:
                continue
            along_y, line, h, a0, a1 = ridge
            squares = [(line, a) if along_y else (a, line) for a in range(a0, a1 + 1)]
            covered = {sq for sq in squares for g, rs in rects.items() if g >= f for j, (rx, ry, rw, rh) in rs
                       if not (g == f and j == i) and rx <= sq[0] < rx + rw and ry <= sq[1] < ry + rh}
            # (KnoxMap UK fixes 2026-11-16) a stack a square off the ridge line stands astride it
            # (a depth-three ridge's stack on the row before it): the crest stops there too, and a
            # one-square stub left between a stack and the ridge's end has neither crest nor finial
            astride = {(line, a) if along_y else (a, line) for a in range(a0, a1 + 1)
                       for dl in (-1, 0, 1) if ((line + dl, a) if along_y else (a, line + dl)) in set(stacks)}
            covered |= astride
            if len(squares) > 2:
                covered |= {squares[0]} if squares[1] in astride else set()
                covered |= {squares[-1]} if squares[-2] in astride else set()

            def built(x, y, f=f, i=i):
                """Something stands beyond a ridge's end: a storey on the roof's level, another roof."""
                g = storeys[f].grid if f < len(storeys) else None
                if g and 0 <= y < len(g) and 0 <= x < len(g[0]) and g[y][x]:
                    return True
                return any(not (h == f and j == i) and rx <= x < rx + rw and ry <= y < ry + rh
                           for h, rs in rects.items() if h >= f for j, (rx, ry, rw, rh) in rs)
            for sq in squares:
                if sq not in covered:
                    put(f, ED2_CREST_LAYER, sq, (_ED2_NH if along_y else 0) + h, h)
            # the ends: (square, capped side, the gable wall's edge, finial slot block)
            ends = ([(squares[0], "cappedN", (line, a0, "N"), 4, (line, a0 - 1)),
                     (squares[-1], "cappedS", (line, a1 + 1, "N"), 5, (line, a1 + 1))]
                    if along_y else
                    [(squares[0], "cappedW", (a0, line, "W"), 2, (a0 - 1, line)),
                     (squares[-1], "cappedE", (a1 + 1, line, "W"), 3, (a1 + 1, line))])
            for sq, side, wall, block, beyond in ends:
                if (sq in covered or not cap.get(side) or wall in party or built(*beyond)
                        or (barge_fin and side in ("cappedE", "cappedS"))):
                    continue
                put(f, ED2_FINIAL_LAYER, sq, block * _ED2_NH + h, h)
    return out


def _ed2_lay_eaves(storeys, width: int, height: int, pieces_by_floor: dict, kit: dict, bays, shape_of) -> dict:
    """An eaves course along every eave the camera sees, on the gutters' squares (_lay_gutters'
    runs: the top storey's wall under the eave, no bay, nothing standing up past the eave): a run
    piece on each square, an end piece where the run stops at a gable (none at a party wall: the
    next house's runs on), and where a tall window rises into it (shape 9, the wide 14) the course
    stops either side of its opening. Returns {level: {(x, y): tile}}."""
    blank = {"main": ["-"] * 8, "dormer": ["-"] * 8}
    runs = _lay_gutters(storeys, width, height, pieces_by_floor, blank, {}, bays, None)
    out: dict = {}
    for level, d, squares, (_start, end) in runs:
        side = "W" if d == "E" else "N"
        tall = {(x, y) for x, y, wd in storeys[level].windows if wd == side and shape_of(level, (x, y, wd)) in (9, 14)}
        pieces = kit[side]
        for k, (x, y) in enumerate(squares):
            last = k == len(squares) - 1 and end != "party"
            out.setdefault(level, {})[(x, y)] = pieces[(2 if (x, y) in tall else 0) + (1 if last else 0)]
    return out


def _ed2_details(painted: dict, storeys, width: int, height: int, style, pieces_by_floor, bays, shape_of,
                 roof_plan=None) -> dict:
    """render_tbx's painted layers with batch ED2's crested ridges, finials and eaves courses
    (a copy where anything is added)."""
    style = style or {}
    if not storeys or not pieces_by_floor or style.get("landmark"):
        return painted
    laid: dict = {}
    if style.get("ridge_crest"):
        laid = _ed2_lay_crest(storeys, pieces_by_floor, style["ridge_crest"], style.get("bargeboards"),
                              _ed2_stack_squares(storeys, roof_plan, style))
    if style.get("eaves_course"):
        for lvl, tiles in _ed2_lay_eaves(storeys, width, height, pieces_by_floor, style["eaves_course"], bays,
                                         shape_of).items():
            laid.setdefault(lvl, {}).setdefault(ED2_EAVES_LAYER, {}).update(tiles)
    if not laid:
        return painted
    painted = {lvl: {n: dict(t) for n, t in layers.items()} for lvl, layers in painted.items()}
    for lvl, layers in laid.items():
        for lname, tiles in layers.items():
            into = painted.setdefault(lvl, {}).setdefault(lname, {})
            for at, tile in tiles.items():
                into.setdefault(at, tile)
    return painted


BAYS_MAX = 3          # squares of bay a house at most (a wide bay is two)


def _bay_clear(tile) -> bool:
    """(SR3) A door surround that stands out from the wall (the 1930s brick porch): a bay keeps a
    square of wall from it, or the porch's side cut into the bay."""
    from . import regional_uk as R
    return bool(tile) and tile in R.BAY_CLEAR_TILES


def _lay_bays(storeys, bay: dict, street, door_at, user_tiles: dict, bays: dict, bay_clear=False) -> None:
    """Bays (regional_uk.bay_tiles: {part: (west, north)}) into `bays` on the squares
    outside the street front's ground-floor windows - where the window's own
    square is outside the house, its wall's outside facing east or south, the
    faces the camera sees - at most BAYS_MAX, no two side by side, none on the
    front door's square or one already holding a piece. A two-storey bay
    where the window above is also a window, else a one-storey one. The
    first bay is two squares wide (user, 2026-10-19) where the square next
    to its window along the wall is free outside wall too. The windows
    behind the bays stay, drawn with the bay's invisible window (`window`)."""
    grid0 = storeys[0].grid

    def inside(x, y):
        return 0 <= y < len(grid0) and 0 <= x < len(grid0[0]) and grid0[y][x]

    def free(x, y, d, two_storey):
        """A square a bay can stand on: outside, the house behind its wall."""
        behind = (x - 1, y) if d == "W" else (x, y - 1)
        return (not inside(x, y) and inside(*behind) and (x, y) not in user_tiles.get(0, {})
                and (x, y) not in bays.get(0, {}) and not (door_at and (x, y) == door_at[:2])
                and not (two_storey and (x, y) in user_tiles.get(1, {})))
    above = {tuple(w) for w in storeys[1].windows} if len(storeys) > 1 else set()
    taken: list[tuple[int, int, str]] = []
    # (SR3 2026-11-17; the user: "please don't use the half bay window - the bay bricks don't match")
    # a bay only in front of a pair of windows - glass behind both its squares, never a blank
    # square or a party line - a square clear of a door whose porch stands out (bay_clear); at
    # most two, the second the mirror of the first about the front door (a semi or a terrace
    # house one bay, a double-fronted house one each side of its door)
    wins = {tuple(w) for w in storeys[0].windows}
    clear = set()
    if door_at and bay_clear:
        dx, dy = (0, 1) if door_at[2] == "W" else (1, 0)
        clear = {(door_at[0] - dx, door_at[1] - dy), (door_at[0] + dx, door_at[1] + dy)}
    pairs = []
    for x, y, d in sorted(wins):
        step = (0, 1) if d == "W" else (1, 0)
        nxt = (x + step[0], y + step[1], d)
        if nxt not in wins or (pairs and pairs[-1][1] == (x, y, d)):
            continue
        if street and (_faces(grid0, x, y, d) != street or _faces(grid0, *nxt) != street):
            continue
        if any(not free(sx, sy, d, False) or (sx, sy) in clear for sx, sy, _d in ((x, y, d), nxt)):
            continue
        pairs.append(((x, y, d), nxt))

    def along(e):
        return e[1] if e[2] == "W" else e[0]

    def line(e):
        return (e[2], e[0] if e[2] == "W" else e[1])
    if door_at:
        pairs.sort(key=lambda p: (line(p[0]) != line(door_at), abs(along(p[0]) + 0.5 - along(door_at)), p))
    chosen = pairs[:1]
    if door_at and chosen:
        c0 = along(chosen[0][0]) + 0.5 - along(door_at)
        chosen += [p for p in pairs[1:] if line(p[0]) == line(chosen[0][0])
                   and abs(along(p[0]) + 0.5 - along(door_at) + c0) < 0.01][:1]
    for first, second in chosen:
        d = first[2]
        side = 0 if d == "W" else 1
        pair = (first[:2], second[:2])
        two = ("wide_upper" in bay and first in above and second in above
               and all(free(*sq, d, True) for sq in pair))
        if not two and "wide_single" not in bay:
            continue
        for k, sq in enumerate(pair):
            if two:
                bays.setdefault(0, {})[sq] = bay["wide_lower"][side][k]
                bays.setdefault(1, {})[sq] = bay["wide_upper"][side][k]
            else:
                bays.setdefault(0, {})[sq] = bay["wide_single"][side][k]
            taken.append((sq[0], sq[1], d))
    hidden = bay.get("window")
    for level, st in enumerate(storeys[:2]):
        for w in st.windows:
            if tuple(w) in taken and w[:2] in bays.get(level, {}) and hidden:
                entries = dict(getattr(st, "window_entries", None) or {})
                entries[tuple(w)] = hidden
                st.window_entries = entries


def _verge_edges(storeys, pieces_by_floor: dict) -> set:
    """KnoxMap UK (fixes 2026-11-16): {(level, side, x, y)} of the outside walls the camera sees
    (side "S" a north edge, "E" a west one, as _lay_gutters) under a pitched roof that is not
    one of its eaves: a gable or a hip's verge, where an eaves cornice has no business."""
    covered: dict = {}
    eaves = set()
    for f, ps in (pieces_by_floor or {}).items():
        level = int(f) - 1
        for kind, _depth, _cap, (rx, ry, rw, rh) in ps:
            if kind == "FlatTop" or kind.startswith("Dormer"):
                continue
            covered.setdefault(level, set()).update((x, y) for y in range(ry, ry + rh) for x in range(rx, rx + rw))
            sides = EAVES_OF.get(kind, "")
            hh = min(rh, PEAK30_SPAN) if kind == "Peak30WE" else rh
            ww = min(rw, PEAK30_SPAN) if kind == "Peak30NS" else rw
            if "S" in sides:
                eaves.update((level, "S", x, ry + hh) for x in range(rx, rx + rw))
            if "E" in sides:
                eaves.update((level, "E", rx + ww, y) for y in range(ry, ry + rh))
    out = set()
    for level, sq in covered.items():
        if not 0 <= level < len(storeys):
            continue
        for x, y in sq:
            for d, edge in (("S", (x, y + 1)), ("E", (x + 1, y))):
                e = (level, d) + edge
                if e not in eaves:
                    out.add(e)
    return out


def _lay_trims(storeys, width: int, height: int, trims: dict, user_tiles: dict, bays: dict | None = None,
               roofed: dict | None = None, verges: set | None = None, bands: dict | None = None) -> None:
    """KnoxMap UK: the plinth on the ground floor, the band at the first
    floor's foot, the cornice on each square's top storey and a parapet on
    the roof's floor beside it, along the outside walls the camera sees; a
    square already holding a doorway, a sign or a bay keeps it, and a party
    wall (the next house's side: QA, 2026-10-19) has none. A band under a
    cornice on the same square (a two-storey house's eaves front) goes into
    `bands` (SR7, 2026-11-17: the cornice took the square, so the band showed
    only up the gables), its own layer (BAND_LAYER)."""
    def inside(level, x, y):
        g = storeys[level].grid if 0 <= level < len(storeys) else None
        return bool(g) and 0 <= y < len(g) and 0 <= x < len(g[0]) and bool(g[y][x])
    # (KnoxMap UK housing styles: no plinth across a doorway; a plinth with
    # corner pieces puts its post at each outside corner the camera sees, the
    # square diagonally off the building's south-east corner.)
    doors = {(x, y, d) for x, y, d in storeys[0].doors} if storeys else set()
    party0 = set(getattr(storeys[0], "party", ())) if storeys else set()
    plinth = trims.get("plinth")
    if plinth and len(plinth) > 3 and storeys:
        for x in range(width + 1):
            for y in range(height + 1):
                if (inside(0, x - 1, y - 1) and not inside(0, x - 1, y) and not inside(0, x, y - 1)
                        and not inside(0, x, y) and (x, y) not in user_tiles.get(0, {})
                        and (x, y) not in (bays or {}).get(0, {})
                        and (x, y - 1, "W") not in party0 and (x - 1, y, "N") not in party0):
                    user_tiles.setdefault(0, {})[(x, y)] = plinth[3]
    for level in range(len(storeys)):
        wanted = [k for k, ok in (("plinth", level == 0), ("band", level == 1 or (level > 1 and bool(
            trims.get("band_every"))))) if ok and k in trims]
        for x in range(width + 1):
            for y in range(height + 1):
                if (x, y) in user_tiles.get(level, {}) or (x, y) in (bays or {}).get(level, {}):
                    continue
                # a west wall seen from the east, else a north one seen from the south
                for side, inner in ((0, (x - 1, y)), (1, (x, y - 1))):
                    if not inside(level, *inner) or inside(level, x, y):
                        continue
                    if (x, y, "WN"[side]) in getattr(storeys[level], "party", ()):
                        continue
                    kinds = [k for k in wanted if not (k == "plinth" and (x, y, "WN"[side]) in doors)]
                    in_roof = (x, y) in (roofed or {}).get(level, ())
                    if ("cornice" in trims and not inside(level + 1, *inner) and not in_roof
                            and (level, "ES"[side], x, y) not in (verges or ())):
                        kinds.append("cornice")
                    if kinds:
                        # one sprite a square: the cornice over the band over the plinth
                        pick = "cornice" if "cornice" in kinds else kinds[-1]
                        piece = side
                        # (KnoxMap UK housing plinths: a square walled west and north,
                        # an inside corner, takes the piece with both.)
                        if (pick == "plinth" and side == 0 and len(trims[pick]) > 2 and inside(level, x, y - 1)
                                and (x, y, "N") not in doors):
                            piece = 2
                        user_tiles.setdefault(level, {})[(x, y)] = trims[pick][piece]
                        if pick == "cornice" and "band" in kinds and bands is not None:
                            bands.setdefault(level, {})[(x, y)] = trims["band"][piece]
                    if "parapet" in trims and not inside(level + 1, *inner) and not in_roof:
                        user_tiles.setdefault(level + 1, {}).setdefault((x, y), trims["parapet"][side])
                    break


# ---- KnoxMap UK wall details (2026-11-16): window heads and cills, climbers ----
# Painted layers of their own (buildtiles lays painted layers in file order, under the
# windows): heads and cills before the trims' WallFurniture, a climber after it.
DRESS_LAYERS = ("WallOverlay2", "WallOverlay3")
BAND_LAYER = "WallTrimBand"       # SR7: a string course under a cornice on its square (_lay_trims)
CLIMBER_LAYER = "WallFurniture3"


def _wall_details(storeys, building, name, style, entries, window_idx, wide_at, glazed, roof_plan,
                  planned, up, front_door_at, user_tiles, bays, drains, shop,
                  gutters=None) -> tuple[dict, dict, dict]:
    """({level: {(x, y): head}}, cills, climbers) for a house whose style has them
    (regional_uk `window_dress`, `climbers`); empty for a landmark, a superstore or a barn."""
    heads: dict = {}
    cills: dict = {}
    climbers: dict = {}
    style = style or {}
    if not storeys or style.get("landmark") or style.get("superstore") or style.get("blank"):
        return heads, cills, climbers
    dress = style.get("window_dress")
    if dress:
        from . import regional_uk
        from .buildtiles import _window_variant
        main = ((entries[window_idx - 1] if 0 < window_idx <= len(entries) else {}).get("tiles") or {})
        wide = (regional_uk.wide_window_entry(style.get("wide_windows")) or {}).get("tiles") or {}
        dormer = {(wx, wy, "N" if wd == "W" else "W") for d in ((roof_plan or {}).get("dormers") or ())
                  for wx, wy, wd in d.get("front") or ()} if planned is not None else set()

        def shape_of(level, edge):
            tiles = wide if (level, edge) in wide_at else main
            return _window_variant(tiles.get("West" if edge[2] == "W" else "North", "") or "")
        _lay_window_dress(storeys, dress, shape_of, glazed, dormer, bool(up), style.get("blank_upper"),
                          user_tiles, bays, heads, cills, gutters)
    kit = style.get("climbers")
    if kit and not shop and not storeys[0].shop_front:
        _lay_climbers(storeys, kit, name, style.get("street_side"), front_door_at, user_tiles, bays, drains,
                      climbers)
    return heads, cills, climbers


def _seen_edges(storeys, level: int) -> dict:
    """{(x, y, d): (inner, outer)}: the outside walls of a storey the camera sees (a west wall
    with the house to its west, a north one with the house to its north), not party walls."""
    st = storeys[level]
    grid = st.grid
    h, w = len(grid), len(grid[0]) if grid else 0
    room = lambda x, y: 0 <= y < h and 0 <= x < w and bool(grid[y][x])
    party = set(getattr(st, "party", ()) or ())
    out = {}
    for y in range(h + 1):
        for x in range(w + 1):
            for d, inner in (("W", (x - 1, y)), ("N", (x, y - 1))):
                if room(*inner) and not room(x, y) and (x, y, d) not in party:
                    out[(x, y, d)] = (inner, (x, y))
    return out


def _lay_window_dress(storeys, dress: dict, shape_of, glazed: set, dormer: set, upper_wall: bool, blank_upper,
                      user_tiles: dict, bays: dict, heads: dict, cills: dict, gutters: dict | None = None) -> None:
    """A head over and a cill under every window the camera sees (regional_uk.window_dress_tiles,
    by the window's shape), so a front's windows share their top and bottom lines; over a
    house's upper wall (render, tile-hanging: `up`) its upper heads (none by default). Not on a
    shop window, a dormer, a bay's square or a square holding a fascia or sign."""
    for level, st in enumerate(storeys):
        if level >= 1 and blank_upper:
            continue
        seen = _seen_edges(storeys, level)
        kits = (dress.get("heads_upper") if level >= 1 and upper_wall else dress.get("heads"), dress.get("cills"))
        for x, y, d in st.windows:
            e = (x, y, d)
            if (e not in seen or (level == 0 and e in glazed) or e in dormer or e in set(st.shop_front or ())
                    or (x, y) in bays.get(level, {}) or (x, y) in user_tiles.get(level, {})):
                continue
            shape = shape_of(level, e)
            for kit, into in zip(kits, (heads, cills)):
                if kit and shape in kit:
                    into.setdefault(level, {})[(x, y)] = kit[shape][0 if d == "W" else 1]
            # a tall window up under a gutter (the top storey's, at the eave): the gutter hides
            # the full head, so its eaves head instead, under the gutter's lip (the user: heads
            # on every storey, windows lining up top and bottom)
            gutter = (gutters or {}).get(level, {}).get((x, y))
            eaves = dress.get("heads_upper_eaves" if level >= 1 and upper_wall else "heads_eaves")
            if gutter and shape == EAVES_SHAPE and eaves and (x, y) in heads.get(level, {}):
                fascia = int(gutter.rsplit("_", 1)[1]) // 8 % 2       # gutters.py: odd variants on a fascia
                heads[level][(x, y)] = eaves[fascia][0 if d == "W" else 1]


EAVES_SHAPE = 9                   # the window shape whose top meets the eave (window_dress.py)
CLIMB_SPREAD = {"wisteria": (0.15, 0.45), "ivy": (0.3, 0.3), "virginia": (0.25, 0.35), "rose": (0.45, 0.2)}


def _lay_climbers(storeys, kit: dict, name, street, front_door_at, user_tiles: dict, bays: dict,
                  drains: dict, out: dict) -> None:
    """A climber (regional_uk.climber_tiles) on a stretch of plain wall the camera sees, by the
    front door if it can, else at a corner: its stem's square from the ground up (a foot and an
    upper piece, or one ground-storey piece), a spread beside it at its top. Never on a window's
    or a door's square (the window stands in front), a party wall, a square holding anything
    else, nor a street front over the pavement (kit `front` false: the house is not set back)."""
    rng = random.Random(_stable_seed(name, kit.get("kind"), "climbers"))
    walls = [_seen_edges(storeys, lvl) for lvl in range(len(storeys))]
    facing = {"W": "E", "N": "S"}

    def plain(level, e):
        if level >= len(storeys) or e not in walls[level]:
            return False
        st = storeys[level]
        x, y, d = e
        busy = set(st.windows) | set(st.doors) | set(st.shop_front or ()) | set(st.open_edge or ()) \
            | set(st.railing or ())
        return (e not in busy and (x, y) not in user_tiles.get(level, {}) and (x, y) not in bays.get(level, {})
                and (x, y) not in drains.get(level, {}) and (kit.get("front") or facing[d] != street))
    cands = [e for e in walls[0] if plain(0, e)]
    if not cands:
        return

    def along(e, k):
        x, y, d = e
        return (x, y + k, d) if d == "W" else (x + k, y, d)
    near_door = []
    if front_door_at:
        near_door = [e for e in cands if any(along(e, k) == tuple(front_door_at) for k in (-1, 1))]
    corners = [e for e in cands if not all(along(e, k) in walls[0] for k in (-1, 1))]
    pool = near_door if near_door and rng.random() < 0.7 else (corners or near_door or cands)
    stem = rng.choice(sorted(pool))
    top = 1 if plain(1, stem) else 0
    tile = lambda piece, e: kit[piece][0 if e[2] == "W" else 1]
    x, y, _d = stem
    if top:
        out.setdefault(0, {})[(x, y)] = tile("foot", stem)
        out.setdefault(1, {})[(x, y)] = tile("upper", stem)
    else:
        out.setdefault(0, {})[(x, y)] = tile("solo", stem)
    one, two = CLIMB_SPREAD.get(kit.get("kind"), (0.3, 0.3))
    r = rng.random()
    sides = [-1, 1] if r < two else [rng.choice((-1, 1))] if r < two + one else []
    for k in sides:
        e = along(stem, k)
        if plain(top, e) and not (top == 0 and front_door_at and tuple(front_door_at) == e):
            out.setdefault(top, {})[e[:2]] = tile("spread", e)


# ---- KnoxMap UK ED34 (2026-11-16): quoins and wall plaques (external details ED3) ----
# regional_uk.ed34_style's `ed34_quoins` / `ed34_plaque` (asset_creator/housing_kit/ed34_details.py,
# sheet wall_details_uk_01), on a painted layer of their own that buildtiles puts under the trims
# (DETAIL_SHEETS: a plinth, a band, a downpipe or a climber is drawn over them).
ED34_LAYER = "WallOverlay"


def _ed34_paint(painted: dict, storeys, style, front_door_at, user_tiles: dict, bays: dict) -> dict:
    """`painted` with the house's quoins and plaque added ({level: {layer: {(x, y): tile}}})."""
    style = style or {}
    if (not storeys or style.get("landmark") or style.get("superstore") or style.get("blank")
            or not (style.get("ed34_quoins") or style.get("ed34_plaque"))):
        return painted
    laid: dict = {}
    if style.get("ed34_quoins"):
        _ed34_quoins(storeys, style["ed34_quoins"], laid)
    if style.get("ed34_plaque") and front_door_at:
        _ed34_plaque(storeys, style["ed34_plaque"], front_door_at, user_tiles, bays, laid)
    if not laid:
        return painted
    painted = {lvl: {n: dict(t) for n, t in layers.items()} for lvl, layers in painted.items()}
    for lvl, tiles in laid.items():
        painted.setdefault(lvl, {}).setdefault(ED34_LAYER, {}).update(tiles)
    return painted


def _ed34_busy(st) -> set:
    return (set(st.windows) | set(st.doors) | set(st.shop_front or ()) | set(st.open_edge or ())
            | set(st.railing or ()))


def _ed34_quoins(storeys, kit: dict, out: dict) -> None:
    """Quoins up every outside corner the camera sees, storey by storey: on a wall the camera sees
    (a West wall's east face, a North wall's south face), at an end where the house turns away
    (a convex corner: neither square beyond the end is the house), the turned face no party wall.
    Not on a square holding a window or a door (the strip would cross its frame)."""
    for level, st in enumerate(storeys):
        grid = st.grid
        h, w = len(grid), len(grid[0]) if grid else 0
        room = lambda x, y: 0 <= y < h and 0 <= x < w and bool(grid[y][x])        # noqa: E731
        party = set(getattr(st, "party", ()) or ())
        busy = _ed34_busy(st)
        for (x, y, d) in sorted(_seen_edges(storeys, level)):
            if (x, y, d) in busy:
                continue
            if d == "W":                 # the house at (x - 1, y): along y
                ends = [e for e, ok in ((1, not room(x - 1, y + 1) and not room(x, y + 1)
                                         and (x - 1, y + 1, "N") not in party),
                                        (0, not room(x - 1, y - 1) and not room(x, y - 1)
                                         and (x - 1, y, "N") not in party)) if ok]
            else:                        # the house at (x, y - 1): along x
                ends = [e for e, ok in ((1, not room(x + 1, y - 1) and not room(x + 1, y)
                                         and (x + 1, y - 1, "W") not in party),
                                        (0, not room(x - 1, y - 1) and not room(x - 1, y)
                                         and (x, y - 1, "W") not in party)) if ok]
            if ends:                     # (a one-square wall: its end the camera sees best)
                out.setdefault(level, {}).setdefault((x, y), kit[d][ends[0]])


def _ed34_plaque(storeys, kit: dict, door, user_tiles: dict, bays: dict, out: dict) -> None:
    """A plaque on the front the door is in, where the camera sees it (the door's square outside:
    an east or south front). `place` "door": beside the door on the ground storey; "top": on the
    top storey of that front, on its middle - centred on a square, or on the edge between the two
    middle squares of an even run - else on a lower storey's middle, else over the door, else
    none (never off the middle). Only on plain wall: no window, door, party wall, bay or anything
    laid there."""
    x0, y0, d = door
    g0 = storeys[0].grid
    if 0 <= y0 < len(g0) and 0 <= x0 < len(g0[0]) and g0[y0][x0]:
        return
    sq = (lambda t: (x0, t)) if d == "W" else (lambda t: (t, y0))                  # noqa: E731
    t0 = y0 if d == "W" else x0
    tiles = kit[d]
    seen = {}

    def wall(level, t):
        if level not in seen:
            seen[level] = _seen_edges(storeys, level)
        return (*sq(t), d) in seen[level]

    def plain(level, t):
        return (wall(level, t) and (*sq(t), d) not in _ed34_busy(storeys[level])
                and sq(t) not in user_tiles.get(level, {}) and sq(t) not in (bays or {}).get(level, {})
                and sq(t) not in out.get(level, {}))
    if kit.get("place") == "door":
        for t in (t0 + 1, t0 - 1):
            if plain(0, t):
                out.setdefault(0, {})[sq(t)] = tiles[0]
                return
        return
    for level in range(len(storeys) - 1, -1, -1):
        if wall(level, t0):
            break
    else:
        return
    # (KnoxMap UK fixes 2026-11-16) never off the front's middle (it stood beside the window over
    # the door, 2554): the middle of the top storey - a square, or the edge between the two
    # middle squares of an even run - else of a storey below it down to the first floor (between
    # its windows), else over the door on the top storey or one below; else no plaque
    for lv in range(level, 0, -1) if level else (0,):
        if not wall(lv, t0):
            continue
        a = b = t0
        while wall(lv, a - 1):
            a -= 1
        while wall(lv, b + 1):
            b += 1
        c = (a + b) // 2
        if (a + b) % 2 == 0 and plain(lv, c):
            out.setdefault(lv, {})[sq(c)] = tiles[0]
            return
        if (a + b) % 2 == 1 and plain(lv, c) and plain(lv, c + 1):
            out.setdefault(lv, {})[sq(c)] = tiles[1]
            out.setdefault(lv, {})[sq(c + 1)] = tiles[2]
            return
    for lv in range(level, 0, -1) if level else (0,):
        if plain(lv, t0):                    # over the door (review 2026-11-16)
            out.setdefault(lv, {})[sq(t0)] = tiles[0]
            return


# ---- KnoxMap UK ED5 (2026-11-16): alarm boxes, meter boxes, dishes, baskets, window boxes ----
# regional_uk.ed5_style's `ed5_*` (asset_creator/housing_kit/ed5_details.py, sheet
# wall_details_uk_02), on painted layers of their own; buildtiles draws the sheet after the
# windows (ED5_SHEETS). Only on the walls the camera sees, never on a window's, a door's or a
# party wall's square nor one holding anything else; the projecting ones at the foot of the
# street front (a basket, a ground-floor window box, a meter box) only where the house stands
# back from the pavement (`ed5_front`: nothing on the street).
ED5_WALL_LAYER = "WallFurniture4"            # an alarm box, a basket, a wall dish
ED5_LOW_LAYER = "WallOverlay4"               # a meter box, a window box
ED5_FACE = {"W": "E", "N": "S"}              # the way a seen wall's outside faces


def _ed5_shape_fn(entries, window_idx, wide_at, style):
    """shape_of(level, edge): a window's WindowShape (window_dress's, as _wall_details finds it)."""
    from . import regional_uk
    from .buildtiles import _window_variant
    main = ((entries[window_idx - 1] if 0 < window_idx <= len(entries) else {}).get("tiles") or {})
    wide = (regional_uk.wide_window_entry((style or {}).get("wide_windows")) or {}).get("tiles") or {}

    def shape_of(level, edge):
        tiles = wide if (level, edge) in wide_at else main
        return _window_variant(tiles.get("West" if edge[2] == "W" else "North", "") or "")
    return shape_of


def _ed5_paint(painted: dict, storeys, style, front_door_at, user_tiles: dict, bays: dict, drains: dict,
               climbers: dict, pents: dict, shape_of, glazed, roofed: dict | None = None) -> dict:
    """`painted` with the house's ED5 pieces added ({level: {layer: {(x, y): tile}}})."""
    style = style or {}
    keys = ("ed5_alarm", "ed5_meters", "ed5_basket", "ed5_boxes", "ed5_dish")
    if (not storeys or not front_door_at or style.get("landmark") or style.get("superstore")
            or style.get("blank") or storeys[0].shop_front or not any(style.get(k) for k in keys)):
        return painted
    taken: dict = {}
    for lvl, layers in painted.items():
        for lname, tiles in layers.items():
            if not lname.startswith("Roof"):
                taken.setdefault(lvl, set()).update(tiles)
    for src in (user_tiles, bays, drains, climbers, pents):
        for lvl, tiles in (src or {}).items():
            # (a plinth, a band or a cornice runs along every square of a wall: a piece goes in
            # front of it; a porch, a sign or an awning keeps its square)
            taken.setdefault(lvl, set()).update(at for at, t in tiles.items() if not str(t).startswith(ED5_TRIMS))
    return _ed5_finish(painted, storeys, style, front_door_at, taken, shape_of, glazed, roofed or {})


ED5_TRIMS = ("wall_trim_uk_",)


def _ed5_finish(painted, storeys, style, front_door_at, taken, shape_of, glazed, roofed) -> dict:
    laid = {ED5_WALL_LAYER: {}, ED5_LOW_LAYER: {}}
    _ed5_lay(storeys, style, tuple(front_door_at), taken, shape_of, glazed or set(), laid, roofed)
    if not any(laid.values()):
        return painted
    painted = {lvl: {n: dict(t) for n, t in layers.items()} for lvl, layers in painted.items()}
    for lname, by_level in laid.items():
        for lvl, tiles in by_level.items():
            painted.setdefault(lvl, {}).setdefault(lname, {}).update(tiles)
    return painted


def _ed5_lay(storeys, style, door, taken: dict, shape_of, glazed, laid: dict, roofed: dict | None = None) -> None:
    """The pieces, in turn: the alarm box, baskets, meter boxes, window boxes, a wall dish."""
    x0, y0, d = door
    g0 = storeys[0].grid
    front_seen = not (0 <= y0 < len(g0) and 0 <= x0 < len(g0[0]) and g0[y0][x0])
    front_ok = bool(style.get("ed5_front"))
    street = style.get("street_side")
    seen = {}

    def walls(level):
        if level not in seen:
            seen[level] = _seen_edges(storeys, level)
        return seen[level]
    sq = (lambda t: (x0, t)) if d == "W" else (lambda t: (t, y0))                  # noqa: E731
    t0 = y0 if d == "W" else x0

    def used(level, at):
        return at in taken.get(level, ()) or any(at in by.get(level, {}) for by in laid.values())

    def plain(level, e):
        st = storeys[level]
        if e not in walls(level) or e in _ed34_busy(st) or used(level, e[:2]):
            return False
        # not a wall inside a roof (an attic's eave slope) nor behind a lower roof's slope
        # against it (a wing's: the regional roof plan's pieces on that level)
        covered = (roofed or {}).get(level, ())
        return not any(sq_ in covered for sq_ in walls(level)[e])

    def put(layer, level, at, tile):
        laid[layer].setdefault(level, {})[at] = tile

    def on_front(t):
        return (*sq(t), d)
    # the front's top storey and its run along the door's wall (as _ed34_plaque)
    top = None
    if front_seen:
        for level in range(len(storeys) - 1, -1, -1):
            if on_front(t0) in walls(level):
                top = level
                break
    run = None
    if top is not None:
        a = b = t0
        while on_front(a - 1) in walls(top):
            a -= 1
        while on_front(b + 1) in walls(top):
            b += 1
        run = (a, b)
    # an alarm box high on the front: centred on its top storey, else beside an upper window
    kit = style.get("ed5_alarm")
    if kit and run:
        a, b = run
        tiles = kit[d]
        c = (a + b) // 2
        if (a + b) % 2 == 0 and plain(top, on_front(c)):
            put(ED5_WALL_LAYER, top, sq(c), tiles[0])
        elif (a + b) % 2 == 1 and plain(top, on_front(c)) and plain(top, on_front(c + 1)):
            put(ED5_WALL_LAYER, top, sq(c), tiles[1])
            put(ED5_WALL_LAYER, top, sq(c + 1), tiles[2])
        else:
            wins = {e for e in storeys[top].windows if e[2] == d}
            near = sorted((abs(2 * t - a - b), t) for t in range(a, b + 1) if plain(top, on_front(t))
                          and (on_front(t - 1) in wins or on_front(t + 1) in wins))
            if near:
                put(ED5_WALL_LAYER, top, sq(near[0][1]), tiles[0])
    # hanging baskets either side of the door at its head (a pair where both squares are plain
    # wall: symmetric fronts), not where carriage lamps go (ED34: the same squares); a square
    # further out where the door has a hood or porch (its bracket clashed with the hood)
    kit = style.get("ed5_basket")
    if (kit and front_seen and (front_ok or ED5_FACE[d] != street)
            and "lamps" not in str(style.get("ed34_doorstep") or "")):
        k = 2 if style.get("door_surround") else 1
        spots = [t for t in (t0 - k, t0 + k) if plain(0, on_front(t))]
        for t in spots:
            put(ED5_WALL_LAYER, 0, sq(t), kit[d])
    # meter boxes low by the door or on a side wall near the front
    kit = style.get("ed5_meters")
    if kit:
        door_spots = ([on_front(t) for t in (t0 + 1, t0 - 1)]
                      if front_seen and (front_ok or ED5_FACE[d] != street) else [])
        side = [e for e in walls(0) if e[2] != d and (front_ok or ED5_FACE[e[2]] != street)]
        # (the side wall's squares nearest the front first: the door's line)
        side.sort(key=lambda e: (abs((e[0] if d == "W" else e[1]) - (x0 if d == "W" else y0)), e))
        order = door_spots + side if kit.get("place") != "side" else side + door_spots
        for e in order:
            if plain(0, e) and e[:2] not in laid[ED5_WALL_LAYER].get(0, {}):
                put(ED5_LOW_LAYER, 0, e[:2], kit[e[2]])
                break
    # window boxes under the front windows the camera sees, the ground floor's (and the first
    # floor's where the style has them up there too): every window of the storey's front or none
    # (review 2026-11-16: boxes on some windows only read as clutter on a tidy front) - none where
    # one of them is in a bay, holds something else, has no box of its shape, or stands beside a
    # door with a hood or porch (the box ran into the hood)
    kit = style.get("ed5_boxes")
    if kit and front_seen:
        levels = [0] + ([1] if kit.get("upper") and len(storeys) > 1 else [])
        hood = {on_front(t0 - 1), on_front(t0 + 1)} if style.get("door_surround") else set()
        for level in levels:
            if level == 0 and not (front_ok or ED5_FACE[d] != street):
                continue
            st = storeys[level]
            row = [e for e in sorted(st.windows) if e[2] == d and e in walls(level)
                   and not (level == 0 and e in glazed) and e not in set(st.shop_front or ())]
            tiles = {e: kit[d].get(shape_of(level, e)) for e in row}
            if not row or any(used(level, e[:2]) or not tiles[e] or (level == 0 and e in hood) for e in row):
                continue
            for e in row:
                put(ED5_LOW_LAYER, level, e[:2], tiles[e])
    # a satellite dish high on a side wall (the street front left plain), near its corner
    kit = style.get("ed5_dish")
    if kit and kit.get("place") == "wall":
        for level in range(len(storeys) - 1, -1, -1):
            cands = [e for e in walls(level) if not (front_seen and e[2] == d) and plain(level, e)]
            if not cands:
                continue

            def from_end(e, level=level):
                k, n = 0, 0
                step = (lambda e, i: (e[0], e[1] + i, e[2])) if e[2] == "W" else (lambda e, i: (e[0] + i, e[1], e[2]))
                while step(e, -(k + 1)) in walls(level):
                    k += 1
                while step(e, n + 1) in walls(level):
                    n += 1
                return min(k, n)
            # a square in from the corner (the corner's own square holds the quoins, the downpipe),
            # the end nearer the front first
            best = sorted(cands, key=lambda e: (abs(from_end(e) - 1),
                                                abs((e[1] - y0) if d == "N" else (e[0] - x0)), e))[0]
            put(ED5_WALL_LAYER, level, best[:2], kit[best[2]])
            break
