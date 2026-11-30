"""Tiles for a building, from its .tbx (BuildingEd's building file).

What each part of a building becomes was worked out from WorldEd's own output for
small hand-made buildings (see the notes at each rule), then checked against real buildings.

A .tbx holds:
  tile_entry (many)   a numbered list (from 1) of tile sets; each maps names like West,
                      North, NorthWest, SouthEast to a tile; category says what it is for
  room (many)         numbered from 1: which tile entry is its floor and its interior walls
  floor (one a level) a grid of room numbers (0 for outside) and the objects on the level
The building itself names its exterior wall, trim and grime entries.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache

from .buildroofs import cap_names, upper_layers


@dataclass
class Floor:
    rooms: list[list[int]]                  # [y][x]; 0 = outside
    objects: list[dict] = field(default_factory=list)
    tile_layers: list[tuple[str, list[list[str]]]] = field(default_factory=list)   # (layer, [y][x] tile or "")


@dataclass
class Building:
    width: int
    height: int
    attrs: dict
    entries: list[dict]                     # 1-based: entries[n - 1], {enum: tile name}
    rooms: list[dict]                       # 1-based: rooms[n - 1]
    floors: list[Floor]
    # 0-based: furniture[n], {"layer": name or "", "orients": {orient: [(dx, dy, tile name)]}}
    furniture: list[dict] = field(default_factory=list)


@lru_cache(maxsize=None)     # millions of calls per compile over a few thousand names
def tile_name(name: str) -> str:
    """BuildingEd writes numbers padded to three digits, the lot files do not:
    walls_exterior_house_02_064 is walls_exterior_house_02_64 there."""
    m = re.match(r"^(.*_)(\d+)$", name)
    return f"{m.group(1)}{int(m.group(2))}" if m else name


def _tile_grid(text: str, user_tiles: list[str], w: int, h: int) -> list[list[str]]:
    """A floor's painted tile layer: numbers into <user_tiles>, 1-based, 0 = nothing."""
    values = [int(v) for v in re.split(r"[,\s]+", (text or "").strip()) if v]
    if len(values) != (w + 1) * (h + 1):        # a layer is one square wider and taller
        raise ValueError(f"a tile layer has {len(values)} values, expected {(w + 1) * (h + 1)}")
    names = [user_tiles[v - 1] if 0 < v <= len(user_tiles) else "" for v in values]
    return [names[y * (w + 1):(y + 1) * (w + 1)] for y in range(h + 1)]   # the extra column and row hold wall tiles


def parse_tbx(text: str) -> Building:
    root = ET.fromstring(text)
    entries = [{t.get("enum"): tile_name(t.get("tile")) for t in e} for e in root if e.tag == "tile_entry"]
    rooms = [dict(r.attrib) for r in root if r.tag == "room"]
    user_tiles = [tile_name(t.get("tile")) for u in root if u.tag == "user_tiles" for t in u]
    w, h = int(root.get("width")), int(root.get("height"))
    floors = []
    for f in root:
        if f.tag != "floor":
            continue
        grid_el = f.find("rooms")
        values = [int(v) for v in re.split(r"[,\s]+", (grid_el.text or "").strip()) if v] if grid_el is not None else []
        if len(values) != w * h:
            raise ValueError(f"a floor has {len(values)} room numbers, expected {w * h}")
        grid = [values[y * w:(y + 1) * w] for y in range(h)]
        floors.append(Floor(grid, [dict(o.attrib) for o in f if o.tag == "object"], [
            (t.get("layer", ""), _tile_grid(t.text, user_tiles, w, h)) for t in f if t.tag == "tiles"]))
    furniture = [{"layer": f.get("layer", ""),
                  "orients": {e.get("orient"): [(int(t.get("x")), int(t.get("y")), tile_name(t.get("name")))
                                                for t in e if t.tag == "tile"]
                              for e in f if e.tag == "entry"}}
                 for f in root if f.tag == "furniture"]
    return Building(w, h, dict(root.attrib), entries, rooms, floors, furniture)


def parse_tbx_rooms(text: str) -> Building:
    """A building with only what the room tables read: its size, its rooms and
    the room number of every square. No tile layers, objects or furniture - on a
    map of thousands of buildings that is most of what parse_tbx costs, and the
    tables never look at it."""
    root = ET.fromstring(text)
    w, h = int(root.get("width")), int(root.get("height"))
    floors = []
    for f in root:
        if f.tag != "floor":
            continue
        grid_el = f.find("rooms")
        values = [int(v) for v in re.split(r"[,\s]+", (grid_el.text or "").strip()) if v] if grid_el is not None else []
        if len(values) != w * h:
            raise ValueError(f"a floor has {len(values)} room numbers, expected {w * h}")
        floors.append(Floor([values[y * w:(y + 1) * w] for y in range(h)], [], []))
    return Building(w, h, dict(root.attrib), [], [dict(r.attrib) for r in root if r.tag == "room"],
                    floors, [])


# Windows the game will never let anybody open. It marks them WindowLocked in
# its own tile definitions (media/newtiledefinitions.tiles) and most of each
# sheet is: in the wooden one only two of its sixteen shapes open, so a third
# of the house styles were built with windows that could only ever be smashed
# and never shut again. Read off the game's definitions, by sheet and the
# sprite numbers inside it; tools/selftest.py checks this against the player's
# own copy of the game, where there is one.
LOCKED_WINDOWS = {
    # The two shop-front panes: fixed glass, which is what a shop front is.
    "fixtures_windows_01": ((40, 43), (48, 51), (72, 73)),
    "fixtures_windows_white": ((0, 15), (24, 31)),
    "fixtures_windows_wood": ((0, 15), (20, 31)),
    "fixtures_windows_metal": ((0, 15), (20, 31)),
}


def window_locked(tile: str) -> bool:
    """Whether this window sprite is one the game keeps shut for good."""
    m = re.match(r"^(fixtures_windows_[a-z0-9_]*?)_(\d+)$", tile or "")
    if not m:
        return False
    number = int(m.group(2))
    return any(low <= number <= high
               for low, high in LOCKED_WINDOWS.get(m.group(1), ()))


_WINDOW_FAMILIES = ("white", "metal", "wood", "church")
_SPECIAL_WINDOWS = {40: 17, 42: 17, 48: 17, 50: 17, 41: 18, 43: 18, 49: 18, 51: 18}
# KnoxMap UK: the WindowShape of each window on the UK sheets, by its place
# (two sprites a window: listed_building_maker/makers/window_kit.py WINDOWS,
# asset_creator/housing_kit WINDOWS, seven a sheet). A wall's numbered Window
# variant is its window-shaped piece with that shape's hole; with none (variant
# 0) the plain window piece's smaller hole sat behind a tall window, and the
# window's frame hid the wall's arch or soldier course over it (2026-10-19).
UK_WINDOW_SHAPES = {"fixtures_windows_uk_01": [9, 9, 13, 13, 13, 10],
                    "fixtures_windows_uk_02": [9] * 7,
                    # (slots 0-7 shape 9 - upvc_georgian_80s at _006 too - and the wide windows,
                    # casement_wide_30s _008, crittall_wide _010, upvc_wide_70s _012, shape 14)
                    "fixtures_windows_uk_03": [9, 9, 9, 9, 14, 14, 14],
                    "fixtures_windows_uk_04": [14]}   # stained_wide_70s


def _window_variant(window_tile: str) -> int:
    """Which numbered Window variant of a wall holds this window: the wall art has a window
    cut for each sprite pair, numbered from 1 (white_16 and white_17 are variant 9, 10 and 11
    are 6, 24 and 25 are 13). The legacy 01 family uses calibrated variants 17/18; unknown sprites use the plain window wall (0)."""
    legacy = re.match(r"^fixtures_windows_01_(\d+)$", window_tile)
    if legacy:
        return _SPECIAL_WINDOWS.get(int(legacy[1]), 0)
    uk = re.match(r"^(fixtures_windows_uk_\d\d)_(\d+)$", window_tile)
    if uk and uk[1] in UK_WINDOW_SHAPES:
        shapes, k = UK_WINDOW_SHAPES[uk[1]], (int(uk[2]) % 32) // 2
        return shapes[k] if k < len(shapes) else 0
    m = re.match(r"^fixtures_windows_(?:%s)_(\d+)$" % "|".join(_WINDOW_FAMILIES), window_tile)
    return int(m.group(1)) // 2 + 1 if m else 0


def _stair_squares(o: dict) -> list[tuple[int, int]]:
    """The three squares a flight of stairs stands on, from the lowest step's end: a
    west-facing flight starts one square east of its own and runs east, a north-facing one
    starts one square south and runs south."""
    x, y = int(o["x"]), int(o["y"])
    if o.get("dir") == "N":
        return [(x, y + 1 + i) for i in range(3)]
    return [(x + 1 + i, y) for i in range(3)]


def _entry(b: Building, number) -> dict:
    n = int(number)
    return b.entries[n - 1] if 1 <= n <= len(b.entries) else {}


def level_layers(b: Building, z: int) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """{(x, y): [(layer, tile)]}, bottom first, over the building and the ring of
    squares outside its south and east sides, where its exterior walls stand.

    Rules (each seen in WorldEd's output):
    - A square with a room has that room's floor tile.
    - Walls stand on the north and west edge of a square, and exist where the room
      number on the other side of the edge differs. A square with a room uses that
      room's interior wall tile (and its trim, if the room has one), an empty square the building's exterior wall tile, with
      its grime and trim band on the ground level only.
    - A square with both a north and a west wall has the NorthWest tile instead of the two.
    - An exterior post (SouthEast) stands on an empty square with no wall of its own
      where a wall ends on the square to its north and another on the square to its west.
    - A door on an edge makes the wall its Door variant and adds the door frame and door.
    - A window makes the wall the Window variant cut for its sprite (see _window_variant) and
      adds the window. The trim and grime keep their own window tile - they name one, not one per
      cut-out - so a windowed square is still banded and weathered like the wall around it.
      Curtains stand on the inside square; shutters only on exterior walls, two on the window's
      square and one on each side of it.
    """
    floor = b.floors[z]
    w, h = b.width, b.height

    def room(x: int, y: int) -> int:
        return floor.rooms[y][x] if 0 <= x < w and 0 <= y < h else 0

    ext = _entry(b, b.attrs.get("ExteriorWall", 0))
    trim = _entry(b, b.attrs.get("ExteriorWallTrim", 0))
    ground = z == 0
    grime = _entry(b, b.attrs.get("GrimeWall", 0)) if ground else {}

    custom_walls = {}
    custom_ends = {}
    for o in floor.objects:
        if o.get("type") == "wall":
            horizontal = o.get("dir", "W") == "W"
            for i in range(int(o.get("length", 1))):
                x, y = int(o["x"]) + (i if horizontal else 0), int(o["y"]) + (0 if horizontal else i)
                custom_walls[(x, y, "North" if horizontal else "West")] = o
            length = int(o.get("length", 1))
            custom_ends[(int(o["x"]) + (length if horizontal else 0),
                         int(o["y"]) + (0 if horizontal else length))] = o

    def west(x, y):
        return (x, y, "West") in custom_walls or room(x - 1, y) != room(x, y)

    def north(x, y):
        return (x, y, "North") in custom_walls or room(x, y - 1) != room(x, y)

    def outside_tiles(wall: str, trim_tile: str, grime_tile: str) -> list[str]:
        """A wall on an empty square, with its ground-level trim and grime."""
        return [wall] + ([trim_tile] if ground else []) + [grime_tile]

    floors: dict[tuple[int, int], list[str]] = {}
    walls: dict[tuple[int, int], list[str]] = {}
    extra: dict[tuple[int, int], list[str]] = {}
    kind_at: dict[tuple[int, int], str] = {}

    def wall_tiles(x: int, y: int, kind: str, fallback: str = "", end=False) -> list[str]:
        r = room(x, y)
        direction = "North" if kind.startswith("North") else "West"
        custom = custom_walls.get((x, y, direction))
        if kind == "SouthEast":
            custom = custom_ends.get((x, y)) if end else None
        if custom:
            e = _entry(b, custom.get("InteriorTile" if r else "Tile", 0))
            if not e:
                return []
            t = _entry(b, custom.get("InteriorTrim" if r else "ExteriorTrim", 0))
            return [e.get(kind) or e.get(fallback, ""), t.get(kind if e.get(kind) else fallback, "")] + ([grime.get(kind, "")] if not r else [])
        if r > 0:
            room_def = b.rooms[r - 1]
            e = _entry(b, room_def["InteriorWall"])
            tiles = [e.get(kind) or e.get(fallback, "")]
            if int(room_def.get("InteriorWallTrim", 0)):
                tiles.append(_entry(b, room_def["InteriorWallTrim"]).get(kind if e.get(kind) else fallback, ""))
            return tiles
        return outside_tiles(ext.get(kind, ""), trim.get(kind, ""), grime.get(kind, ""))

    # Stairs: three stair tiles on this level, and a hole (no floor tile) over them on the
    # level above. A west-facing flight runs east from its square, a north-facing one south.
    holes: set[tuple[int, int]] = set()
    if z >= 1:
        for o in b.floors[z - 1].objects:
            if o.get("type") == "stairs":
                holes.update(_stair_squares(o))
    # <object type="hole" x= y=/>: a square of this floor left open - no floor, and no
    # ceiling from the room below (the opening a ladder climbs through, a loft's open side).
    holes.update((int(o["x"]), int(o["y"])) for o in floor.objects if o.get("type") == "hole")

    wall_furniture: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for o in floor.objects:
        if o.get("type") != "furniture":
            continue
        idx = int(o.get("FurnitureTiles", -1))
        if 0 <= idx < len(b.furniture) and b.furniture[idx]["layer"] == "Walls":
            for dx, dy, tile in b.furniture[idx]["orients"].get(o.get("orient", "N"), []):
                pos = (int(o["x"]) + dx, int(o["y"]) + dy)
                wall_furniture.setdefault(pos, []).append((o.get("orient", "N"), tile))

    for y in range(0, h + 1):
        for x in range(0, w + 1):
            r = room(x, y)
            if r > 0 and (x, y) not in holes:
                floors[(x, y)] = [_entry(b, b.rooms[r - 1]["Floor"]).get("Floor", "")]
            wl, nl = west(x, y), north(x, y)
            for orient, _ in wall_furniture.get((x, y), []):
                if orient == "W":
                    wl = False
                elif orient == "N":
                    nl = False
            kind = "NorthWest" if wl and nl else ("West" if wl else ("North" if nl else ""))
            if kind:
                kind_at[(x, y)] = kind
                if kind == "NorthWest" and any((x, y, d) in custom_walls for d in ("North", "West")):
                    cd = "North" if (x, y, "North") in custom_walls else "West"
                    custom = wall_tiles(x, y, cd)
                    other = wall_tiles(x, y, "West" if cd == "North" else "North")
                    walls[(x, y)] = custom[:1] + other + custom[1:]
                else:
                    walls[(x, y)] = wall_tiles(x, y, kind)
            elif (x, y) not in wall_furniture and west(x, y - 1) and north(x - 1, y):
                kind_at[(x, y)] = "SouthEast"
                # KnoxMap UK: a wall object marked EndPost (a dormer's cheek and front,
                # regional_uk.dormer_walls) has its own post where it ends, not the house's.
                own_post = str(custom_ends.get((x, y), {}).get("EndPost", "")) == "1"
                walls[(x, y)] = wall_tiles(x, y, "SouthEast", end=own_post)
            elif (x, y) in custom_ends:
                kind_at[(x, y)] = "SouthEast"
                walls[(x, y)] = wall_tiles(x, y, "SouthEast", end=True)

    for pos, items in wall_furniture.items():
        walls[pos] = walls.get(pos, []) + [tile for _, tile in items]

    def add(x, y, tile):
        extra.setdefault((x, y), []).append(tile)

    curtains: dict[tuple[int, int], list[str]] = {}
    curtains_before: dict[tuple[int, int], list[str]] = {}
    stair_tiles: dict[tuple[int, int], list[str]] = {}

    def add_curtain(x, y, tile, before=False):
        target = curtains_before if before else curtains
        target.setdefault((x, y), []).append(tile)

    for o in floor.objects:
        if o.get("type") == "stairs":
            steps = _entry(b, o.get("Tile", b.attrs.get("Stairs", 0)))
            name = "North" if o.get("dir") == "N" else "West"
            for i, pos in enumerate(_stair_squares(o)):
                stair_tiles.setdefault(pos, []).append(steps.get(f"{name}{3 - i}", ""))

    openings = {(o["type"], o["x"], o["y"], o.get("dir", "N")): o
                for o in floor.objects if o.get("type") in ("door", "window")}
    opening_dir = {(int(o["x"]), int(o["y"]), "North" if o.get("dir", "N") == "N" else "West"): o
                   for o in openings.values()}

    def overlay_tile(entry: dict, dname: str, variant: str) -> str:
        """An overlay's (trim, grime) tile for a wall with a window.

        The trim and grime tables name one window tile - WestWindow, NorthWindow -
        however many cut-out walls a style carries, so a numbered wall variant
        (NorthWindow12) is not a key there. Asking only for the variant dropped the
        trim band and the grime from every window square, which left a clean, bare
        patch under the windows of a weathered wall.
        """
        return entry.get(variant) or entry.get(dname + "Window") or entry.get(dname, "")

    def opening_wall(x, y, dname):
        """The wall tiles of edge dname of square (x, y), with its door or window variant."""
        o = opening_dir.get((x, y, dname))
        if o is None:
            return wall_tiles(x, y, dname)
        if o["type"] == "door":
            return wall_tiles(x, y, dname + "Door")
        v = _window_variant(_entry(b, o.get("Tile", b.attrs.get("Window", 0))).get(dname, ""))
        variant = f"{dname}Window{v}" if v else dname + "Window"
        if room(x, y) > 0:
            return wall_tiles(x, y, variant, fallback=dname + "Window")
        k = variant if ext.get(variant) else dname + "Window"
        return outside_tiles(ext.get(k, ""), overlay_tile(trim, dname, variant),
                             overlay_tile(grime, dname, variant))

    for o in openings.values():
        kind = o["type"]
        x, y, d = int(o["x"]), int(o["y"]), o.get("dir", "N")
        dname = "North" if d == "N" else "West"
        if (x, y) not in kind_at and kind_at.get((x, y)) is None:
            continue                                   # nothing to put it in
        r = room(x, y)
        def preserve_corner(tiles):
            if kind_at[(x, y)] != "NorthWest":
                return tiles
            # The square's other wall keeps its own opening (a door on the west edge and a
            # window on the north edge of one corner square): its Door/Window variant, not
            # the solid wall, or the second opening would wall the first one up.
            other = opening_wall(x, y, "West" if d == "N" else "North")
            if r == 0 and len(tiles) == 3 and len(other) == 3:
                return other[:2] + tiles + other[2:]
            return other + tiles

        if kind == "door":
            walls[(x, y)] = preserve_corner(wall_tiles(x, y, dname + "Door"))
            add(x, y, _entry(b, o.get("FrameTile", b.attrs.get("DoorFrame", 0))).get(dname, ""))
            add(x, y, _entry(b, o.get("Tile", b.attrs.get("Door", 0))).get(dname, ""))
            continue
        win = _entry(b, o.get("Tile", b.attrs.get("Window", 0))).get(dname, "")
        v = _window_variant(win)
        variant = f"{dname}Window{v}" if v else dname + "Window"
        # KnoxMap UK: an outside wall laid as its own wall object (a church tower's brick,
        # landmark_uk.py) keeps its own window piece, as a door in it does.
        if r > 0 or (x, y, dname) in custom_walls:
            walls[(x, y)] = preserve_corner(wall_tiles(x, y, variant, fallback=dname + "Window"))
        else:
            kind = variant if ext.get(variant) else dname + "Window"
            walls[(x, y)] = preserve_corner(outside_tiles(ext.get(kind, ""),
                                                         overlay_tile(trim, dname, variant),
                                                         overlay_tile(grime, dname, variant)))
        if r == 0:
            sh = _entry(b, o.get("ShuttersTile", 0))
            if sh:
                names = (("NorthLeft", "NorthRight") if d == "N" else ("WestAbove", "WestBelow"))
                add(x, y, sh.get(names[0], ""))
                add(x, y, sh.get(names[1], ""))
        add(x, y, _entry(b, o.get("Tile", b.attrs.get("Window", 0))).get(dname, ""))
        cur = _entry(b, o.get("CurtainsTile", 0))
        if cur:
            if r > 0:
                add_curtain(x, y, cur.get(dname, ""), before=True)
            else:                                       # the inside square is the one before
                ix, iy = (x, y - 1) if d == "N" else (x - 1, y)
                add_curtain(ix, iy, cur.get("South" if d == "N" else "East", ""))
        if r == 0 and _entry(b, o.get("ShuttersTile", 0)):
            sh = _entry(b, o.get("ShuttersTile", 0))
            if d == "N":
                if x > 0 and room(x - 1, y) == 0:
                    add(x - 1, y, sh.get("NorthLeft", ""))
                if x < w and room(x + 1, y) == 0:
                    add(x + 1, y, sh.get("NorthRight", ""))
            else:
                if y > 0 and room(x, y - 1) == 0:
                    add(x, y - 1, sh.get("WestAbove", ""))
                if y < h and room(x, y + 1) == 0:
                    add(x, y + 1, sh.get("WestBelow", ""))

    # Furniture goes onto the square in the order of BuildingEd's layers: floor furniture
    # under the walls; wall furniture facing north or west before ordinary furniture, facing
    # east or south after it; roof furniture last. Within a layer, in file order.
    furn_floor: dict[tuple[int, int], list[str]] = {}
    furn: dict[tuple[int, int], list[tuple[float, str]]] = {}
    for o in floor.objects:
        if o.get("type") != "furniture":
            continue
        idx = int(o.get("FurnitureTiles", -1))
        if not 0 <= idx < len(b.furniture):
            continue
        d = b.furniture[idx]
        if d["layer"] == "Walls":
            continue
        orient = o.get("orient", "N")
        rank = {"FloorFurniture": -1, "Roof": 3}.get(d["layer"], 0)
        if d["layer"] == "WallFurniture":
            rank = 0 if orient in ("N", "W") else 2
        elif rank == 0:
            rank = 1
        for k, (dx, dy, name) in enumerate(d["orients"].get(orient, [])):
            pos = (int(o["x"]) + dx, int(o["y"]) + dy)
            # Further tiles follow primary furniture tiles, before east/south curtains.
            r = 1.5 if rank == 1 and k > 0 else rank
            if r < 0:
                furn_floor.setdefault(pos, []).append(name)
            else:
                furn.setdefault(pos, []).append((r, name))
    furn_before = {pos: [n for r, n in items if r == 0] for pos, items in furn.items()}     # wall, north/west
    furn_mid = {pos: [n for r, n in sorted((i for i in items if 1 <= i[0] < 2), key=lambda i: i[0])]
                for pos, items in furn.items()}        # ordinary, then further tiles, before east/south curtains
    furn_after = {pos: [n for r, n in items if r == 2]
                  for pos, items in furn.items()}       # wall furniture east/south
    furn_roof = {pos: [n for r, n in items if r == 3] for pos, items in furn.items()}

    upper_floor, upper = upper_layers(lambda n: _entry(b, n), b.attrs, w, h, b.rooms, b.floors, z)
    # The gable caps on their own channel, so compose_lots can keep a neighbour's caps
    # under this building's slopes too.
    cap_tiles = cap_names(lambda n: _entry(b, n), b.attrs, b.floors[z].objects) if z < len(b.floors) else set()
    upper_caps = {pos: [t for t in ts if t in cap_tiles] for pos, ts in upper.items()}
    upper = {pos: [t for t in ts if t not in cap_tiles] for pos, ts in upper.items()}
    trim_names = set(trim.values())
    for rd in b.rooms:
        trim_names.update(_entry(b, rd.get("InteriorWallTrim", 0)).values())
    for o in custom_walls.values():
        for key in ("InteriorTrim", "ExteriorTrim"):
            trim_names.update(_entry(b, o.get(key, 0)).values())
    grime_names = set(grime.values())
    north_trim = {tile for e in b.entries for enum, tile in e.items() if tile in trim_names
                  and (enum == "SouthEast" or (enum.startswith("North") and enum != "NorthWest"))}
    north_grime = {tile for enum, tile in grime.items() if enum.startswith("North") and enum != "NorthWest"}
    out: dict[tuple[int, int], list[tuple[str, str]]] = {}
    # bottom to top: floor, rugs, walls, wall furniture (north/west), door frames, doors,
    # windows, ordinary furniture, curtains, wall furniture (east/south), roof furniture
    painted: dict[tuple[int, int], list[str]] = {}
    painted_roof: dict[tuple[int, int], list[str]] = {}
    # KnoxMap UK wall details (tbx._wall_details: window heads, cills, climbers): a channel of
    # their own, so the next house's plinth or downpipe on a shared square leaves them be
    painted_details: dict[tuple[int, int], list[str]] = {}
    painted_climbers: dict[tuple[int, int], list[str]] = {}     # ...a climber over the trims
    painted_eaves: dict[tuple[int, int], list[str]] = {}        # ...an eaves head over its window's frame
    # KnoxMap UK ED34 (doorsteps_uk.py): a tiled path under the walls, steps, scrapers, milk and
    # carriage lamps after the door - channels of their own (a later lot replaces only its own)
    painted_path: dict[tuple[int, int], list[str]] = {}
    painted_doorstep: dict[tuple[int, int], list[str]] = {}
    painted_ed5: dict[tuple[int, int], list[str]] = {}         # KnoxMap UK ED5 (tbx._ed5_paint)
    # SR7 (2026-11-17): a house porch after the door frame and door on its square (PORCH_SHEETS)
    painted_porch: dict[tuple[int, int], list[str]] = {}
    for layer, grid in floor.tile_layers:         # tiles painted on the floor, with the wall furniture
        # KnoxMap UK: painted on a roof layer (a landmark's parapet, spire, a gable's
        # tile-hanging: landmark_uk.py) - laid after the roof's own tiles.
        into = painted_roof if layer.startswith("Roof") else painted
        for y, row in enumerate(grid):
            for x, tile in enumerate(row):
                if tile:
                    (painted_ed5 if tile.startswith(ED5_SHEETS) else
                     painted_porch if tile.startswith(PORCH_SHEETS) else
                     painted_path if tile.startswith(ED34_PATH_SHEETS) else painted_doorstep
                     if tile.startswith(ED34_DOORSTEP_SHEETS) else
                     painted_climbers if tile.startswith(CLIMBER_SHEETS) else painted_eaves
                     if _eaves_head(tile) else painted_details
                     if tile.startswith(DETAIL_SHEETS) else into).setdefault((x, y), []).append(tile)
    # (walkbal package, 2026-11-17) a walkable balcony's floor (regional_uk.WALK_FLOOR, painted on the
    # Floor layer: vanilla's invisible floor under the drawn slab) is its square's floor, first on it
    for pos in [p for p, ts in painted.items() if WALK_FLOOR_TILE in ts]:
        painted[pos] = [t for t in painted[pos] if t != WALK_FLOOR_TILE]
        upper_floor.setdefault(pos, []).insert(0, WALK_FLOOR_TILE)
    groups = [("floor", floors), ("floor", upper_floor), ("floor_furniture", furn_floor),
              ("painted_path", painted_path), ("walls", walls), ("wall_furniture_nw", furn_before), ("painted_details", painted_details),
              ("painted", painted), ("painted_climbers", painted_climbers), ("openings", extra),
              ("painted_porch", painted_porch),
              ("painted_eaves", painted_eaves), ("painted_doorstep", painted_doorstep), ("painted_ed5", painted_ed5),
              ("curtains_nw", curtains_before), ("stairs", stair_tiles), ("furniture", furn_mid),
              ("curtains_se", curtains), ("wall_furniture_se", furn_after), ("roof_cap", upper_caps), ("roof", upper),
              ("roof_painted", painted_roof),
              ("roof_furniture", furn_roof)]
    for pos in set().union(*(g for _, g in groups)):
        stack = []
        for layer, group in groups:
            for tile in group.get(pos, []):
                if not tile:
                    continue
                channel = layer
                if layer == "walls":
                    # A west wall and a north wall are different walls: two buildings that
                    # meet at a corner each put one of them on the same square, and one
                    # channel between them kept only whichever was laid last.
                    channel = {"West": "walls_west", "North": "walls_north",
                               "SouthEast": "walls_se"}.get(kind_at.get(pos), layer)
                    if tile in trim_names:
                        channel = "wall_trim_north" if tile in north_trim else "wall_trim_west"
                    elif tile in grime_names:
                        channel = "wall_grime_north" if tile in north_grime else "wall_grime_west"
                stack.append((channel, tile))
        if stack:
            out[pos] = stack
    return out


# The wall details' sheets (regional_uk.DRESS_SHEET, CLIMBER_SHEET): a channel of their own
# (heads and cills: under the trims, a cornice, a gutter; ED34's quoins and plaques; ED2's eaves
# courses with the heads, under a gutter)
DETAIL_SHEETS = ("wall_trim_uk_03_", "wall_details_uk_01_", "trims_eaves_uk_01_")
CLIMBER_SHEETS = ("wall_climbers_uk_01_",)   # climbers: over them (a string course, a plinth)
EAVES_HEADS_FROM = 114                       # wall_trim_uk_03's eaves heads: over the window's frame top


def _eaves_head(tile: str) -> bool:
    return tile.startswith("wall_trim_uk_03_") and int(tile.rsplit("_", 1)[1]) >= EAVES_HEADS_FROM


def level_tiles(b: Building, z: int) -> dict[tuple[int, int], list[str]]:
    """Building tiles in drawing order; retains the original flat-stack interface."""
    return {pos: [tile for _, tile in items] for pos, items in level_layers(b, z).items()}


# Which earlier wall channels a new wall takes the place of. A west wall and a north wall
# on one square are two walls and both stay; a corner piece on the "walls" channel
# replaces what was there, as WorldEd's own output does. An end post ("walls_se": the
# corner where a building's east and south walls meet, on the square beyond it) replaces
# only a post: on a square another building has a wall on - the next house's, at the
# corner of a semi or a terrace - the wall stays and the post is not laid (KnoxMap UK,
# 2026-10-19: WorldEd's rule took the wall away, a hole in the corner of a house with the
# room's floor showing through; the George's corner square, LOG 2026-10-19 #L2).
WALL_REPLACES = {"walls": {"walls", "walls_west", "walls_north", "walls_se"},
                 "walls_se": {"walls_se"},
                 "walls_west": {"walls", "walls_west", "walls_se"},
                 "walls_north": {"walls", "walls_north", "walls_se"}}
WALLED = {"walls", "walls_west", "walls_north"}
PITCHED = {"roof_cap", "roof"}       # a pitched roof's gable caps and slopes
# What stands on a square's west or north edge - a wall, its trim and grime, the window
# or door in it, curtains and things hung on it: kept under a later lot's floor tile.
EDGE_LAYERS = WALLED | {"walls_se", "wall_trim_north", "wall_trim_west", "wall_grime_north",
                        "wall_grime_west", "openings", "curtains_nw", "curtains_se",
                        "wall_furniture_nw", "wall_furniture_se",
                        # a gable cap stands on the edge too: the house next door's, over
                        # this one's ceiling and slope (it was lost when this lot came later)
                        "roof_cap"}


# Walls, fences, gates, railings and hedges are structure: a later lot's piece on the same
# square outside its rooms (a house's outdoor wall lamp, a tree, a bush, flowers) must not
# take their place - the fence or wall stays and the prop goes. Doors are never touched.
STRUCTURE_PREFIXES = ("fencing_", "fixtures_doors_fences", "walls_", "fixtures_railings")
HEDGE_TILES = {f"vegetation_ornamental_01_{n}" for n in (0, 1, 2, 4, 5, 6)} | \
              {f"vegetation_ornamental_01_{n:03d}" for n in (0, 1, 2, 4, 5, 6)}
YIELDING_PREFIXES = ("lighting_outdoor", "e_", "f_bushes", "vegetation_", "d_generic", "d_plants")


def _structure(tile: str) -> bool:
    return tile.startswith(STRUCTURE_PREFIXES) or tile in HEDGE_TILES


def _yields(tile: str) -> bool:
    return tile.startswith(YIELDING_PREFIXES) and not _structure(tile)


def compose_lots(lots, on_footprint=None) -> dict[tuple[int, int, int], list[str]]:
    """Compose (building, x, y, base level) placements in project order.

    Rooms replace earlier lot squares. Outside rooms, only populated layers replace
    matching earlier layers; empty squares preserve the underlying lot - except that an
    earlier wall, fence, gate, railing or hedge is not replaced by a later lot's prop,
    and a square holding one drops the lamps, trees, bushes and flowers on it.
    """
    world = {}
    for lot, (b, tx, ty, base) in enumerate(lots):
        for z, floor in enumerate(b.floors):
            layers = level_layers(b, z)
            rooms = {(x, y) for y, row in enumerate(floor.rooms) for x, r in enumerate(row) if r > 0}
            positions = rooms | layers.keys()
            if on_footprint:
                on_footprint(lot, positions)
            for x, y in positions:
                pos = (tx + x, ty + y, base + z)
                new = layers.get((x, y), [])
                if (x, y) in rooms:
                    world[pos] = new
                else:
                    channels = {layer for layer, _ in new}
                    old = world.get(pos, [])
                    if "floor" in channels:     # a floor tile (a flat roof is one) takes the square
                        # ...but not the walls on its edges: the house next door's wall (its
                        # south or east side lies on this square as a north or west wall) stays.
                        # Wiped, a neighbour's one-storey back part with a flat roof took the
                        # first floor's wall off the house beside it - an open side into its
                        # rooms where a terrace's wings meet (KnoxMap UK, 2026-11-15).
                        old = [(layer, tile) for layer, tile in old if layer in EDGE_LAYERS]
                    elif any(layer == "floor" for layer, _ in old):
                        # A neighbouring lot's outside wall must not paint exterior
                        # siding over an earlier lot's interior room wall. A
                        # corner on "walls" already covers both edges.
                        existing = {layer for layer, _ in old} & WALL_REPLACES["walls"]
                        existing.discard("walls_se")
                        if "walls" in existing:
                            existing.update(("walls_west", "walls_north"))
                        if existing:
                            skip = set(existing) | {"walls_se"}
                            if "walls_west" in existing:
                                skip |= {"wall_trim_west", "wall_grime_west"}
                            if "walls_north" in existing:
                                skip |= {"wall_trim_north", "wall_grime_north"}
                            new = [(layer, tile) for layer, tile in new if layer not in skip]
                            channels = {layer for layer, _ in new}
                    if "walls_se" in channels and any(layer in WALLED for layer, _ in old):
                        new = [(layer, tile) for layer, tile in new if layer != "walls_se"]
                        channels.discard("walls_se")
                    if channels & PITCHED and "floor" not in channels:
                        # pitched roofs meet: two terraced houses each put a gable cap on their party
                        # line, one with its first column of slope under it; the neighbour's cap laid
                        # later wiped that slope (hidden by the cap from the camera, a hole once the
                        # house is turned: KnoxMap UK turned_buildings LOG #D30). Both houses' roof tiles stay.
                        had = {tile for layer, tile in old if layer in PITCHED}
                        new = [(layer, tile) for layer, tile in new if layer not in PITCHED or tile not in had]
                        channels -= PITCHED
                        # ...and a cap laid later goes under the slope already there, as within
                        # one building (buildroofs.upper_layers): a house's gable cap on the
                        # first column of the lower roof next door was drawn over that roof's
                        # slope, the cap's teeth up through it (KnoxMap UK, building 1856's cap on
                        # 1857's roof, 2026-11-15).
                        later_caps = [item for item in new if item[0] == "roof_cap"]
                        first = next((i for i, (layer, _t) in enumerate(old) if layer == "roof"), None)
                        if later_caps and first is not None:
                            new = [item for item in new if item[0] != "roof_cap"]
                            old = old[:first] + later_caps + old[first:]
                    replaced = set().union(*(WALL_REPLACES.get(c, {c}) for c in channels)) if channels else set()
                    # An earlier wall survives a later lot's prop on its square, but a later
                    # lot's own wall replaces it, as WorldEd does where two buildings overlap.
                    walled = any(_structure(tile) for _, tile in new)
                    keep = [(layer, tile) for layer, tile in old
                            if layer not in replaced or (_structure(tile) and not walled)]
                    world[pos] = keep + [item for item in new if item not in keep]
    out = {}
    for pos, items in world.items():
        tiles = [tile for _, tile in items]
        if any(_structure(t) for t in tiles):
            tiles = [t for t in tiles if not _yields(t)]
        if tiles:
            out[pos] = tiles
    return out


# KnoxMap UK ED34 (doorsteps_uk.py): their channels in level_layers
ED34_PATH_SHEETS = ("floors_path_uk_01_",)
# KnoxMap UK H1 (fronts_uk.py): the front things in the doorsteps' channel too (a mat, a pot, a bin
# laid on a square the house's lot has its wall on leaves the house's own painted tiles be; the
# dustbin's name starts the back gardens' hutch and bunker pieces' too, garden_uk_01_40-47: no harm)
ED34_DOORSTEP_SHEETS = ("doorsteps_uk_01_", "doorsteps_uk_02_", "floors_rugs_01_56", "floors_rugs_01_57",
                        "floors_rugs_01_58", "floors_rugs_01_59") + tuple(
    f"garden_uk_01_{k}" for k in (4, 8, 9, 10, 11))
# SR7 (2026-11-17): the house porches and canopies (regional_uk.HOUSE_PORCH_SHEET) stand in front of
# their door: laid after the openings, else the door and its frame hid a porch_30s pier and half its
# gable (and a canopy's near bracket)
PORCH_SHEETS = ("doorways_uk_02_",)


# KnoxMap UK ED5 (tbx._ed5_paint; a chimney dish in the chimneys' lots): its channel in level_layers,
# after the windows (a window box stands in front of its window's foot)
ED5_SHEETS = ("wall_details_uk_02_",
              # a block's balconies and Juliet guards stand in front of their windows too
              "fixtures_balconies_uk_01_",
              "fixtures_balconies_uk_03_",          # solid-fronted balconies (period blocks)
              "fixtures_balconies_uk_02_",          # solid balconies, decks, door-height Juliets
              "fixtures_balconies_walk_uk_01_",     # walkable balconies' pieces and rails
              # real outside stairs: the walkways' pieces and the stair designs' art, drawn after the
              # openings (a walkway piece stands in front of the flat's door); _03 the mirrored towers
              "fixtures_stairs_uk_01_", "fixtures_stairs_uk_02_", "fixtures_stairs_uk_03_",
              # bay towers, turret, corners, stair window (over their windows), and the galleries
              "fixtures_flatart_uk_01_", "fixtures_balconies_uk_04_",
              "fixtures_slab_uk_01_",               # recessed balconies, drawn after the doors
              "fixtures_recess_uk_01_")             # recessed balconies' fronts and far balconies, after the doors
WALK_FLOOR_TILE = "invisible_01_0"                  # regional_uk.WALK_FLOOR, as the lots name it
