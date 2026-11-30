"""Fit-outs for the rooms of small English trades: a pub's bars and lounges, a fish and chip
shop's front shop and back room, a corner shop's floor and stock room - their counters,
tills and furniture laid by rules, as superstore_uk lays a superstore's.

fit(plan, idx, kind, front, variant) fits one room of a Build Plan in place, after Build's
furnishing: Build's standing pieces in the room go, its wall pieces stay, and the room keeps
one light switch, by its main door; the room takes its trade's walls and floor (ROOM_WALLS,
PUB_FLOORS: tbx.py writes a room's `interior_wall` and `landmark_floor`). problems() checks a
fitted room as superstore_uk.unreachable checks a store. fit_building() fits a ground floor
by its uses (Build's, uses.py: a pub, fish and chips, a convenience store or newsagent) and
its rooms' kinds: Build calls it for a UK map's buildings (build._make_one), the room
solver's and its own alike.

In a room's frame (interiors.Frame: `a` along a wall, `d` in from it, d = 0 against it):

    pub bar      d 0     the bar back (bottle shelves, coolers) on the wall the counter backs
                 d 1     the staff strip (a square deep), a door from the cellar or kitchen
                         opening into it where one can
                 d 2     the counter, handpulls or fonts and the till on it, a flap at one end,
                         a return closing the strip at an open end; turned down a side wall
                         as an L where the run is short, or an island where no wall takes it
                 d 3     the row to stand at it (a stool every other square)
                 floor   a walkway from each door to the counter and every other door; then
                         settles or benches on the outside walls with a table each, the
                         inglenook (inn) or the pool table, fruit machine, dartboard and TV
                         (estate), and tables with chairs over what is left
    lounge       the walkway, benches along the walls, tables on a grid: no counter
    chippy       from the back wall: a worktop, the staff strip (the fryer's side), the
                 range-counter across the shop (end_l, the pans, end_r as the customers see
                 it, then the till section at the shop door's end), the queue to the front
                 with its rail; the menu and fly killer on the walls. A room too narrow for
                 a range of two squares and its till takes a counter along a side wall
                 (notes["fallback"])
    chippy_back  prep and storage round its walls: the potato rumbler, sacks, sinks, fridges
    corner_shop  the till counter down the side wall by the door (the cigarette gantry's run
                 behind it, the papers' racks in the window by it), magazines and
                 shelves on the other walls, drinks fridges on the back wall, short aisles
                 along the long axis with a walk round them
    stock_room   racks and crates round its walls

Every placement on the floor is kept only if the room stays sound (Fit.sound): its doors
joined, every piece with a free square beside it the walk reaches, the staff strip and the
walkway reached.

The new art (asset_creator/commercial_kit/built: pub_decor.json, chippy.json,
corner_shop.json) is registered as roles (register); where a kit is not built, or with
KNOXMAP_FITOUT_ART=0, each role is the game's own piece (VANILLA_PUB for the pub's parts:
the vanilla tile each was drawn to stand in for; FALLBACK for the shops').
"""
from __future__ import annotations

import collections
import json
import os

# ---- tables -------------------------------------------------------------------

OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
STEP = {"N": (0, -1), "S": (0, 1), "W": (-1, 0), "E": (1, 0)}

# A ground floor's trade by its uses (Build's (front room, back room), uses.py): a pub's
# (amenity=pub, bar), a fish and chip shop's (cuisine=fish_and_chips: KITCHEN_BY_CUISINE's
# seafood kitchen), a corner shop's (shop=convenience, newsagent, kiosk, tobacco).
TRADE_OF_USE = {("bar", None): "pub", (None, "seafoodkitchen"): "chippy", ("conveniencestore", None): "corner",
                ("grocery", None): "grocer"}
# Each trade's rooms by kind -> their fit (the front shop: the biggest of its kind with a
# street door; the other rooms of that kind as listed)
FITS_OF = {"chippy": {"restaurantdining": "chippy", "seafoodkitchen": "chippy_back",
                      "restaurantkitchen": "chippy_back"},
           "corner": {"conveniencestore": "corner_shop", "storage": "stock_room"},
           # a small supermarket (shop=supermarket, convenience chains: uses.py grocery) under
           # superstore_uk's size, fitted as a big corner shop where it is BIG_SHOP or more
           "grocer": {"grocery": "corner_shop", "grocerystorage": "stock_room", "storage": "stock_room"},
           "pub": {"restaurantdining": "dining"}}
# rooms behind the counter: a door from one of these is the staff's
BACK_ROOMS = {"barstorage", "restaurantkitchen", "kitchen", "seafoodkitchen", "storage", "office"}

# The pub's parts (asset_creator/commercial_kit/pub_decor.py), by the pub's kind
PUB = {"counter": {"inn": "uk_pub_inn_counter", "estate": "uk_pub_estate_counter"},
       "taps": {"inn": "uk_pub_handpulls", "estate": "uk_pub_keg_font"},
       "bar_back": {"inn": "uk_pub_inn_bar_back", "estate": "uk_pub_estate_bar_back"},
       "wall_seat": {"inn": "uk_pub_settle", "estate": "uk_pub_vinyl_bench"},
       "bench": {"inn": "uk_pub_inn_banquette", "estate": "uk_pub_vinyl_bench"},
       "table": {"inn": "uk_pub_inn_table", "estate": "uk_pub_estate_table"},
       "wall_art": {"inn": "uk_pub_hunting_prints", "estate": "uk_pub_wall_tv"}}
# Each pub part as the game's own tiles (the "like" pub_decor.py drew it to stand in for),
# in catalog.FURNITURE's form: the key the wall a piece has its back to.
_BAR, _REC = "location_restaurant_bar_01_", "recreational_01_"
VANILLA_PUB = {
    "inn_counter": {"S": {"0,0": _BAR + "17"}, "E": {"0,0": _BAR + "19"}, "N": {"0,0": _BAR + "21"},
                    "W": {"0,0": _BAR + "23"}},
    "estate_counter": {"S": {"0,0": _BAR + "1"}, "E": {"0,0": _BAR + "3"}, "N": {"0,0": _BAR + "5"},
                       "W": {"0,0": _BAR + "7"}},
    "handpulls": {"E": {"0,0": _BAR + "32"}, "S": {"0,0": _BAR + "33"}, "W": {"0,0": _BAR + "34"},
                  "N": {"0,0": _BAR + "35"}},
    "inn_bar_back": {"N": {"0,0": _BAR + "30"}, "W": {"0,0": _BAR + "38"}},
    "estate_bar_back": {"N": {"0,0": "appliances_refrigeration_01_22"}, "W": {"0,0": "appliances_refrigeration_01_23"}},
    "settle": {"N": {"0,0": _BAR + "14", "1,0": _BAR + "15"}, "W": {"0,0": _BAR + "13", "0,1": _BAR + "12"}},
    "inn_table": {"N": {"0,0": "furniture_tables_high_01_23"}, "W": {"0,0": "furniture_tables_high_01_23"}},
    "inglenook": {"N": {"0,0": "fixtures_fireplaces_01_2"}, "W": {"0,0": "fixtures_fireplaces_01_3"}},
    "hunting_prints": {"N": {"0,0": "walls_decoration_01_35"}, "W": {"0,0": "walls_decoration_01_34"}},
    "fruit_machine": {"N": {"0,0": _REC + "16"}, "W": {"0,0": _REC + "17"}, "E": {"0,0": _REC + "18"},
                      "S": {"0,0": _REC + "19"}},
    "pool_table": {"N": {"0,0": _REC + "2", "1,0": _REC + "3"}, "W": {"0,0": _REC + "7", "0,1": _REC + "6"}},
    "dartboard": {"N": {"0,0": "walls_decoration_01_35"}, "W": {"0,0": "walls_decoration_01_34"}},
    "wall_tv": {"N": {"0,0": "appliances_television_01_1"}, "W": {"0,0": "appliances_television_01_0"}},
}
VANILLA_PUB["keg_font"] = VANILLA_PUB["handpulls"]
VANILLA_PUB["inn_banquette"] = VANILLA_PUB["vinyl_bench"] = VANILLA_PUB["settle"]
VANILLA_PUB["estate_table"] = VANILLA_PUB["inn_table"]
# hung on a wall, not standing on the floor
WALL_PIECES = {"uk_pub_hunting_prints", "uk_pub_horse_brasses", "uk_pub_dartboard", "uk_pub_wall_tv",
               "uk_chippy_menu", "uk_chippy_chalkboard", "uk_fly_killer", "uk_slatwall", "uk_slatwall_bare"}
# The chippy's range-counter (chippy.json rooms.restaurantdining.range): its ends as the
# customers see it, the middle pieces in turn, the till section at one end (the till next to
# the range); the small counter a room too narrow for one takes along a wall
RANGE = {"end_l": "uk_range_end_l", "end_r": "uk_range_end_r",
         "middle": ["uk_range_scuttle", "uk_range_pan", "uk_range_pan_open", "uk_range_pan"],
         "till": "uk_range_counter_till", "counter": "uk_range_counter"}
RANGE_MIN, RANGE_MAX = 2, 6      # squares of range (its two ends at least)
SMALL_COUNTER = "uk_chippy_counter"
# The corner shop's gantry run (corner_shop.json rooms.conveniencestore.gantry_run)
GANTRY = {"end_l": "uk_cigarette_gantry_end_l", "middle": "uk_cigarette_gantry_plain",
          "end_r": "uk_cigarette_gantry_end_r", "one": "uk_cigarette_gantry"}
# The shops' roles where their kit is not built: the game's nearest piece (None: left out)
FALLBACK = {"uk_range_end_l": "counter_2", "uk_range_end_r": "counter_2", "uk_range_scuttle": "griddle",
            "uk_range_pan": "fryer", "uk_range_pan_open": "fryer", "uk_range_counter": "counter_2",
            "uk_range_counter_till": "shop_counter",
            "uk_chippy_counter": "counter_2", "uk_chippy_counter_condiments": "counter_2",
            "uk_chippy_counter_till": "shop_counter",
            "uk_queue_rail": None, "uk_potato_peeler": "counter_2", "uk_potato_sacks": "crate",
            "uk_chippy_menu": None, "uk_chippy_chalkboard": None, "uk_fly_killer": None,
            "uk_news_rack": "shop_bin", "uk_magazine_shelf": "shop_shelf_white", "uk_sweets_counter": "shop_counter",
            "uk_sweets_counter_till": "shop_counter", "uk_cigarette_gantry": "shelf_1",
            "uk_cigarette_gantry_end_l": "shelf_1", "uk_cigarette_gantry_end_r": "shelf_1",
            "uk_cigarette_gantry_plain": "shelf_1", "uk_slatwall": None,
            "uk_drinks_fridge": "shop_fridge", "uk_ice_cream_freezer": "shop_freezer",
            "uk_bread_trays": "crate", "uk_milk_crates": "crate"}
# a till: a counter with its till drawn on, or the game's register stood on a counter
TILLS = {"register", "uk_chippy_counter_till", "uk_range_counter_till", "uk_sweets_counter_till"}
# what stands on a counter (its square stays the counter's)
ON_TOP = {"register", "uk_pub_handpulls", "uk_pub_keg_font"}
COUNTERS = {"uk_pub_inn_counter", "uk_pub_estate_counter", "uk_chippy_counter", "uk_chippy_counter_condiments",
            "uk_chippy_counter_till", "uk_range_end_l", "uk_range_end_r", "uk_range_scuttle", "uk_range_pan",
            "uk_range_pan_open", "uk_range_counter", "uk_range_counter_till", "uk_sweets_counter",
            "uk_sweets_counter_till", "counter_2", "counter_4", "shop_counter", "hot_counter", "fryer", "griddle"}
# tall pieces: not in front of a window
TALL = {"uk_pub_inn_bar_back", "uk_pub_estate_bar_back", "shop_fridge", "shop_fridge_white", "fridge",
        "uk_drinks_fridge", "uk_cigarette_gantry", "uk_cigarette_gantry_end_l", "uk_cigarette_gantry_end_r",
        "uk_cigarette_gantry_plain", "shop_shelf", "shop_shelf_white", "uk_magazine_shelf",
        "metal_rack", "shelf_1", "uk_pub_fruit_machine"}

# Each fitted room's walls (the kits' interior wall sets: pub_decor.json "walls",
# chippy.json / corner_shop.json "wall_sets"), by the trade and the room's fit; where there
# are two, the room's number picks one. Their own skirting and dado: no trim.
ROOM_WALLS = {("inn", "bar"): ["inn_dado_flock_red"], ("inn", "lounge"): ["inn_dado_flock_green", "inn_oak_full"],
              ("inn", "dining"): ["inn_dado_anaglypta"],
              ("estate", "bar"): ["estate_dado_laminate"],
              ("estate", "lounge"): ["estate_artex_magnolia", "estate_artex_peach"],
              ("estate", "dining"): ["estate_artex_magnolia"],
              ("estate", "toilets"): ["estate_tiled"], ("estate", "cellar"): ["estate_tiled"],
              ("chippy", "chippy"): ["chippy_white", "chippy_cream"], ("chippy", "chippy_back"): ["kitchen_white"],
              ("corner", "corner_shop"): ["shop_magnolia"]}
# a pub's other rooms by kind, for their walls
PUB_ROOMS = {"bathroom": "toilets", "barstorage": "cellar"}
# a pub's bar floors (pub_decor.json parts: floor tiles)
PUB_FLOORS = {"inn": "inn_carpet", "estate": "estate_lino"}

# The bar: (squares deep the room must be from the counter's wall, a bar back behind the
# staff strip), deepest first. A shallow bar has its counter one strip off the wall.
BAR_MODES = ((6, True), (4, False))
COUNTER_MIN = 3         # squares of counter a run needs (with its flap: one more)
COUNTER_MAX = 8         # squares of counter in one run
L_BELOW = 6             # a run shorter than this turns down a side wall (an L) where it can
LEG = 3                 # squares of the L's leg
ISLAND = (5, 3)         # an island bar's squares (along, across: counter, staff, counter)
TAPS_EVERY = 2          # a handpull or font every other square of counter
STOOLS_EVERY = 2
TABLE_PITCH = (4, 2)    # a table set every 4 squares along its line, every 2 across
POOL_CLEAR = (3, 4)     # the pool table's squares and room to play round it
DART_LANE = 3           # squares kept clear in front of the dartboard
# A table and two chairs, along x or along y: (role, dx, dy, orient); "table" the pub's own
TABLE_SETS = ([("table", 1, 0, "N"), ("chair", 0, 0, "W"), ("chair", 2, 0, "E")],
              [("table", 0, 1, "N"), ("chair", 0, 0, "N"), ("chair", 0, 2, "S")])
WALL_SEATS = 4          # settles or benches (each with its table) a room takes at most

CHIPPY_BACK_WALL = ["counter_2", "kitchen_sink_steel", "counter_2"]   # the wrapping worktop behind the staff
CHIPPY_KIT = ["uk_potato_peeler", "uk_potato_sacks", "kitchen_sink_steel", "counter_2", "fridge",
              "shop_freezer", "counter_2", "uk_potato_sacks"]
QUEUE_RAIL_MAX = 4
FLOOR_ROWS = 3          # squares of floor a bar's counter faces (through an opened wall too)...
FLOOR_MIN = 2           # ...or at least, in a pub with no other bar across the wall to open onto
SHOP_COUNTER_RUN = 3    # the corner shop's till counter, squares
SHOP_WALL = ["shop_shelf", "shop_shelf_white"]
SHOP_RUN = ["shop_shelf", "shop_shelf_white", "shop_shelf"]
SHOP_PAPERS = 2         # the papers' racks in the window
# A shop of BIG_SHOP squares or more is a small supermarket: superstore_uk's aisle runs over its
# floor, and a second till by the door where its front is SECOND_TILL_FRONT long or its floor
# SECOND_TILL_M2
BIG_SHOP = 140
SECOND_TILL_FRONT, SECOND_TILL_M2 = 16, 250
BIG_AISLES = ["shop_shelf", "shop_shelf_white", "shop_shelf", "shop_fridge_white"]
BIG_BLOCKS, BIG_BLOCK_MIN = 3, 24      # the floor's blocks the runs go over (biggest first), squares
STOCK_KIT = ["metal_rack", "uk_bread_trays", "metal_rack", "uk_milk_crates", "shelf_1", "crate"]

_ART = []
_WALLS = {}
_KITS = {}


# ---- the art ------------------------------------------------------------------

def _kit(name: str) -> dict:
    """A built kit's json ({} where it is not built), read once."""
    if name not in _KITS:
        from ukdirs import assets
        path = assets("commercial_kit", "built", name) or ""
        try:
            with open(path, encoding="utf-8") as f:
                _KITS[name] = json.load(f)
        except (OSError, ValueError):
            _KITS[name] = {}
    return _KITS[name]


def _pub_part(sprites: dict) -> dict:
    """A pub_decor.json part (keys a facing - the way its front looks - or x_k / y_k, the
    squares of a two-square piece, or "all") in catalog.FURNITURE's form."""
    if "all" in sprites:
        return {o: {"0,0": sprites["all"]} for o in "NWSE"}
    if "x_0" in sprites:
        return {"N": {"0,0": sprites["x_0"], "1,0": sprites["x_1"]},
                "W": {"0,0": sprites["y_0"], "0,1": sprites["y_1"]}}
    return {OPPOSITE[f]: {"0,0": t} for f, t in sprites.items() if f in OPPOSITE}


def art() -> bool:
    """The new art's roles where it is built (KNOXMAP_FITOUT_ART=0: the game's tiles only)."""
    return os.environ.get("KNOXMAP_FITOUT_ART", "1") != "0"


def register() -> None:
    """The kits' roles into Build's catalog (in each worker too): uk_pub_<part> from
    pub_decor.json, or the game's tiles (VANILLA_PUB) without it; the chippy's and corner
    shop's roles as their json gives them (FALLBACK stands in for a missing one)."""
    from . import catalog as C
    if _ART:
        return
    _ART.append(True)
    parts = (_kit("pub_decor.json").get("parts") or {}) if art() else {}
    for part, tiles in VANILLA_PUB.items():
        role = f"uk_pub_{part}"
        C.FURNITURE.setdefault(role, _pub_part(parts[part]) if part in parts else tiles)
    for kit in ("chippy.json", "corner_shop.json"):
        for role, tiles in ((_kit(kit).get("furniture") or {}) if art() else {}).items():
            C.FURNITURE.setdefault(role, tiles)
    for role in WALL_PIECES:
        if role in C.FURNITURE:
            C.FURNITURE_LAYERS.setdefault(role, "WallFurniture")


def _padded(tile: str) -> str:
    """A tile name with its number padded to three digits, as BuildingEd writes them."""
    head, _, n = tile.rpartition("_")
    return f"{head}_{int(n):03d}" if n.isdigit() else tile


def wall_entry(name: str) -> dict | None:
    """A kit's interior wall set by name, as a tbx tile entry (None where it is not built)."""
    if not art():
        return None
    if not _WALLS:
        sets = dict((_kit("pub_decor.json").get("walls") or {}))
        for kit in ("chippy.json", "corner_shop.json"):
            sets.update(_kit(kit).get("wall_sets") or {})
        _WALLS.update({k: {"category": "interior_walls",
                           "tiles": {e: _padded(t) for e, t in v["tiles"].items()}} for k, v in sets.items()})
        _WALLS.setdefault(None, None)
    return _WALLS.get(name)


def floor_tile(part: str) -> str | None:
    """A pub_decor.json floor part's tile (its "all"), padded (None where it is not built)."""
    tiles = ((_kit("pub_decor.json").get("parts") or {}).get(part) or {}) if art() else {}
    return _padded(tiles["all"]) if tiles.get("all") else None


def role(name: str | None) -> str | None:
    """The role laid for `name`: itself where the catalog has it, else its FALLBACK."""
    from . import catalog as C
    if name is None or name in C.FURNITURE:
        return name
    alt = FALLBACK.get(name)
    return alt if alt in C.FURNITURE else None


# ---- a room being fitted --------------------------------------------------------

class Fit:
    """One room of a plan, as it is fitted: its squares, its doors, what is kept clear
    (`taken`), what stands where (`solid`), the wall edges hung, and the squares that must
    stay reachable (the staff strip, the walkway: `must`)."""

    def __init__(self, plan, idx: int):
        from . import catalog as C
        from . import layout as L
        self.C, self.L = C, L
        self.plan, self.idx = plan, idx
        g = plan.grid
        self.h, self.w = len(g), len(g[0])
        self.cells = {(x, y) for y, row in enumerate(g) for x, v in enumerate(row) if v == idx}
        self.passes = set(plan.doors) | set(plan.open_edge)
        self.blocked_edges = self.passes | set(plan.windows) | set(getattr(plan, "shop_front", None) or ())
        # each door into the room: (its edge, its square in the room, the square past it, the room beyond)
        self.doors = []
        for e in sorted(set(plan.doors) | set(plan.open_edge)):
            x, y, d = e
            a, b = ((x - 1, y), (x, y)) if d == "W" else ((x, y - 1), (x, y))
            for inside, outside in ((a, b), (b, a)):
                if inside in self.cells and outside not in self.cells:
                    nxt = (2 * inside[0] - outside[0], 2 * inside[1] - outside[1])
                    self.doors.append((e, inside, nxt, self.room(outside)))
        self.taken, self.must, self.hung, self.door_keep = set(), set(), set(), set()
        # the square inside each window: Build's _clear_the_way keeps it reachable (only what
        # may stand under a window - a counter, a table, a bed - stays on it)
        self.at_window = {c for x, y, d in plan.windows
                          for c in (((x - 1, y), (x, y)) if d == "W" else ((x, y - 1), (x, y))) if c in self.cells}
        self.solid = {}
        self.pieces = []            # this fit's own pieces (indices into plan.furniture are not kept)
        self.notes = {}

    # -- squares --
    def room(self, c) -> int:
        x, y = c
        return self.plan.grid[y][x] if 0 <= x < self.w and 0 <= y < self.h else 0

    def wall(self, c, side) -> bool:
        """A wall on this side of c (no door or open edge in it)."""
        dx, dy = STEP[side]
        return c in self.cells and (c[0] + dx, c[1] + dy) not in self.cells \
            and _edge(*c, side) not in self.passes

    def edge_of(self, c, side) -> bool:
        """c on the room's edge on this side: a wall, or a door in it (not an open edge)."""
        dx, dy = STEP[side]
        return c in self.cells and (c[0] + dx, c[1] + dy) not in self.cells \
            and _edge(*c, side) not in self.plan.open_edge

    def plain(self, c, side) -> bool:
        """A wall with nothing in it (no window or shop front) and nothing hung on it."""
        e = _edge(*c, side)
        return self.wall(c, side) and e not in self.blocked_edges and e not in self.hung

    def outer(self, c, side) -> bool:
        dx, dy = STEP[side]
        return self.wall(c, side) and self.room((c[0] + dx, c[1] + dy)) == 0

    def free(self, c) -> bool:
        return c in self.cells and c not in self.taken and c not in self.solid

    # -- pieces --
    def cells_of(self, role_, x, y, o):
        return self.L._cells_for(role_, x, y, o)

    def put(self, name, x, y, side, check=True, tall_ok=False):
        """Stand `name` (its role: role()) at (x, y) with its back to `side`: its squares free
        and in the room, not tall in front of a window, the room still sound (check)."""
        r = role(name)
        if r is None:
            return None
        o = self.L._facing(r, side)
        cs = self.cells_of(r, x, y, o)
        if not all(self.free(c) for c in cs):
            return None
        if r in TALL and not tall_ok and any(_edge(*c, side) in self.blocked_edges - self.passes for c in cs):
            return None
        if any(c in self.at_window for c in cs) and not self.L._under_a_window(r):
            return None
        piece = (r, x, y, o)
        self.plan.furniture.append(piece)
        for c in cs:
            self.solid[c] = piece
        self.pieces.append(piece)
        if check and not self.sound():
            self.take_out(piece)
            return None
        return piece

    def top(self, name, c, side):
        """A piece on a counter's square (the till, a handpull)."""
        r = role(name)
        if r is None:
            return None
        piece = (r, c[0], c[1], self.L._facing(r, side))
        self.plan.furniture.append(piece)
        self.pieces.append(piece)
        return piece

    def hang(self, name, c, side):
        """A wall piece on c's `side` wall (one the role has a sprite for)."""
        r = role(name)
        if r is None or side not in self.C.FURNITURE[r]:
            return None
        cs = self.cells_of(r, c[0], c[1], side)
        if not all(self.plain(q, side) for q in cs):
            return None
        piece = (r, c[0], c[1], side)
        self.plan.furniture.append(piece)
        self.pieces.append(piece)
        self.hung |= {_edge(*q, side) for q in cs}
        return piece

    def take_out(self, piece):
        self.plan.furniture.remove(piece)
        self.pieces.remove(piece)
        for c in [c for c, p in self.solid.items() if p is piece]:
            del self.solid[c]

    def snapshot(self):
        return (list(self.plan.furniture), dict(self.solid), set(self.taken), set(self.must), set(self.hung),
                list(self.pieces), dict(self.notes))

    def restore(self, snap):
        furniture, solid, taken, must, hung, pieces, notes = snap
        self.plan.furniture[:] = furniture
        self.solid, self.taken, self.must, self.hung = dict(solid), set(taken), set(must), set(hung)
        self.pieces, self.notes = list(pieces), dict(notes)

    # -- the walk --
    def reach(self, start=None) -> set:
        """The squares a walk reaches from the room's first door (or `start`), round the pieces."""
        starts = [start] if start else [d[1] for d in self.doors][:1] or sorted(self.cells)[:1]
        seen, todo = set(), [c for c in starts if c not in self.solid]
        while todo:
            c = todo.pop()
            if c in seen or c not in self.cells or c in self.solid:
                continue
            seen.add(c)
            todo += [(c[0] + dx, c[1] + dy) for dx, dy in STEP.values()]
        return seen

    def sound(self) -> bool:
        """Every door joined to the others - but a door from the rooms behind, which may open
        onto a staff strip of its own (a narrow chippy's) -, every piece beside a square the walk
        from a door reaches, the staff strip and the walkway reached."""
        back = [d[1] for d in self.doors if _from_back(self.plan, d[3])]
        front = [d[1] for d in self.doors if d[1] not in back]
        seen = self.reach(front[0]) if front else self.reach()
        if any(c not in seen for c in front):
            return False
        for c in back:
            if c not in seen:
                if c not in self.must:
                    return False        # (only a door onto the staff's strip may stand apart)
                seen |= self.reach(c)
        if not self.must <= seen:
            return False
        by_piece = collections.defaultdict(list)
        for c, p in self.solid.items():
            by_piece[id(p)].append(c)
        return all(any((c[0] + dx, c[1] + dy) in seen for c in cs for dx, dy in STEP.values())
                   for cs in by_piece.values())

    def way(self, starts, goals) -> list:
        """The shortest walk from any of `starts` to any of `goals` round the pieces, kept
        clear (and reachable) from here on."""
        goals = set(goals)
        prev, todo = {s: None for s in starts if s in self.cells and s not in self.solid}, collections.deque()
        todo.extend(prev)
        while todo:
            c = todo.popleft()
            if c in goals:
                path = []
                while c is not None:
                    path.append(c)
                    c = prev[c]
                self.taken.update(path)
                self.must.update(path)
                return path
            for dx, dy in STEP.values():
                n = (c[0] + dx, c[1] + dy)
                if n in self.cells and n not in self.solid and n not in prev:
                    prev[n] = c
                    todo.append(n)
        return []


def _edge(x, y, side):
    return {"N": (x, y, "N"), "W": (x, y, "W"), "S": (x, y + 1, "N"), "E": (x + 1, y, "W")}[side]


def _frame(cells, side):
    """The room's frame with d = 0 the row against `side`."""
    from . import interiors as I
    return I.Frame(cells, side)


# ---- the fit --------------------------------------------------------------------

def fit(plan, idx: int, kind: str, front: str | None = None, variant: str | None = None,
        trade: str | None = None, floor_rows: int = FLOOR_ROWS, walls: bool = True) -> dict:
    """Fit room `idx` of `plan` as `kind` (bar, lounge, dining, chippy, chippy_back,
    corner_shop, stock_room), its shop front on `front` (None: the side with its street
    door), a pub's `variant` inn or estate; its walls and floor its trade's (ROOM_WALLS: the
    pub's variant for a pub's rooms, else `trade`: chippy, corner). In place; returns what was
    laid out (notes: the counter's squares, the staff strip, the walkway...)."""
    from . import interiors as I
    register()
    f = Fit(plan, idx)
    if not f.cells:
        return {}
    f.floor_rows = floor_rows
    front = front or I._front_side(plan, idx, f.cells, None)
    variant = variant or "inn"
    # Build's standing pieces and switches out of the room; its other wall pieces stay
    plan.furniture[:] = [p for p in plan.furniture
                         if not ((p[1], p[2]) in f.cells and (p[0] == f.L.SWITCH or f.C.FURNITURE_LAYERS.get(
                             p[0], "Furniture") == "Furniture"))]
    for p in plan.furniture:
        if (p[1], p[2]) in f.cells and p[3] in STEP and f.C.FURNITURE_LAYERS.get(p[0]) == "WallFurniture":
            f.hung.add(_edge(p[1], p[2], p[3]))
    for e, inside, nxt, beyond in f.doors:      # each doorway two squares in (from the back, an opened wall: one)
        f.taken.add(inside)
        f.door_keep.add(inside)
        if nxt in f.cells and not _from_back(plan, beyond) and e not in plan.open_edge:
            f.taken.add(nxt)
            f.door_keep.add(nxt)
    FITS[kind](f, front, variant)
    if "switch" not in f.notes:
        _switch(f)
    f.notes["kind"] = kind
    if walls:
        dress(plan, idx, variant if kind in PUB_FITS else trade, kind)
    return f.notes


def dress(plan, idx: int, trade: str | None, kind: str) -> None:
    """A room's walls (ROOM_WALLS) and, a pub's bar, its floor (PUB_FLOORS), where the kit has
    them: the room's `interior_wall` (a tile entry; tbx.py writes it with no trim) and
    `landmark_floor`."""
    room = plan.rooms[idx - 1]
    names = ROOM_WALLS.get((trade, kind)) or []
    entry = wall_entry(names[idx % len(names)]) if names else None
    if entry:
        room.interior_wall = entry
    floor = floor_tile(PUB_FLOORS[trade]) if kind in ("bar", "lounge") and trade in PUB_FLOORS else None
    if floor:
        room.landmark_floor = floor


def _from_back(plan, idx) -> bool:
    return bool(idx) and plan.rooms[idx - 1].kind in BACK_ROOMS


def trade_of(uses) -> str | None:
    """A ground floor's trade by its uses (TRADE_OF_USE): pub, chippy, corner or None."""
    for front, back in (tuple(u)[:2] for u in uses or ()):
        for (f, b), trade in TRADE_OF_USE.items():
            if (f is None or f == front) and (b is None or b == back):
                return trade
    return None


def fit_building(plan, front: str | None, variant: str | None = None, uses=None, shop_unit: bool = True,
                 landmark: bool = False) -> dict:
    """A ground floor fitted by its trade - its uses' (trade_of), or with no uses given its
    rooms' kinds - and its rooms' kinds: a pub's counter in its biggest bar (the bigger first,
    a street door breaking a tie) that takes one, its other bars lounges, a dining room its
    dining room, its toilets and cellar dressed; a chippy's front shop (its biggest dining
    room with a street door) and its kitchens; a corner shop and its stock rooms, a small
    supermarket (a grocer of BIG_SHOP or more) as a big one. Where no bar takes a counter
    facing its floor, bars side by side are opened onto each other (open_bars) and tried
    again. shop_unit False: a unit of a building whose shop is another unit (shop_unit_of):
    a pub's bars are lounges, any other trade's rooms stay as Build left them. landmark: a
    listed building laid out to its own description (landmark_uk.dress): only the rooms it
    calls bar are fitted (the counter in the biggest that takes one, the others lounges),
    its own walls and floors kept, its other rooms left as described.
    {room index: fit kind}."""
    present = {v for row in plan.grid for v in row if v}
    kinds = {i: r.kind for i, r in enumerate(plan.rooms, 1) if i in present}
    if uses is None:
        trade = ("pub" if "bar" in kinds.values() else
                 "chippy" if "seafoodkitchen" in kinds.values() and "restaurantdining" in kinds.values() else
                 "corner" if "conveniencestore" in kinds.values() else None)
    else:
        trade = trade_of(uses) or ("pub" if "bar" in kinds.values() else None)
    if trade is None or (not shop_unit and trade != "pub"):
        return {}
    variant = variant or "inn"
    area = collections.Counter(v for row in plan.grid for v in row if v)
    outside = {i for i in kinds if any(d[3] == 0 for d in Fit(plan, i).doors)}

    def biggest(kind):
        return sorted((i for i, k in kinds.items() if k == kind), key=lambda i: (-area[i], i not in outside, i))
    done = {}
    if trade == "pub":
        # the counter facing FLOOR_ROWS of its bar's floor; else, bars side by side opened onto
        # each other, facing that; else (a one-bar pub too shallow) facing FLOOR_MIN
        for attempt, rows in enumerate((FLOOR_ROWS, FLOOR_ROWS, FLOOR_MIN) if shop_unit else ()):
            walls = (set(plan.open_edge), list(plan.doors))
            if attempt == 1 and (landmark or not open_bars(plan, biggest("bar"))):
                continue
            for i in biggest("bar"):
                before = list(plan.furniture)
                if fit(plan, i, "bar", front, variant, floor_rows=rows, walls=not landmark).get("counter"):
                    done[i] = "bar"
                    break
                plan.furniture[:] = before
            if done:
                break
            if attempt == 1:
                plan.open_edge, plan.doors = walls       # (opened for nothing: shut again)
        for i in biggest("bar"):
            if i not in done:
                fit(plan, i, "lounge", front, variant, walls=not landmark)
                done[i] = "lounge"
        if landmark:
            return done
        for i, k in kinds.items():
            if k in PUB_ROOMS:
                dress(plan, i, variant, PUB_ROOMS[k])
    main = {"chippy": "restaurantdining", "corner": "conveniencestore", "grocer": "grocery"}.get(trade)
    shops = sorted(biggest(main), key=lambda i: i not in outside) if main else []
    if trade == "grocer" and (not shops or area[shops[0]] < BIG_SHOP):
        return {}
    for i, k in kinds.items():
        what = FITS_OF.get(trade, {}).get(k)
        if i in done or not what:
            continue
        if k == main and i != shops[0]:
            continue                    # (one front shop)
        if what == "stock_room" and i in outside:
            continue
        fit(plan, i, what, front, variant, "corner" if trade == "grocer" else trade)
        done[i] = what
    return done


_UNITS = {}


def shop_unit_of(buildings: dict) -> set:
    """The parts of split buildings that are a shop. A building's parts are its own entry and
    its units and pieces (the regional step's `<id>u<n>`, `<id>p<n>`). Of the parts of one
    trade (`trade`, else the fascia's sign, else "pub" for a pub's: `pub_kind`) with a fascia
    or a shop front, the one with the fascia, else the first; a part with a front and no
    trade named; where no part of a building has a front, its first unit (else itself). A
    part that is none of these is another's back rooms (fit_building shop_unit)."""
    import re
    best, fronted, first, split = {}, set(), {}, set()
    for k, e in buildings.items():
        m = re.match(r"^(\d+)(?:[up](\d+))?$", str(k))
        if not m:
            continue
        e = e or {}
        parent = m.group(1)
        n = int(m.group(2)) if m.group(2) is not None else -1          # (the building's own entry first)
        if n >= 0:
            split.add(parent)
        key = (n < 0, n)                                               # (a unit before the building's own entry)
        if parent not in first or key < first[parent][0]:
            first[parent] = (key, str(k))
        if e.get("fascia") or e.get("uk_front"):
            fronted.add(parent)
            trade = e.get("trade") or (e.get("fascia") or {}).get("sign") or ("pub" if e.get("pub_kind") else None)
            group = (parent, trade or str(k))          # (a front with no trade named: a shop of its own)
            if group not in best or (not e.get("fascia"), n) < best[group][0]:
                best[group] = ((not e.get("fascia"), n), str(k))
    return ({k for _key, k in best.values()} | {k for p, (_n, k) in first.items() if p not in fronted})         | {k for k in buildings if re.match(r"^\d+$", str(k)) and str(k) not in split}


def is_shop_unit(overlay, osm_id) -> bool:
    """Whether a building (by its OSM id) is where its trade is fitted out: True but for a
    part of a split building that is none of its shops (shop_unit_of)."""
    if not overlay or osm_id is None:
        return True
    key = id(overlay)
    if key not in _UNITS:
        _UNITS.clear()
        _UNITS[key] = shop_unit_of(overlay.get("buildings") or {})
    return str(osm_id) in _UNITS[key] or str(osm_id) not in (overlay.get("buildings") or {})


def _switch(f) -> None:
    """The room's light switch on the plain wall nearest its main door (the street door, else
    the first) on a square still free, kept clear from then on: hung after the counter (it
    needs its line of wall) and before everything else."""
    if not f.cells:
        return
    doors = sorted(f.doors, key=lambda d: (d[3] != 0, d[0]))
    near = doors[0][1] if doors else min(f.cells)
    slots = []
    for c in f.cells:
        for side in STEP:
            if f.plain(c, side) and c not in f.solid:
                slots.append((abs(c[0] - near[0]) + abs(c[1] - near[1]), c in f.taken, c, side))
    if not slots:
        return
    _d, _t, c, side = min(slots)
    f.plan.furniture.append((f.L.SWITCH, c[0], c[1], f.L._facing(f.L.SWITCH, side)))
    f.hung.add(_edge(*c, side))
    f.taken.add(c)
    f.notes["switch"] = c


# ---- counters ---------------------------------------------------------------------

def _staff_doors(f) -> list:
    """The squares inside the doors from the rooms behind (the cellar, the kitchen...)."""
    kinds = {i: r.kind for i, r in enumerate(f.plan.rooms, 1)}
    return [d[1] for d in f.doors if kinds.get(d[3]) in BACK_ROOMS]


class _Inset:
    """A frame whose d = 0 is `d0` squares in: a stretch of wall standing in from the room's
    bounding box (the inner walls of an L-shaped room)."""

    def __init__(self, fr, d0: int):
        self.fr, self.d0 = fr, d0
        self.along_x, self.length, self.depth = fr.along_x, fr.length, fr.depth - d0

    def xy(self, a: int, d: int):
        return self.fr.xy(a, d + self.d0)


def _runs(f, side, dc, rows) -> list:
    """The stretches of wall on `side` that a counter dc squares off it takes: each `a` with
    its first square in from that side on the wall (a door in it allowed: one from the back
    opens onto the strip), the strip and the counter's square in the room - no door from the
    street, a toilet or another bar opening onto the strip, the counter's square not kept
    clear - and `rows` more in front. [(the stretch's `a`s, its frame)], a stretch one line."""
    fr = _frame(f.cells, side)
    public = {d[1] for d in f.doors if not _from_back(f.plan, d[3])}
    lines = []
    for a in range(fr.length):
        d0 = next((d for d in range(fr.depth) if fr.xy(a, d) in f.cells), None)
        if d0 is None:
            continue
        col = [fr.xy(a, d0 + k) for k in range(dc + 1 + rows)]
        if f.edge_of(col[0], side) and all(c in f.cells and c not in f.solid for c in col) \
                and col[dc] not in f.taken and not public & set(col[:dc]):
            lines.append((a, d0))
    out = []
    for a, d0 in lines:
        if out and a == out[-1][0][-1] + 1 and d0 == out[-1][1].d0:
            out[-1][0].append(a)
        else:
            out.append(([a], _Inset(fr, d0)))
    return out


def _side_of(fr, step):
    """The side beyond a frame's low `a` end (step 1) or its high end (step -1)."""
    if fr.along_x:
        return "W" if step == 1 else "E"
    return "N" if step == 1 else "S"


def _bar_counter(f, front, counter, taps, back_bar, till="register") -> bool:
    """The pub's counter, the first way that lays one and leaves the room sound: a run along
    a wall (an L where the run is short), else an island. The walls in order of the rules: a
    door from the back opening onto the strip, a run of more than L_BELOW, the longest run (to
    COUNTER_MAX), an inside wall, the wall facing the street."""
    staff = _staff_doors(f)
    entry = [d[1] for d in f.doors if d[1] not in staff] or [d[1] for d in f.doors]
    for depth, bar_back in BAR_MODES:
        dc = 2 if bar_back else 1
        options = []
        for side in STEP:
            if side == front:
                continue
            for seg, fr in _runs(f, side, dc, 1):
                if len(seg) < COUNTER_MIN + 1 or fr.depth < depth:
                    continue
                if _floor_ahead(f.plan, fr.xy(seg[len(seg) // 2], dc + 1), side) < f.floor_rows:
                    continue                # (a counter facing a wall across a strip of floor)
                strip = {fr.xy(a, k) for a in seg for k in range(dc)}
                links = any(s in strip for s in staff)
                outer = sum(f.outer(fr.xy(a, 0), side) for a in seg) * 2 > len(seg)
                options.append(((not links, len(seg) <= L_BELOW, -min(len(seg), COUNTER_MAX + 1), outer,
                                 side != OPPOSITE.get(front)), side, seg, fr, dc, bar_back))
        for _key, side, seg, fr, dc, bar_back in sorted(options, key=lambda o: o[0]):
            snap = f.snapshot()
            if _lay_run(f, side, seg, fr, dc, bar_back, staff, entry, counter, taps, back_bar, till):
                return True
            f.restore(snap)
    snap = f.snapshot()
    if _island(f, front, counter, taps, till):
        return True
    f.restore(snap)
    return False


def _floor_ahead(plan, c, side) -> int:
    """Squares of floor from c straight away from the wall on `side`, within c's room and
    through open edges into the next (a counter's customer side: FLOOR_ROWS)."""
    g = plan.grid
    dx, dy = -STEP[side][0], -STEP[side][1]
    n = 0
    while 0 <= c[1] < len(g) and 0 <= c[0] < len(g[0]) and g[c[1]][c[0]]:
        n += 1
        nxt = (c[0] + dx, c[1] + dy)
        if not (0 <= nxt[1] < len(g) and 0 <= nxt[0] < len(g[0])) or g[nxt[1]][nxt[0]] != g[c[1]][c[0]] \
                and _edge(*c, OPPOSITE[side]) not in plan.open_edge:
            break
        c = nxt
    return n


def open_bars(plan, bars: list) -> int:
    """Two bars across a wall, one too shallow for a counter facing its floor, opened onto
    each other (an opened-up pub: the counter in one, the tables in the next): the shared
    wall's edges made open, its doors with them. The edges opened."""
    g = plan.grid
    h, w = len(g), len(g[0])
    bar = set(bars)
    shared = collections.defaultdict(list)
    for y in range(h):
        for x in range(w):
            for e, (nx, ny) in (((x, y, "W"), (x - 1, y)), ((x, y, "N"), (x, y - 1))):
                if 0 <= nx < w and 0 <= ny < h and g[y][x] in bar and g[ny][nx] in bar and g[y][x] != g[ny][nx]:
                    shared[frozenset((g[y][x], g[ny][nx]))].append(e)
    opened = 0
    for pair, edges in shared.items():
        if len(edges) < COUNTER_MIN:
            continue
        for e in edges:
            plan.open_edge.add(e)
            if e in plan.doors:
                plan.doors.remove(e)
            opened += 1
    return opened


def _window(seg, fr, staff, dc):
    """At most COUNTER_MAX + 1 squares of the stretch: round the staff door's `a` where one
    opens onto it, else from its low end."""
    n = COUNTER_MAX + 1
    if len(seg) <= n + 2:           # (two squares left over would only be a return)
        return seg
    on = [a for a in seg if any(fr.xy(a, k) in staff for k in range(dc))]
    lo = max(seg[0], min(on[0] - n // 2, seg[-1] - n + 1)) if on else seg[0]
    return [a for a in seg if lo <= a < lo + n]


def _run_shape(f, seg, fr, dc, side, staff, entry, open_end):
    """The counter's squares for a stretch: (line [(square, its back)], returns, the L's leg,
    its closed end (a, step) or None, the run's `a`s, the flap's `a` or None); an end's `a`
    where its return is blocked; None where too short."""
    lo, hi = seg[0], seg[-1]

    def inside(c):
        return c in f.cells and c not in f.solid
    # the L: at an end against a side wall, the counter turns down it for LEG squares; the
    # corner's squares are the staff's, the leg's strip opens onto the floor at its end
    leg, closed = [], None
    if len(seg) - 1 < L_BELOW:
        for end, step in ((lo, 1), (hi, -1)):
            if open_end(end - step):
                continue
            wall_side = _side_of(fr, step)
            ca = end + step * dc
            sq = [fr.xy(ca, d) for d in range(dc + 1, dc + 1 + LEG)]
            strip = [fr.xy(end + step * k, d) for k in range(dc) for d in range(dc, dc + 2 + LEG)]
            if all(f.free(c) for c in sq) and all(inside(c) for c in strip)                     and all(inside(fr.xy(ca + step, d)) for d in range(dc + 1, dc + 1 + LEG))                     and all(f.wall(fr.xy(end, d), wall_side) for d in range(dc, dc + 1 + LEG)):
                leg, closed = [(c, wall_side) for c in sq], (end, step)
                break
    run = [a for a in seg if closed is None or abs(a - closed[0]) >= dc]
    ends = [a for a in (run[0], run[-1]) if closed is None or (a != run[0] if closed[1] == 1 else a != run[-1])]
    if not ends:
        return None
    strip = {fr.xy(a, k) for a in seg for k in range(dc)}
    # the flap: the end nearest a door from the back that is not in the strip, else nearest the
    # way in; an open end before a closed one. In an L the leg's end is the way in.
    far = [s for s in staff if s not in strip] or entry
    flap = None if leg else min(ends, key=lambda a: (_dist(fr.xy(a, dc), far),
                                                     not open_end(a + (1 if a == hi else -1))))
    line = [(fr.xy(a, dc), side) for a in run if a != flap] + leg
    if len(line) < COUNTER_MIN:
        return None
    # an open end closed back to the wall (a return): the flap the strip's one way in
    returns = []
    for a, step in ((lo, 1), (hi, -1)):
        if (closed is None or closed[0] != a) and open_end(a - step):
            ret = [(fr.xy(a - step, k), _side_of(fr, -step)) for k in range(dc + 1)]
            if not all(f.free(c) for c, _o in ret):
                return a
            returns += ret
    return line, returns, leg, closed, run, flap


def _lay_run(f, side, seg, fr, dc, bar_back, staff, entry, counter, taps, back_bar, till) -> bool:
    """A counter dc squares off the wall on `side` along `seg`: the staff strip behind it, the
    bar back on the wall; a flap at one end, a return closing an open end; an L down the side
    wall at a closed end where the run is short."""
    def open_end(a):
        return fr.xy(a, dc) in f.cells and fr.xy(a, 0) in f.cells

    seg = _window(seg, fr, staff, dc)
    # an end whose return (below) cannot stand - a doorway in its way - comes in a square
    while True:
        if len(seg) < COUNTER_MIN + 1:
            return False
        got = _run_shape(f, seg, fr, dc, side, staff, entry, open_end)
        if got is None:
            return False
        if isinstance(got, int):
            seg = seg[1:] if got == seg[0] else seg[:-1]
            continue
        line, returns, leg, closed, run, flap = got
        break
    strip = {fr.xy(a, k) for a in seg for k in range(dc)}
    for c, o in line:
        if not f.put(counter, *c, o, check=False):
            return False
    for c, o in returns:
        f.put(counter, *c, o, check=False)
    staff_sq = {c for c in strip if c not in f.solid}
    exit_sq = set()
    if leg:
        end, step = closed
        staff_sq |= {fr.xy(end + step * k, d) for k in range(dc) for d in range(dc, dc + 1 + LEG)}
        exit_sq = {fr.xy(end + step * k, dc + 1 + LEG) for k in range(dc)}
    door_sq = {d[1] for d in f.doors}
    corner = set()
    if bar_back:
        n = 0
        walls = (side, closed and _side_of(fr, closed[1]))
        for c in sorted(staff_sq - door_sq):
            if sum(1 for s in walls if s and f.wall(c, s)) > 1:
                corner.add(c)               # the L's corner: a piece there is boxed in, the square shut in
                continue
            for s in walls:
                if s and f.wall(c, s) and f.put(back_bar[n % len(back_bar)], *c, s, check=False):
                    n += 1
                    break
    staff_sq = {c for c in staff_sq if c not in f.solid} - corner
    f.taken |= staff_sq | exit_sq
    f.must |= staff_sq | exit_sq
    flap_sq = fr.xy(flap, dc) if flap is not None else None
    if flap_sq:
        f.taken |= {flap_sq, fr.xy(flap, dc + 1)}
        f.must.add(flap_sq)
    # the floor in front of a return and of the L's leg kept clear: their customer side
    sides = set()
    for c, o in returns + leg:
        dx, dy = STEP[OPPOSITE[o]]
        q = (c[0] + dx, c[1] + dy)
        if q in f.cells and q not in f.solid:
            sides.add(q)
    f.taken |= sides
    f.must |= sides
    if not f.sound():
        return False
    _counter_tops(f, line, taps, till, flap_sq or min(exit_sq, default=None))
    f.notes.update(counter=[c for c, _o in line + returns], staff=sorted(staff_sq | exit_sq), back=side,
                   row=[fr.xy(a, dc + 1) for a in run if f.free(fr.xy(a, dc + 1))],
                   flap=flap_sq or min(exit_sq), shape="L" if leg else "run")
    return True


def _counter_tops(f, line, taps, till, near=None):
    """The till on the counter square nearest the flap, a tap every TAPS_EVERY squares."""
    if not line:
        return
    near = near or line[0][0]
    first = min(line, key=lambda co: _dist(co[0], [near]))
    if till:
        f.top(till, *first)
        f.notes["till"] = first[0]
    for c, o in line[1::TAPS_EVERY]:
        if taps and c != first[0]:
            f.top(taps, c, o)


def _island(f, front, counter, taps, till) -> bool:
    """An island bar where no wall takes a run: ISLAND squares (counter, staff, counter), a
    square clear all round, nearest the room's middle; closed at one end, the flap the other."""
    n, m = ISLAND
    xs = [x for x, _ in f.cells]
    ys = [y for _, y in f.cells]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    along_x = front in ("N", "S")
    w, h = (n, m) if along_x else (m, n)
    spots = []
    for x0 in range(min(xs) + 1, max(xs) - w + 1):
        for y0 in range(min(ys) + 1, max(ys) - h + 1):
            ring = [(x, y) for x in range(x0 - 1, x0 + w + 1) for y in range(y0 - 1, y0 + h + 1)]
            inner = [(x, y) for x in range(x0, x0 + w) for y in range(y0, y0 + h)]
            if all(c in f.cells and c not in f.solid for c in ring) and not any(c in f.taken for c in inner):
                spots.append(((x0 + w / 2 - mx) ** 2 + (y0 + h / 2 - my) ** 2, x0, y0))
    if not spots:
        return False
    _d, x0, y0 = min(spots)
    if along_x:
        staff = [(x0 + k, y0 + 1) for k in range(1, n - 1)]
        flap = (x0 + n - 1, y0 + 1)
        line = [((x0 + k, y0), "S") for k in range(n)] + [((x0 + k, y0 + 2), "N") for k in range(n)] \
            + [((x0, y0 + 1), "E")]
    else:
        staff = [(x0 + 1, y0 + k) for k in range(1, n - 1)]
        flap = (x0 + 1, y0 + n - 1)
        line = [((x0, y0 + k), "E") for k in range(n)] + [((x0 + 2, y0 + k), "W") for k in range(n)] \
            + [((x0 + 1, y0), "S")]
    for c, o in line:
        if not f.put(counter, *c, o, check=False):
            return False
    f.taken |= set(staff) | {flap}
    f.must |= set(staff) | {flap}
    if not f.sound():
        return False
    _counter_tops(f, line, taps, till, flap)
    counter_sq = {c for c, _o in line}
    f.notes.update(counter=sorted(counter_sq), staff=staff, flap=flap, shape="island", back=None,
                   row=sorted(c for c in f.cells if c not in f.solid and c not in staff and c != flap
                              and any((c[0] + dx, c[1] + dy) in counter_sq for dx, dy in STEP.values())))
    return True


# ---- the floor ------------------------------------------------------------------

def _walkways(f, goals_of_entry: list) -> None:
    """A walk kept clear from the room's way in from the street (else its first door) to
    each of `goals_of_entry` (sets of squares) and to every other door of the room but the
    staff's (from the rooms behind)."""
    if not f.doors:
        return
    main = sorted(f.doors, key=lambda d: (d[3] != 0, d[0]))[0][1]
    goals = [set(g) for g in goals_of_entry if g] + [{d[1]} for d in f.doors if d[1] != main
                                                     and not _from_back(f.plan, d[3]) and d[0] not in f.plan.open_edge]
    path = set()
    for g in goals:
        path |= set(f.way([main], g))
    f.notes["way"] = sorted(path)


def _wall_seats(f, seat, table, outer_only=True) -> int:
    """Settles or benches against the (outside) walls, two squares each, a table in front and
    a chair across it; up to WALL_SEATS."""
    laid = 0
    cands = []
    for c in sorted(f.cells):
        for side in STEP:
            if f.wall(c, side) and (f.outer(c, side) or not outer_only):
                cands.append((c, side))
    for c, side in cands:
        if laid >= WALL_SEATS:
            break
        r = role(seat)
        o = f.L._facing(r, side) if r else None
        if r is None or o != side:
            continue
        cs = f.cells_of(r, *c, o)
        if not all(f.wall(q, side) for q in cs):
            continue
        dx, dy = (-STEP[side][0], -STEP[side][1])           # into the room
        t = (cs[0][0] + dx, cs[0][1] + dy)
        ch = (t[0] + dx, t[1] + dy)
        if not (f.free(t) and f.free(ch)):
            continue
        snap = f.snapshot()
        if f.put(seat, *c, side) and f.put(table, *t, side) and f.put("chair", *ch, OPPOSITE[side]):
            laid += 1
        else:
            f.restore(snap)
    return laid


def _tables(f, table) -> int:
    """Table sets (TABLE_SETS) over the free floor on a grid: the way and offset that seat the
    most, each set kept only if the room stays sound."""
    def trial(tset, ox, oy):
        px, py = TABLE_PITCH if tset[0][1] == 1 else TABLE_PITCH[::-1]
        used, spots = set(), []
        for (x, y) in sorted(f.cells, key=lambda c: (c[1], c[0])):
            if (x - ox) % px or (y - oy) % py:
                continue
            sq = [(x + dx, y + dy) for _r, dx, dy, _o in tset]
            if all(f.free(s) and s not in used for s in sq):
                spots.append((x, y))
                used |= set(sq)
        return len(spots), spots, tset
    best = max((trial(t, ox, oy) for t in TABLE_SETS for ox in range(4) for oy in range(4)), key=lambda t: t[0])
    laid = 0
    for x, y in best[1]:
        snap = f.snapshot()
        ok = all(f.put(table if r == "table" else r, x + dx, y + dy, o) for r, dx, dy, o in best[2])
        if ok:
            laid += 1
        else:
            f.restore(snap)
    return laid


def _hang_first(f, name, cells, sides=("N", "W"), lane=0) -> tuple | None:
    """`name` hung on the first of `cells` with a plain wall on one of `sides` (a wall piece's
    sprites are for north and west walls), `lane` squares in front of it free or walkway and
    kept clear from then on. The square it hangs over, or None."""
    for c in cells:
        for s in sides:
            dx, dy = -STEP[s][0], -STEP[s][1]
            ahead = [(c[0] + dx * k, c[1] + dy * k) for k in range(lane)]
            if f.plain(c, s) and all(f.free(q) or q in f.must for q in ahead) and f.hang(name, c, s):
                f.taken |= set(ahead)
                return c
    return None


def _games(f, entry) -> None:
    """The estate pub's games: a pool table where POOL_CLEAR is free off the walkway (the far
    end from the way in), the fruit machine against a wall, the dartboard with its lane kept
    clear, the TV high up."""
    pw, pl = POOL_CLEAR
    xs = [x for x, _ in f.cells]
    ys = [y for _, y in f.cells]
    spots = []
    for x0 in range(min(xs), max(xs) + 1):
        for y0 in range(min(ys), max(ys) + 1):
            for w, h, o in ((pl, pw, "N"), (pw, pl, "W")):
                block = [(x, y) for x in range(x0, x0 + w) for y in range(y0, y0 + h)]
                if all(c in f.cells and c not in f.solid and c not in f.must for c in block):
                    spots.append((-_dist((x0 + 1, y0 + 1), entry), x0, y0, w, h, o))
    for _far, x0, y0, w, h, o in sorted(spots):
        if f.put("uk_pub_pool_table", x0 + 1, y0 + 1, o):
            f.taken |= {(x, y) for x in range(x0, x0 + w) for y in range(y0, y0 + h)}
            f.notes["pool"] = (x0 + 1, y0 + 1)
            break
    far_first = sorted(f.cells, key=lambda c: (-_dist(c, entry), c))
    for c in far_first:
        if any(f.plain(c, s) and f.put("uk_pub_fruit_machine", *c, s) for s in STEP):
            f.notes["fruit_machine"] = c
            break
    f.notes["darts"] = _hang_first(f, "uk_pub_dartboard", far_first, lane=DART_LANE)
    f.notes["tv"] = _hang_first(f, "uk_pub_wall_tv", sorted(f.cells, reverse=True))


def _fireplace(f) -> None:
    """The inn's inglenook against an outside north or west wall (its sprites), its hearth in
    front kept clear."""
    for c in sorted(f.cells):
        for s in ("N", "W"):
            hearth = (c[0] - STEP[s][0], c[1] - STEP[s][1])
            if f.outer(c, s) and f.plain(c, s) and f.free(hearth) and f.put("uk_pub_inglenook", *c, s):
                f.taken.add(hearth)
                f.notes["fireplace"] = c
                return


# ---- pubs -----------------------------------------------------------------------

def _pub(v, part):
    return PUB[part][v if v in ("inn", "estate") else "inn"]


def fit_bar(f, front, v) -> None:
    """A pub's bar: its counter, the walkway, the inn's fireplace or the estate pub's games,
    seats on the outside walls, tables, stools at the counter, something on the walls."""
    back_bar = [_pub(v, "bar_back"), "shop_fridge" if v == "estate" else "shelf_1"]
    _bar_counter(f, front, _pub(v, "counter"), _pub(v, "taps"), [r for r in back_bar if role(r)])
    _switch(f)
    row = f.notes.get("row") or []
    f.taken |= set(row)
    f.must |= set(row)
    _walkways(f, [row])
    entry = [d[1] for d in f.doors]
    if v == "estate":
        _games(f, entry)
    else:
        _fireplace(f)
    _wall_seats(f, _pub(v, "wall_seat"), _pub(v, "table"))
    _tables(f, _pub(v, "table"))
    back = f.notes.get("back")
    way = set(f.notes.get("way", ()))
    for c in row[1::STOOLS_EVERY]:
        if back and c not in way and c not in f.door_keep:
            f.taken.discard(c)
            f.must.discard(c)
            if not f.put("chair", *c, OPPOSITE[back]):
                f.taken.add(c)
                f.must.add(c)
    _hang_first(f, _pub(v, "wall_art"), sorted(f.cells))


def fit_lounge(f, front, v) -> None:
    """A lounge, snug or dining room: the walkway, benches along its walls, the inn's
    fireplace, tables on a grid. No counter."""
    _switch(f)
    _walkways(f, [])
    if v != "estate":
        _fireplace(f)
    _wall_seats(f, _pub(v, "bench"), _pub(v, "table"), outer_only=False)
    _tables(f, _pub(v, "table"))
    _hang_first(f, _pub(v, "wall_art"), sorted(f.cells))


# ---- the chippy -------------------------------------------------------------------

def fit_chippy(f, front, v) -> None:
    """The range-counter across the shop, parallel to its front: from the back wall a
    worktop, the staff strip (the fryer's side), the range and its till section, then the
    queue to the front with its rail where it is deep enough. Where no stretch of the back
    wall takes a range of RANGE_MIN and its till, a small counter along a side wall
    (notes["fallback"])."""
    back = OPPOSITE[front]
    door_sq = [d[1] for d in f.doors if d[3] == 0] or [d[1] for d in f.doors]
    fr = _frame(f.cells, back)
    # (a strip two deep where the kitchen's doors open a square apart onto it: a narrow shop's)
    for dc, worktop in ((2, True), (1, False), (3, True)):
        runs = [(seg, sf) for seg, sf in _runs(f, back, dc, 2)
                if len(seg) >= RANGE_MIN + 1 and sf.depth >= dc + 3]
        if not runs:
            continue
        seg, sf = max(runs, key=lambda r: len(r[0]))
        snap = f.snapshot()
        if _lay_chippy(f, sf, seg, dc, worktop, back, door_sq):
            fr = sf
            break
        f.restore(snap)
    if "counter" not in f.notes:
        _chippy_fallback(f, front, door_sq)
    _switch(f)
    row = f.notes.get("row") or []
    f.taken |= set(row)
    f.must |= set(row)
    _walkways(f, [row])
    # a shop too narrow to spare its queue a square (a range-counter of RANGE_MIN): no rail, no
    # fridge in the queue
    narrow = len(f.notes.get("seg") or []) < RANGE_MIN + 3
    # the queue rail: along the counter a square in front of it, its ends open
    if row and not narrow and "seg" in f.notes and fr.depth - f.notes["dc"] - 1 >= 4:
        dc, seg = f.notes["dc"], f.notes["seg"]
        rail = "N" if fr.along_x else "W"
        laid = [a for a in seg[2:-2] if f.free(fr.xy(a, dc + 2))][:QUEUE_RAIL_MAX]
        f.notes["rail"] = sum(1 for a in laid if f.put("uk_queue_rail", *fr.xy(a, dc + 2), rail))
    # a drinks fridge on a side wall of the queue; the menu, chalkboard and fly killer on the walls
    for c in sorted(f.cells, key=lambda c: (-_dist(c, door_sq), c)) if not narrow else ():
        if c not in f.taken and any(f.wall(c, s) and s not in (front, back) and f.put("shop_fridge", *c, s)
                                    for s in STEP):
            break
    by_counter = sorted(f.cells, key=lambda c: (_dist(c, f.notes.get("counter") or door_sq), c))
    for name in ("uk_chippy_menu", "uk_chippy_chalkboard", "uk_fly_killer"):
        _hang_first(f, name, by_counter)


def _dist(c, squares) -> int:
    return min((abs(c[0] - q[0]) + abs(c[1] - q[1]) for q in squares), default=0)


def _ends(back: str, low: bool) -> str:
    """Which end of a run (end_l / end_r: as the customers in front of it see it) its low
    square is (the lower x or y), its back to `back`: the customers' left is the low end
    facing a north or an east back, the high end facing a south or a west one."""
    return "end_l" if low == (back in ("N", "E")) else "end_r"


def _chippy_line(n: int, back: str, low_first: bool) -> list:
    """The range-counter's pieces in order from the till's end, n squares: the till section
    (the till, and a counter where n >= 7), the range (end, the pans in turn, end) of at most
    RANGE_MAX, plain counter past it; [] where no range of RANGE_MIN fits. low_first: the
    till's end is the run's low end."""
    till = 2 if n >= 7 else 1
    r = min(RANGE_MAX, n - till)
    if r < RANGE_MIN:
        return []
    near, far = ("end_l", "end_r") if _ends(back, low_first) == "end_l" else ("end_r", "end_l")
    names = [RANGE["till"]] + [RANGE["counter"]] * (till - 1)
    names += [RANGE[near]] + [RANGE["middle"][k % len(RANGE["middle"])] for k in range(r - 2)] + [RANGE[far]]
    return names + [RANGE["counter"]] * (n - till - r)


def _lay_chippy(f, fr, seg, dc, worktop, back, door_sq) -> bool:
    seg = seg[:12]
    lo, hi = seg[0], seg[-1]
    # the till at the end nearer the shop door (the queue's side), the flap at the other
    near_lo = _dist(fr.xy(lo, dc), door_sq) <= _dist(fr.xy(hi, dc), door_sq)
    staff = set(_staff_doors(f))
    linked = any(fr.xy(a, k) in staff for a in seg for k in range(dc))
    # the flap at the far end from the till; none where a door from the back opens onto the
    # strip and the shop is too narrow to spare a square (the staff come and go by that door)
    flap = None if linked and len(seg) < RANGE_MIN + 2 else (hi if near_lo else lo)
    line = [a for a in seg if a != flap]
    line = line if near_lo else line[::-1]
    # (the frame's `a` runs with x or y: the till's end is the low one when the line starts low)
    names = _chippy_line(len(line), back, near_lo)
    if not names:
        return False
    for a, name in zip(line, names):
        if not f.put(name, *fr.xy(a, dc), back, check=False):
            return False
    strip = {fr.xy(a, k) for a in seg for k in range(dc)}
    # an open end of the strip closed back to the wall
    for a, step in ((lo, 1), (hi, -1)):
        out = a - step
        if fr.xy(out, dc) in f.cells and fr.xy(out, 0) in f.cells:
            for k in range(dc + 1):
                f.put(RANGE["counter"], *fr.xy(out, k), _side_of(fr, -step), check=False)
    door_in = {d[1] for d in f.doors}
    if worktop:
        n = 0
        for a in seg:
            c = fr.xy(a, 0)
            if c not in door_in and f.wall(c, back) and f.put(CHIPPY_BACK_WALL[n % len(CHIPPY_BACK_WALL)],
                                                               *c, back, check=False):
                n += 1
    strip = {c for c in strip if c not in f.solid}
    if flap is not None:
        f.taken |= {fr.xy(flap, dc), fr.xy(flap, dc + 1)}
        f.must.add(fr.xy(flap, dc))
    f.taken |= strip
    f.must |= strip
    if not f.sound():
        return False
    till = fr.xy(line[0], dc)
    if role(RANGE["till"]) not in TILLS:
        f.top("register", till, back)
    f.notes.update(counter=[fr.xy(a, dc) for a in line], staff=sorted(strip),
                   flap=fr.xy(flap, dc) if flap is not None else None,
                   row=[fr.xy(a, dc + 1) for a in seg], back=back, dc=dc, seg=seg, till=till, shape="range",
                   range=sum(1 for nm in names if nm.startswith("uk_range_") and "counter" not in nm))
    return True


def _chippy_fallback(f, front, door_sq) -> None:
    """A small counter along a side wall (the till and counter pieces, a register on the
    till where the kit has none), as a bar's run is laid: the shop too narrow for a range."""
    staff = _staff_doors(f)
    entry = [d[1] for d in f.doors if d[1] not in staff] or door_sq
    for side in [s for s in STEP if s not in (front, OPPOSITE[front])] + [OPPOSITE[front]]:
        for seg, fr in sorted(_runs(f, side, 1, 1), key=lambda r: -len(r[0])):
            snap = f.snapshot()
            if len(seg) >= COUNTER_MIN + 1 and _lay_run(f, side, seg, fr, 1, False, staff, entry,
                                                        SMALL_COUNTER, None, [], "register"):
                f.notes["fallback"] = True
                return
            f.restore(snap)


def fit_chippy_back(f, front, v) -> None:
    """Prep and storage round the back room's walls (CHIPPY_KIT), from the far end from its door."""
    _switch(f)
    _walkways(f, [])
    _round_walls(f, CHIPPY_KIT)


def _round_walls(f, kit, sides=None, start=None, tall_ok=False) -> int:
    """`kit` in turn along the room's walls, one piece a square, far from the doors first."""
    doors = [d[1] for d in f.doors]
    n = 0
    for c in sorted(f.cells, key=lambda c: (-_dist(c, start or doors), c)):
        for s in sides or STEP:
            if not f.wall(c, s):
                continue
            name = kit[n % len(kit)]
            r = role(name)
            if r is None:
                n += 1
                continue
            cs = f.cells_of(r, *c, f.L._facing(r, s))
            if all(f.wall(q, s) for q in cs) and f.put(name, *c, s, tall_ok=tall_ok):
                n += 1
                break
    return n


# ---- the corner shop ----------------------------------------------------------------

def fit_corner_shop(f, front, v) -> None:
    """The till counter down the side wall by the door, the gantry behind it, the papers in
    the window; magazines and shelves round the walls, drinks fridges on the back wall,
    aisles along the long axis with a walk round them."""
    fr = _frame(f.cells, front)
    door_sq = [d[1] for d in f.doors if d[3] == 0] or [d[1] for d in f.doors]
    back = OPPOSITE[front]
    door_a = min((a for a in range(fr.length) if fr.xy(a, 0) in door_sq), default=fr.length // 2)
    # the counter's side: the side wall nearer the door, then the other; as near the front as it fits
    sides = sorted(((0, 1), (fr.length - 1, -1)), key=lambda s: abs(s[0] - door_a))
    for (a_wall, step) in sides:
        done = False
        for d0 in (0, 1, 2):
            snap = f.snapshot()
            if _shop_counter(f, fr, a_wall, step, d0, front):
                done = True
                break
            f.restore(snap)
        if done:
            break
    big = len(f.cells) >= BIG_SHOP
    if big and "counter" in f.notes and (fr.length >= SECOND_TILL_FRONT or len(f.cells) >= SECOND_TILL_M2):
        _checkout(f, fr, door_a, f.notes.get("step", 1))
    f.notes["big"] = big
    _switch(f)
    if big:
        # a big shop's runs as superstore_uk's sales floor, over the floor's biggest block past the
        # counters and short of the back wall's fridges, before the walkways (they go round them)
        from . import superstore_uk as S
        S.register()
        d_lo = max((_frame_d(fr, c) for c in (f.notes.get("row") or []) + (f.notes.get("row2") or [])),
                   default=0) + 2
        floor = {c for c in f.cells if d_lo <= _frame_d(fr, c) <= fr.depth - 2 and c not in f.taken}
        for _block in range(BIG_BLOCKS):
            box = f.L._largest_rectangle([[(x, y) in floor for x in range(f.w)] for y in range(f.h)])
            if not box or box[2] * box[3] < BIG_BLOCK_MIN:
                break
            block = {(x, y) for x in range(box[0], box[0] + box[2]) for y in range(box[1], box[1] + box[3])}
            S._aisles(f.C, lambda r, x, y, o: bool(f.put(r, x, y, o)), block, front, BIG_AISLES, S.ENDS,
                      lambda c, side: f.wall(c, side))
            floor -= block
    _walkways(f, [f.notes.get("row")] + [f.notes.get("row2")])
    # the papers in the window by the door (the counter's side first), the ice cream freezer
    # beyond them; else the papers at the counter's inner end
    side_a = f.notes.get("wall_a", 0)
    window = sorted((a for a in range(fr.length) if f.free(fr.xy(a, 0))),
                    key=lambda a: ((a - door_a) * (side_a - door_a) <= 0, abs(a - door_a)))
    laid = []
    for a in window:
        if len(laid) < SHOP_PAPERS and f.put("uk_news_rack", *fr.xy(a, 0), front):
            laid.append(a)
    if not laid and f.notes.get("inner"):
        f.put("uk_news_rack", *f.notes["inner"], back)
    for a in window:
        if a not in laid and f.put("uk_ice_cream_freezer", *fr.xy(a, 0), front):
            break
    # the drinks fridges along the back wall, a row of aisle kept in front of them
    fridges = 0
    for a in range(fr.length):
        c = fr.xy(a, fr.depth - 1)
        if f.wall(c, back) and f.put("uk_drinks_fridge", *c, back):
            fridges += 1
    if fridges < 2:          # a back wall with no room: down the far side wall from the back
        fs = OPPOSITE[_side_of(fr, f.notes.get("step", 1))]
        for d in range(fr.depth - 1, fr.depth // 2, -1):
            c = fr.xy(fr.length - 1 if f.notes.get("step", 1) == 1 else 0, d)
            if f.wall(c, fs) and f.put("uk_drinks_fridge", *c, fs):
                fridges += 1
    f.notes["fridges"] = fridges
    # the aisles (so the walls' pieces leave them a way round), then the walls
    if not big:
        _aisles(f, fr, front)
    for c in sorted(f.cells, key=lambda c: (_frame_d(fr, c), c)):
        d = _frame_d(fr, c)
        for s in STEP:
            if s in (front, back) or not f.wall(c, s):
                continue
            name = "uk_magazine_shelf" if d <= 3 else SHOP_WALL[d % len(SHOP_WALL)]
            r = role(name)
            if r and all(f.wall(q, s) for q in f.cells_of(r, *c, f.L._facing(r, s))):
                f.put(name, *c, s)


def _frame_a(fr, c) -> int:
    """c's `a` along the frame's d = 0 side."""
    x, y = c
    return x - fr.x0 if fr.along_x else y - fr.y0


def _frame_d(fr, c) -> int:
    """c's depth in from the frame's d = 0 side."""
    x, y = c
    return {"S": fr.y1 - y, "N": y - fr.y0, "W": x - fr.x0, "E": fr.x1 - x}[fr.front]


def _shop_counter(f, fr, a_wall, step, d0, front) -> bool:
    """The gantry on the side wall at `a_wall`, the staff strip, the counter (the till at the
    front end), SHOP_COUNTER_RUN squares from d0; the strip's way in at its inner end."""
    side = _side_of(fr, step)
    n = SHOP_COUNTER_RUN
    ds = range(d0, d0 + n)
    gantry = [fr.xy(a_wall, d) for d in ds]
    strip = [fr.xy(a_wall + step, d) for d in ds]
    counter = [fr.xy(a_wall + 2 * step, d) for d in ds]
    way_in = fr.xy(a_wall + step, d0 + n)
    front_of = [fr.xy(a_wall + 3 * step, d) for d in ds]
    if not all(c in f.cells for c in gantry + strip + counter + [way_in] + front_of):
        return False
    if not all(f.wall(c, side) for c in gantry) or any(c in f.taken for c in counter + gantry):
        return False
    if d0 > 0:                  # a strip back from the window: closed at its front end
        for k, c in enumerate((fr.xy(a_wall, d0 - 1), fr.xy(a_wall + step, d0 - 1))):
            if c in f.taken or not f.put("uk_sweets_counter", *c, OPPOSITE[front] if k else side, check=False):
                return False
    till = counter[0]
    if not f.put("uk_sweets_counter_till", *till, side, check=False):
        return False                    # (a till at a window: the counter a square further in)
    for c in counter[1:]:
        if not f.put("uk_sweets_counter", *c, side, check=False):
            return False
    # the gantry's run behind the counter (its ends as the customers see it), the slatwall beyond it
    run = sorted(c for c in gantry if c not in f.at_window)     # (nothing tall at a window)
    for k, c in enumerate(run):
        name = (GANTRY["one"] if len(run) == 1 else GANTRY[_ends(side, k == 0)] if k in (0, len(run) - 1)
                else GANTRY["middle"])
        f.put(name, *c, side, check=False, tall_ok=True)
    f.hang("uk_slatwall", fr.xy(a_wall, d0 + n), side)
    f.taken |= set(strip) | {way_in} | set(front_of)
    f.must |= set(strip) | {way_in} | set(front_of)
    if not f.sound():
        return False
    till_piece = next((p for p in f.pieces if (p[1], p[2]) == till), None)
    if till_piece and till_piece[0] not in TILLS:
        f.top("register", till, side)
    f.notes.update(counter=counter, staff=strip, flap=way_in, row=front_of, back=side, till=till,
                   wall_a=a_wall, step=step, shape="run", inner=fr.xy(a_wall + 2 * step, d0 + n))
    return True


def _checkout(f, fr, door_a, step) -> bool:
    """A big shop's second till by the door, on the door's other side from the first: a
    counter two squares in from the window (the till at its front end), the staff's side
    away from the door, the customers' towards it."""
    for k in range(2, 7):
        a = door_a + step * k
        counter = [fr.xy(a, d) for d in (1, 2)]
        staff = [fr.xy(a + step, d) for d in (1, 2)] + [fr.xy(a + step, 3)]
        front_of = [fr.xy(a - step, d) for d in (1, 2)]
        if not all(f.free(c) for c in counter + staff + front_of):
            continue
        snap = f.snapshot()
        back = _side_of(fr, -1 if step > 0 else 1)
        if f.put("uk_sweets_counter_till", *counter[0], back, check=False) and \
                f.put("uk_sweets_counter", *counter[1], back, check=False):
            f.taken |= set(staff + front_of)
            f.must |= set(staff + front_of)
            if f.sound():
                if role("uk_sweets_counter_till") not in TILLS:
                    f.top("register", counter[0], back)
                f.notes.update(till2=counter[0], row2=front_of)
                return True
        f.restore(snap)
    return False


def _run_lines(lo: int, hi: int) -> list:
    """Where runs two squares wide stand between lo and hi (inclusive), an aisle each side of
    each: aisles of 2 where they fit, else 1, the spare squares shared at the ends."""
    width = hi - lo + 1
    for aisle in (2, 1):
        n = (width - aisle) // (2 + aisle)
        if n >= 1:
            first = lo + aisle + (width - n * (2 + aisle) - aisle) // 2
            return [first + k * (2 + aisle) for k in range(n)]
    return []


def _aisles(f, fr, front) -> int:
    """Runs of shelving back to back past the counter, along the shop's long axis - or the
    other way where that lays more (a shallow shop's short runs in from the front): between
    the side walls' shelves, or across the floor; a cross aisle at each end of a run, so the
    walk goes round them. The pieces laid."""
    long_way = fr.depth >= fr.length
    snap = f.snapshot()
    first = _aisles_one(f, fr, front, long_way)
    if first:
        return first
    f.restore(snap)
    return _aisles_one(f, fr, front, not long_way)


def _aisles_one(f, fr, front, along_d) -> int:
    """The runs one way. Past the counter where they stand beside it (the counter's block: its
    gantry, strip, counter and the row in front, and the flap's row a cross aisle), else from
    the third row in (the window's row and an aisle across the shop's front)."""
    block = (f.notes.get("counter") or []) + (f.notes.get("staff") or []) + (f.notes.get("row") or [])
    past = max((_frame_d(fr, c) for c in f.notes.get("row") or []), default=0) + 2
    cols = {_frame_a(fr, c) for c in block}
    d_hi = fr.depth - 3                        # short of the back wall's fridges and the aisle before them

    def d_lo(*a_s):
        return past if cols & set(a_s) or any(abs(a - c) <= 1 for a in a_s for c in cols) else 2
    laid = 0
    if along_d:
        for a in _run_lines(1, fr.length - 2):
            for d in range(d_lo(a, a + 1), d_hi, 2):
                laid += _run_piece(f, fr, a, d, _side_of(fr, -1), True)
                laid += _run_piece(f, fr, a + 1, d, _side_of(fr, 1), True)
    else:
        for d in _run_lines(2, d_hi):
            for a in range(2, fr.length - 3, 2):
                if d < d_lo(a, a + 1):
                    continue
                laid += _run_piece(f, fr, a, d, OPPOSITE[front], False)
                laid += _run_piece(f, fr, a, d + 1, front, False)
    return laid


def _run_piece(f, fr, a, d, s, along_d) -> int:
    """One shelf (two squares) of a run: along the frame's d when along_d, else along a."""
    name = SHOP_RUN[(a + d) % len(SHOP_RUN)]
    r = role(name)
    if r is None:
        return 0
    o = f.L._facing(r, s)
    cs = f.cells_of(r, 0, 0, o)
    # anchor at the piece's own low corner so it covers (a, d) and the next square along
    sq = [fr.xy(a, d), fr.xy(a, d + 1)] if along_d else [fr.xy(a, d), fr.xy(a + 1, d)]
    x0, y0 = min(q[0] for q in sq), min(q[1] for q in sq)
    want = {(x0 + dx, y0 + dy) for dx, dy in cs}
    if want != set(sq):
        return 0
    return 1 if f.put(name, x0, y0, s) else 0


def fit_stock_room(f, front, v) -> None:
    _switch(f)
    _walkways(f, [])
    _round_walls(f, STOCK_KIT, tall_ok=True)


FITS = {"bar": fit_bar, "lounge": fit_lounge, "dining": fit_lounge, "chippy": fit_chippy, "chippy_back": fit_chippy_back,
        "corner_shop": fit_corner_shop, "stock_room": fit_stock_room}
NEEDS_TILL = {"bar", "chippy", "corner_shop"}
PUB_FITS = {"bar", "lounge", "dining"}


# ---- checks -------------------------------------------------------------------------

def problems(plan, idx: int, kind: str) -> list[str]:
    """What a fitted room breaks: a doorway (two squares in) not clear; a piece the walk from
    the building's doors cannot get to; no light switch, or one behind a standing piece; a
    counter with no free square behind it (its staff side) the walk from the room's back
    doors reaches; not one till (a bar, chippy or shop)."""
    from . import catalog as C
    from . import layout as L
    register()
    f = Fit(plan, idx)
    out = []
    solid = {}
    for p in plan.furniture:
        r, x, y, o = p
        if (x, y) not in f.cells or C.FURNITURE_LAYERS.get(r, "Furniture") != "Furniture" or r in ON_TOP \
                or r not in C.FURNITURE or o not in C.FURNITURE[r]:
            continue
        for c in L._cells_for(r, x, y, o):
            solid[c] = p
    for e, inside, nxt, beyond in f.doors:
        if inside in solid or (nxt in f.cells and nxt in solid and not _from_back(plan, beyond)
                               and e not in plan.open_edge):
            out.append(f"doorway at {inside} blocked by {(solid.get(inside) or solid.get(nxt))[0]}")
    f.solid = solid
    seen = _walk(plan, solid)
    pieces = collections.defaultdict(list)
    for c, p in solid.items():
        pieces[p].append(c)
    for p, cs in pieces.items():
        if not any((c[0] + dx, c[1] + dy) in seen for c in cs for dx, dy in STEP.values()):
            out.append(f"unreachable {p[0]} at {p[1]},{p[2]}")
    switches = [(x, y) for r, x, y, o in plan.furniture if r == L.SWITCH and (x, y) in f.cells]
    if not switches:
        out.append("no light switch")
    elif all(c in solid for c in switches):
        out.append("light switch behind a standing piece")
    counters = [p for p in pieces if p[0] in COUNTERS]
    if kind in NEEDS_TILL and not counters:
        out.append("no counter")
    behind = set()
    for r, x, y, o in counters:
        dx, dy = STEP[o]
        b = (x + dx, y + dy)
        if b in f.cells and b not in solid:
            behind.add(b)
    if kind not in NEEDS_TILL:
        behind = set()
    elif counters and not behind:
        out.append("no staff side behind the counter")
    back = [d[1] for d in f.doors if d[3] and plan.rooms[d[3] - 1].kind in BACK_ROOMS] or [d[1] for d in f.doors]
    if behind and back:
        staff_seen = set().union(*(f.reach(b) for b in back if b not in solid)) if any(
            b not in solid for b in back) else set()
        if not behind & staff_seen:
            out.append("staff side not reached from the back")
    tills = [p for p in plan.furniture if p[0] in TILLS and (p[1], p[2]) in f.cells]
    most = 2 if kind == "corner_shop" and len(f.cells) >= BIG_SHOP else 1
    if kind in NEEDS_TILL and not 1 <= len(tills) <= most:
        out.append(f"{len(tills)} tills")
    if kind == "bar" and counters:
        out += _faces_the_floor(plan, f, counters, solid)
    return out


def _faces_the_floor(plan, f, counters, solid) -> list:
    """A bar's counter faces its floor: every counter's customer side (the square in front of
    it) is floor on the bar's main floor - the biggest stretch of free floor over the bar and
    the rooms opened onto it (open edges, not doors) - and the run faces FLOOR_ROWS of floor."""
    g = plan.grid
    group, todo = {f.idx}, [f.idx]
    while todo:
        r = todo.pop()
        for x, y, d in plan.open_edge:
            a, b = ((x - 1, y), (x, y)) if d == "W" else ((x, y - 1), (x, y))
            if all(0 <= q[1] < len(g) and 0 <= q[0] < len(g[0]) for q in (a, b)):
                for p, q in ((a, b), (b, a)):
                    if g[p[1]][p[0]] == r and g[q[1]][q[0]] and g[q[1]][q[0]] not in group:
                        group.add(g[q[1]][q[0]])
                        todo.append(g[q[1]][q[0]])
    free = {(x, y) for y, row in enumerate(g) for x, v in enumerate(row) if v in group}
    for p in plan.furniture:            # the standing pieces (a stool at the counter is where you stand)
        r, x, y, o = p
        if r != "chair" and f.C.FURNITURE_LAYERS.get(r, "Furniture") == "Furniture" and r not in ON_TOP \
                and r in f.C.FURNITURE and o in f.C.FURNITURE[r]:
            free -= set(f.L._cells_for(r, x, y, o))
    passes = set(plan.open_edge)

    def link(a, b):
        if g[a[1]][a[0]] == g[b[1]][b[0]]:
            return True
        e = (max(a[0], b[0]), a[1], "W") if a[1] == b[1] else (a[0], max(a[1], b[1]), "N")
        return e in passes
    regions, seen = [], set()
    for c in sorted(free):
        if c in seen:
            continue
        part, todo = set(), [c]
        while todo:
            q = todo.pop()
            if q in part or q not in free:
                continue
            part.add(q)
            for n in ((q[0] + 1, q[1]), (q[0] - 1, q[1]), (q[0], q[1] + 1), (q[0], q[1] - 1)):
                if n in free and n not in part and link(q, n):
                    todo.append(n)
        seen |= part
        regions.append(part)
    main = max(regions, key=len) if regions else set()
    out, ahead = [], 0
    at = {(x, y) for _r, x, y, _o in counters}
    for r, x, y, o in counters:
        dx, dy = STEP[OPPOSITE[o]]
        c = (x + dx, y + dy)
        if c in at:
            continue                    # (an L's corner: the leg in front of it)
        if c not in main:
            out.append(f"{r} at {x},{y} faces no floor")
            break
        ahead = max(ahead, _floor_ahead(plan, c, o))
    if not out and (ahead < FLOOR_MIN or ahead < FLOOR_ROWS and _bar_next_door(plan, f.idx)):
        out.append(f"the counter faces a wall {ahead} squares away" +
                   (", the bar next door shut off" if ahead >= FLOOR_MIN else ""))
    return out


def _bar_next_door(plan, idx) -> bool:
    """Another bar across a wall of COUNTER_MIN squares or more (not opened) from bar idx."""
    g = plan.grid
    n = collections.Counter()
    for y, row in enumerate(g):
        for x, v in enumerate(row):
            for e, (nx, ny) in (((x, y, "W"), (x - 1, y)), ((x, y, "N"), (x, y - 1))):
                if 0 <= nx < len(row) and 0 <= ny < len(g) and e not in plan.open_edge:
                    a, b = v, g[ny][nx]
                    if idx in (a, b) and a != b and a and b and plan.rooms[(b if a == idx else a) - 1].kind == "bar":
                        n[b if a == idx else a] += 1
    return any(k >= COUNTER_MIN for k in n.values())


def _walk(plan, solid) -> set:
    """The squares reached from the building's outside doors (else all its doors), through
    doors and open edges only between rooms, round the standing pieces."""
    g = plan.grid
    h, w = len(g), len(g[0])
    passes = set(plan.doors) | set(plan.open_edge)

    def room(c):
        return g[c[1]][c[0]] if 0 <= c[0] < w and 0 <= c[1] < h else 0

    def link(a, b):
        if room(a) == room(b):
            return True
        e = (max(a[0], b[0]), a[1], "W") if a[1] == b[1] else (a[0], max(a[1], b[1]), "N")
        return e in passes
    starts, inner = [], []
    for x, y, d in plan.doors:
        a, b = ((x - 1, y), (x, y)) if d == "W" else ((x, y - 1), (x, y))
        for c, o in ((a, b), (b, a)):
            if room(c) and c not in solid:
                (starts if not room(o) else inner).append(c)
    seen, todo = set(), list(starts or inner)
    while todo:
        c = todo.pop()
        if c in seen or not room(c) or c in solid:
            continue
        seen.add(c)
        for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
            if n not in seen and link(c, n):
                todo.append(n)
    return seen
