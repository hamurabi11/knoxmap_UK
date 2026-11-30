"""KnoxMap UK: the small shops' and pubs' fronts outside (asset_creator/commercial_kit:
chippy.py, corner_shop.py, pub_decor.py; user 2026-10-29).

Keyed on the front's trade (regional_uk `uk_trade`, export_regional's from the fascia's
sign) and a pub's kind (regional_uk `uk_pub`, export_regional `pub_kind`, else "inn"):

    fish_chips              the projecting fish sign on the front's end square, the fish
                            plaque on the wall just past the front, cards in the window
                            (OPEN by the door, opening times, eat in), the A-board
    newsagent, convenience  the ice cream sign on the end square, the small-ads and
                            papers-delivered cards, the headline A-board, crates under
                            the window
    inn                     hanging baskets either side of its doors, its A-board (its
                            hanging sign is the street's, town_centre.pub_signs; its
                            timber benches beer_gardens.py's)
    estate                  its brewery's lightbox (3 squares) on the street wall beside
                            the front, grilles on its ground-floor windows, its A-board;
                            steel picnic tables in its garden (beer_gardens.py reads
                            ESTATE_RECTS)

Where (the user's rules): the front is read off the building's own .tbx - its UK shop
front's wall squares (tbx.py lays them with the front's own wall entries), its doors and
windows - so a wall piece goes only on a real outside wall square: on a front facing south
or east the pieces for a north or west wall (the square outside's own edge, as the fascias),
on one facing north or west those for a south or east wall (chippy.py / corner_shop.py BACK,
front_backs.py; vanilla's walls_decoration_01_38 / 39 for their properties). A-boards and crates stand only on a pavement square touching the
front (pale concrete or paving, or roadside's pavement), never on a road or a kerb
(structures.json's street_curbs), nor where the street furniture is, nor on a door's
square or the square either side of it. Laid as storefront_uk lays a superstore's front:
loose tiles in tile-only lots, after every building has its tiles.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from generator import pz_colors as C

from ukdirs import assets as _assets          # asset_creator, if there is one (KnoxMap UK)

BUILT = _assets("commercial_kit", "built") or ""
ROAD = {C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE, C.DARK_ASPHALT}
PAVEMENT = {C.PALE_CONCRETE, C.PAVING}
# squares the street kit holds (a kerb, a lamp, a sign): nothing of the shop's on them
STREET_KIT = ("street_curbs", "street_furniture", "road_signs", "pub_signs", "street_lighting",
              "street_trafficlines", "street_drains")
WALL_LAYER, SIGN_LAYER, FLOOR_LAYER = "WallFurniture3", "WallFurniture4", "Furniture"
DOOR_CLEAR = 1           # squares either side of a door kept clear (and the door's own)
CRATES = 2
SIGN_OUT = 6          # squares out from its front a pub's post sign may stand
BASKET_DOORS = 1      # an inn's doors that get a basket either side: its main door
CHIPPY_CARDS = ("uk_chippy_card_open", "uk_chippy_card_hours", "uk_chippy_card_eat_in")
SHOP_CARDS = ("uk_shop_card_small_ads", "uk_shop_card_papers")
SHOP_TRADES = {"newsagent", "convenience"}
# estate pubs this run, for their gardens' steel tables (beer_gardens.py): (x0, y0, w, h)
ESTATE_RECTS: list = []
SIGN_SHEET_PREFIX = "pub_signs_uk_01_"
# inns short of their sign or baskets this run, and why (storefront_uk prints them)
SHORT: list = []


def _load(name: str) -> dict:
    try:
        with open(os.path.join(BUILT, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def kits() -> dict:
    """The pieces by part. A pub's: pub_decor.json's (facing S / E, on a north or west wall)
    with front_backs.json's (facing N / W, on a south or east wall) merged in."""
    pub = {k: dict(v) for k, v in (_load("pub_decor.json").get("parts") or {}).items()}
    for k, v in (_load("front_backs.json").get("parts") or {}).items():
        pub.setdefault(k, {}).update(v)
    return {"chippy": (_load("chippy.json").get("furniture") or {}),
            "shop": (_load("corner_shop.json").get("furniture") or {}),
            "pub": pub}


# --- a building's front, off its .tbx ----------------------------------------------------------

_ATTR = re.compile(r'(\w+)="([^"]*)"')


def read_tbx(path: str) -> dict | None:
    """The ground floor of a .tbx: its rooms grid, the UK shop front's wall edges, its doors
    and windows. Edges as tbx.py's storeys have them: (x, y, d), d "N" a square's north edge,
    "W" its west (the file's wall objects say "W" for a north edge, "N" for a west one)."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    entries = re.findall(r'<tile_entry category="([^"]+)">(.*?)</tile_entry>', text, re.S)
    front_ids = {k + 1 for k, (cat, body) in enumerate(entries)
                 if cat == "exterior_walls" and re.search(r'enum="West" tile="shopfronts_uk_', body)}
    m = re.search(r"<floor>(.*?)</floor>", text, re.S)
    if not m:
        return None
    floor = m.group(1)
    rm = re.search(r"<rooms>(.*?)</rooms>", floor, re.S)
    grid = [[int(v) for v in line.strip().rstrip(",").split(",") if v != ""]
            for line in (rm.group(1).strip().splitlines() if rm else []) if line.strip()]
    front, doors, windows = set(), [], []
    for attrs in re.findall(r"<object ([^>]*)/>", floor):
        a = dict(_ATTR.findall(attrs))
        x, y = int(a.get("x", 0)), int(a.get("y", 0))
        kind = a.get("type")
        if kind == "wall" and int(a.get("Tile", 0)) in front_ids:
            d = "N" if a.get("dir") == "W" else "W"
            for k in range(int(a.get("length", 1))):
                front.add((x + k, y, d) if d == "N" else (x, y + k, d))
        elif kind == "door":
            doors.append((x, y, a.get("dir")))
        elif kind == "window":
            windows.append((x, y, a.get("dir")))
    return {"grid": grid, "front": front, "doors": doors, "windows": windows}


class Front:
    """A building's edges: which are outside walls, which way each faces, the square outside."""

    def __init__(self, info: dict):
        self.grid = info["grid"]
        self.doors = {(x, y, d) for x, y, d in info["doors"]}
        self.windows = {(x, y, d) for x, y, d in info["windows"]}
        self.front = info["front"]

    def room(self, x, y) -> bool:
        return 0 <= y < len(self.grid) and 0 <= x < len(self.grid[y]) and self.grid[y][x] > 0

    def face(self, x, y, d) -> str | None:
        """S / N / E / W: the way an outside edge faces; None inside or no wall."""
        a, b = ((x, y - 1), (x, y)) if d == "N" else ((x - 1, y), (x, y))
        ra, rb = self.room(*a), self.room(*b)
        if ra == rb:
            return None
        if d == "N":
            return "S" if ra else "N"
        return "E" if ra else "W"

    @staticmethod
    def outside(x, y, d, face) -> tuple[int, int]:
        """The square outside an edge (the edge is its north or west side when the front
        faces south or east)."""
        if face == "N":
            return x, y - 1
        if face == "W":
            return x - 1, y
        return x, y

    def runs(self) -> list[dict]:
        """The UK front's straight runs, low x / y first: d, fixed, the squares along, its
        face, its doors along it."""
        lines: dict = {}
        for x, y, d in self.front:
            lines.setdefault((d, y if d == "N" else x), []).append(x if d == "N" else y)
        out = []
        for (d, fixed), along in sorted(lines.items()):
            along = sorted(set(along))
            seg = [along[0]]
            for t in along[1:] + [None]:
                if t is not None and t == seg[-1] + 1:
                    seg.append(t)
                    continue
                edge = (lambda tt: (tt, fixed, d)) if d == "N" else (lambda tt: (fixed, tt, d))
                faces = [self.face(*edge(tt)) for tt in seg]
                face = max(set(faces) - {None}, key=faces.count, default=None)
                if face:
                    out.append({"d": d, "fixed": fixed, "along": list(seg), "face": face,
                                "doors": [tt for tt in seg if edge(tt) in self.doors]})
                if t is not None:
                    seg = [t]
        return out

    def edge(self, run, t):
        return (t, run["fixed"], run["d"]) if run["d"] == "N" else (run["fixed"], t, run["d"])

    def street_doors(self, street: str | None) -> list[dict]:
        """No UK front (a pub in an old house front): a run of one square at each outside
        door, the street's side first."""
        out = []
        for x, y, d in sorted(self.doors):
            face = self.face(x, y, d)
            if face:
                t, fixed = (x, y) if d == "N" else (y, x)
                out.append({"d": d, "fixed": fixed, "along": [t], "face": face, "doors": [t]})
        out.sort(key=lambda r: r["face"] != street)
        return out


# a front's face -> (our pieces' key: the wall's edge of the square outside, pub_decor's facing).
# A front facing north or west has its wall on the south or east edge of the square outside
# (the S / E pieces, chippy.py BACK, front_backs.py): from the game's camera a flat piece there
# shows its back, as vanilla's own do; one standing out from the wall shows whole.
VISIBLE = {"S": ("N", "S"), "E": ("W", "E"), "N": ("S", "N"), "W": ("E", "W")}


# --- placing ---------------------------------------------------------------------------------------

def place_shop_decor(out_dir: str, map_name: str, bdir: str, occupied, decided: list,
                     ground=None, road=None) -> tuple[list, dict]:
    """Every small shop's and pub's front outside (`decided`: Build's buildings); the loose
    tiles (x, y, z, layer, tile) and counts by what was laid."""
    from .bitmaps import read_rgb, same_colour
    ESTATE_RECTS.clear()
    todo = [d for d in decided if _kind(d[11] or {})]
    counts: dict = {}
    if not todo:
        return [], counts
    kit = kits()
    if not any(kit.values()):
        return [], counts
    if ground is None:
        bmp = os.path.join(out_dir, f"{map_name}.bmp")
        if not os.path.exists(bmp):
            return [], counts
        ground = read_rgb(bmp)
    H, W = ground.shape[:2]
    pave = np.zeros((H, W), bool)
    for colour in PAVEMENT:
        pave |= same_colour(ground, colour)
    rs = os.path.join(out_dir, f"{map_name}_roadside.npz")
    if os.path.exists(rs):
        try:
            p = np.load(rs)["pavement"]
            pave[:p.shape[0], :p.shape[1]] |= p[:H, :W]
        except (KeyError, ValueError, OSError):
            pass
    if road is None:
        road = np.zeros((H, W), bool)
        for colour in ROAD:
            road |= same_colour(ground, colour)
    kerb = _street_kit(out_dir, map_name, H, W)
    taken: set = set()
    tiles: list = []
    order = pub_order()
    ours = outside_tiles(kit)
    signed = _signs_laid(out_dir, map_name, order)          # pub key -> its hanging sign is up
    pubs: dict = {}                                          # pub -> {"sign": bool, "baskets": n, "kind"}
    for d in todo:
        style = d[11] or {}
        info = read_tbx(os.path.join(bdir, d[0]))
        if not info:
            continue
        kind = _kind(style)
        if kind == "estate":
            ESTATE_RECTS.append((d[2], d[3], d[4], d[5]))
        lay = _Lay(d[2], d[3], Front(info), occupied, pave & ~road & ~kerb, taken, W, H)
        try:
            if kind == "chippy":
                _chippy(lay, kit["chippy"], counts)
            elif kind == "shop":
                _shop(lay, kit["shop"], counts)
            elif kind in ("inn", "estate"):
                key = pub_key(style, d[13] if len(d) > 13 else "", order)
                pub = pubs.setdefault(key or f"building {d[0]}", {"sign": bool(key and key in signed),
                                                                   "baskets": 0, "kind": kind, "rects": []})
                pub["rects"].append((d[2], d[3], d[4], d[5]))
                pub.setdefault("name", d[13] if len(d) > 13 and d[13] else d[0])
                before = counts.get("baskets", 0)
                _pub(lay, kit["pub"], kind, style, counts)
                pub["baskets"] += counts.get("baskets", 0) - before
                if key in order and not pub["sign"]:
                    # its hanging sign, where the street's furniture laid none (a pub mapped on its
                    # outline, not a point: town_centre.pub_signs reads OSM's points only)
                    pub["sign"] = _hanging_sign(lay, key, order)
                    _count(counts, "hanging signs", pub["sign"])
        except KeyError:                     # a kit built without the piece: that piece left out
            pass
        tiles += own_lot(os.path.join(bdir, d[0]), d[2], d[3], lay.out, ours)
        counts[kind + "s"] = counts.get(kind + "s", 0) + 1
    # a pub building with no name of its own (its neighbour's use point, the pub's other building:
    # Odiham's Waterwitch) is the named pub beside it
    for k in [k for k in pubs if k.startswith("building ")]:
        near = [v for kk, v in pubs.items() if not kk.startswith("building ")
                and any(_touch(a, b) for a in pubs[k]["rects"] for b in v["rects"])]
        if near:
            near[0]["baskets"] += pubs.pop(k)["baskets"]
    inns = [v for v in pubs.values() if v["kind"] == "inn"]
    SHORT[:] = [f"{k} ({v['name']}): " + ", ".join(
        w for w, bad in (("no sign" + ("" if k in order else ", no board in PUBS"), not v["sign"]),
                         ("no baskets", not v["baskets"])) if bad)
        for k, v in sorted(pubs.items()) if v["kind"] == "inn" and (not v["sign"] or not v["baskets"])]
    if inns:
        counts["inns signed"] = sum(1 for v in inns if v["sign"])
        counts["inns with baskets"] = sum(1 for v in inns if v["baskets"])
        counts["inns with both"] = sum(1 for v in inns if v["sign"] and v["baskets"])
        counts["inn pubs"] = len(inns)
    return tiles, counts


def _touch(a, b, gap=3) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax - gap < bx + bw and bx - gap < ax + aw and ay - gap < by + bh and by - gap < ay + ah


# --- the pieces on the building's own squares go in its own .tbx ----------------------------------
# A loose lot's tiles and a building's user tiles share one channel when the lots are composed
# (buildtiles.compose_lots / knoxlots: a later lot's painted tiles take a square's), so on the
# building's own outside row a basket and the fascia over it could not both stay (the real
# rebuild, 2026-10-29: 15 of Odiham's 28 pieces and 56 of Alton's 131 gone). On the building's
# own squares they are painted into its .tbx, on layers of their own, beside its fascia.
# the outside pieces' parts (only these are ever cleared from a .tbx: an inside fitting on the
# same sheets is the fit-out's)
OUTSIDE_PARTS = {"chippy": ("uk_chippy_sign", "uk_chippy_fish_sign", "uk_chippy_fish_plaque", "uk_chippy_a_board")
                 + CHIPPY_CARDS,
                 "shop": ("uk_ice_cream_sign", "uk_headline_board", "uk_bread_trays", "uk_milk_crates") + SHOP_CARDS,
                 "pub": ("hanging_basket", "grille", "a_board_inn", "a_board_estate")}


def outside_tiles(kit: dict) -> set:
    out = set()
    for group, parts in OUTSIDE_PARTS.items():
        for part in parts:
            for v in (kit.get(group, {}).get(part) or {}).values():
                out |= set(v.values()) if isinstance(v, dict) else {v}
    for part, rec in kit.get("pub", {}).items():
        if part.startswith("lightbox_"):
            out |= set(rec.values())
    return out


def _ours(name: str, ours: set) -> bool:
    return name in ours or name.startswith(SIGN_SHEET_PREFIX)
LAYERS_FOR = {WALL_LAYER: ("WallFurniture3", "WallFurniture4", "WallFurniture2"),
              SIGN_LAYER: ("WallFurniture4", "WallFurniture3", "WallFurniture2"),
              FLOOR_LAYER: ("Furniture4", "Furniture3", "Furniture2")}


def own_lot(path: str, x0: int, y0: int, pieces: list, ours: set) -> list:
    """Paint the pieces on the building's own squares (its .tbx grid, a square wider and taller
    than it) into its .tbx (ground floor); return the rest, for the loose lots. A piece laid by
    an earlier run is cleared first, so a building kept from Build's cache is not doubled."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return pieces
    head = re.search(r'<building [^>]*width="(\d+)" height="(\d+)"', text)
    m = re.search(r"<floor>(.*?)</floor>", text, re.S)
    if not head or not m:
        return pieces
    w, h = int(head.group(1)), int(head.group(2))
    mine = [p for p in pieces if p[2] == 0 and 0 <= p[0] - x0 <= w and 0 <= p[1] - y0 <= h]
    rest = [p for p in pieces if p not in mine]
    um = re.search(r"<user_tiles>(.*?)</user_tiles>", text, re.S)
    names = re.findall(r'<tile tile="([^"]+)"/>', um.group(1)) if um else []
    floor = m.group(1)
    grids, order = {}, []
    for lm in re.finditer(r'<tiles layer="([^"]+)">(.*?)</tiles>', floor, re.S):
        vals = [int(v) for v in re.split(r"[,\s]+", lm.group(2).strip()) if v]
        if len(vals) != (w + 1) * (h + 1):
            return pieces                                      # not a grid we understand: leave it
        grids[lm.group(1)] = vals
        order.append(lm.group(1))
    if not mine and not any(0 < v <= len(names) and _ours(names[v - 1], ours)
                            for g in grids.values() for v in g):
        return rest
    for g in grids.values():                                   # an earlier run's pieces out
        for i, v in enumerate(g):
            if 0 < v <= len(names) and _ours(names[v - 1], ours):
                g[i] = 0
    index = {n: i + 1 for i, n in enumerate(names)}
    for X, Y, _z, layer, tile in mine:
        i = (Y - y0) * (w + 1) + (X - x0)
        for name in LAYERS_FOR.get(layer, (layer,)):
            g = grids.setdefault(name, [0] * ((w + 1) * (h + 1)))
            if name not in order:
                order.append(name)
            if not g[i]:
                if tile not in index:
                    names.append(tile)
                    index[tile] = len(names)
                g[i] = index[tile]
                break
        else:
            rest.append((X, Y, 0, layer, tile))                # every layer taken: a loose tile after all

    def grid_text(vals):
        rows = [",".join(str(v) for v in vals[r * (w + 1):(r + 1) * (w + 1)]) for r in range(h + 1)]
        return "\n" + ",\n".join(rows) + "\n"
    body = re.sub(r'\s*<tiles layer="[^"]+">.*?</tiles>', "", floor, flags=re.S)
    layers = "".join(f'\n  <tiles layer="{n}">{grid_text(grids[n])}</tiles>' for n in order if any(grids[n]))
    # tile layers after the rooms grid, as tbx.py writes them
    if "</rooms>" in body:
        body = body.replace("</rooms>", "</rooms>" + layers, 1)
    else:
        body = layers + body
    users = " <user_tiles>\n" + "".join(f'  <tile tile="{n}"/>\n' for n in names) + " </user_tiles>"
    text = text[:m.start(1)] + body + text[m.end(1):]
    if um:
        text = re.sub(r" ?<user_tiles>.*?</user_tiles>", lambda _m: users, text, count=1, flags=re.S)
    elif " <used_tiles>" in text:
        text = text.replace(" <used_tiles>", users + "\n <used_tiles>", 1)
    else:                                                      # (before the first floor)
        k = text.index("<floor>")
        k = text.rfind("\n", 0, k) + 1
        text = text[:k] + users + "\n" + text[k:]
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return rest


def painted(path: str, x0: int, y0: int, ours: set) -> list:
    """The outside pieces own_lot painted into a .tbx, as (x, y, 0, layer, tile) on the map
    ("Furniture" for the free-standing ones' layers)."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return []
    head = re.search(r'<building [^>]*width="(\d+)" height="(\d+)"', text)
    m = re.search(r"<floor>(.*?)</floor>", text, re.S)
    um = re.search(r"<user_tiles>(.*?)</user_tiles>", text, re.S)
    if not head or not m or not um:
        return []
    w = int(head.group(1))
    names = re.findall(r'<tile tile="([^"]+)"/>', um.group(1))
    out = []
    for lm in re.finditer(r'<tiles layer="([^"]+)">(.*?)</tiles>', m.group(1), re.S):
        layer = lm.group(1)
        vals = [int(v) for v in re.split(r"[,\s]+", lm.group(2).strip()) if v]
        for i, v in enumerate(vals):
            if 0 < v <= len(names) and _ours(names[v - 1], ours):
                y, x = divmod(i, w + 1)
                out.append((x0 + x, y0 + y, 0, "Furniture" if layer.startswith("Furniture") else layer, names[v - 1]))
    return out


# --- a pub's hanging sign ----------------------------------------------------------------------------
SIGN_SHEET = SIGN_SHEET_PREFIX


def pub_order() -> list:
    """asset_creator pubs.PUBS's keys in order: a pub's sign is its place in it, two sprites each
    (its board facing N-S, then E-W), as roadgraph/town_centre.py's PUBS."""
    path = _assets("src", "pubs.py")
    if not path or not os.path.exists(path):
        return []
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ac_pubs", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001 - no pubs: no signs
        return []
    return list(getattr(mod, "PUBS", {}))


def _slug(name: str) -> str:
    s = "".join(c if c.isalnum() else "_" for c in (name or "").lower()).strip("_")
    s = s[4:] if s.startswith("the_") else s
    return "_".join(p for p in s.split("_") if p)


def pub_key(style: dict, name: str, order: list) -> str | None:
    """A pub's key in PUBS: its fascia's (pub_<key>), else its OSM name's."""
    sign = (style.get("uk_fascia") or {}).get("sign") or ""
    if sign.startswith("pub_") and sign[4:] in order:
        return sign[4:]
    k = _slug(name)
    return k if k in order else None


def _signs_laid(out_dir, map_name, order) -> set:
    """The pubs whose hanging sign the street's furniture already laid (structures.json)."""
    try:
        with open(os.path.join(out_dir, f"{map_name}_structures.json"), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return set()
    got = set()
    for t in data.get("tiles", []):
        name = str(t[4]) if isinstance(t, (list, tuple)) and len(t) >= 5 else ""
        if name.startswith(SIGN_SHEET):
            k = int(name[len(SIGN_SHEET):]) // 2
            if k < len(order):
                got.add(order[k])
    return got


def _hanging_sign(lay, key, order) -> bool:
    """Its post sign on the pavement touching its front, clear of the doors, the board along
    the street (town_centre.pub_sign's way: board N-S on a street running north-south)."""
    run = _main_run(lay)
    runs = ([run] if run else []) + lay.f.street_doors(None)[:1]
    for r in runs:
        board = "E" if r["d"] == "N" else "S"
        tile = f"{SIGN_SHEET}{2 * order.index(key) + (0 if board == 'S' else 1)}"
        if _stand_somewhere(lay, r, tile):
            return True
        # a short front all door (the Eight Bells): a post stands out on the pavement instead,
        # up to SIGN_OUT squares from the front, the nearest its middle, off each door's path
        mid = (r["along"][0] + r["along"][-1]) / 2
        e0 = lay.f.edge(r, r["along"][0])
        ox, oy = Front.outside(*e0, r["face"])
        step = {"S": (0, 1), "N": (0, -1), "E": (1, 0), "W": (-1, 0)}[r["face"]]
        spots = []
        for out in range(0, SIGN_OUT):
            for t in range(r["along"][0] - 3, r["along"][-1] + 4):
                if any(abs(t - dt) <= DOOR_CLEAR for dt in r["doors"]) and out < 2:
                    continue                                   # clear of the door and the step out of it
                if t in r["doors"]:
                    continue                                   # never on a door's path
                along = (t - r["along"][0], 0) if r["d"] == "N" else (0, t - r["along"][0])
                x, y = ox + along[0] + step[0] * out, oy + along[1] + step[1] * out
                spots.append((out + abs(t - mid) * 0.5, x, y))
        for _k, x, y in sorted(spots):
            if lay.ground_free(x, y):
                X, Y = lay.world(x, y)
                lay.out.append((X, Y, 0, FLOOR_LAYER, tile))
                lay.taken.add((X, Y))
                lay.occupied[Y, X] = True
                return True
    return False


def _kind(style: dict) -> str | None:
    if style.get("uk_pub"):
        return style["uk_pub"] if style["uk_pub"] in ("inn", "estate") else "inn"
    trade = style.get("uk_trade")
    if trade == "fish_chips":
        return "chippy"
    if trade in SHOP_TRADES:
        return "shop"
    return None


def _street_kit(out_dir, map_name, H, W) -> np.ndarray:
    """Squares structures.json gives a kerb or a piece of street furniture."""
    m = np.zeros((H, W), bool)
    try:
        with open(os.path.join(out_dir, f"{map_name}_structures.json"), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return m
    for t in data.get("tiles", []):
        if isinstance(t, (list, tuple)) and len(t) >= 5 and str(t[4]).startswith(STREET_KIT):
            x, y = int(t[0]), int(t[1])
            if 0 <= x < W and 0 <= y < H:
                m[y, x] = True
    return m


class _Lay:
    def __init__(self, x0, y0, front, occupied, pavement, taken, W, H):
        self.x0, self.y0, self.f = x0, y0, front
        self.occupied, self.pavement, self.taken, self.W, self.H = occupied, pavement, taken, W, H
        self.out: list = []
        self.walls: set = set()

    def world(self, x, y):
        return self.x0 + x, self.y0 + y

    def ground_free(self, x, y) -> bool:
        X, Y = self.world(x, y)
        return (0 <= X < self.W and 0 <= Y < self.H and self.pavement[Y, X] and not self.occupied[Y, X]
                and (X, Y) not in self.taken)

    def wall_ok(self, run, t) -> bool:
        """An outside wall square on a seen front, not a door, its outside square not a
        building (a party wall's) and free of another of our wall pieces."""
        e = self.f.edge(run, t)
        face = self.f.face(*e)
        if face != run["face"] or face not in VISIBLE or e in self.f.doors or e in self.walls:
            return False
        X, Y = self.world(*Front.outside(*e, face))
        return 0 <= X < self.W and 0 <= Y < self.H and not self.occupied[Y, X]

    def wall(self, run, t, tile, layer=WALL_LAYER) -> bool:
        if not tile or not self.wall_ok(run, t):
            return False
        e = self.f.edge(run, t)
        X, Y = self.world(*Front.outside(*e, run["face"]))
        self.out.append((X, Y, 0, layer, tile))
        self.walls.add(e)
        return True

    def near_door(self, run, t) -> bool:
        return any(abs(t - dt) <= DOOR_CLEAR for dt in run["doors"])

    def stand(self, run, t, tile) -> bool:
        """A free-standing piece on the pavement square touching the front at t."""
        e = self.f.edge(run, t)
        if not tile or self.f.face(*e) != run["face"] or self.near_door(run, t):
            return False
        x, y = Front.outside(*e, run["face"])
        if not self.ground_free(x, y):
            return False
        X, Y = self.world(x, y)
        self.out.append((X, Y, 0, FLOOR_LAYER, tile))
        self.taken.add((X, Y))
        self.occupied[Y, X] = True
        return True


def _one(rec: dict | None, orient: str) -> str | None:
    """A one-square piece's tile in a facing (chippy.json's {orient: {"0,0": tile}})."""
    got = (rec or {}).get(orient)
    if isinstance(got, dict):
        return got.get("0,0")
    return got


def _main_run(lay: _Lay) -> dict | None:
    runs = [r for r in lay.f.runs() if r["face"] in VISIBLE]
    return max(runs, key=lambda r: len(r["along"]), default=None)


def _board_key(run) -> str:
    """Our A-boards stand square to the front, read along the pavement: on a north or south
    front lettered east and west ("W"), on an east or west front north and south ("N")."""
    return "W" if run["d"] == "N" else "N"


def _stand_somewhere(lay, run, tile, prefer=None) -> bool:
    order = list(run["along"])
    if prefer is not None:
        order.sort(key=lambda t: abs(t - prefer))
    # a square or two past the front's ends, still touching the building
    order += [run["along"][0] - 1, run["along"][-1] + 1]
    return any(lay.stand(run, t, tile) for t in order)


def _glazed(lay, run) -> list[int]:
    """The front's glazed squares: its run less its doors and its two end squares (their
    pilasters), the ones by a door first."""
    inner = [t for t in run["along"][1:-1] if t not in run["doors"]] or \
            [t for t in run["along"] if t not in run["doors"]]
    return sorted(inner, key=lambda t: min((abs(t - dt) for dt in run["doors"]), default=0))


def _end_sign(lay, run, tile) -> bool:
    """A projecting sign on the front's end square (its far end from the low x / y), else
    the square in from it."""
    ends = [run["along"][-1], run["along"][0]] if len(run["along"]) > 1 else run["along"]
    return any(lay.wall(run, t, tile, SIGN_LAYER) for t in ends)


def _count(counts, key, n=1):
    counts[key] = counts.get(key, 0) + n


def _chippy(lay, kit, counts) -> None:
    run = _main_run(lay)
    if not run:
        return
    o = VISIBLE[run["face"]][0]
    _count(counts, "signs", _end_sign(lay, run, _one(kit["uk_chippy_fish_sign"], o)))
    # the fish plaque on the wall just past the front's start (the sign is at its end)
    for t in (run["along"][0] - 1, run["along"][-1] + 1):
        if lay.wall(run, t, _one(kit["uk_chippy_fish_plaque"], o)):
            _count(counts, "plaques")
            break
    for t, card in zip(_glazed(lay, run), CHIPPY_CARDS):
        _count(counts, "cards", lay.wall(run, t, _one(kit[card], o)))
    _count(counts, "a_boards", _stand_somewhere(lay, run, _one(kit["uk_chippy_a_board"], _board_key(run))))


def _shop(lay, kit, counts) -> None:
    run = _main_run(lay)
    if not run:
        return
    board = _one(kit.get("uk_headline_board"), _board_key(run))
    o = VISIBLE[run["face"]][0]
    _count(counts, "signs", _end_sign(lay, run, _one(kit["uk_ice_cream_sign"], o)))
    for t, card in zip(_glazed(lay, run), SHOP_CARDS):
        _count(counts, "cards", lay.wall(run, t, _one(kit[card], o)))
    _count(counts, "a_boards", _stand_somewhere(lay, run, board, prefer=run["along"][0]))
    # crates under the window, the far end from the board, clear of the door
    crates = [_one(kit.get("uk_bread_trays"), "N"), _one(kit.get("uk_milk_crates"), "N")]
    n = 0
    for t in list(reversed(_glazed(lay, run))) + [run["along"][-1] + 1, run["along"][0] - 1]:
        if n >= CRATES:
            break
        if lay.stand(run, t, crates[n % 2]):
            n += 1
    _count(counts, "crates", n)


def _pub(lay, kit, kind, style, counts) -> None:
    runs = [r for r in lay.f.runs() if r["doors"]] or lay.f.street_doors(style.get("street_side"))
    run = _main_run(lay) or (runs[0] if runs else None)
    if not run:
        return
    boards = kit.get(f"a_board_{kind}") or {}
    # (free-standing, drawn facing S and E: a north front's board faces S, a west front's E)
    board = boards.get(VISIBLE[run["face"]][1]) or boards.get("S" if run["d"] == "N" else "E")
    if kind == "inn":
        # hanging baskets either side of its main doors (BASKET_DOORS) on a seen front
        doors = 0
        for r in sorted(runs, key=lambda r: r is not run):
            if r["face"] not in VISIBLE:
                continue
            basket = (kit.get("hanging_basket") or {}).get(VISIBLE[r["face"]][1])
            mid = (r["along"][0] + r["along"][-1]) / 2
            for dt in sorted(r["doors"], key=lambda t: abs(t - mid)):     # the middle door first
                if doors >= BASKET_DOORS:
                    break
                # either side of the door, else a square further out (a door at the front's end,
                # or beside another door): a door none of whose squares takes one gives way to the next
                hung = 0
                for side in (-1, 1):
                    hung += any(lay.wall(r, dt + side * k, basket, SIGN_LAYER) for k in (1, 2))
                _count(counts, "baskets", hung)
                doors += bool(hung)
    else:
        _count(counts, "lightboxes", _lightbox(lay, kit, run, style))
        grille = kit.get("grille") or {}
        for x, y, d in sorted(lay.f.windows):
            face = lay.f.face(x, y, d)
            if face in VISIBLE and (x, y, d) not in lay.f.front:
                g = grille.get(VISIBLE[face][1])
                r = {"d": d, "fixed": y if d == "N" else x, "along": [x if d == "N" else y], "face": face,
                     "doors": []}
                _count(counts, "grilles", lay.wall(r, r["along"][0], g))
    _count(counts, "a_boards", _stand_somewhere(lay, run, board))


def _lightbox(lay, kit, run, style) -> bool:
    """The brewery's lightbox, three squares of the street wall in a row beside the shop front
    (the fascia is on the front itself), low x / y first as a fascia's run."""
    if run["face"] not in VISIBLE:
        return False
    brewery = _brewery(style)
    parts = kit.get(f"lightbox_{brewery}") or next((v for k, v in kit.items() if k.startswith("lightbox_")), None)
    if not parts:
        return False
    f = VISIBLE[run["face"]][1]
    span = range(run["along"][0] - 8, run["along"][-1] + 9)
    ok = [t for t in span if t not in run["along"] and lay.wall_ok(run, t)]
    for t in ok:
        if t + 1 in ok and t + 2 in ok:
            return all(lay.wall(run, t + k, parts.get(f"{f}_{k}")) for k in range(3))
    return False


def _brewery(style) -> str | None:
    """The pub's brewery's key (asset_creator names.brewery_of, by its sign's key)."""
    sign = ((style.get("uk_fascia") or {}).get("sign") or "")
    if not sign.startswith("pub_"):
        return None
    try:
        import sys
        kit_dir = _assets("commercial_kit")
        if kit_dir and kit_dir not in sys.path:
            sys.path.insert(0, kit_dir)
        import names as NM           # asset_creator/commercial_kit/names.py
        return NM.brewery_of(sign[4:])[0]
    except Exception:  # noqa: BLE001 - no asset_creator: the first lightbox there is
        return None
