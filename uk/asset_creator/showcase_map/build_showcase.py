"""KnoxMap UK showcase: a small sandbox map of the UK houses by era and the garden assets.

    cd Mapping/Knoxmap
    .venv/Scripts/python.exe ../../asset_creator/showcase_map/build_showcase.py [--install] [--no-pictures]
        [--no-standard] [--standard-reuse]

Nothing is built afresh. The best home of each housing style is found in the built UK maps (Alton,
Odiham, Country: `Mapping/Knoxmap/output/<map>`), and its plot is copied square for square out of the
compiled lots: the house (with any house it is joined to: a semi's other half, the rest of a terrace),
its garden, front path and boundary. So what the showcase shows is exactly what the real maps have.
The copies are laid out as a gallery, one row per era (oldest at the top), on grass with paved paths
between them. Below the houses is a garden yard: real examples of each garden feature Build lays
(sheds, greenhouses, ponds, veg beds, play things...), several variants of each, copied the same way,
then any sprite of the garden sheets the showcase still lacks, laid on its own.

Below the copied houses, the standard houses (standard_houses.py): every house style on the same
footprints - a detached 9 x 7 gabled house, a square 7 x 7 one hipped where the style can be, a
terrace of three for terraced styles, a 10 x 11 house with rooms in the roof and dormers, a 9 x 7
house turned round to show its conservatory - facing the camera on the same plot, so only the style
differs. They are built afresh by Build on a mini map of their own (build/standard_map), with
export_regional's own house parts, whichever knoxbuild is first on the path; --standard-reuse takes
that mini map as last built, --no-standard leaves them out.

A house's pick can be fixed in `picks.json` ({"style": "Map name:tbx file"}); otherwise the score
below picks it (garden richness, a garden type not yet shown, size).

Writes:
- build/showcase_map: the map mod (`knoxmap_uk_showcase`, needs KnoxMapUK_Tiles); --install copies it
  into ~/Zomboid/mods.
- out/: catalogue.png (every exhibit drawn, captioned), catalogue.json (each exhibit's world square,
  source and garden), overview.png (the whole map, small).
World cells 134-139 x 0-5 (256 tiles): clear of vanilla, the UK maps and the test maps (2026-11-15).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import re
import shutil
import sys

import numpy as np
import scipy.ndimage as ndi
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PZ = os.path.normpath(os.path.join(HERE, "..", ".."))
KNOX = os.path.join(PZ, "Mapping", "Knoxmap")
sys.path.insert(0, KNOX)
sys.path.insert(0, os.path.join(KNOX, "tools"))
from tools.lotcheck import read_tdef_props  # noqa: E402
from tools.lotio import Cell  # noqa: E402
from tools.map_source import map_origin  # noqa: E402
import standard_houses as STD  # noqa: E402

SOURCES = ["Alton_cut_cost_front", "Odiham_cut_cost_front", "Country_cut_cost_front"]
# --source NAME=DIR: read that map from another folder (a test build of it), not output/NAME.
SOURCE_DIRS: dict[str, str] = {}


def source_dir(name: str) -> str:
    return SOURCE_DIRS.get(name) or os.path.join(KNOX, "output", name)
CELL0 = (134, 0)                        # the showcase's NW cell (256 tiles)
MOD_ID, MAP_NAME = "knoxmap_uk_showcase", "KnoxMap UK Showcase"
BUILD = os.path.join(HERE, "build", MOD_ID)
OUT = os.path.join(HERE, "out")
TILES = os.path.join(os.path.expanduser("~"), "Zomboid", "mods", "KnoxMapUK_Tiles", "common", "media",
                     "KnoxMapUK_Tiles.tiles")

# The gallery: era rows, each a list of (style, label). A style with no home fit to copy is left out
# (and said so). The listed maker's styles are named wall__roof__windows.
ERAS = [
    ("Vernacular, before 1714", [
        ("uk_timber_white__thatch__casement_leaded", "timber frame, thatch"),
        ("uk_timber_brick__tile__casement_leaded", "timber frame, brick nogging"),
        ("uk_timber_white__tile__casement_leaded", "timber frame, plain tile"),
        ("uk_brick_painted__thatch__casement_leaded", "painted brick, thatch"),
        ("uk_flint__tile__", "flint with brick dressings"),
        ("uk_stone__tile__mullion", "stone, mullion windows"),
        ("uk_brick_flemish__tile__mullion", "brick, mullion windows"),
        ("uk_weatherboard_white__tile__casement_leaded", "white weatherboard"),
        ("uk_tile_hung__tile__casement", "tile hung"),
        ("uk_render_white__tile__casement_leaded", "lime render, leaded casements"),
        ("uk_vern_flint", "flint cottage"),
        ("uk_vern_thatch", "painted brick cottage, thatch"),
    ]),
    ("Georgian and Regency, 1714-1837", [
        ("uk_georgian_town", "town house"),
        ("uk_brick_flemish__tile__sash_georgian", "Flemish brick, plain tile"),
        ("uk_brick_flemish__slate__sash_georgian", "Flemish brick, slate"),
        ("uk_render_white__slate__sash_georgian", "white render, slate"),
        ("uk_brick_painted__tile__sash_georgian", "painted brick"),
        ("uk_weatherboard_black__tile__sash_georgian", "black weatherboard"),
        ("uk_brick_flemish__slate__sash_arched", "round-headed sashes"),
        ("uk_georgian_grey", "grey and red chequer brick"),
        ("uk_georgian_stucco", "stucco, slate"),
    ]),
    ("Victorian, 1837-1901", [
        ("uk_victorian_terrace", "terrace"),
        ("uk_victorian__slate__sash_victorian", "villa, slate"),
        ("uk_red_brick__slate__sash_victorian", "red brick villa"),
        ("uk_cream__slate__sash_victorian", "cream brick"),
        ("uk_render_white__tile__sash_victorian", "rendered"),
        ("uk_victorian_poly", "polychrome brick"),
        ("uk_victorian_flint", "flint with brick"),
    ]),
    ("Edwardian, 1901-1914", [
        ("uk_edwardian", "bay-and-gable"),
        ("uk_edwardian_tudor", "semi, mock-Tudor gables"),
        ("uk_edwardian_tilehung", "tile-hung upper floor"),
        ("uk_edwardian_roughcast", "roughcast, Arts and Crafts"),
    ]),
    ("Inter-war, 1919-1939", [
        ("uk_interwar_30s", "1930s private"),
        ("uk_interwar_tudor", "1930s semi, mock-Tudor"),
        ("uk_council_iw", "council, brick"),
        ("uk_council_iw_rough", "council, roughcast"),
        ("uk_bungalow_iw", "1930s bungalow"),
        ("uk_interwar_rustic", "rustic brick, tile-hung"),
        ("uk_interwar_dash", "pebbledash semi"),
    ]),
    ("Post-war, 1945-1966", [
        ("uk_postwar_50s", "1950s-60s private"),
        ("uk_council_pw", "council semi or terrace"),
        ("uk_bungalow_pw", "1950s-60s bungalow"),
        ("uk_flats_pw", "flats"),
        ("uk_postwar_airey", "Airey prefab concrete"),
        ("uk_postwar_render", "1950s, rendered upper floor"),
    ]),
    ("1960s-70s estates", [
        ("uk_estate_70s", "estate house"),
        ("uk_estate_70s_panel", "estate house, panels"),
        ("uk_council_70s", "council"),
        ("uk_bungalow_70s", "chalet bungalow"),
        ("uk_estate_70s_tilehung", "estate house, tile-hung"),
        ("uk_terrace_70s", "terrace, stained boards"),
    ]),
    ("1980s-90s estates", [
        ("uk_estate_80s", "neo-vernacular, uPVC"),
        ("uk_estate_80s_timber", "neo-vernacular, stained timber"),
        ("uk_terrace_80s", "starter terrace"),
        ("uk_terrace_80s_upvc", "starter terrace, uPVC"),
        ("uk_social_80s", "housing association"),
        ("uk_flats_80s", "flats, buff"),
        ("uk_flats_80s_red", "flats, red"),
        ("uk_estate_80s_georgian", "neo-Georgian"),
        ("uk_estate_80s_render", "render and pantiles"),
    ]),
]
CAP = 46                                 # an exhibit's box at most this many squares a side
CAP_FLATS = 60
REACH = (14, 10, 6)
MAX_GROUP = 12                           # joined lots at most (a terrace and its garages)                      # a big plot trimmed to this many squares round the house, in turn
EDGE = 3                                 # squares an exhibit keeps from its source map's edge

# The garden yard: zone kinds (gardens.json) and how many variants of each.
YARD = [("shed", 8), ("greenhouse", 6), ("pond", 3), ("veg", 3), ("rockery", 3), ("patio", 4),
        ("cold_frame", 2), ("compost", 2), ("water_butt", 2), ("bins", 3), ("airer", 2), ("prop_line", 2),
        ("bird_table", 2), ("hutch", 3), ("coal_bunker", 2), ("conifers", 3), ("fruit_tree", 3),
        ("pampas", 2), ("gnomes", 3), ("bench", 3), ("play", 4), ("sandpit", 2), ("junk", 3), ("yard", 2)]
# Every sprite of these sheets is shown somewhere: what the copies lack is laid on its own.
COVER = ["garden_uk_01", "garden_uk_02", "garden_uk_03", "floors_garden_uk_01", "blends_natural_01_uk04",
         "vegetation_uk_01", "walls_greenhouse_uk_01"]

# garden_uk_02's sheds and six-piece greenhouses: first slot by (kind, footprint, door side), as
# Mapping/Building_types/src/gardens/dress.py SHED / GREENHOUSE lay them (Build now makes greenhouses
# small buildings, so the six-piece ones are in no map: shown here whole)
STRUCTURES = {("shed", "NS", "E"): 0, ("shed", "EW", "S"): 6, ("shed", "NS", "W"): 24, ("shed", "EW", "N"): 30,
              ("greenhouse", "NS", "S"): 12, ("greenhouse", "EW", "E"): 18, ("greenhouse", "NS", "N"): 36,
              ("greenhouse", "EW", "W"): 42}
GRASS = ["blends_natural_01_uk01_16", "blends_natural_01_uk01_21", "blends_natural_01_uk01_22",
         "blends_natural_01_uk01_23"]
PATH = "floors_exterior_tilesandstone_01_3"
GAP = 7                                  # squares between exhibits (a path 2 wide in the middle)
ROW_GAP = 9                              # between rows (the path along the row's north side)
MARGIN = 14
MAX_W = 300                              # a row wraps past this width
BOUNDARY = re.compile(r"fenc|hedge|walls_garden|railing|gate")     # kept on a plot's E and S ring
# an angled wall, fence or hedge (fence_check's "angled fronts") stands across a square, often the
# street's or a neighbour's just past the plot on any side: kept on the whole ring
DIAGONAL = re.compile(r"^boundaries_diag")
BUILDING = re.compile(r"^(walls_|roofs_|fixtures_windows|fixtures_doors_0|floors_interior|overlay_grime_wall|"
                      r"doors_uk|bays_uk|doorways_uk|wall_trim|fixtures_stairs)")
# A neighbour's building tiles (its party or end wall standing on this plot's edge, its windows, roof,
# floors, fittings): left out of an exhibit, so no lone wall stands without its house (review 2026-11-16).
NEIGHBOUR = re.compile(r"^(walls_|roofs_|fixtures_|floors_interior|overlay_grime_wall|doors_uk|bays_uk|"
                       r"doorways_uk|wall_trim|drains_|ceilings_|furniture_|appliances_|location_)")
BIG = 1 << 31


def neighbour_tile(t):
    return bool(NEIGHBOUR.search(t)) and not BOUNDARY.search(t) and not t.startswith("walls_greenhouse")


# ---------------------------------------------------------------------------------- sources
class Source:
    """One built map: its placements, plots, gardens and compiled lots (cells read as needed)."""

    def __init__(self, name, lot_dirs):
        self.name = name
        self.dir = source_dir(name)
        self.ox, self.oy = map_origin(self.dir, chunked=True)
        d = np.load(os.path.join(self.dir, f"{name}_plots.npz"))
        self.plot, self.home, self.bld = d["plot"], d["home"], d["building"]
        self.H, self.W = self.plot.shape
        self.lab, _ = ndi.label(self.bld)
        self.lab_box = ndi.find_objects(self.lab)
        self.plot_box = ndi.find_objects(self.plot)
        self.rows = list(csv.DictReader(open(os.path.join(self.dir, f"{name}_placements.csv"), encoding="utf-8")))
        self.by_file = {r["file"]: r for r in self.rows}
        # each lot (x, y, x1, y1), a square wider east and south: its east and south walls' squares
        self.boxes = np.array([(x, y, x + w + 1, y + h + 1) for x, y, w, h in map(self.box, self.rows)],
                              dtype=np.int64).reshape(-1, 4)
        g = json.load(open(os.path.join(self.dir, f"{name}_gardens.json"), encoding="utf-8"))["gardens"]
        self.gardens = {x["file"]: x for x in g}
        self.lot_dirs = lot_dirs

    def box(self, r):
        return tuple(int(r[k]) for k in ("tile_x", "tile_y", "width", "height"))


class Lots:
    """Every source's compiled cells by world cell (a cell is in one map's lots: compile_region)."""

    KEEP = 24

    def __init__(self):
        self.where, self.cells = {}, {}
        for s in SOURCES:
            d = os.path.join(source_dir(s), "lots")
            for f in os.listdir(d):
                m = re.match(r"(\d+)_(\d+)\.lotheader$", f)
                if m:
                    self.where.setdefault((int(m.group(1)), int(m.group(2))), d)

    def has(self, cx, cy):
        return (cx, cy) in self.where

    def cell(self, cx, cy) -> Cell:
        """A cell, read once; the KEEP last used stay in memory (a cell read whole is ~50 MB)."""
        c = self.cells.pop((cx, cy), None) or Cell.read(self.where[(cx, cy)], cx, cy)
        self.cells[(cx, cy)] = c
        while len(self.cells) > self.KEEP:
            self.cells.pop(next(iter(self.cells)))
        return c


def signed(z):
    return z - (1 << 32) if z >= BIG else z


def copy_squares(lots: Lots, world_sq: set, ring: dict | None = None, keep=None, filt: dict | None = None):
    """{(wx, wy, z): tiles} of these world squares, every level (None if one has a basement), and the
    rooms wholly inside them, by source building: [(rooms [(name, z, world rects, objs)])]. ring:
    squares from which only boundary pieces are taken (a fence on the plot's east or south edge
    stands on the next square's west or north edge). keep(tile) -> bool filters the tiles. filt: the
    squares of a neighbour's lot (its wall on this plot's edge): the neighbour's building tiles left out."""
    ring = ring or {}
    filt = filt or {}
    allsq = set(world_sq) | set(ring)
    xs = [x for x, _ in allsq]
    ys = [y for _, y in allsq]
    stacks, blds = {}, []
    for cx in range(min(xs) // 256, max(xs) // 256 + 1):
        for cy in range(min(ys) // 256, max(ys) // 256 + 1):
            if not lots.has(cx, cy):
                continue
            c = lots.cell(cx, cy)
            bx, by = cx * 256, cy * 256
            for (x, y, z), ts in c.squares.items():
                w = (bx + x, by + y)
                if w in world_sq:
                    if z < 0:
                        return None, None
                    t2 = [t for t in ts if keep is None or keep(t)]
                    if w in filt:
                        t2 = [t for t in t2 if not neighbour_tile(t)]
                    if w in filt and z == 0 and (not t2 or t2[0] != ts[0]):
                        t2 = [GRASS[0]] + t2              # the neighbour's floor went: grass under the wall
                elif w in ring and z >= 0:
                    t2 = [t for t in ts if DIAGONAL.search(t) or (ring[w] and BOUNDARY.search(t))]
                else:
                    continue
                if t2:
                    stacks[(w[0], w[1], z)] = t2
            for b in c.buildings:
                rooms = [c.rooms[i] for i in b]
                ok = all(signed(z) >= 0 and all((bx + x + dx, by + y + dy) in world_sq and
                                                (bx + x + dx, by + y + dy) not in filt
                                                for x, y, w_, h in rects for dx in range(w_) for dy in range(h))
                         for _n, z, rects, _o in rooms)
                if ok:
                    blds.append([(n, z, [(bx + x, by + y, w_, h) for x, y, w_, h in rects],
                                  [(a, bx + p, by + q) for a, p, q in objs]) for n, z, rects, objs in rooms])
    return stacks, blds


# ---------------------------------------------------------------------------------- exhibits
def exhibit_mask(src: Source, r):
    """The squares to copy for a placement (map squares, a bool window) and its window's corner, and
    the placements it brings (joined houses): (mask, x0, y0, [rows]) or None."""
    # The joined houses: Build's own lots (placements), each a square wider east and south, where
    # its east and south walls stand; lots that meet are one row (a semi, a terrace, a house and its
    # garage). The plots file's building squares miss walls and wings (review, 2026-11-15).
    B = src.boxes
    i0 = src.rows.index(r)
    group, todo = {i0}, [i0]
    while todo:
        i = todo.pop()
        x, y, X, Y = B[i]
        hit = np.nonzero((B[:, 0] < X) & (B[:, 2] > x) & (B[:, 1] < Y) & (B[:, 3] > y))[0]
        for j in hit.tolist():
            if j not in group:
                group.add(j)
                todo.append(j)
        if len(group) > MAX_GROUP:
            return None
    gb = B[sorted(group)]
    x0, y0 = int(gb[:, 0].min()), int(gb[:, 1].min())
    x1, y1 = min(src.W, int(gb[:, 2].max())), min(src.H, int(gb[:, 3].max()))
    houses = np.zeros((y1 - y0, x1 - x0), bool)
    for x, y, X, Y in gb.tolist():
        houses[y - y0:Y - y0, x - x0:X - x0] = True
    win = src.plot[y0:y1, x0:x1]
    pids = set(np.unique(win[houses & src.bld[y0:y1, x0:x1]]).tolist()) - {0}
    for p in pids:
        s = src.plot_box[p - 1]
        if s is None:
            continue
        x0 = min(x0, s[1].start); x1 = max(x1, s[1].stop)
        y0 = min(y0, s[0].start); y1 = max(y1, s[0].stop)
    x0, y0 = max(0, x0), max(0, y0)
    comp = np.zeros((y1 - y0, x1 - x0), bool)
    for x, y, X, Y in gb.tolist():
        comp[max(0, y - y0):Y - y0, max(0, x - x0):X - x0] = True
    mask = comp | np.isin(src.plot[y0:y1, x0:x1], list(pids))
    # a plot too big for the gallery (a listed house's grounds) keeps what lies near the house
    cap = CAP_FLATS if "flats" in r["style"] else CAP
    for reach in REACH:
        if max(mask.shape) + 1 <= cap:
            break
        near = ndi.distance_transform_cdt(~comp, metric="chessboard") <= reach
        mask &= near
        ys, xs = np.nonzero(mask)
        mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        comp = comp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        x0 += int(xs.min()); y0 += int(ys.min())
        x1, y1 = x0 + mask.shape[1], y0 + mask.shape[0]
    return mask, x0, y0, [src.rows[i] for i in sorted(group)]


def candidates(src: Source, style: str, used_types: set, used_lots: set = frozenset()):
    """[(score, info)] for the homes of one style on one map (none on a lot another exhibit has)."""
    out = []
    cap = CAP_FLATS if "flats" in style else CAP
    for r in src.rows:
        if r["style"] != style or r["commercial"] != "0":
            continue
        got = exhibit_mask(src, r)
        if got is None:
            continue
        mask, x0, y0, group = got
        if any((src.name, q["file"]) in used_lots for q in group):
            continue
        H, W = mask.shape
        if W + 1 > cap or H + 1 > cap:
            continue
        if x0 < EDGE or y0 < EDGE or x0 + W + EDGE > src.W or y0 + H + EDGE > src.H:
            continue
        shops = sum(q["commercial"] != "0" for q in group)
        if len(group) > 10 or shops * 2 > len(group):
            continue
        # a bungalow is one storey, and so is every house it is joined to
        if "bungalow" in style and any(q["levels"] != "1" for q in group):
            continue
        gardens = [src.gardens[q["file"]] for q in group if q["file"] in src.gardens]
        # the garden's features that lie in what is copied (a trimmed plot loses some)
        kinds = {z[0] for g in gardens for z in g["zones"]
                 if 0 <= g["origin"][1] + z[2] - y0 < H and 0 <= g["origin"][0] + z[1] - x0 < W
                 and mask[g["origin"][1] + z[2] - y0, g["origin"][0] + z[1] - x0]}
        gtype = src.gardens.get(r["file"], gardens[0] if gardens else {}).get("type", "")
        # the share of the joined homes (not their garages and sheds) in another style
        homes = [q for q in group if q["kind"] not in ("garage", "shed")]
        mixed = sum(q["style"] != style for q in homes) / max(1, len(homes))
        score = len(kinds) + (4 if gtype and gtype not in used_types else 0) - mask.sum() / 400 - 10 * mixed \
            - 2 * shops
        if not gardens:
            score -= 6
        out.append((score, dict(src=src, row=r, mask=mask, x0=x0, y0=y0, group=group, gtype=gtype,
                                kinds=sorted(kinds), mixed=mixed)))
    return out


def neighbour_squares(src: Source, info, sq: set) -> set:
    """The exhibit's squares in a neighbouring lot (one not copied: a house, or a lot not wholly in
    the plot), with its east and south wall lines: the neighbour's wall on this plot's edge, its
    windows and roof are left out there; the garden and boundaries stay."""
    B = src.boxes
    ids = {q["file"] for q in info["group"]}
    mx = {x - src.ox for x, _ in sq}
    my = {y - src.oy for _, y in sq}
    x0, x1, y0, y1 = min(mx), max(mx) + 1, min(my), max(my) + 1
    near = np.nonzero((B[:, 0] < x1) & (B[:, 2] > x0) & (B[:, 1] < y1) & (B[:, 3] > y0))[0].tolist()
    own, other = set(), set()
    for i in near:
        x, y, X, Y = B[i].tolist()
        box = {(src.ox + a, src.oy + b) for a in range(x, X) for b in range(y, Y)}
        real = {(src.ox + a, src.oy + b) for a in range(x, X - 1) for b in range(y, Y - 1)}
        if src.rows[i]["file"] in ids:
            own |= box
        elif not (real <= sq and src.rows[i]["kind"] in ("garage", "shed")):
            # (a garage or shed wholly in the plot, in its garden, is copied; another house is not)
            other |= box
    return (other - own) & sq


def extract(lots: Lots, info):
    """The exhibit's tiles and rooms in its own squares (0,0 its window's corner), or None."""
    src, mask, x0, y0 = info["src"], info["mask"], info["x0"], info["y0"]
    ys, xs = np.nonzero(mask)
    sq = {(src.ox + x0 + x, src.oy + y0 + y) for x, y in zip(xs.tolist(), ys.tolist())}
    # {square: straight pieces too}: the E and S neighbours carry the plot's own straight edge
    ring = {(x + dx, y + dy): (dx, dy) in ((1, 0), (0, 1))
            for x, y in sq for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (x + dx, y + dy) not in sq}
    for x, y in sq:
        for k in ((x + 1, y), (x, y + 1)):
            if k in ring:
                ring[k] = True
    wx0, wy0 = src.ox + x0, src.oy + y0
    for x, y in sq | set(ring):
        if not lots.has(x // 256, y // 256):
            return None
    stacks, blds = copy_squares(lots, sq, ring, filt=neighbour_squares(src, info, sq))
    if stacks is None:
        return None
    local = {(x - wx0, y - wy0, z): ts for (x, y, z), ts in stacks.items()}
    rooms = [[(n, z, [(x - wx0, y - wy0, w, h) for x, y, w, h in rects], [(a, p - wx0, q - wy0) for a, p, q in objs])
              for n, z, rects, objs in b] for b in blds]
    ring_local = {(x - wx0, y - wy0) for x, y in ring}
    return local, rooms, mask.shape[1] + 1, mask.shape[0] + 1, ring_local


def choose(sources, lots, picks):
    """The exhibits, era by era: [(era, [(label, style, info, extracted)])], and the styles left out."""
    used_types, used_lots, out, missing = set(), set(), [], []
    for era, styles in ERAS:
        row = []
        for style, label in styles:
            # An exhibit shows its own style only: a group (semi, terrace) whose every home has it;
            # failing that the rows least mixed (review 2026-11-16). (A house cut alone from its row
            # shows Build's party walls, interior walls, from outside, and its rooms run on into the
            # neighbour's lot: tried, not used.)
            cands = []
            for s in sources:
                cands += candidates(s, style, used_types, used_lots)
            pure = [c for c in cands if not c[1]["mixed"]]
            cands = pure or [c for c in cands if c[1]["mixed"] == min(d[1]["mixed"] for d in cands)]
            if style in picks:
                mname, f = picks[style].split(":", 1)
                cands = [c for c in cands if c[1]["src"].name == mname and
                         any(q["file"] == f for q in c[1]["group"])] or cands
            cands.sort(key=lambda c: -c[0])
            for _score, info in cands[:12]:
                ex = extract(lots, info)
                if ex is not None:
                    row.append((label, style, info, ex))
                    used_lots.update((info["src"].name, q["file"]) for q in info["group"])
                    if info["gtype"]:
                        used_types.add(info["gtype"])
                    break
            else:
                missing.append(style)
        if row:
            out.append((era, row))
    return out, missing


# ---------------------------------------------------------------------------------- garden yard
def yard_items(sources, lots):
    """[(kind, [(tiles {(x, y, z)}, rooms, w, h, where)])]: real garden zones, distinct variants."""
    out = []
    for kind, n in YARD:
        seen, got = set(), []
        zones = []
        for s in sources:
            for g in s.gardens.values():
                for z in g["zones"]:
                    if z[0] != kind:
                        continue
                    X, Y = g["origin"][0] + z[1], g["origin"][1] + z[2]
                    w, h = z[3], z[4]
                    if X < 1 or Y < 1 or X + w >= s.W or Y + h >= s.H or w * h > 120:
                        continue
                    if s.bld[Y:Y + h, X:X + w].any():
                        continue
                    zones.append((s, X, Y, w, h, g["type"]))
        random.Random(kind).shuffle(zones)
        # zones in cells already read first (a cell read is seconds)
        zones.sort(key=lambda t: ((t[0].ox + t[1]) // 256, (t[0].oy + t[2]) // 256) not in lots.cells)
        for s, X, Y, w, h, gtype in zones:
            if len(got) >= n:
                break
            sq = {(s.ox + X + i, s.oy + Y + j) for i in range(w) for j in range(h)}
            if not all(lots.has(x // 256, y // 256) for x, y in sq):
                continue
            stacks, blds = copy_squares(lots, sq, keep=lambda t: not BUILDING.search(t) and not BOUNDARY.search(t))
            if not stacks:
                continue
            key = frozenset(t for ts in stacks.values() for t in ts if t.startswith(("garden_uk_", "walls_greenhouse"))) \
                or frozenset(t for (x, y, z), ts in stacks.items() for t in ts[1:])
            if not key or key in seen:
                continue
            seen.add(key)
            wx0, wy0 = s.ox + X, s.oy + Y
            local = {(x - wx0, y - wy0, z): ts for (x, y, z), ts in stacks.items()}
            rooms = [[(nm, zz, [(x - wx0, y - wy0, ww, hh) for x, y, ww, hh in rects], [])
                      for nm, zz, rects, _o in b] for b in blds]
            got.append((local, rooms, w, h, f"{s.name} {X},{Y} ({gtype})"))
        if got:
            out.append((kind, got))
    return out


# ---------------------------------------------------------------------------------- the map
class World:
    """The showcase's squares in world tiles, its rooms by building, and what is where."""

    def __init__(self):
        self.sq = {}                     # (wx, wy, z) -> tiles
        self.buildings = []              # [[(name, z, world rects, objs)]]
        self.rng = random.Random(1993)

    def ground(self, x0, y0, x1, y1):
        for x in range(x0, x1):
            for y in range(y0, y1):
                self.sq[(x, y, 0)] = [self.rng.choice(GRASS)]

    def path(self, x0, y0, x1, y1):
        for x in range(x0, x1):
            for y in range(y0, y1):
                self.sq[(x, y, 0)] = [PATH]

    def paste(self, at, tiles, rooms, ring=()):
        ax, ay = at
        for (x, y, z), ts in tiles.items():
            k = (ax + x, ay + y, z)
            if (x, y) in ring and z == 0:                  # a boundary piece on the grass
                self.sq[k] = self.sq.get(k, [self.rng.choice(GRASS)])[:1] + ts
            else:
                self.sq[k] = list(ts)
        for b in rooms:
            self.buildings.append([(n, z, [(ax + x, ay + y, w, h) for x, y, w, h in rects],
                                    [(a, ax + p, ay + q) for a, p, q in objs]) for n, z, rects, objs in b])

    def cells(self):
        """{(cx, cy): Cell}: squares by cell, each building's rooms in the cell of its NW corner."""
        out = {}

        def cell(cx, cy):
            if (cx, cy) not in out:
                out[(cx, cy)] = Cell(cx, cy)
            return out[(cx, cy)]
        for (x, y, z), ts in self.sq.items():
            cell(x // 256, y // 256).squares[(x % 256, y % 256, z)] = ts
        for b in self.buildings:
            mx = min(x for _n, _z, rects, _o in b for x, _y, _w, _h in rects)
            my = min(y for _n, _z, rects, _o in b for _x, y, _w, _h in rects)
            c = cell(mx // 256, my // 256)
            bx, by = c.cx * 256, c.cy * 256
            ids = []
            for n, z, rects, objs in b:
                ids.append(len(c.rooms))
                c.rooms.append([n, z, [(x - bx, y - by, w, h) for x, y, w, h in rects],
                                [(a, p - bx, q - by) for a, p, q in objs]])
            c.buildings.append(ids)
        return out


def lay_out(world, eras, yard, leftovers, floor_tiles, standard=()):
    """Rows of exhibits from (MARGIN, MARGIN) on: [(label lines, world box)] for the catalogue, the
    spawn square and the map's size."""
    X0, Y0 = CELL0[0] * 256, CELL0[1] * 256
    placed, rows = [], []                # rows: (y, height, [(x, w)]) for the paths
    y = MARGIN
    total_w = 0

    def row_of(items, y, gap=GAP):
        """Items [(w, h, payload)] wrapped into rows from y: [(y, h, [(x, item)])]."""
        out, cur, x, hmax = [], [], MARGIN, 0
        for it in items:
            if cur and x + it[0] > MAX_W:
                out.append((y, hmax, cur))
                y += hmax + ROW_GAP
                cur, x, hmax = [], MARGIN, 0
            cur.append((x, it))
            x += it[0] + gap
            hmax = max(hmax, it[1])
        if cur:
            out.append((y, hmax, cur))
            y += hmax + ROW_GAP
        return out, y

    for era, row in eras:
        items = [(ex[2], ex[3], (era, label, style, info, ex)) for label, style, info, ex in row]
        laid, y = row_of(items, y + ROW_GAP)
        for ry, rh, cur in laid:
            rows.append((ry, rh, [(x, it[0]) for x, it in cur], cur[-1][0] + cur[-1][1][0]))
            for x, (w, h, (era_, label, style, info, ex)) in cur:
                tiles, rooms, _w, _h, ring = ex
                world.paste((X0 + x, Y0 + ry), tiles, rooms, ring)
                src = info["src"]
                placed.append(dict(section=era_, label=label, style=style, box=(X0 + x, Y0 + ry, w, h),
                                   source=f"{src.name} {info['row']['file']} at {info['row']['tile_x']},"
                                          f"{info['row']['tile_y']}",
                                   houses=len(info["group"]), garden=info["gtype"], features=info["kinds"],
                                   other_styles=round(info["mixed"], 2)))
                total_w = max(total_w, x + w)
    # the standard houses: an era's detached, square and terraced houses a row each, every plot the same
    for era, _styles in STD.ERAS:
        for kind in STD.KINDS:
            items = [(e["w"], e["h"], e) for e in standard if e["era"] == era and e["kind"] == kind]
            if not items:
                continue
            laid, y = row_of(items, y + (ROW_GAP if kind == "rect" else 0))
            for ry, rh, cur in laid:
                rows.append((ry, rh, [(x, it[0]) for x, it in cur], cur[-1][0] + cur[-1][1][0]))
                for x, (w, h, e) in cur:
                    world.paste((X0 + x, Y0 + ry), e["tiles"], e["rooms"])
                    placed.append(dict(section=f"Standard houses: {era}", label=f"{e['label']}, {STD.KIND_LABEL[kind]}",
                                       style=e["style"], box=(X0 + x, Y0 + ry, w, h),
                                       source=f"standard house, Build on build/standard_map: {', '.join(e['files'])}",
                                       options=e["options"], styles=e["styles"], kind=kind))
                    total_w = max(total_w, x + w)
    # the garden yard
    y += ROW_GAP
    items = [(w, h, (kind, tiles, rooms, where)) for kind, got in yard for tiles, rooms, w, h, where in got]
    if items:
        laid, y = row_of(items, y, gap=4)
        for ry, rh, cur in laid:
            rows.append((ry, rh, [], cur[-1][0] + cur[-1][1][0]))   # small: no paths between
            for x, (w, h, (kind_, tiles, rooms, where)) in cur:
                world.paste((X0 + x, Y0 + ry), tiles, rooms)
                placed.append(dict(section="Garden yard", label=kind_.replace("_", " "), style="",
                                   box=(X0 + x, Y0 + ry, w, h), source=where))
                total_w = max(total_w, x + w)
    # sprites no copy has: a shed or greenhouse whole, the rest one to a square; a sheet a row
    for sheet, things in leftovers:
        laid, y = row_of(things, y, gap=2)
        for ry, rh, cur in laid:
            rows.append((ry, rh, [], cur[-1][0] + cur[-1][1][0]))        # a path along the row, none between the sprites
            for x, (w, h, (label, tiles)) in cur:
                for (tx, ty), n in tiles.items():
                    k = (X0 + x + tx, Y0 + ry + ty, 0)
                    world.sq[k] = [n] if n in floor_tiles else [world.rng.choice(GRASS), n]
                placed.append(dict(section="Garden sprites", label=label, style="",
                                   box=(X0 + x, Y0 + ry, w, h), source=sheet))
                total_w = max(total_w, x + w)
    W, H = total_w + MARGIN, y + MARGIN
    # grass under everything not laid, then the paths: along each row's north side and between exhibits
    for x in range(W):
        for yy in range(H):
            if (X0 + x, Y0 + yy, 0) not in world.sq:
                world.sq[(X0 + x, Y0 + yy, 0)] = [world.rng.choice(GRASS)]
    for ry, rh, xs, end in rows:
        world.path(X0 + MARGIN - 4, Y0 + ry - 5, X0 + end + 4, Y0 + ry - 3)     # the row's own length
        for x, w in xs[:-1]:
            world.path(X0 + x + w + GAP // 2 - 1, Y0 + ry - 3, X0 + x + w + GAP // 2 + 1, Y0 + ry + rh + 1)
    spawn = (X0 + MARGIN + 2, Y0 + MARGIN + ROW_GAP - 4)
    return placed, spawn, (X0, Y0, W, H)


def write_mod(world, spawn, garden_lua: bool):
    shutil.rmtree(BUILD, ignore_errors=True)
    mdir = os.path.join(BUILD, "common", "media", "maps", MAP_NAME)
    os.makedirs(mdir)
    cells = world.cells()
    for (cx, cy), c in sorted(cells.items()):
        c.write(mdir)
        open(os.path.join(mdir, f"chunkdata_{cx}_{cy}.bin"), "wb").write(b"\x00\x01" + b"\x00" * 1024)
    with open(os.path.join(mdir, "map.info"), "w", encoding="utf-8") as f:
        f.write(f"title={MAP_NAME}\nlots=Muldraugh, KY\nfixed2x=true\n"
                "description=The KnoxMap UK houses by era and the garden assets, copied from the built maps.\n")
    with open(os.path.join(mdir, "spawnpoints.lua"), "w", encoding="utf-8") as f:
        f.write("function SpawnPoints()\n  return {\n    unemployed = {\n"
                f"      {{ posX = {spawn[0]}, posY = {spawn[1]}, posZ = 0 }}\n    }}\n  }}\nend\n")
    open(os.path.join(mdir, "objects.lua"), "w", encoding="utf-8").write("objects = {\n}\n")
    if garden_lua:                      # the compost bins compost, the lawn stripes grow out
        lua = os.path.join(BUILD, "common", "media", "lua", "server", "KnoxMap")
        os.makedirs(lua)
        for src, dst in (("ukgarden.lua", "KnoxMapUKGarden.lua"), ("uklawn.lua", "KnoxMapUKLawn.lua")):
            p = os.path.join(KNOX, "knoxbuild", "lua", src)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(lua, dst))
    info = (f"name={MAP_NAME}\nid={MOD_ID}\ndescription=The KnoxMap UK houses by era and garden assets "
            f"(asset_creator/showcase_map; test only).\nrequire=KnoxMapUK_Tiles\nversionMin=42.0.0\n")
    for where in ("", "common", "42"):
        os.makedirs(os.path.join(BUILD, where), exist_ok=True)
        open(os.path.join(BUILD, where, "mod.info"), "w", newline="\n").write(info)
    return len(cells)


# ---------------------------------------------------------------------------------- pictures
def draw(world, box, scale, top=None):
    import render_lots as R
    x0, y0, w, h = box
    sq = {(x - x0, y - y0, z): ts for (x, y, z), ts in world.sq.items()
          if x0 <= x < x0 + w and y0 <= y < y0 + h}
    t = max((z for _x, _y, z in sq), default=0)
    return R.draw_squares(sq, w, h, t if top is None else min(t, top), scale, (24, 26, 28, 255))


def catalogue(world, placed, path):
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=12)
    tiles, maxw = [], 360
    for p in placed:
        if p["section"] == "Garden sprites":
            continue
        x, y, w, h = p["box"]
        im = draw(world, (x - 1, y - 1, w + 2, h + 2), 0.5 if max(w, h) < 30 else 0.33).convert("RGB")
        im.thumbnail((maxw, 300))
        tiles.append((p, im))
    cols, cw, ch = 5, maxw + 16, 300 + 84
    sections = []
    for p, im in tiles:
        if not sections or sections[-1][0] != p["section"]:
            sections.append((p["section"], []))
        sections[-1][1].append((p, im))
    height = sum(36 + ((len(items) + cols - 1) // cols) * ch for _s, items in sections) + 16
    sheet = Image.new("RGB", (cols * cw + 16, height), (24, 26, 28))
    d = ImageDraw.Draw(sheet)
    y = 8
    for s, items in sections:
        d.text((12, y + 6), s, fill=(255, 220, 120), font=ImageFont.load_default(size=22))
        y += 36
        for i, (p, im) in enumerate(items):
            cx, cy = 8 + (i % cols) * cw, y + (i // cols) * ch
            sheet.paste(im, (cx + (cw - im.width) // 2, cy + 300 - im.height))
            d.text((cx + 4, cy + 304), p["label"] + (f"  [{p['garden']}]" if p.get("garden") else ""),
                   fill=(240, 240, 240), font=font)
            d.text((cx + 4, cy + 324), p["style"] or p["source"], fill=(170, 170, 170), font=small)
            d.text((cx + 4, cy + 340), f"world {p['box'][0]},{p['box'][1]}", fill=(130, 130, 130), font=small)
            if p.get("options"):
                # a standard house's options, on two lines at most
                words, lines = p["options"].split(" | "), [""]
                for wd in words:
                    if lines[-1] and d.textlength(lines[-1] + " | " + wd, font=small) > cw - 10:
                        lines.append("")
                    lines[-1] += (" | " if lines[-1] else "") + wd
                for k, ln in enumerate(lines[:2]):
                    d.text((cx + 4, cy + 354 + 14 * k), ln, fill=(150, 190, 150), font=small)
        y += ((len(items) + cols - 1) // cols) * ch
    sheet.save(path)


# ---------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--no-pictures", action="store_true")
    ap.add_argument("--no-standard", action="store_true", help="leave the standard houses out")
    ap.add_argument("--standard-reuse", action="store_true",
                    help="the standard houses' mini map as last built (no Build)")
    ap.add_argument("--source", action="append", default=[], metavar="NAME=DIR",
                    help="read map NAME from DIR (e.g. a test build) instead of output/NAME")
    a = ap.parse_args(argv)
    for kv in a.source:
        name, d = kv.split("=", 1)
        SOURCE_DIRS[name] = os.path.abspath(d)
    os.makedirs(OUT, exist_ok=True)
    lots = Lots()
    sources = [Source(s, lots) for s in SOURCES]
    pf = os.path.join(HERE, "picks.json")
    picks = json.load(open(pf, encoding="utf-8")) if os.path.exists(pf) else {}
    eras, missing = choose(sources, lots, picks)
    n = sum(len(r) for _e, r in eras)
    print(f"{n} houses in {len(eras)} eras; no home fit to copy: {', '.join(missing) or 'none'}")
    standard = [] if a.no_standard else STD.make(rebuild=not a.standard_reuse, grass=GRASS, path_tile=PATH)
    if standard:
        print(f"standard houses: {len(standard)} exhibits of {len({e['style'] for e in standard})} styles")
    yard = yard_items(sources, lots)
    print("garden yard: " + ", ".join(f"{k} {len(g)}" for k, g in yard))
    tdef = read_tdef_props(TILES)
    floor_tiles = {t for t, p in tdef.items() if "solidfloor" in p}
    used = {t for _e, r in eras for _l, _s, _i, ex in r for ts in ex[0].values() for t in ts}
    used |= {t for _k, got in yard for it in got for ts in it[0].values() for t in ts}
    used |= {t for e in standard for ts in e["tiles"].values() for t in ts}
    leftovers = []
    for sheet in COVER:
        names = sorted((t for t in tdef if t.rsplit("_", 1)[0] == sheet and t not in used),
                       key=lambda t: int(t.rsplit("_", 1)[1]))
        things = []
        for (kind, run, door), base in STRUCTURES.items():
            if sheet != "garden_uk_02":
                break
            pieces = [f"{sheet}_{base + i}" for i in range(6)]
            if not set(pieces) & set(names):
                continue
            w = 2 if run == "NS" else 3        # six pieces in rows of the footprint, west to east
            things.append((w, 6 // w, (f"{kind} {run}, door {door}",
                                       {(i % w, i // w): p for i, p in enumerate(pieces)})))
            names = [n for n in names if n not in pieces]
        things += [(1, 1, (n, {(0, 0): n})) for n in names]
        if things:
            leftovers.append((sheet, things))
    print("sprites laid on their own: " + (", ".join(f"{s} {len(v)}" for s, v in leftovers) or "none"))
    world = World()
    placed, spawn, box = lay_out(world, eras, yard, leftovers, floor_tiles, standard)
    ncells = write_mod(world, spawn, garden_lua=True)
    print(f"map {box[2]} x {box[3]} at world {box[0]},{box[1]}: {ncells} cells, {len(world.buildings)} buildings; "
          f"spawn {spawn[0]},{spawn[1]}")
    json.dump(dict(box=box, spawn=spawn, exhibits=placed, missing=missing), open(os.path.join(OUT, "catalogue.json"),
              "w", encoding="utf-8"), indent=1)
    if not a.no_pictures:
        catalogue(world, placed, os.path.join(OUT, "catalogue.png"))
        draw(world, box, 0.06).convert("RGB").save(os.path.join(OUT, "overview.png"))
        print(f"wrote {OUT}/catalogue.png, overview.png")
    if a.install:
        dst = os.path.join(os.path.expanduser("~"), "Zomboid", "mods", MOD_ID)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(BUILD, dst)
        print(f"installed {dst}")


if __name__ == "__main__":
    main()
