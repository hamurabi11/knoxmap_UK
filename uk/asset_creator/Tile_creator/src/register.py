"""The UK sheets into the map tools, in place of the vanilla surfaces they replace.

    python register.py [--undo]
    python register.py --vanilla-to <dir>
    python register.py --rules-only

--rules-only puts our tiles into Rules.txt and Blends.txt only (no sheet PNGs into
the tools, no Tilesets.txt entries): where the pack is installed as a mod but its
sheets are not here (the KnoxMap UK fork, after the app's "Download and install").
The Rust compiler needs only the names; WorldEd needs the sheets too.

--vanilla-to writes Rules.txt and Blends.txt as --undo would make them into <dir>
and leaves the map tools as they are: the rules a map with UK assets off is
compiled by (KnoxMap UK's uk_pipeline.py, Knoxmap/tools/terrain_source.py).

For each sheet in pack.SHEETS: its PNG into the map tools' Tiles/2x and a
tileset entry in Tilesets.txt (file = KnoxMapUK_Tiles.pack/<sheet>, as setup
does for Erika's Tiles); then every name of a vanilla floor tile ours replace
(SWAP: pavement, carriageway, worn tarmac) swapped for ours in Rules.txt and
Blends.txt. The overlay sheets are not in the rules: kerbs.py lays them. The other UK
pavements (SURFACE_RULES: the tarmac footway, blocks, setts, York stone) are rules of their own.
The countryside's floors (COUNTRY_RULES: fields by crop, margins, gateway mud, farm tracks) too.
The street lamps swapped for ours (LAMP_SWAP), and the storm drains (DRAIN_SWAP). And our foliage mixed into the rules' plant lists (ALIAS_ADDS: Rules.txt
aliases the vegetation map's grass, plants, ferns and bushes pick from at
random), summer's only: bluebells, daffodils and rushes are made but not
laid (the game opens in July; no rule marks wet ground). Every map compiled after
this takes the new surface (clear a map's lots/ and compile_state.json: the
incremental compile does not see a change of rules). Each edit swaps names
only (vanilla's for ours, or back with --undo), so it can run again and keeps
what other scripts changed in the same files (uk_road_rules.py,
uk_tree_rules.py); Rules.txt, Blends.txt and Tilesets.txt are backed up once
as *.pre-uk-tiles.
"""
from __future__ import annotations

import os
import re
import shutil
import sys

import pack
from sheet_paths import sheet_file

TOOLS = os.path.join(pack.KNOXMAP, "vendor", "PZMappingTools")
CONFIG = os.path.join(TOOLS, "config")
FILES = ("Rules.txt", "Blends.txt", "Tilesets.txt")
# Vanilla tile -> ours, wherever Rules.txt (its aliases: street, street2,
# street2blends, street4, street4blends, the grasses and their _n/_w/_e/_s
# blends) and Blends.txt name it: the pavement (colour 120), carriageways and
# car parks (150, 100), service lanes (80), dark, medium and light grass.
SWAP = {f"{vsheet}_{vbase + i}": f"{ours}_{start + i}"
        for ours, start, vsheet, vbase, n in pack.FLOOR_REPLACES for i in range(n)}
# Our natural ground's old names (before pack.NATURAL_NAMES) -> its names the game knows as natural ground:
# rules written before are moved on (and, --undo, the swap above takes them back to vanilla).
# (blends_fields_uk_01's never match TILE_NAME: country_rules writes the field rules afresh each run)
RENAME = {f"{old}_{i}": f"{new}_{i}" for old, new in {**pack.NATURAL_NAMES, **pack.NATURAL_TRIED}.items()
          if new in pack.SHEETS for i in range(pack.SHEETS[new][0] * pack.SHEETS[new][1])}
# --undo on rules written before RENAME: an old name straight back to the vanilla tile its new one stands for
UNRENAME = {old: vanilla for old, new in RENAME.items() for vanilla, ours in SWAP.items() if ours == new}
# Rules.txt alias -> our foliage (vegetation_uk_01 slots) added to its list:
# each alias picks at random among its tiles, so these are a share of it.
VEG = "vegetation_uk_01_"
# The grass on painted grass ground (user, 2026-11-10: "sward set, more flowers"): vanilla's dry
# long-grass tufts out (GRASS_REPLACE), our pasture sward in (20 plain, 21 Yorkshire fog, 22
# buttercups, 23 daisies) with a flower about one tuft in four; the taller meadow (0 plain, 1
# seeding, 2 buttercups) on long grass only.
_LONG = [20, 20, 20, 20, 21, 21, 21, 0, 1, 22, 23, 2]
_MED = [20, 20, 20, 20, 21, 21, 22, 23]
_SHORT = [20, 20, 20, 20, 21, 23, 23, 22]     # the short-grass tufts most grass ground gets: lawn and pasture
ALIAS_ADDS = {
    "darklonggrass": _LONG, "medlonggrass": _LONG, "lightlonggrass": _LONG,
    "darkmedgrass": _MED, "medmedgrass": _MED, "lightmedgrass": _MED,
    "darkshortgrass": _SHORT, "medshortgrass": _SHORT, "lightshortgrass": _SHORT,
    "plantsmedium": [4, 5, 6, 7, 10, 11, 12],                                     # nettles, cow parsley, brambles, foxgloves
    "genericfern": [8, 9, 8, 9],                                                  # bracken
    "bushes": [16, 17, 18, 19],                                                   # hawthorn, elder, holly, gorse
}
# ...and rules (by label) whose own lists take ours too: the plants and fern
# lists above are in no rule our maps' vegetation uses (2026-10-14: none of
# their colours on Odiham or Alton), so the hedgerow and woodland-floor
# plants go under the woods' edge (uk_tree_rules.py's wood with grass).
RULE_ADDS = {
    "UK wood + dark grass": [8, 11, 4, 12],                                       # bracken, brambles in fruit, nettles, foxgloves
}


# ...whose vanilla tufts (blends_grassoverlays_01, six from this index) come out, and go back with
# --undo / --vanilla-to.
GRASS_REPLACE = {"darklonggrass": 0, "darkmedgrass": 8, "darkshortgrass": 16, "medlonggrass": 24,
                 "medmedgrass": 32, "medshortgrass": 40, "lightlonggrass": 48, "lightmedgrass": 56,
                 "lightshortgrass": 64}
GRASS_OVERLAY = "blends_grassoverlays_01_"


def alias_adds(text: str, back: bool) -> tuple[str, int]:
    """Our foliage into (or, back, out of) each ALIAS_ADDS alias's tile list, and vanilla's tufts
    out of (or back into) the GRASS_REPLACE ones; run again, the same."""
    n = 0
    for alias, slots in ALIAS_ADDS.items():
        m = re.search(r"(name = " + re.escape(alias) + r"\s*\n\s*tiles = \[\n)(.*?)(\n\s*\])", text, re.S)
        if not m:
            print(f"Rules.txt: no alias {alias}")
            continue
        lines = [l for l in m.group(2).split("\n") if VEG not in l]
        if alias in GRASS_REPLACE:
            lines = [l for l in lines if GRASS_OVERLAY not in l]
            if back:
                lines += [f"\t\t{GRASS_OVERLAY}{GRASS_REPLACE[alias] + i}" for i in range(6)]
        if not back:
            lines += [f"\t{VEG}{k}" for k in slots]
            n += len(slots)
        text = text[:m.start(2)] + "\n".join(lines) + text[m.end(2):]
    for label, slots in RULE_ADDS.items():
        head = re.search(r"label = " + re.escape(label) + r"\s*\n.*?tiles = \[\n", text, re.S)
        tail = re.compile(r"\n\s*\]").search(text, head.end()) if head else None
        if not tail:
            print(f"Rules.txt: no rule {label}")
            continue
        lines = [l for l in text[head.end():tail.start()].split("\n") if VEG not in l]
        if not back:
            lines += [f"        {VEG}{k}" for k in slots]
            n += len(slots)
        text = text[:head.end()] + "\n".join(lines) + text[tail.start():]
    return text, n


# The street lamps the rules lay (KnoxMap's patch_rules_roads.py: the arm
# reaching N, E, S, W) -> ours, the 1990s concrete column and sodium lantern.
LAMP_SWAP = {f"lighting_outdoor_01_{8 + k}": f"street_lighting_uk_01_{k}" for k in range(4)}
LAMP_NAME = re.compile(r"\b(lighting_outdoor_01_(?:8|9|10|11)|street_lighting_uk_01_[0-3])\b")
# ...and the storm drains: vanilla's US kerb inlets for our square gully grates (W, N).
DRAIN_SWAP = {"street_decoration_01_13": "street_drains_uk_01_0", "street_decoration_01_14": "street_drains_uk_01_1"}
DRAIN_NAME = re.compile(r"\b(street_decoration_01_1[34]|street_drains_uk_01_[01])\b")


# (and our natural ground's names, blends_natural_01_uk01_<n>, and a test's, blends_natural_01uk_01_<n>)
TILE_NAME = re.compile(r"\b(blends_(?:street|natural)_(?:uk_)?0\d(?:_uk0\d|uk_0\d)?_\d+)\b")


# The other UK pavements (pavements.py, 2026-10-29): no vanilla surface stands for them, so each
# is a rule of its own - an alias of its four full tiles, a 0_Floor rule for its colour
# (pz_colors; painted by Building_types' streets/pavement_surfaces.py after Build) and the
# edge blends the pavement slabs (`street`) have, onto the same grounds (the roads excluded:
# a pavement meets the road at a kerb, uk_road_rules.py). The tactile sets have no rule:
# markings.py lays them as floor overlays. Added afresh on every run (ours taken out first,
# by the alias prefix and the label), taken out by --undo and --vanilla-to (a map with UK
# assets off is never painted in these colours).
SURFACE_PREFIX = "ukpave_"
SURFACE_RULES = [   # (alias, sheet, colour's name in pz_colors, label)
    ("footway", "blends_street_uk_04", "FOOTWAY_TARMAC", "tarmac footway"),
    ("block_red", "blends_street_uk_05", "BLOCK_RED", "red herringbone blocks"),
    ("block_buff", "blends_street_uk_06", "BLOCK_BUFF", "buff herringbone blocks"),
    ("setts", "blends_street_uk_07", "SETTS", "granite setts"),
    ("york", "blends_street_uk_08", "YORK_STONE", "York stone flags"),
]
# Blends.txt: the pavement slabs' blends as (dir, layer, slot of floor_tiles.floor_set's layout).
SURFACE_BLENDS = [("n", "0_FloorOverlay", 8), ("w", "0_FloorOverlay2", 9), ("e", "0_FloorOverlay3", 10),
                  ("s", "0_FloorOverlay4", 11), ("nw", "0_FloorOverlay", 1), ("ne", "0_FloorOverlay2", 4),
                  ("sw", "0_FloorOverlay3", 3), ("se", "0_FloorOverlay4", 2)]
SURFACE_EXCLUDE = ("darkgrass medgrass lightgrass sand dirt water pavingstone clay lightgravel lightpothole "
                   "darkpothole scorchedEarth CharredEarth street2 street3 street4")
_OURS_RULES = re.compile(r"alias\n\{\n    name = " + SURFACE_PREFIX + r"\w+\n.*?\n\}\n"
                         r"|rule\n\{\n    label = UK pavement: [^\n]*\n.*?\n\}\n", re.S)
_OURS_BLENDS = re.compile(r"blend\n\{\n    layer = \w+\n    mainTile = " + SURFACE_PREFIX + r"\w+\n.*?\n\}\n",
                          re.S)


def _surface_colours() -> dict:
    sys.path.insert(0, pack.KNOXMAP)
    from generator import pz_colors
    return {name: getattr(pz_colors, name) for _a, _s, name, _l in SURFACE_RULES}


# Paving meets paving in a straight line (a change of material, an edging kerb), never a
# ragged blend (user, 2026-10-29): our surfaces' blends leave out every paved ground, and
# the pavement slabs' and the roads' blends leave out ours. Blends stay where a pavement
# meets grass, dirt or sand (theirs onto it: the grasses' own).
PAVED_MAINS = ("street", "street2", "street3", "street4")
_EXCLUDE_LINE = re.compile(r"(mainTile = (\w+)\n(?:[^}\n]*\n)*?[ \t]*exclude = )([^\n]*)")


def _paved_excludes(blends: str, ours: list[str]) -> str:
    """Our aliases out of every blend's exclude list, then into the paved grounds' (PAVED_MAINS)."""
    def fix(m):
        words = [w for w in m.group(3).split() if not w.startswith(SURFACE_PREFIX)]
        if m.group(2) in PAVED_MAINS:
            words += ours
        return m.group(1) + " ".join(words)
    return _EXCLUDE_LINE.sub(fix, blends)


def surface_rules(rules: str, blends: str, back: bool) -> tuple[str, str, int]:
    """Our pavement surfaces' aliases, rules and blends into Rules.txt and Blends.txt (or,
    back, out of them); run again, the same. (Rules, blends, how many surfaces in.)"""
    rules = _OURS_RULES.sub("", rules).rstrip("\n") + "\n"
    blends = _OURS_BLENDS.sub("", blends).rstrip("\n") + "\n"
    ours = [SURFACE_PREFIX + alias for alias, _s, _c, _l in SURFACE_RULES]
    blends = _paved_excludes(blends, [] if back else ours)
    if back:
        return rules, blends, 0
    colours = _surface_colours()
    exclude = " ".join([SURFACE_EXCLUDE, *PAVED_MAINS[:1], *ours])
    exclude2 = "".join(f"\tstreet_trafficlines_01 0_FloorOverlay{k}\n" for k in ("", "2", "3", "4"))
    for alias, sheet, cname, label in SURFACE_RULES:
        name = SURFACE_PREFIX + alias
        tiles = "".join(f"\t\t{sheet}_{i}\n" for i in (0, 5, 6, 7))
        rules += f"alias\n{{\n    name = {name}\n    tiles = [\n{tiles}    ]\n}}\n"
        rules += (f"rule\n{{\n    label = UK pavement: {label}\n    bitmap = 0\n"
                  f"    color = {' '.join(str(v) for v in colours[cname])}\n    tiles = {name}\n"
                  f"    layer = 0_Floor\n}}\n")
        for d, layer, slot in SURFACE_BLENDS:
            blends += (f"blend\n{{\n    layer = {layer}\n    mainTile = {name}\n    blendTile = {sheet}_{slot}\n"
                       f"    dir = {d}\n    exclude = {exclude}\n    exclude2 = [\n{exclude2}    ]\n}}\n")
    return rules, blends, len(SURFACE_RULES)


# The English countryside's floors (countryside.py, 2026-10-29): fields by crop, their margins,
# gateway mud, farm tracks - each a rule of its own like the pavements above (an alias of the
# set's four full tiles, a 0_Floor rule for its colour from pz_colors, painted by Building_types'
# streets/country_ground.py after Build). Blends (BLEND_KIND):
#   "field": onto the grasses, dirt and sand round it and onto the fields ranked after it
#     (FIELD_RANK: the mud apron over the margin over the crop), never onto a track, a paved
#     ground or water; the vanilla grasses' blends leave our ground out (_country_excludes), so
#     a field's edge is its own soft edge onto the verge, not the verge's onto it;
#   "track": hardcore, concrete, a lane's crumbly edge - onto grass and the fields;
#   None: the two-rut sets and the lane's middle, their edges drawn into the tiles (a run's
#     squares meet unbroken across and along the track).
# The grassy floors (pasture, margin) take medium grass's vegetation rules (VEG_LIKE: short and
# long grass, the trees' grass...: they are conditioned on the ground's colour); a crop, mud or a
# track takes none (no grass tufts in stubble; country_ground.py leaves a square under a tree
# its grass).
COUNTRY_PREFIX = "ukcountry_"
COUNTRY_LABEL = "UK country"
FIELD_RANK = ["mud", "margin", "pasture", "rape", "rape_flowering", "stubble_x", "stubble_y", "plough_x", "plough_y"]
VEG_LIKE = "117 117 47"                     # medium grass: the vegetation rules a grassy floor copies
GRASSY = ("pasture", "margin")
GRASS_MAINS = ("darkgrass", "medgrass", "lightgrass")


def _off_name(off: float) -> str:
    return ("m" if off < 0 else "p") + f"{abs(off):.3f}".replace(".", "_")


def country_rules_table() -> list[tuple[str, str, int, tuple, str, str | None]]:
    """[(alias, sheet, set index in the sheet, colour, label, blend kind)] from pz_colors' tables
    (their order is countryside.py's: GROUND, TWIN, TRACKS)."""
    sys.path.insert(0, pack.KNOXMAP)
    from generator import pz_colors as PC
    out = []
    for k, name in enumerate(PC.FIELD_SETS):
        out.append((COUNTRY_PREFIX + name, pack.NATURAL_NAMES["blends_fields_uk_01"], k, PC.FIELD_COLOURS[name],
                    f"field {name}", "field"))
    for k, (ax, off) in enumerate(PC.TWIN_SETS):
        out.append((COUNTRY_PREFIX + f"twin_{ax}_{_off_name(off)}", "blends_tracks_uk_01", k, PC.TWIN_COLOURS[(ax, off)],
                    f"two-rut track {ax} {off:+.3f}", None))
    for k, name in enumerate(PC.TRACK2_SETS):
        out.append((COUNTRY_PREFIX + name, "blends_tracks_uk_02", k, PC.TRACK2_COLOURS[name], f"track {name}",
                    None if name in ("lane_x", "lane_y") else "track"))
    # the two-rut track's bends (blends_tracks_uk_03): a rule a square, its one tile (kind "bend":
    # the index is its slot, no blends - its edges are drawn into it, as the straight sets')
    h, n = PC.CORNER_N // 2, PC.CORNER_N
    for (c, i, j), colour in sorted(PC.CORNER_COLOURS.items()):
        slot = c * n * n + (j + h) * n + (i + h)
        out.append((COUNTRY_PREFIX + f"bend{c}_{slot - c * n * n}", "blends_tracks_uk_03", slot, colour,
                    f"two-rut bend {c} square {i:+d} {j:+d}", "bend"))
    return out


_OURS_COUNTRY_RULES = re.compile(r"alias\n\{\n    name = " + COUNTRY_PREFIX + r"\w+\n.*?\n\}\n"
                                 r"|rule\n\{\n    label = " + COUNTRY_LABEL + r"[^\n]*\n.*?\n\}\n", re.S)
_OURS_COUNTRY_BLENDS = re.compile(r"blend\n\{\n    layer = \w+\n    mainTile = " + COUNTRY_PREFIX + r"\w+\n.*?\n\}\n",
                                  re.S)
_RULE = re.compile(r"rule\n\{\n(.*?)\n\}\n", re.S)


def _country_excludes(blends: str, ours: list[str]) -> str:
    """Our aliases out of every blend's exclude list, then into the vanilla grasses' (GRASS_MAINS)."""
    def fix(m):
        words = [w for w in m.group(3).split() if not w.startswith(COUNTRY_PREFIX)]
        if m.group(2) in GRASS_MAINS:
            words += ours
        return m.group(1) + " ".join(words)
    return _EXCLUDE_LINE.sub(fix, blends)


def country_rules(rules: str, blends: str, back: bool) -> tuple[str, str, int]:
    """The countryside floors' aliases, rules, vegetation rules and blends into Rules.txt and
    Blends.txt (or, back, out of them); run again, the same. (Rules, blends, how many floors in.)"""
    rules = _OURS_COUNTRY_RULES.sub("", rules).rstrip("\n") + "\n"
    blends = _OURS_COUNTRY_BLENDS.sub("", blends).rstrip("\n") + "\n"
    table = country_rules_table()
    ours = [a for a, *_r in table]
    blends = _country_excludes(blends, [] if back else ours)
    if back:
        return rules, blends, 0
    veg = [b + "\n" for b in _RULE.findall(rules)          # each body with its last line's newline
           if "    bitmap = 1\n" in b + "\n" and f"    condition = {VEG_LIKE}\n" in b + "\n"]
    fields = {a: rank for rank, n in enumerate(FIELD_RANK) for a in (COUNTRY_PREFIX + n,)}
    unblended = [a for a, _s, _k, _c, _l, kind in table if kind in (None, "bend")]
    tracks = [a for a, _s, _k, _c, _l, kind in table if kind == "track"]
    base = ("water clay scorchedEarth CharredEarth pavingstone lightgravel lightpothole darkpothole "
            "street street2 street3 street4")
    pave = [SURFACE_PREFIX + a for a, _s, _c, _l in SURFACE_RULES]
    exclude2 = "".join(f"\tstreet_trafficlines_01 0_FloorOverlay{k}\n" for k in ("", "2", "3", "4"))
    for alias, sheet, k, colour, label, kind in table:
        tiles = (f"\t\t{sheet}_{k}\n" if kind == "bend"           # a bend's square: its one tile, slot k
                 else "".join(f"\t\t{sheet}_{16 * k + i}\n" for i in (0, 5, 6, 7)))
        rules += f"alias\n{{\n    name = {alias}\n    tiles = [\n{tiles}    ]\n}}\n"
        rules += (f"rule\n{{\n    label = {COUNTRY_LABEL}: {label}\n    bitmap = 0\n"
                  f"    color = {' '.join(str(v) for v in colour)}\n    tiles = {alias}\n"
                  f"    layer = 0_Floor\n}}\n")
        if alias[len(COUNTRY_PREFIX):] in GRASSY:
            for body in veg:
                lab = re.search(r"    label = ([^\n]*)", body)
                body = re.sub(r"    label = [^\n]*", f"    label = {COUNTRY_LABEL} veg: "
                              f"{lab.group(1) if lab else ''} on {alias[len(COUNTRY_PREFIX):]}", body)
                body = body.replace(f"    condition = {VEG_LIKE}\n",
                                    f"    condition = {' '.join(str(v) for v in colour)}\n")
                rules += f"rule\n{{\n{body}}}\n"
        if kind in (None, "bend"):
            continue
        if kind == "field":
            above = [a for a, r in fields.items() if r <= fields[alias]]      # itself and those over it
            # (not the two-rut squares: a field's soft edge over a track's grassy edge, so a tramline
            # meets the crop softly, as a track meets the grass)
            exclude = " ".join([base, *pave, *tracks, *above])
        else:
            exclude = " ".join([base, *pave, *unblended, *tracks])
        for d, layer, slot in SURFACE_BLENDS:
            blends += (f"blend\n{{\n    layer = {layer}\n    mainTile = {alias}\n    blendTile = {sheet}_{16 * k + slot}\n"
                       f"    dir = {d}\n    exclude = {exclude}\n    exclude2 = [\n{exclude2}    ]\n}}\n")
    return rules, blends, len(table)


# The English trees (uk_trees.py): a vegetation rule each species and size, its colour from
# uk_trees.rule_table (Building_types' trees.py and hedgerows.py paint it), one of its leafy frames.
TREE_LABEL = "UK tree e_uk"
_OURS_TREE_RULES = re.compile(r"rule\n\{\n    label = " + re.escape(TREE_LABEL) + r"[^\n]*\n.*?\n\}\n", re.S)


def tree_rules(rules: str, back: bool) -> tuple[str, int]:
    """The tree rules into Rules.txt (or, back, out); run again, the same."""
    rules = _OURS_TREE_RULES.sub("", rules).rstrip("\n") + "\n"
    if back or not pack.TREE_SHEETS:
        return rules, 0
    import uk_trees
    table = uk_trees.rule_table()
    for sp, size, colour, tiles in table:
        body = "".join(f"        {t}\n" for t in tiles)
        rules += (f"rule\n{{\n    label = {TREE_LABEL}{sp} {size}\n    bitmap = 1\n"
                  f"    color = {colour[0]} {colour[1]} {colour[2]}\n    tiles = [\n{body}    ]\n"
                  f"    layer = 0_Vegetation\n}}\n")
    return rules, len(table)


def _read(path: str) -> tuple[str, bool]:
    raw = open(path, "rb").read()
    return raw.decode("utf-8").replace("\r\n", "\n"), b"\r\n" in raw[:4096]


def _write(path: str, text: str, crlf: bool) -> None:
    with open(path, "w", encoding="utf-8", newline="\r\n" if crlf else "\n") as f:
        f.write(text)


def main() -> int:
    back = "--undo" in sys.argv
    if "--vanilla-to" in sys.argv:
        return vanilla_to(sys.argv[sys.argv.index("--vanilla-to") + 1])
    if "--rules-only" in sys.argv:
        for f in ("Rules.txt", "Blends.txt"):
            b = os.path.join(CONFIG, f + ".pre-uk-tiles")
            if not os.path.exists(b):
                shutil.copy(os.path.join(CONFIG, f), b)
        swap_rules(CONFIG, CONFIG, back)
        print("UK tiles in the rules (no sheets)" if not back else "rules back to the vanilla surfaces")
        return 0
    for f in FILES:
        b = os.path.join(CONFIG, f + ".pre-uk-tiles")
        if not os.path.exists(b):
            shutil.copy(os.path.join(CONFIG, f), b)

    path = os.path.join(CONFIG, "Tilesets.txt")
    tilesets, crlf = _read(path)
    for name, (cols, rows, _like, _slots) in pack.SHEETS.items():
        entry = f"tileset\n{{\n    file = {pack.SHEET_PACK[name]}.pack/{name}\n    size = {cols},{rows}\n}}\n"
        # Any entry for this sheet, whatever size it says or pack it names: a sheet that
        # grew kept a stale size, and the tools cut its tiles wrong (2026-10-12); Westminster's
        # sheets moved to their own pack (2026-10-25).
        old = re.compile(r"tileset\n\{\n    file = (?:" + "|".join(map(re.escape, pack.PACKS)) + r")\.pack/"
                         + re.escape(name) + r"\n    size = \d+,\d+\n\}\n")
        tilesets = old.sub("", tilesets)
        if back:
            continue
        shutil.copy(sheet_file(pack.SHEET_PNG.get(name, name) + ".png"),
                    os.path.join(TOOLS, "Tiles", "2x", name + ".png"))
        tilesets = tilesets.rstrip("\n") + "\n" + entry
    _write(path, tilesets, crlf)

    swap_rules(CONFIG, CONFIG, back)
    print("map tools back to the vanilla surfaces" if back else "UK sheets registered")
    return 0


def vanilla_to(out_dir: str) -> int:
    """The map tools' Rules.txt and Blends.txt with the vanilla tiles back, into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    swap_rules(CONFIG, out_dir, True)
    print(f"vanilla rules -> {out_dir}")
    return 0


def swap_rules(src_dir: str, out_dir: str, back: bool) -> None:
    """Rules.txt and Blends.txt from src_dir, our tiles in (or, back, out), into out_dir."""
    swap = {**UNRENAME, **{v: k for k, v in SWAP.items()}} if back else {**RENAME, **SWAP}
    texts = {}
    for f in ("Rules.txt", "Blends.txt"):
        path = os.path.join(src_dir, f)
        text, crlf = _read(path)
        n = 0
        def one(t):
            nonlocal n
            n += t.group(1) in swap
            return swap.get(t.group(1), t.group(1))
        text = TILE_NAME.sub(one, text)
        print(f"{f}: {n} tile names swapped")
        if f == "Rules.txt":
            lamps = {v: k for k, v in LAMP_SWAP.items()} if back else LAMP_SWAP
            text, k = LAMP_NAME.subn(lambda t: lamps.get(t.group(1), t.group(1)), text)
            print(f"Rules.txt: {k} street lamps {'back to vanilla' if back else 'ours'}")
            drains = {v: k for k, v in DRAIN_SWAP.items()} if back else DRAIN_SWAP
            text, k = DRAIN_NAME.subn(lambda t: drains.get(t.group(1), t.group(1)), text)
            print(f"Rules.txt: {k} storm drains {'back to vanilla' if back else 'ours'}")
            text, k = alias_adds(text, back)
            print(f"Rules.txt: {k} foliage tiles in the plant lists")
        texts[f] = (text, crlf)
    (rules, rcrlf), (blends, bcrlf) = texts["Rules.txt"], texts["Blends.txt"]
    rules, blends, k = surface_rules(rules, blends, back)
    print(f"Rules.txt, Blends.txt: {k} UK pavement surfaces in")
    rules, blends, k = country_rules(rules, blends, back)
    print(f"Rules.txt, Blends.txt: {k} UK countryside floors in")
    rules, k = tree_rules(rules, back)
    print(f"Rules.txt: {k} UK tree rules in")
    _write(os.path.join(out_dir, "Rules.txt"), rules, rcrlf)
    _write(os.path.join(out_dir, "Blends.txt"), blends, bcrlf)


if __name__ == "__main__":
    sys.exit(main())
