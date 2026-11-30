"""The UK tile packs as Build 42 mods: .pack, .tiles and mod.info.

    python pack.py [--install]

Reads the sheets in build/sheets/<group>/ (sheet_paths.py; SHEETS below), writes
build/mod/<pack>/ (42/mod.info, common/mod.info, common/media/...) for each of
PACKS - KnoxMapUK_Tiles (every map) and KnoxMapUK_Westminster (Westminster's own
sheets) - and with --install copies them into the game's mods folder (~/Zomboid/mods).

Formats, as Erika's Tiles ships them (decoded 2026-10-12):
- .pack ("PZPK", version 1): one page per sheet, mask 1; each sprite cropped
  to its visible box, with its offset in the 128 x 256 frame (a floor:
  126 x 64 at 0, 192). The page's PNG is the sheet itself.
- .tiles ("tdef", version 1): per tileset its name, image, columns, rows, id
  and per tile its properties; strings end in a newline, ints little-endian.
  The game numbers a sprite tiledef * 100000 + tileset id * 1000 + index, so
  TILEDEF must be unique among the mods a player runs (Erika's is 1991).
  A readable copy goes beside it as .tiles.txt.

Properties are copied from the vanilla tile each slot stands in for (read
from the game's own newtiledefinitions.tiles): data, not art.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import struct
import sys

import numpy as np
from PIL import Image
from sheet_paths import sheet_file

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # asset_creator: acpaths
import acpaths  # noqa: E402
KNOXMAP = acpaths.KNOX

PACK = "KnoxMapUK_Tiles"
NAME = "KnoxMap UK Tiles"
TILEDEF = 7342               # working number; to settle before the first release (APPROACH.md 5)


def floor_set(base: int) -> list:
    """A floor set's 16 slots -> the vanilla set starting at base (floor_tiles.py's layout)."""
    return [base + i for i in range(12)] + [None] * 4


# sheet: (columns, rows, vanilla sheet its slots copy properties from, slot -> vanilla index).
# A sheet's tileset id is its place in this list (write_tdef): add new sheets
# at the end, or every sprite id after it changes and saved worlds draw the
# wrong tiles.
SHEETS = {
    "blends_street_uk_01": (8, 2, "blends_street_01", floor_set(96)),    # pavement flags (street)
    "blends_street_uk_02": (8, 2, "blends_street_01", floor_set(80)),    # carriageway (street2)
    "blends_street_uk_03": (8, 2, "blends_street_01", floor_set(32)),    # worn tarmac (street4)
    "blends_natural_uk_01": (8, 6, "blends_natural_01", [16 + i for i in range(16)] + [32 + i for i in range(16)]
                             + [48 + i for i in range(16)]),
    "street_curbs_uk_01_blend_pavement": (8, 11, "street_curbs_01_blend_gravel", list(range(88))),
    "street_curbs_uk_01_blend_dark_grass": (8, 11, "street_curbs_01_blend_dark_grass", list(range(88))),
    "street_curbs_uk_01_blend_medium_grass": (8, 11, "street_curbs_01_blend_medium_grass", list(range(88))),
    "street_curbs_uk_01_blend_light_grass": (8, 11, "street_curbs_01_blend_light_grass", list(range(88))),
    "street_curbs_uk_01_blend_street": (8, 11, "street_curbs_01_blend_street", list(range(88))),
    # A country lane's worn edge (lane_edges.py, 2026-11-03): floor overlays, as vanilla's grass
    # kerb overlay (markings.py lays them on a lane's carriageway beside the verge).
    "street_curbs_uk_01_lane_edge": (8, 4, "street_curbs_01_blend_dark_grass", [40] * 32),
    # Garden walls (walls.py): low ones as vanilla's low brick wall (hoppable),
    # tall ones as its tall concrete fence (climbable); slots name their vanilla tile.
    "walls_garden_uk_01": (8, 2, None, [f"walls_exterior_house_low_01_{i}" for i in (12, 12, 13, 13, 14, 15)] + [None] * 2
                           + [f"fencing_01_{i}" for i in (40, 40, 41, 41, 42, 43)] + [None] * 2),
}
# Angled boundaries (diag_walls.py): per style 14 pictures (no properties:
# seen, not solid) and three invisible pieces with the style's own straight
# pieces' properties (west, north, both), which Build lays on the staircase.
DIAG_STYLE_TILES = {   # style: its straight west, north and corner pieces (vanilla names)
    "uk_brick_low": ("walls_exterior_house_low_01_12", "walls_exterior_house_low_01_13", "walls_exterior_house_low_01_14"),
    "uk_brick_tall": ("fencing_01_40", "fencing_01_41", "fencing_01_42"),
    "hedge_low": ("vegetation_ornamental_01_5", "vegetation_ornamental_01_4", "vegetation_ornamental_01_6"),
    "hedge_tall": ("vegetation_ornamental_01_1", "vegetation_ornamental_01_0", "vegetation_ornamental_01_2"),
    "short_wooden": ("fencing_01_35", "fencing_01_32", "fencing_01_36"),
    "tall_wooden": ("fencing_01_11", "fencing_01_8", "fencing_01_12"),
    "black_metal": ("fencing_01_2", "fencing_01_1", "fencing_01_3"),
    # English fences (uk_fences.py, 2026-10-28): as vanilla's tall wooden fence and its white picket
    "uk_closeboard": ("fencing_01_11", "fencing_01_8", "fencing_01_12"),
    "uk_lap": ("fencing_01_11", "fencing_01_8", "fencing_01_12"),
    "uk_picket": ("fencing_01_4", "fencing_01_5", "fencing_01_6"),
    "uk_closeboard_low": ("fencing_01_35", "fencing_01_32", "fencing_01_36"),     # as the short wooden: hoppable
}
DIAG_ORDER = ["uk_brick_low", "uk_brick_tall", "hedge_low", "hedge_tall", "short_wooden", "tall_wooden", "black_metal",
              "uk_closeboard", "uk_lap", "uk_picket", "uk_closeboard_low"]
SHEETS["boundaries_diag_uk_01"] = (8, len(DIAG_ORDER) * 3, None, [v for st in DIAG_ORDER
                                                 for v in [None] * 16 + list(DIAG_STYLE_TILES[st]) + [None] * 5])
# Dirt from the user's photo (dirt.py), after every other sheet (a sheet's id is its place).
SHEETS["blends_natural_uk_02"] = (8, 2, "blends_natural_01", floor_set(64))
# 1990s street furniture (asset_creator/src/street_objects.py, Blender; street_sheet.py):
# pillar boxes and K6 / KX100 kiosks facing S, E, N, W, Belisha beacons (unlit,
# lit), a cone, then traffic signals (red, red + amber, green, amber; each
# facing S, E, N, W). Each stands in for vanilla's mail box, pay phone, post,
# cone and signal head.
_SD, _LO = "street_decoration_01_", "lighting_outdoor_01_"
SHEETS["street_furniture_uk_01"] = (8, 4, None, [_SD + str(i) for i in (8, 9, 10, 11)]
                                    + [_SD + str(i) for i in (39, 38, 47, 46)] * 2
                                    + [_SD + "56", _SD + "56", _SD + "26", None]
                                    + [_LO + str(i) for i in (12, 13, 14, 15)] * 4)
# More of it (street_objects.py): TV aerials (vanilla's old antenna), benches
# (its two-tile park bench, piece for piece), bollards and keep-left bollards
# (the barrier post), road works barriers (the short wooden fence: a W or N
# edge, hoppable), road signs and town signs (the signal head, stripped as
# above), front doors (vanilla's door, four sprites a door as its are).
_FS, _AN = "furniture_seating_outdoor_01_", "appliances_com_01_80"
SHEETS["street_furniture_uk_02"] = (8, 3, None, [_AN] * 4 + [_FS + str(i) for i in range(8)]
                                    + [_SD + "56"] * 6
                                    + ["fencing_01_35", "fencing_01_32", "fencing_01_35", "fencing_01_32"]
                                    + [_SD + "39", _SD + "38"])      # the police box (an easter egg), S and E
SHEETS["road_signs_uk_01"] = (8, 6, None, [_LO + "12"] * 48)
SHEETS["doors_uk_01"] = (8, 4, None, [f"fixtures_doors_01_{i}" for i in range(4)] * 8)
# UK foliage (asset_creator/src/foliage.py): meadow grass, nettles, cow
# parsley, bracken, brambles, foxgloves, bluebells, daffodils, rushes as
# vanilla's ground cover (low) or its low bush (tall); hawthorn, elder, holly
# and gorse as its bush; the fruiting brambles keep the bush's berries to forage.
_GC, _FO = "vegetation_groundcover_01_0", "vegetation_foliage_01_"
# The grasses (meadow 0-3, pasture sward 20-23: user, 2026-11-10) as vanilla's long-grass overlay:
# canBeRemoved (the player can pull it up, "Remove Grass") and MoveWithWind, which the ground cover lacks.
_LG = "blends_grassoverlays_01_24"
SHEETS["vegetation_uk_01"] = (8, 3, None, [_LG] * 4 + [_FO + "11"] * 7 + [_FO + "8", _FO + "11"] + [_GC] * 3
                              + [_FO + "8"] * 4 + [_LG] * 4)
# The street's last American pieces and the countryside's (asset_creator
# streetscape.py, 2026-10-14): the street lamp (vanilla's lamp, its arm N E S W,
# sodium-orange light); double yellows (vanilla's lines); field gates (its
# fence gate), stiles (its short wooden fence), kissing gates (nothing: walked
# through), telegraph pole (solid), its top and wires; and the kerbs, slot for
# slot vanilla's three kerb sheets (kerb_shapes.py: the same shapes).
SHEETS["street_lighting_uk_01"] = (8, 1, None, [f"lighting_outdoor_01_{i}" for i in (8, 9, 10, 11)] + [None] * 4)
SHEETS["road_markings_uk_01"] = (8, 1, None, ["street_trafficlines_01_24"] * 8)
_FG = "fixtures_doors_fences_01_"
SHEETS["countryside_uk_01"] = (8, 3, None, [_FG + str(i) for i in (4, 5, 6, 7)] * 2
                               + ["fencing_01_35", "fencing_01_32"] + [None] * 14)
SHEETS["street_curbs_uk_01"] = (8, 8, "street_curbs_01", list(range(64)))
SHEETS["street_curbs_uk_01_diag"] = (8, 10, "street_curbs_01_diag", list(range(80)))
SHEETS["street_curbs_uk_01_diag_2"] = (8, 10, "street_curbs_01_diag_2", list(range(80)))
# The road markings of one and two tiles (streetscape.py, marking_faces.py;
# 2026-10-14) as vanilla's lines; the town centre (townscape.py): bus stops
# (the signal post, as the signs), shelters (nothing: walked into; their
# glass is not a wall - PLAN E), street cabinets (solid), the litter bin (vanilla's public bin: a bin to
# search), grit bins (its grey bin), guard railing (W
# and N: the short wooden fence, hoppable; E and S only seen), cycle stands solidtrans; pubs' signs
# (the signal post).
_TC = "trashcontainers_01_"
SHEETS["road_markings_uk_02"] = (8, 14, None, ["street_trafficlines_01_24"] * 109 + [None] * 3)
SHEETS["street_furniture_uk_03"] = (8, 4, None, [_LO + "12"] * 4 + [None] * 8 + [_TC + "21"] + [_TC + "18"] * 4
                                    + [None] * 6 + ["fencing_01_35", "fencing_01_32", None, None] + [None] * 5)
SHEETS["pub_signs_uk_01"] = (8, 5, None, [_LO + "12"] * 34 + [None] * 6)
# Road gullies (streetscape.py, user 2026-10-14): square British grates, W N E S,
# as vanilla's drains (its two: W and N), for which register.py swaps them.
SHEETS["street_drains_uk_01"] = (8, 1, None, [_SD + "13", _SD + "14", _SD + "13", _SD + "14"] + [None] * 4)
DROP_PROPS = {"CanScrap", "Material"}
# An invisible collision piece must not turn visible or be carried off: no snow
# or burnt overlay, not movable (the picture beside it would be left behind).
INVISIBLE_DROP = {"SnowTile", "BurntTile", "IsMoveAble", "PickUpLevel", "PickUpTool", "PickUpWeight",
                  "PlaceTool", "MoveType", "CustomName", "GroupName", "Facing"}        # the concrete fence's scrap metal: not a brick wall's
# Street furniture: not carried off (a kiosk is no wall phone; turning one would
# swap in vanilla's sprites), no vanilla snow overlay (another shape), and the
# signal head's street light dropped (one amber light, and an on-sprite we have not).
STREET_DROP = {"SnowTile", "IsMoveAble", "PickUpLevel", "PickUpTool", "PickUpWeight", "PlaceTool", "MoveType",
               "HasLightOnSprite", "lightswitch", "streetlight", "lightR", "lightG", "lightB",
               "BurntTile", "ForceSingleItem",        # (a barrier burnt: vanilla's burnt wooden fence)
               # A car's knock swapped in vanilla's dented US mail box or cone (review, 2026-10-14);
               # the donor's scrap materials and a bin's trash flag are its, not ours.
               "DamagedSprite", "Material2", "Material3", "MaterialType", "IsTrashCan"}
# Properties a slot has that its vanilla tile lacks: a kiosk fills its square
# (vanilla's phone hangs on a wall), a signal stands on its own pole.
ADD_PROPS = {"street_furniture_uk_01": {**{k: [("solid", "")] for k in range(4, 12)},
                                        12: [("CustomName", "Belisha Beacon")], 13: [("CustomName", "Belisha Beacon")],
                                        **{k: [("solidtrans", "")] for k in range(16, 32)}},
             "street_furniture_uk_02": {12: [("StopCar", ""), ("CustomName", "Bollard")],      # iron, concrete: cars stop
                                        13: [("StopCar", ""), ("CustomName", "Bollard")],
                                        **{k: [("CustomName", "Keep Left Bollard")] for k in range(14, 18)},
                                        **{k: [("solid", ""), ("CustomName", "Police Box")] for k in (22, 23)}},
             "street_lighting_uk_01": {k: [("lightR", "255"), ("lightG", "150"), ("lightB", "50"),
                                           ("CustomName", "Street Lamp")] for k in range(4)},
             "countryside_uk_01": {**{k: [("CustomName", "Field Gate")] for k in range(8)},
                                   8: [("CustomName", "Stile")], 9: [("CustomName", "Stile")],
                                   10: [("CustomName", "Kissing Gate")], 11: [("CustomName", "Kissing Gate")],
                                   12: [("CustomName", "Telegraph Pole"), ("solidtrans", ""), ("BlocksPlacement", "")]},
             "vegetation_uk_01": {k: [("CustomName", n)] for k, n in enumerate(
                 ["Long Grass"] * 4 + ["Nettles"] * 2 + ["Cow Parsley"] * 2 + ["Bracken"] * 2 + ["Brambles"] * 2
                 + ["Foxgloves", "Bluebells", "Daffodils", "Rushes", "Hawthorn", "Elder", "Holly", "Gorse"]
                 + ["Grass", "Grass", "Buttercups", "Daisies"])},
             "road_signs_uk_01": {k: [("solidtrans", "")] for k in range(48)},
             "street_furniture_uk_03": {**{k: [("solidtrans", ""), ("CustomName", "Bus Stop")] for k in range(4)},
                                        **{k: [("CustomName", "Bus Shelter")] for k in range(4, 12)},
                                        12: [("CustomName", "Litter Bin")],
                                        **{k: [("CustomName", "Grit Bin")] for k in range(13, 17)},
                                        **{k: [("solid", ""), ("CustomName", "Street Cabinet")] for k in range(17, 21)},
                                        21: [("solidtrans", ""), ("CustomName", "Cycle Stand")],
                                        22: [("solidtrans", ""), ("CustomName", "Cycle Stand")],
                                        **{k: [("CustomName", "Guard Railing")] for k in range(23, 27)}},
             "pub_signs_uk_01": {k: [("solidtrans", ""), ("CustomName", "Pub Sign")] for k in range(34)}}
# Properties of the vanilla tile a slot must not take: the barrier post's and
# old antenna's place in their own multi-tile objects (ours stand alone).
SLOT_DROP = {"street_furniture_uk_01": {k: {"SpriteGridPos", "GroupName", "CustomName", "Facing", "IsLow"}
                                        for k in (12, 13)},     # the beacons: not a piece of the barrier post's barrier
             "street_lighting_uk_01": {k: {"HasLightOnSprite", "SnowTile", "lightR", "lightG", "lightB"} for k in range(4)},
             "countryside_uk_01": {**{k: {"CustomName"} for k in range(8)},
                                   8: {"BurntTile", "SnowTile"}, 9: {"BurntTile", "SnowTile"}},
             "vegetation_uk_01": {k: {"CustomName"} | ({"container"} if k != 11 else set()) for k in range(20)},
             "street_furniture_uk_02": {**{k: {"SpriteGridPos", "Facing"} for k in range(4)},
                                        **{k: {"CustomName", "GroupName", "Facing", "MoveType"} for k in (22, 23)},
                                        **{k: {"SpriteGridPos", "Facing", "GroupName", "CustomName"} for k in range(12, 18)}},
             "street_furniture_uk_03": {k: {"Facing", "GroupName", "CustomName", "BurntTile", "SnowTile"} for k in range(12, 27)}}
STREET_SHEETS = {"street_furniture_uk_01", "street_furniture_uk_02", "road_signs_uk_01", "vegetation_uk_01",
                 "street_furniture_uk_03", "pub_signs_uk_01", "street_drains_uk_01"}

# Build 42: the shape behind each wall sprite (tileGeometry.txt; a square is
# -5000..5000 across, 10000 a metre up) and the vanilla sprite whose depth
# picture it borrows (tileDepthTextureAssignments.txt), as Erika's Tiles does.
_T, _LOW, _TALL = 2190, 9690, 18280          # walls.py: T 14 px, 11 and 22 courses with the coping
_BOX = {"west": [(-5000, 0, -5000, -5000 + _T, 5000)], "north": [(-5000, 0, -5000, 5000, -5000 + _T)],
        "post": [(-5000, 0, -5000, -5000 + _T, -5000 + _T)]}
_BOX["corner"] = _BOX["west"] + _BOX["north"]
GEOMETRY = {"walls_garden_uk_01": {base + i: [(x0, y0, z0, x1, h, z1) for x0, y0, z0, x1, z1 in _BOX[kind]]
                                   for base, h in ((0, _LOW), (8, _TALL))
                                   for i, kind in enumerate(("west", "west", "north", "north", "corner", "post"))}}
_DIAG_CUTS = [((0, 1), (1, 0)), ((0, 0), (1, 1)), ((0, 1), (1, .5)), ((0, .5), (1, 0)), ((0, 0), (1, .5)),
              ((0, .5), (1, 1)), ((0, 1), (.5, 0)), ((.5, 1), (1, 0)), ((0, 0), (.5, 1)), ((.5, 0), (1, 1)),
              ((.5, 0), (0, .5)), ((1, .5), (.5, 1)), ((.5, 0), (1, .5)), ((0, .5), (.5, 1))]
_DIAG_H = {"uk_brick_low": 62, "uk_brick_tall": 117, "hedge_low": 60, "hedge_tall": 108,
           "short_wooden": 66, "tall_wooden": 146, "black_metal": 70,      # px, as diag_walls.py
           "uk_closeboard": 121, "uk_lap": 119, "uk_picket": 63,           # (uk_fences.py: posts' tops)
           "uk_closeboard_low": 68}
# The angled pictures: DIAG_BOXES upright boxes, each round its own stretch of
# the line plus the wall's thickness, so together they cover the whole picture
# (three small boxes left most of each picture without depth - gaps in game,
# 2026-10-12; a turned box would be one, but its sign is not checked yet).
DIAG_BOXES, _HALF_T = 8, 700


def _diag_boxes(a, b, h):
    out = []
    for k in range(DIAG_BOXES):
        f0, f1 = k / DIAG_BOXES, (k + 1) / DIAG_BOXES
        xs = [-5000 + 10000 * (a[0] + (b[0] - a[0]) * f) for f in (f0, f1)]
        zs = [-5000 + 10000 * (a[1] + (b[1] - a[1]) * f) for f in (f0, f1)]
        out.append((round(min(xs)) - _HALF_T, 0, round(min(zs)) - _HALF_T,
                    round(max(xs)) + _HALF_T, h, round(max(zs)) + _HALF_T))
    return out


GEOMETRY["boundaries_diag_uk_01"] = {k * 24 + c: _diag_boxes(a, b, _DIAG_H[st] * 156)
                                     for k, st in enumerate(DIAG_ORDER) for c, (a, b) in enumerate(_DIAG_CUTS)}
# (The garden walls borrowed vanilla walls' and fences' depth pictures until
# 2026-10-14: they covered 76-82% of a wall piece and 20-42% of a pier, and the
# game cut the rest - gaps. walls.py now writes their own DEPTH_ sheet.)
DEPTH: dict = {}


def _street_geometry(sheet) -> dict:
    """street_sheet.py's collision shapes (cylinders standing on the floor, boxes)."""
    path = sheet_file(sheet + ".geometry.json")
    if not os.path.exists(path):
        return {}
    shapes = json.load(open(path, encoding="utf-8"))["geometry"]
    return {int(k): [("cylinder", *g["cylinder"]) if "cylinder" in g else tuple(g["box"]) for g in v]
            for k, v in shapes.items() if v}


for _sheet in ("street_furniture_uk_01", "street_furniture_uk_02", "road_signs_uk_01", "doors_uk_01",
               "vegetation_uk_01", "street_lighting_uk_01", "countryside_uk_01", "street_furniture_uk_03",
               "pub_signs_uk_01"):
    GEOMETRY[_sheet] = _street_geometry(_sheet)
# The listed buildings' kits (asset_creator/listed_building_maker/makers:
# wall_kit.py, roof_kit.py, window_kit.py; 2026-10-18), in this order for
# good (a sheet's tileset id is its place). Each sheet's <sheet>.slots.json
# names, per slot, the vanilla piece it stands in for (its outline was cut to
# that piece's): the slot takes that piece's properties and its depth picture
# (vanilla's own tileDepthTextureAssignments). A window slot is a dict: its
# vanilla window and its own WindowShape.
WALL_KITS = ["brick_flemish", "brick_painted", "brick_chequer", "render_white", "render_cream", "timber_white",
             "timber_brick", "flint", "tile_hung", "weatherboard_black", "weatherboard_white"]
ROOF_KITS = ["tile", "slate", "thatch"]
KIT_SHEETS = ([f"walls_house_uk_01_{m}" for m in WALL_KITS] + [f"roofs_uk_01_{c}" for c in ROOF_KITS]
              + [f"roofs_30_uk_01_{c}" for c in ROOF_KITS] + ["fixtures_windows_uk_01", "doorways_uk_01",
                                                                    "listed_structures_uk_01", "wall_trim_uk_01",
                                                                    "drains_uk_01"]
              # landmarks (listed_building_maker/recipes, recipe_kit.py; 2026-10-19): the church's
              # own wall kit, then the recipe sheets in recipes/sheets.order.json's order
              + ["walls_house_uk_01_flint_church"] + json.load(open(os.path.join(
                  os.path.dirname(os.path.abspath(__file__)), "..", "..", "listed_building_maker", "recipes",
                  "sheets.order.json"), encoding="utf-8"))
              # housing style sets by sub-type (asset_creator/housing_kit; 2026-10-19), in
              # housing_kit/sheets.order.json's order (after the recipes: their ids move when a
              # recipe sheet is added, so the pack and the maps are rebuilt together)
              + json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                            "housing_kit", "sheets.order.json"), encoding="utf-8"))
              # the commercial kit (asset_creator/commercial_kit; 2026-10-20): shop fronts and
              # fascias, in commercial_kit/sheets.order.json's order, after the housing sets
              + json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                            "commercial_kit", "sheets.order.json"), encoding="utf-8")))
# Westminster's own sheets (Parliament, Westminster Bridge: listed_building_maker/recipes/
# westminster.order.json; 2026-10-25) are a pack of their own, KnoxMapUK_Westminster, numbered
# in that file's order: a sheet added for Westminster moves no id of Odiham's or Alton's.
WESTMINSTER_SHEETS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                                 "listed_building_maker", "recipes", "westminster.order.json"),
                                    encoding="utf-8"))
# Not carried over: wall paint (it swaps in vanilla's painted sprites), and a
# window's pick-up (the item would place vanilla's window) and snow overlay
# (vanilla's window's shape).
KIT_DROP = {"IsPaintable", "IsMoveAble", "PickUpLevel", "PickUpTool", "PickUpWeight", "PlaceTool", "MoveType"}
WINDOW_DROP = KIT_DROP | {"SnowTile", "WindowShape", "GroupName", "CustomName"}


def _vanilla_depth() -> dict:
    path = os.path.join(game_dir(), "media", "tileDepthTextureAssignments.txt")
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path, encoding="utf-8"):
        k, sep, v = line.strip().rstrip(",").partition(" = ")
        if sep:
            out[k] = v
    return out


def _add_kits() -> None:
    # No built sheets at all (the KnoxMap UK fork carries asset_creator's code, not its
    # art): nothing is packed here, and register.py's rules need only the names above.
    import glob
    if not glob.glob(os.path.join(BUILD, "sheets", "*", "*.slots.json")):     # (sheet_paths makes the folders)
        return
    vdepth = _vanilla_depth()
    for sheet in KIT_SHEETS + WESTMINSTER_SHEETS:
        _add_slots(sheet, vdepth, "listed_building_maker/makers, recipe_kit.py for a recipe sheet")


def _add_slots(sheet: str, vdepth: dict, maker: str, like_depth: bool = False) -> None:
    """One sheet from its <sheet>.slots.json into SHEETS (see _add_kits). like_depth: a
    piece liking a vanilla tile takes that tile's depth picture too (a sheet with no DEPTH_
    picture of its own: floors, floor overlays)."""
    path = sheet_file(sheet + ".slots.json")
    if not os.path.exists(path):
        # A sheet's tileset id is its place in this order: one left out would
        # shift every sheet after it (and the maps that name them). Make it first.
        raise SystemExit(f"pack.py: {sheet} has not been drawn yet ({path} is missing): run its maker "
                         f"({maker}), then pack again")
    slots = json.load(open(path, encoding="utf-8"))
    names, drop, add = [], {}, {}
    for k, s in enumerate(slots):
        if isinstance(s, dict) and s.get("like") and "WindowShape" not in s:
            # a recipe piece (recipe_kit.py): a vanilla tile's properties, ours added, our own depth
            names.append(s["like"])
            # its own properties replace the like-tile's of the same name (a chest's CustomName);
            # never the like-tile's place in a multi-tile object: our piece is its own sprite on
            # each square, and a one-square statue liking half a gallery statue, or a bench turned
            # east liking a pew laid west-east, was half an object to the game (multitile_check:
            # 392 on Parliament, 2026-10-22; the game hangs on those, LOG 2026-10-18)
            drop[k] = KIT_DROP | {"SpriteGridPos"} | set(s.get("drop", ())) | {pv[0] for pv in s.get("props", ())}
            add[k] = [tuple(pv) for pv in s.get("props", ())]
            if like_depth:
                DEPTH[f"{sheet}_{k}"] = vdepth.get(s["like"], s["like"])
            continue
        if isinstance(s, dict) and "props" in s:      # a piece of its own: only these properties
            names.append(None)
            add[k] = [tuple(pv) for pv in s["props"]]
            continue
        if isinstance(s, dict):
            names.append(s["like"])
            drop[k] = WINDOW_DROP
            add[k] = [("WindowShape", str(s["WindowShape"])), ("GroupName", "UK Window"),
                      ("CustomName", "Window")]
        else:
            names.append(s)
            drop[k] = KIT_DROP
        if names[-1]:
            DEPTH[f"{sheet}_{k}"] = vdepth.get(names[-1], names[-1])
    SHEETS[sheet] = (8, -(-len(slots) // 8), None, names)
    SLOT_DROP[sheet] = drop
    ADD_PROPS[sheet] = add


# Rules.txt and Blends.txt: the vanilla floor sets ours replace (register.py):
# (our sheet, our first slot, vanilla sheet, its first slot, how many).
FLOOR_REPLACES = [
    ("blends_street_uk_01", 0, "blends_street_01", 96, 12),      # pavement (street)
    ("blends_street_uk_02", 0, "blends_street_01", 80, 12),      # carriageway (street2)
    ("blends_street_uk_03", 0, "blends_street_01", 32, 12),      # worn tarmac (street4)
    ("blends_natural_uk_01", 0, "blends_natural_01", 16, 16),    # dark grass
    ("blends_natural_uk_01", 16, "blends_natural_01", 32, 16),   # medium grass
    ("blends_natural_uk_01", 32, "blends_natural_01", 48, 16),   # light grass
    ("blends_natural_uk_02", 0, "blends_natural_01", 64, 12),    # dirt (footpaths, tracks: dirt.py)
]


def game_dir() -> str:
    cfg = json.load(open(os.path.join(KNOXMAP, "knoxmap_config.json"), encoding="utf-8"))
    return cfg["pz_install"]


def vanilla_tdef() -> str:
    """The game's own newtiledefinitions.tiles: in media/tile_definitions/ since the game's
    update of 2026-11-09, in media/ before."""
    for sub in (("media", "tile_definitions"), ("media",)):
        path = os.path.join(game_dir(), *sub, "newtiledefinitions.tiles")
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"newtiledefinitions.tiles not found under {game_dir()}\\media")


_add_kits()

# English garden fences (uk_fences.py, 2026-10-28): close-board, waney-lap, picket, low close-board - west,
# west (no post), north, north (no post), corner, post a row. After every kit sheet: a sheet
# here moves no kit sheet's id. Close-board and lap as vanilla's tall wooden fence
# (climbable), the picket as its white picket (hoppable).
_TW, _PK = [f"fencing_01_{i}" for i in (11, 10, 8, 9, 12, 13)], [f"fencing_01_{i}" for i in (4, 4, 5, 5, 6, 7)]
_SW = [f"fencing_01_{i}" for i in (35, 34, 32, 33, 36, 37)]     # the low close-board: as the short wooden (hoppable)
SHEETS["fences_uk_01"] = (8, 4, None, _TW + [None] * 2 + _TW + [None] * 2 + _PK + [None] * 2 + _SW + [None] * 2)
_FT = 1400                                   # uk_fences.py: the line EDGE 0.07 m in, posts 0.1-0.13 m
_FBOX = {"west": [(-5000, 0, -5000, -5000 + _FT, 5000)], "north": [(-5000, 0, -5000, 5000, -5000 + _FT)],
         "post": [(-5000, 0, -5000, -5000 + _FT, -5000 + _FT)]}
_FBOX["corner"] = _FBOX["west"] + _FBOX["north"]
GEOMETRY["fences_uk_01"] = {base + i: [(x0, y0, z0, x1, h, z1) for x0, y0, z0, x1, z1 in _FBOX[kind]]
                            for base, h in ((0, 18900), (8, 18600), (16, 9900), (24, 10600))
                            for i, kind in enumerate(("west", "west", "north", "north", "corner", "post"))}

# More UK pavements (pavements.py, 2026-10-29): the tarmac footway, red and buff herringbone
# blocks, granite setts, York stone, buff and red blister tactile - floor sets with the
# pavement slabs' properties (blends_street_01 96-107), laid by their own Rules.txt colours
# (register.py SURFACE_RULES; the tactile by markings.py as floor overlays) - and the five
# floors' kerb-side overlays in the pavement's 88 shapes (overlays.py). At the end: no id
# before them moves.
for _n in range(4, 11):
    SHEETS[f"blends_street_uk_{_n:02d}"] = (8, 2, "blends_street_01", floor_set(96))
for _s in ("footway", "block_red", "block_buff", "setts", "york"):
    SHEETS[f"street_curbs_uk_01_blend_{_s}"] = (8, 11, "street_curbs_01_blend_gravel", list(range(88)))

# The English countryside (countryside.py, 2026-10-29): field hedges (straight, angled), the
# hedge-foot plants, the field floors, the farm tracks (two-rut sets by offset across the
# track; hardcore, concrete, lanes) and the field furniture - each sheet from its
# <sheet>.slots.json (the vanilla piece each slot stands in for). The floors are laid by their
# own Rules.txt colours (register.py COUNTRY_RULES; painted by Building_types'
# streets/country_ground.py), the rest by the objects' steps. At the end: no id before them moves.
COUNTRY_SHEETS = ["countryside_hedges_uk_01", "countryside_hedges_uk_02", "countryside_flora_uk_01",
                  "blends_fields_uk_01", "blends_tracks_uk_01", "blends_tracks_uk_02", "countryside_furniture_uk_01",
                  "blends_tracks_uk_03"]      # the two-rut track's bends (2026-10-31)
if SHEETS.get(KIT_SHEETS[0]):              # built sheets here (not the fork: _add_kits)
    _vd = _vanilla_depth()
    for _s in COUNTRY_SHEETS:
        _add_slots(_s, _vd, "countryside.py --only slots",
                   like_depth=not os.path.exists(sheet_file(f"DEPTH_{_s}.png")))

# English trees (uk_trees.py, baked in Blender by uk_trees_bake.py, 2026-10-31): oak, parkland oak,
# ash, beech, horse chestnut, sycamore, weeping willow, each in vanilla's four tree sizes (normal,
# JUMBO, JUMBOXL, JUMBOXXL) and its slot layout; every slot's properties its own (tree, wind,
# SnowTile, BurntTile) from <sheet>.slots.json, and its frame size there too (FRAME: 128 x 256 up to
# 896 x 1024, as vanilla's jumbo trees). Laid by register.py's tree rules (colours from
# uk_trees.rule_table); their seasons by the map mod's KnoxMapUKTrees.lua. At the end: no id moves.
FRAME: dict[str, tuple[int, int]] = {}      # sheet -> its frame (w, h), where not 128 x 256
TREE_SHEETS = []
if SHEETS.get(KIT_SHEETS[0]):
    import uk_trees as _ukt
    TREE_SHEETS = _ukt.sheets()
    for _s in TREE_SHEETS:
        _add_slots(_s, _vd, "uk_trees_bake.py")
        _fr = next(sl["frame"] for sl in json.load(open(sheet_file(_s + ".slots.json"), encoding="utf-8")) if sl)
        FRAME[_s] = (int(_fr[0]), int(_fr[1]))

# More of the countryside, after the trees (no id before them moves): the angled stock fence
# (countryside.py, 2026-10-31: diag_walls' layout, a/b blocks with and without a post; laid by
# Building_types' fences.py).
COUNTRY2_SHEETS = ["countryside_fences_uk_02"]
if SHEETS.get(KIT_SHEETS[0]):
    for _s in COUNTRY2_SHEETS:
        _add_slots(_s, _vd, "countryside.py --only slots",
                   like_depth=not os.path.exists(sheet_file(f"DEPTH_{_s}.png")))

# The car parks (Building_types carparks/, PLAN K; 2026-11-10), after everything (no id before them
# moves): the trolley shelter (src/car_park_objects.py: 1 x 3 squares in pieces, running N-S and
# E-W; solid but seen through), bottle banks and a clothes bank (the grey bin: searched); the bay
# markings (src/car_park_markings.py: accessible and parent-and-child symbols, transfer hatching).
SHEETS["car_park_uk_01"] = (8, 2, None, [None] * 6 + ["trashcontainers_01_18"] * 7 + [None] * 3)
SHEETS["car_park_markings_uk_01"] = (8, 8, None, ["street_trafficlines_01_24"] * 63 + [None])
ADD_PROPS["car_park_uk_01"] = {**{k: [("solidtrans", ""), ("CustomName", "Trolley Shelter")] for k in range(6)},
                               **{k: [("solid", ""), ("CustomName", "Bottle Bank")] for k in (6, 7, 8)},
                               **{k: [("solid", ""), ("CustomName", "Clothes Bank")] for k in range(9, 13)}}
SLOT_DROP["car_park_uk_01"] = {k: {"Facing", "GroupName", "CustomName", "BurntTile", "SnowTile"} for k in range(6, 13)}
STREET_SHEETS.add("car_park_uk_01")
GEOMETRY["car_park_uk_01"] = _street_geometry("car_park_uk_01")      # the shelter's and banks' shapes (left out until 2026-11-11)

# The back gardens (Building_types gardens/, PLAN P4a; 2026-11-11), after the car parks (no id before
# them moves): the paving (Tile_creator/src/garden_floors.py: crazy paving, grey and buff riven slabs,
# brushed concrete and its bay joints, red paviors; laid as loose floor tiles by gardens/dress.py).
if SHEETS.get(KIT_SHEETS[0]):
    _add_slots("floors_garden_uk_01", _vd, "garden_floors.py", like_depth=True)
# Then the garden objects (src/garden_objects.py, slot table in its docstring): rotary airers, a Dalek
# compost bin (a composter in game: Knoxmap's knoxbuild/lua/ukgarden.lua, shipped by make_map_mod.py, as MOCompost.lua
# makes one of its own sprites), a water butt (to look at: vanilla's rain barrel is made by a hook that puts
# its own sprite and game entity in), a dustbin and wheelie bins (searched), dwarf conifers, modular prop
# washing lines, rabbit runs, hutches and coal bunkers in two-square pieces (each piece its own sprite, no
# SpriteGridPos: as the trolley shelter). None carried off: picking one up would place vanilla's item.
_HUTCH, _CRATE = "location_farm_accesories_01_8", "carpentry_01_16"
SHEETS["garden_uk_01"] = (8, 6, None, [None, None, "camping_01_19", "carpentry_02_52", "trashcontainers_01_20",
                                       "vegetation_ornamental_01_8", "vegetation_ornamental_01_8", None]
                          + ["trashcontainers_01_0"] * 8 + [None] * 16
                          + [None, _HUTCH] * 4 + [_CRATE, None] * 4)
# (a car's knock: vanilla's dented-bin picture is its own sprite, and without it the bin went at once)
GARDEN_DROP = {"IsMoveAble", "PickUpLevel", "PickUpTool", "PickUpWeight", "PlaceTool", "MoveType", "CustomItem",
               "SnowTile", "DamagedSprite", "SpriteGridPos", "GroupName", "Facing", "CustomName", "Material2",
               "BurntTile", "WheelieBin", "IsTable", "Surface", "IsStackable", "IsPaintable", "PaintingType",
               "HitByCar", "MinimumCarSpeedDmg"}
_GN = {0: "Rotary Washing Line", 1: "Rotary Washing Line", 2: "Compost Bin", 3: "Water Butt", 4: "Dustbin",
       5: "Dwarf Conifer", 6: "Dwarf Conifer", **{k: "Wheelie Bin" for k in range(8, 16)},
       **{k: "Washing Line" for k in (*range(16, 22), *range(24, 30))},
       **{k: "Rabbit Run" for k in (22, 23, 30, 31)}, **{k: "Rabbit Hutch" for k in range(32, 40)},
       **{k: "Coal Bunker" for k in range(40, 48)}}
ADD_PROPS["garden_uk_01"] = {k: [("CustomName", n)]
                             + ([("solidtrans", "")] if k in (0, 1, 5, 6, *range(8, 16), 16, 18, 24, 26) else [])
                             + ([("solidtrans", ""), ("IsLow", "")] if n == "Rabbit Run" else [])
                             + ([("solid", "")] if n in ("Rabbit Hutch", "Coal Bunker") else [])
                             + ([("Material", "PlasticHard")] if k == 2 else [])
                             + ([("BlocksPlacement", "")] if SHEETS["garden_uk_01"][3][k] is None else [])
                             for k, n in _GN.items()}
SLOT_DROP["garden_uk_01"] = {k: GARDEN_DROP | ({"Material"} if k == 2 else set())
                             | ({"IsWaterCollector"} if k == 3 else set())       # (no rain barrel: above)
                             | ({"container", "ContainerCapacity"} if 32 <= k < 40 else set())   # (a dog kennel's loot)
                             | ({"solidtrans"} if k >= 32 else set()) for k in range(48)}    # hutch, bunker: solid
GEOMETRY["garden_uk_01"] = _street_geometry("garden_uk_01")
# Then the shed and greenhouse (src/garden_structures.py): a felt-roofed pent shed and an aluminium greenhouse,
# 2 x 3 squares each in six pieces, running N-S and E-W, the door either side (slot table in its docstring).
# Solid; the greenhouse seen through. Not entered (a closed piece, as the trolley shelter).
_SHED = {*range(0, 12), *range(24, 36)}
SHEETS["garden_uk_02"] = (8, 6, None, [None] * 48)
ADD_PROPS["garden_uk_02"] = {k: [("BlocksPlacement", "")] + ([("solid", ""), ("CustomName", "Garden Shed")] if k in _SHED
                                                             else [("solidtrans", ""), ("CustomName", "Greenhouse")])
                             for k in range(48)}
GEOMETRY["garden_uk_02"] = _street_geometry("garden_uk_02")
# Then the enterable greenhouse's kit (listed_building_maker/makers/greenhouse_kit.py): glazed aluminium walls,
# corner, post and door frames, the same over a brick dwarf wall, a glazed door, the glass roof laid on the
# level above - each slot a vanilla wall, door or flat roof's properties and depth picture. Build's gardens
# (knoxbuild/gardens_uk.py) make each greenhouse a one-room building named "greenhouse".
if SHEETS.get(KIT_SHEETS[0]):
    _add_slots("walls_greenhouse_uk_01", _vd, "greenhouse_kit.py", like_depth=True)

# Natural ground the game knows by its name (2026-11-11): B42's erosion (its regions, ErosionRegions,
# "blends_natural_01" - ErosionWorld matches a square's floor to them by startsWith), digging and
# graves (DiggingUtil, ISEmptyGraves), scooping dirt (the context menu: "blends_natural_01_"), grass
# footsteps and a vehicle's ground all go by that prefix, as B42's world generator places its ground
# cover by "blends_natural_01_*" - so on our grass, earth and fields none of it happened (d_generic_1
# clutter: 0 against vanilla's 188 in a 61 x 61 square). The same sheets again under names with the
# prefix and its underscore (NatureGeneric reads the digits after it, letters as 0, for vanilla's dark,
# medium and light grass: ours come out as none of them, the grass's default season look), last in the
# pack (no id moves), the rules naming these
# (FLOOR_REPLACES, register.py's country rules); the old names stay for maps compiled before.
NATURAL_NAMES = {"blends_natural_uk_01": "blends_natural_01_uk01", "blends_natural_uk_02": "blends_natural_01_uk02",
                 "blends_fields_uk_01": "blends_natural_01_uk03"}
NATURAL_TRIED = {"blends_natural_01uk_01": "blends_natural_01_uk01", "blends_natural_01uk_02": "blends_natural_01_uk02",
                 "blends_natural_01uk_03": "blends_natural_01_uk03"}   # a test's names (2026-11-11), never released
SHEET_PNG: dict[str, str] = {}               # sheet -> the sheet whose picture it is
for _src, _alias in NATURAL_NAMES.items():
    if _src in SHEETS:
        SHEETS[_alias] = SHEETS[_src]
        for _d in (ADD_PROPS, SLOT_DROP):
            if _src in _d:
                _d[_alias] = _d[_src]
        DEPTH.update({f"{_alias}_{k.rsplit('_', 1)[1]}": v for k, v in list(DEPTH.items()) if k.rsplit("_", 1)[0] == _src})
        SHEET_PNG[_alias] = _src
FLOOR_REPLACES = [(NATURAL_NAMES.get(o, o), s, v, b, n) for o, s, v, b, n in FLOOR_REPLACES]

# Garden bedding and border plants and pond plants (src/garden_plants.py, slot table in its docstring;
# 2026-11-12), after everything (no id before them moves). The beds as vanilla's flowerbed
# (vegetation_ornamental_01_16: low, walked through, broken by a zombie or a shovel), lavender, hebe and
# the pokers and lupins as its ornamental bush (_8: a bush, slows a walker, not solid); not carried
# off (GARDEN_DROP: picking one up would place vanilla's flowerbed), vanilla's snow overlay dropped (its
# shape). Vanilla has no water plants: the lily pads and the marginal clump are decoration of their own.
_FB, _OB = "vegetation_ornamental_01_16", "vegetation_ornamental_01_8"
SHEETS["garden_uk_03"] = (8, 3, None, [_FB] * 10 + [_OB, _FB, _OB, _OB, _FB, _FB] + [None] * 8)
_PN = ["French Marigolds", "French Marigolds", "Busy Lizzies", "Busy Lizzies", "Geraniums", "Pansies", "Begonias",
       "Petunias", "Lobelia and Alyssum", "Salvias", "Lavender", "Heather", "Hebe", "Red Hot Pokers and Lupins",
       "Hostas", "Bedding Plants", "Water Lilies", "Water Lilies", "Water Lilies", "Yellow Flag Iris"]
ADD_PROPS["garden_uk_03"] = {k: [("CustomName", n)] + ([("IsLow", "")] if k >= 16 else []) for k, n in enumerate(_PN)}
SLOT_DROP["garden_uk_03"] = {k: GARDEN_DROP for k in range(16)}
GEOMETRY["garden_uk_03"] = _street_geometry("garden_uk_03")       # the shrubs' cylinders, as vanilla's bushes'

# The mown, striped lawn (lawn_floors.py, 2026-11-12), after the garden plants (no id before it moves): light
# and dark stripes one square wide along x and y, two variants each, laid as loose floor tiles as
# floors_garden_uk_01 (Building_types gardens/dress.py) and grown out by the map mod's KnoxMapUKLawn.lua. Named
# blends_natural_01_* from the start (natural ground, above); each slot as vanilla's medium grass
# (blends_natural_01_32) from its slots.json.
if SHEETS.get(KIT_SHEETS[0]):
    _add_slots("blends_natural_01_uk04", _vd, "lawn_floors.py", like_depth=True)

# Front garden railings on a brick dwarf wall (uk_railings.py, 2026-11-16: Church Street, Alton), after the
# lawn (no id before it moves): west, west (no standard), north, north, corner as vanilla's black metal fence
# (fencing_01: see-through, hoppable), the brick pier as its post, the railing gate as its fence gate
# (fixtures_doors_fences_01_0-3: closed W, N, open W, N). Not vanilla's burnt or snow-covered sprites (theirs
# are a bare iron fence's shape).
_BM = [f"fencing_01_{i}" for i in (2, 2, 1, 1, 3, 0)]
SHEETS["walls_garden_uk_02"] = (8, 2, None, _BM + [None] * 2 + [f"fixtures_doors_fences_01_{i}" for i in range(4)]
                                + [None] * 4)
SLOT_DROP["walls_garden_uk_02"] = {k: {"BurntTile", "SnowTile"} for k in range(6)}
_RT, _RH, _PH = 2190, 12000, 12000           # uk_railings.py: the wall one brick thick, finials 1.2 m, pier 1.2 m
_RP0, _RP1 = -5000 + 1095 - 1700, -5000 + 1095 + 1700   # the pier, 0.34 m square, centred on the wall's line
GEOMETRY["walls_garden_uk_02"] = {
    **{i: [(x0, y0, z0, x1, _RH, z1) for x0, y0, z0, x1, z1 in _BOX[kind]]
       for i, kind in enumerate(("west", "west", "north", "north", "corner"))},
    5: [(_RP0, 0, _RP0, _RP1, _PH, _RP1)]}

# Car ramps a vehicle drives up (src/car_ramps.py, 2026-11-17: multi-storey car parks, bridges, overpasses),
# after everything (no id before them moves): vanilla's ramps_01 slot for slot (20 segments a storey, rising
# N, S, W, E; PhysicsMesh ramp20segment<k><d>, SlopedSurface*, solidfloor), in tarmac (0-95) and grooved
# concrete (96-191). Only the pictures and depth are ours.
SHEETS["car_ramps_uk_01"] = (8, 24, "ramps_01", [i % 96 if i % 24 < 20 else None for i in range(192)])

# Their parapets, deck edges and pillars (src/bridge_parts.py, 2026-11-17; slot table in its docstring), after
# the ramps: a parapet is vanilla's low brick wall (WallW/N + HoppableW/N: a wall to cars in Bullet, climbable),
# W-edge pieces as its west wall, N-edge as its north, NW its corner, SE its corner post; a deck's edge is a
# picture only; a pillar is solid.
_LW = "walls_exterior_house_low_01_"


def _bridge_donor(i):
    if i < 4:
        return _LW + str(12 + i)
    if 24 <= i < 120 and (i - 24) % 24 < 20:
        return _LW + ("12" if (i - 24) // 24 < 2 else "13")          # rising N, S: W edge; W, E: N edge
    if 120 <= i < 152 and (i - 120) % 8 < 7:
        return _LW + ("12" if (i - 120) // 8 < 2 else "13")
    return None


SHEETS["bridge_parts_uk_01"] = (8, 19, None, [_bridge_donor(i) for i in range(152)])
ADD_PROPS["bridge_parts_uk_01"] = {8: [("solid", "")], 9: [("solid", "")]}
GEOMETRY["bridge_parts_uk_01"] = _street_geometry("bridge_parts_uk_01")

# Cracks and potholes on worn tarmac (src/road_cracks.py, 2026-11-17), after the bridge parts: floor decals as
# the road markings (vanilla's own, d_streetcracks_1, are erosion's: the cell loader refuses them in lots).
SHEETS["road_cracks_uk_01"] = (8, 2, None, ["street_trafficlines_01_24"] * 16)

# The packs: id -> (name, tiledef, description, its sheets in tileset-id order). A sheet's
# tileset id is its place in its own pack's list.
PACKS = {
    PACK: (NAME, TILEDEF, "English street surfaces, garden walls, front doors, foliage and 1990s street furniture "
                          "and signs for KnoxMap UK maps (Odiham). Own photos, CC BY 4.0.",
           [s for s in SHEETS if s not in WESTMINSTER_SHEETS]),
    "KnoxMapUK_Westminster": ("KnoxMap UK Westminster Tiles", 7345,
                              "The Palace of Westminster and Westminster Bridge for the KnoxMap UK Westminster map: "
                              "Gothic Revival walls, windows, roofs, towers and the palace's interiors.",
                              WESTMINSTER_SHEETS),
}
SHEET_PACK = {s: p for p, (_n, _t, _d, sheets) in PACKS.items() for s in sheets}


def read_tdef(path: str) -> dict[str, list[list[tuple[str, str]]]]:
    """Every tileset's per-tile properties in a .tiles file."""
    b, o = open(path, "rb").read(), 4
    def i32():
        nonlocal o
        o += 4
        return struct.unpack_from("<i", b, o - 4)[0]
    def s():
        nonlocal o
        e = b.index(b"\n", o)
        v, o = b[o:e].decode("latin-1"), e + 1
        return v
    i32()
    out = {}
    for _ in range(i32()):
        name, _img, _c, _r, _id, n = s(), s(), i32(), i32(), i32(), i32()
        out[name] = [[(s(), s()) for _ in range(i32())] for _ in range(n)]
    return out


def write_tdef(path: str, tilesets: list[tuple[str, int, int, int, list]]) -> None:
    out = io.BytesIO()
    put = lambda v: out.write(struct.pack("<i", v))
    say = lambda t: out.write(t.encode("latin-1") + b"\n")
    out.write(b"tdef")
    put(1)
    put(len(tilesets))
    txt = ["version = 1"]
    for name, cols, rows, tid, props in tilesets:
        say(name); say(name + ".png"); put(cols); put(rows); put(tid); put(len(props))
        txt += ["tileset", "{", f"    file = {name}", f"    size = {cols},{rows}", f"    id = {tid}"]
        for i, p in enumerate(props):
            put(len(p))
            for k, v in p:
                say(k); say(v)
            txt += [f"    // {name}_{i}", "    tile", "    {", f"        xy = {i % cols},{i // cols}"]
            txt += [f"        {k} = {v}" for k, v in p] + ["    }"]
        txt.append("}")
    open(path, "wb").write(out.getvalue())
    open(path + ".txt", "w", encoding="utf-8", newline="\n").write("\n".join(txt) + "\n")


def write_pack(path: str, sheets: dict[str, str], pack: str = PACK) -> int:
    """One page per sheet; returns the number of sprites."""
    out = io.BytesIO()
    put = lambda v: out.write(struct.pack("<i", v))
    def string(t):
        put(len(t)); out.write(t.encode("latin-1"))
    out.write(b"PZPK")
    put(1)
    put(len(sheets))
    sprites = 0
    for k, (name, png) in enumerate(sheets.items()):
        im = Image.open(png).convert("RGBA")
        a = np.asarray(im)
        tw, th = FRAME.get(name, (128, 256))      # a tree sheet's frame is bigger (FRAME)
        cols = im.width // tw
        entries = []
        for r in range(im.height // th):
            for c in range(cols):
                alpha = a[r * th:(r + 1) * th, c * tw:(c + 1) * tw, 3]
                ys, xs = np.nonzero(alpha)
                if len(xs) == 0:
                    # a blank slot: kept as a 1 x 1 clear sprite (dropped below if nothing drawn
                    # follows it). Maps use blank slots (a dormer's empty piece, an unseen rail);
                    # with no sprite the game draws its "?" (seen in game 2026-11-18)
                    entries.append((f"{name}_{r * cols + c}", c * tw, r * th, 1, 1, 0, 0, tw, th, True))
                    continue
                x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                entries.append((f"{name}_{r * cols + c}", c * tw + x0, r * th + y0,
                                x1 - x0, y1 - y0, x0, y0, tw, th))
        while entries and len(entries[-1]) == 10:  # the sheet's unused end
            entries.pop()
        entries = [e[:9] for e in entries]
        string(f"{pack}{k}")
        put(len(entries))
        put(1)                                   # mask, as Erika's
        for e in entries:
            string(e[0])
            out.write(struct.pack("<8i", *map(int, e[1:])))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        put(len(buf.getvalue()))
        out.write(buf.getvalue())
        sprites += len(entries)
    open(path, "wb").write(out.getvalue())
    return sprites


def write_geometry(media: str, sheets) -> None:
    """tileGeometry.txt and tileDepthTextureAssignments.txt, in Erika's layout (these sheets')."""
    t = "\t"
    g = ["tileGeometry", "{", t + "VERSION = 2,", ""]
    for sheet, tiles in GEOMETRY.items():
        if sheet not in sheets:
            continue
        cols = SHEETS[sheet][0]
        g += [t + "tileset", t + "{", 2 * t + f"name = {sheet},", ""]
        for i, boxes in tiles.items():
            g += [2 * t + f"/* {sheet}_{i} */", 2 * t + "tile", 2 * t + "{", 3 * t + f"xy = {i % cols}x{i // cols},", ""]
            for shape in boxes:
                if shape[0] == "cylinder":             # (x, bottom, z, radius, height): vanilla's, stood up
                    _, x, y0, z, r, h = shape
                    g += [3 * t + "cylinder", 3 * t + "{", 4 * t + f"translate = {x}x{y0 + h // 2}x{z},",
                          4 * t + "rotate = 2700000x0x0,", 4 * t + f"radius1 = {r},", 4 * t + f"radius2 = {r},",
                          4 * t + f"height = {h},", 3 * t + "}"]
                    continue
                x0, y0, z0, x1, y1, z1 = shape
                g += [3 * t + "box", 3 * t + "{", 4 * t + "translate = 0x0x0,", 4 * t + "rotate = 0x0x0,",
                      4 * t + f"min = {x0}x{y0}x{z0},", 4 * t + f"max = {x1}x{y1}x{z1},", 3 * t + "}"]
            g += [2 * t + "}", ""]
        g += [t + "}"]
    g += ["}"]
    d = ["tileDepthTextureAssignments", "{", t + "VERSION = 1,"] + [t + f"{k} = {v}," for k, v in DEPTH.items()
                                                                 if k.rsplit("_", 1)[0] in sheets] + ["}"]
    for name, lines in (("tileGeometry.txt", g), ("tileDepthTextureAssignments.txt", d)):
        open(os.path.join(media, name), "w", encoding="utf-8", newline="\r\n").write("\n".join(lines) + "\n")


MAX_SHEET_TILES, MAX_SHEET_PX = 512, 16384     # see build(): past either, the game drops the pack's rest


def build(pack: str = PACK) -> str:
    title, tiledef, desc, sheets = PACKS[pack]
    vanilla = read_tdef(vanilla_tdef())
    # B42's own newer tilesets (ramps_01, the car ramps' donor: src/car_ramps.py) are in a file of
    # their own beside it; only a tileset newtiledefinitions lacks is taken from there.
    extra = os.path.join(os.path.dirname(vanilla_tdef()), "tiledefinitions_b42chunkcaching.tiles")
    if os.path.exists(extra):
        for _name, _tiles in read_tdef(extra).items():
            vanilla.setdefault(_name, _tiles)
    root = os.path.join(BUILD, "mod", pack)
    shutil.rmtree(root, ignore_errors=True)
    media = os.path.join(root, "common", "media")
    os.makedirs(os.path.join(media, "texturepacks"))
    os.makedirs(os.path.join(root, "42"))
    tilesets, pngs = [], {}
    for tid, name in enumerate(sheets, 1):
        cols, rows, like, slots = SHEETS[name]
        # (2026-11-17, found in game) the game silently stops loading the whole pack at a sheet past
        # its limits (an 8 x 72 sheet, 576 tiles, 18432 px: every sheet after it was missing in game,
        # with no error in the log). The tallest that loads is 43 rows; split anything bigger.
        if cols * rows > MAX_SHEET_TILES or rows * 256 > MAX_SHEET_PX:
            raise SystemExit(f"{name}: {cols} x {rows} is past the game's sheet limits "
                             f"({MAX_SHEET_TILES} tiles, {MAX_SHEET_PX} px): split it")
        props, ours = [], {}
        for k, i in enumerate(slots):
            if i is None:                         # no vanilla tile: only what we give it
                props.append(sorted(ADD_PROPS.get(name, {}).get(k, [])))
                continue
            sheet, idx = (like, i) if isinstance(i, int) else (i.rsplit("_", 1)[0], int(i.rsplit("_", 1)[1]))
            ours.setdefault(f"{sheet}_{idx}", f"{name}_{k}")
            drop = (DROP_PROPS | INVISIBLE_DROP if name == "boundaries_diag_uk_01" else
                    DROP_PROPS | STREET_DROP if name in STREET_SHEETS else DROP_PROPS)
            drop = drop | SLOT_DROP.get(name, {}).get(k, set())
            props.append(sorted([(p, v) for p, v in vanilla[sheet][idx] if p not in drop or isinstance(i, int)]
                                + ADD_PROPS.get(name, {}).get(k, [])))
        # A property naming a vanilla tile this sheet stands in for names ours
        # (a corner's CornerNorthWall / CornerWestWall).
        props = [[(p, ours.get(v, v)) for p, v in pr] for pr in props]
        tilesets.append((name, cols, rows, tid, props))
        pngs[name] = sheet_file(SHEET_PNG.get(name, name) + ".png")
    write_tdef(os.path.join(media, pack + ".tiles"), tilesets)
    write_geometry(media, sheets)
    # Build 42 draws a sprite with the depth picture of its sheet (Erika's
    # layout: loose PNGs); a sheet without one is guessed and cut in game.
    os.makedirs(os.path.join(media, "depthmaps"))
    for name in sheets:
        src = sheet_file(f"DEPTH_{SHEET_PNG.get(name, name)}.png")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(media, "depthmaps", f"DEPTH_{name}.png"))
    n = write_pack(os.path.join(media, "texturepacks", pack + ".pack"), pngs, pack)
    info = (f"name={title}\nid={pack}\n"
            f"description={desc}\n"
            f"versionMin=42.0.0\npack={pack}\ntiledef={pack} {tiledef}\n")
    for where in ("", "common", "42"):
        open(os.path.join(root, where, "mod.info"), "w", encoding="utf-8", newline="\n").write(info)
    print(f"wrote {root}: {len(tilesets)} sheets, {n} sprites")
    return root


def install(root: str) -> None:
    cfg = json.load(open(os.path.join(KNOXMAP, "knoxmap_config.json"), encoding="utf-8"))
    dest = os.path.join(cfg["zomboid_dir"], "mods", os.path.basename(root))
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(root, dest)
    print("installed", dest)


if __name__ == "__main__":
    for p in PACKS:
        r = build(p)
        if "--install" in sys.argv:
            install(r)
