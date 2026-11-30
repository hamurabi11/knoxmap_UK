"""Standard houses for the showcase: one house of each style on one footprint, built by Build.

    (used by build_showcase.py; on its own, to build and look at the mini map:)
    cd Mapping/Knoxmap
    .venv/Scripts/python.exe ../../asset_creator/showcase_map/standard_houses.py

The copied exhibits show real houses, each on its own plot; these show the styles like for like.
Every style gets the same houses, facing south (the camera), on the same plot:
  rect     a detached house 9 x 7, gabled (ridge west-east), the style's bay where it has one;
  square   a detached house 7 x 7, hipped where the style's roof has the game's 30-degree pieces
           (a steep roof stays gabled), no bay: so bay / no bay is shown too;
  terrace  for styles that stand in terraces, three houses 5 x 7 wall to wall (the row's window
           rhythm); a painted family (palette colour_sets) gets one row whose colours
           export_regional's house_colours gives, house by house;
  semi     for the styles that commonly stand as semis (SEMIS), a pair of houses 8 x 7 wall to
           wall: Build finds the row of two (build._row_sizes) and mirrors the pair about the party
           wall (tbx: doors paired in the middle and bays at the outer ends to 1914, doors at the
           outer ends and bays in the middle after);
  dormer   for the styles that have rooms in the roof (DORMERS), a deeper house 10 x 11 (an attic
           needs a range 11 across its ridge: roof_plan.ATTIC_HOUSE_MIN_ACROSS) whose roof plan has
           the attic and dormers roof_plan.add_house_attic gives a house whose EPCs say "roof
           rooms" (its ridge a storey over its eaves), so Build lays real dormers over the windows;
  cons     for some styles whose palette has a `conservatory` (CONSERVATORIES), the 9 x 7 house
           turned to face north, so its back garden faces the camera, with the conservatory
           knoxbuild's gardens_uk.conservatories lays on its back (called here after Build: the
           mini map skips gardens_uk, so the plots it needs are written for it).
Bungalow styles are one storey (a chalet bungalow's attic over it), every other house two.

They go through the real pipeline, nothing laid by hand:
1. A mini map (build/standard_map/StdHouses): the houses as OSM buildings, rendered by Knoxify's
   own renderer (generator.renderer), so Build gets a map like any other.
2. regional.json as export_regional writes it: each building's style and storeys, then
   export_regional's own house_parts (upper wall, door, porch, plinth and trims, hip, wide windows,
   bay from the setback, garage), house_colours (a painted row) and house_rooms (the room solver's
   look and form) on a made-up area folder (buildings.geojson setback and form, buildings.csv
   rows, types.csv looks); a roof plan per house as roof_plan.py gives one ([x, y, w, h, WE, storeys]
   in map tiles, no attic or dormers); listed-maker styles (uk_<wall>__<roof>__<window>) added to
   the palette by listed_building_maker/design.style_spec, as apply.py adds them, with its door by
   era.
3. Build (`python -m knoxbuild`, whichever knoxbuild is first on the path: PYTHONPATH picks a
   scratch copy) on the mini map: its .tbx files.
4. The .tbx files composed into squares as the lot compiler's source does (tools/map_source.py:
   buildtiles.compose_lots, buildheader.building_rooms), each house cut out with its plot: lawn,
   a path from its front door (and garage door) to the plot's south edge. build_showcase lays them
   out as exhibits like the copied ones.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
PZ = os.path.normpath(os.path.join(HERE, "..", ".."))
KNOX = os.path.join(PZ, "Mapping", "Knoxmap")
BT = os.path.join(PZ, "Mapping", "Building_types")
PALETTE = os.path.join(BT, "palettes", "english.json")
LISTED = os.path.join(PZ, "asset_creator", "listed_building_maker")
MAP_DIR = os.path.join(HERE, "build", "standard_map", "StdHouses")
NAME = "StdHouses"

# The plot round each house: squares beside it (each side), in front (south) and behind.
SIDE, FRONT, BACK = 3, 5, 3
PITCH = 30                      # squares between plots on the mini map (no two plots touch)
COLS = 12
ORIGIN_M = (30, 30)             # the first plot's corner, map tiles
SOUTH, WEST = 51.0, -3.0        # the mini map's corner: on UTM 30's meridian, so north is up
SETBACK_BAY = 3.0               # metres back from the road: export_regional gives the style's bay

# Sizes (w, h) per kind; a terrace is TERRACE houses of TERRACE_W.
RECT, SQUARE = (9, 7), (7, 7)
TERRACE, TERRACE_W = 3, 5
DORMER_HOUSE = (10, 11)         # 11 deep: the attic's range; 10 along: two dormers (regional_uk.dormer_spots)
SEMI_W = 8                      # a semi's house: door, window, a bay pair at the end, a square at each end
# Garages and lock-ups: a single flat-roofed garage, a row of six lock-ups (building=garages) and an
# L-shaped garage court, each on a tarmac court (a car park polygon: Build finds its access walls by
# it), through export_regional.lockup_entry and Build's regional_uk.lockup_layout. Shown only for the
# lock-up styles; the houses' kinds not for them.
GARAGE_KINDS = ("garage", "lockups", "court")
GARAGE_SIZES = {"garage": (3, 6), "lockups": (18, 6), "court": (18, 18)}
GARAGE_TAGS = {"garage": "garage", "lockups": "garages", "court": "garages"}
COURT_ARM = 6                   # the court's arms: 6 deep (an L: the top row and the west row)
# the lock-up styles and the wall each stands for (export_regional.LOCKUP_WALLS)
GARAGE_STYLES = {"uk_lockup_red": "red", "uk_lockup_buff": "buff", "uk_lockup_concrete": "concrete"}
# Blocks of flats, in the "Flats" era only (a converted house's style is a house style too), each
# building=apartments with shops.py's knox_dwelling "flats" and its homes (knox_homes), so Build builds
# flats (rooms_uk's flats_block) and export_regional.flats_parts gives the style's balconies, Juliet
# guards and entry panel. The kinds, first in the Flats section:
#   period    a purpose-built period block 15 x 8 (two or so an era), so a hipped style can hip (the
#             game hips a range at most 7 across and of an odd length: regional_uk._gable); storeys
#             from the photos, kept to the room solver's four
#   block     a block 16 x 10;  block4  a four-storey one 14 x 11;  conv  a period house 9 x 9 cut
#             into flats
#   deck      the council deck-access block
#   tower     the council point tower (below);  slab  the council slab block (below)
#   deck_flight ... model_stair   the outside stair designs, one a block (S3_KINDS, below)
#   tower_recess, period_recess   the tower and the system-built low-rise with recessed balconies
#             (RB_KINDS, below)
FLATS_ERA = "Flats"
FLAT_KINDS = ("period", "block", "block4", "conv", "deck", "tower",
              "deck_flight", "deck_tower", "deck_out", "gallery_tower", "gallery2", "model_stair",
              "slab", "tower_recess", "period_recess")
KINDS = ("rect", "square", "terrace", "semi", "dormer", "cons") + GARAGE_KINDS + FLAT_KINDS
TOWER_SIZE = (14, 12)
SLAB_SIZE = (34, 12)
FLAT_SIZES = {"block": (16, 10), "block4": (14, 11), "conv": (9, 9), "deck": (20, 9), "period": (15, 8),
              "tower": TOWER_SIZE, "deck_flight": (20, 9), "deck_tower": (18, 9), "deck_out": (16, 9),
              "gallery_tower": (15, 8), "gallery2": (15, 7), "model_stair": (15, 8), "slab": SLAB_SIZE,
              "tower_recess": TOWER_SIZE, "period_recess": (15, 8)}
# style -> {kind: (storeys, homes)}
FLATS = {"uk_flats_pw": {"block": (3, 6), "block4": (4, 8), "deck": (3, 9),
                         "deck_flight": (3, 9), "deck_tower": (3, 9), "deck_out": (3, 6)},
         "uk_flats_80s": {"block": (3, 6)},
         "uk_flats_80s_red": {"block": (2, 4), "block4": (4, 8)}, "uk_flats_edwardian": {"block": (3, 6)},
         "uk_victorian_terrace": {"conv": (3, 3)}, "uk_edwardian": {"conv": (2, 2)},
         "uk_flats_vic_mansion": {"period": (4, 8)}, "uk_flats_vic_model": {"period": (4, 8), "model_stair": (4, 8)},
         "uk_flats_edw_cottage": {"period": (2, 4)},
         "uk_flats_iw_council": {"period": (3, 6), "gallery_tower": (3, 6), "gallery2": (2, 4)},
         "uk_flats_iw_moderne": {"period": (3, 6)}, "uk_flats_50s": {"period": (3, 6)},
         "uk_flats_60s_system": {"period": (4, 8), "period_recess": (4, 8)},
         "uk_flats_70s_vernacular": {"period": (3, 6)},
         "uk_council_tower": {"tower": (11, 44), "tower_recess": (11, 44)},
         "uk_council_slab": {"slab": (17, 136)},              # 17 storeys, 8 flats a floor
         "uk_council_slab_buff": {"slab": (11, 88)}}          # 11 storeys
# The option each block shows (export_regional.flats_parts draws one by the block's hash, and may draw
# none): the council block to the photos (solid balconies, flat roof, buff brick, balcony doors, a
# glazed communal door), a brick-fronted four-storey one and a deck-access one; the period blocks
# their details (the mansion's canted bay towers and turret, the model dwellings' and the inter-war
# walk-up's galleries, the moderne's curved corner, the system-built's Hampshire balconies); every
# stair design on a block of its own (the style's stairs3 switch comes from the palette; the older
# deck exhibits draw theirs by the block's hash): the council deck block's straight flight, its open
# stair tower and its flight out onto the green, the inter-war walk-up's brick stair tower, a
# two-storey inter-war gallery block (one flight out onto the green) and the model dwellings' central
# iron stair, each asking for its own deck_levels, whatever the palette's (3, and gallery2 2); and the
# recessed balconies (RB_KINDS) in each block's own material.
FLAT_SHOW = {("uk_flats_pw", "block"): {"solid": "pw_panel"}, ("uk_flats_80s", "block"): {"juliet": "black"},
             ("uk_flats_80s_red", "block"): {"juliet": "black"}, ("uk_flats_80s_red", "block4"): {"balcony": "e80_white"},
             ("uk_flats_edwardian", "block"): {"balcony": "period_iron"},
             ("uk_flats_pw", "block4"): {"solid": "pw_brick"}, ("uk_flats_pw", "deck"): {"deck": "pw_deck"},
             ("uk_flats_vic_mansion", "period"): {"balcony": "period_iron", "bay_tower": "canted", "turret": True},
             ("uk_flats_iw_council", "period"): {"deck": "iw_gallery"},
             ("uk_flats_iw_moderne", "period"): {"balcony": "moderne", "corner": "drum"},
             ("uk_flats_50s", "period"): {"balcony": "festival"},
             ("uk_flats_60s_system", "period"): {"balcony": "festival"},
             ("uk_flats_70s_vernacular", "period"): {"juliet": "black"},
             ("uk_flats_vic_model", "period"): {"deck": "vic_gallery"},
             ("uk_council_tower", "tower"): {"solid": "pw_panel"},
             **{(s, k): {"deck": deck, "stairs": design, "stairs_ok": [design], "deck_levels": 2 if k == "gallery2" else 3}
                for s, k, deck, design in (
                 ("uk_flats_pw", "deck_flight", "pw_deck", "front_flight"),
                 ("uk_flats_pw", "deck_tower", "pw_deck", "tower_open"),
                 ("uk_flats_pw", "deck_out", "pw_deck", "out_flight"),
                 ("uk_flats_iw_council", "gallery_tower", "iw_gallery", "tower_brick"),
                 ("uk_flats_iw_council", "gallery2", "iw_gallery", "out_flight"),
                 ("uk_flats_vic_model", "model_stair", "vic_gallery", "central_iron"))},
             ("uk_council_tower", "tower_recess"): {"recess": True, "recess_front": "panel"},
             ("uk_flats_60s_system", "period_recess"): {"recess": True, "recess_front": "spandrel"}}
# the Flats section in period order (build_deck.py's slides too; ERAS lists it so), any other style after these
FLAT_PERIOD = {"uk_flats_vic_mansion": 1, "uk_flats_vic_model": 2, "uk_flats_edwardian": 3, "uk_flats_edw_cottage": 4,
               "uk_flats_iw_council": 5, "uk_flats_iw_moderne": 6, "uk_flats_50s": 7, "uk_flats_pw": 8,
               "uk_flats_60s_system": 9, "uk_flats_70s_vernacular": 10}
# (SR10 2026-11-17) Styles shown as a semi-detached pair: the Victorian and Edwardian houses, the
# inter-war private and council ones, the post-war, 1970s and 1980s estate houses (a lookup: the
# palette's subtype lists name only some of them, under edw_semi, iw_semi, unknown_semi)
SEMIS = {"uk_victorian_terrace", "uk_victorian_poly",
         "uk_edwardian", "uk_edwardian_tudor", "uk_edwardian_tilehung", "uk_edwardian_tilehung_brick",
         "uk_edwardian_roughcast",
         "uk_interwar_30s", "uk_interwar_tudor", "uk_interwar_rustic", "uk_interwar_dash",
         "uk_council_iw", "uk_council_iw_rough", "uk_council_pw",
         "uk_postwar_50s", "uk_postwar_render",
         "uk_estate_70s", "uk_estate_70s_panel", "uk_estate_70s_tilehung",
         "uk_estate_80s", "uk_estate_80s_timber", "uk_estate_80s_georgian", "uk_estate_80s_render",
         # Airey houses were nearly all semis; semi-detached bungalows; 1970s council semis
         "uk_postwar_airey", "uk_bungalow_iw", "uk_bungalow_pw", "uk_bungalow_70s", "uk_council_70s"}

# Styles shown with rooms in the roof: their dormer kind (regional_uk.DORMER_KINDS), as
# roof_plan.house_roof_rooms gives it: DORMER_BY_ERA (inter-war box, post-war and 1970s box_dark),
# or the listing's word ("gabled dormers") for the Victorian and Edwardian gabled ones.
DORMERS = {"uk_georgian_town": "hipped", "uk_georgian_stucco": "gabled",
           "uk_victorian_terrace": "gabled", "uk_edwardian": "gabled",
           "uk_interwar_30s": "box", "uk_postwar_50s": "box_dark", "uk_bungalow_70s": "box_dark",
           # (SR7 2026-11-17) the 1980s neo-vernacular houses (the user's "dormer issue"): small
           # hipped dormers, roof_plan.DORMER_BY_ERA's for 1983-1995
           "uk_estate_80s": "hipped", "uk_estate_80s_timber": "hipped"}
# Styles shown with a conservatory (the palette's `conservatory` kinds: upvc, victorian).
CONSERVATORIES = {"uk_victorian_terrace": "victorian", "uk_edwardian": "victorian",
                  "uk_interwar_30s": "upvc", "uk_postwar_50s": "upvc", "uk_estate_70s": "upvc",
                  "uk_estate_80s": "upvc"}

# The styles, era by era: (style, label, look, terraced). `look` is the sub-type (1993) the room
# solver gets (area/subtypes.py; palette subtype_styles). Listed-maker styles (with "__") have
# no palette entry of their own: design.style_spec makes it. A painted family (colour_sets) is
# shown member by member, its row once (terraced on its first member).
ERAS = [
    ("Vernacular, before 1714", [
        ("uk_vernacular_timber", "timber frame, white", "vern_timber", False),
        ("uk_vern_brick", "brick cottage", "vern_brick", False),
        ("uk_vern_flint", "flint cottage", "vern_flint", False),
        ("uk_vern_thatch", "painted brick cottage, thatch", "vern_thatched", False),
        ("uk_timber_white__thatch__casement_leaded", "listed: timber frame, thatch", "vern_thatched", False),
        ("uk_timber_brick__tile__casement_leaded", "listed: timber frame, brick nogging", "vern_timber", False),
        ("uk_timber_white__tile__casement_leaded", "listed: timber frame, plain tile", "vern_timber", False),
        ("uk_brick_painted__thatch__casement_leaded", "listed: painted brick, thatch", "vern_thatched", False),
        ("uk_flint__tile__", "listed: flint, brick dressings", "vern_flint", False),
        ("uk_stone__tile__mullion", "listed: stone, mullions", "vern_brick", False),
        ("uk_brick_flemish__tile__mullion", "listed: brick, mullions", "vern_brick", False),
        ("uk_weatherboard_white__tile__casement_leaded", "listed: white weatherboard", "vern_brick", False),
        ("uk_tile_hung__tile__casement", "listed: tile hung", "vern_brick", False),
        ("uk_render_white__tile__casement_leaded", "listed: lime render", "vern_brick", False),
    ]),
    ("Georgian and Regency, 1714-1837", [
        ("uk_georgian_town", "town house, Flemish brick", "georgian_townhouse", True),
        ("uk_georgian_grey", "grey and red chequer brick", "georgian_townhouse", True),
        ("uk_georgian_stucco", "stucco, slate", "georgian_house", True),
        ("uk_georgian_painted_white_bright", "painted, white", "georgian_townhouse", True),
        ("uk_georgian_painted_pink", "painted, pink", "georgian_townhouse", False),
        ("uk_georgian_painted_white_cool", "painted, cool white", "georgian_townhouse", False),
        ("uk_georgian_painted_ochre", "painted, ochre", "georgian_townhouse", False),
        ("uk_georgian_painted_magnolia", "painted, magnolia", "georgian_townhouse", False),
        ("uk_brick_flemish__tile__sash_georgian", "listed: Flemish brick, plain tile", "georgian_house", False),
        ("uk_brick_flemish__slate__sash_georgian", "listed: Flemish brick, slate", "georgian_house", False),
        ("uk_render_white__slate__sash_georgian", "listed: white render, slate", "georgian_house", False),
        ("uk_brick_painted__tile__sash_georgian", "listed: painted brick", "georgian_house", False),
        ("uk_weatherboard_black__tile__sash_georgian", "listed: black weatherboard", "georgian_house", False),
        ("uk_brick_flemish__slate__sash_arched", "listed: round-headed sashes", "georgian_house", False),
        ("uk_town_cottage_white_bright", "town cottage, white", "town_cottage", True),
        ("uk_town_cottage_pink", "town cottage, pink", "town_cottage", False),
        ("uk_town_cottage_white_cool", "town cottage, cool white", "town_cottage", False),
        ("uk_town_cottage_ochre", "town cottage, ochre", "town_cottage", False),
        ("uk_town_cottage_white_bright_tilehung", "town cottage, white, tile-hung", "town_cottage", False),
        ("uk_town_cottage_magnolia", "town cottage, magnolia", "town_cottage", False),
    ]),
    ("Victorian, 1837-1901", [
        ("uk_victorian_terrace", "terrace, slate", "vic_terrace", True),
        ("uk_victorian_poly", "polychrome brick", "vic_terrace", True),
        ("uk_victorian_flint", "flint with brick", "vic_cottage", True),
    ]),
    ("Edwardian, 1901-1914", [
        ("uk_edwardian", "bay-and-gable", "edw_terrace", True),
        ("uk_edwardian_tudor", "mock-Tudor gables", "edw_semi", False),
        ("uk_edwardian_tilehung", "tile-hung upper floor", "edw_terrace", True),
        ("uk_edwardian_tilehung_brick", "tile-hung upper floor, Bedford Park brick", "edw_semi", False),
        ("uk_edwardian_roughcast", "roughcast, Arts and Crafts", "edw_semi", False),
    ]),
    ("Inter-war, 1919-1939", [
        ("uk_interwar_30s", "1930s private", "iw_detached", False),
        ("uk_interwar_tudor", "1930s, mock-Tudor", "iw_semi", False),
        ("uk_interwar_rustic", "rustic brick, tile-hung", "iw_semi", False),
        ("uk_interwar_dash", "pebbledash", "iw_semi", False),
        ("uk_council_iw", "council, brick", "iw_council", True),
        ("uk_council_iw_rough", "council, roughcast", "iw_council", True),
        ("uk_bungalow_iw", "1930s bungalow", "iw_bungalow", False),
    ]),
    ("Post-war, 1945-1966", [
        ("uk_postwar_50s", "1950s-60s private", "pw_private", False),
        ("uk_postwar_render", "1950s, rendered upper floor", "pw_private", False),
        ("uk_postwar_airey", "Airey prefab concrete", "pw_system", True),
        ("uk_council_pw", "council", "pw_council", True),
        ("uk_bungalow_pw", "1950s-60s bungalow", "pw_bungalow", False),
    ]),
    ("1960s-70s estates", [
        ("uk_estate_70s", "estate house", "e70_house", False),
        ("uk_estate_70s_panel", "estate house, panels", "e70_house", False),
        ("uk_estate_70s_tilehung", "estate house, tile-hung", "e70_terrace", True),
        ("uk_council_70s", "council", "e70_council", True),
        ("uk_terrace_70s", "terrace, stained boards", "e70_terrace", True),
        ("uk_bungalow_70s", "chalet bungalow", "e70_bungalow", False),
    ]),
    ("Garages and lock-ups", [
        ("uk_lockup_red", "red brick, felt flat roof", "outbuilding", False),
        ("uk_lockup_buff", "buff brick (1960s-80s estates), felt flat roof", "outbuilding", False),
        ("uk_lockup_concrete", "precast concrete panels (council estates), fibre-cement roof", "outbuilding", False),
    ]),
    ("1980s-90s estates", [
        ("uk_estate_80s", "neo-vernacular, uPVC", "e80_house", False),
        ("uk_estate_80s_timber", "neo-vernacular, stained timber", "e80_house", False),
        ("uk_estate_80s_georgian", "neo-Georgian", "e80_house", False),
        ("uk_estate_80s_render", "render and pantiles", "e80_terrace", True),
        ("uk_terrace_80s", "starter terrace", "e80_terrace", True),
        ("uk_terrace_80s_upvc", "starter terrace, uPVC", "e80_terrace", True),
        ("uk_social_80s", "housing association", "e80_social", True),
    ]),
    (FLATS_ERA, [
        # purpose-built blocks by period (FLAT_PERIOD's order), then the rest
        ("uk_flats_vic_mansion", "Victorian mansion block, red brick and white dressings, 1880s-90s", "flats_period", False),
        ("uk_flats_vic_model", "Victorian model dwellings, stock brick, 1860s-90s", "flats_period", False),
        ("uk_flats_edwardian", "purpose-built Edwardian block (Alton: pre-1930, Flat EPCs, 6+ homes)", "flats_period", False),
        ("uk_flats_edw_cottage", "Edwardian cottage flats, brick and roughcast, 1900s-10s", "flats_period", False),
        ("uk_flats_iw_council", "Inter-war council walk-up, neo-Georgian, 1920s-30s", "flats_period", False),
        ("uk_flats_iw_moderne", "1930s moderne flats, white render, flat roof", "flats_period", False),
        ("uk_flats_50s", "1950s Festival low-rise council flats", "flats_postwar", False),
        ("uk_flats_pw", "1950s-60s council block", "flats_postwar", False),
        ("uk_flats_60s_system", "1960s-70s system-built flats, precast concrete", "flats_postwar", False),
        ("uk_flats_70s_vernacular", "Late-1970s neo-vernacular council flats", "flats_postwar", False),
        ("uk_flats_80s", "1980s block, buff brick", "flats_modern", False),
        ("uk_flats_80s_red", "1980s block, red brick", "flats_modern", False),
        ("uk_victorian_terrace", "Victorian house converted to flats", "flats_conversion", False),
        ("uk_edwardian", "Edwardian house converted to flats", "flats_conversion", False),
        ("uk_council_tower", "1960s-70s council tower block", "flats_postwar", False),
        ("uk_council_slab", "1960s council slab block, cream precast bands, recessed balconies", "flats_postwar", False),
        ("uk_council_slab_buff", "1960s council slab block, buff brick and white bands", "flats_postwar", False),
    ]),
]
# A listed style's door by era (design.DOOR_BY_ERA: a boarded oak door before 1714, fanlit after).
LISTED_ERA = {"Vernacular, before 1714": 1650, "Georgian and Regency, 1714-1837": 1780}


def bungalow(style: str) -> bool:
    return "bungalow" in style


# ---------------------------------------------------------------------------------- the plan
def plan():
    """[house dict]: every house of the mini map, with its plot (map tiles) and what it shows.
    A terrace is one exhibit of TERRACE houses (their ids in `ids`). A tower's plot is TOWER_PLOT, a
    stairs exhibit's two squares deeper (S3_KINDS); the slabs, the recessed-balcony exhibits and the
    mirrored stair tower are placed after the rest (_place_slabs, _place_recessed, _add_mirror)."""
    pal = json.load(open(PALETTE, encoding="utf-8"))
    family = {s: k for k, ms in (pal.get("colour_sets") or {}).items() if not k.startswith("_") for s in ms}
    out, slot, oid = [], 0, 900001
    rows_done = set()
    for era, styles in ERAS:
        for kind in KINDS:
            for style, label, look, terraced in styles:
                if kind == "terrace" and (not terraced or family.get(style, style) in rows_done):
                    continue
                if (kind == "dormer" and style not in DORMERS) or (kind == "cons" and style not in CONSERVATORIES):
                    continue
                if kind == "semi" and style not in SEMIS:
                    continue
                if (kind in GARAGE_KINDS) != (style in GARAGE_STYLES):
                    continue
                if (kind in FLAT_KINDS) != (era == FLATS_ERA) or (kind in FLAT_KINDS and kind not in FLATS.get(style, {})):
                    continue
                if kind == "terrace":
                    rows_done.add(family.get(style, style))
                n = TERRACE if kind == "terrace" else 2 if kind == "semi" else 1
                w, h = ((TERRACE_W * n, RECT[1]) if kind == "terrace" else (SEMI_W * 2, RECT[1]) if kind == "semi" else
                        {"square": SQUARE, "dormer": DORMER_HOUSE, **GARAGE_SIZES, **FLAT_SIZES}.get(kind, RECT))
                px = ORIGIN_M[0] + (slot % COLS) * PITCH
                py = ORIGIN_M[1] + (slot // COLS) * PITCH
                slot += 1
                hx, hy = px + SIDE, py + BACK                      # the house's NW corner (map tiles)
                houses = []
                for i in range(n):
                    bw = TERRACE_W if kind == "terrace" else SEMI_W if kind == "semi" else w
                    houses.append(dict(id=str(oid), box=(hx + i * bw, hy, bw, h)))
                    oid += 1
                if kind == "dormer":
                    label = f"{label}, with {DORMERS[style].replace('_dark', '').replace('_', ' ')} dormers"
                elif kind == "cons":
                    label = f"{label}, with {'uPVC' if CONSERVATORIES[style] == 'upvc' else 'Victorian'} conservatory"
                plot = (px, py, w + 2 * SIDE, BACK + h + FRONT)
                if kind in TOWER_KINDS:
                    plot = (px, py) + TOWER_PLOT
                elif kind in S3_KINDS:
                    plot = plot[:3] + (plot[3] + 2,)
                out.append(dict(era=era, style=style, label=label, look=look, kind=kind,
                                family=family.get(style), plot=plot, house=(hx, hy, w, h), houses=houses))
    _place_slabs(out)
    return _add_mirror(_place_recessed(out))


# ---------------------------------------------------------------------------------- the mini map
def _listed_spec(name, pal):
    sys.path.insert(0, LISTED)
    try:
        import design as D
    finally:
        sys.path.remove(LISTED)
    own = [s for s in pal["palette"].get("add", []) if not (s.get("by_id_only") and "__" in s["name"])]
    return D.style_spec(name, {"add": own}), D


def make_map(exhibits, map_dir=MAP_DIR):
    """The mini map's folder: rendered ground and buildings, regional.json, Build's settings. Built in
    the exhibits' id order (the slabs before the recessed-balcony exhibits and the mirror, whatever
    the plan's list: Build numbers the buildings in that order, and the slabs' lots depend on it)."""
    exhibits = sorted(exhibits, key=lambda e: int(e["houses"][0]["id"]))
    sys.path.insert(0, KNOX)
    from generator import renderer
    from generator.osm import OSMFeature
    from generator.rendering.projection import Projector
    import shutil
    shutil.rmtree(map_dir, ignore_errors=True)
    os.makedirs(map_dir)
    area = os.path.join(os.path.dirname(map_dir), "area")
    shutil.rmtree(area, ignore_errors=True)
    os.makedirs(area)
    w_t = max(e["plot"][0] + e["plot"][2] for e in exhibits) + ORIGIN_M[0]
    h_t = max(e["plot"][1] + e["plot"][3] for e in exhibits) + ORIGIN_M[1]
    # about w_t x h_t metres (a tile a metre); the houses' corners through the renderer's own
    # projector (its inverse), so they fall on whole tiles and Build keeps them there
    lat_n = SOUTH + h_t / 111200.0
    lon_e = WEST + w_t / (111200.0 * math.cos(math.radians(SOUTH)))
    proj = Projector.build(SOUTH, WEST, lat_n, lon_e, 1.0, 0.0)
    feats, gj = [], []
    for e in exhibits:
        for hs in e["houses"]:
            x, y, w, h = hs["box"]
            corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y))
            if e["kind"] == "court":            # an L: the top row and the west row
                a = COURT_ARM
                corners = ((x, y), (x + w, y), (x + w, y + a), (x + a, y + a), (x + a, y + h), (x, y + h), (x, y))
            ring = [proj.to_latlon(px, py) for px, py in corners]
            btag = GARAGE_TAGS.get(e["kind"], "apartments" if e["kind"] in FLAT_KINDS else "house")
            feats.append(OSMFeature(int(hs["id"]), "way", {"building": btag}, ring))
            props = {"osm_id": hs["id"], "building": btag}
            if e["kind"] in FLAT_KINDS:         # shops.py's verdict: flats, and its homes
                props.update(knox_dwelling="flats", knox_homes=FLATS[e["style"]][e["kind"]][1])
            gj.append({"type": "Feature", "properties": props,
                       "geometry": {"type": "Polygon", "coordinates": [[[lo, la] for la, lo in ring]]}})
            if e["kind"] in GARAGE_KINDS:       # the tarmac court in front of its doors
                cx, cy, cw, ch = ((x + COURT_ARM, y + COURT_ARM, w - COURT_ARM, h - COURT_ARM) if e["kind"] == "court"
                                  else (x - 1, y + h, w + 2, FRONT))
                court = [proj.to_latlon(px, py) for px, py in
                         ((cx, cy), (cx + cw, cy), (cx + cw, cy + ch), (cx, cy + ch), (cx, cy))]
                feats.append(OSMFeature(int(hs["id"]) + 500000, "way", {"amenity": "parking"}, court))
    renderer.render(feats, SOUTH, WEST, lat_n, lon_e, meters_per_tile=1.0, output_dir=map_dir, map_name=NAME)
    # an L-shaped court stays an L: `placed`, its corners on whole tiles, as a
    # regional step's outline is (Build's rectangle alignment would square it up)
    courts = {hs["id"] for e in exhibits if e["kind"] == "court" for hs in e["houses"]}
    # a block's shops.py verdict on its building, as a regional step writes it
    blocks = {hs["id"]: FLATS[e["style"]][e["kind"]][1] for e in exhibits if e["kind"] in FLAT_KINDS
              for hs in e["houses"]}
    if courts or blocks:
        gj_path = os.path.join(map_dir, f"{NAME}_buildings.geojson")
        geo = json.load(open(gj_path, encoding="utf-8"))
        for ft in geo["features"]:
            if str(ft["properties"].get("osm_id")) in courts:
                ft["properties"]["placed"] = True
            if str(ft["properties"].get("osm_id")) in blocks:
                ft["properties"].update(knox_dwelling="flats", knox_homes=blocks[str(ft["properties"]["osm_id"])])
        json.dump(geo, open(gj_path, "w", encoding="utf-8"))
    # Build's settings as the UK maps' (output/<map>/settings.json), without basements (an
    # exhibit has no level below ground)
    settings = dict(SETTINGS)
    json.dump(settings, open(os.path.join(map_dir, "settings.json"), "w"), indent=2)
    # no UK gardens on the mini map: the showcase lays each plot itself (and has no plots.npz)
    open(os.path.join(map_dir, "gardens_uk.off"), "w").close()
    regional(exhibits, area, gj, map_dir, proj)
    return map_dir


# Build's settings: the UK maps' (Alton), basements off.
SETTINGS = {"seed": 1, "true_map": 1, "fill_gaps": 0, "fill_frontage": 0, "guaranteed_rifle": 0, "spread_buildings": 1,
            "max_buildings": 0, "min_size": 3, "max_size": 200, "max_levels": 6, "vanilla_tiles": 0,
            "square_buildings": 15, "room_size": 24, "room_solver": 0, "style_oddity": 0.2, "arch_style": "auto",
            "height_mix": "auto", "basement_share": 0.0, "building_alignment": "rectangle", "straight_roads": 1}


def attic_plan(x, y, w, h, walls, kind):
    """(roof, attic) in map tiles for a w x h house of `walls` storeys whose roof has rooms in it:
    roof_plan.add_house_attic on the one range roof_plan reads off such a house (ridge west-east,
    its storeys one more than the eaves'), the street eave (S) for the dormers."""
    sys.path.insert(0, os.path.join(BT, "src", "regional"))
    try:
        import roof_plan as R
    finally:
        sys.path.pop(0)
    top = walls + 1
    parts = [[0, 0, w, h, "WE", top, top * R.PLAIN_STOREY_M + R.ATTIC_HEADROOM_M]]
    attics, lights = R.add_house_attic(parts, walls * R.PLAIN_STOREY_M, kind, False, "S")
    if not attics:
        raise SystemExit(f"standard houses: roof_plan gives no attic to a {w} x {h} house (rooflights {lights})")
    return ([[x + p[0], y + p[1]] + list(p[2:6]) for p in parts],
            [[x + a[0], y + a[1]] + list(a[2:]) for a in attics])


def regional(exhibits, area, gj, map_dir, proj):
    """regional.json through export_regional's own steps (house_parts, house_colours, house_rooms);
    a tower's and a slab's entry as export_regional.tower_entry / slab_entry make it (on roof_plan's
    plan for a flat roof), the first tower and system-built exhibits without recessed balconies
    whatever the block's hash drew (RB_PLAIN), and the mirror exhibit's stair (S3M_SHOW)."""
    pal = json.load(open(PALETTE, encoding="utf-8"))
    sys.path.insert(0, os.path.join(BT, "src", "regional"))
    try:
        import export_regional as X
    finally:
        sys.path.pop(0)
    out, setback, form, csv_rows, types = {}, {}, {}, [], []
    listed_specs, D = {}, None
    for e in exhibits:
        levels = 1 if bungalow(e["style"]) else 2
        if e["kind"] in FLAT_KINDS:
            levels = FLATS[e["style"]][e["kind"]][0]
        listed = "__" in e["style"]
        if listed and e["style"] not in listed_specs:
            listed_specs[e["style"]], D = _listed_spec(e["style"], pal)
        for i, hs in enumerate(e["houses"]):
            x, y, w, h = hs["box"]
            ent = {"style": e["style"], "levels": levels, "front": "S",
                   # roof_plan.py's plan for a plain rectangle: one gabled range, its ridge west-east
                   "roof": [[x, y, w, h, "WE", levels]], "attic": [], "dormers": [],
                   "hip": e["kind"] == "square"}
            if e["kind"] == "dormer":
                # roof_plan's plan for a house with rooms in its roof: the ridge a storey over the
                # eaves (the LiDAR's storeys), that storey the attic, dormers on the street eave
                ent["roof"], ent["attic"] = attic_plan(x, y, w, h, levels, DORMERS[e["style"]])
                ent["levels"] = max(p[5] for p in ent["roof"])
                ent["hip"] = False
            elif e["kind"] == "cons":
                # faces north: its back (and the conservatory gardens_uk lays there) to the camera
                ent["front"] = "N"
                ent["conservatory"] = CONSERVATORIES[e["style"]]
            if e["kind"] in GARAGE_KINDS:
                # export_regional.uk_lockups' entry (its lookup), the wall the style stands for
                gw, gh = GARAGE_SIZES[e["kind"]]
                ent = dict(X.lockup_entry(GARAGE_TAGS[e["kind"]], max(gw, gh), min(gw, gh) if e["kind"] != "court"
                                          else COURT_ARM, None, GARAGE_STYLES[e["style"]]), front="S")
            if listed:
                # apply.py's door for a listed house: by era (no listing text to read one from)
                door = D._by_era(D.DOOR_BY_ERA, LISTED_ERA.get(e["era"], 1800))
                ent["door"] = door[int(hs["id"]) % len(door)] if isinstance(door, tuple) else door
            out[hs["id"]] = ent
            setback[hs["id"]] = SETBACK_BAY if e["kind"] not in ("square", "cons") else 0.0
            form[hs["id"]] = {"terrace": "terrace", "semi": "semi"}.get(
                e["kind"], "outbuilding" if e["kind"] in GARAGE_KINDS else "multi_unit" if e["kind"] in FLAT_KINDS
                else "detached")
            la, lo = proj.to_latlon(x + w / 2, y + h / 2)
            csv_rows.append({"osm_id": hs["id"], "group": f"row{e['houses'][0]['id']}" if e["kind"] in ("terrace", "semi") else "",
                             "lat": la, "lon": lo})
            types.append({"osm_id": hs["id"], "look": e["look"], "form": form[hs["id"]], "uprn_count": 1})
    with open(os.path.join(area, "buildings.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"osm_id": k, "setback_m": setback[k], "form": form[k]}, "geometry": None}
            for k in out]}, f)
    for fn, rows in (("buildings.csv", csv_rows), ("types.csv", types)):
        with open(os.path.join(area, fn), "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    # the palette with the listed styles (apply.py: by_id_only, after the palette's own)
    palette = json.loads(json.dumps(pal["palette"]))
    palette["add"] = palette.get("add", []) + list(listed_specs.values())
    full = dict(pal, palette=palette)
    # export_regional's order: colours, then parts (a painted house's upper wall is its colour's).
    # house_colours on the painted rows only: a lone house keeps the colour it shows
    rows = {k: v for k, v in out.items() if any(e["kind"] == "terrace" and any(h["id"] == k for h in e["houses"])
                                                for e in exhibits)}
    n_col = X.house_colours(rows, full, area, gj)
    n_parts = X.house_parts(out, full, area, gj)
    n_rooms = X.house_rooms(out, area, gj)
    # roof_plan's one flat roof where house_parts made a block flat-roofed
    for ent in out.values():
        if ent.get("flat_roof") and ent.get("roof"):
            ent["roof"] = [list(p[:4]) + ["flat"] + list(p[5:]) for p in ent["roof"]]
            ent["hip"] = False
        elif ent.get("style") in FLAT_PERIOD and any(s["name"] == ent["style"] and s.get("hip")
                                                     for s in palette.get("add", [])):
            ent["hip"] = True           # a period block's hipped roof (house_parts keeps the showcase's False)
    # a conservatory only where the showcase lays one (the `cons` houses): house_parts draws one for
    # a share of the others, which the mini map (no gardens) never builds
    for e in exhibits:
        if e["kind"] != "cons":
            for hs in e["houses"]:
                out[hs["id"]].pop("conservatory", None)
        # each block shows one of its style's options (house_parts draws one by a
        # hash of the block, and may draw none): FLAT_SHOW's
        if (e["style"], e["kind"]) in FLAT_SHOW:
            for hs in e["houses"]:
                if out[hs["id"]].get("flats"):
                    out[hs["id"]]["flats"] = {**out[hs["id"]]["flats"], "balcony": None, "juliet": None,
                                              **{k: None for k in ("solid", "deck") if k in out[hs["id"]]["flats"]},
                                              **FLAT_SHOW[(e["style"], e["kind"])]}
                if out[hs["id"]].get("flat_roof"):          # roof_plan's flat roof for it
                    out[hs["id"]]["roof"] = [p[:4] + ["flat"] + p[5:] for p in out[hs["id"]]["roof"]]
    # the steps below on the entries as written (plain JSON: no object shared between entries)
    reg = json.loads(json.dumps({"palette": palette, "buildings": out}))
    for e in exhibits:
        for hs in e["houses"]:
            ent = reg["buildings"][hs["id"]]
            x, y, w, h = hs["box"]
            if e["kind"] in TOWER_KINDS:
                ent["roof"] = [[x, y, w, h, "flat", ent["levels"]]]       # roof_plan's plan for a flat roof
                X.tower_entry(ent)
    for e in exhibits:
        for hs in e["houses"]:
            ent = reg["buildings"][hs["id"]]
            x, y, w, h = hs["box"]
            if e["kind"] in SLAB_KINDS:
                ent["roof"] = [[x, y, w, h, "flat", ent["levels"]]]
                X.slab_entry(ent, e["style"])
    for e in exhibits:
        for hs in e["houses"]:
            f = reg["buildings"][hs["id"]].get("flats") or {}
            if (e["style"], e["kind"]) in RB_PLAIN:
                for k in ("recess", "recess_front", "recess_faces"):
                    f.pop(k, None)
            if e.get("s3_mirror") and f:
                f.update(S3M_SHOW)
    with open(os.path.join(map_dir, "regional.json"), "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1)
    print(f"standard houses: {len(out)} buildings; house_parts {n_parts}, house_colours {n_col}, "
          f"house_rooms {n_rooms}")


def build_map(map_dir=MAP_DIR):
    """Build (python -m knoxbuild, the knoxbuild first on the path) on the mini map."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-m", "knoxbuild", map_dir], cwd=KNOX, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    with open(os.path.join(map_dir, "build.log"), "w", encoding="utf-8") as f:
        f.write(r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"Build failed on the standard houses ({map_dir}/build.log):\n{r.stderr[-2000:]}")
    which = re.search(r"knoxbuild\S*", r.stderr + r.stdout)
    return which


def add_conservatories(exhibits, map_dir=MAP_DIR):
    """The `cons` houses' conservatories, by knoxbuild's own gardens_uk.conservatories (Build skips it
    on the mini map, which has no plots and gardens_uk.off): each plot a label of its own, the
    street along its north edge (the houses face it), the houses' squares taken. Writes the .tbx
    files into buildings/ and their places into conservatories.json: [[file, x, y, w, h]]."""
    sys.path.insert(0, KNOX)
    import numpy as np
    from knoxbuild import gardens_uk
    rows = _placements(map_dir)
    want = {tuple(h["box"]): e for e in exhibits if e["kind"] == "cons" for h in e["houses"]}
    W = max(e["plot"][0] + e["plot"][2] for e in exhibits) + 20
    H = max(e["plot"][1] + e["plot"][3] for e in exhibits) + 20
    plot = np.zeros((H, W), np.int32)
    street = np.zeros((H, W), bool)
    occupied = np.zeros((H, W), bool)
    for i, e in enumerate(exhibits):
        px, py, pw, ph = e["plot"]
        plot[py:py + ph, px:px + pw] = i + 1
        street[py - 1, px:px + pw] = True
    mine = []
    for r in rows:
        x, y, w, h = (int(r[k]) for k in ("tile_x", "tile_y", "width", "height"))
        occupied[y:y + h, x:x + w] = True
        if (x, y, w, h) in want:
            mine.append(dict(r, conservatory=CONSERVATORIES[want[(x, y, w, h)]["style"]], kind="house"))
    # in a folder of their own: the mini map's renderer scattered trees on its veg bitmap, which the
    # showcase never shows (it lays each plot's lawn itself), so the conservatories see none
    plots_dir = os.path.join(map_dir, "conservatory_plots")
    os.makedirs(plots_dir, exist_ok=True)
    np.savez(os.path.join(plots_dir, f"{NAME}_plots.npz"), plot=plot, street=street)
    got = gardens_uk.conservatories(plots_dir, NAME, os.path.join(map_dir, "buildings"), occupied, mine)
    json.dump([[os.path.basename(p.tbx_path), p.tile_x, p.tile_y, p.width, p.height] for p in got],
              open(os.path.join(map_dir, "conservatories.json"), "w"))
    if len(got) < len(mine):
        print(f"standard houses: {len(mine) - len(got)} of {len(mine)} conservatories did not fit")
    return got


# ---------------------------------------------------------------------------------- exhibits
def _placements(map_dir):
    rows = list(csv.DictReader(open(os.path.join(map_dir, f"{NAME}_placements.csv"), encoding="utf-8")))
    return rows


def check_placements(exhibits, map_dir=MAP_DIR):
    """Each house's lot where it was meant to be (its roof plan is in map tiles): [problems]."""
    want = {tuple(h["box"]): h["id"] for e in exhibits for h in e["houses"]}
    got = {(int(r["tile_x"]), int(r["tile_y"]), int(r["width"]), int(r["height"])) for r in _placements(map_dir)}
    return [f"house {i} at {b} not built there" for b, i in want.items() if b not in got]


def exhibits_from_map(exhibits, map_dir=MAP_DIR, grass=None, path_tile=None):
    """Each exhibit's (tiles {(x, y, z)}, rooms by building, w, h, ring) in its plot's own squares,
    and what it shows, from the built .tbx files."""
    sys.path.insert(0, KNOX)
    from knoxbuild.buildtiles import compose_lots, parse_tbx, parse_tbx_rooms
    from knoxbuild.buildheader import building_rooms
    from knoxbuild import yards
    from tools.map_source import read_lots
    rows = {r["file"][:-4]: r for r in _placements(map_dir)}
    # the project's lots in their order (the compiler's), moved to map tiles by the placements
    # (the .pzw's own cells may or may not carry the map's world origin)
    project = read_lots(map_dir)
    ox, oy = next((tx - int(rows[n]["tile_x"]), ty - int(rows[n]["tile_y"])) for n, tx, ty, *_ in project if n in rows)
    lots, texts = [], {}
    for name, tx, ty, base, _w, _h in project:
        if "easter_egg" in name:
            continue
        text = open(os.path.join(map_dir, "buildings", f"{name}.tbx"), encoding="utf-8").read()
        texts[name] = (text, tx - ox, ty - oy)
        lots.append((parse_tbx(text), tx - ox, ty - oy, base))
    # the conservatories (add_conservatories), laid after the houses as Build's on_top placements are
    cons = []
    cpath = os.path.join(map_dir, "conservatories.json")
    for fn, cx, cy, _cw, _ch in (json.load(open(cpath)) if os.path.exists(cpath) else []):
        text = open(os.path.join(map_dir, "buildings", fn), encoding="utf-8").read()
        lots.append((parse_tbx(text), cx, cy, 0))
        cons.append((text, cx, cy))
    world = compose_lots(lots)
    room_sq = set()
    for b, tx, ty, base in lots:
        for z, fl in enumerate(b.floors):
            for y, row in enumerate(fl.rooms):
                for x, v in enumerate(row):
                    if v > 0:
                        room_sq.add((tx + x, ty + y, base + z))
    by_box = {(int(r["tile_x"]), int(r["tile_y"]), int(r["width"]), int(r["height"])): n for n, r in rows.items()}
    reg = json.load(open(os.path.join(map_dir, "regional.json"), encoding="utf-8"))
    out = []
    for e in exhibits:
        px, py, pw, ph = e["plot"]
        names = [by_box.get(tuple(h["box"])) for h in e["houses"]]
        if None in names:
            print(f"standard house {e['style']} {e['kind']}: not built where planned, left out")
            continue
        # the path: from each front door and garage door to the plot's edge on the house's front
        # (south; north for a `cons` house, its back garden to the camera)
        path = set()
        north = e["kind"] == "cons"

        def run(y):
            return range(py, y + 1) if north else range(y, py + ph)
        for n in names:
            text, tx, ty = texts[n]
            r = rows[n]
            fp = os.path.join(map_dir, "buildings", f"{n}.tbx")
            for ax, ay, _ix, _iy in yards._outside_doors(fp):
                if (ay < 0) if north else (ay >= int(r["height"])):     # a door in the front wall
                    for yy in run(ty + ay):
                        path.add((tx + ax, yy))
            g = yards._uk_garage_door(fp)
            if g and ((g[1] < 0) if north else (g[1] >= int(r["height"]))):
                for yy in run(ty + g[1]):
                    for dx in (-1, 0, 1):
                        path.add((tx + g[0] + dx, yy))
        tiles = {}
        for x in range(px, px + pw):
            for y in range(py, py + ph):
                ground = [path_tile] if (x, y) in path else [grass[(x - px + 3 * (y - py)) % len(grass)]]
                bt = world.get((x, y, 0), [])
                tiles[(x - px, y - py, 0)] = bt if (x, y, 0) in room_sq else ground + bt
        for (x, y, z), ts in world.items():
            if z > 0 and px <= x < px + pw and py <= y < py + ph:
                tiles[(x - px, y - py, z)] = list(ts)
        rooms = []
        for n in names:
            text, tx, ty = texts[n]
            rooms += [(r_["name"], r_["z"], [(x - px, y - py, w, h) for x, y, w, h in r_["rects"]], [])
                      for r_ in building_rooms(parse_tbx_rooms(text), tx, ty)]
        for text, cx, cy in cons:
            if px <= cx < px + pw and py <= cy < py + ph:
                rooms += [(r_["name"], r_["z"], [(x - px, y - py, w, h) for x, y, w, h in r_["rects"]], [])
                          for r_ in building_rooms(parse_tbx_rooms(text), cx, cy)]
        ents =[reg["buildings"][h["id"]] for h in e["houses"]]
        hipped = any('RoofType="Peak30Quad"' in texts[n][0] for n in names)
        out.append(dict(e, tiles=tiles, rooms=[rooms], w=pw, h=ph, files=names, options=options(e, ents, reg, hipped),
                        styles=[x.get("style") for x in ents]))
    for g in out:
        if g["kind"] in TOWER_KINDS:
            # the path from a door in the recessed ground floor (regional_uk.tower_recess): its
            # outside square lies under the floors above, a row inside the house's box
            hx, hy = g["house"][0] - g["plot"][0], g["house"][1] - g["plot"][1]
            for n in g["files"]:
                for ax, ay, _ix, _iy in yards._outside_doors(os.path.join(map_dir, "buildings", f"{n}.tbx")):
                    if path_tile and ay == g["house"][3] - 1:
                        for yy in range(hy + ay, g["plot"][3]):
                            g["tiles"][(hx + ax, yy, 0)] = [path_tile] + [
                                t for t in g["tiles"].get((hx + ax, yy, 0), []) if not t.startswith("blends_")]
            for (x, y), ts in tower_setting(g).items():
                have = g["tiles"].get((x, y, 0), [])
                if have and not any(t.startswith(("walls_", "fixtures_")) for t in have):
                    g["tiles"][(x, y, 0)] = list(ts)
            for (x, y), dryer in tower_dryers(g).items():
                have = g["tiles"].get((x, y, 0), [])
                if grass and have == [grass[(x + 3 * y) % len(grass)]]:      # on the lawn, not the path
                    g["tiles"][(x, y, 0)] = have + [dryer]
            g["options"] = g["options"].replace(" gabled", " flat")       # (a tower's roof is flat)
    for g in out:
        if g["kind"] in SLAB_KINDS:
            hx, hy = g["house"][0] - g["plot"][0], g["house"][1] - g["plot"][1]
            for n in g["files"]:
                for ax, ay, _ix, _iy in yards._outside_doors(os.path.join(map_dir, "buildings", f"{n}.tbx")):
                    if path_tile and ay >= g["house"][3] - 1:     # the door in the (recessed) front
                        for yy in range(hy + ay, g["plot"][3]):
                            g["tiles"][(hx + ax, yy, 0)] = [path_tile] + [
                                t for t in g["tiles"].get((hx + ax, yy, 0), []) if not t.startswith("blends_")]
            for (x, y), ts in slab_setting(g).items():
                have = g["tiles"].get((x, y, 0), [])
                if have and not any(t.startswith(("walls_", "fixtures_", "floors_")) for t in have):
                    g["tiles"][(x, y, 0)] = list(ts)
            for (x, y), dryer in slab_dryers(g).items():
                have = g["tiles"].get((x, y, 0), [])
                if grass and have == [grass[(x + 3 * y) % len(grass)]]:
                    g["tiles"][(x, y, 0)] = have + [dryer]
            g["options"] = g["options"].replace(" gabled", " flat")
    return out


def _short(tile, pre):
    return re.sub(pre, "", tile or "").rstrip("_")


def options(e, ents, reg, hipped):
    """The exhibit's options, for its caption: upper wall, porch, bay, roof, windows (and the
    painted row's colours)."""
    styles = {s["name"]: s for s in reg["palette"]["add"]}
    ent = ents[0]
    s = styles.get(ent.get("style"), {})
    walls = ent.get("levels", 1) - (1 if ent.get("attic") else 0)
    bits = [("1 storey" if walls == 1 else f"{walls} storeys") + (" and attic" if ent.get("attic") else "")]
    if ent.get("upper_wall"):
        bits.append("upper " + _short(ent["upper_wall"][0], r"^walls_house_uk_0\d_|_000$"))
    if ent.get("door_surround"):
        bits.append("porch " + ent["door_surround"])
    bits.append("bay " + ent["bay"] if ent.get("bay") else "no bay")
    roof = _short(s.get("roof_sheet") or "", r"^roofs_uk_0\d_") or "own"
    bits.append(f"roof {roof} " + ("hipped" if hipped else "gabled" + (" (steep: no hip)" if e["kind"] == "square" else "")))
    win = ent.get("wide_windows") or _short(s.get("window", ""), r"^fixtures_windows_")
    if "__" in ent.get("style", "") and ent["style"].split("__")[2]:
        win = ent["style"].split("__")[2]
    bits.append("windows " + (win or "the wall's own"))
    trims = ", ".join(f"{v}" for v in (ent.get("wall_trim") or {}).values())
    if trims:
        bits.append(trims)
    if ent.get("attic"):
        kinds = {a[5] for x in ents for a in x.get("attic") or [] if len(a) > 5}
        bits.append("dormers " + "/".join(sorted(kinds)))
    if ent.get("conservatory"):
        bits.append("conservatory " + ent["conservatory"])
    if ent.get("garage"):
        bits.append("garage " + ("built in" if ent["garage"].get("integral") else ent["garage"]["kit"]))
    if ent.get("flats"):
        f = ent["flats"]
        if f.get("deck") or f.get("solid"):
            bits.append(("deck access " + f["deck"]) if f.get("deck") else ("solid balconies " + f["solid"]))
        else:
            bits.append(("balconies " + f["balcony"]) if f.get("balcony") else ("Juliet guards " + f["juliet"])
                        if f.get("juliet") else "no balconies")
        if f.get("door"):
            bits.append("doors " + f["door"])
        if f.get("entrance"):
            bits.append("entrance " + f["entrance"])
        if f.get("panel"):
            bits.append("door-entry panel")
    if e["kind"] == "terrace" and len({x.get("style") for x in ents}) > 1:
        bits.append("row: " + ", ".join(x["style"].replace(e["family"] + "_", "") for x in ents))
    return " | ".join(bits)


KIND_LABEL = {"rect": "detached 9x7", "square": "square 7x7", "terrace": "terrace of 3", "semi": "semi-detached pair",
              "dormer": "detached 10x11", "cons": "detached 9x7, back to the camera",
              "garage": "single garage 3x6", "lockups": "row of 6 lock-ups", "court": "L-shaped garage court",
              "block": "block of flats 16x10", "block4": "four-storey block 14x11", "conv": "house cut into flats 9x9",
              "deck": "deck-access block 20x9",
              "period": f"purpose-built block {FLAT_SIZES['period'][0]}x{FLAT_SIZES['period'][1]}",
              "tower": f"tower block {TOWER_SIZE[0]}x{TOWER_SIZE[1]}, 11 storeys",
              "deck_flight": "deck-access block 20x9, straight flight", "deck_tower": "deck-access block 18x9, open stair tower",
              "deck_out": "deck-access block 16x9, stair out onto the green",
              "gallery_tower": "gallery block 15x8, brick stair tower", "gallery2": "two-storey gallery block 15x7",
              "model_stair": "model dwellings 15x8, central iron stair",
              "slab": f"slab block {SLAB_SIZE[0]}x{SLAB_SIZE[1]}",
              "tower_recess": f"tower block {TOWER_SIZE[0]}x{TOWER_SIZE[1]}, 11 storeys, recessed balconies",
              "period_recess": f"purpose-built block {FLAT_SIZES['period'][0]}x{FLAT_SIZES['period'][1]}, recessed balconies"}


def make(rebuild=True, map_dir=MAP_DIR, grass=None, path_tile=None):
    """The standard houses' exhibits: [dict(era, label, style, kind, tiles, rooms, w, h, options...)]."""
    ex = plan()
    if rebuild or not os.path.exists(os.path.join(map_dir, f"{NAME}_placements.csv")):
        make_map(ex, map_dir)
        build_map(map_dir)
        add_conservatories(ex, map_dir)
    bad = check_placements(ex, map_dir)
    if bad:
        print(f"standard houses: {len(bad)} not where planned, e.g. {bad[:3]}")
    return exhibits_from_map(ex, map_dir, grass=grass, path_tile=path_tile)


# ---------------------------------------------------------------------------------- council tower
# A 1960s-70s council tower in the Flats era: kind `tower`, TOWER_SIZE, 11 storeys of flats (4 a floor)
# at its full height, its roof flat with the lift motor room on top (export_regional.tower_entry,
# regional_uk.tower_roof), in its setting (photos: Redbridge Towers, Southampton; Harbour and Seaward
# Towers, Gosport): a tarmac parking court beside it, marked in bays, a tarmac path to the door and a
# drying green with rotary washing lines. tower_recess is the same tower with recessed balconies.
TOWER_KINDS = ("tower", "tower_recess")
TOWER_PLOT = (PITCH - 2, PITCH - 2)       # the plot: its tarmac and drying green (no two plots touch)
# Real outside stairs: every stair design on a block of its own (FLAT_SHOW names it). A stairs
# exhibit's plot is two squares deeper: a flight out onto the green reaches six squares past the wall
# with its rail (the plot's FRONT is five; the landing's rail was cut off).
S3_KINDS = ("deck_flight", "deck_tower", "deck_out", "gallery_tower", "gallery2", "model_stair")
TARMAC = "blends_street_01_64"            # the streets' tarmac (generator/structures.py DECK_FLOOR)
BAY_LINE = "street_trafficlines_01_2"     # a white line along a square's north edge
DRYERS = ("garden_uk_01_0", "garden_uk_01_1")   # a rotary washing line, bare and with washing (garden_objects.py)


def tower_setting(e) -> dict:
    """The plot's ground round a tower {(x, y): [tiles]} (plot squares): the parking court east of
    it, marked in bays, and its tarmac way out to the plot's south edge."""
    px, py, pw, ph = e["plot"]
    hx, hy, hw, hh = (e["house"][0] - px, e["house"][1] - py, e["house"][2], e["house"][3])
    out = {}
    cx0, cy0, cx1, cy1 = hx + hw + 2, hy, pw - 1, hy + hh + 2               # the parking court
    for x in range(cx0, cx1):
        for y in range(cy0, cy1):
            out[(x, y)] = [TARMAC] + ([BAY_LINE] if x < cx1 - 5 and (y - cy0) % 3 == 0 and y > cy0 else [])
    for x in range(cx1 - 4, cx1):                                            # its way out south
        for y in range(cy1, ph):
            out[(x, y)] = [TARMAC]
    return out


def tower_dryers(e) -> dict:
    """The drying green's rotary washing lines {(x, y): tile} (plot squares): two rows of three on
    the lawn in front of the tower, 4 squares apart."""
    px, py, _pw, _ph = e["plot"]
    hx, hy, _hw, hh = (e["house"][0] - px, e["house"][1] - py, e["house"][2], e["house"][3])
    return {(hx + 2 + 4 * i, hy + hh + 4 + 4 * j): DRYERS[(i + j) % 2] for i in range(3) for j in range(2)}


# ---------------------------------------------------------------------------------- council slab
# A 1960s council slab block in the Flats era, beside the point tower: kind `slab`, SLAB_SIZE, a long
# rectangle of flats at its full height with recessed balconies (export_regional.slab_entry: the
# tower's flat roof, lift motor room, lifts and stairs; the palette's `flats` "recess":
# regional_uk.slab_recess_kit, tbx._slab_recess), on a plot two pitches wide (the slab is longer than
# a pitch; the slabs are the last exhibits, so no other plot moves): a tarmac parking court in front,
# marked in bays, the path to its door and a drying green.
SLAB_KINDS = ("slab",)
SLAB_PLOT = (2 * PITCH - 2, PITCH - 2)


def _place_slabs(out) -> None:
    """The slabs' plots (in place): two pitches side by side on one row, from the first slab's slot."""
    slabs = [e for e in out if e["kind"] in SLAB_KINDS]
    if not slabs:
        return
    first = min((e["plot"][0] - ORIGIN_M[0]) // PITCH + COLS * ((e["plot"][1] - ORIGIN_M[1]) // PITCH)
                for e in slabs)
    slot = first
    for e in slabs:
        if slot % COLS == COLS - 1:                 # two pitches side by side, on one row
            slot += 1
        px, py = ORIGIN_M[0] + (slot % COLS) * PITCH, ORIGIN_M[1] + (slot // COLS) * PITCH
        slot += 2
        w, h = SLAB_SIZE
        hx, hy = px + (SLAB_PLOT[0] - w) // 2, py + BACK
        e["plot"], e["house"] = (px, py) + SLAB_PLOT, (hx, hy, w, h)
        e["houses"] = [dict(e["houses"][0], box=(hx, hy, w, h))]


def slab_setting(e) -> dict:
    """The plot's ground round a slab {(x, y): [tiles]} (plot squares): a parking court along its
    front's east half, marked in bays, and its tarmac way out to the plot's south edge."""
    px, py, pw, ph = e["plot"]
    hx, hy, hw, hh = (e["house"][0] - px, e["house"][1] - py, e["house"][2], e["house"][3])
    out = {}
    cx0, cy0, cx1, cy1 = hx + hw // 2 + 2, hy + hh + 3, hx + hw, hy + hh + 9
    for x in range(cx0, cx1):
        for y in range(cy0, cy1):
            out[(x, y)] = [TARMAC] + ([BAY_LINE] if (x - cx0) % 3 == 0 and x > cx0 and y < cy1 - 3 else [])
    for x in range(cx1 - 3, cx1):
        for y in range(cy1, ph):
            out[(x, y)] = [TARMAC]
    return out


def slab_dryers(e) -> dict:
    """The drying green's rotary washing lines {(x, y): tile} (plot squares): a row of four on the
    lawn in front of the slab's west half."""
    px, py, _pw, _ph = e["plot"]
    hx, hy, _hw, hh = (e["house"][0] - px, e["house"][1] - py, e["house"][2], e["house"][3])
    return {(hx + 2 + 4 * i, hy + hh + 6): DRYERS[i % 2] for i in range(3)}


# ---------------------------------------------------------------------------------- recessed balconies
# The slab's recessed balconies as a variant (the palette's `flats` "recess", a share of blocks): the
# point tower and the 1960s-70s system-built low-rise each shown a second time with them (kinds
# tower_recess, period_recess; FLAT_SHOW forces them), and their first exhibits kept without
# (RB_PLAIN), so both variants show. Their plots are on the slabs' row, after them, so no other plot
# moves (in the plan's list just before the slabs, which stay last).
RB_KINDS = {"tower_recess": ("uk_council_tower", "panel"), "period_recess": ("uk_flats_60s_system", "spandrel")}
RB_PLAIN = {("uk_council_tower", "tower"), ("uk_flats_60s_system", "period")}     # shown without


def _slots(e) -> range:
    """The plan slots an exhibit's plot takes (a slab two)."""
    s = (e["plot"][0] - ORIGIN_M[0]) // PITCH + COLS * ((e["plot"][1] - ORIGIN_M[1]) // PITCH)
    return range(s, s + (2 if e["kind"] in SLAB_KINDS else 1))


def _place_recessed(out) -> list:
    """The plan with the recessed-balcony exhibits on the next free slots, listed before the slabs."""
    mine = [e for e in out if e["kind"] in RB_KINDS]
    if not mine:
        return out
    slot = 1 + max(s for e in out if e["kind"] not in RB_KINDS for s in _slots(e))
    for e in mine:
        px, py = ORIGIN_M[0] + (slot % COLS) * PITCH, ORIGIN_M[1] + (slot // COLS) * PITCH
        slot += 1
        w, h = FLAT_SIZES[e["kind"]]
        hx, hy = px + SIDE, py + BACK
        e["plot"] = (px, py) + (TOWER_PLOT if e["kind"] in TOWER_KINDS else (w + 2 * SIDE, BACK + h + FRONT))
        e["house"] = (hx, hy, w, h)
        e["houses"] = [dict(e["houses"][0], box=(hx, hy, w, h))]
    # in the list before the slabs (their plots after them): the slabs stay the plan's last exhibits
    first = next((i for i, e in enumerate(out) if e["kind"] in SLAB_KINDS), len(out))
    rest = [e for e in out if e["kind"] not in RB_KINDS]
    return rest[:first] + mine + rest[first:]


# ---------------------------------------------------------------------------------- mirrored stair tower
# The inter-war gallery block's brick stair tower at the walkway's other end (its mirror image,
# regional_uk.STAIRS3_MIRROR): a second exhibit of that block, the next id and the next free plot after
# every other one (Build numbers the buildings in id order, make_map, so nothing else moves; the
# showcase lays it in its kind's row, after the first), its stair named "tower_brick_m".
S3M_FROM = ("uk_flats_iw_council", "gallery_tower")
S3M_SHOW = {"stairs": "tower_brick_m", "stairs_ok": ["tower_brick_m"]}


def _add_mirror(out) -> list:
    """The plan with the mirrored-tower exhibit (s3_mirror) listed before the recessed ones and the slabs."""
    src = next((e for e in out if (e["style"], e["kind"]) == S3M_FROM), None)
    if src is None:
        return out
    slot = 1 + max(s for e in out for s in _slots(e))
    oid = 1 + max(int(hs["id"]) for e in out for hs in e["houses"])
    px, py = ORIGIN_M[0] + (slot % COLS) * PITCH, ORIGIN_M[1] + (slot // COLS) * PITCH
    w, h = src["house"][2:]
    hx, hy = px + SIDE, py + BACK
    mine = dict(src, label=src["label"] + ", stair tower at the walkway's other end",
                plot=(px, py) + tuple(src["plot"][2:]), house=(hx, hy, w, h),
                houses=[dict(id=str(oid), box=(hx, hy, w, h))], s3_mirror=True)
    # in the list before the recessed ones and the slabs (they stay the plan's last exhibits)
    at = next((i for i, e in enumerate(out) if e["kind"] in RB_KINDS or e["kind"] in SLAB_KINDS), len(out))
    return out[:at] + [mine] + out[at:]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reuse", action="store_true", help="the mini map as last built")
    a = ap.parse_args()
    got = make(rebuild=not a.reuse, grass=["blends_natural_01_uk01_16"], path_tile="floors_exterior_tilesandstone_01_3")
    for g in got:
        print(f"{g['style']:45s} {g['kind']:8s} {g['options']}")
