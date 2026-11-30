"""PLAN P3: a garden's layout (garden_layout.Plan) dressed: ground colours, vegetation colours, loose tiles.

dress(plan, g, origin, seed) -> (ground {(x, y): colour}, veg {(x, y): colour}, pieces [[(x, y, 0, layer, tile)]],
houses [{kind, x, y, w, h, door, ...}]) in map squares, a piece being all the tiles of one object (a two-square
table: both), laid whole or not at all; a house a small building of its own (Knoxmap knoxbuild/gardens_uk.py
writes it): the greenhouse (a room the game's farming knows), the outside WC (against the house). The ground and vegetation colours go through the map tools' rules (Build's own yard pieces: washing
line, grill, raised bed, flowers, bushes); the rest are our garden pieces (asset_creator garden_objects.py,
garden_floors.py, garden_structures.py) and vanilla's as loose tiles. A piece against a wall or fence faces
away from it; a shed's or greenhouse's door too, and nothing stands outside a greenhouse's door.
"""
from __future__ import annotations

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from generator import pz_colors as C  # noqa: E402

F = "Furniture4"      # not the fences' (Furniture) nor the sports kit's (Furniture2): a square holds one tile a
                      # layer (gardens_uk.place)
TABLE = {"x": ("furniture_tables_high_01_56", "furniture_tables_high_01_57"),      # S: (0,0) (1,0)
         "y": ("furniture_tables_high_01_59", "furniture_tables_high_01_58")}      # E: (0,0) (0,1)
CHAIR = {"S": "furniture_seating_outdoor_01_17", "N": "furniture_seating_outdoor_01_18",
         "E": "furniture_seating_outdoor_01_16", "W": "furniture_seating_outdoor_01_19"}
BENCH = {"x": ("furniture_seating_outdoor_01_0", "furniture_seating_outdoor_01_1"),
         "y": ("furniture_seating_outdoor_01_3", "furniture_seating_outdoor_01_2")}
SLIDE = {"x": ("location_community_park_01_18", "location_community_park_01_19"),
         "y": ("location_community_park_01_17", "location_community_park_01_16")}
BBQ = "appliances_cooking_01_35"
COMPOSTER = "carpentry_02_116"
GNOME = {"S": "vegetation_ornamental_01_48", "E": "vegetation_ornamental_01_49",
         "W": "vegetation_ornamental_01_56", "N": "vegetation_ornamental_01_57"}
BIRD_BATH = "vegetation_ornamental_01_50"
ORNAMENTAL_BUSH = ("vegetation_ornamental_01_8", "vegetation_ornamental_01_9")
FLOWERBED = tuple(f"vegetation_ornamental_01_{k}" for k in range(16, 24))
ROSES = tuple(f"vegetation_gardening_01_{k}" for k in range(6))
LETTUCE = tuple(f"vegetation_farming_01b_{k}" for k in range(116, 120))
TRASH = tuple(f"trash_01_{k}" for k in range(13))
# Ours (garden_uk_01; asset_creator src/garden_objects.py's slot table): a two-square piece's first
# tile is its west (or north) square.
G1 = "garden_uk_01_"
ROTARY = (G1 + "0", G1 + "1")                  # bare, with washing
DALEK, BUTT, DUSTBIN_UK = G1 + "2", G1 + "3", G1 + "4"
CONIFER = (G1 + "5", G1 + "6")                 # blue, golden
WHEELIE_UK = {"grey": {d: G1 + str(8 + i) for i, d in enumerate("SENW")},
              "green": {d: G1 + str(12 + i) for i, d in enumerate("SENW")}}
BINS = {"dustbin": 55, "grey": 35, "green": 10}    # a home's bin, 1990-91: most councils still galvanised
# a prop washing line: its end posts and middles (prop with washing, prop, line, line with washing)
LINE = {"x": (16, 18, (17, 19, 20, 21)), "y": (24, 26, (25, 27, 28, 29))}
RUN = {"x": (G1 + "22", G1 + "23"), "y": (G1 + "30", G1 + "31")}
HUTCH = {d: (G1 + str(32 + 2 * i), G1 + str(33 + 2 * i)) for i, d in enumerate("SENW")}
BUNKER = {d: (G1 + str(40 + 2 * i), G1 + str(41 + 2 * i)) for i, d in enumerate("SENW")}
# the shed and greenhouse (garden_uk_02; garden_structures.py): six pieces in grid order (rows of the
# footprint, west to east), by footprint (NS: 2 x 3, EW: 3 x 2) and the side the door is on
G2 = "garden_uk_02_"
SHED = {("NS", "E"): 0, ("EW", "S"): 6, ("NS", "W"): 24, ("EW", "N"): 30}
GREENHOUSE = {("NS", "S"): 12, ("EW", "E"): 18, ("NS", "N"): 36, ("EW", "W"): 42}
DWARF_ERAS, DWARF_SHARE = ("victorian", "edwardian", "georgian", "old"), 0.5    # a greenhouse on a brick dwarf wall
GREENHOUSE_BUILDING = True                      # False: the closed six-piece greenhouse (garden_uk_02)
AWAY = {"N": "S", "S": "N", "W": "E", "E": "W"}
# (flats2 package, 2026-11-17) a block of flats' drying green and bin store (fixtures_flats_yard_uk_01,
# asset_creator housing_kit/flats2_parts.py): T-post drying lines along x / y (start post, end post,
# lines, lines with washing); a brick bin store a bay a square, its doors facing S, E, N, W
# (start, mid, end along the run); a Eurobin facing S, E, N, W
YD = "fixtures_flats_yard_uk_01_"
TPOST = {"x": (0, 1, 2, 3), "y": (4, 5, 6, 7)}
BIN_STORE = {f: tuple(8 + 3 * i + k for k in range(3)) for i, f in enumerate("SENW")}
EUROBIN = {f: 20 + i for i, f in enumerate("SENW")}
GROUND = {"flags": C.PAVING_STONE, "gravel": C.LIGHT_ASPHALT, "long_grass": C.DARK_GRASS}
# The paving (floors_garden_uk_01, asset_creator garden_floors.py): its slots by surface, the patio's
# surface by type (one drawn per garden) and the path's ("patio": the patio's own). Laid as loose floor
# tiles over the ground the bitmap paints (stone slabs), whose blends at the lawn stay.
FLOOR = "floors_garden_uk_01_"
SURFACE = {"crazy": (0, 1, 2, 3), "grey": (4, 4, 4, 5), "riven": (6, 7), "concrete": (8, 8, 9), "paviors": (10, 11)}
CONCRETE_Y = (14, 14, 15)                     # concrete brushed along y: an east-west path's
CONCRETE_JOINT = {"x": 12, "y": 13}           # a bay joint across a path every JOINT_EVERY squares
JOINT_EVERY = 3
PATIO_FLOORS = {"terrace_yard": {"concrete": 6, "grey": 3, "crazy": 1},
                "family": {"grey": 5, "crazy": 3, "riven": 2},
                "veg_grower": {"concrete": 5, "grey": 5},
                "cottage": {"crazy": 6, "grey": 2, "riven": 2},
                "ornamental": {"crazy": 4, "riven": 4, "paviors": 2},
                "new_build": {"riven": 5, "paviors": 3, "grey": 2},
                "low_maint": {"grey": 4, "riven": 4, "paviors": 2},
                "neglected": {"concrete": 5, "grey": 5},
                "large": {"riven": 4, "crazy": 3, "paviors": 3}}
PATH_FLOORS = {"family": "concrete", "veg_grower": "concrete", "neglected": "concrete", "terrace_yard": "concrete",
               "cottage": "crazy", "ornamental": "patio", "new_build": "patio", "low_maint": "patio",
               "large": "patio"}
# UK bedding and border plants, c. 1990 (garden_uk_03, asset_creator src/garden_plants.py's slot table)
G3 = "garden_uk_03_"
UK_BEDDING = tuple(G3 + str(k) for k in (0, 1, 2, 3, 4, 5, 6, 7, 9, 15))   # marigolds, busy lizzies, geraniums,
UK_EDGING = (G3 + "8",)                                                    # pansies, begonias, petunias, salvias,
UK_BORDER = tuple(G3 + str(k) for k in (10, 11, 12, 13, 14))               # mixed; lobelia and alyssum; lavender,
LILY_PADS = (G3 + "16", G3 + "17", G3 + "18")                              # heather, hebe, pokers and lupins,
POND_MARGINALS = G3 + "19"                                                 # hostas; lily pads; flag iris and rush
# A bed's planting, every square planted (laid tiles: a plant painted into the vegetation bitmap stood on the
# bed's dirt, which country_tidy clears as a track's - half the beds came out bare, user 2026-11-12), in runs
# (a block of BED_RUN x BED_RUN squares one kind): its back row by the fence (or a bed one square deep), its
# front row.
BED_RUN = 3
# (no vanilla roses, vegetation_gardening_01: young growth, they read as seedlings on bare soil - in game 2026-11-12)
BED_BACK = {"border": 5, "shrub": 3, "bedding": 1}
BED_FRONT = {"bedding": 6, "flowerbed": 2, "edging": 1}
BED_ONE = {"bedding": 5, "border": 3, "flowerbed": 1, "shrub": 1}
BED_TILES = {"bedding": UK_BEDDING, "edging": UK_EDGING, "border": UK_BORDER, "roses": ROSES,
             "flowerbed": FLOWERBED, "shrub": ORNAMENTAL_BUSH}
# The mown lawn (blends_natural_01_uk04, asset_creator Tile_creator/src/lawn_floors.py): stripes one square
# wide running away from the house, light and dark in turn, two variants of each picked at random; laid as
# loose floor tiles over the grass, which shows again when the lawn grows out (knoxbuild/lua/uklawn.lua).
MOWN = "blends_natural_01_uk04_"
MOWN_STRIPES = {"x": ((0, 4), (1, 5)), "y": ((2, 6), (3, 7))}     # along: (light, dark) variants
MOWN_GROUND = ("lawn",)                                            # the types' grounds that are mown
ZONE_GROUND = {"patio": C.PAVING_STONE, "yard": C.PAVING_STONE, "shed": C.LIGHT_ASPHALT,
               "greenhouse": C.LIGHT_ASPHALT, "veg": C.DIRT, "cold_frame": C.DIRT, "compost": C.DIRT,
               "sandpit": C.SAND, "pond": C.WATER, "rockery": C.LIGHT_ASPHALT}


def dress(plan, g: dict, origin: tuple[int, int], seed: int):
    rng = random.Random(seed)
    ox, oy = origin
    ground, veg, tiles, houses = {}, {}, [], []
    used = set()                                   # squares something stands on
    garden = g["garden"]
    H, W = garden.shape
    kind_ground = GROUND.get(_type_ground(plan.kind))
    doors = set(g["doors"])

    def free(x, y):
        return 0 <= x < W and 0 <= y < H and garden[y, x] and (x, y) not in used and (x, y) not in doors \
            and not g["trees"][y, x]

    def put(x, y, tile):
        if not free(x, y):
            return False
        used.add((x, y))
        tiles.append([(ox + x, oy + y, 0, F, tile)])
        return True

    def put_pair(a, b, pair):
        """A two-square object; pair[0] is its west (or north) square, whichever way a and b are given."""
        if not (free(*a) and free(*b)):
            return False
        a, b = sorted((a, b))
        used.update((a, b))
        tiles.append([(ox + a[0], oy + a[1], 0, F, pair[0]), (ox + b[0], oy + b[1], 0, F, pair[1])])
        return True

    def put_many(squares):
        """One object over several squares [(x, y, tile)], whole or not at all."""
        if not all(free(x, y) for x, y, _t in squares):
            return False
        used.update((x, y) for x, y, _t in squares)
        tiles.append([(ox + x, oy + y, 0, F, t) for x, y, t in squares])
        return True

    def stand(x, y, colour):
        if not free(x, y):
            return False
        used.add((x, y))
        veg[(ox + x, oy + y)] = colour
        return True
    # the ground: the type's, then each zone's, the borders and the path
    gr = plan.ground
    for y in range(H):
        for x in range(W):
            if not garden[y, x] or g["paved"][y, x] or g["trees"][y, x]:
                continue
            if gr[y, x] in (2, 4):
                ground[(ox + x, oy + y)] = C.DIRT
            elif gr[y, x] == 3:
                ground[(ox + x, oy + y)] = C.PAVING_STONE
            elif kind_ground is not None:
                ground[(ox + x, oy + y)] = kind_ground
                if _type_ground(plan.kind) == "long_grass" and rng.random() < 0.6:
                    veg[(ox + x, oy + y)] = C.GRASS_ON_DARK
    for zone, zx, zy, w, h in plan.zones:
        colour = ZONE_GROUND.get(zone)
        if colour is not None:
            for y in range(zy, zy + h):
                for x in range(zx, zx + w):
                    if garden[y, x] and not g["trees"][y, x]:
                        ground[(ox + x, oy + y)] = colour
                        veg.pop((ox + x, oy + y), None)
    # the paving: every square painted as stone slabs, the patio's surface or the path's
    patio_s = _weighted(rng, PATIO_FLOORS.get(plan.kind, {"grey": 1}))
    path_s = PATH_FLOORS.get(plan.kind, "concrete")
    path_s = patio_s if path_s == "patio" else path_s
    in_zone = {(x, y) for zone, zx, zy, w, h in plan.zones if zone in ("patio", "yard")
               for y in range(zy, zy + h) for x in range(zx, zx + w)}
    for (X, Y), c in ground.items():
        if c != C.PAVING_STONE:
            continue
        x, y = X - ox, Y - oy
        path = gr[y, x] == 3 and (x, y) not in in_zone
        surface = path_s if path else patio_s
        k = rng.choice(SURFACE[surface])
        if path and surface == "concrete":
            ns = any(0 <= y + d < H and gr[y + d, x] == 3 for d in (-1, 1))
            ew = any(0 <= x + d < W and gr[y, x + d] == 3 for d in (-1, 1))
            if ns and not ew and y % JOINT_EVERY == 0:
                k = CONCRETE_JOINT["x"]
            elif ew and not ns:
                k = CONCRETE_JOINT["y"] if x % JOINT_EVERY == 0 else rng.choice(CONCRETE_Y)
        tiles.append([(X, Y, 0, "Floor", FLOOR + str(k))])
    # the square outside each greenhouse's door: kept clear (CP-SAT only keeps zones apart)
    if GREENHOUSE_BUILDING:
        for zone, zx, zy, w, h in plan.zones:
            if zone == "greenhouse":
                d = _door_end(g, zx, zy, w, h)
                used.add({"N": (zx + w // 2, zy - 1), "S": (zx + w // 2, zy + h),
                          "W": (zx - 1, zy + h // 2), "E": (zx + w, zy + h // 2)}[d])
    # the pieces, zone by zone
    for zone, zx, zy, w, h in plan.zones:
        along = "x" if w >= h else "y"
        cells = [(x, y) for y in range(zy, zy + h) for x in range(zx, zx + w)]
        if zone in ("patio", "yard"):
            if plan.kind in ("family", "new_build", "ornamental", "large", "cottage", "low_maint") and w >= 3 and h >= 2:
                # the plastic table and two chairs, at the patio's far side from the door
                far = max(cells, key=lambda c: min(abs(c[0] - d[0]) + abs(c[1] - d[1]) for d in doors) if doors else 0)
                tx, ty = min(far[0], zx + w - 2), far[1]
                if along == "x" and put_pair((tx, ty), (tx + 1, ty), TABLE["x"]):
                    put(tx, ty - 1 if ty - 1 >= zy else ty + 1, CHAIR["S"] if ty - 1 >= zy else CHAIR["N"])
                    put(tx + 1, ty - 1 if ty - 1 >= zy else ty + 1, CHAIR["S"] if ty - 1 >= zy else CHAIR["N"])
                elif along == "y" and put_pair((tx, ty), (tx, ty + 1) if ty + 1 < zy + h else (tx, ty - 1), TABLE["y"]):
                    put(tx - 1 if tx - 1 >= zx else tx + 1, ty, CHAIR["E"] if tx - 1 >= zx else CHAIR["W"])
                if plan.kind in ("family", "large") and rng.random() < 0.6:
                    for c in sorted(cells, key=lambda c: rng.random()):
                        if put(*c, BBQ):
                            break
            if zone == "yard":
                _outside_wc(g, cells, rng, used, free, houses, (ox, oy))
                for c in sorted(cells, key=lambda c: rng.random())[:2]:
                    stand(*c, C.FLOWERS)              # tubs
        elif zone == "greenhouse" and GREENHOUSE_BUILDING:
            if all(free(*c) for c in cells):
                used.update(cells)
                houses.append({"kind": "greenhouse", "x": ox + zx, "y": oy + zy, "w": w, "h": h,
                               "door": _door_end(g, zx, zy, w, h),
                               "dwarf": g.get("era") in DWARF_ERAS and rng.random() < DWARF_SHARE})
        elif zone in ("shed", "greenhouse") and {w, h} == {2, 3}:
            run = "NS" if h == 3 else "EW"
            # the door away from the fence: a shed's on a long side, a greenhouse's on an end
            door_axis = ("y" if run == "NS" else "x") if zone == "shed" else ("x" if run == "NS" else "y")
            door = AWAY[_blocked_side(g, zx, zy, w, h, door_axis)]
            base = (SHED if zone == "shed" else GREENHOUSE)[(run, door)]
            put_many([(x, y, G2 + str(base + i)) for i, (x, y) in enumerate(cells)])
        elif zone == "cold_frame":
            for i, c in enumerate(cells):
                put(*c, LETTUCE[i % len(LETTUCE)])
        elif zone == "veg":
            for x, y in cells:
                if (y - zy if along == "x" else x - zx) % 2 == 0:
                    put(x, y, LETTUCE[(x + y) % len(LETTUCE)])
        elif zone == "compost":
            put(*cells[0], DALEK)
            if len(cells) > 1 and rng.random() < 0.5:
                put(*cells[1], COMPOSTER)             # a wooden bay beside it
        elif zone == "water_butt":
            put(*cells[0], BUTT)
        elif zone == "airer":
            put(*cells[0], ROTARY[rng.random() < 0.5])
        elif zone == "prop_line":
            run = sorted(cells, key=lambda c: c[0] if along == "x" else c[1])
            start, end, (prop_w, prop, line_, line_w) = LINE[along]
            names = [start]
            for j in range(len(run) - 2):
                washing = rng.random() < 0.6
                if j == (len(run) - 2) // 2:
                    names.append(prop_w if washing else prop)
                else:
                    names.append(line_w if washing else line_)
            names.append(end)
            put_many([(x, y, G1 + str(n)) for (x, y), n in zip(run, names)])
        elif zone == "hutch":
            # the hutch against the wall or fence, facing away from it; its run in front
            side = _blocked_side(g, zx, zy, w, h)
            face = AWAY[side]
            hutch = HUTCH[face]
            if side in ("N", "S"):                   # one piece: no run left in front of nothing
                hy, ry = (zy, zy + 1) if side == "N" else (zy + 1, zy)
                put_many([(zx, hy, hutch[0]), (zx + 1, hy, hutch[1]), (zx, ry, RUN["x"][0]), (zx + 1, ry, RUN["x"][1])])
            else:
                hx, rx = (zx, zx + 1) if side == "W" else (zx + 1, zx)
                put_many([(hx, zy, hutch[0]), (hx, zy + 1, hutch[1]), (rx, zy, RUN["y"][0]), (rx, zy + 1, RUN["y"][1])])
        elif zone == "coal_bunker":
            face = AWAY[_blocked_side(g, zx, zy, w, h, along)]
            put_many([(*cells[0], BUNKER[face][0]), (*cells[1], BUNKER[face][1])])
        elif zone == "play":
            a = cells[0]
            b = (a[0] + 1, a[1]) if along == "x" else (a[0], a[1] + 1)
            put_pair(a, b, SLIDE[along])
        elif zone == "drying_posts":            # (flats2) the T-posts at its ends, lines between
            run = sorted(cells, key=lambda c: c[0] if along == "x" else c[1])
            start, end, lines, washing = TPOST[along]
            names = [start] + [washing if rng.random() < 0.5 else lines for _ in run[2:]] + [end]
            put_many([(x, y, YD + str(n)) for (x, y), n in zip(run, names)])
        elif zone == "bin_store":               # (flats2) its doors away from the fence it stands on
            face = AWAY[_blocked_side(g, zx, zy, w, h, along)]
            run = sorted(cells, key=lambda c: c[0] if along == "x" else c[1])
            if (face in "NS") == (along == "x"):
                pieces = BIN_STORE[face]
                put_many([(x, y, YD + str(pieces[0 if i == 0 else 2 if i == len(run) - 1 else 1]))
                          for i, (x, y) in enumerate(run)])
        elif zone == "eurobins":                # (flats2) facing away from the block's wall
            face = AWAY[_blocked_side(g, zx, zy, w, h, along)]
            for c in cells:
                put(*c, YD + str(EUROBIN[face]))
        elif zone == "bins":
            bin_ = _weighted(rng, BINS)
            put(*cells[0], DUSTBIN_UK if bin_ == "dustbin" else WHEELIE_UK[bin_][AWAY[_blocked_side(g, zx, zy, w, h)]])
            if len(cells) > 1 and rng.random() < 0.3:
                put(*cells[1], DUSTBIN_UK)            # an old one kept for garden rubbish
        elif zone == "bench":
            a = cells[0]
            b = (a[0] + 1, a[1]) if along == "x" else (a[0], a[1] + 1)
            if b in cells:
                put_pair(a, b, BENCH[along])
        elif zone == "bird_table":
            put(*cells[0], BIRD_BATH)
        elif zone == "gnomes":
            put(*cells[0], GNOME[rng.choice("NESW")])
        elif zone == "conifers":
            put(*cells[0], CONIFER[rng.randrange(2)] if rng.random() < 0.7 else ORNAMENTAL_BUSH[rng.randrange(2)])
        elif zone == "rockery":
            for c in cells:
                if rng.random() < 0.7:
                    stand(*c, C.BUSHES)
        # in a bed (dirt, where country_tidy clears the vegetation bitmap): laid tiles
        elif zone == "pampas":
            put(*cells[0], G3 + "14")                # a clump of ornamental grass and hostas
        elif zone == "fruit_tree":
            put(*cells[0], ORNAMENTAL_BUSH[rng.randrange(2)])   # a small tree's place (P4d: a fruit tree)
        elif zone == "pond":
            # lily pads on most of it, a clump of flag iris and rush at one corner by the bank
            for i, c in enumerate(sorted(cells, key=lambda c: rng.random())):
                if i == 0:
                    put(*c, POND_MARGINALS)
                elif rng.random() < 0.6:
                    put(*c, LILY_PADS[rng.randrange(len(LILY_PADS))])
        elif zone == "junk":
            for c in cells:
                put(*c, TRASH[rng.randrange(len(TRASH))])
    # the beds' plants, every square, in runs (BED_RUN): shrubs, border plants and roses at the back, bedding
    # at the front
    two_deep = bool((gr == 4).any())
    for y in range(H):
        for x in range(W):
            if gr[y, x] not in (2, 4) or not free(x, y):
                continue
            block = random.Random(f"{seed}|{(ox + x) // BED_RUN}|{(oy + y) // BED_RUN}|{gr[y, x]}")
            kind = _weighted(block, (BED_FRONT if gr[y, x] == 4 else BED_BACK) if two_deep else BED_ONE)
            put(x, y, BED_TILES[kind][block.randrange(len(BED_TILES[kind]))])
    # the lawn mown in stripes running away from the house (along the axis from the house to the garden)
    if _type_ground(plan.kind) in MOWN_GROUND:
        hy, hx = g["house"].nonzero()
        gy, gx = garden.nonzero()
        along = "y" if not len(hx) or abs(gy.mean() - hy.mean()) >= abs(gx.mean() - hx.mean()) else "x"
        light, dark = MOWN_STRIPES[along]
        for y in range(H):
            for x in range(W):
                if gr[y, x] != 1 or not garden[y, x] or g["paved"][y, x] or (ox + x, oy + y) in ground:
                    continue
                k = (ox + x) if along == "y" else (oy + y)       # the stripe's index across the lawn
                pick = light if k % 2 == 0 else dark
                v = pick[random.Random(f"{ox + x}|{oy + y}|mown").random() < 0.5]
                tiles.append([(ox + x, oy + y, 0, "Floor", MOWN + str(v))])
    return ground, veg, tiles, houses


def _door_end(g, zx, zy, w, h) -> str:
    """The end of a greenhouse (its short side; either side of a square one) nearest the house's door (with
    no back door, the house's middle)."""
    hy, hx = g["house"].nonzero()
    doors = g["doors"] or ([(hx.mean(), hy.mean())] if len(hx) else [(zx + w // 2, zy - 1)])
    dx, dy = doors[0][0] - (zx + w / 2), doors[0][1] - (zy + h / 2)
    if w < h or (w == h and abs(dy) >= abs(dx)):
        return "N" if dy < 0 else "S"
    return "W" if dx < 0 else "E"


def _outside_wc(g, cells, rng, used, free, houses, origin) -> None:
    """An old terrace's outside WC (gardens.json's outside_wc: its eras and share) in its yard: 1 x 2 against
    the house wall, clear of the doorway, its door away from the house."""
    from garden_layout import T, seed_of
    z = T["zones"]["outside_wc"]
    if g.get("era") not in z["eras"] or random.Random(seed_of(g["file"] + "|wc")).random() >= z["share"]:
        return
    in_yard, doors = set(cells), g["doors"]
    spots = []
    for x, y in cells:
        for w, h in ((1, 2), (2, 1)):
            sq = [(x + i, y + j) for j in range(h) for i in range(w)]
            if not all(c in in_yard and free(*c) for c in sq):
                continue
            if any(abs(c[0] - d[0]) <= 1 and abs(c[1] - d[1]) <= 1 for c in sq for d in doors):
                continue                              # the doorway and the squares round it
            side = _house_side(g, x, y, w, h)
            if side in ("N", "W"):                    # (on a S or E side its walls would stand on the house's squares)
                spots.append((x, y, w, h, side))
    if not spots:
        return
    x, y, w, h, side = spots[rng.randrange(len(spots))]
    used.update((x + i, y + j) for j in range(h) for i in range(w))
    houses.append({"kind": "wc", "x": origin[0] + x, "y": origin[1] + y, "w": w, "h": h, "house": side,
                   "door": AWAY[side]})


def _house_side(g, zx, zy, w, h) -> str | None:
    """The side of a zone (N, S, W, E) the house runs the whole length of, or None."""
    house = g["house"]
    H, W = house.shape
    lines = {"N": [(x, zy - 1) for x in range(zx, zx + w)], "S": [(x, zy + h) for x in range(zx, zx + w)],
             "W": [(zx - 1, y) for y in range(zy, zy + h)], "E": [(zx + w, y) for y in range(zy, zy + h)]}
    whole = [k for k, ps in lines.items() if all(0 <= x < W and 0 <= y < H and house[y, x] for x, y in ps)]
    return max(whole, key=lambda k: len(lines[k])) if whole else None


def _blocked_side(g, zx, zy, w, h, along=None) -> str:
    """The side of a zone (N, S, W, E) most closed by the house or a fence (squares outside the garden);
    `along` "x": only N or S, "y": only W or E."""
    garden = g["garden"]
    H, W = garden.shape
    lines = {"N": [(x, zy - 1) for x in range(zx, zx + w)], "S": [(x, zy + h) for x in range(zx, zx + w)],
             "W": [(zx - 1, y) for y in range(zy, zy + h)], "E": [(zx + w, y) for y in range(zy, zy + h)]}
    if along:
        lines = {k: v for k, v in lines.items() if (k in "NS") == (along == "x")}

    def closed(x, y):
        return not (0 <= x < W and 0 <= y < H) or not garden[y, x]
    return max(lines, key=lambda k: (sum(closed(x, y) for x, y in lines[k]) / len(lines[k]), k in "NW"))


def _weighted(rng, weights: dict) -> str:
    r = rng.random() * sum(weights.values())
    for k, w in weights.items():
        r -= w
        if r < 0:
            return k
    return k


def _type_ground(kind: str) -> str:
    from garden_layout import T
    return T["types"][kind]["ground"]
