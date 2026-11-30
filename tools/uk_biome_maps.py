"""KnoxMap UK: a compiled map's biome maps for B42's world generator (PLAN P6).

    python tools/uk_biome_maps.py output/<map> [--cells X0,Y0,X1,Y1]
        -> output/<map>/biomemaps/biomemap_<x>_<y>.png, one a lot cell (256 x 256)

B42 reads a map's biome maps: red a biome, green a foraging zone, both a pixel of biome_map_config
(zombie.iso.worldgen.maps.BiomeMap). Ours (knoxbuild/lua/ukbiomes.lua) are read from the compiled
lots, square by square, by what stands there:
    woods        natural ground thick with trees, not near a house      uk_wood   / OrganicForest (DeepForest
                                                                        DEEP_IN blocks inside a wood)
    hedge feet   natural ground beside a hedge                          uk_hedge  / Vegitation
    margins      a field's edge (FIELD_EDGE squares in)                 uk_margin / FarmLand
    fields       the rest of a field                                    dirt      / FarmLand
    rough        earth, and grass away from buildings                   uk_rough  / Vegitation
    lawns        grass near buildings (gardens, greens)                 uk_lawn   / TownZone
    the rest     paving, roads, floors                                  dirt      / TownZone near
                                                                        buildings, else ForagingNav
make_map_mod.py ships them (and the Lua) with the map.

The foraging zones come from the green channel: as the game makes a chunk it builds its zones from
the biome map (ZoneGenerator.genForaging), and a cell with none is DeepForest throughout, whatever
objects.lua says (LOG 2026-11-12 #3). The generator lays only its grass on our ground, not its
twigs, stones or leaves, so our biomes lay nothing and, the hybrid (user 2026-11-12), the same
squares give:
- the ground cover itself, laid into the compiled lots (vanilla's d_generic_1 twigs, branches,
  stones, stumps, logs and dead weeds, d_floorleaves_1 leaf litter; picked up as in vanilla) at
  CLUTTER's share of each kind's squares, on natural floor that has nothing else on it but our
  grass tufts; a run takes away what a run before laid;
- the same zones as rectangles for objects.lua (<map>/biomemaps/forage_zones.json;
  make_map_mod.write_objects), by ZONE_BLOCK-square blocks, for anything that reads the map's
  zones rather than the generated ones.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lotio import Cell  # noqa: E402

CELL = 256
GRASS, EARTH, FIELD = "blends_natural_01_uk01", "blends_natural_01_uk02", "blends_natural_01_uk03"
WOOD_WINDOW, WOOD_SHARE = 9, 0.10      # squares round a square, and the share of them with a tree, for woods
FIELD_EDGE = 2                          # a field's margin, squares in from its edge
TOWN_REACH = 12                         # grass this near a building is a lawn
# biome_map_config pixels (vanilla's: dirt 254 lays nothing; 141 FarmLand, 115 TownZone, 254 ForagingNav)
WOOD, HEDGE, MARGIN, ROUGH, LAWN = 20, 30, 40, 50, 70
# The ground cover laid: a kind of square -> (its share of them, [(weight, tiles)])
_TWIGS = [f"d_generic_1_{i}" for i in (8, 11, 13, 14, 15, 16, 17, 18)]
_STONES = [f"d_generic_1_{i}" for i in (22, 23, 24, 25)]
_STUMPS = [f"d_generic_1_{i}" for i in (9, 10, 12, 28, 31)]
_WEEDS = [f"d_generic_1_{i}" for i in (0, 1, 2, 3, 4, 5, 6, 7, 19, 20, 21, 26, 27, 29, 30)]
_LEAVES = [f"d_floorleaves_1_{i}" for i in range(12)]
CLUTTER = {
    WOOD: (0.05, [(3, _TWIGS), (2, _STONES), (2, _STUMPS), (2, _WEEDS), (4, _LEAVES)]),
    HEDGE: (0.03, [(4, _TWIGS), (2, _STONES), (3, _WEEDS), (1, _LEAVES)]),
    MARGIN: (0.015, [(3, _TWIGS), (3, _STONES), (3, _WEEDS)]),
    ROUGH: (0.01, [(3, _TWIGS), (3, _STONES), (2, _WEEDS)]),
    LAWN: (0.002, [(1, [f"d_generic_1_{i}" for i in (8, 11, 13, 15)]), (1, [f"d_generic_1_{i}" for i in (22, 24, 25)])]),
}
OURS = ("d_generic_1_", "d_floorleaves_1_")      # what a run lays (and the next takes away)
# Foraging zones by block: the block's commonest kind of natural square, when they are most of it
ZONE_BLOCK, ZONE_SHARE = 10, 0.5
DEEP_IN = 3                                      # blocks of wood all round: DeepForest
DIRT, FARMLAND, TOWNZONE, NAV = 254, 141, 115, 254
WOODS = 243                                      # green: vanilla's OrganicForest zone, Muldraugh's woods: a richer
                                                 # list than Forest's at the same density (LOG 2026-11-12 #3-#4)
DEEP = 96                                        # green: vanilla's DeepForest zone (its red biome unused)


def _kinds(squares: dict):
    """Per square of one cell: its floor kind (0 none, 1 grass, 2 earth, 3 field, 4 other natural,
    5 anything else), a tree, a hedge, and a building's room (a square with walls or a roof)."""
    kind = np.zeros((CELL, CELL), np.uint8)
    tree = np.zeros((CELL, CELL), bool)
    hedge = np.zeros((CELL, CELL), bool)
    built = np.zeros((CELL, CELL), bool)
    for (x, y, z), tiles in squares.items():
        if not tiles or not (0 <= x < CELL and 0 <= y < CELL):
            continue
        if z > 0:
            built[y, x] = True
            continue
        floor = tiles[0]
        kind[y, x] = (1 if floor.startswith(GRASS) else 2 if floor.startswith(EARTH) else
                      3 if floor.startswith(FIELD) else 4 if floor.startswith("blends_natural_01_") else 5)
        for t in tiles[1:]:
            if t.startswith(("e_", "jumbo_tree", "vegetation_trees")):
                tree[y, x] = True
            elif "hedge" in t or t.startswith("vegetation_ornamental_01_"):
                hedge[y, x] = True
            elif t.startswith(("walls_", "fixtures_doors")):
                built[y, x] = True
    return kind, tree, hedge, built


def biome_maps(out_dir: str, only=None) -> int:
    lots = os.path.join(out_dir, "lots")
    cells = []
    for h in glob.glob(os.path.join(lots, "*.lotheader")):
        m = re.match(r"(\d+)_(\d+)\.lotheader$", os.path.basename(h))
        if m:
            cells.append((int(m.group(1)), int(m.group(2))))
    if only:
        x0, y0, x1, y1 = only
        cells = [(x, y) for x, y in cells if x0 <= x <= x1 and y0 <= y <= y1]
    if not cells:
        return 0
    cx0, cy0 = min(c[0] for c in cells), min(c[1] for c in cells)
    W = (max(c[0] for c in cells) - cx0 + 1) * CELL
    H = (max(c[1] for c in cells) - cy0 + 1) * CELL
    kind = np.zeros((H, W), np.uint8)
    tree = np.zeros((H, W), bool)
    hedge = np.zeros((H, W), bool)
    built = np.zeros((H, W), bool)
    for cx, cy in cells:
        k, t, hd, b = _kinds(Cell.read(lots, cx, cy).squares)
        sl = (slice((cy - cy0) * CELL, (cy - cy0 + 1) * CELL), slice((cx - cx0) * CELL, (cx - cx0 + 1) * CELL))
        kind[sl], tree[sl], hedge[sl], built[sl] = k, t, hd, b
    natural = (kind >= 1) & (kind <= 4)
    near_built = ndimage.binary_dilation(built, iterations=TOWN_REACH) if built.any() else np.zeros_like(built)
    # (a garden with trees is a garden: near a building is never woods - a tree-filled Alton garden
    # read Forest, user 2026-11-12)
    woods = natural & (kind != 3) & ~near_built &         (ndimage.uniform_filter(tree.astype(np.float32), WOOD_WINDOW) >= WOOD_SHARE)
    hedges = natural & ~woods & ndimage.binary_dilation(hedge, iterations=1)
    field = kind == 3
    margin = field & ~hedges & ~ndimage.binary_erosion(field, iterations=FIELD_EDGE, border_value=1)
    lawn = (kind == 1) & ~woods & ~hedges & near_built
    rough = natural & (kind != 3) & ~woods & ~hedges & ~lawn
    red = np.full((H, W), DIRT, np.uint8)
    green = np.where(near_built, TOWNZONE, NAV).astype(np.uint8)
    for mask, r, g in ((rough, ROUGH, ROUGH), (lawn, LAWN, LAWN), (field, DIRT, FARMLAND),
                       (margin, MARGIN, MARGIN), (hedges, HEDGE, HEDGE), (woods, WOOD, WOODS)):
        red[mask], green[mask] = r, g
    green[woods & ndimage.binary_erosion(woods, iterations=DEEP_IN * ZONE_BLOCK, border_value=0)] = DEEP
    dest = os.path.join(out_dir, "biomemaps")
    os.makedirs(dest, exist_ok=True)
    laid = _lay_ground_cover(lots, cells, cx0, cy0, red)
    zones = _forage_zones(red, green, cx0 * CELL, cy0 * CELL)
    import json
    with open(os.path.join(dest, "forage_zones.json"), "w", encoding="utf-8") as f:
        json.dump(zones, f)
    for cx, cy in cells:
        sl = (slice((cy - cy0) * CELL, (cy - cy0 + 1) * CELL), slice((cx - cx0) * CELL, (cx - cx0 + 1) * CELL))
        rgb = np.dstack([red[sl], green[sl], np.zeros((CELL, CELL), np.uint8)])
        Image.fromarray(rgb, "RGB").save(os.path.join(dest, f"biomemap_{cx}_{cy}.png"))
    counts = {n: int(m.sum()) for n, m in (("woods", woods), ("hedge feet", hedges), ("margins", margin),
                                           ("fields", field & ~margin), ("rough", rough), ("lawns", lawn))}
    print(f"biome maps: {len(cells)} cells -> {dest}; squares {counts}")
    print(f"ground cover: {laid} pieces laid; foraging zones: {len(zones)} rectangles "
          f"({', '.join(f'{k} {sum(1 for z in zones if z[0] == k)}' for k in sorted({z[0] for z in zones}))})")
    return len(cells)


def _hash01(x, y, salt: int):
    """A square's own number in [0, 1), the same every run."""
    h = (x * 73856093) ^ (y * 19349663) ^ (salt * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(1 << 24)


def _lay_ground_cover(lots: str, cells, cx0: int, cy0: int, red) -> int:
    """CLUTTER into the compiled lots, cell by cell (written back): on z 0, natural floor, nothing on
    the square but its floor's blends and our grass tufts; what a run before laid taken away first."""
    laid = 0
    for cx, cy in cells:
        cell = Cell.read(lots, cx, cy)
        changed = False
        for (x, y, z), tiles in list(cell.squares.items()):
            if z != 0 or not tiles:
                continue
            kept = [t for t in tiles if not t.startswith(OURS)]
            if len(kept) != len(tiles):
                cell.squares[(x, y, z)] = tiles = kept
                changed = True
            if not (0 <= x < CELL and 0 <= y < CELL) or not tiles[0].startswith("blends_natural_01_"):
                continue
            kind = int(red[(cy - cy0) * CELL + y, (cx - cx0) * CELL + x])
            if kind not in CLUTTER:
                continue
            if any(not t.startswith(("blends_", "vegetation_uk_01_")) for t in tiles[1:]):
                continue
            wx, wy = cx * CELL + x, cy * CELL + y
            share, sets = CLUTTER[kind]
            if _hash01(wx, wy, 1) >= share:
                continue
            u = _hash01(wx, wy, 2) * sum(w for w, _ in sets)
            for w, names in sets:
                if u < w:
                    break
                u -= w
            tile = names[int(_hash01(wx, wy, 3) * len(names))]
            at = 1
            while at < len(tiles) and tiles[at].startswith("blends_"):
                at += 1
            cell.squares[(x, y, z)] = tiles[:at] + [tile] + tiles[at:]
            laid += 1
            changed = True
        if changed:
            cell.write(lots)
    return laid


def _forage_zones(red, green, wx0: int, wy0: int) -> list:
    """[(type, x, y, w, h)] in world squares: each ZONE_BLOCK block's foraging zone (its natural
    squares' commonest, when they are ZONE_SHARE of it), runs of blocks merged along x, then runs of
    equal runs down y."""
    kinds = {WOOD: "OrganicForest", HEDGE: "Vegitation", ROUGH: "Vegitation", MARGIN: "FarmLand",
             LAWN: "TownZone"}
    H, W = red.shape
    by, bx = H // ZONE_BLOCK, W // ZONE_BLOCK
    block = np.full((by, bx), "", object)
    field = (red == DIRT) & (green == FARMLAND)
    for j in range(by):
        for i in range(bx):
            sl = (slice(j * ZONE_BLOCK, (j + 1) * ZONE_BLOCK), slice(i * ZONE_BLOCK, (i + 1) * ZONE_BLOCK))
            r = red[sl]
            counts = {kinds[k]: int((r == k).sum()) for k in kinds}
            counts["FarmLand"] += int(field[sl].sum())
            name, n = max(counts.items(), key=lambda kv: kv[1])
            if n >= ZONE_SHARE * ZONE_BLOCK * ZONE_BLOCK:
                block[j, i] = name
    wood = block == "OrganicForest"
    deep = ndimage.binary_erosion(wood, iterations=DEEP_IN, border_value=0)
    block[deep] = "DeepForest"
    runs = {}
    for j in range(by):
        i = 0
        while i < bx:
            if not block[j, i]:
                i += 1
                continue
            k = i
            while k < bx and block[j, k] == block[j, i]:
                k += 1
            runs.setdefault((block[j, i], i, k), []).append(j)
            i = k
    out = []
    for (name, i, k), rows in runs.items():
        start = prev = rows[0]
        for j in rows[1:] + [None]:
            if j is not None and j == prev + 1:
                prev = j
                continue
            out.append((name, wx0 + i * ZONE_BLOCK, wy0 + start * ZONE_BLOCK,
                        (k - i) * ZONE_BLOCK, (prev - start + 1) * ZONE_BLOCK))
            if j is not None:
                start = prev = j
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--cells", help="X0,Y0,X1,Y1 lot cells only (a test)")
    a = ap.parse_args(argv)
    only = tuple(int(v) for v in a.cells.split(",")) if a.cells else None
    return 0 if biome_maps(a.out_dir, only) else 1


if __name__ == "__main__":
    sys.exit(main())
