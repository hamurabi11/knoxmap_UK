"""What stands and grazes in the fields (KnoxMap UK): standing corn and farm animals.

    python field_life.py <knoxmap map dir>

Run by hedgerows.py at its end (after it writes <map>_field_gateways.json, <map>_countryside.json
and the vegetation), so on its own only for a test. Reads the fields as the ground step will
paint them: streets/country_ground.py's paint_map (each field's CROME lucode and floor, margins,
gateway mud, tramlines and headland) on <map>_ground_base.bmp, as the surfaces step paints it
after Build. Never from the land use round a field.

1. Standing corn (vanilla's vegetation_farm_01_0-5: ripe wheat, scenery - "[DECOR]" in the
   game's tile picker, a bush you wade through and can cut, not a crop the farming system
   knows; the vegetation_farming_* sprites are live plants once on the map, MOFarming.lua, so
   none of those). The map is July: a cereal field is still standing or already cut to stubble
   by STANDING, the share of its lucode's fields uncut in July, a field's lot fixed by its OSM
   id (h01). Every square of a standing field's crop floor (stubble_x / _y) gets one, but its
   margin, gateway mud, the tramlines and headland (their own track floors), a
   tree's square and any square hedgerows.py already laid something on. A standing field loses
   the straw bales hedgerows.py put by its gate (cut fields keep theirs). Appended to
   <map>_countryside.json (Build's knoxbuild/props.py lays it: one tile-only lot a cell). Build
   moves field edges after this, so after the surfaces step (uk_pipeline "field_prune",
   field_life.py --prune) the corn comes off every square of those lots that is not crop floor
   on the finished ground: none on a track, tramline, headland or margin.
   Maize, oilseed rape and the rest: their ground only (no July sprite that is scenery).
2. Farm animals: B42 spawns livestock from "Ranch" zones in the map's objects.lua (name a
   RanchZoneDefinitions key: sheep / sheeplarge / cow / cowlarge ...; Java fills the zone the
   first time its chunks load, counts random within the key's range, the sandbox's Animal Spawn
   Chance first). A grass field (CROME PG01 / TG01, or OSM meadow with no CROME) gets one kind,
   sheep or cattle (STOCK_SHARE by its OSM id; cattle only on CATTLE_MIN_M2 and up), a head per
   M2_PER_HEAD of its grass, made up of herds (HERDS: a herd's mean head count, largest first,
   at most MAX_HERDS a field), each herd a zone: the biggest rectangle of the field's own grass
   left (no road, garden, building, hedge-foot or trough square; up to ZONE_MAX across, ZONE_MIN
   at least, in one cell), ZONE_GAP apart. Written to <map>_ranch.json; Build puts them in the
   WorldEd project (knoxbuild/animals_uk.py) and make_map_mod.py into objects.lua.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                 # src
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from generator import pz_colors as C  # noqa: E402

# 1. standing corn ---------------------------------------------------------------------------------
# The share of a crop's fields still uncut in an English July (AHDB harvest reports: winter barley
# goes first, from early July; winter wheat, oats and rye late July into August; spring crops August).
STANDING = {
    "AC63": 0.3,                                          # winter barley
    "AC66": 0.9, "AC65": 0.9, "AC68": 0.9, "AC69": 0.9,   # winter wheat, oats, rye, triticale
    "AC01": 1.0, "AC19": 1.0, "AC24": 1.0, "AC30": 1.0, "AC32": 1.0, "AC18": 1.0,  # spring barley, oats, rye, triticale, wheat; millet
}
CORN_TILES = [f"vegetation_farm_01_{i}" for i in range(6)]
CORN_LAYER = "Furniture"
CORN_FLOORS = ("stubble_x", "stubble_y")                  # the floors a standing field's corn stands on
BALES = ("countryside_furniture_uk_01_16", "countryside_furniture_uk_01_17")   # hedgerows FURN bale_straw_x/_y

# 2. animals -----------------------------------------------------------------------------------------
GRASS_CODES = {"PG01", "TG01"}                            # CROME permanent / temporary grassland
M2_PER_HEAD = {"sheep": 400.0, "cow": 1500.0}
STOCK_SHARE = 0.6                                         # of grass fields: sheep (else cattle)
CATTLE_MIN_M2 = 4500                                      # smaller grass fields: sheep
# RanchZoneDefinitions.lua: (key, mean head: females (min+max)/2 plus the male)
HERDS = {"sheep": [("sheeplarge", 6.5), ("sheep", 3.0)], "cow": [("cowlarge", 6.5), ("cow", 3.0)]}
MIN_HEAD = 2.0                                            # a remainder this big gets the small herd
MAX_HERDS = 4                                             # a field's herds at most (the game's cost)
ZONE_MAX = 40                                             # squares: a zone's side at most (vanilla's common 40x40)
ZONE_MIN = 6                                              # ...and at least
ZONE_GAP = 4                                              # squares between two herds' zones
CELL = 300


def h01(*key) -> float:
    """A number in [0, 1) fixed by the key (hedgerows.h01's)."""
    return int(hashlib.md5(repr(key).encode()).hexdigest()[:8], 16) / 2 ** 32


def _is(img: np.ndarray, colours) -> np.ndarray:
    m = np.zeros(img.shape[:2], bool)
    for c in colours:
        m |= np.all(img == c, axis=2)
    return m


def standing(code: str | None, osm_id) -> bool:
    """A cereal field still uncut in July (its lucode's STANDING share, the lot by its OSM id)."""
    share = STANDING.get((code or "").upper(), 0.0)
    return share > 0 and h01("standing", osm_id) < share


def corn_tile(x, y):
    """The wheat sprite of a square (a fixed scatter of the six)."""
    h = (np.asarray(x, np.int64) * 0x9E3779B1 + np.asarray(y, np.int64) * 0x85EBCA77) & 0xFFFFFFFF
    return (((h * 0xC2B2AE35) & 0xFFFFFFFF) >> 16) % len(CORN_TILES)


def corn_squares(ground: np.ndarray, label: np.ndarray, ids, taken: np.ndarray) -> np.ndarray:
    """The squares of fields `ids` that take a standing sprite: their crop floor as painted - not
    margin, mud, a track, a tramline or the headland (their own floors), nor under a tree or bush
    (those keep grass) - with nothing laid there."""
    return _is(ground, [C.FIELD_COLOURS[n] for n in CORN_FLOORS]) & np.isin(label, list(ids)) & ~taken


def herds(kind: str, area_m2: float) -> list[str]:
    """A field's herds (RanchZoneDefinitions keys) for its grass area: a head per M2_PER_HEAD, the
    big herd while it fits, the small one for a remainder of MIN_HEAD or more; MAX_HERDS at most."""
    want = area_m2 / M2_PER_HEAD[kind]
    (big, big_n), (small, _small_n) = HERDS[kind]
    out = [big] * int(want // big_n)
    if want - big_n * len(out) >= MIN_HEAD:
        out.append(small)
    return out[:MAX_HERDS]


def stock_of(osm_id, area_m2: float) -> str:
    return "cow" if area_m2 >= CATTLE_MIN_M2 and h01("stock", osm_id) >= STOCK_SHARE else "sheep"


def largest_rect(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    """(area, x, y, w, h) of the biggest all-True axis rectangle in mask (the histogram method);
    area 0 when there is none."""
    H, W = mask.shape
    heights = np.zeros(W + 1, np.int32)
    best = (0, 0, 0, 0, 0)
    for y in range(H):
        heights[:W] = np.where(mask[y], heights[:W] + 1, 0)
        stack = []
        for x in range(W + 1):
            h = int(heights[x])
            start = x
            while stack and stack[-1][1] >= h:
                s, sh = stack.pop()
                if sh * (x - s) > best[0]:
                    best = (sh * (x - s), s, y - sh + 1, x - s, sh)
                start = s
            stack.append((start, h))
    return best


def zones_in(mask: np.ndarray, n: int, origin=(0, 0)) -> list[tuple[int, int, int, int]]:
    """Up to n zones (x, y, w, h) in mask: the biggest rectangle left each time, cut to ZONE_MAX
    about its middle, ZONE_MIN a side at least, ZONE_GAP from the others, each in one cell.
    origin: the mask's first square on the map (the cells are the map's)."""
    m = mask.copy()
    H, W = m.shape
    ox, oy = origin
    out = []
    while len(out) < n:
        best = (0,)
        for cy in range(oy // CELL, (oy + H - 1) // CELL + 1):
            for cx in range(ox // CELL, (ox + W - 1) // CELL + 1):
                y0, y1 = max(0, cy * CELL - oy), min(H, (cy + 1) * CELL - oy)
                x0, x1 = max(0, cx * CELL - ox), min(W, (cx + 1) * CELL - ox)
                if y0 >= y1 or x0 >= x1 or not m[y0:y1, x0:x1].any():
                    continue
                r = largest_rect(m[y0:y1, x0:x1])
                if r[0] > best[0]:
                    best = (r[0], r[1] + x0, r[2] + y0, r[3], r[4])
        if best[0] == 0:
            break
        _a, x, y, w, h = best
        if min(w, h) < ZONE_MIN:
            break
        if w > ZONE_MAX:
            x, w = x + (w - ZONE_MAX) // 2, ZONE_MAX
        if h > ZONE_MAX:
            y, h = y + (h - ZONE_MAX) // 2, ZONE_MAX
        out.append((x + ox, y + oy, w, h))
        m[max(0, y - ZONE_GAP):y + h + ZONE_GAP, max(0, x - ZONE_GAP):x + w + ZONE_GAP] = False
    return out


def is_grass(code: str | None, landuse: str) -> bool:
    """A grazing field: CROME's grassland, or with no CROME, OSM's meadow."""
    return (code or "").upper() in GRASS_CODES if code else landuse == "meadow"


def ranch_zones(ground: np.ndarray, label: np.ndarray, crops: dict, free: np.ndarray, mpt: float) -> list[dict]:
    """Each grass field's herds as Ranch zones [{name, x, y, w, h, kind, field}] (map tiles)."""
    grass = _is(ground, (C.FIELD_COLOURS["pasture"],)) & free
    out = []
    for k, (oid, lu, code, _floor) in sorted(crops.items()):
        if not is_grass(code, lu):
            continue
        ys, xs = np.nonzero((label == k) & grass)
        if not len(ys):
            continue
        area = len(ys) * mpt * mpt
        kind = stock_of(oid, area)
        names = herds(kind, area)
        if not names:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        win = (label[y0:y1, x0:x1] == k) & grass[y0:y1, x0:x1]
        for name, (zx, zy, zw, zh) in zip(names, zones_in(win, len(names), (int(x0), int(y0)))):
            out.append({"name": name, "x": zx, "y": zy, "w": zw, "h": zh, "kind": kind, "field": oid})
    return out


# --- the map ------------------------------------------------------------------------------------------

def paint(map_dir: str):
    """(ground, country_ground's inputs) as the surfaces step will paint the fields after Build:
    country_ground.paint_map itself, on the ground Build starts from (its map_inputs kept for the
    field ids)."""
    from streets import country_ground as G
    name = os.path.basename(os.path.normpath(map_dir))
    base = np.array(Image.open(os.path.join(map_dir, f"{name}_ground_base.bmp")).convert("RGB"))
    seen = {}
    real = G.map_inputs

    def keep(*a, **k):
        seen.update(real(*a, **k))
        return seen
    G.map_inputs = keep
    try:
        res = G.paint_map(map_dir, base)
    finally:
        G.map_inputs = real
    return res[0], seen


def run(map_dir: str) -> dict:
    """Standing corn into <map>_countryside.json, the herds into <map>_ranch.json; the tallies."""
    name = os.path.basename(os.path.normpath(map_dir))
    with open(os.path.join(map_dir, f"{name}_info.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    mpt = float(info.get("meters_per_tile") or 1.0)
    cpath = os.path.join(map_dir, f"{name}_countryside.json")
    rows = []
    if os.path.exists(cpath):
        with open(cpath, encoding="utf-8") as fh:
            rows = json.load(fh).get("tiles", [])
    rows = [r for r in rows if not str(r[4]).startswith("vegetation_farm_01_")]     # ours from a run before
    ground, inp = paint(map_dir)
    label, crops = inp["label"], inp["crops"]
    H, W = label.shape
    taken = np.zeros((H, W), bool)
    for x, y, *_r in rows:
        if 0 <= x < W and 0 <= y < H:
            taken[y, x] = True
    for x, y, _side in inp["gateways"]:
        taken[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
    blocked = inp["blocked"].copy()
    pp = os.path.join(map_dir, f"{name}_plots.npz")
    if os.path.exists(pp):
        with np.load(pp) as z:
            for key in ("plot", "street", "drive", "path"):
                if key in z.files:
                    a = z[key][:H, :W] > 0
                    blocked[:a.shape[0], :a.shape[1]] |= a
    tally = Counter()
    # 1. standing corn
    up = {k for k, (oid, _lu, code, floor) in crops.items() if floor in CORN_FLOORS and standing(code, oid)}
    tally["cereal fields"] = sum(1 for _k, (_o, _l, _c, f) in crops.items() if f in CORN_FLOORS)
    tally["standing fields"] = len(up)
    sq = corn_squares(ground, label, up, taken | blocked) if up else np.zeros((H, W), bool)
    ys, xs = np.nonzero(sq)
    idx = corn_tile(xs, ys)
    corn = [[int(x), int(y), 0, CORN_LAYER, CORN_TILES[int(i)]] for x, y, i in zip(xs, ys, idx)]
    tally["corn squares"] = len(corn)
    before = len(rows)
    rows = [r for r in rows if not (r[4] in BALES and 0 <= r[0] < W and 0 <= r[1] < H and label[r[1], r[0]] in up)]
    tally["bales off standing fields"] = before - len(rows)
    with open(cpath, "w", encoding="utf-8") as fh:
        json.dump({"tiles": rows + corn}, fh)
    per_cell = Counter((x // CELL, y // CELL) for x, y, *_r in corn)
    tally["corn per cell (most)"] = max(per_cell.values(), default=0)
    # 2. animals
    zones = ranch_zones(ground, label, crops, ~(blocked | taken), mpt)
    with open(os.path.join(map_dir, f"{name}_ranch.json"), "w", encoding="utf-8") as fh:
        json.dump({"source": "field_life (CROME grassland / OSM meadow)", "zones": zones}, fh, indent=1)
    tally["grass fields with stock"] = len({z["field"] for z in zones})
    for z in zones:
        tally[f"zones {z['name']}"] += 1
    return dict(tally)


# --- after the surfaces step: the corn off any square that is not crop on the finished ground ----------

def prune_tbx(text: str, origin: tuple[int, int], keep) -> tuple[str, int]:
    """A countryside lot (knoxbuild/structures.render_tiles_tbx) with each corn sprite on its ground
    floor's CORN_LAYER taken off where keep(x, y) - map squares, the lot at `origin` - is False;
    (the lot, how many taken off)."""
    import re
    user = text.split("<user_tiles>", 1)[1].split("</user_tiles>", 1)[0] if "<user_tiles>" in text else ""
    names = re.findall(r'<tile tile="([^"]*)"/>', user)
    corn = {i + 1 for i, n in enumerate(names) if n in CORN_TILES}
    head = f'<tiles layer="{CORN_LAYER}">'
    a = text.find(head)
    if not corn or a < 0 or a > text.find("</floor>"):
        return text, 0
    b = text.index("</tiles>", a)
    rows = text[a + len(head):b].strip("\n").split("\n")
    gone = 0
    for y, row in enumerate(rows):
        vals = row.rstrip(",").split(",")
        for x, v in enumerate(vals):
            if int(v) in corn and not keep(origin[0] + x, origin[1] + y):
                vals[x] = "0"
                gone += 1
        rows[y] = ",".join(vals) + ("," if row.endswith(",") else "")
    return text[:a + len(head)] + "\n" + "\n".join(rows) + "\n" + text[b:], gone


def prune(map_dir: str) -> int:
    """Every countryside lot Build wrote (<map>_countryside_<cx>_<cy>.tbx, where the .pzw places it)
    with its corn kept only on the finished ground's crop floor (<map>.bmp as the surfaces step left
    it: Build's yards and the field edges it moves shift the margins and tramlines); how many off."""
    import re
    name = os.path.basename(os.path.normpath(map_dir))
    pzw = os.path.join(map_dir, f"{name}.pzw")
    bmp = os.path.join(map_dir, f"{name}.bmp")
    if not (os.path.exists(pzw) and os.path.exists(bmp)):
        return 0
    crop = _is(np.array(Image.open(bmp).convert("RGB")), [C.FIELD_COLOURS[n] for n in CORN_FLOORS])
    H, W = crop.shape
    keep = lambda x, y: 0 <= x < W and 0 <= y < H and bool(crop[y, x])  # noqa: E731
    gone, cell = 0, (0, 0)
    for line in open(pzw, encoding="utf-8", errors="replace"):
        m = re.search(r'<cell x="(-?\d+)" y="(-?\d+)"', line)
        if m:
            cell = (int(m.group(1)), int(m.group(2)))
            continue
        m = re.search(r'<lot x="(\d+)" y="(\d+)".*map="(buildings/' + re.escape(name) + r'_countryside_[^"]+\.tbx)"', line)
        if not m:
            continue
        path = os.path.join(map_dir, *m.group(3).split("/"))
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        new, n = prune_tbx(text, (cell[0] * CELL + int(m.group(1)), cell[1] * CELL + int(m.group(2))), keep)
        if n:
            with open(path + ".tmp", "w", encoding="utf-8") as fh:
                fh.write(new)
            os.replace(path + ".tmp", path)
            gone += n
    return gone


def main() -> int:
    if "--prune" in sys.argv:
        print("field life: corn taken off squares that are not crop on the finished ground:", prune(sys.argv[1]))
        return 0
    t = run(sys.argv[1])
    print("field life:", t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
