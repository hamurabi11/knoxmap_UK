"""The last tidy of the countryside against the finished ground (KnoxMap UK).

    python country_tidy.py <knoxmap map dir> [--dry-run]

Run after the surfaces step (and field_prune): uk_pipeline.py's "country_tidy". Kerbs, the road
graph's passes, Build's yards and the surfaces step pave squares after trees.py and
hedgerows.py have run; the ground layer draws its farm tracks, tramlines and headlands after
Build (streets/country_ground.py). On <map>.bmp as the compile will read it, and the road
graph's own street masks (<map>_roadside.npz: verge, pavement, parking, paved surface):

1. Vegetation (<map>_veg.bmp, which the compile turns into the map's trees, bushes and tufts):
   nothing that grows on a road, pavement, parking bay, track, path or other surfaced square
   (the street's own pieces, red 12 - kerbs, lines, lamps - stay; a grass verge keeps its trees),
   nor a tree on the square beside a track its floor blends onto.
2. Field hedges and stock fence (Build's <map>_fences_<cx>_<cy>.tbx: the countryside_hedges pieces,
   countryside_furniture_uk_01_0-7): none on a
   road, pavement, parking bay, surfaced square or farm track, nor the square beside a track its
   floor blends onto (their gates stay).
3. The countryside's loose tiles (<map>_countryside_<cx>_<cy>.tbx: the hedge foot, troughs,
   waymarkers, corn...): none on those squares either, but a cattle grid (it lies on its track).
4. Street lamps, and Generate's speed signs and hydrants (vegetation colours): only where it is built up - LIT_LEAST of
   Build's buildings (<map>_placements.csv) or more within LIT_REACH squares - and LIT_PAST beyond;
   a country lane in Hampshire is unlit (render review, 2026-11-02).
5. A field hedge cut by 2. down to HEDGE_STUB squares or fewer goes, and a field gate or stile with no
   boundary left on one side of it (user, 2026-11-03: two-square
   stubs either side of a farm track's mouth by the road).
Run twice, the same.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from generator import pz_colors as C  # noqa: E402

CELL = 300
TARMAC = (C.MEDIUM_ASPHALT, C.DARK_ASPHALT, C.DARKEST_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE)
PAVED = (C.PALE_CONCRETE, C.PAVING, C.PAVING_STONE, C.LIGHT_ASPHALT,
         *(getattr(C, n) for n in ("FOOTWAY_TARMAC", "BLOCK_RED", "BLOCK_BUFF", "SETTS", "YORK_STONE") if hasattr(C, n)))
STREET_PIECE_RED = 12                     # vegetation colours with red 12: the street's own pieces
HEDGE_SHEETS = ("countryside_hedges_uk_01_", "countryside_hedges_uk_02_", "countryside_fences_uk_02_",
                *(f"countryside_furniture_uk_01_{i}" for i in range(8)))   # (and the stock fence)
KEEP_ON_TRACK = ("countryside_furniture_uk_01_20", "countryside_furniture_uk_01_21")   # cattle grids
HEDGE_STUB = 6                            # squares: a field hedge left this short or shorter goes too (laid 8+)
WAY_SHEET = "countryside_uk_01_"          # field gates, stiles, kissing gates (knoxbuild UK_WAYS)
LIT_REACH = 60                            # squares: built up is LIT_LEAST buildings within this...
LIT_LEAST = 10                            # (a village or an estate, not a farmyard or a lone house)
LIT_PAST = 8                              # ...and a lamp may stand this far past it
LAMPS = (C.LAMP_N, C.LAMP_E, C.LAMP_S, C.LAMP_W)
# ...and Generate's other town dressing: its American speed signs every so often and hydrants (an
# English lane has neither: Geograph photos round Odiham, 2026-11-03 - a speed sign only where the
# limit changes, furniture.py's from OSM)
TOWN_ONLY = LAMPS + (C.HYDRANT,) + tuple(C.SPEED_SIGNS.values())


def _is(img, colours) -> np.ndarray:
    out = np.zeros(img.shape[:2], bool)
    for c in colours:
        out |= np.all(img == c, axis=-1)
    return out


def masks(map_dir: str, name: str, ground: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(no hedge piece here, no loose tile here, nothing grows here) on the finished ground."""
    H, W = ground.shape[:2]
    track = _is(ground, set(getattr(C, "TWIN_COLOURS", {}).values()) | set(getattr(C, "TRACK2_COLOURS", {}).values())
                | set(getattr(C, "CORNER_COLOURS", {}).values()))
    street = _is(ground, TARMAC + PAVED)
    rs = os.path.join(map_dir, f"{name}_roadside.npz")
    if os.path.exists(rs):
        with np.load(rs) as z:
            for k in ("pavement", "parking", "surface"):
                if k in z.files:
                    a = z[k][:H, :W].astype(bool)
                    street[:a.shape[0], :a.shape[1]] |= a
    bare = street | track | _is(ground, (C.DIRT, C.WATER))   # paths and the track DIRT left, water
    from scipy import ndimage
    # no hedge on a track, nor on the squares its floor blends onto (its soft edge, a square out)
    near_track = ndimage.binary_dilation(track, iterations=1)
    hedge_off = street | near_track
    return hedge_off, street | track, bare, near_track, street


def lots(map_dir: str, name: str, kind: str):
    """(path, its map origin) of each lot of this kind (<map>_<kind>_<cx>_<cy>.tbx) the .pzw places."""
    pzw = os.path.join(map_dir, f"{name}.pzw")
    cell = (0, 0)
    for line in open(pzw, encoding="utf-8", errors="replace"):
        m = re.search(r'<cell x="(-?\d+)" y="(-?\d+)"', line)
        if m:
            cell = (int(m.group(1)), int(m.group(2)))
            continue
        m = re.search(r'<lot x="(-?\d+)" y="(-?\d+)".*map="(buildings/' + re.escape(name) + "_" + kind
                      + r'_[^"]+\.tbx)"', line)
        if m:
            path = os.path.join(map_dir, *m.group(3).split("/"))
            if os.path.exists(path):
                yield path, (cell[0] * CELL + int(m.group(1)), cell[1] * CELL + int(m.group(2)))


def stock_for(tile: str) -> str | None:
    """The stock fence piece standing for a field hedge's piece (the same edge, or the same cut of
    an angled run); None for a post (nothing left to close)."""
    k = int(tile.rsplit("_", 1)[1])
    if tile.startswith("countryside_hedges_uk_01_"):
        k %= 16
        return ("countryside_furniture_uk_01_0" if k in (0, 1, 6, 8) else "countryside_furniture_uk_01_2"
                if k in (2, 3, 7, 9) else "countryside_furniture_uk_01_4" if k == 4 else None)
    if tile.startswith("countryside_hedges_uk_02_"):
        return f"countryside_fences_uk_02_{k % 24}"
    return None


def tidy_fences(text: str, origin, off, off_stock=None) -> tuple[str, int]:
    """A fence lot without its field hedge pieces where off(x, y), and its stock fence where
    off_stock(x, y) (off when not given: the stock fence rings a field one square off a track or
    path, on the squares a track's floor blends onto - it stays there). A hedge piece taken off
    where the stock fence may stand (beside a track, not on the street) becomes the stock fence:
    the edge stays closed (review 2026-11-01: a stocked field's ring along its hedge leaked where
    the hedge went)."""
    off_stock = off_stock or off
    names = re.findall(r'<furniture(?: layer="\w+")?>\s*<entry orient="W">\s*<tile x="0" y="0" name="([^"]+)"', text)
    gone = 0
    added: dict = {}                                   # new tile -> its furniture index

    def index_of(tile):
        if tile in names:
            return names.index(tile)
        if tile not in added:
            added[tile] = len(names) + len(added)
        return added[tile]

    def keep(m):
        nonlocal gone
        i, x, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if names[i].startswith(HEDGE_SHEETS[:2]) and off(origin[0] + x, origin[1] + y) and \
                not off_stock(origin[0] + x, origin[1] + y) and stock_for(names[i]):
            gone += 1
            return m.group(0).replace(f'FurnitureTiles="{i}"', f'FurnitureTiles="{index_of(stock_for(names[i]))}"')
        stock = names[i].startswith(HEDGE_SHEETS[2]) or names[i] in HEDGE_SHEETS[3:]
        if (names[i].startswith(HEDGE_SHEETS[:2]) and off(origin[0] + x, origin[1] + y)) or \
                (stock and off_stock(origin[0] + x, origin[1] + y)):
            gone += 1
            return ""
        return m.group(0)
    new = re.sub(r'[ \t]*<object type="furniture" FurnitureTiles="(\d+)" orient="W" x="(\d+)" y="(\d+)"/>\n?', keep, text)
    if added:
        blocks = []
        for tile in sorted(added, key=added.get):
            layer = ' layer="Walls"' if int(tile.rsplit("_", 1)[1]) % 24 >= 16 and tile.startswith("countryside_fences_uk_02_") else ""
            blocks.append(f' <furniture{layer}>' + "".join(
                f'\n  <entry orient="{o}">\n   <tile x="0" y="0" name="{tile}"/>\n  </entry>' for o in "WNES") + "\n </furniture>")
        at = new.index(" <used_tiles>")
        new = new[:at] + "\n".join(blocks) + "\n" + new[at:]
        total = len(names) + len(added)
        new = re.sub(r"<used_furniture>[^<]*</used_furniture>",
                     "<used_furniture>" + " ".join(str(i) for i in range(total)) + "</used_furniture>", new, count=1)
    return new, gone


def drop_stubs(text: str) -> tuple[str, int]:
    """A fence lot without its field hedge pieces in a stub: HEDGE_STUB squares or fewer joined
    (corner to corner too), what 2. left of a hedge cut by a track or the street."""
    names = re.findall(r'<furniture(?: layer="\w+")?>\s*<entry orient="W">\s*<tile x="0" y="0" name="([^"]+)"', text)
    obj = re.compile(r'[ \t]*<object type="furniture" FurnitureTiles="(\d+)" orient="W" x="(\d+)" y="(\d+)"/>\n?')
    found = [(names[int(i)], (int(x), int(y))) for i, x, y in obj.findall(text) if int(i) < len(names)]
    hedge = {sq for n, sq in found if n.startswith(HEDGE_SHEETS[:2])}
    stub, seen = set(), set()
    for sq in hedge:
        if sq in seen:
            continue
        comp, todo = [], [sq]
        seen.add(sq)
        while todo:
            x, y = todo.pop()
            comp.append((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    q = (x + dx, y + dy)
                    if q in hedge and q not in seen:
                        seen.add(q)
                        todo.append(q)
        if len(comp) <= HEDGE_STUB:
            stub.update(comp)
    # a field gate or stile (knoxbuild UK_WAYS: even pieces on a W edge, odd on an N edge) with no
    # boundary left on one side of it along its edge: the gateway stands open
    bound = {sq for n, sq in found if not n.startswith(WAY_SHEET)} - stub
    loose = set()
    for n, (x, y) in found:
        if n.startswith(WAY_SHEET):
            along = ((x, y - 1), (x, y + 1)) if int(n.rsplit("_", 1)[1]) % 2 == 0 else ((x - 1, y), (x + 1, y))
            if not all(a in bound for a in along):
                loose.add((x, y))
    if not stub and not loose:
        return text, 0
    gone = 0

    def keep(m):
        nonlocal gone
        n, sq = names[int(m.group(1))], (int(m.group(2)), int(m.group(3)))
        if (n.startswith(HEDGE_SHEETS[:2]) and sq in stub) or (n.startswith(WAY_SHEET) and sq in loose):
            gone += 1
            return ""
        return m.group(0)
    return obj.sub(keep, text), gone


def tidy_tiles(text: str, origin, off) -> tuple[str, int]:
    """A tile-only lot (structures.render_tiles_tbx) with every user tile taken off where off(x, y),
    but those KEEP_ON_TRACK."""
    user = text.split("<user_tiles>", 1)[1].split("</user_tiles>", 1)[0] if "<user_tiles>" in text else ""
    names = re.findall(r'<tile tile="([^"]*)"/>', user)
    keep_ids = {i + 1 for i, n in enumerate(names) if n in KEEP_ON_TRACK}
    gone = 0

    def grid(m):
        nonlocal gone
        rows = m.group(2).strip("\n").split("\n")
        for y, row in enumerate(rows):
            vals = row.rstrip(",").split(",")
            for x, v in enumerate(vals):
                if v not in ("0", "") and int(v) not in keep_ids and off(origin[0] + x, origin[1] + y):
                    vals[x] = "0"
                    gone += 1
            rows[y] = ",".join(vals) + ("," if row.endswith(",") else "")
        return m.group(1) + "\n" + "\n".join(rows) + "\n</tiles>"
    new = re.sub(r'(<tiles layer="[^"]+">)(.*?)</tiles>', grid, text, flags=re.S)
    return new, gone


def lit(map_dir: str, name: str, H: int, W: int) -> np.ndarray | None:
    """Where a street lamp may stand (4.): built up, and LIT_PAST beyond; None without Build's
    placements."""
    import csv
    from scipy import ndimage
    p = os.path.join(map_dir, f"{name}_placements.csv")
    if not os.path.exists(p):
        return None
    n = np.zeros((H, W), np.float32)
    with open(p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            x = int(r["tile_x"]) + int(r["width"]) // 2
            y = int(r["tile_y"]) + int(r["height"]) // 2
            if 0 <= x < W and 0 <= y < H:
                n[y, x] += 1
    side = 2 * LIT_REACH + 1
    built = ndimage.uniform_filter(n, side, mode="constant") * side * side >= LIT_LEAST - 0.5
    return ndimage.binary_dilation(built, iterations=LIT_PAST)


def run(map_dir: str, dry: bool = False) -> dict:
    name = os.path.basename(os.path.normpath(map_dir))
    bmp = os.path.join(map_dir, f"{name}.bmp")
    if not os.path.exists(bmp) or not os.path.exists(os.path.join(map_dir, f"{name}.pzw")):
        return {}
    ground = np.array(Image.open(bmp).convert("RGB"))
    H, W = ground.shape[:2]
    hedge_off, tile_off, bare, near_track, street_only = masks(map_dir, name, ground)
    offs = {"fences": lambda x, y: 0 <= x < W and 0 <= y < H and bool(hedge_off[y, x]),
            "countryside": lambda x, y: 0 <= x < W and 0 <= y < H and bool(tile_off[y, x])}
    tally = {"vegetation": 0, "hedge pieces": 0, "loose tiles": 0, "street lamps": 0, "hedge stubs": 0}
    vp = os.path.join(map_dir, f"{name}_veg.bmp")
    if os.path.exists(vp):
        veg = np.array(Image.open(vp).convert("RGB"))
        sub = veg[:H, :W]
        grows = (sub.max(axis=2) > 0) & (sub[..., 0] != STREET_PIECE_RED)
        tree = (sub[..., 0] >= 64) & (sub[..., 2] == 0) & (sub[..., 0] != STREET_PIECE_RED)
        # a tree on a track, or beside it on the squares its floor blends onto (a track square under
        # a tree stays grass in the ground layer: the tree stood in a hole in its track)
        gone = grows & bare[:sub.shape[0], :sub.shape[1]] | tree & near_track[:sub.shape[0], :sub.shape[1]]
        tally["vegetation"] = int(gone.sum())
        lamps_ok = lit(map_dir, name, *sub.shape[:2])
        if lamps_ok is not None:
            dark = _is(sub, TOWN_ONLY) & ~lamps_ok
            tally["street lamps"] = int(dark.sum())
            gone |= dark
        if gone.any() and not dry:
            sub[gone] = C.VEG_NOTHING
            Image.fromarray(veg).save(vp + ".tmp.bmp", format="BMP")
            os.replace(vp + ".tmp.bmp", vp)
    for kind, fn, key in (("fences", tidy_fences, "hedge pieces"), ("countryside", tidy_tiles, "loose tiles")):
        for path, origin in lots(map_dir, name, kind):
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            # (a stock fence stands on a track square's edge where a stocked field's ring meets its lane:
            # only the street takes it off)
            new, n = fn(text, origin, offs[kind], lambda x, y: 0 <= x < W and 0 <= y < H and bool(street_only[y, x]))                 if kind == "fences" else fn(text, origin, offs[kind])
            if kind == "fences":
                new, n_stub = drop_stubs(new)
                tally["hedge stubs"] += n_stub
                n += n_stub
            if n:
                tally[key] += n
                if not dry:
                    with open(path + ".tmp", "w", encoding="utf-8") as fh:
                        fh.write(new)
                    os.replace(path + ".tmp", path)
    return tally


def main() -> int:
    print("country tidy (taken off the finished ground's road, pavement, parking, tracks):",
          run(sys.argv[1], "--dry-run" in sys.argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
