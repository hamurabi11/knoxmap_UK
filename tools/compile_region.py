"""KnoxMap UK: compile maps cut from one region's warp together (Building_types/src/area/cut_maps.py;
Mapping LOG 2026-11-02 #C10).

    python tools/compile_region.py output/<map> output/<map> ... [--workers N]

A map's cells are 300 tiles and the game's lot cells 256, so where two maps cut from one warp
meet, a lot cell holds both: each map compiled alone writes it (its own squares, the other's
left empty: tools/map_source.py) and, with both mods on, the game loads one of the two files - a
strip of up to 255 tiles goes missing. Here every map's cell sources are made as for its own
compile, every cell given its zombie intensity chunk by chunk from the map that holds the chunk
(as knoxlots works it out from a map's spawn picture: the floored mean over the chunk's 8 x 8
tiles, a pixel to 10 x 10, outside the picture 0), the cells two or more maps reach merged into
one (squares from the map that has them, names joined, rooms and buildings one list), all
compiled by knoxlots at once, and each map's `lots` given its own cells - a shared cell only to
the first map named, so no two mods ship the same file. The maps' world cells must be on one
grid (cut_maps.py's), even both ways. Maps cut with an overlap (each built a cell past its east
and south edges) give each square to one map (Ownership: half a cell into the shared strip,
bent round buildings so none is cut); rooms and buildings go with the squares.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from knoxbuild import bitmaps  # noqa: E402
from knoxbuild.kcell import NONE, SIDE, cell_source  # noqa: E402
from tools.map_source import make_map_source, map_origin  # noqa: E402

CHUNK, PIXEL, CHUNKS = 8, 10, 32           # knoxlots spawn.rs


# ---- a .kcell read back (knoxbuild/kcell.py writes it) -------------------------------------------

class KCell:
    def __init__(self, data: bytes):
        self.data = data
        o = 4
        # min_z and a room's z signed: basements (knoxbuild/kcell.py, upstream 1.8)
        _ver, self.cx, self.cy, self.min_z, self.nlev = struct.unpack_from("<3IiI", data, o)
        o += 20
        (n,) = struct.unpack_from("<I", data, o)
        o += 4
        self.names = []
        for _ in range(n):
            (ln,) = struct.unpack_from("<H", data, o)
            self.names.append(data[o + 2:o + 2 + ln].decode("utf-8"))
            o += 2 + ln
        (n,) = struct.unpack_from("<I", data, o)
        o += 4
        self.rooms = []
        for _ in range(n):
            (ln,) = struct.unpack_from("<H", data, o)
            name = data[o + 2:o + 2 + ln].decode("utf-8")
            o += 2 + ln
            z, nr = struct.unpack_from("<iI", data, o)
            o += 8
            rects = [struct.unpack_from("<4I", data, o + 16 * k) for k in range(nr)]
            o += 16 * nr
            (no,) = struct.unpack_from("<I", data, o)
            o += 4
            objs = [struct.unpack_from("<3I", data, o + 12 * k) for k in range(no)]
            o += 12 * no
            self.rooms.append((name, z, rects, objs))
        (n,) = struct.unpack_from("<I", data, o)
        o += 4
        self.buildings = []
        for _ in range(n):
            (ln,) = struct.unpack_from("<I", data, o)
            self.buildings.append(list(struct.unpack_from(f"<{ln}I", data, o + 4)))
            o += 4 + 4 * ln
        self.zombie = data[o + 1:o + 1 + 1024] if data[o] else None
        o += 1 + (1024 if data[o] else 0)
        self.squares_at = o

    def stacks(self) -> dict:
        """{(x, y, z): [tile names]} of every square with tiles (z absolute)."""
        w = np.frombuffer(self.data, "<u4", offset=self.squares_at)
        out, i = {}, 0
        for lv in range(self.nlev):
            s = 0
            while s < SIDE * SIDE:
                if w[i] == NONE:
                    s += int(w[i + 1])
                    i += 2
                    continue
                k = int(w[i]) - 1
                out[(s % SIDE, s // SIDE, self.min_z + lv)] = [self.names[t] for t in w[i + 2:i + 2 + k]]
                i += 2 + k
                s += 1
        return out

    def with_zombie(self, zombie: bytes) -> bytes:
        """The same cell with these intensity bytes (its squares copied as they are)."""
        head = self.data[:self.squares_at - (1 + (1024 if self.zombie else 0))]
        return head + b"\x01" + zombie + self.data[self.squares_at:]


OBJECT_REACH = 2           # squares: a multi-tile object's pieces are this close to each other (3 x 3 at most)
_MULTI: dict | None = None


def multi_tile_keys() -> dict:
    """{sprite: object key} for every multi-tile sprite (one with SpriteGridPos) in the game's
    tile definitions and the installed mods': the pieces of one object share the key (sheet,
    CustomName, GroupName, Facing - as Building_types/src/checks/multitile_check.py keys them)."""
    global _MULTI
    if _MULTI is None:
        from tools.lotcheck import read_tdef_props, tiledef_paths
        _MULTI = {}
        for path in tiledef_paths():
            try:
                tiles = read_tdef_props(path)
            except Exception:                      # noqa: BLE001 - an odd mod's file
                continue
            for name, d in tiles.items():
                if "SpriteGridPos" in d:
                    sheet = name.rsplit("_", 1)[0]
                    _MULTI.setdefault(name, f"{sheet}|{d.get('CustomName', '')}|{d.get('GroupName', '')}|"
                                            f"{d.get('Facing', '')}")
    return _MULTI


def _pieces(stack: dict, keys: dict) -> dict:
    """{(x, y, z): {object keys}} of the squares in a stack {(x, y, z): tiles} with multi-tile parts."""
    out = {}
    for sq, tiles in stack.items():
        ks = {keys[t] for t in tiles if t in keys}
        if ks:
            out[sq] = ks
    return out


def _near(sq, reach=OBJECT_REACH):
    x, y, z = sq
    for dz in (-1, 0, 1):
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                if dx or dy or dz:
                    yield (x + dx, y + dy, z + dz)


def whole_objects(stacks: dict, own_at, keys: dict) -> dict:
    """Where the line between two maps cuts a multi-tile object - a garden table, a bench, a bin
    near no building (Ownership bends round buildings only), whose halves each map placed a
    square or two apart (multitile_check, 2026-11-15) - the squares of the object's other pieces
    go with the square the line gave it: {(x, y): map index}. stacks: {map index: {(x, y, z):
    tiles}}, own_at(x, y) -> map index. A square once moved stays, so two objects never pull one
    square back and forth."""
    moved = {}
    for k in sorted(stacks):
        st = stacks[k]
        parts = _pieces(st, keys)
        for sq, ks in sorted(parts.items()):
            if moved.get(sq[:2], own_at(*sq[:2])) != k:
                continue
            todo, seen = [sq], {sq}
            while todo:                            # the object: its pieces, square to square
                cur = todo.pop()
                for nb in _near(cur):
                    if nb in seen or not (parts.get(nb, set()) & ks):
                        continue
                    seen.add(nb)
                    todo.append(nb)
                    xy = nb[:2]
                    if xy not in moved and own_at(*xy) != k:
                        moved[xy] = k
    return moved


def lone_parts(st: dict, keys: dict) -> list:
    """[(square, tile)] multi-tile parts with no other piece of their object near them - one
    map's own half object (a bin a wall was laid over), which the game cannot remove. Parts by
    the cell's edge are left: their other pieces may be in the next cell."""
    out = []
    lo, hi = OBJECT_REACH, SIDE - 1 - OBJECT_REACH
    for sq, tiles in st.items():
        if not (lo <= sq[0] <= hi and lo <= sq[1] <= hi):
            continue
        for t in tiles:
            key = keys.get(t)
            if key is None:
                continue
            if any(u != t and keys.get(u) == key for u in tiles):
                continue
            if not any(u != t and keys.get(u) == key for nb in _near(sq) for u in st.get(nb, ())):
                out.append((sq, t))
    return out


def merged(cells: list, zombie: bytes, own) -> bytes:
    """One cell from several maps' versions of it, [(map index, KCell)]: each square from the map
    that owns it (own(world x, world y) -> map index, Ownership) - a multi-tile object the line
    cuts whole from one map, a part left with no other piece dropped - each map's rooms and
    buildings kept where it owns most of the room's squares."""
    keys = multi_tile_keys()
    bx, by = cells[0][1].cx * SIDE, cells[0][1].cy * SIDE
    stacks = {k: c.stacks() for k, c in cells}
    moved = whole_objects(stacks, lambda x, y: own(bx + x, by + y), keys)
    merged.moved += len(moved)

    def own_here(wx, wy):
        return moved.get((wx - bx, wy - by), own(wx, wy))
    st = {}
    for k, c in cells:
        for (x, y, z), tiles in stacks[k].items():
            if own_here(bx + x, by + y) != k:
                continue
            if (x, y, z) in st:
                merged.clashes += 1
            st.setdefault((x, y, z), tiles)
    for sq, t in lone_parts(st, keys):
        st[sq] = [u for u in st[sq] if u != t]
        merged.dropped += 1
    st = {sq: tiles for sq, tiles in st.items() if tiles}
    names, index = [], {}
    zs = [z for _x, _y, z in st] or [0]
    min_z, nlev = min(zs), max(zs) - min(zs) + 1
    depth = max((len(t) for t in st.values()), default=1)
    levels = [[np.zeros((SIDE, SIDE), np.int64) for _ in range(depth)] for _ in range(nlev)]
    for (x, y, z), tiles in st.items():
        for k, t in enumerate(tiles):
            i = index.get(t)
            if i is None:
                i = index[t] = len(names) + 1
                names.append(t)
            levels[z - min_z][k][y, x] = i
    rooms, buildings = [], []
    for k, c in cells:
        keep = {}
        for i, (name, z, rects, objs) in enumerate(c.rooms):
            sq = [(bx + x + dx, by + y + dy) for x, y, w, h in rects for dx in range(w) for dy in range(h)]
            if sq and sum(own_here(*t) == k for t in sq) * 2 > len(sq):
                keep[i] = len(rooms)
                rooms.append((name, z, rects, objs))
        for b in c.buildings:
            kept = [keep[r] for r in b if r in keep]
            if kept:
                buildings.append(kept)
    return cell_source(cells[0][1].cx, cells[0][1].cy, names, levels, min_z=min_z, rooms=rooms,
                       buildings=buildings, zombie=zombie)


merged.clashes = 0                               # squares two maps both had (none expected)
merged.moved = 0                                 # squares moved to keep a multi-tile object whole
merged.dropped = 0                               # multi-tile parts left with no other piece


# ---- zombie intensity, chunk by chunk from the map that holds it ---------------------------------

def grey_picture(project: Path):
    p = project / f"{project.name}_ZombieSpawnMap.bmp"
    if not p.exists():
        return None
    rgb = np.asarray(Image.open(p).convert("RGB")).astype(np.uint32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    same = (r == g) & (g == b)
    return np.where(same, r, (r * 299 + g * 587 + b * 114) // 1000).astype(np.uint32)


def zombie_bytes(cx: int, cy: int, maps: list, own=None) -> bytes:
    """The cell's 1024 intensity bytes (x-major), each chunk from the map that owns it (own), else
    whose rectangle holds it (maps: (origin x, origin y, width, height, grey picture, index))."""
    out = bytearray(1024)
    for ux in range(CHUNKS):
        for uy in range(CHUNKS):
            wx, wy = cx * SIDE + ux * CHUNK, cy * SIDE + uy * CHUNK      # the chunk's world tile
            who = own(wx + CHUNK // 2, wy + CHUNK // 2) if own else -1
            for ox, oy, w, h, pic, k in maps:
                lx, ly = wx - ox, wy - oy
                if who >= 0 and k != who:
                    continue
                if 0 <= lx < w and 0 <= ly < h:
                    if pic is not None:
                        tx = np.arange(lx, lx + CHUNK) // PIXEL
                        ty = np.arange(ly, ly + CHUNK) // PIXEL
                        ok_x, ok_y = tx < pic.shape[1], ty < pic.shape[0]
                        vals = pic[np.ix_(np.where(ok_y, ty, 0), np.where(ok_x, tx, 0))]
                        vals = vals * np.outer(ok_y, ok_x)
                        out[ux * CHUNKS + uy] = int(vals.sum() // (CHUNK * CHUNK))
                    break
    return bytes(out)


HALF = 150                 # tiles: a shared strip's dividing line, half a cell into it
MARGIN = 3                 # tiles round a building that go with it


class Ownership:
    """Which map each world tile is taken from. A map is built one cell past its east and south
    edges (cut_maps.py --overlap), so where two meet both build a strip; the line between them
    runs half a cell into the strip, bent round every building of either map that crosses it -
    the building and MARGIN round it to the map with most of it there - until none is cut."""

    def __init__(self, maps):
        self.maps = maps                       # dicts: built (x0, y0, x1, y1), nominal (...), lots
        self.x0 = min(m["built"][0] for m in maps)
        self.y0 = min(m["built"][1] for m in maps)
        x1 = max(m["built"][2] for m in maps)
        y1 = max(m["built"][3] for m in maps)
        ys, xs = np.mgrid[self.y0:y1, self.x0:x1]

        def inside(r):
            return (xs >= r[0]) & (xs < r[2]) & (ys >= r[1]) & (ys < r[3])

        built = np.stack([inside(m["built"]) for m in maps])
        nominal = np.stack([inside(m["nominal"]) for m in maps])
        own = np.where(nominal.any(0), nominal.argmax(0),
                       np.where(built.any(0), built.argmax(0), -1)).astype(np.int16)
        # the first half cell of a map's west and north sides to the neighbour that built it too
        for k, m in enumerate(maps):
            nx0, ny0 = m["nominal"][0], m["nominal"][1]
            for j, o in enumerate(maps):
                if j == k:
                    continue
                if o["nominal"][2] == nx0:                     # o is k's west neighbour
                    own[(own == k) & (xs < nx0 + HALF) & built[j]] = j
                if o["nominal"][3] == ny0:                     # o is k's north neighbour
                    own[(own == k) & (ys < ny0 + HALF) & built[j]] = j
        self.built, self.own = built, own
        self._bend()

    def _groups(self) -> list:
        """The buildings as [(member map indices, [boxes with MARGIN, in own's squares])]: lots whose
        margins meet are one - the same building from two maps (their lots a square or two apart)
        and a terrace's units - bent as one, or each pulled the line its own way."""
        H, W = self.own.shape
        boxes = []                                   # (map, x0, y0, x1, y1) in world squares
        for k, m in enumerate(self.maps):
            boxes += [(k, *lot) for lot in m["lots"]]
        parent = list(range(len(boxes)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        order = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
        reach = 2 * MARGIN
        for n, i in enumerate(order):                # sweep along x: lots whose margins meet
            _k, x0, y0, x1, y1 = boxes[i]
            for j in order[n + 1:]:
                if boxes[j][1] >= x1 + reach:
                    break
                _kj, u0, v0, u1, v1 = boxes[j]
                if u0 < x1 + reach and v0 < y1 + reach and x0 < u1 + reach and y0 < v1 + reach:
                    parent[root(i)] = root(j)
        groups: dict = {}
        for i, (k, x0, y0, x1, y1) in enumerate(boxes):
            a, b = max(0, x0 - MARGIN - self.x0), min(W, x1 + MARGIN - self.x0)
            c, d = max(0, y0 - MARGIN - self.y0), min(H, y1 + MARGIN - self.y0)
            if a < b and c < d:
                g = groups.setdefault(root(i), (set(), []))
                g[0].add(k)
                g[1].append((a, b, c, d))
        return list(groups.values())

    def _bend(self):
        """One pass, the biggest building first: one that the line cuts goes whole (its lots and
        MARGIN) to the map that built it holding most of it, but for squares a bigger one already
        took (a building's margin and its neighbour's meet; bent in rounds, two neighbours given to
        different maps took those squares back and forth for ever)."""
        own, built = self.own, self.built
        taken = np.zeros(own.shape, bool)
        groups = sorted(self._groups(), key=lambda g: -sum((b - a) * (d - c) for a, b, c, d in g[1]))
        self.rounds = 0
        for members, boxes in groups:
            vals = np.concatenate([own[c:d, a:b].ravel() for a, b, c, d in boxes])
            if np.isin(vals, list(members)).any() and not (vals == vals[0]).all():
                u, counts = np.unique(vals, return_counts=True)
                held = {int(v): int(n) for v, n in zip(u, counts)}
                # A map that built all of it, wherever any map did: given to one that stops part
                # way (a building or basement across its built edge), the rest came from the
                # other map's own version of that ground - half beds and shelves along the line
                # (multitile_check, 2026-11-10). The one holding most of it among those.
                whole = [k for k in members
                         if all((built[k][c:d, a:b] | ~built[:, c:d, a:b].any(0)).all()
                                for a, b, c, d in boxes)]
                win = max(whole or [k for k in members if k in held], key=lambda k: held.get(k, 0))
                for a, b, c, d in boxes:
                    o = own[c:d, a:b]
                    sel = (o != win) & built[win][c:d, a:b] & ~taken[c:d, a:b]
                    o[sel] = win
                self.rounds += 1
            for a, b, c, d in boxes:
                taken[c:d, a:b] = True

    def __call__(self, x, y) -> int:
        if self.x0 <= x < self.x0 + self.own.shape[1] and self.y0 <= y < self.y0 + self.own.shape[0]:
            return int(self.own[y - self.y0, x - self.x0])
        return -1


def map_record(p: Path) -> dict:
    """A map's built and nominal rectangles and its building lots, world tiles."""
    import csv
    import json as _json
    ox, oy = map_origin(str(p), chunked=True)
    w, h = bitmaps._bmp_header(str(p / f"{p.name}.bmp"))[:2]
    info = _json.load(open(p / f"{p.name}_info.json", encoding="utf-8"))
    warp = info.get("warp") or {}
    nom = warp.get("nominal")
    nw, nh = ((nom[2] - nom[0]) * 300, (nom[3] - nom[1]) * 300) if nom else (w, h)
    lots = []
    csv_path = p / f"{p.name}_placements.csv"
    if csv_path.exists():
        for r in csv.DictReader(open(csv_path, encoding="utf-8")):
            x, y = ox + int(r["tile_x"]), oy + int(r["tile_y"])
            lots.append((x, y, x + int(r["width"]), y + int(r["height"])))
    # Basements (upstream 1.8): lots of their own below ground, an installation's under its
    # whole site, past its building - the line goes round them too, or a basement near a seam
    # kept half of each two-square shelf (multitile_check, 2026-11-10).
    pzw = p / f"{p.name}.pzw"
    if pzw.exists():
        import re
        cell = (0, 0)
        for line in open(pzw, encoding="utf-8"):
            m = re.search(r'<cell x="(\d+)" y="(\d+)"', line)
            if m:
                cell = (int(m.group(1)), int(m.group(2)))
            m = re.search(r'<lot x="(\d+)" y="(\d+)" level="-\d+" width="(\d+)" height="(\d+)"', line)
            if m:
                x, y = ox + cell[0] * 300 + int(m.group(1)), oy + cell[1] * 300 + int(m.group(2))
                lots.append((x, y, x + int(m.group(3)), y + int(m.group(4))))
    return {"built": (ox, oy, ox + w, oy + h), "nominal": (ox, oy, ox + nw, oy + nh), "lots": lots,
            "pic": grey_picture(p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("projects", nargs="+")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    from tools.compile_map import knoxlots_exe
    exe = knoxlots_exe()
    projects = [Path(p).resolve() for p in a.projects]
    scratch = projects[0].parent / f".region_{uuid.uuid4().hex[:8]}"
    try:
        maps, cells = [], {}                     # cells: (cx, cy) -> [(map index, KCell)]
        records = [map_record(p) for p in projects]
        own = Ownership(records)
        for k, p in enumerate(projects):
            print(f"{p.name}: owns {int((own.own == k).sum())} of the {int(own.built[k].sum())} tiles it built")
        print(f"ownership: {own.rounds} buildings across a line given whole to one map")
        for k, p in enumerate(projects):
            src = scratch / p.name
            make_map_source(str(p), str(src), seams=True, workers=a.workers)
            b = records[k]["built"]
            maps.append((b[0], b[1], b[2] - b[0], b[3] - b[1], records[k]["pic"], k))
            for f in src.glob("cell_*.kcell"):
                c = KCell(f.read_bytes())
                cells.setdefault((c.cx, c.cy), []).append((k, c))
            print(f"{p.name}: {len(list(src.glob('cell_*.kcell')))} cells")
        out_src = scratch / "_src"
        out_src.mkdir()
        shared = 0
        for (cx, cy), got in cells.items():
            z = zombie_bytes(cx, cy, maps, own)
            if len(got) == 1:
                data = got[0][1].with_zombie(z)
            else:
                data = merged(sorted(got, key=lambda t: t[0]), z, own)
                shared += 1
            (out_src / f"cell_{cx}_{cy}.kcell").write_bytes(data)
        ox = min(m[0] for m in maps)
        oy = min(m[1] for m in maps)
        (out_src / "source.txt").write_text(f"format = knoxlots-source 1\norigin_x = {ox}\norigin_y = {oy}\n",
                                           encoding="utf-8")
        print(f"{len(cells)} cells, {shared} shared by two maps or more ({merged.clashes} squares both had); "
              f"{merged.moved} squares moved to keep a multi-tile object whole, {merged.dropped} lone parts "
              f"dropped; compiling")
        out = scratch / "_lots"
        r = subprocess.run([str(exe), "compile", str(out_src), str(out), "--threads",
                            str(a.workers or os.cpu_count() or 1)], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"knoxlots failed: {r.stderr[-2000:]}")
        # each map its own cells; a shared one to the first map named that reaches it
        owner = {key: min(k for k, _c in got) for key, got in cells.items()}
        for k, p in enumerate(projects):
            lots = p / "lots"
            lots.mkdir(exist_ok=True)
            for old in list(lots.glob("*.lotheader")) + list(lots.glob("world_*.lotpack")) + \
                    list(lots.glob("chunkdata_*.bin")):
                old.unlink()
            n = 0
            for (cx, cy), who in owner.items():
                if who != k:
                    continue
                for name in (f"{cx}_{cy}.lotheader", f"world_{cx}_{cy}.lotpack", f"chunkdata_{cx}_{cy}.bin"):
                    if (out / name).exists():
                        shutil.copy2(out / name, lots / name)
                n += 1
            print(f"{p.name}: {n} cells in its lots")
        return 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
