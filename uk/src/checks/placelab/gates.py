"""Garden gates and front paths on a built map, house by house.

    python gates.py [map] [--box x0 y0 x1 y1 name]   -> out/placement_lab/gates.json (+ gates_<name>.png)

For each home's front door (Build's: the first outside door of its .tbx) the shortest walk to the street
(carriageway, bays, verge, pavement as built) that crosses no boundary piece and no building, and how it gets
out of the garden:
  gate      through a gate piece in the boundary
  drive     through a gap in a boundary where the ground is tarmac (a drive: open, as it should be)
  gap       through a gap in a boundary on garden path or grass: a gate missing
  open      no boundary between the door and the street (an open front)
  shut      no way out within REACH squares: a garden walled in
and two flags: detour (the walk is DETOUR times the straight distance to the street, and REACH_SLACK more), and
where the painted front path (paving stone joined to the door) stops: street, drive, footpath, or nowhere
(it ends in the garden or at a boundary).
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter, deque

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import lab

sys.path.insert(0, os.path.join(lab.SRC, "checks"))
import fence_check  # noqa: E402
from generator import pz_colors as C  # noqa: E402
from knoxbuild import population  # noqa: E402
from knoxbuild.yards_uk import _outside_doors  # noqa: E402

REACH = 400
DETOUR, REACH_SLACK = 2.0, 8
HOME_KINDS = {"house", "terrace", "semidetached_house", "detached", "residential", "bungalow"}
NOT_HOMES = {"shed", "garage"}   # Build's kinds that are no one's home
GATE = re.compile(r"fixtures_doors_fences_01_0*(\d+)$")
FIELD_GATE = ("countryside_uk_01_",)


def gate_side(tile):
    m = GATE.match(tile)
    if m:
        return "W" if int(m.group(1)) % 2 == 0 else "N"
    return None


def load(name):
    m_dir = os.path.join(lab.MAPPING, "Knoxmap", "output", name)
    from knoxbuild.fences_uk import STYLES, _tile
    fence_check.STRAIGHT = {}
    for st in STYLES.values():
        for key, sides in (("west1", {"W"}), ("west2", {"W"}), ("north1", {"N"}), ("north2", {"N"}),
                           ("nw", {"W", "N"}), ("west_end", {"W"}), ("west_start", {"W"}),
                           ("north_end", {"N"}), ("north_start", {"N"})):
            if key in st:
                fence_check.STRAIGHT[_tile(st[key])] = sides
    g = np.asarray(Image.open(os.path.join(m_dir, f"{name}.bmp")).convert("RGB"))
    H, W = g.shape[:2]
    wallW = np.zeros((H, W), bool)          # the west edge of (x, y) is a boundary piece
    wallN = np.zeros((H, W), bool)
    gateW = np.zeros((H, W), bool)
    gateN = np.zeros((H, W), bool)
    for (x, y), tiles in fence_check.pieces(m_dir, name).items():
        if not (0 <= x < W and 0 <= y < H):
            continue
        for t in tiles:
            gs = gate_side(t)
            if gs:
                (gateW if gs == "W" else gateN)[y, x] = True
                continue
            for s in fence_check.sides_of(t):
                (wallW if s == "W" else wallN)[y, x] = True
    wallW &= ~gateW
    wallN &= ~gateN
    side = np.load(os.path.join(m_dir, f"{name}_roadside.npz"))
    owner = np.load(os.path.join(m_dir, f"{name}_roadgraph_tiles.npz"))["owner"]
    street = (owner != 0) | side["pavement"] | side["parking"] | side["verge"]
    # any public way counts as the way out: lanes, tracks and footpaths in no plot too (rural homes)
    g_ = np.asarray(Image.open(os.path.join(m_dir, f"{name}.bmp")).convert("RGB"))
    plot_ = np.load(os.path.join(m_dir, f"{name}_plots.npz"))["plot"]
    ways = np.any([np.all(g_ == c, axis=2) for c in (C.DARKEST_ASPHALT, C.DIRT, C.LIGHT_ASPHALT, C.PALE_CONCRETE,
                                                     C.FOOTWAY_TARMAC, C.MEDIUM_ASPHALT)], axis=0)
    street = street | (ways & (plot_ == 0))
    built = np.zeros((H, W), bool)
    for x0, y0, mk, _lv, _k in population.load_footprints(os.path.join(m_dir, f"{name}_footprints.npz")):
        built[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]] |= mk
    # Inside a building's lot, what stands is its .tbx's ground-floor rooms, not the outline: a
    # house Build made smaller than its outline, or a notch in one, leaves outline squares open
    # ground (pale concrete) - a front door onto them was counted walled in (Odiham_cut 569 and
    # 681, 2026-11-15).
    lot_built = np.zeros((H, W), bool)
    in_lot = np.zeros((H, W), bool)
    for r in csv.DictReader(open(os.path.join(m_dir, f"{name}_placements.csv"), encoding="utf-8")):
        grid = _ground_rooms(os.path.join(m_dir, "buildings", r["file"]))
        if grid is None:
            continue
        x0, y0 = int(r["tile_x"]), int(r["tile_y"])
        x1, y1 = min(W, x0 + grid.shape[1]), min(H, y0 + grid.shape[0])
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
            continue
        in_lot[y0:y1, x0:x1] = True
        lot_built[y0:y1, x0:x1] |= grid[:y1 - y0, :x1 - x0]
    built = (built & ~in_lot) | lot_built
    colour = lambda *cs: np.any([np.all(g == c, axis=2) for c in cs], axis=0)
    tarmac = colour(C.DARK_ASPHALT, C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT)
    paving = colour(C.PAVING_STONE)
    footpath = colour(C.PALE_CONCRETE, C.DIRT) & ~street
    homes = []
    # An annex (a home's shed, garage or outbuilding, split off its outline: knox_dwelling "annex",
    # no homes) is reached from its home's garden, not the street: left out (LOG 2026-11-13).
    annex = set()
    bpath = os.path.join(m_dir, f"{name}_buildings.geojson")
    if os.path.exists(bpath):
        feats = json.load(open(bpath, encoding="utf-8"))["features"]
        annex = {i for i, f in enumerate(feats) if f["properties"].get("knox_dwelling") == "annex"}
    for r in csv.DictReader(open(os.path.join(m_dir, f"{name}_placements.csv"), encoding="utf-8")):
        if r["building"] not in HOME_KINDS and r["kind"] not in ("house", "terrace", "flat", "home"):
            continue
        # what Build made a shed or garage is no home, whatever OSM tagged it (Odiham wide: five
        # sheds tagged house or bungalow, in fields and back gardens, counted walled in; 2026-11-14)
        if r["kind"] in NOT_HOMES:
            continue
        num = re.search(r"_(\d+)(?:_\d+)?\.tbx$", r["file"])
        if num and int(num.group(1)) in annex:
            continue
        doors = _outside_doors(os.path.join(m_dir, "buildings", r["file"]))
        if doors:
            homes.append((r["file"], [(int(r["tile_x"]) + ox, int(r["tile_y"]) + oy) for ox, oy, _ix, _iy in doors]))
    return dict(H=H, W=W, wallW=wallW, wallN=wallN, gateW=gateW, gateN=gateN, street=street, built=built,
                tarmac=tarmac, paving=paving, footpath=footpath, homes=homes, ground=g)


def _ground_rooms(tbx_path):
    """A .tbx's first floor's room grid as a bool array (True: a room), or None."""
    try:
        text = open(tbx_path, encoding="utf-8").read()
    except OSError:
        return None
    first = text.split("<floor>", 2)
    m = re.search(r"<rooms>(.*?)</rooms>", first[1], re.S) if len(first) > 1 else None
    if not m:
        return None
    rows = [[int(v) != 0 for v in row.strip().strip(",").split(",")]
            for row in m.group(1).strip().splitlines() if row.strip()]
    return np.array(rows, bool) if rows else None


def boundary_edge(M, x, y, side):
    """An open edge on a boundary line: a piece on the same line one square either way."""
    if side == "W":
        return any(0 <= y + d < M["H"] and M["wallW"][y + d, x] for d in (-1, 1))
    return any(0 <= x + d < M["W"] and M["wallN"][y, x + d] for d in (-1, 1))


def walk(M, sx, sy):
    """The shortest walk out of the door to the street: [(x, y)] or None."""
    H, W = M["H"], M["W"]
    prev = {(sx, sy): None}
    q = deque([(sx, sy, 0)])
    while q:
        x, y, n = q.popleft()
        if M["street"][y, x]:
            out = []
            while (x, y) != (sx, sy):
                out.append((x, y))
                x, y = prev[(x, y)]
            return out[::-1]
        if n >= REACH:
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H) or (nx, ny) in prev or M["built"][ny, nx]:
                continue
            # the edge crossed: west edge of the eastern square, north edge of the southern
            if dx:
                ex = max(x, nx)
                if M["wallW"][y, ex]:
                    continue
            else:
                ey = max(y, ny)
                if M["wallN"][ey, x]:
                    continue
            prev[(nx, ny)] = (x, y)
            q.append((nx, ny, n + 1))
    return None


def how_out(M, sx, sy, route):
    """gate / drive / gap / open, the first boundary crossed on the route, and where."""
    x, y = sx, sy
    for nx, ny in route:
        if nx != x:
            ex, _side = max(x, nx), "W"
            gate, line = M["gateW"][y, ex], boundary_edge(M, ex, y, "W")
            at = (ex, y)
        else:
            ey, _side = max(y, ny), "N"
            gate, line = M["gateN"][ey, x], boundary_edge(M, x, ey, "N")
            at = (x, ey)
        if gate:
            return "gate", at
        if line:
            both_tarmac = M["tarmac"][y, x] and M["tarmac"][ny, nx]
            return ("drive" if both_tarmac else "gap"), at
        x, y = nx, ny
    return "open", None


def path_end(M, sx, sy):
    """Where the paving joined to the door reaches: street, drive, footpath or nowhere."""
    if not M["paving"][sy, sx]:
        return "no path"
    lab_, _n = ndimage.label(M["paving"][max(0, sy - 60):sy + 60, max(0, sx - 60):sx + 60])
    oy, ox = max(0, sy - 60), max(0, sx - 60)
    region = lab_ == lab_[sy - oy, sx - ox]
    ring = ndimage.binary_dilation(region, ndimage.generate_binary_structure(2, 1)) & ~region
    sl = (slice(oy, oy + region.shape[0]), slice(ox, ox + region.shape[1]))
    if (ring & M["street"][sl]).any():
        return "street"
    if (ring & M["tarmac"][sl]).any():
        return "drive"
    if (ring & M["footpath"][sl]).any():
        return "footpath"
    return "nowhere"


def path_out(M, doors):
    """How the front path (paving joined to one of the doors) meets the street: gated (a gate where it
    crosses the line), gap (a line with no gate in it), open (no line there), walled (only across a
    boundary piece), short (it never reaches the street), none (no paving at a door)."""
    H, W = M["H"], M["W"]
    starts = [(x, y) for x, y in doors if M["paving"][y, x]]
    if not starts:
        return "none"
    seen, q = set(starts), deque(starts)
    found = set()
    while q and len(seen) < 400:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H) or (nx, ny) in seen or M["built"][ny, nx]:
                continue
            if dx:
                ex, _arr_w, _arr_g, _at = max(x, nx), "wallW", "gateW", (max(x, nx), y)
                wall, gate = M["wallW"][y, ex], M["gateW"][y, ex]
                line = boundary_edge(M, ex, y, "W")
            else:
                ey = max(y, ny)
                wall, gate = M["wallN"][ey, x], M["gateN"][ey, x]
                line = boundary_edge(M, x, ey, "N")
            if M["street"][ny, nx]:
                found.add("walled" if wall else "gated" if gate else "gap" if line else "open")
                continue
            if M["paving"][ny, nx] and not wall:
                if gate:
                    found.add("gated")
                seen.add((nx, ny))
                q.append((nx, ny))
    for k in ("gated", "open", "gap", "walled"):
        if k in found:
            return k
    return "short"


def run(name="Alton_cut_cost_front", box=None):
    M = load(name)
    dist = ndimage.distance_transform_cdt(~M["street"], metric="taxicab")
    rows = []
    for f, doors in M["homes"]:
        doors = [(x, y) for x, y in doors if 0 <= x < M["W"] and 0 <= y < M["H"]]
        if not doors:
            continue
        if box and not any(box[0] <= x < box[2] and box[1] <= y < box[3] for x, y in doors):
            continue
        # the home's way out: its door with the shortest walk to the street (its front door)
        tries = [(len(r_), (x, y), r_) for (x, y) in doors for r_ in [walk(M, x, y)] if r_ is not None]
        if not tries:
            sx, sy = doors[0]
            route, kind, at, n = None, "shut", None, None
        else:
            n, (sx, sy), route = min(tries, key=lambda t: t[0])
            kind, at = how_out(M, sx, sy, route)
        straight = int(dist[sy, sx])
        detour = n is not None and n > DETOUR * max(1, straight) and n > straight + REACH_SLACK
        rows.append({"file": f, "door": [sx, sy], "front_path": path_out(M, doors), "out": kind, "at": at, "steps": n, "straight": straight,
                     "detour": bool(detour), "path": path_end(M, sx, sy), "route": route if box else None})
    s = {"homes": len(rows), "front_path": dict(Counter(r["front_path"] for r in rows)),
         "out": dict(Counter(r["out"] for r in rows)),
         "detour": sum(r["detour"] for r in rows), "path_ends": dict(Counter(r["path"] for r in rows))}
    return M, rows, s


def picture(M, rows, box, path, s=5):
    x0, y0, x1, y1 = box
    g = M["ground"][y0:y1, x0:x1].copy()
    g[M["built"][y0:y1, x0:x1]] = (70, 80, 120)
    im = Image.fromarray(g).resize(((x1 - x0) * s, (y1 - y0) * s), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            X, Y = (xx - x0) * s, (yy - y0) * s
            if M["wallW"][yy, xx]:
                d.line([(X, Y), (X, Y + s)], fill=(120, 60, 20), width=2)
            if M["wallN"][yy, xx]:
                d.line([(X, Y), (X + s, Y)], fill=(120, 60, 20), width=2)
            if M["gateW"][yy, xx]:
                d.line([(X, Y), (X, Y + s)], fill=(0, 200, 0), width=3)
            if M["gateN"][yy, xx]:
                d.line([(X, Y), (X + s, Y)], fill=(0, 200, 0), width=3)
    col = {"gate": (0, 160, 0), "drive": (90, 90, 90), "gap": (255, 140, 0), "open": (80, 160, 255),
           "shut": (230, 0, 0)}
    for r in rows:
        sx, sy = r["door"]
        X, Y = (sx - x0) * s + s // 2, (sy - y0) * s + s // 2
        if r["route"]:
            d.line([(X, Y)] + [((x - x0) * s + s // 2, (y - y0) * s + s // 2) for x, y in r["route"]],
                   fill=col[r["out"]], width=1)
        d.ellipse([X - 3, Y - 3, X + 3, Y + 3], fill=col[r["out"]], outline=(0, 0, 0))
        if r["detour"]:
            d.rectangle([X - 5, Y - 5, X + 5, Y + 5], outline=(255, 0, 255))
        if r["path"] in ("nowhere",):
            d.text((X + 4, Y - 4), "x", fill=(255, 0, 0))
    im.save(path)


if __name__ == "__main__":
    args = sys.argv[1:]
    name = args[0] if args and not args[0].startswith("--") else "Alton_cut_cost_front"
    box = None
    if "--box" in args:
        i = args.index("--box")
        box = tuple(int(v) for v in args[i + 1:i + 5])
        bname = args[i + 5]
    M, rows, s = run(name, box)
    print(json.dumps(s))
    out = os.path.join(lab.HERE, f"gates{'_' + bname if box else ''}.json")
    json.dump({"summary": s, "rows": rows}, open(out, "w"))
    if box:
        picture(M, rows, box, os.path.join(lab.HERE, f"gates_{bname}.png"))
