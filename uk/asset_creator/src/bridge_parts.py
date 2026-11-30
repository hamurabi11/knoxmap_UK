"""Parapets, deck edges and pillars for car ramps, decks, bridges and overpasses (UK).

    python bridge_parts.py --textures             (the Knoxmap venv's Python: the concrete's picture)
    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P bridge_parts.py -- [slot ...]
    python street_sheet.py bridge_parts_uk_01
    python bridge_parts.py --preview              (a ramp up to a deck on pillars: build/preview/bridge_parts/)

Goes with car_ramps.py (docs/vehicle_ramps.md). The game's own rules decide the shapes:
- A parapet stands on a square's W or N edge, as every wall in the game does (0-0.22 m in
  from the edge). A ramp's or deck's S or E edge takes its parapet on the square outside,
  on that square's N or W edge, as vanilla puts a building's south and east walls.
- Each parapet's properties are vanilla's low brick wall's (walls_exterior_house_low_01_12 W,
  13 N, 14 both, 15 the SE corner post): WallW/N and HoppableW/N set collideW/N, which the
  game turns into a wall for vehicles in Bullet (IsoChunk.calcPhysics: WallW/WallN) and for
  people a low wall they can climb over.
- A sprite reaches 3 m up (a storey, 192 px) at most. A ramp's parapet on segments 14-20 rises
  past that, so its part above 3 m is a piece of its own laid on level 1 (the same properties:
  at the ramp's top a car already counts as on level 1, BaseVehicle z = floor(y + 0.05)).
- A level-1 sprite cannot draw below its own floor, so a deck's edge (the slab, 2.3-3.0 m)
  is drawn on level 0, along the same edge line as the parapet above it.

A ramp's parapet reaches down to the ground: on the ramp's own W or N edge squares its
lower part is inside the ramp; on the square outside its E or S side it is the ramp's
side wall, seen.

Slots (bridge_parts_uk_01, 8 columns):
  0-3    parapet W, N, NW (both), SE (the corner post)          level, 1.0 m
  4-7    deck edge W, N, NW, SE                                  2.3-3.0 m, no properties
  8-9    pillar square (0.7 m), round (0.8 m)                    a storey, solid
  24 + 24 d + (k - 1)      a ramp's parapet, segment k (1-20), lower piece (d: N S W E, as car_ramps)
  120 + 8 d + (k - 14)     its upper piece (k 14-20), laid on level 1
A ramp rising N or S takes W-edge pieces, rising W or E N-edge pieces.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = "bridge_parts_uk_01"
TEXTURES = os.path.join(ROOT, "renders", "car_ramps_textures")
sys.path.insert(0, HERE)
from ramp_geometry import DIRS, STEPS, height  # noqa: E402

STOREY = 3.0
EDGE = 0.22                    # a wall's thickness in from the edge (walls.py: 14 px)
PARAPET = 1.0                  # m to the rail's top
WALL_TOP = 0.80                # the concrete upstand
RAIL = 0.10                    # the rail's depth
DECK_EDGE = 2.30               # the deck slab's edge: 2.3-3.0 m of the storey below
UPPER_FROM = 14                # first segment whose parapet rises past a storey


def slot_kind(slot: int):
    """('parapet' | 'edge' | 'pillar', what) or ('ramp', d, k, 'lower' | 'upper') or None."""
    flat = {0: ("parapet", "W"), 1: ("parapet", "N"), 2: ("parapet", "NW"), 3: ("parapet", "SE"),
            4: ("edge", "W"), 5: ("edge", "N"), 6: ("edge", "NW"), 7: ("edge", "SE"),
            8: ("pillar", "square"), 9: ("pillar", "round")}
    if slot in flat:
        return flat[slot]
    if 24 <= slot < 120:
        d, k = divmod(slot - 24, 24)
        return ("ramp", DIRS[d], k + 1, "lower") if k < STEPS else None
    if 120 <= slot < 152:
        d, k = divmod(slot - 120, 8)
        return ("ramp", DIRS[d], UPPER_FROM + k, "upper") if UPPER_FROM + k <= STEPS else None
    return None


N_SLOTS = 152


# --- the concrete's picture (ordinary Python) -------------------------------------------------------
def textures() -> int:
    """concrete_face.png: 1 m x 3 m (64 x 192 px), wrapping both ways: board-marked in-situ
    concrete, a faint lift line every 0.75 m, a few rain streaks."""
    from PIL import Image
    from scipy import ndimage

    os.makedirs(TEXTURES, exist_ok=True)
    rng = np.random.default_rng(5)
    h, w = 192, 64
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 0.8, mode="wrap")
    grain = grain / grain.std() * 4.0
    blot = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), (10, 5), mode="wrap")
    blot = blot / blot.std() * 3.0
    streak = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), (30, 1.2), mode="wrap")
    streak = np.minimum(streak / streak.std(), 0) * 3.5            # darker runs down from the top
    rows = np.arange(h)[:, None] + np.zeros((1, w))
    lift = (rows % 48 == 47) * -7.0                                  # 0.75 m pours
    base = 168.0 + grain + blot + streak + lift
    rgb = np.stack([base, base - 2, base - 7], -1)
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(os.path.join(TEXTURES, "concrete_face.png"))
    print("wrote", os.path.join(TEXTURES, "concrete_face.png"))
    return 0


def clip(poly, zmin=None, zmax=None):
    """A convex (a, z) polygon cut to zmin <= z <= zmax (Sutherland-Hodgman)."""
    def cut(pts, inside, at):
        out = []
        for i, p in enumerate(pts):
            q = pts[(i + 1) % len(pts)]
            if inside(p):
                out.append(p)
            if inside(p) != inside(q):
                t = (at - p[1]) / (q[1] - p[1])
                out.append((p[0] + t * (q[0] - p[0]), at))
        return out
    if zmax is not None:
        poly = cut(poly, lambda p: p[1] <= zmax + 1e-9, zmax)
    if zmin is not None and len(poly) >= 3:
        poly = cut(poly, lambda p: p[1] >= zmin - 1e-9, zmin)
    return poly if len(poly) >= 3 else []


def ramp_base(d: str, k: int):
    """The ramp's height (map m) at the two ends a = 0, 1 of its parapet's edge."""
    if d in "NS":                                       # a W-edge piece: along y
        return height(d, k, 0, 0), height(d, k, 0, 1)
    return height(d, k, 0, 0), height(d, k, 1, 0)       # an N-edge piece: along x


def preview() -> int:
    """A ramp rising N, 4 wide, to a deck 4 x 6 on level 1, its parapets and deck edges, pillars
    under the deck, on tarmac; and every sprite alone: build/preview/bridge_parts/."""
    import json
    from PIL import Image

    rdir = os.path.join(ROOT, "renders", SHEET)
    out = os.path.join(ROOT, "build", "preview", "bridge_parts")
    os.makedirs(out, exist_ok=True)
    tiles = {}
    for sheet in (SHEET, "car_ramps_uk_01"):
        d = os.path.join(ROOT, "renders", sheet)
        for e in json.load(open(os.path.join(d, "manifest.json")))["slots"]:
            p = os.path.join(d, f"{e['slot']:02d}_{e['name']}.png")
            if os.path.exists(p):
                tiles[(sheet, e["slot"])] = Image.open(p).convert("RGBA")
    sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
    import floor_tiles as F
    road = Image.fromarray(F.sheet_tile(os.path.join(ROOT, "Tile_creator", "build", "sheets", "ground",
                                                      "blends_street_uk_02.png"), 0))
    B, R = SHEET, "car_ramps_uk_01"
    W_, X0, X1 = 4, 3, 6                                # ramp and deck x 3..6
    DECK = range(2, 8)                                  # deck y 2..7 (level 1)
    RAMP_Y = {k: 28 - k for k in range(1, 21)}          # y 27 (k=1) .. 8 (k=20)
    nx, ny = 11, 31
    lay = {}                                            # (x, y, z) -> [(sheet, slot), ...] back to front

    def put(x, y, z, sheet, slot):
        lay.setdefault((x, y, z), []).append((sheet, slot))
    for x in range(nx):
        for y in range(ny):
            if not (X0 <= x <= X1 and y in RAMP_Y.values()):
                lay[(x, y, 0)] = [("road", 0)]
    for k, y in RAMP_Y.items():
        for x in range(X0, X1 + 1):
            put(x, y, 0, R, k - 1)                                  # tarmac rising N
        put(X0, y, 0, B, 24 + k - 1)                                # W side: on the ramp's own W edge
        put(X1 + 1, y, 0, B, 24 + k - 1)                            # E side: on the square outside
        if k >= UPPER_FROM:
            put(X0, y, 1, B, 120 + k - UPPER_FROM)
            put(X1 + 1, y, 1, B, 120 + k - UPPER_FROM)
    for y in DECK:
        for x in range(X0, X1 + 1):
            put(x, y, 1, "road1", 0)
        put(X0, y, 1, B, 0)                                         # parapet W
        put(X1 + 1, y, 1, B, 0)                                     # parapet E (outside)
        put(X1 + 1, y, 0, B, 4)                                     # deck edge E
    for x in range(X0, X1 + 1):
        put(x, DECK[0], 1, B, 1)                                    # parapet N (deck's own)
    put(X0, DECK[0], 1, B, 2)
    for y in (DECK[0] + 1, DECK[-1] - 1):
        for x in (X0, X1):
            put(x, y, 0, B, 8 if y < 5 else 9)                      # pillars
    put(X1 + 1, DECK[-1] + 1, 0, B, 7)                              # deck edge SE corner (none S: the ramp)
    put(X1 + 1, DECK[-1] + 1, 1, B, 3)

    ox = (ny - 1) * 64
    w, h = (nx + ny) * 64, (nx + ny) * 32 + 192 + 192
    img = Image.new("RGBA", (w, h), (40, 40, 40, 255))
    for z in (0, 1):
        for (x, y) in sorted({(x, y) for (x, y, zz) in lay if zz == z}, key=lambda p: (p[0] + p[1], p[0])):
            pos = ((x - y) * 64 + ox, (x + y) * 32 + 192 - z * 192)
            for sheet, slot in lay[(x, y, z)]:
                if sheet in ("road", "road1"):
                    img.alpha_composite(road, pos)
                elif (sheet, slot) in tiles:
                    img.alpha_composite(tiles[(sheet, slot)], pos)
    img.save(os.path.join(out, "ramp_to_deck.png"))
    names = sorted(k for k in tiles if k[0] == SHEET)
    rows = -(-len(names) // 8)
    sheet = Image.new("RGBA", (8 * 128, rows * 256), (60, 90, 60, 255))
    for i, key in enumerate(names):
        sheet.alpha_composite(tiles[key], ((i % 8) * 128, (i // 8) * 256))
    sheet.save(os.path.join(out, "sprites.png"))
    print("wrote", out)
    return 0


if __name__ == "__main__" and "--textures" in sys.argv:
    sys.exit(textures())
if __name__ == "__main__" and "--preview" in sys.argv:
    sys.exit(preview())

import bpy  # noqa: E402

import street_objects as so  # noqa: E402

GALV = (158, 164, 166)
PILLAR = (150, 150, 144)


def _concrete():
    img = bpy.data.images.load(os.path.join(TEXTURES, "concrete_face.png"), check_existing=True)
    m = bpy.data.materials.get("bp_concrete")
    return m or so.material("bp_concrete", image=img, grime=0.0)


def prism(axis, poly, t0, t1, mat, zoff=0.0):
    """A wall-like solid: the (a, z) polygon `poly` (convex) along a square's edge (`axis` W: a = map y;
    N: a = map x), from t0 to t1 in from the edge; z lowered by zoff (an upper piece). UVs are
    (a, absolute z / 3 m), so the concrete runs on from square to square and piece to piece."""
    if not poly:
        return
    n = len(poly)

    def mp(a, z, t):
        return (t, a, z - zoff) if axis == "W" else (a, t, z - zoff)
    verts = [mp(a, z, t0) for a, z in poly] + [mp(a, z, t1) for a, z in poly]
    ca = sum(p[0] for p in poly) / n
    cz = sum(p[1] for p in poly) / n
    centre = mp(ca, cz, (t0 + t1) / 2)
    faces = [list(range(n)), list(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j, n + i])
    faces = [so._outward(verts, f, centre) for f in faces]
    uvs = [[(poly[vi % n][0] + (t0 if vi < n else t1), poly[vi % n][1] / STOREY) for vi in f] for f in faces]
    so._mesh(verts, faces, uvs, mat, "prism")


def parapet(axis, base0, base1, lo=None, hi=None, zoff=0.0):
    """A parapet along an edge, its foot on the ground and its top PARAPET over the ramp's surface
    (base0 at a = 0, base1 at a = 1): a concrete upstand, two posts, a galvanised rail."""
    conc, galv = _concrete(), so.material("bp_galv", GALV, grime=0.0)
    wall = [(0, 0), (1, 0), (1, base1 + WALL_TOP), (0, base0 + WALL_TOP)]
    prism(axis, clip(wall, lo, hi), 0.0, EDGE, conc, zoff)
    top0, top1 = base0 + PARAPET, base1 + PARAPET
    rail = [(0, top0 - RAIL), (1, top1 - RAIL), (1, top1), (0, top0)]
    prism(axis, clip(rail, lo, hi), 0.06, 0.16, galv, zoff)
    for a0 in (0.25, 0.75):                                      # posts every 0.5 m
        z0 = base0 + (base1 - base0) * (a0 + 0.025) + WALL_TOP
        post = [(a0, z0 - 0.02), (a0 + 0.05, z0 - 0.02), (a0 + 0.05, z0 + PARAPET - WALL_TOP),
                (a0, z0 + PARAPET - WALL_TOP)]
        prism(axis, clip(post, lo, hi), 0.08, 0.14, galv, zoff)


def corner_post(z0, z1, mat):
    so._mesh(*_box_parts(0.0, 0.0, z0, EDGE, EDGE, z1), mat, "post")


def _box_parts(x0, y0, z0, x1, y1, z1):
    vs = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    centre = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    faces = [so._outward(vs, f, centre) for f in faces]
    uvs = [[(vs[i][0] + vs[i][1], vs[i][2] / STOREY) for i in f] for f in faces]
    return vs, faces, uvs


def build(slot: int):
    kind = slot_kind(slot)
    geom = []
    if kind[0] == "parapet":
        what = kind[1]
        if what == "SE":
            conc = _concrete()
            corner_post(0.0, WALL_TOP, conc)
            so._mesh(*_box_parts(0.06, 0.06, WALL_TOP, 0.16, 0.16, PARAPET), so.material("bp_galv", GALV, grime=0.0),
                     "post_rail")
            geom.append(("box", 0, 0, 0, EDGE, EDGE, PARAPET))
        for axis in (a for a in "WN" if a in what):
            parapet(axis, 0.0, 0.0)
            geom.append(("box", 0, 0, 0, EDGE, 1, PARAPET) if axis == "W" else ("box", 0, 0, 0, 1, EDGE, PARAPET))
    elif kind[0] == "edge":
        conc, what = _concrete(), kind[1]
        if what == "SE":
            corner_post(DECK_EDGE, STOREY, conc)
        for axis in (a for a in "WN" if a in what):
            prism(axis, [(0, DECK_EDGE), (1, DECK_EDGE), (1, STOREY), (0, STOREY)], 0.0, EDGE, conc)
            prism(axis, [(0, DECK_EDGE - 0.03), (1, DECK_EDGE - 0.03), (1, DECK_EDGE), (0, DECK_EDGE)],
                  EDGE - 0.04, EDGE, so.material("bp_drip", (110, 110, 106), grime=0.0))   # the drip's shadow line
    elif kind[0] == "pillar":
        m = so.material("bp_pillar", PILLAR, grime=0.0)
        if kind[1] == "square":
            so._mesh(*_box_parts(0.15, 0.15, 0.0, 0.85, 0.85, STOREY), _concrete(), "pillar")
            geom.append(("box", 0.15, 0.15, 0.0, 0.85, 0.85, STOREY))
        else:
            so.cylinder(0.5, 0.5, 0.0, 0.40, STOREY, m, sides=16)
            geom.append(("cylinder", 0.5, 0.5, 0.0, 0.40, STOREY))
    else:
        _, d, k, part = kind
        axis = "W" if d in "NS" else "N"
        b0, b1 = ramp_base(d, k)
        if part == "lower":
            parapet(axis, b0, b1, hi=STOREY)
            top = min(max(b0, b1) + PARAPET, STOREY)
        else:
            parapet(axis, b0, b1, lo=STOREY, zoff=STOREY)
            top = max(b0, b1) + PARAPET - STOREY
        geom.append(("box", 0, 0, 0, EDGE, 1, top) if axis == "W" else ("box", 0, 0, 0, 1, EDGE, top))
    return {"geometry": geom}


def _name(slot: int) -> str:
    kind = slot_kind(slot)
    if kind is None:
        return "empty"
    if kind[0] == "ramp":
        return f"ramp_parapet_{kind[1]}_{kind[2]:02d}_{kind[3]}"
    return f"{kind[0]}_{kind[1]}"


slots = []
for i in range(N_SLOTS):
    slots.append(so.slot("empty") if slot_kind(i) is None else so.slot(_name(i), build, (i,)))
so.SHEETS[SHEET] = slots

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    so.render_sheet(SHEET, set(args))
