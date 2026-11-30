"""Car ramps a vehicle can drive up: UK multi-storey car parks, bridges and overpasses.

    python car_ramps.py --textures              (the Knoxmap venv's Python: the tops' flat pictures,
                                                 renders/car_ramps_textures/)
    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P car_ramps.py -- [slot ...]
    python street_sheet.py car_ramps_uk_01       (the sheet and its depth picture)
    python car_ramps.py --preview               (ramps put together on tarmac: build/preview/car_ramps/)

The game does the driving (B42, read 2026-11-17; docs/vehicle_ramps.md): a square
whose tile has `PhysicsMesh` gets that physics shape in Bullet, and a vehicle's
level follows its physics height (BaseVehicle: z = floor(y / 2.449 + 0.05) where a
floor is). Vanilla ships the ramp: `ramps_01`, 20 squares a storey (each 5% of it,
0.15 m of a 3 m storey here: a 1 in 6.7 slope), in four directions - slots 0-19 rise
to the north, 24-43 south, 48-67 west, 72-91 east; segment k (1-20) carries
`PhysicsMesh ramp20segment<k><d>`, `SlopedSurfaceDirection`, `SlopedSurfaceHeightMin/Max`
(5(k-1), 5k) and `solidfloor`. Its pictures are grey placeholders, and no vanilla map
lays it. This sheet keeps vanilla's slots, so each slot's properties are copied from
`ramps_01_<slot mod 96>` (pack.py) and only the picture is ours:

- slots 0-95: a tarmac ramp (the roads' own tarmac, blends_street_uk_02), for bridge
  and overpass approaches;
- slots 96-191: a grooved concrete ramp (power-floated, grooves across the slope every
  125 mm), as a multi-storey car park's.

Each tile is a solid block (as vanilla's): its top the ramp's surface from 0.15 (k-1)
to 0.15 k m, rising towards its direction, concrete sides. The ramp tile must be the
square's floor (its first floor object): the game draws a sloped tile only in the floor
pass (FBORenderCell.renderFloor), so a ramp laid on top of another floor is never seen.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = "car_ramps_uk_01"
TEXTURES = os.path.join(ROOT, "renders", "car_ramps_textures")
sys.path.insert(0, HERE)
from ramp_geometry import DIRS, STEPS, height  # noqa: E402

TOP_LIGHT = 1.12               # street_objects._flat_light on a face looking up; floors are drawn unlit
SURFACES = ("tarmac", "grooved")
GROOVE_EVERY = 8               # texels (64 a metre): 125 mm


# --- the tops' pictures (ordinary Python) ----------------------------------------------------------
def textures() -> int:
    """tarmac.png: the roads' tarmac (tarmac.surface's first square, unprojected);
    grooved_ns.png / grooved_ew.png: grooved concrete, its grooves running E-W (a ramp
    rising N or S) or N-S. All divided by the top light, so a ramp's top is as bright
    as the floor it leaves."""
    sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
    from PIL import Image
    from scipy import ndimage
    import floor_tiles as F
    import flags
    import tarmac

    os.makedirs(TEXTURES, exist_ok=True)
    keep = F.project
    F.project = lambda t: t                       # the squares as they are, top-down
    try:
        flat = tarmac.surface("blends_street_uk_02", flags.LEVEL)[0]
    finally:
        F.project = keep
    tex = np.asarray(flat, float) / TOP_LIGHT
    Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8)).save(os.path.join(TEXTURES, "tarmac.png"))

    # Concrete: vanilla's grey street's level, a fine grain, a grooved deck.
    rng = np.random.default_rng(11)
    n = F.TEX
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (n, n)), 0.7, mode="wrap")
    grain = grain / grain.std() * 6.0
    blot = ndimage.gaussian_filter(rng.normal(0, 1, (n, n)), 6, mode="wrap")
    blot = blot / blot.std() * 2.5
    base = 138.0 + grain + blot
    yy = np.arange(n)[:, None] + np.zeros((1, n))
    groove = (yy % GROOVE_EVERY == GROOVE_EVERY - 1)
    lip = (yy % GROOVE_EVERY == 0)                    # the groove's lit far edge
    ns = base - 26 * groove + 6 * lip
    for name, t in (("grooved_ns", ns), ("grooved_ew", ns.T)):
        rgb = np.stack([t, t - 1.0, t - 4.0], -1) / TOP_LIGHT
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(os.path.join(TEXTURES, name + ".png"))
    print("wrote", TEXTURES)
    return 0


def slot_kind(slot: int):
    """(surface, direction, segment 1-20) of a slot, or None for an empty one."""
    surface, i = divmod(slot, 96)
    d, k = divmod(i, 24)
    if k >= STEPS:
        return None
    return SURFACES[surface], DIRS[d], k + 1


def vanilla_slot(slot: int) -> int:
    """The ramps_01 slot whose properties this slot takes."""
    return slot % 96


# --- preview (ordinary Python) -----------------------------------------------------------------------
def preview() -> int:
    """A run of each surface's ramps in each direction, on tarmac, drawn back to front:
    build/preview/car_ramps/."""
    import json
    from PIL import Image

    rdir = os.path.join(ROOT, "renders", SHEET)
    out = os.path.join(ROOT, "build", "preview", "car_ramps")
    os.makedirs(out, exist_ok=True)
    slots = json.load(open(os.path.join(rdir, "manifest.json")))["slots"]
    tiles = {}
    for e in slots:
        p = os.path.join(rdir, f"{e['slot']:02d}_{e['name']}.png")
        if os.path.exists(p):
            tiles[e["slot"]] = Image.open(p).convert("RGBA")
    sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
    import floor_tiles as F
    road = Image.fromarray(F.sheet_tile(os.path.join(ROOT, "Tile_creator", "build", "sheets", "ground",
                                                      "blends_street_uk_02.png"), 0))

    def scene(cells, n_x, n_y, name):
        """cells {(x, y): slot}; tarmac floor elsewhere."""
        ox = (n_y - 1) * 64
        w, h = (n_x + n_y) * 64, (n_x + n_y) * 32 + 192
        img = Image.new("RGBA", (w, h), (40, 40, 40, 255))
        for x, y in sorted(((x, y) for x in range(n_x) for y in range(n_y)), key=lambda p: (p[0] + p[1], p[0])):
            pos = ((x - y) * 64 + ox, (x + y) * 32)
            if (x, y) in cells and cells[(x, y)] in tiles:
                img.alpha_composite(tiles[cells[(x, y)]], pos)
            else:
                img.alpha_composite(road, pos)
        img.save(os.path.join(out, name + ".png"))
        return img

    for s, surface in enumerate(SURFACES):
        for di, d in enumerate(DIRS):
            cells = {}
            w = 4
            for k in range(1, STEPS + 1):
                for a in range(w):
                    if d == "N":
                        cells[(2 + a, 2 + STEPS - k)] = s * 96 + di * 24 + k - 1
                    elif d == "S":
                        cells[(2 + a, 1 + k)] = s * 96 + di * 24 + k - 1
                    elif d == "W":
                        cells[(2 + STEPS - k, 2 + a)] = s * 96 + di * 24 + k - 1
                    else:
                        cells[(1 + k, 2 + a)] = s * 96 + di * 24 + k - 1
            nx, ny = (w + 4, STEPS + 4) if d in "NS" else (STEPS + 4, w + 4)
            scene(cells, nx, ny, f"{surface}_{d}")
    print("wrote", out)
    return 0


if __name__ == "__main__" and "--textures" in sys.argv:
    sys.exit(textures())
if __name__ == "__main__" and "--preview" in sys.argv:
    sys.exit(preview())

import bpy  # noqa: E402

sys.path.insert(0, HERE)
import street_objects as so  # noqa: E402

SIDE = (150, 148, 142)          # in-situ concrete, a little darker than street_objects.CONCRETE


def _image(name):
    path = os.path.join(TEXTURES, name + ".png")
    img = bpy.data.images.load(path, check_existing=True)
    return img


def ramp(surface: str, d: str, k: int):
    """Segment k (1-20) of a ramp rising towards d: a block, its top the ramp's surface."""
    if surface == "tarmac":
        top_img = _image("tarmac")
    else:
        top_img = _image("grooved_ns" if d in "NS" else "grooved_ew")
    top_m = so.material(f"ramp_top_{surface}_{d}", image=top_img, grime=0.0)
    side_m = so.material("ramp_side", SIDE, grime=0.0)       # (grime is per tile: seams)
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]                  # NW, NE, SE, SW (map x east, y south)
    top = [(x, y, height(d, k, x, y)) for x, y in corners]
    bottom = [(x, y, 0.0) for x, y in corners]
    verts = top + bottom
    centre = (0.5, 0.5, height(d, k, 0.5, 0.5) / 2)
    faces, uvs = [], []
    faces.append(so._outward(verts, [0, 1, 2, 3], (0.5, 0.5, -1.0)))   # the top, facing up
    uvs.append([(verts[i][0], 1 - verts[i][1]) for i in faces[-1]])
    so._mesh(verts, faces, uvs, top_m, "ramp_top")
    sides = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]   # N, E, S, W
    sf, su = [], []
    for f in sides:
        if max(verts[f[0]][2], verts[f[1]][2]) < 1e-6:             # the first segment's low edge: no side
            continue
        sf.append(so._outward(verts, f, centre))
        su.append([(0, 0), (1, 0), (1, 1), (0, 1)])
    if sf:
        so._mesh(verts, sf, su, side_m, "ramp_sides")
    return {"geometry": []}


slots = []
for i in range(2 * 96):
    kind = slot_kind(i)
    if kind is None:
        slots.append(so.slot("empty"))
    else:
        surface, d, k = kind
        slots.append(so.slot(f"ramp_{surface}_{d}_{k:02d}", ramp, (surface, d, k)))
so.SHEETS[SHEET] = slots

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    so.render_sheet(SHEET, set(args))
