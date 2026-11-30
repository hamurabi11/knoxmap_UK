"""English garden bedding and border plants (c. 1990) and garden-pond plants, rendered at the game's
camera (street_objects.py's), as garden_objects.py's sheet is.

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P garden_plants.py -- [slot ...]
    python street_sheet.py garden_uk_03          (the sheet, its depth picture and geometry)
    python garden_plants.py --preview            (the Knoxmap venv's Python: pictures on garden soil, on
                                                  grass and on pond water, asset_creator/build/preview/plants/)

garden_uk_03, 8 columns, 3 rows (slot: name - what; height class low <= 25 cm, mid, tall):
  0 french_marigolds_orange     dense low mounds of French marigolds, orange and mahogany-red double
                                heads over dark ferny leaves; 0.22 m (low)
  1 french_marigolds_yellow     the same in yellow and orange (low)
  2 busy_lizzies_mixed          impatiens cushions, flat five-petalled flowers in pink, red, white and
                                salmon; 0.18 m (low)
  3 busy_lizzies_pink           the same in pinks and white (low)
  4 geraniums_red               zonal pelargoniums: round zoned leaves, scarlet ball heads on stalks
                                above them; 0.35 m (mid)
  5 pansies                     pansies with faces, purple, yellow and white; 0.13 m (low)
  6 begonias                    fibrous begonias: glossy bronze-red leaves, small pink and red
                                flowers; 0.17 m (low)
  7 petunias                    sprawling petunias, mostly purple, some pink and white trumpets; 0.18 m (low)
  8 lobelia_alyssum_edging      blue lobelia and white alyssum cushions; 0.10 m (low)
  9 salvias                     scarlet salvia spikes over mid-green leaves; 0.28 m (mid)
 10 lavender                    one grey-green dome, purple flower spikes above it; 0.50 m (mid)
 11 heather                     winter heathers: low dense mounds, pink, purple and white flowers, one
                                mound in a square gold-leaved at most; 0.20 m (low)
 12 hebe                        a rounded evergreen shrub, glossy small leaves, a few mauve spikes;
                                0.60 m (tall)
 13 red_hot_poker_lupins        three red hot pokers and three lupin spires (pink, blue) over strappy and
                                palmate leaves; 0.85 m (tall)
 14 ornamental_grass_and_hostas a blue-green hosta mound and a low clump of gold-green sedge; 0.30 m (mid)
 15 mixed_bedding               a council bed: red geraniums on a 0.5 m grid, marigolds between them,
                                lobelia in the gaps; 0.35 m (mid)
 16 lily_pads                   water-lily pads floating flat on a pond square, some overlapping, one
                                with its near edge turned up (a line of red underside); no water drawn
 17 lily_pads_white             the same, two white water lilies open among them
 18 lily_pads_pink              the same, a pink water lily and a bud
 19 pond_marginals              a clump at a pond's edge, on a water square: yellow flag iris (sword
                                leaves in fans, yellow flowers) and a tuft of rushes; 0.75 m (tall)
 20-23 empty

The beds (0-9, 11, 15) and the lily pads (16-18) are drawn as a stretch of a bed that repeats every
square: the plants are placed over the square as a torus (Poisson spacing, the distance measured
round the square's edges), each plant crossing an edge drawn again on the far side, and the whole
then cut at the square's edges (and the ground), so squares of the same kind side by side join
into one bed without a seam or a grid of gaps, and nothing spills past the square but height. Two
different beds side by side meet at a cut, as vanilla's flowerbeds (vegetation_ornamental_01_16-23)
meet. The shrubs and clumps (10, 12-14, 19) are single plants within their square.

How a plant is made (low-poly, as foliage.py's and the conifers'): a low dome of leaf colour (its
core, speckled), leaf cards over it (small pictures of the plant's leaves, cut out by their alpha,
numpy-drawn here), flower cards on it turned half towards the camera, or flower heads on stalks or
spikes (crossed cards). Every picture and place comes from a seed per slot: a rebuild is the same.
No ground: the map's soil (or water) shows between the plants. Cycles is let through 128 transparent
surfaces (_begin), and mend_positions() drops the position-pass pixels that do not project to where
they are (their depth then their neighbour's: street_sheet.depth_of).
"""
from __future__ import annotations

import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHEET = "garden_uk_03"


# --- preview (ordinary Python: numpy, PIL) -------------------------------------------------------
def preview() -> int:
    """Each sprite alone on garden soil and on grass (the pond plants on water), every bed as a
    2 x 2 block on soil (the joins), a front garden with garden_uk_01's dwarf conifers for the
    heights, and a garden pond: build/preview/plants/."""
    import json
    from PIL import Image
    sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
    sys.path.insert(0, ROOT)
    import acpaths
    import floor_tiles as F
    from sheet_paths import sheet_file

    out = os.path.join(ROOT, "build", "preview", "plants")
    os.makedirs(out, exist_ok=True)

    def load(sheet):
        rdir = os.path.join(ROOT, "renders", sheet)
        slots = json.load(open(os.path.join(rdir, "manifest.json")))["slots"]
        got = {}
        for e in slots:
            p = os.path.join(rdir, f"{e['slot']:02d}_{e['name']}.png")
            if os.path.exists(p):
                got[e["name"]] = Image.open(p).convert("RGBA")
        return slots, got

    slots, tiles = load(SHEET)
    _s1, g1 = load("garden_uk_01")
    tiles.update({k: v for k, v in g1.items() if k.startswith("conifer")})
    grass = Image.fromarray(F.sheet_tile(sheet_file("blends_natural_uk_01.png"), 16), "RGBA")
    soil = Image.fromarray(F.sheet_tile(sheet_file("blends_natural_uk_02.png"), 0), "RGBA")
    water = Image.fromarray(F.sheet_tile(os.path.join(acpaths.TOOLS_TILES, "blends_natural_02.png"), 0), "RGBA")
    names = {e["slot"]: e["name"] for e in slots}
    pond = {n for n in names.values() if n.startswith(("lily", "pond"))}

    def save(img, name):
        img.save(os.path.join(out, name + ".png"))
        img.resize((img.width * 3, img.height * 3), Image.NEAREST).save(os.path.join(out, name + "_x3.png"))

    n = max(names) + 1
    for fname, floor in (("sprites_soil", soil), ("sprites_grass", grass)):
        sheet = Image.new("RGBA", (8 * 128, -(-n // 8) * 256), (40, 40, 40, 255))
        for i in range(n):
            if names.get(i) not in tiles:
                continue
            cell = Image.new("RGBA", (128, 256), (0, 0, 0, 0))
            cell.alpha_composite(water if names[i] in pond else floor)
            cell.alpha_composite(tiles[names[i]])
            sheet.alpha_composite(cell, ((i % 8) * 128, (i // 8) * 256))
        save(sheet, fname)

    def scene(things, floors, n_x, n_y, name):
        """things {(x, y): sprite name}, floors {(x, y): floor picture}, drawn back to front."""
        ox = (n_y - 1) * 64
        img = Image.new("RGBA", ((n_x + n_y) * 64, (n_x + n_y) * 32 + 192), (40, 40, 40, 255))
        cells = sorted(((x, y) for x in range(n_x) for y in range(n_y)), key=lambda p: (p[0] + p[1], p[0]))
        for x, y in cells:
            img.alpha_composite(floors.get((x, y), grass), ((x - y) * 64 + ox, (x + y) * 32))
        for x, y in cells:
            if (x, y) in things and things[(x, y)] in tiles:
                img.alpha_composite(tiles[things[(x, y)]], ((x - y) * 64 + ox, (x + y) * 32))
        save(img, name)

    # Every bed and shrub as a 2 x 2 block on soil, 4 to a row, a soil square between blocks.
    beds = [names[k] for k in range(16)]
    things, floors = {}, {}
    for k, nm in enumerate(beds):
        bx, by = (k % 4) * 3, (k // 4) * 3
        for dx in (0, 1):
            for dy in (0, 1):
                things[(bx + dx, by + dy)] = nm
    for x in range(11):
        for y in range(11):
            floors[(x, y)] = soil
    scene(things, floors, 11, 11, "beds_2x2")
    # A front garden: a lawn, a bed along the front and one side, the conifers among them.
    things, floors = {}, {}
    row = ["french_marigolds_orange", "french_marigolds_orange", "geraniums_red", "geraniums_red",
           "busy_lizzies_mixed", "busy_lizzies_mixed", "mixed_bedding", "mixed_bedding", "lavender"]
    for x, nm in enumerate(row):
        things[(x, 5)] = nm
        floors[(x, 5)] = soil
    side = ["hebe", "conifer_golden", "red_hot_poker_lupins", "heather", "heather", "pansies"]
    for y, nm in enumerate(side):
        things[(0, y)] = nm
        floors[(0, y)] = soil
    things.update({(3, 1): "conifer_blue", (2, 1): "ornamental_grass_and_hostas", (4, 1): "salvias",
                   (5, 1): "begonias", (6, 1): "petunias", (7, 1): "lobelia_alyssum_edging"})
    for x in range(2, 8):
        floors[(x, 1)] = soil
    scene(things, floors, 9, 7, "front_garden")
    # A 3 x 2 garden pond on a lawn: lily pads over the water, the marginal clump at its bank.
    things, floors = {}, {}
    pads = {(2, 2): "lily_pads", (3, 2): "lily_pads_white", (4, 2): "lily_pads",
            (2, 3): "lily_pads_pink", (3, 3): "lily_pads", (4, 3): "pond_marginals"}
    for c, nm in pads.items():
        things[c] = nm
        floors[c] = water
    things[(1, 2)] = "lavender"
    things[(5, 2)] = "ornamental_grass_and_hostas"
    floors[(1, 2)] = floors[(5, 2)] = soil
    scene(things, floors, 7, 6, "pond")
    print("wrote", out)
    return 0


if __name__ == "__main__" and "--preview" in sys.argv:
    sys.exit(preview())

import bpy  # noqa: E402

sys.path.insert(0, HERE)
import street_objects as so  # noqa: E402
import garden_objects as go  # noqa: E402  (its helpers: speckle, _fill_clear, _clamp_edges, lathe)

CAM = np.array((0.612, 0.612, 0.5))          # towards the camera, map metres (x east, y south, z up)
UP = np.array((0.0, 0.0, 1.0))


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


# --- pictures (numpy, drawn top row first; sRGB colours) -----------------------------------------
class Pic:
    """A small picture painted from ellipses and strokes, transparent where nothing is painted."""

    def __init__(self, w, h=None):
        h = w if h is None else h
        self.w, self.h = w, h
        self.c = np.zeros((h, w, 3), np.float32)
        self.a = np.zeros((h, w), np.float32)
        self.yy, self.xx = np.mgrid[0:h, 0:w] + 0.5

    def ell(self, cx, cy, rx, ry, col, ang=0.0):
        """An ellipse (rx across, ry along `ang`: 0 upright, radians clockwise) in colour col."""
        c, s = math.cos(ang), math.sin(ang)
        dx, dy = self.xx - cx, self.yy - cy
        u = (dx * c + dy * s) / max(rx, 1e-3)
        v = (-dx * s + dy * c) / max(ry, 1e-3)
        m = u * u + v * v <= 1
        self.c[m] = col
        self.a[m] = 1.0
        return m

    def line(self, x0, y0, x1, y1, w0, w1, col, steps=None):
        """A stroke from (x0, y0) to (x1, y1), w0 wide tapering to w1, made of discs."""
        steps = steps or max(2, int(math.hypot(x1 - x0, y1 - y0) * 2))
        for t in np.linspace(0, 1, steps):
            r = (w0 + (w1 - w0) * t) / 2
            self.ell(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, r, col)

    def curve(self, pts, w0, w1, col):
        """A stroke along a quadratic curve through three points."""
        (x0, y0), (x1, y1), (x2, y2) = pts
        n = max(4, int(math.hypot(x2 - x0, y2 - y0) * 2))
        for t in np.linspace(0, 1, n):
            x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t * t * x2
            y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t * t * y2
            r = (w0 + (w1 - w0) * t) / 2
            self.ell(x, y, r, r, col)

    def image(self, name):
        px = np.zeros((self.h, self.w, 4), np.float32)
        a = self.c / 255.0
        px[..., :3] = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
        px[..., 3] = self.a
        go._fill_clear(px)
        img = bpy.data.images.new(name, self.w, self.h, alpha=True, float_buffer=True)
        img.pixels = px[::-1].ravel()
        return img


def _shade(col, f):
    return tuple(min(255, max(0, int(v * f))) for v in col)


def leaf_pic(kind, cols, seed, px=32):
    """A card of leaves: `cols` (dark, mid, light[, extra...])."""
    rng = np.random.default_rng(seed)
    P = Pic(px)
    c = px / 2
    R = px * 0.42
    dark, mid, light = cols[:3]

    def spot():
        while True:
            x, y = rng.uniform(-R, R, 2)
            if x * x + y * y <= R * R:
                return c + x, c + y

    def pick(w=(0.35, 0.5, 0.15)):
        return (dark, mid, light)[int(rng.choice(3, p=w))]
    s = px / 32
    if kind == "ferny":                                     # marigold: finely cut, dark
        for _ in range(46):
            x, y = spot()
            a = rng.uniform(-math.pi, math.pi)
            P.ell(x, y, 0.75 * s, rng.uniform(2.6, 4.4) * s, pick(), a)
            for k in (-1, 1):                              # a pinna either side
                P.ell(x + k * 1.2 * s * math.cos(a), y + k * 1.2 * s * math.sin(a), 0.6 * s, 1.4 * s, pick((0.5, 0.4, 0.1)), a + k * 0.9)
    elif kind in ("oval", "glossy"):                        # busy lizzie, petunia, pansy, salvia; begonia
        for _ in range(9 if kind == "oval" else 10):
            x, y = spot()
            a = rng.uniform(-math.pi, math.pi)
            rx, ry = rng.uniform(2.8, 3.8) * s, rng.uniform(4.6, 6.6) * s
            P.ell(x, y, rx, ry, pick((0.4, 0.5, 0.1)), a)
            if rng.random() < 0.6:                           # the lit half, or a gloss
                f = 0.45 if kind == "oval" else 0.30
                P.ell(x - 0.6 * s, y - 0.9 * s, rx * f * 1.4, ry * f, light, a)
            P.ell(x, y, 0.35 * s, ry * 0.7, _shade(dark, 0.85), a)      # the midrib
    elif kind == "round":                                   # zonal pelargonium: round, a dark zone
        zone = cols[3]
        for k in range(3):
            a = rng.uniform(0, 2 * math.pi) if k else 0.0
            x, y = c + math.cos(a) * R * 0.45 * (k > 0), c + math.sin(a) * R * 0.45 * (k > 0)
            r = rng.uniform(8.5, 10.5) * s
            P.ell(x, y, r, r * 0.92, (dark, mid, mid)[k], rng.uniform(-1, 1))
            m = (np.hypot(P.xx - x, P.yy - y) < r * 0.92) & (np.hypot(P.xx - x, P.yy - y) > r * 0.86)
            P.c[m & (P.a > 0)] = _shade((dark, mid, mid)[k], 0.8)          # its scalloped edge, darker
            m = (np.hypot(P.xx - x, P.yy - y) > r * 0.42) & (np.hypot(P.xx - x, P.yy - y) < r * 0.64)
            P.c[m] = zone
            P.ell(x - 2.0 * s, y - 2.4 * s, r * 0.30, r * 0.24, light)
    elif kind == "needle":                                  # lavender: grey-green, narrow, upright
        for _ in range(60):
            x, y = spot()
            P.ell(x, y, 0.65 * s, rng.uniform(2.6, 4.2) * s, pick(), rng.uniform(-0.7, 0.7))
    elif kind == "heath":                                   # heather: tiny scale leaves, flowers all over
        flower = cols[3] if len(cols) > 3 else None
        for _ in range(90):
            x, y = spot()
            P.ell(x, y, 0.8 * s, rng.uniform(1.3, 2.2) * s, pick(), rng.uniform(-0.8, 0.8))
        if flower is not None:
            for _ in range(int(cols[4]) if len(cols) > 4 else 20):
                x, y = spot()
                a = rng.uniform(-0.35, 0.35)
                for j in range(4):                         # a spray: bells up a shoot, lit above, shaded below
                    P.ell(x + math.sin(a) * j * 1.6 * s, y - math.cos(a) * j * 1.6 * s, 1.3 * s, 1.1 * s,
                          flower if j >= 2 else _shade(flower, 0.78))
    elif kind == "smallgloss":                              # hebe: small glossy leaves in pairs
        for _ in range(30):
            x, y = spot()
            a = rng.uniform(-math.pi, math.pi)
            P.ell(x, y, 1.6 * s, 2.9 * s, pick((0.35, 0.5, 0.15)), a)
            if rng.random() < 0.4:
                P.ell(x - 0.4 * s, y - 0.6 * s, 0.6 * s, 1.0 * s, light, a)
    elif kind == "palmate":                                 # a lupin leaf: leaflets round its middle
        k = 9
        a0 = rng.uniform(0, 1)
        for i in range(k):
            a = a0 + 2 * math.pi * i / k
            P.ell(c + math.sin(a) * px * 0.22, c - math.cos(a) * px * 0.22, 1.5 * s, px * 0.2, mid if i % 2 else dark, a)
            P.ell(c + math.sin(a) * px * 0.2, c - math.cos(a) * px * 0.2, 0.5 * s, px * 0.15, light, a)
    elif kind == "hosta":                                   # one broad leaf, its tip up, ribbed
        for row in range(px):                              # base (bottom) to a pointed tip (top)
            v = 1 - (row + 0.5) / px
            half = px * 0.40 * math.sin(math.pi * min(1.0, 0.08 + v * 1.0)) ** 0.75 * (1.15 - 0.35 * v)
            m = np.abs(P.xx[row] - c) <= half
            P.c[row, m] = mid
            P.a[row, m] = 1.0
        for f in (0.3, 0.55, 0.8):                           # the ribs: arcs from base to tip, lighter
            xs = c + np.sin(np.pi * np.linspace(0.05, 1, 40)) * px * 0.36 * f
            for k, (x_, v_) in enumerate(zip(xs, np.linspace(0.05, 1, 40))):
                for sgn in (-1, 1):
                    xx = c + sgn * (x_ - c)
                    m = (np.abs(P.xx - xx) < 0.55 * s) & (np.abs(P.yy - (px - v_ * px * 0.95)) < 0.55 * s) & (P.a > 0)
                    P.c[m] = light
        m = (np.abs(P.xx - c) < 0.7 * s) & (P.a > 0)
        P.c[m] = light
        m = (P.xx > c) & (P.a > 0)
        P.c[m] = P.c[m] * 0.86                               # one side of the fold in shade
        m = (np.abs(P.xx - c) > px * 0.36) & (P.a > 0)
        P.c[m] = dark
    elif kind in ("strap", "grass"):                        # poker leaves; a sedge: arching blades
        n = 16 if kind == "strap" else 30
        for _ in range(n):
            side = rng.choice((-1, 1))
            x0 = c + rng.uniform(-2, 2) * s
            top = rng.uniform(0.05, 0.4) * px
            x2 = c + side * rng.uniform(0.15, 0.48) * px
            y2 = top + rng.uniform(0.15, 0.45) * px
            col = pick((0.3, 0.5, 0.2))
            w = (2.2 if kind == "strap" else 1.2) * s
            P.curve([(x0, px), (x0 + (x2 - x0) * 0.45, top), (x2, y2)], w, 0.6 * s, col)
            if kind == "grass" and rng.random() < 0.5:
                P.curve([(x0, px), (x0 + (x2 - x0) * 0.45, top), (x2, y2)], 0.5 * s, 0.3 * s, cols[3])
    elif kind == "sword":                                   # iris: a fan of straight blades
        for i in (0, 4, 1, 3, 2):
            a = (i - 2) * 0.28 + rng.uniform(-0.05, 0.05)
            L = px * rng.uniform(0.80, 0.97) * (1 - 0.12 * abs(i - 2))
            col = (dark, mid, light, mid, dark)[i]
            x0 = c + (i - 2) * 1.2 * s
            x2, y2 = c + math.sin(a) * L, px - math.cos(a) * L
            bend = (x2 - c) * 0.35                          # the outer leaves arch out a little
            P.curve([(x0, px), ((x0 + x2) / 2 - bend * 0.5, (px + y2) / 2), (x2 + bend * 0.3, y2)], 3.8 * s, 0.4 * s, col)
            P.curve([(x0 + 0.6 * s, px), ((x0 + x2) / 2 - bend * 0.5 + 0.6 * s, (px + y2) / 2), (x2 + bend * 0.3, y2)],
                    0.9 * s, 0.3 * s, _shade(col, 1.18))
    elif kind == "rush":                                    # soft rush: many thin upright stems
        for _ in range(34):
            x0 = c + rng.uniform(-0.10, 0.10) * px
            a = rng.uniform(-0.45, 0.45)
            L = px * rng.uniform(0.6, 0.98)
            x1, y1 = x0 + math.sin(a) * L, px - math.cos(a) * L
            P.line(x0, px, x1, y1, 1.7 * s, 0.5 * s, pick((0.25, 0.5, 0.25)))
            if rng.random() < 0.15:                           # a brown flower tuft partway up
                t = rng.uniform(0.6, 0.8)
                P.ell(x0 + (x1 - x0) * t + 0.6 * s, px + (y1 - px) * t, 0.9 * s, 1.2 * s, cols[3])
    return P


def flower_pic(kind, cols, seed, px=16):
    """A card of a flower (or a head of flowers); cols as each kind wants."""
    rng = np.random.default_rng(seed)
    P = Pic(px)
    c, s = px / 2, px / 16
    if kind == "single":                                    # busy lizzie: five flat petals, an eye
        petal, eye = cols[0], cols[1]
        a0 = rng.uniform(0, 1)
        for i in range(5):
            a = a0 + 2 * math.pi * i / 5
            P.ell(c + math.sin(a) * 3.6 * s, c - math.cos(a) * 3.6 * s, 2.9 * s, 3.4 * s,
                  petal if i % 2 else _shade(petal, 0.9), a)
        P.ell(c, c, 1.4 * s, 1.4 * s, _shade(petal, 0.78))
        P.ell(c, c, 0.7 * s, 0.7 * s, eye)
    elif kind == "four":                                    # begonia: two broad, two narrow, yellow eye
        petal = cols[0]
        P.ell(c - 2.8 * s, c, 2.6 * s, 3.2 * s, petal, 0.3)
        P.ell(c + 2.8 * s, c, 2.6 * s, 3.2 * s, _shade(petal, 0.92), -0.3)
        P.ell(c, c - 2.4 * s, 1.6 * s, 2.2 * s, _shade(petal, 0.85))
        P.ell(c, c + 2.4 * s, 1.6 * s, 2.2 * s, _shade(petal, 0.85))
        P.ell(c, c, 1.3 * s, 1.3 * s, (236, 200, 60))
    elif kind == "double":                                  # French marigold: a ragged double head
        base, lit, mid = cols[0], cols[1], cols[2]
        P.ell(c, c, 6.6 * s, 6.3 * s, base)
        for _ in range(22):
            r = rng.uniform(0, 5.6) * s
            a = rng.uniform(0, 2 * math.pi)
            P.ell(c + math.cos(a) * r, c + math.sin(a) * r, 1.5 * s, 2.1 * s, lit if rng.random() < 0.6 else mid, a)
        if len(cols) > 3:                                   # a bicolour's edge
            for i in range(12):
                a = 2 * math.pi * i / 12
                P.ell(c + math.cos(a) * 5.4 * s, c + math.sin(a) * 5.4 * s, 1.4 * s, 1.6 * s, cols[3], a)
        P.ell(c, c + 0.5 * s, 1.4 * s, 1.2 * s, _shade(base, 0.7))
    elif kind == "pansy":                                   # pansy: a face, a dark blotch
        up, lo, blotch = cols[0], cols[1], cols[2]
        P.ell(c - 2.6 * s, c - 2.8 * s, 3.0 * s, 3.3 * s, _shade(up, 0.9), -0.4)
        P.ell(c + 2.6 * s, c - 2.8 * s, 3.0 * s, 3.3 * s, up, 0.4)
        P.ell(c - 3.4 * s, c + 0.6 * s, 2.9 * s, 3.0 * s, lo, 0.9)
        P.ell(c + 3.4 * s, c + 0.6 * s, 2.9 * s, 3.0 * s, lo, -0.9)
        P.ell(c, c + 3.0 * s, 3.4 * s, 3.0 * s, lo)
        if blotch is not None:
            P.ell(c, c + 1.0 * s, 2.6 * s, 2.4 * s, blotch)
            for a in (-0.9, 0.0, 0.9):
                P.line(c, c + 1.0 * s, c + math.sin(a) * 4.5 * s, c + 1.0 * s + math.cos(a) * 4.0 * s, 1.0 * s, 0.4 * s, blotch)
        P.ell(c, c + 0.2 * s, 0.8 * s, 0.8 * s, (244, 206, 40))
    elif kind == "trumpet":                                 # petunia: a wide, lobed trumpet, a dark throat
        petal, throat = cols[0], cols[1]
        P.ell(c, c, 6.8 * s, 6.6 * s, petal)
        for i in range(5):                                  # shallow notches between the lobes
            a = 2 * math.pi * i / 5 + 0.3
            P.c[(np.hypot(P.xx - c - math.sin(a) * 7.0 * s, P.yy - c + math.cos(a) * 7.0 * s) < 1.5 * s)] = 0
            P.a[(np.hypot(P.xx - c - math.sin(a) * 7.0 * s, P.yy - c + math.cos(a) * 7.0 * s) < 1.5 * s)] = 0
            P.line(c, c, c + math.sin(a + 0.63) * 5 * s, c - math.cos(a + 0.63) * 5 * s, 0.7 * s, 0.4 * s, _shade(petal, 0.86))
        P.ell(c - 1.2 * s, c - 1.6 * s, 3.0 * s, 2.6 * s, tuple(min(255, int(v * 1.08 + 10)) for v in petal))
        P.ell(c, c, 2.8 * s, 2.8 * s, throat)
    elif kind == "ball":                                    # zonal geranium: a ball of florets
        lit, shade = cols[0], cols[1]
        for _ in range(34):
            r = math.sqrt(rng.uniform(0, 1)) * 5.8 * s
            a = rng.uniform(0, 2 * math.pi)
            x, y = c + math.cos(a) * r, c + math.sin(a) * r * 0.9
            col = shade if y > c + 1.5 * s or rng.random() < 0.2 else lit
            P.ell(x, y, 1.3 * s, 1.3 * s, col)
        for _ in range(5):                                  # a few florets' bright faces
            r = rng.uniform(0, 4) * s
            a = rng.uniform(math.pi, 2 * math.pi)
            P.ell(c + math.cos(a) * r, c + math.sin(a) * r, 0.9 * s, 0.9 * s, tuple(min(255, v + 24) for v in lit))
    elif kind == "lobelia":                                 # a sprinkle of tiny lipped flowers, white eyes
        blue = cols[0]
        for _ in range(int(cols[2]) if len(cols) > 2 else 7):
            x, y = rng.uniform(3, px - 3, 2)
            for k in (-1, 0, 1):
                P.ell(x + k * 1.3 * s, y + 0.9 * s, 0.9 * s, 1.3 * s, blue if k else _shade(blue, 0.85), k * 0.5)
            P.ell(x - 0.6 * s, y - 0.8 * s, 0.6 * s, 0.9 * s, _shade(blue, 0.8))
            P.ell(x + 0.6 * s, y - 0.8 * s, 0.6 * s, 0.9 * s, _shade(blue, 0.8))
            P.ell(x, y + 0.2 * s, 0.5 * s, 0.5 * s, cols[1])
    elif kind == "alyssum":                                 # sweet alyssum: domed white clusters
        white, shade = cols[0], cols[1]
        for _ in range(7):
            x, y = rng.uniform(3, px - 3, 2)
            for _ in range(9):
                dx, dy = rng.uniform(-2.2, 2.2) * s, rng.uniform(-1.8, 1.8) * s
                P.ell(x + dx, y + dy, 0.9 * s, 0.9 * s, shade if dy > 0.8 * s else white)
    elif kind == "iris":                                    # yellow flag: three falls, standards up
        yel, vein = cols[0], cols[1]
        for a in (-2.1, 0.0, 2.1):
            P.ell(c + math.sin(a) * 3.6 * s, c + 1.8 * s - math.cos(a) * 1.0 * s + 2.0 * s, 2.0 * s, 3.4 * s,
                  yel if a else _shade(yel, 0.92), a * 0.6)
        P.line(c, c + 2 * s, c, c + 6.4 * s, 0.8 * s, 0.4 * s, vein)
        for k in (-1, 1):
            P.ell(c + k * 1.6 * s, c - 2.2 * s, 1.2 * s, 3.0 * s, _shade(yel, 0.88), k * 0.35)
        P.ell(c, c - 0.6 * s, 1.0 * s, 2.6 * s, _shade(yel, 0.8))
    return P


def spike_pic(kind, cols, seed, w=12, h=48):
    """A tall card: a flower spike on its stem (bottom of the picture: the stem's foot)."""
    rng = np.random.default_rng(seed)
    P = Pic(w, h)
    c, s = w / 2, w / 12
    stem = cols[-1]
    if kind == "salvia":                                    # scarlet: florets and bracts up a spike
        P.line(c, h, c, h * 0.45, 1.6 * s, 1.4 * s, stem)
        lit, shade = cols[0], cols[1]
        y = h * 0.62
        while y > h * 0.08:
            t = (h * 0.62 - y) / (h * 0.54)
            wd = (5.2 - 3.8 * t) * s
            P.ell(c, y + 1.0 * s, wd * 0.45, 1.6 * s, _shade(shade, 0.8))        # the bracts, dark
            for k in (-1, 1):
                P.ell(c + k * wd * 0.5, y, max(0.8 * s, wd * 0.3), 2.2 * s, lit if k > 0 else shade, k * 0.6)
            y -= 2.6 * s
        P.ell(c, h * 0.07, 1.3 * s, 2.0 * s, shade)
    elif kind == "lavender":                                # whorls up a long grey stem, gaps low down
        P.line(c, h, c + rng.uniform(-1, 1), h * 0.48, 0.9 * s, 0.8 * s, stem)
        lit, shade = cols[0], cols[1]
        y, gap = h * 0.50, 3.2 * s
        while y > h * 0.04:
            P.ell(c - 0.4 * s, y, 1.8 * s, 1.6 * s, shade)
            P.ell(c + 0.4 * s, y - 0.4 * s, 1.4 * s, 1.3 * s, lit)
            y -= gap
            gap = max(2.0 * s, gap * 0.8)
    elif kind == "lupin":                                   # a spire of pea flowers, buds at the top
        P.line(c, h, c, h * 0.55, 1.8 * s, 1.6 * s, stem)
        lit, shade, keel = cols[0], cols[1], cols[2]
        y = h * 0.60
        pale = tuple(int(a * 0.55 + b * 0.45) for a, b in zip(lit, (236, 236, 214)))
        while y > h * 0.04:
            t = (h * 0.60 - y) / (h * 0.56)
            wd = (6.0 * (1 - t) ** 1.2 + 0.8) * s * (0.8 if t < 0.06 else 1.0)
            bud = t > 0.80
            for k in (-1, 1):                              # a pair of flowers: the standard lit, the keel shaded
                col = pale if bud else (lit if k > 0 else shade)
                P.ell(c + k * wd * 0.42, y, max(0.7 * s, wd * 0.42), 1.5 * s, col, k * 0.35)
                if not bud:
                    P.ell(c + k * wd * 0.42, y + 1.0 * s, max(0.5 * s, wd * 0.3), 0.6 * s, _shade(shade, 0.8), k * 0.35)
            if not bud and rng.random() < 0.5:
                P.ell(c + rng.uniform(-1, 1) * s, y + 0.5 * s, 0.7 * s, 0.5 * s, keel)
            y -= 2.3 * s
    elif kind == "poker":                                   # a red hot poker: drooping tubes, red to yellow
        P.line(c, h, c, h * 0.5, 1.6 * s, 1.4 * s, stem)
        top, middle, bottom = cols[0], cols[1], cols[2]
        y = h * 0.56
        while y > h * 0.04:
            t = (h * 0.56 - y) / (h * 0.52)
            col = bottom if t < 0.35 else middle if t < 0.68 else top
            if t > 0.92:
                col = _shade(top, 0.8)
            wd = (4.6 if t < 0.85 else 3.0) * s
            for k in (-1, 0, 1):
                P.ell(c + k * wd * 0.45, y + 0.6 * s, 0.9 * s, 2.4 * s, col if k else _shade(col, 0.88), -k * 0.15)
            y -= 2.0 * s
    elif kind == "hebe":                                    # a short tapering bottle-brush, paler tip
        P.line(c, h, c, h * 0.6, 1.2 * s, 1.0 * s, stem)
        lit, pale = cols[0], cols[1]
        y = h * 0.62
        while y > h * 0.10:
            t = (h * 0.62 - y) / (h * 0.52)
            wd = (4.6 - 3.0 * t) * s
            for _ in range(3):
                P.ell(c + rng.uniform(-wd, wd) * 0.5, y + rng.uniform(-1, 1) * s, 1.1 * s, 1.1 * s,
                      pale if t > 0.65 else lit)
            y -= 1.4 * s
    return P


# --- geometry batched by material (one object a material) -------------------------------------
class Batch:
    def __init__(self):
        self.parts = {}

    def _add(self, mat, pts, faces, uvs):
        P, F, U = self.parts.setdefault(mat.name, (mat, [], [], []))[1:]
        base = len(P)
        P.extend(pts)
        F.extend([[i + base for i in f] for f in faces])
        U.extend(uvs)

    def quad(self, p0, u, v, mat, normal, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
        p0, u, v = np.array(p0, float), np.array(u, float), np.array(v, float)
        corners = [p0, p0 + u, p0 + u + v, p0 + v]
        f = so._outward(corners, [0, 1, 2, 3], sum(corners) / 4 - np.array(normal, float))
        self._add(mat, [tuple(c) for c in corners], [f], [[uv[i] for i in f]])

    def card(self, centre, n, size, mat, spin=0.0, aspect=1.0):
        """A square card (size, or size x size*aspect) centred on `centre`, facing n, turned `spin`."""
        n = _unit(n)
        u = np.cross(n, UP)
        u = _unit(u) if np.linalg.norm(u) > 1e-3 else np.array((1.0, 0, 0))
        v = -np.cross(n, u)
        u, v = u * math.cos(spin) + v * math.sin(spin), -u * math.sin(spin) + v * math.cos(spin)
        w, h = size, size * aspect
        self.quad(tuple(np.asarray(centre) - u * w / 2 - v * h / 2), tuple(u * w), tuple(v * h), mat, tuple(n))

    def upright(self, foot, axis, width, length, mat, turn):
        """Two crossed cards standing from `foot` along `axis` (a spike, a stem, a tuft)."""
        axis = _unit(axis)
        for a in (turn, turn + math.pi / 2):
            side = np.array((math.cos(a), math.sin(a), 0.0))
            side = _unit(side - axis * np.dot(side, axis))
            nrm = np.cross(side, axis)
            self.quad(tuple(np.asarray(foot) - side * width / 2), tuple(side * width), tuple(axis * length), mat, tuple(nrm))

    def dome(self, cx, cy, r, h, mat, rng, sides=10, rings=4, jitter=0.08):
        """A low dome (half an ellipsoid) on the ground: a plant's core."""
        pts, rows = [], []
        for k in range(rings + 1):
            e = (math.pi / 2) * k / rings
            if k == rings:
                rows.append([len(pts)])
                pts.append((cx, cy, h * rng.uniform(0.95, 1.05)))
                continue
            row = []
            for i in range(sides):
                t = 2 * math.pi * (i + 0.5 * (k % 2)) / sides
                f = 1 + jitter * rng.uniform(-1, 1)
                row.append(len(pts))
                pts.append((cx + r * f * math.cos(e) * math.cos(t), cy + r * f * math.cos(e) * math.sin(t), h * math.sin(e)))
            rows.append(row)
        faces = []
        inside = (cx, cy, h * 0.3)
        for a, b in zip(rows, rows[1:]):
            for i in range(sides):
                f = [a[i], a[(i + 1) % sides], b[0]] if len(b) == 1 else [a[i], a[(i + 1) % sides], b[(i + 1) % sides], b[i]]
                faces.append(so._outward(pts, f, inside))
        self._add(mat, pts, faces, [[(0, 0)] * len(f) for f in faces])

    def flush(self):
        for _name, (mat, P, F, U) in self.parts.items():
            so._mesh(P, F, U, mat, "plants")
        self.parts = {}


def clip_to_square():
    """Every part cut at the square's edges and at the ground (street_objects.piece()'s bisect, no shift)."""
    import bmesh
    from mathutils import Matrix, Vector
    bpy.context.view_layer.update()
    eps = 1e-4
    planes = [((0, 0, 0), (-1, 0, 0)), ((1, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, -1, 0), (0, -1, 0)),
              ((0, 0, 0), (0, 0, -1))]
    for o in list(so.PARTS):
        me = o.data
        me.transform(o.matrix_world)
        o.matrix_world = Matrix.Identity(4)
        bm = bmesh.new()
        bm.from_mesh(me)
        for co, no in planes:
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=Vector(co),
                                   plane_no=Vector(no), clear_outer=True, dist=eps)
        bm.to_mesh(me)
        bm.free()
        me.update()
        if not me.polygons:
            so.PARTS.remove(o)
            bpy.data.objects.remove(o)


# --- materials, made once a slot (scene() starts every slot from an empty file) ------------------
_MATS: dict = {}


def _begin():
    """A slot's start: its materials afresh, and rays let through many cut-out cards (Cycles' default
    of 8 transparent bounces ended a ray behind a stack of leaf cards black: dark specks and lines)."""
    _MATS.clear()
    bpy.context.scene.cycles.transparent_max_bounces = 128


def card_mat(key, painter):
    """A cut-out card material from a picture (painter() -> Pic), cached by key."""
    if key not in _MATS:
        img = painter().image(f"gp_{key}")
        _MATS[key] = go._clamp_edges(so.material(f"gp_{key}", image=img, interp="Linear", alpha=img, grime=0.0))
    return _MATS[key]


def flat_mat(key, colour, grime=0.05, pattern=None):
    if key not in _MATS:
        _MATS[key] = so.material(f"gp_{key}", colour, grime=grime, pattern=pattern)
    return _MATS[key]


def leaves(name, kind, cols, k, px=32):
    return card_mat(f"leaf_{name}_{k}", lambda: leaf_pic(kind, cols, 1000 + 17 * k + len(name), px))


def blooms(name, kind, cols, k, px=16):
    return card_mat(f"fl_{name}_{k}", lambda: flower_pic(kind, cols, 2000 + 31 * k + len(name), px))


def spikes(name, kind, cols, k, w=12, h=48):
    return card_mat(f"sp_{name}_{k}", lambda: spike_pic(kind, cols, 3000 + 13 * k + len(name), w, h))


# --- the plants ----------------------------------------------------------------------------------
# Colours, sRGB.
MARI_LEAF = ((34, 58, 28), (50, 82, 38), (72, 106, 50))
LIZZIE_LEAF = ((44, 86, 40), (62, 112, 50), (92, 142, 66))
GERANIUM_LEAF = ((52, 92, 42), (72, 118, 54), (100, 146, 72), (58, 66, 38))
PANSY_LEAF = ((38, 78, 36), (56, 100, 46), (80, 124, 60))
BEGONIA_LEAF = ((70, 32, 30), (112, 52, 42), (196, 124, 100))
PETUNIA_LEAF = ((50, 90, 42), (68, 112, 52), (92, 136, 66))
EDGING_LEAF = ((34, 70, 34), (50, 92, 44), (70, 112, 56))
SALVIA_LEAF = ((40, 72, 36), (58, 96, 46), (82, 120, 60))
LAVENDER_LEAF = ((82, 98, 80), (108, 124, 102), (136, 150, 126))
HEBE_LEAF = ((34, 76, 36), (52, 102, 48), (112, 152, 92))
POKER_LEAF = ((62, 86, 52), (84, 110, 64), (112, 134, 82))
LUPIN_LEAF = ((48, 88, 46), (66, 112, 58), (96, 140, 80))
HOSTA_LEAF = ((60, 98, 72), (88, 130, 98), (124, 160, 126))
SEDGE_LEAF = ((96, 112, 48), (140, 150, 66), (176, 172, 86), (206, 196, 120))

ORANGE = ((214, 100, 16), (240, 134, 24), (226, 116, 20))
MAHOGANY = ((122, 30, 18), (152, 42, 22), (134, 36, 20), (236, 132, 26))     # red-brown, an orange edge
YELLOW = ((226, 172, 22), (248, 210, 40), (238, 192, 30))
LEMON_ORANGE = ((230, 140, 22), (250, 196, 40), (240, 164, 30))
SCARLET = ((226, 36, 36), (164, 20, 28))


def _cam_facing(n, f=0.8):
    return _unit(np.asarray(n) + f * CAM + 0.35 * UP)


def bedding_plant(B, cx, cy, sp, seed):
    """One bedding plant (a mound of leaves, its flowers) at (cx, cy), all of it from `seed`."""
    rng = random.Random(seed)
    r = sp["r"] * rng.uniform(0.9, 1.1)
    h = sp["h"] * rng.uniform(0.88, 1.08)
    name = sp["name"]
    core = flat_mat(f"core_{name}", None, grime=0.04, pattern=go.speckle(sp["leaf"][1][0], sp["leaf"][1][1], 18.0))
    B.dome(cx, cy, r * 0.82, h * 0.78, core, rng)
    lmats = [leaves(name, sp["leaf"][0], sp["leaf"][1], k) for k in range(4)]
    ls = sp["lsize"]
    for _ in range(sp["nleaf"]):
        e = math.asin(rng.uniform(0.0, 0.97))
        t = rng.uniform(0, 2 * math.pi)
        f = rng.uniform(0.9, 1.04)
        p = np.array((cx + r * math.cos(e) * math.cos(t) * f, cy + r * math.cos(e) * math.sin(t) * f, h * 0.82 * math.sin(e) * f))
        n = _unit((math.cos(e) * math.cos(t) / r, math.cos(e) * math.sin(t) / r, math.sin(e) / h + 1.5))
        p[2] = max(p[2], ls * 0.3)
        B.card(p, n, ls * rng.uniform(0.85, 1.15), rng.choice(lmats), rng.uniform(0, 2 * math.pi))
    var = sp["varieties"]
    vi = rng.choices(range(len(var)), weights=[v[0] for v in var])[0]
    _w, kind, cols = var[vi]
    mode = sp.get("mode", "top")
    if mode == "top":
        fm = [blooms(f"{name}_{vi}", kind, cols, k) for k in range(2)]
        for _ in range(sp["nflower"]):
            e = math.asin(rng.uniform(0.25, 1.0))
            t = rng.uniform(0, 2 * math.pi)
            p = np.array((cx + r * math.cos(e) * math.cos(t) * 0.98, cy + r * math.cos(e) * math.sin(t) * 0.98,
                          h * 0.86 * math.sin(e) + 0.012))
            n = _unit(0.35 * _unit((math.cos(e) * math.cos(t), math.cos(e) * math.sin(t), math.sin(e) * 1.5)) + CAM)
            B.card(p, n, sp["fsize"] * rng.uniform(0.85, 1.15), rng.choice(fm), rng.uniform(-0.5, 0.5))
    elif mode == "head":                                   # geranium: heads on stalks above the leaves
        fm = [blooms(f"{name}_{vi}", kind, cols, k, 20) for k in range(3)]
        stalk = flat_mat(f"stalk_{name}", (58, 90, 44), grime=0.04)
        for _ in range(sp["nflower"]):
            t = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(0.0, 0.5) * r
            top = np.array((cx + d * math.cos(t), cy + d * math.sin(t), h + rng.uniform(0.03, 0.08)))
            foot = np.array((cx + d * 0.5 * math.cos(t), cy + d * 0.5 * math.sin(t), h * 0.5))
            B.upright(foot, top - foot, 0.016, float(np.linalg.norm(top - foot)), stalk, rng.uniform(0, 3))
            B.card(top, _cam_facing(UP * 0.2, 1.0), sp["fsize"] * rng.uniform(0.9, 1.1), rng.choice(fm), rng.uniform(-0.3, 0.3))
    elif mode == "spike":                                  # salvia: spikes standing out of the mound
        fm = [spikes(f"{name}_{vi}", kind, cols, k) for k in range(3)]
        for _ in range(sp["nflower"]):
            t = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(0.0, 0.7) * r
            foot = np.array((cx + d * math.cos(t), cy + d * math.sin(t), h * 0.35))
            axis = _unit((math.cos(t) * d / r * 0.35, math.sin(t) * d / r * 0.35, 1.0))
            L = sp["spike_len"] * rng.uniform(0.85, 1.1)
            B.upright(foot, axis, L * 0.25, L, rng.choice(fm), rng.uniform(0, 3))


BEDS = {
    "french_marigolds_orange": dict(n=4, r=0.155, h=0.21, leaf=("ferny", MARI_LEAF), nleaf=16, lsize=0.10,
                                    varieties=[(3, "double", ORANGE), (2, "double", MAHOGANY), (1, "double", MAHOGANY[:3])],
                                    nflower=9, fsize=0.075),
    "french_marigolds_yellow": dict(n=4, r=0.155, h=0.21, leaf=("ferny", MARI_LEAF), nleaf=16, lsize=0.10,
                                    varieties=[(3, "double", YELLOW), (2, "double", LEMON_ORANGE), (1, "double", ORANGE)],
                                    nflower=9, fsize=0.075),
    "busy_lizzies_mixed": dict(n=4, r=0.175, h=0.17, leaf=("oval", LIZZIE_LEAF), nleaf=14, lsize=0.09,
                               varieties=[(1, "single", ((238, 96, 160), (250, 220, 236))),
                                          (1, "single", ((216, 36, 52), (250, 200, 200))),
                                          (1, "single", ((246, 244, 244), (246, 210, 220))),
                                          (1, "single", ((248, 140, 112), (252, 220, 200)))],
                               nflower=12, fsize=0.07),
    "busy_lizzies_pink": dict(n=4, r=0.175, h=0.17, leaf=("oval", LIZZIE_LEAF), nleaf=14, lsize=0.09,
                              varieties=[(2, "single", ((238, 96, 160), (250, 220, 236))),
                                         (1, "single", ((248, 172, 204), (252, 236, 244))),
                                         (1, "single", ((206, 48, 118), (246, 190, 220))),
                                         (1, "single", ((246, 244, 244), (246, 200, 220)))],
                              nflower=12, fsize=0.07),
    "geraniums_red": dict(n=3, r=0.225, h=0.25, leaf=("round", GERANIUM_LEAF), nleaf=24, lsize=0.13,
                          varieties=[(1, "ball", SCARLET)], mode="head", nflower=4, fsize=0.11),
    "pansies": dict(n=4, r=0.165, h=0.11, leaf=("oval", PANSY_LEAF), nleaf=15, lsize=0.09,
                    varieties=[(1, "pansy", ((104, 52, 160), (96, 46, 150), (36, 18, 58))),
                               (1, "pansy", ((248, 216, 44), (248, 210, 40), (72, 40, 48))),
                               (1, "pansy", ((242, 240, 236), (240, 238, 232), (86, 52, 120))),
                               (1, "pansy", ((140, 96, 196), (248, 214, 50), None))],
                    nflower=7, fsize=0.075),
    "begonias": dict(n=4, r=0.165, h=0.17, leaf=("glossy", BEGONIA_LEAF), nleaf=16, lsize=0.085,
                     varieties=[(1, "four", ((242, 128, 160),)), (1, "four", ((216, 44, 56),)),
                                (1, "four", ((250, 186, 200),))],
                     nflower=16, fsize=0.055),
    "petunias": dict(n=3, r=0.25, h=0.17, leaf=("oval", PETUNIA_LEAF), nleaf=24, lsize=0.10,
                     varieties=[(3, "trumpet", ((126, 52, 156), (70, 24, 90))),
                                (1, "trumpet", ((232, 104, 172), (150, 40, 100))),
                                (1, "trumpet", ((244, 242, 244), (226, 210, 120)))],
                     nflower=9, fsize=0.09),
    "salvias": dict(n=4, r=0.16, h=0.16, leaf=("oval", SALVIA_LEAF), nleaf=12, lsize=0.08,
                    varieties=[(1, "salvia", ((226, 34, 32), (168, 18, 24), (40, 66, 32)))], mode="spike",
                    nflower=3, spike_len=0.22),
}
for _k, _v in BEDS.items():
    _v["name"] = _k


def poisson_torus(rng, count, dmin):
    """Up to `count` points in the square, no two closer than dmin measured round its edges."""
    pts = []
    for _ in range(4000):
        if len(pts) >= count:
            break
        p = (rng.random(), rng.random())
        if all(min(abs(p[0] - q[0]), 1 - abs(p[0] - q[0])) ** 2 + min(abs(p[1] - q[1]), 1 - abs(p[1] - q[1])) ** 2
               >= dmin * dmin for q in pts):
            pts.append(p)
    return pts


def fill_holes(rng, pts, gap):
    """More points where the square (as a torus) is farther than `gap` from every point: the holes a
    Poisson spacing leaves, which show as soil in the same place on every square of a bed."""
    g = (np.arange(24) + 0.5) / 24
    gx, gy = np.meshgrid(g, g)
    pts = list(pts)
    for _ in range(40):
        p = np.array(pts)
        dx = np.abs(gx[..., None] - p[:, 0])
        dy = np.abs(gy[..., None] - p[:, 1])
        d = np.hypot(np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy)).min(axis=-1)
        i = np.unravel_index(int(d.argmax()), d.shape)
        if d[i] <= gap:
            break
        pts.append((float(gx[i]) + rng.uniform(-0.01, 0.01), float(gy[i]) + rng.uniform(-0.01, 0.01)))
    return pts


def tiled(B, plants, reach, draw):
    """Each plant (cx, cy, ...) drawn wherever it, or its copy a square away, reaches the square."""
    for pl in plants:
        cx, cy = pl[0], pl[1]
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                x, y = cx + ox, cy + oy
                if x + reach > 0 and x - reach < 1 and y + reach > 0 and y - reach < 1:
                    draw(B, x, y, *pl[2:])


def bed(name, seed):
    """A square of a bed of one plant, as a torus (module docstring)."""
    _begin()
    sp = BEDS[name]
    rng = random.Random(seed)
    n = sp["n"]
    pts = fill_holes(rng, poisson_torus(rng, n * n, 0.80 / n), sp["r"] * 0.9)
    B = Batch()
    plants = [(x, y, rng.randrange(1 << 30)) for x, y in pts]
    tiled(B, plants, sp["r"] * 1.15 + sp["lsize"],
          lambda b, x, y, s: bedding_plant(b, x, y, sp, s))
    B.flush()
    clip_to_square()
    return {"geometry": []}


def edging(seed):
    """Lobelia and alyssum: low cushions, blue and white in drifts, a bed edge."""
    _begin()
    rng = random.Random(seed)
    pts = fill_holes(rng, poisson_torus(rng, 30, 0.15), 0.09)
    lob = dict(name="lobelia", r=0.115, h=0.075, leaf=("oval", EDGING_LEAF), nleaf=10, lsize=0.055,
               varieties=[(3, "lobelia", ((50, 72, 196), (240, 240, 250), 9)), (1, "lobelia", ((92, 112, 222), (244, 244, 250), 9))],
               nflower=6, fsize=0.07)
    aly = dict(name="alyssum", r=0.115, h=0.08, leaf=("oval", EDGING_LEAF), nleaf=8, lsize=0.055,
               varieties=[(1, "alyssum", ((246, 246, 240), (206, 208, 204)))], nflower=7, fsize=0.07)
    B = Batch()
    # blue and white in drifts: which by a slow wave over the square, periodic so the drifts join
    plants = [(x, y, rng.randrange(1 << 30), lob if math.sin(2 * math.pi * (x + 0.6 * y)) + rng.uniform(-0.5, 0.5) > 0 else aly)
              for x, y in pts]
    tiled(B, plants, 0.17, lambda b, x, y, s, sp: bedding_plant(b, x, y, sp, s))
    B.flush()
    clip_to_square()
    return {"geometry": []}


def mixed(seed):
    """A council bed: red geraniums on a 0.5 m grid, French marigolds between them, lobelia in the
    gaps (a 4 x 4 pattern a square, so a run of squares repeats it)."""
    _begin()
    rng = random.Random(seed)
    ger = dict(BEDS["geraniums_red"], r=0.17)
    mar = dict(BEDS["french_marigolds_orange"], r=0.13, varieties=[(1, "double", ORANGE), (1, "double", YELLOW)])
    mar["name"] = "mixed_marigold"
    mar["nflower"], mar["fsize"] = 5, 0.07
    lob = dict(name="lobelia", r=0.11, h=0.08, leaf=("oval", EDGING_LEAF), nleaf=8, lsize=0.05,
               varieties=[(1, "lobelia", ((50, 72, 196), (240, 240, 250), 9))], nflower=6, fsize=0.07)
    plants = []
    for i in range(4):
        for j in range(4):
            sp = ger if i % 2 and j % 2 else mar if (i + j) % 2 else lob
            plants.append(((i + 0.5) / 4 + rng.uniform(-0.02, 0.02), (j + 0.5) / 4 + rng.uniform(-0.02, 0.02),
                           rng.randrange(1 << 30), sp))
    B = Batch()
    tiled(B, plants, 0.32, lambda b, x, y, s, sp: bedding_plant(b, x, y, sp, s))
    B.flush()
    clip_to_square()
    return {"geometry": []}


def heather(seed):
    """Winter heathers: low dense mounds, each its own colour (pink, purple, white; one in four
    gold-leaved), flowers all over them."""
    _begin()
    rng = random.Random(seed)
    kinds = [(4, "pink", ((46, 76, 42), (64, 96, 52), (86, 116, 66), (214, 98, 160), 24)),
             (3, "purple", ((42, 70, 40), (58, 90, 50), (80, 108, 62), (150, 66, 150), 24)),
             (1, "red", ((40, 68, 38), (56, 86, 48), (76, 104, 60), (196, 60, 110), 24))]
    gold = (0, "gold", ((112, 98, 38), (150, 128, 46), (182, 158, 66), (204, 120, 160), 4))
    pts = fill_holes(rng, poisson_torus(rng, 9, 0.29), 0.21)
    B = Batch()
    plants = []
    for k, (x, y) in enumerate(pts):
        _w, nm, cols = gold if k == 0 and rng.random() < 0.7 else rng.choices(kinds, weights=[q[0] for q in kinds])[0]
        plants.append((x, y, rng.randrange(1 << 30), nm, cols))

    def mound(b, x, y, s, nm, cols):
        sp = dict(name=f"heather_{nm}", r=0.22, h=0.22, leaf=("heath", cols), nleaf=36, lsize=0.11,
                  varieties=[(1, "single", ((0, 0, 0), (0, 0, 0)))], nflower=0, fsize=0.0)
        bedding_plant(b, x, y, sp, s)
    tiled(B, plants, 0.36, mound)
    B.flush()
    clip_to_square()
    return {"geometry": []}


def lavender(seed):
    """A lavender: a grey-green dome, its flower spikes standing out of it all over, purple."""
    _begin()
    rng = random.Random(seed)
    B = Batch()
    core = flat_mat("lav_core", None, grime=0.05, pattern=go.speckle(LAVENDER_LEAF[0], LAVENDER_LEAF[1], 40.0))
    r, h = 0.40, 0.28
    B.dome(0.5, 0.5, r * 0.85, h * 0.85, core, rng, sides=12)
    lm = [leaves("lavender", "needle", LAVENDER_LEAF, k) for k in range(4)]
    for _ in range(80):
        e = math.asin(rng.uniform(0.0, 0.97))
        t = rng.uniform(0, 2 * math.pi)
        p = np.array((0.5 + r * math.cos(e) * math.cos(t), 0.5 + r * math.cos(e) * math.sin(t), h * math.sin(e)))
        n = _unit(_unit((math.cos(e) * math.cos(t), math.cos(e) * math.sin(t), math.sin(e) * 1.5 + 0.5)) + 0.5 * CAM)
        p[2] = max(p[2], 0.05)
        B.card(p, n, 0.14 * rng.uniform(0.85, 1.15), rng.choice(lm), rng.uniform(-0.6, 0.6))
    sm = [spikes("lavender", "lavender", ((116, 80, 176), (80, 54, 136), (104, 118, 92)), k, 10, 48) for k in range(3)]
    for _ in range(220):
        t = rng.uniform(0, 2 * math.pi) if rng.random() < 0.5 else rng.uniform(-0.6, 2.2)   # more over the front
        d = math.sqrt(rng.uniform(0, 1)) * r * 0.92
        foot = np.array((0.5 + d * math.cos(t), 0.5 + d * math.sin(t), h * math.sqrt(max(0.0, 1 - (d / r) ** 2)) * 0.75))
        axis = _unit((math.cos(t) * d / r * 0.45, math.sin(t) * d / r * 0.45, 1.0))
        L = rng.uniform(0.17, 0.22)
        B.upright(foot, axis, L * 0.28, L * 1.25, rng.choice(sm), rng.uniform(0, 3))
    B.flush()
    clip_to_square()
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.38, 0.55)]}


def hebe(seed):
    """A hebe: a rounded evergreen shrub, glossy small leaves, a few short mauve spikes."""
    _begin()
    rng = random.Random(seed)
    B = Batch()
    core = flat_mat("hebe_core", None, grime=0.05, pattern=go.speckle(HEBE_LEAF[0], HEBE_LEAF[1], 40.0))
    r, h = 0.40, 0.56
    B.dome(0.5, 0.5, r * 0.88, h * 0.9, core, rng, sides=12, rings=5)
    lm = [leaves("hebe", "smallgloss", HEBE_LEAF, k) for k in range(4)]
    for _ in range(110):
        e = math.asin(rng.uniform(0.0, 0.98))
        t = rng.uniform(0, 2 * math.pi)
        f = rng.uniform(0.92, 1.04)
        p = np.array((0.5 + r * math.cos(e) * math.cos(t) * f, 0.5 + r * math.cos(e) * math.sin(t) * f, h * math.sin(e) * f))
        n = _unit(_unit((math.cos(e) * math.cos(t) / r, math.cos(e) * math.sin(t) / r, math.sin(e) / h)) + 0.5 * CAM)
        p[2] = max(p[2], 0.06)
        B.card(p, n, 0.15 * rng.uniform(0.85, 1.15), rng.choice(lm), rng.uniform(0, 2 * math.pi))
    sm = [spikes("hebe", "hebe", ((176, 116, 196), (226, 206, 236), (60, 96, 50)), k, 10, 30) for k in range(2)]
    for _ in range(22):
        e = rng.uniform(0.35, 1.3)
        t = rng.uniform(-0.6, 2.2)                         # mostly on the side the camera sees
        p = np.array((0.5 + r * math.cos(e) * math.cos(t) * 0.95, 0.5 + r * math.cos(e) * math.sin(t) * 0.95,
                      h * math.sin(e) * 0.95))
        axis = _unit((math.cos(e) * math.cos(t) * 0.8, math.cos(e) * math.sin(t) * 0.8, 1.0))
        B.upright(p, axis, 0.045, 0.13, rng.choice(sm), rng.uniform(0, 3))
    B.flush()
    clip_to_square()
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.40, 0.60)]}


def pokers_lupins(seed):
    """Tall perennials: a red hot poker clump (arching strap leaves, three pokers) at the back left, a
    lupin (a mound of palmate leaves, three spires, pink and blue) at the front right."""
    _begin()
    rng = random.Random(seed)
    B = Batch()
    stalk = flat_mat("pk_stalk", (78, 110, 58), grime=0.04)
    # the poker: strap leaves in crossed cards, its spikes on tall bare stalks
    straps = [leaves("poker", "strap", POKER_LEAF, k, 48) for k in range(4)]
    px, py = 0.36, 0.38
    for k in range(4):
        B.upright((px + rng.uniform(-0.04, 0.04), py + rng.uniform(-0.04, 0.04), 0.0), UP, 0.58, 0.50,
                  straps[k], k * math.pi / 4 + rng.uniform(0, 0.3))
    pm = [spikes("poker", "poker", ((214, 52, 24), (240, 120, 28), (240, 206, 84), (78, 110, 58)), k, 12, 48)
          for k in range(3)]
    for k, (dx, dy, top) in enumerate(((-0.07, 0.02, 0.86), (0.06, -0.05, 0.80), (0.02, 0.07, 0.72))):
        foot = np.array((px + dx * 0.3, py + dy * 0.3, 0.05))
        tip = np.array((px + dx, py + dy, top))
        L = float(np.linalg.norm(tip - foot))
        axis = _unit(tip - foot)
        B.upright(foot, axis, 0.012, L - 0.30, stalk, rng.uniform(0, 3))             # the bare stalk
        B.upright(tip - axis * 0.36, axis, 0.08, 0.36, pm[k], rng.uniform(0, 3))    # the poker (its stem in the picture)
    # the lupin: palmate leaves in a mound, three spires
    lx, ly = 0.60, 0.60
    core = flat_mat("lu_core", None, grime=0.04, pattern=go.speckle(LUPIN_LEAF[0], LUPIN_LEAF[1], 18.0))
    B.dome(lx, ly, 0.13, 0.17, core, rng, sides=10)
    lm = [leaves("lupin", "palmate", LUPIN_LEAF, k) for k in range(3)]
    for _ in range(26):
        t = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0.04, 0.23)
        z = 0.28 - d * 0.9 + rng.uniform(-0.04, 0.04)
        n = _unit(np.array((math.cos(t) * d * 2.5, math.sin(t) * d * 2.5, 1.0)) + 0.3 * CAM)
        B.card((lx + d * math.cos(t), ly + d * math.sin(t), max(z, 0.07)), n, 0.17 * rng.uniform(0.85, 1.1),
               rng.choice(lm), rng.uniform(0, 6))
    pink = ((222, 130, 172), (176, 78, 128), (244, 232, 236), (66, 104, 54))
    blue = ((112, 118, 196), (72, 78, 152), (236, 236, 244), (66, 104, 54))
    sp = [spikes("lupin_pink", "lupin", pink, 0, 14, 56), spikes("lupin_blue", "lupin", blue, 1, 14, 56),
          spikes("lupin_pink2", "lupin", pink, 2, 14, 56)]
    for k, (dx, dy, top) in enumerate(((-0.06, -0.04, 0.78), (0.07, 0.02, 0.72), (-0.01, 0.08, 0.64))):
        foot = np.array((lx + dx * 0.4, ly + dy * 0.4, 0.12))
        tip = np.array((lx + dx, ly + dy, top))
        B.upright(foot, tip - foot, 0.12, float(np.linalg.norm(tip - foot)), sp[k], rng.uniform(0, 3))
    B.flush()
    clip_to_square()
    return {"geometry": [("cylinder", 0.5, 0.5, 0.0, 0.38, 0.90)]}


def hostas_grass(seed):
    """A hosta clump (broad blue-green leaves arching out of its crown, an inner and an outer ring)
    at the front, a low clump of gold-green sedge behind it."""
    _begin()
    rng = random.Random(seed)
    B = Batch()
    hx, hy = 0.42, 0.58
    core = flat_mat("ho_core", None, grime=0.05, pattern=go.speckle(HOSTA_LEAF[0], HOSTA_LEAF[1], 30.0))
    B.dome(hx, hy, 0.14, 0.20, core, rng, sides=10)
    lm = [leaves("hosta", "hosta", HOSTA_LEAF, k) for k in range(3)]
    for k in range(20):                                     # a loose mound, not a rosette: leaves every
        t = rng.uniform(0, 2 * math.pi)                     # way, overlapping, each turned and tipped a little
        inner = k % 2
        tilt = rng.uniform(0.35, 0.75) if inner else rng.uniform(0.8, 1.15)   # from upright
        d = np.array((math.cos(t), math.sin(t), 0.0))
        L = rng.uniform(0.21, 0.27) if inner else rng.uniform(0.25, 0.32)
        axis = _unit(d * math.sin(tilt) + UP * math.cos(tilt))
        foot = np.array((hx, hy, 0.10 if inner else 0.07)) + d * rng.uniform(0.0, 0.08)
        tw = t + rng.uniform(-0.45, 0.45)
        side = np.array((-math.sin(tw), math.cos(tw), rng.uniform(-0.35, 0.35)))
        side = _unit(side - axis * np.dot(side, axis))
        nrm = np.cross(side, axis)
        if nrm[2] < 0:
            nrm = -nrm
        w = L * 0.82
        axis2 = _unit(d * math.sin(tilt + 0.55) + UP * math.cos(tilt + 0.55))       # the blade bends out
        mat = rng.choice(lm)
        B.quad(tuple(foot - side * w / 2), tuple(side * w), tuple(axis * L * 0.45), mat, tuple(nrm),
               uv=((0, 0), (1, 0), (1, 0.45), (0, 0.45)))
        mid = foot + axis * L * 0.45
        nrm2 = np.cross(side, axis2)
        if nrm2[2] < 0:
            nrm2 = -nrm2
        B.quad(tuple(mid - side * w / 2), tuple(side * w), tuple(axis2 * L * 0.55), mat, tuple(nrm2),
               uv=((0, 0.45), (1, 0.45), (1, 1), (0, 1)))
    gm = [leaves("sedge", "grass", SEDGE_LEAF, k, 40) for k in range(4)]
    gx, gy = 0.70, 0.30
    for k in range(4):
        B.upright((gx + rng.uniform(-0.02, 0.02), gy + rng.uniform(-0.02, 0.02), 0.0), UP, 0.46, 0.32, gm[k],
                  k * math.pi / 4 + rng.uniform(0, 0.3))
    B.flush()
    clip_to_square()
    return {"geometry": []}


# --- the pond ------------------------------------------------------------------------------------
PAD = ((42, 84, 40), (62, 112, 52), (88, 136, 66))
PAD_UNDER = ((128, 42, 50), (156, 60, 64))
LILY_WHITE = ((248, 248, 244), (214, 218, 216), (236, 200, 60))
LILY_PINK = ((240, 150, 182), (206, 104, 146), (236, 196, 60))
WATER_Z = 0.004


def pad_pic(seed, cut=None, px=32):
    """A lily pad: a disc with its notch, a few veins, the odd yellowing; `cut` (0..1 from the top):
    the rows below it left out (turned up, drawn by curl_pic)."""
    rng = np.random.default_rng(seed)
    P = Pic(px)
    c, R = px / 2, px * 0.47
    dark, mid, light = PAD
    col = mid if rng.random() < 0.7 else (78, 120, 54)
    P.ell(c, c, R, R, col)
    d = np.hypot(P.xx - c, P.yy - c)
    ang = np.arctan2(P.xx - c, -(P.yy - c))                # 0 at the top, clockwise
    notch = rng.uniform(-math.pi, math.pi)
    m = (np.abs((ang - notch + math.pi) % (2 * math.pi) - math.pi) < 0.16) & (d > 1.0)
    P.a[m] = 0
    for k in range(9):                                     # veins: darker spokes
        a = notch + 0.6 + k * (2 * math.pi - 1.2) / 8
        P.line(c, c, c + math.sin(a) * R * 0.9, c - math.cos(a) * R * 0.9, 0.8, 0.5, _shade(col, 0.86))
        P.a[m] = 0
    rim = (d > R - 1.3) & (P.a > 0)
    P.c[rim] = dark
    hl = (np.hypot(P.xx - c + R * 0.35, P.yy - c + R * 0.35) < R * 0.38) & (P.a > 0)
    P.c[hl] = P.c[hl] * 0.6 + np.array(light) * 0.4        # the sky's sheen on its upper side
    if rng.random() < 0.4:                                 # an old pad: its edge browning
        a = rng.uniform(-math.pi, math.pi)
        P.ell(c + math.sin(a) * R * 0.8, c - math.cos(a) * R * 0.8, R * 0.35, R * 0.22, (104, 104, 52), a + math.pi / 2)
        P.a[m | (d > R)] = 0
    if cut is not None:
        P.a[P.yy > cut * px] = 0
    return P


def curl_pic(cut, px=32):
    """The turned-up part of a pad below `cut`: its red underside, a thin green edge (rows from the
    fold (bottom of this picture) up to the rim)."""
    h = max(4, int(round(px * (1 - cut))))
    P = Pic(px, h)
    c, R = px / 2, px * 0.47
    under, under_lit = PAD_UNDER
    for r in range(h):
        y = cut * px + (r + 0.5)                           # that row of the pad (from its top)
        half = math.sqrt(max(0.0, R * R - (y - c) ** 2))
        row = h - 1 - r
        m = np.abs(P.xx[row] - c) <= half
        P.c[row, m] = under if r < 2 else PAD[1] if row < h * 0.4 else PAD[2]   # a line of the underside, the lip green
        P.a[row, m] = 1.0
    return P


def petal_pic(cols, px=12, h=24):
    """A water-lily petal: pointed at its tip (top), its base a little tinted."""
    P = Pic(px, h)
    lit, shade = cols[0], cols[1]
    for r in range(h):
        v = 1 - (r + 0.5) / h                              # 0 at the base, 1 at the tip
        half = (px / 2 - 0.5) * math.sin(math.pi * min(1.0, 0.15 + v * 0.95)) ** 0.7
        m = np.abs(P.xx[r] - px / 2) <= half
        P.c[r, m] = lit if v > 0.35 else tuple(int(a * 0.5 + b * 0.5) for a, b in zip(lit, shade))
        P.a[r, m] = 1.0
    m = (np.abs(P.xx - px / 2) < 0.6) & (P.a > 0) & (P.yy > h * 0.3)
    P.c[m] = P.c[m] * 0.92
    return P


def lily_flower(B, cx, cy, cols, rng, size=1.0):
    """An open water lily: two rings of pointed petals cupped up round a yellow middle."""
    pm = card_mat(f"petal_{cols[0]}", lambda: petal_pic(cols))
    pm2 = card_mat(f"petal2_{cols[0]}", lambda: petal_pic((tuple(int(v * 0.92) for v in cols[0]), cols[1])))
    z0 = WATER_Z + 0.03
    for ring, (k, L, tilt, w) in enumerate(((11, 0.065, 0.32, 0.026), (9, 0.052, 0.85, 0.022))):
        a0 = rng.uniform(0, 1)
        for i in range(k):
            a = a0 + 2 * math.pi * i / k
            d = np.array((math.cos(a), math.sin(a), 0.0))
            axis = _unit(d * math.cos(tilt) + UP * math.sin(tilt)) * L * size
            side = np.array((-math.sin(a), math.cos(a), 0.0)) * w * size
            foot = np.array((cx, cy, z0 - 0.02 + 0.006 * ring)) + d * 0.008
            nrm = np.cross(side, axis)
            if nrm[2] < 0:
                nrm = -nrm
            B.quad(tuple(foot - side / 2), tuple(side), tuple(axis), pm if ring == 0 else pm2, tuple(nrm))
    mid = card_mat("lily_mid", lambda: _disc_pic(cols[2]))
    B.card((cx, cy, z0 + 0.008), UP + 0.2 * CAM, 0.03 * size, mid)


def _disc_pic(col, px=8):
    P = Pic(px)
    P.ell(px / 2, px / 2, px * 0.45, px * 0.45, _shade(col, 0.85))
    P.ell(px / 2 - 0.5, px / 2 - 0.5, px * 0.3, px * 0.3, col)
    return P


def lily_pads(flowers, seed):
    """Lily pads over the square as a torus (module docstring), flat on the water, overlapping a
    little, two with their near edge turned up (the red underside); `flowers`: None, "white" (two
    open) or "pink" (one open, a bud)."""
    _begin()
    rng = random.Random(seed)
    B = Batch()
    pads = []
    for x, y in poisson_torus(rng, 13, 0.20):
        pads.append((x, y, rng.uniform(0.085, 0.125), rng.randrange(1 << 30)))
    inner = [k for k, p in enumerate(pads) if 0.22 < p[0] < 0.78 and 0.22 < p[1] < 0.78]   # (a curl at an edge: cut)
    curled = set(rng.sample(inner, min(1, len(inner))))
    CUT = 0.82
    away = _unit((-1.0, -1.0, 0.0))                        # a pad's picture top: away from the camera
    across = _unit((1.0, -1.0, 0.0))

    def pad(b, x, y, r, s, k):
        r2 = random.Random(s)
        z = WATER_Z + 0.0009 * k
        size = 2 * r / 0.94
        if k in curled:                                     # the near part turned up 60 degrees
            m = card_mat(f"padcut_{s}", lambda: pad_pic(s, CUT))
            p0 = np.array((x, y, z)) - across * size / 2 - away * size / 2
            b.quad(tuple(p0), tuple(across * size), tuple(away * size), m, (0, 0, 1))
            hinge = np.array((x, y, z)) - away * size * (CUT - 0.5) - across * size / 2
            a = math.radians(55)
            v = (-away * math.cos(a) + UP * math.sin(a)) * size * (1 - CUT)
            cm = card_mat(f"curl_{CUT}", lambda: curl_pic(CUT))
            b.quad(tuple(hinge), tuple(across * size), tuple(v), cm, tuple(CAM))
            return
        m = card_mat(f"pad_{s % 6}", lambda: pad_pic(s % 6 + 7))
        b.card((x, y, z), UP, size, m, r2.uniform(0, 2 * math.pi))

    plants = [(x, y, r, s, k) for k, (x, y, r, s) in enumerate(pads)]
    tiled(B, plants, 0.14, pad)
    if flowers == "white":
        for k in range(2):
            p = pads[[i for i in range(len(pads)) if i not in curled][k]]
            lily_flower(B, min(max(p[0], 0.22), 0.78), min(max(p[1], 0.22), 0.78), LILY_WHITE, rng, 1.3)
    elif flowers == "pink":
        p = pads[[i for i in range(len(pads)) if i not in curled][0]]
        fx, fy = min(max(p[0], 0.25), 0.75), min(max(p[1], 0.25), 0.75)
        lily_flower(B, fx, fy, LILY_PINK, rng, 1.35)
        bx, by = (fx + 0.32) % 0.6 + 0.2, (fy + 0.27) % 0.6 + 0.2
        B.flush()
        go.lathe(bx, by, [(WATER_Z, 0.028), (0.04, 0.036), (0.09, 0.026), (0.13, 0.0)],
                 so.material("lily_bud", LILY_PINK[0], grime=0.04), sides=8)
        go.lathe(bx, by, [(WATER_Z, 0.030), (0.04, 0.038), (0.07, 0.022), (0.08, 0.0)],
                 so.material("lily_sepal", (70, 104, 54), grime=0.04), sides=4)
    B.flush()
    clip_to_square()
    return {"geometry": []}


def marginals(seed):
    """A pond-edge clump on a water square: yellow flag iris (fans of sword leaves, yellow flowers on
    stems among them) and a tuft of soft rush beside it."""
    _begin()
    rng = random.Random(seed)
    B = Batch()
    sw = [leaves("iris", "sword", ((52, 96, 50), (76, 124, 62), (104, 150, 80)), k, 40) for k in range(3)]
    ix, iy = 0.44, 0.56
    for k in range(8):                                      # fans of blades, each fan flat (iris)
        t = -math.pi / 4 + rng.uniform(-0.7, 0.7)          # mostly side on to the camera: the fan seen flat
        x, y = ix + rng.uniform(-0.12, 0.12), iy + rng.uniform(-0.12, 0.12)
        side = np.array((math.cos(t), math.sin(t), 0.0))
        h = rng.uniform(0.58, 0.72)
        B.quad((x - side[0] * 0.16, y - side[1] * 0.16, 0.0), tuple(side * 0.32), (0, 0, h), rng.choice(sw),
               tuple(np.cross(side, UP)))
    fm = [blooms("iris", "iris", ((248, 214, 40), (120, 84, 40)), k, 20) for k in range(2)]
    stem = flat_mat("iris_stem", (74, 116, 60), grime=0.04)
    for k in range(5):
        x, y = ix + rng.uniform(-0.12, 0.12), iy + rng.uniform(-0.08, 0.14)
        top = rng.uniform(0.56, 0.72)
        B.upright((x, y, 0.0), UP, 0.008, top, stem, rng.uniform(0, 3))
        B.card((x, y, top + 0.02), CAM, 0.11, rng.choice(fm), rng.uniform(-0.3, 0.3))
    rm = [leaves("rush", "rush", ((44, 72, 40), (66, 98, 52), (96, 120, 64), (120, 92, 52)), k, 40) for k in range(2)]
    rx, ry = 0.72, 0.30
    for k in range(3):
        B.upright((rx + rng.uniform(-0.02, 0.02), ry + rng.uniform(-0.02, 0.02), 0.0), UP, 0.34, 0.72, rm[k % 2],
                  k * math.pi / 3 + rng.uniform(0, 0.3))
    B.flush()
    clip_to_square()
    return {"geometry": []}


# --- the sheet -----------------------------------------------------------------------------------
slot = so.slot
so.SHEETS[SHEET] = [slot(n, bed, (n, 300 + i)) for i, n in enumerate(list(BEDS)[:8])] + [
    slot("lobelia_alyssum_edging", edging, (308,)), slot("salvias", bed, ("salvias", 309)),
    slot("lavender", lavender, (310,)), slot("heather", heather, (311,)), slot("hebe", hebe, (312,)),
    slot("red_hot_poker_lupins", pokers_lupins, (313,)), slot("ornamental_grass_and_hostas", hostas_grass, (314,)),
    slot("mixed_bedding", mixed, (315,)),
    slot("lily_pads", lily_pads, (None, 316)), slot("lily_pads_white", lily_pads, ("white", 317)),
    slot("lily_pads_pink", lily_pads, ("pink", 318)), slot("pond_marginals", marginals, (319,)),
] + [slot("empty")] * 4

def mend_positions(only):
    """The position pass's pixels that are not where their position projects to dropped (coverage 0),
    so street_sheet.depth_of gives them their nearest good neighbour's depth. Through a stack of
    part-transparent card edges the pass sums more than one surface's position (one sample, no
    filter): about 2-10% of a slot's pixels came out metres up or off to a side (z 3-12 m on a bed
    25 cm high), which would have drawn them in front of whatever stands before the bed."""
    out_dir = os.path.join(so.RENDERS, SHEET)
    for k, (name, builder, _a, _f, _g) in enumerate(so.SHEETS[SHEET]):
        if builder is None or (only and name not in only):
            continue
        npy = os.path.join(out_dir, f"{k:02d}_{name}.npy")
        a = np.load(npy)
        ys, xs = np.nonzero(a[..., 3] > 0.5)
        x, y, z = a[ys, xs, 0], a[ys, xs, 1], a[ys, xs, 2]
        # (the camera's calibration shift: a true position lands 0.75 px right of its pixel's middle)
        err = np.hypot(64.75 + 64 * (x - y) - (xs + 0.5), 192 + 32 * (x + y) - 64 * z - (ys + 0.5))
        bad = err > 2.0
        a[ys[bad], xs[bad], 3] = 0.0
        np.save(npy, a)
        print(f"{SHEET} slot {k:2d} {name}: {int(bad.sum())} of {len(err)} position pixels dropped")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    so.render_sheet(SHEET, set(args))
    mend_positions(set(args))
