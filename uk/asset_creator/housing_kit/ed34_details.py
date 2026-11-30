"""Wall details and doorsteps for KnoxMap UK houses (external details ED3 and ED4, 2026-11-16).

    python ed34_details.py [--out DIR] [--build]   (KnoxMap's Python)

Three sheets, drawn from planes in metres on their square with a depth test (roof_porch.py's Scene:
walls.py's camera, a storey 3 m; every pixel's depth into the DEPTH_ sheet):

wall_details_uk_01 - ED3, laid by Build on the walls the camera sees (knoxbuild/tbx.py `_ed34_walls`,
    regional_uk.ed34_style), on a painted layer under the trims (buildtiles DETAIL_SHEETS):
      quoins q (QUOINS: brick, stone, white stucco) at 4 q + 2 side + end: a storey-high strip of
        long-and-short blocks at the start (0) or the end (1) of a wall along it, on a West (side 0,
        seen from the east) or North wall (1). The two faces of a corner the camera sees are offset
        by a block, as real quoins are.
      plaques p (PLAQUES) at 16 + 6 p + 3 side + pos: pos 0 centred on its square, 1 and 2 the two
        halves of one centred on the edge between two squares (1 on the first along the wall, 2
        on the next), so a front with an even run keeps its plaque on its middle.
doorsteps_uk_01 - ED4, laid by Build as loose tiles on the front door's square (knoxbuild/
    doorsteps_uk.py), drawn after the door (buildtiles' painted_doorstep channel):
      steps s (STEPS) at 2 s + side, from the wall out; boot scrapers at 12 + 2 h + side and milk
      bottles at 20 + 2 h + side on the top of h steps (0-3); carriage lamps at 28 + 2 hand + side
      on the wall square beside the door (hand 0: the door after it along the wall, 1: before),
      each liking vanilla's porch light on that wall (lighting_outdoor_01_25 / _24: its light).
floors_path_uk_01 - ED4: Victorian tiled front paths, colourway c (PATHS) at 16 c + m, m the edges
    with a border (1 north, 2 east, 4 south, 8 west); floors liking vanilla's exterior paving.

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the reference photos
(asset_creator/reference/housing_periods: brick quoins on flint - vernacular 08, 09; Victorian
terraces' tiled paths and steps - victorian 01-05).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roof_porch as RP  # noqa: E402

W, F, PX, WALL = RP.W, RP.F, RP.PX, RP.WALL
EAST, TOP = RP.EAST, RP.TOP
ORDER, PREVIEW = RP.ORDER, RP.PREVIEW
WALL_SHEET, STEP_SHEET, PATH_SHEET = "wall_details_uk_01", "doorsteps_uk_01", "floors_path_uk_01"

STONE = (208, 200, 178)
PAINT = (238, 236, 228)
RED_T = [(160, 76, 56), (148, 68, 52), (170, 86, 62), (140, 66, 50)]
IRON = (38, 38, 40)


def rgba(rgb, h, w, rng, sigma=2.5, a=255.0):
    t = np.zeros((h, w, 4))
    t[..., :3] = np.array(rgb, float) + rng.normal(0, sigma, (h, w, 1))
    t[..., 3] = a
    return t


# ==== a tiny 3 x 5 font, for the date stones' figures ===========================================
GLYPHS = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001010010010",
    "8": "111101111101111", "9": "111101111001111", "W": "101101101111101", "H": "101101111101101",
    "I": "111010010010111", "M": "101111111101101", "R": "110101110101101", "J": "001001001101111",
    ".": "000000000000010",
}


def stamp(t, text, x0, y0, rgb, step=4):
    for i, ch in enumerate(text):
        g = GLYPHS.get(ch)
        if g is None:
            continue
        for k, b in enumerate(g):
            if b == "1":
                y, x = y0 + k // 3, x0 + i * step + k % 3
                if 0 <= y < t.shape[0] and 0 <= x < t.shape[1]:
                    t[y, x, :3] = rgb


# ==== ED3: quoins ================================================================================
QUOINS = ["brick", "stone", "white"]
BLOCK = 0.30                         # a block's height (10 a storey)
LONG, SHORT = 0.40, 0.20             # along the wall from the corner


def _quoin_tex(kind, rng, phase):
    """The storey's strip in corner terms: columns from the corner (0) inwards, rows down from
    the storey's top; alpha 0 past each block's inner end."""
    h, w = 3 * PX, int(LONG * PX) + 1
    t = np.zeros((h, w, 4))
    n = int(round(3 / BLOCK))
    bh = h / n
    for i in range(n):                                   # i 0 at the foot
        r1, r0 = int(round(h - i * bh)), int(round(h - (i + 1) * bh))
        long_ = (i + phase) % 2 == 0
        L = int((LONG if long_ else SHORT) * PX)
        if kind == "brick":
            course = max(1, (r1 - r0) // 3)
            for c in range(3):
                y0, y1 = r0 + c * course, (r1 if c == 2 else r0 + (c + 1) * course)
                cuts = [0, 9, L] if (c + i) % 2 == 0 else [0, L - 9, L] if L > 18 else [0, L]
                for a, b in zip(cuts, cuts[1:]):
                    tone = np.array(RED_T[rng.integers(4)], float) * rng.uniform(0.94, 1.06)
                    t[y0:y1, a:b, :3] = tone + rng.normal(0, 3, (y1 - y0, b - a, 1))
                    t[y0:y1, a:b, 3] = 255
                    t[y0:y1, b - 1, :3] = (186, 176, 158)          # the perpend
                t[y1 - 1, :L, :3] = (186, 176, 158)               # the bed joint
        else:
            base = STONE if kind == "stone" else PAINT
            tone = np.array(base, float) * (rng.uniform(0.95, 1.04) if kind == "stone" else 1.0)
            t[r0:r1, :L, :3] = tone + rng.normal(0, 2.2 if kind == "stone" else 1.0, (r1 - r0, L, 1))
            t[r0:r1, :L, 3] = 255
            if kind == "stone":
                speck = rng.random((r1 - r0, L)) < 0.06
                t[r0:r1, :L][speck, :3] *= 0.9
                t[r1 - 1, :L, :3] = (170, 162, 144)               # the joint
            else:                                                 # stucco: a V-joint, shadowed under
                t[r1 - 2, :L, :3] = (176, 174, 166)
                t[r1 - 1, :L, :3] = (206, 204, 196)
            t[r0, :L, :3] = np.minimum(t[r0, :L, :3] * 1.06, 255)  # its top arris lit
        t[r0:r1, L - 1, :3] *= 0.86                               # its inner end
    return t


def quoin_piece(kind, side, end, seed):
    rng = np.random.default_rng(seed)
    north = bool(side)
    tex = _quoin_tex(kind, rng, phase=side)
    w = tex.shape[1]
    sc = RP.Scene(north)
    out = WALL + 0.012
    # corner terms -> along the wall: the corner at along 1 (+ the end post's thickness) for the
    # wall's end, at 0 for its start; columns run along +along
    if end == 1:
        a1 = 1.0 + WALL
        tex_a = tex[:, ::-1]
        a0 = a1 - w / PX
    else:
        a0 = 0.0
        tex_a = tex
    sc.quad((out, a0, 3.0), (0, w / PX, 0), (0, 0, -3.0), tex_a)
    # a shadow on the wall along each block's inner end (a soft one, the wall's own colour under)
    sh = np.zeros((tex.shape[0], w, 4))
    al = tex[..., 3] > 0
    edge = al & ~np.roll(al, -1, axis=1)
    for dx in (1, 2):
        sh[..., 3] = np.maximum(sh[..., 3], np.roll(edge, dx, axis=1) * (70 if dx == 1 else 34))
    sh[al, 3] = 0
    sc.quad((WALL + 0.004, a0, 3.0), (0, w / PX, 0), (0, 0, -3.0), sh[:, ::-1] if end == 1 else sh, kind="soft")
    return sc.render(0, True, True)


# ==== ED3: plaques ===============================================================================
# kind: (width, height, centre z within its storey, maker)
def _plaque_datestone(rng, old=True):
    w, h = 32, 22
    t = rgba(STONE, h, w, rng, 2.0)
    t[0, :, :3] *= 1.10
    t[:, 0, :3] *= 1.06
    t[-1, :, :3] *= 0.78
    t[:, -1, :3] *= 0.84
    t[2, 2:-2, :3] *= 0.86                                       # the sunk panel's moulding
    t[-3, 2:-2, :3] *= 1.08
    t[2:-2, 2, :3] *= 0.88
    t[2:-2, -3, :3] *= 1.06
    ink = (118, 108, 92)
    if old:
        stamp(t, "W.H", 9, 5, ink)
        stamp(t, "1754", 8, 12, ink)
    else:
        stamp(t, "1887", 8, 9, ink)
        t[5, 6:-6, :3] = ink                                     # a rule over the date
        t[16, 6:-6, :3] = ink
    return t


def _plaque_firemark(rng):
    """A Sun Fire Office mark: a lead plate, its top arched, a gilt sun with a face, the policy
    number on a strip under it."""
    w, h = 17, 21
    t = np.zeros((h, w, 4))
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    plate = (yy > 4) | (((xx - w / 2) / (w / 2)) ** 2 + ((yy - 5) / 5) ** 2 <= 1)
    t[plate, :3] = (58, 62, 58)
    t[plate, 3] = 255
    t[..., :3] += rng.normal(0, 2, (h, w, 1)) * plate[..., None]
    gold = np.array((214, 176, 72), float)
    r = np.hypot(xx - w / 2, yy - 8.5)
    ang = np.arctan2(yy - 8.5, xx - w / 2)
    rays = (r < 6.5) & (np.cos(ang * 8) > 0.2) & (r >= 3.6)
    disc = r < 3.6
    t[rays, :3] = gold * 0.92
    t[disc, :3] = gold * 1.06
    for (y, x) in ((8, 7), (8, 9), (10, 8)):                     # its face
        t[y, x, :3] = (120, 90, 40)
    t[16:19, 2:-2, :3] = gold * 0.86                             # the policy number's strip
    t[17, 4:-4:2, :3] = (70, 60, 40)
    t[plate & (yy < 2), :3] *= 1.1
    t[-1, :, :3] *= 0.8
    return t


def _plaque_blue(rng):
    """A blue plaque: a glazed blue disc, a white rim, white lettering in lines."""
    d = 28
    t = np.zeros((d, d, 4))
    yy, xx = np.mgrid[0:d, 0:d] + 0.5
    r = np.hypot(xx - d / 2, yy - d / 2)
    disc = r <= d / 2
    t[disc, :3] = (26, 72, 156)
    t[disc, 3] = 255
    t[..., :3] += rng.normal(0, 1.5, (d, d, 1)) * disc[..., None]
    t[(r > d / 2 - 2.2) & disc, :3] = (232, 234, 236)            # the rim
    white = (236, 238, 240)
    for y, half in ((8, 7), (12, 9), (15, 8), (18, 9), (21, 5)):
        xs = np.arange(int(d / 2 - half), int(d / 2 + half))
        keep = rng.random(len(xs)) < 0.72
        t[y, xs[keep], :3] = white
    t[4, 9:19, :3] = white                                       # the arched heading
    t[5, 7:9, :3] = white
    t[5, 19:21, :3] = white
    sheen = (xx - d * 0.35) ** 2 + (yy - d * 0.3) ** 2 < 10
    t[sheen & disc, :3] = np.minimum(t[sheen & disc, :3] * 1.12, 255)
    return t


def _plaque_name(rng):
    """A house name: a cast plaque painted black, its raised border and lettering white."""
    w, h = 32, 11
    t = np.zeros((h, w, 4))
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    oval = ((np.maximum(0, np.abs(xx - w / 2) - (w / 2 - h / 2)) / (h / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) <= 1
    t[oval, :3] = (34, 34, 36)
    t[oval, 3] = 255
    inner = ((np.maximum(0, np.abs(xx - w / 2) - (w / 2 - h / 2)) / (h / 2 - 1.3)) ** 2
             + ((yy - h / 2) / (h / 2 - 1.3)) ** 2) <= 1
    t[oval & ~inner, :3] = (226, 222, 210)
    for x in range(7, w - 7):
        if rng.random() < 0.7 and x % 4 != 3:
            t[4:7, x, :3] = (232, 228, 216)
            if rng.random() < 0.4:
                t[4 + rng.integers(3), x, :3] = (34, 34, 36)
    return t


PLAQUES = [
    ("datestone", 0.50, 0.34, 1.95, lambda r: _plaque_datestone(r, True)),
    ("datestone_vic", 0.50, 0.34, 1.95, lambda r: _plaque_datestone(r, False)),
    ("firemark", 0.27, 0.33, 1.95, _plaque_firemark),
    ("blue", 0.44, 0.44, 1.60, _plaque_blue),
    ("name", 0.50, 0.17, 1.30, _plaque_name),
]
PLAQUE_BASE = 16


def plaque_pieces(p, side, seed):
    """(centred, first half, second half) of plaque p on a West (0) or North (1) wall."""
    name, wm, hm, zc, make = PLAQUES[p]
    tex = make(np.random.default_rng(seed))
    north = bool(side)
    out = []
    for centre in (0.5, 1.0):
        sc = RP.Scene(north)
        a0 = centre - wm / 2
        z1 = zc + hm / 2
        sc.quad((WALL + 0.018, a0, z1), (0, wm, 0), (0, 0, -hm), tex)
        sh = np.zeros(tex.shape)
        sh[..., 3] = np.where(tex[..., 3] > 0, 64, 0)
        sc.quad((WALL + 0.004, a0 + 1.5 / PX, z1 - 1.5 / PX), (0, wm, 0), (0, 0, -hm), sh, kind="soft")
        if centre == 0.5:
            out.append(sc.render(0, True, True))
        else:
            out.append(sc.render(0, True, False))
            out.append(sc.render(1, False, True))
    return out


# ==== ED4: doorsteps =============================================================================
# name: (risers, tread rgb, riser rgb, nosing)
STEPS = [("stone1", 1, (200, 194, 178), (178, 172, 156)), ("stone2", 2, (200, 194, 178), (178, 172, 156)),
         ("stone3", 3, (200, 194, 178), (178, 172, 156)), ("quarry1", 1, (150, 62, 46), (150, 84, 66)),
         ("quarry2", 2, (150, 62, 46), (150, 84, 66)), ("concrete1", 1, (176, 174, 166), (160, 158, 150))]
RISE, GOING = 0.15, 0.24
STEP_A = (0.06, 0.94)


def _step_scene(sc, s):
    name, n, tread, riser = STEPS[s]
    rng = np.random.default_rng(31 + s)
    a0, a1 = STEP_A
    for i in range(n):                                   # bottom first: the deepest
        o1 = WALL + (n - i) * GOING
        z0, z1 = i * RISE, (i + 1) * RISE
        front = rgba(riser, 10, 48, rng, 3)
        if name.startswith("quarry"):                    # a brick riser under a quarry-tile tread
            front[3::5, :, :3] = (168, 156, 142)
            for r in range(0, 10, 5):
                front[r:r + 5, (np.arange(48) + (r // 5) * 7) % 14 == 0, :3] = (168, 156, 142)
        front[0:2, :, :3] = np.array(tread) * (0.92 if name.startswith("quarry") else 1.0)   # the nosing
        front[0, :, :3] *= 1.08
        top = rgba(tread, 16, 48, rng, 3)
        if name.startswith("quarry"):
            top[:, ::8, :3] *= 0.8                       # the tiles' joints
            top[::8, :, :3] *= 0.8
        if name.startswith("stone"):
            top[..., :3] *= 1 + 0.04 * np.sin(np.linspace(0, np.pi, 48))[None, :, None]   # worn in the middle
        top[-1, :, :3] *= 1.06                           # its front arris
        sc.quad((o1, a0, z1), (0, a1 - a0, 0), (0, 0, -(z1 - z0)), front)
        sc.quad((WALL, a1, z1), (o1 - WALL, 0, 0), (0, 0, -(z1 - z0)), front[:, :int(48 * (o1 - WALL))] if
                int(48 * (o1 - WALL)) > 1 else front)
        sc.quad((WALL, a0, z1), (o1 - WALL, 0, 0), (0, a1 - a0, 0), top)
    # its shadow on the ground beyond it, soft
    o1 = WALL + n * GOING
    sh = np.zeros((6, 32, 4))
    sh[..., 3] = np.linspace(60, 0, 6)[:, None]
    sc.quad((o1, a0 + 0.04, 0.001), (0, a1 - a0, 0), (0.08, 0, 0), sh, kind="soft")


def step_piece(s, side):
    sc = RP.Scene(bool(side))
    _step_scene(sc, s)
    return sc.render(0, True, True)


def _top_z(h):
    return h * RISE


def scraper_piece(h, side):
    """A cast-iron boot scraper (review 2026-11-16: thin, open under the blade): two slim uprights
    with knob finials and a thin blade between them, at the outer corner of the top tread."""
    sc = RP.Scene(bool(side))
    z = _top_z(h)
    a0, a1 = 0.08, 0.30
    o = WALL + 0.06
    for a in (a0, a1 - 0.03):
        sc.box(o, o + 0.03, a, a + 0.03, z, z + 0.15, (30, 30, 32))
        sc.box(o - 0.005, o + 0.035, a - 0.005, a + 0.035, z + 0.15, z + 0.18, (58, 58, 62))
    sc.box(o + 0.005, o + 0.025, a0, a1, z + 0.055, z + 0.08, (80, 80, 85))   # the blade, worn bright
    return sc.render(0, True, True)


def bottles_piece(h, side):
    """Milk on the step: two pint bottles and one with its foil a different colour, by the door's
    far jamb, in a wire carrier."""
    sc = RP.Scene(bool(side))
    z = _top_z(h)
    caps = [(206, 206, 210), (206, 206, 210), (214, 176, 70)]
    for k, (o, a) in enumerate(((WALL + 0.07, 0.80), (WALL + 0.07, 0.86), (WALL + 0.13, 0.83))):
        sc.box(o, o + 0.045, a, a + 0.045, z, z + 0.15, (238, 238, 232))
        sc.box(o + 0.008, o + 0.037, a + 0.008, a + 0.037, z + 0.15, z + 0.20, (238, 238, 232))
        sc.box(o + 0.006, o + 0.039, a + 0.006, a + 0.039, z + 0.20, z + 0.215, caps[k])
    sh = np.zeros((4, 12, 4))
    sh[..., 3] = 50
    sc.quad((WALL + 0.06, 0.79, z + 0.001), (0, 0.13, 0), (0.14, 0, 0), sh, kind="soft")
    return sc.render(0, True, True)


def lamp_piece(hand, side):
    """A black carriage lamp (the 1970s-80s coach lantern) on the wall beside the door, at the
    door's head: a back plate, a scrolled arm, the lantern's glass on four posts, a pyramid cap."""
    sc = RP.Scene(bool(side))
    a = 0.80 if hand == 0 else 0.20
    zc = 2.0
    sc.box(WALL, WALL + 0.012, a - 0.035, a + 0.035, zc - 0.06, zc + 0.10, IRON)     # the back plate
    sc.box(WALL, WALL + 0.10, a - 0.01, a + 0.01, zc + 0.02, zc + 0.04, IRON)        # the arm
    o0, o1 = WALL + 0.06, WALL + 0.17
    a0, a1 = a - 0.055, a + 0.055
    z0, z1 = zc - 0.14, zc + 0.06
    glass = np.zeros((12, 8, 4))
    glass[..., :3] = (150, 156, 158)         # by day (review 2026-11-16: amber read as lit)
    glass[..., 3] = 220
    glass[:, 2, :3] = (210, 214, 214)        # a pane's highlight
    sc.quad((o1, a0, z1), (0, a1 - a0, 0), (0, 0, -(z1 - z0)), glass, kind="glass")
    sc.quad((o0, a1, z1), (o1 - o0, 0, 0), (0, 0, -(z1 - z0)), glass, kind="glass")
    for o, aa in ((o1, a0), (o1, a1), (o0, a1)):                                    # the posts
        sc.box(o - 0.008, o + 0.004, aa - 0.006, aa + 0.006, z0, z1, IRON)
    sc.box(o0 - 0.01, o1 + 0.01, a0 - 0.01, a1 + 0.01, z0 - 0.02, z0, IRON)          # its base
    for k, (d, zz) in enumerate(((0.012, z1), (0.03, z1 + 0.025), (0.045, z1 + 0.045))):
        sc.box(o0 + d - 0.01, o1 - d + 0.01, a0 + d - 0.01, a1 - d + 0.01, zz, zz + 0.022, IRON)   # the cap
    sc.box((o0 + o1) / 2 - 0.008, (o0 + o1) / 2 + 0.008, a - 0.008, a + 0.008, z1 + 0.067, z1 + 0.10, IRON)
    sh = np.zeros((10, 6, 4))
    sh[..., 3] = 46
    sc.quad((WALL + 0.004, a - 0.03, zc - 0.02), (0, 0.10, 0), (0, 0, -0.22), sh, kind="soft")
    return sc.render(0, True, True)


# ==== ED4: tiled paths ===========================================================================
PATHS = ["rb", "rbc"]


def path_tex(c, mask, seed):
    """A front path's square, top down (rows wy, columns wx; TEX texels a side): small square
    quarry tiles set diagonally in a chequer, with a border on the edges in `mask` (1 N, 2 E,
    4 S, 8 W) - a rope-top edging tile, then a band."""
    rng = np.random.default_rng(seed)
    n = F.TEX
    vv, uu = np.mgrid[0:n, 0:n] + 0.5
    red, black, cream = np.array((156, 64, 46)), np.array((46, 44, 46)), np.array((214, 198, 160))
    s = 14.0                                     # review 2026-11-16: 4-5 tiles across the path
    i, j = np.floor((uu + vv) / s), np.floor((uu - vv) / s)
    chk = ((i + j) % 2).astype(bool)
    t = np.where(chk[..., None], red, black).astype(float)
    if c == 1:                                           # red and black with cream at the joins
        dot = (np.abs(((uu + vv) / s) % 1 - 0.5) > 0.30) & (np.abs(((uu - vv) / s) % 1 - 0.5) > 0.30)
        t[dot] = cream
    grout = (((uu + vv) / s) % 1 < 0.07) | (((uu - vv) / s) % 1 < 0.07)
    t[grout] = t[grout] * 0.55 + np.array((120, 112, 100)) * 0.45
    t *= 1 + rng.normal(0, 0.035, (n, n, 1))
    dist = {1: vv, 2: n - uu, 4: n - vv, 8: uu}
    band = np.full((n, n), np.inf)
    for bit, dd in dist.items():
        if mask & bit:
            band = np.minimum(band, dd)
    edging = band < 3
    t[edging] = np.array((64, 64, 72)) * (1 + rng.normal(0, 0.04, (int(edging.sum()), 1)))
    rope = edging & ((np.floor((uu + vv) / 3) % 2) == 0)
    t[rope] *= 1.25                                      # its rope-twist top catching the light
    b2 = (band >= 3) & (band < 7)
    t[b2] = cream * (1 + rng.normal(0, 0.03, (int(b2.sum()), 1)))
    b3 = (band >= 7) & (band < 8)
    t[b3] = black if c == 0 else red
    return np.clip(t, 0, 255).astype(np.uint8)


# ==== the sheets =================================================================================
BLANK = None


def wall_tiles() -> list:
    out = [None] * (PLAQUE_BASE + 6 * len(PLAQUES))
    for q, kind in enumerate(QUOINS):
        for side in (0, 1):
            for end in (0, 1):
                out[4 * q + 2 * side + end] = quoin_piece(kind, side, end, 100 * q + 10 * side + end)
    for p in range(len(PLAQUES)):
        for side in (0, 1):
            for k, piece in enumerate(plaque_pieces(p, side, 700 + 10 * p + side)):
                out[PLAQUE_BASE + 6 * p + 3 * side + k] = piece
    return out


def step_tiles() -> list:
    out = [None] * 32
    for s in range(len(STEPS)):
        for side in (0, 1):
            out[2 * s + side] = step_piece(s, side)
    for h in range(4):
        for side in (0, 1):
            out[12 + 2 * h + side] = scraper_piece(h, side)
            out[20 + 2 * h + side] = bottles_piece(h, side)
    for hand in (0, 1):
        for side in (0, 1):
            out[28 + 2 * hand + side] = lamp_piece(hand, side)
    return out


def step_slots() -> list:
    slots = [None] * 32
    for hand in (0, 1):
        for side in (0, 1):     # the light of vanilla's porch light on that wall (yards.PORCH_LIGHTS)
            slots[28 + 2 * hand + side] = {"like": "lighting_outdoor_01_25" if side == 0 else "lighting_outdoor_01_24"}
    return slots


def path_tiles() -> list:
    out = []
    for c in range(len(PATHS)):
        for m in range(16):
            out.append((F.project(path_tex(c, m, 40 + c)), None))
    return out


def path_slots() -> list:
    return [{"like": "floors_exterior_tilesandstone_01_0"} for _ in range(16 * len(PATHS))]


def write(out_dir: str | None) -> dict:
    from sheet_paths import sheet_file
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    made = {}
    for name, pairs, slots in ((WALL_SHEET, wall_tiles(), None), (STEP_SHEET, step_tiles(), step_slots()),
                               (PATH_SHEET, path_tiles(), path_slots())):
        def path(fname):
            if out_dir is None:
                return sheet_file(fname)
            os.makedirs(out_dir, exist_ok=True)
            return os.path.join(out_dir, fname)
        tiles = [p[0] if p is not None else None for p in pairs]
        F.write_sheet(path(name + ".png"), [t if t is not None else blank for t in tiles])
        F.write_sheet(path(f"DEPTH_{name}.png"), [RP._depth_of(*p) if p is not None else blank for p in pairs])
        with open(path(name + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(slots if slots is not None else [None] * len(tiles), f)
        made[name] = tiles
        print("wrote", name, len(tiles), "slots")
    if out_dir is None:
        have = json.load(open(ORDER, encoding="utf-8"))
        for s in made:
            if s not in have:
                have.append(s)
        json.dump(have, open(ORDER, "w", encoding="utf-8"), indent=1)
    return made


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out is None and "--build" not in sys.argv:
        print("give --out DIR (a staging folder) or --build (Tile_creator's sheets and the pack order)")
        return 2
    write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
