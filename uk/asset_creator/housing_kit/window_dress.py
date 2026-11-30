"""Window heads and cills for KnoxMap UK houses, chosen by period (wall details, 2026-11-16).

    python window_dress.py [--out DIR] [--order]   (KnoxMap's Python)

Sheet wall_trim_uk_03: overlays laid by Build on the square of every window the camera sees
(knoxbuild/tbx.py `_lay_window_dress`, regional_uk.window_dress_tiles), a head over the opening
and a cill under it, so every window of a front has the same top and bottom line. Each piece is
drawn round the hole of the wall piece the window stands in: the wall's window-shaped piece for
the window's WindowShape (knoxbuild/buildtiles.UK_WINDOW_SHAPES; walls_exterior_house_05's
outline, as wall_kit's): shape 9 (sashes, casements, picture windows), 13 (cottage casements,
low) and 14 (the wide windows, a pair of squares).

    head k (0-12):  slot 6 k + 2 s + side          cill c (0-4):  slot 84 + 6 c + 2 s + side
    eaves head k:   slot 114 + 4 k + 2 d + side    (shape 9 under a gutter: d 0 bare, 1 on a fascia)
    s: 0 shape 9, 1 shape 13, 2 shape 14;  side: 0 a west wall (seen from the east), 1 a north one

Heads (HEADS): Georgian gauged red brick flat arches and stone (or white-painted) keystone heads;
Victorian segmental arches in red, buff or polychrome brick, stone lintels; Edwardian stone or
painted lintels; 1930s soldier courses and tile creasing; post-war concrete lintels; 1980s
soldier courses. Cills (CILLS): stone, white-painted, clay tile (two courses), concrete, and
brick-on-edge, each standing out from the wall with a top lit from above and a shadow under it.

A head is flush with the wall (a hair proud, so it covers the wall kit's own arch); it spans the
opening and a few px past it, the 8 px over the hole (the storey's top for a tall window). The
pieces are seen only (no properties), as the plinths and trims. --out writes the sheets
elsewhere (a test before the pack); --order appends the sheet to sheets.order.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import housing_kit as HK  # noqa: E402

WK, W, F = HK.WK, HK.W, HK.F
SHEET = "wall_trim_uk_03"
PX = 64
FACE = WK.T                                     # the wall's outer face
SHAPES = (9, 13, 14)                            # the window shapes with pieces, in slot order
CILL_BASE = 84
HH = 8                                          # a head's height, px (the room over a tall window)
STONE = (204, 198, 180)
PAINT = (238, 236, 228)
RUBBED = (192, 104, 70)


# ---- the holes: where each window shape's opening is on its wall face ----

def hole(shape: int, side: int) -> tuple[int, int, int, int]:
    """(u0, u1, vt, vb): the opening of the window-shaped wall piece for `shape` on a west (0)
    or north (1) face, in face px - columns u0..u1-1 along the wall, rows vt..vb-1 down from
    the storey's top (wall_kit.FACES' u and v)."""
    m = WK.vanilla_tile("walls_exterior_house_05", 32 + 2 * (shape - 1) + side)
    u, v, panel, _ = WK.FACES["WN"[side]]
    h = ndimage.binary_erosion(panel, iterations=2) & ~(m[..., 3] > 0)
    uu, vv = u[h], v[h]
    return int(uu.min()), int(uu.max()) + 1, int(math.floor(vv.min())), int(math.ceil(vv.max()))


# ---- drawing: planes in wall terms (out, along, z), some soft (a shadow) ----

class Piece:
    def __init__(self, north: bool):
        self.north, self.ops = north, []

    def v(self, out, along, z):
        return np.array((along, out, z) if self.north else (out, along, z), float)

    def face(self, out, a0, a1, z0, z1, tex, light, soft=False):
        """A face parallel to the wall, `out` from its line, a0..a1 along it, z0..z1 (tex rows
        top down), clipped to the square (0..1 along)."""
        w = tex.shape[1]
        c0 = max(0, int(round((0 - a0) / (a1 - a0) * w))) if a0 < 0 else 0
        c1 = min(w, int(round((1 - a0) / (a1 - a0) * w))) if a1 > 1 else w
        b0, b1 = a0 + (a1 - a0) * c0 / w, a0 + (a1 - a0) * c1 / w
        self.ops.append(((out, b0, z1), (0, b1 - b0, 0), (0, 0, -(z1 - z0)), tex[:, c0:c1], light, soft))

    def top(self, out0, out1, a0, a1, z, tex, light):
        a0c, a1c = max(a0, 0.0), min(a1, 1.0)
        self.ops.append(((out0, a0c, z), (0, a1c - a0c, 0), (out1 - out0, 0, 0), tex, light, False))

    def render(self):
        img = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
        depth = np.full((F.TILE_H, F.TILE_W), np.nan)
        for o, a, b, tex, light, soft in self.ops:
            W._draw(img, self.v(*o), self.v(*a), self.v(*b), tex, light, soft=soft, depth=depth)
        return img, depth


def _light(north: bool) -> float:
    return 1.0 if north else W.EAST_LIGHT


def _rgba(rgb, h, w, rng, sigma=3.0, alpha=255.0):
    t = np.zeros((h, w, 4))
    t[..., :3] = np.array(rgb, float) + rng.normal(0, sigma, (h, w, 1))
    t[..., 3] = alpha
    return t


# ---- heads: (h, w) RGBA textures, rows down from the head's top; `ext` px past the opening ----

def _radial(t, cx, cy, step, joint_rgb, tones=None, rng=None, start=0.0):
    """Voussoirs: joints along rays from (cx, cy) (below the head), one every `step` px at the
    soffit; each voussoir's tone by its index from `tones` (a callable)."""
    h, w = t.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w] + 0.5
    ang = np.arctan2(xs - cx, cy - ys)
    d0 = math.atan2(step, cy - h)                    # the angle of one step at the soffit
    k = np.floor((ang - start) / d0).astype(int)
    frac = (ang - start) / d0 - k
    if tones is not None:
        for kk in np.unique(k):
            m = (k == kk) & (t[..., 3] > 0)
            t[m, :3] = t[m, :3] * 0 + np.array(tones(kk), float) * (1 + rng.normal(0, 0.03))
    edge = (frac < 1.0 / step) & (t[..., 3] > 0)
    t[edge, :3] = joint_rgb
    return k


def head_gauged(wid, rng, rgb=RUBBED):
    """Georgian gauged (rubbed) brick flat arch: fine lime joints splaying out from the middle,
    the skewbacks raked so the arch is wider at its top."""
    h, ext = HH - 1, 2
    w = wid + 2 * (ext + 2)
    t = _rgba(rgb, h, w, rng, 2.5)
    c = w / 2
    for y in range(h):                               # the raked ends: 1 px past the opening at the
        half = wid / 2 + 1 + 2.4 * (h - 1 - y) / (h - 1)   # soffit, 3-4 at the top
        t[y, :max(0, int(round(c - half)))] = 0
        t[y, int(round(c + half)):] = 0
    _radial(t, c, h + 2.2 * wid, 5.0, np.array(rgb) * 1.16)   # fine joints, close to the brick
    t[0, :, :3] *= 1.10                              # its top arris catching the light
    t[-1, :, :3] *= 0.80                             # the soffit's shadow line
    return t, ext + 2


def head_keystone(wid, rng, rgb=STONE):
    """A stone (or painted) flat head with a keystone: a plain band over the opening, its
    voussoir joints faint, the keystone standing taller in the middle, shadowed at its sides."""
    band, ext = 5, 3
    w = wid + 2 * ext
    t = np.zeros((HH, w, 4))
    t[HH - band:] = _rgba(rgb, band, w, rng, 2.0)
    _radial(t, w / 2, HH + 2.5 * wid, 9, np.array(rgb) * 0.86)
    kw = 7 if wid > 30 else 5
    c = w // 2
    for y in range(HH):
        half = kw / 2 + (HH - 1 - y) * 0.25          # the keystone widens upwards
        x0, x1 = int(round(c - half)), int(round(c + half))
        t[y, x0:x1, :3] = np.array(rgb) * 1.06 + rng.normal(0, 1.5, (x1 - x0, 1))
        t[y, x0:x1, 3] = 255
        if y >= 1:
            t[y, x0, :3] = np.array(rgb) * 0.72      # its shadowed edges (it stands proud)
            t[y, x1 - 1, :3] = np.array(rgb) * 0.82
    t[0, :, :3] *= np.where(t[0, :, 3:] > 0, 1.08, 1)
    t[HH - band, :, :3] *= 1.08
    t[-1, :, :3] *= 0.80
    return t, ext


def head_segmental(wid, rng, tones, joint=(196, 182, 160), rise=4, ring=4):   # review: 4 px rise
    """A Victorian segmental arch of header bricks on edge: a curved extrados rising `rise` px
    at the crown, a ring `ring` px deep, a flat soffit on the opening (the spandrel under the
    ring in the arch's brick, shaded, set a little back)."""
    ext = 2
    w = wid + 2 * ext
    t = np.zeros((HH, w, 4))
    c, hw = w / 2, w / 2
    for x in range(w):
        q = 1 - ((x + 0.5 - c) / hw) ** 2
        y_top = int(round(HH - ring - rise * q))
        y_ring = int(round(HH - rise * q))
        t[y_top:y_ring, x, 3] = 255
        t[y_ring:HH, x, 3] = 200                     # under the ring: the spandrel (marked)
    r = (hw ** 2 + rise ** 2) / (2 * rise)
    cy = HH - rise + r
    k = np.zeros((HH, w), int)
    ys, xs = np.mgrid[0:HH, 0:w] + 0.5
    ang = np.arctan2(xs - c, cy - ys)
    d0 = 4.0 / r
    k = np.floor(ang / d0).astype(int)
    frac = ang / d0 - k
    for kk in np.unique(k):
        m = k == kk
        t[m, :3] = np.array(tones(kk), float) * (1 + rng.normal(0, 0.035)) + rng.normal(0, 2, (m.sum(), 1))
    ring_m = t[..., 3] == 255
    jm = ring_m & (frac < 0.34)
    t[jm, :3] = t[jm, :3] * 0.55 + np.array(joint, float) * 0.45     # fine joints (review: a comb at 1x)
    sp = t[..., 3] == 200
    # the spandrel under the ring: plain red brickwork in courses (it hides the wall kit's own
    # flat arch, so the ring's curve reads)
    rows = np.arange(HH)[:, None] * np.ones((1, w))
    wall = np.array((150, 74, 58), float) * (1 + rng.normal(0, 0.03, (HH, w, 1)))
    wall[((rows + 1) % 5 == 0)] = (138, 120, 104)
    t[sp, :3] = wall[sp]
    t[sp, 3] = 255
    # the extrados' top edge lit, the ring's foot outlined
    for x in range(w):
        col = np.nonzero(ring_m[:, x])[0]
        if len(col):
            t[col[0], x, :3] = np.minimum(t[col[0], x, :3] * 1.10, 255)
    t[-1, :, :3] *= 0.82
    return t, ext


def head_lintel(wid, rng, rgb=STONE, h=7, ext=5, tooled=True):
    """A plain lintel: a block over the opening, past it each side; its top lit, its soffit
    shadowed, a faint tooled texture and a joint at each end."""
    w = wid + 2 * ext
    t = np.zeros((HH, w, 4))
    t[HH - h:] = _rgba(rgb, h, w, rng, 2.2)
    if tooled:
        t[HH - h:, ::2, :3] *= 0.975
    t[HH - h, :, :3] *= 1.10
    t[HH - h + 1, :, :3] *= 1.03
    t[-1, :, :3] *= 0.78
    t[HH - h:, 0, :3] *= 0.85
    t[HH - h:, -1, :3] *= 0.85
    return t, ext


def head_concrete(wid, rng):
    t, ext = head_lintel(wid, rng, (172, 170, 162), h=6, ext=6, tooled=False)
    speck = (rng.random(t.shape[:2]) < 0.08) & (t[..., 3] > 0)
    t[speck, :3] *= 0.86                            # the aggregate
    return t, ext


def head_soldier(wid, rng, rgb, mortar, h=7, ext=3):
    """A soldier course: bricks on end over the opening, a joint every 3 px, past it each side."""
    w = wid + 2 * ext
    t = np.zeros((HH, w, 4))
    t[HH - h:] = _rgba(rgb, h, w, rng, 2.5)
    for x0 in range(0, w, 3):
        t[HH - h:, x0:x0 + 3, :3] *= rng.uniform(0.92, 1.07)
        t[HH - h:, x0, :3] = mortar
    t[HH - h, :, :3] = np.array(mortar, float) * 1.05      # the bed joint over it
    t[HH - h + 1, :, :3] *= 1.06
    t[-1, :, :3] *= 0.80
    return t, ext


def head_creasing(wid, rng):
    """1930s tile creasing: a brick-on-edge course over two courses of clay tile, the tiles
    standing a little out (each a lit edge, a shadow line under it)."""
    ext = 5
    w = wid + 2 * ext
    t = np.zeros((HH, w, 4))
    t[0:4, 2:w - 2] = _rgba((150, 82, 62), 4, w - 4, rng, 2.5)          # brick on edge
    for x0 in range(2, w - 2, 3):
        t[0:4, x0:x0 + 3, :3] *= rng.uniform(0.92, 1.06)
        t[0:4, x0, :3] = (118, 100, 88)
    t[0, 2:w - 2, :3] *= 1.08
    t[4, :, :3] = (112, 96, 86)                                         # mortar
    t[4, :, 3] = 255
    for y in (5, 7):                                                    # the two tile courses
        t[y] = _rgba((150, 70, 52), 1, w, rng, 3)[0]
        t[y, :, :3] *= 1.12
    t[6] = _rgba((84, 44, 36), 1, w, rng, 2)[0]                         # the lower tile's shadow
    t[5:8, ::6, :3] *= 0.85                                             # the tiles' butt joints
    return t, ext


RED_T = [(168, 80, 58), (156, 72, 54), (178, 90, 64), (150, 70, 52)]
BUFF_T = [(212, 182, 126), (200, 170, 116), (220, 190, 136), (194, 164, 112)]
HEADS = [
    ("gauged_red", lambda w, r: head_gauged(w, r)),
    ("keystone_stone", lambda w, r: head_keystone(w, r, STONE)),
    ("keystone_white", lambda w, r: head_keystone(w, r, PAINT)),
    ("segmental_red", lambda w, r: head_segmental(w, r, lambda k: RED_T[k % 4])),
    ("segmental_buff", lambda w, r: head_segmental(w, r, lambda k: BUFF_T[k % 4], joint=(176, 160, 136))),
    ("segmental_poly", lambda w, r: head_segmental(w, r, lambda k: (RED_T if (k // 2) % 2 else BUFF_T)[k % 4])),
    ("lintel_stone", lambda w, r: head_lintel(w, r, STONE)),
    ("lintel_painted", lambda w, r: head_lintel(w, r, PAINT, tooled=False)),
    ("soldier_red", lambda w, r: head_soldier(w, r, (156, 74, 56), (150, 136, 120))),
    ("soldier_brown", lambda w, r: head_soldier(w, r, (124, 68, 50), (140, 128, 116))),
    ("soldier_dark", lambda w, r: head_soldier(w, r, (100, 50, 42), (130, 120, 110))),
    ("tile_creasing", lambda w, r: head_creasing(w, r)),
    ("lintel_concrete", lambda w, r: head_concrete(w, r)),
]


# ---- cills: (front texture maker, top rgb, out m, front px, ext px) ----

def _cill_plain(rgb, sigma=2.0):
    def make(h, w, rng):
        t = _rgba(rgb, h, w, rng, sigma)
        t[0, :, :3] *= 1.06                          # its front arris
        t[-1, :, :3] *= 0.84                         # the drip under it
        return t
    return make


def _cill_tile(h, w, rng):
    """Two courses of clay tile, the lower one set back a little, butt joints staggered."""
    t = _rgba((150, 70, 52), h, w, rng, 3)
    t[0, :, :3] *= 1.10
    t[h // 2, :, :3] = (88, 46, 38)                   # the bed between the courses
    t[:h // 2, ::6, :3] *= 0.80
    t[h // 2 + 1:, 3::6, :3] *= 0.80
    return t


def _cill_brick(h, w, rng):
    """Brick on edge: headers, a joint every 3 px."""
    t = _rgba((150, 76, 58), h, w, rng, 2.5)
    for x0 in range(0, w, 3):
        t[:, x0:x0 + 3, :3] *= rng.uniform(0.92, 1.07)
        t[:, x0, :3] = (140, 128, 116)
    t[0, :, :3] *= 1.06
    return t


CILLS = [
    ("stone", _cill_plain(STONE), STONE, 0.05, 4, 4),
    ("painted", _cill_plain(PAINT, 1.2), PAINT, 0.04, 3, 3),
    ("tile", _cill_tile, (160, 78, 58), 0.04, 5, 4),
    ("concrete", _cill_plain((170, 168, 160), 2.5), (178, 176, 168), 0.05, 4, 4),
    ("brick_on_edge", _cill_brick, (156, 80, 60), 0.03, 5, 3),
]


def head_piece(k: int, shape: int, side: int, seed: int):
    name, make = HEADS[k]
    u0, u1, vt, _vb = hole(shape, side)
    rng = np.random.default_rng(seed)
    tex, ext = make(u1 - u0, rng)
    north = bool(side)
    p = Piece(north)
    zt = 3 - vt / PX
    p.face(FACE + 0.006, (u0 - ext) / PX, (u1 + ext) / PX, zt, zt + HH / PX, tex, _light(north))
    return p.render()


def cill_piece(c: int, shape: int, side: int, seed: int):
    name, front, top_rgb, out, h, ext = CILLS[c]
    u0, u1, _vt, vb = hole(shape, side)
    rng = np.random.default_rng(seed)
    north = bool(side)
    a0, a1 = (u0 - ext) / PX, (u1 + ext) / PX
    zc = 3 - vb / PX
    w = (u1 - u0) + 2 * ext
    p = Piece(north)
    # its top, sloping a hair down and out (lit from above), then its front, then its
    # shadow on the wall under it
    top = _rgba(top_rgb, max(2, round(out * PX)), w, rng, 2.0)
    top[-1, :, :3] *= 1.05
    p.top(FACE, FACE + out, a0, a1, zc, top, W.TOP_LIGHT * (0.95 if north else 0.9))
    p.face(FACE + out, a0, a1, zc - h / PX, zc, front(h, w, rng), _light(north))
    sh = np.zeros((4, w, 4))
    sh[..., 3] = np.array([110, 80, 50, 24])[:, None]
    p.face(FACE + 0.003, a0 + 1 / PX, a1 + 2 / PX, zc - (h + 4) / PX, zc - h / PX, sh, 1.0, soft=True)
    return p.render()


# Eaves heads (2026-11-16, appended: no id moves): a top storey's tall window (shape 9) meets the
# eave, and the gutter (housing_kit/gutters.py) covers the wall over it - the full head was hidden
# while the storey below had one (the user: windows line up top and bottom). Each head squashed
# to 4 px, just under the gutter, over the window frame's top (Build lays it after the window):
# slot EAVES_BASE + 4 k + 2 d + side; d 0 under a bare gutter, 1 under one on a fascia board.
EAVES_BASE = CILL_BASE + 6 * len(CILLS)                # 114
EAVES_TOP = (9, 13)                                     # the band's top, tucked under the gutter's lip
EAVES_ROWS = (-7, -5, -3, -1)                           # the full head's rows kept (from its soffit up)


def eaves_piece(k: int, d: int, side: int, seed: int):
    name, make = HEADS[k]
    u0, u1, _vt, _vb = hole(9, side)
    rng = np.random.default_rng(seed)
    tex, ext = make(u1 - u0, rng)
    band = tex[list(EAVES_ROWS)].copy()
    band[..., 3] = np.where(band[..., 3] > 0, 255, 0)
    band[-1, :, :3] *= 0.85                            # its soffit's shadow on the frame
    north = bool(side)
    p = Piece(north)
    zt = 3 - EAVES_TOP[d] / PX
    p.face(FACE + 0.008, (u0 - ext) / PX, (u1 + ext) / PX, zt - len(EAVES_ROWS) / PX, zt, band, _light(north))
    return p.render()


def tiles() -> list:
    out = [None] * (EAVES_BASE + 4 * len(HEADS))
    for k in range(len(HEADS)):
        for d in (0, 1):
            for side in (0, 1):
                out[EAVES_BASE + 4 * k + 2 * d + side] = eaves_piece(k, d, side, 5000 + 10 * k + 2 * d + side)
    for k in range(len(HEADS)):
        for s, shape in enumerate(SHAPES):
            for side in (0, 1):
                out[6 * k + 2 * s + side] = head_piece(k, shape, side, 100 * k + 10 * s + side)
    for c in range(len(CILLS)):
        for s, shape in enumerate(SHAPES):
            for side in (0, 1):
                out[CILL_BASE + 6 * c + 2 * s + side] = cill_piece(c, shape, side, 1000 + 100 * c + 10 * s + side)
    return out


def preview(pieces, path):
    """Every head and cill on the brick wall's window piece of its shape (W and N), with the
    window in it: one row a shape, heads then cills."""
    wall = HK.WK.sheet_file("walls_house_uk_01_brick_flemish.png")
    a = np.asarray(Image.open(wall).convert("RGBA"))
    win = {9: ("fixtures_windows_uk_01", 0), 13: ("fixtures_windows_uk_01", 4), 14: ("fixtures_windows_uk_03", 8)}
    rows = []
    for s, shape in enumerate(SHAPES):
        ws = np.asarray(Image.open(HK.WK.sheet_file(win[shape][0] + ".png")).convert("RGBA"))
        n = len(HEADS) + len(CILLS)
        img = Image.new("RGBA", (128 * 2 * n, 256), (70, 96, 64, 255))
        for j in range(n):
            for side in (0, 1):
                slot = 16 + 2 * (shape - 1) + side
                r, c = divmod(slot, 8)
                img.alpha_composite(Image.fromarray(np.ascontiguousarray(a[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128])),
                                    ((2 * j + side) * 128, 0))
                piece = pieces[6 * j + 2 * s + side] if j < len(HEADS) else pieces[CILL_BASE + 6 * (j - len(HEADS)) + 2 * s + side]
                if piece is not None:
                    img.alpha_composite(Image.fromarray(piece), ((2 * j + side) * 128, 0))
                wi = win[shape][1] + side
                wc = ws.shape[1] // 128
                r2, c2 = divmod(wi, wc)
                img.alpha_composite(Image.fromarray(np.ascontiguousarray(ws[r2 * 256:(r2 + 1) * 256, c2 * 128:(c2 + 1) * 128])),
                                    ((2 * j + side) * 128, 0))
        rows.append(img)
    out = Image.new("RGBA", (rows[0].width, 256 * len(rows)))
    for i, r in enumerate(rows):
        out.paste(r, (0, 256 * i))
    out.save(path)


def main() -> int:
    out_dir = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    where = (lambda f: os.path.join(out_dir, f)) if out_dir else WK.sheet_file
    made = tiles()
    pieces = [m[0] if m else None for m in made]
    F.write_sheet(where(SHEET + ".png"), pieces)
    F.write_sheet(where(f"DEPTH_{SHEET}.png"), [W.depth_tile(t, d) if t is not None else None for t, d in
                                                   (m if m else (None, None) for m in made)])
    with open(where(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump([None] * len(made), f)                   # seen only, as the trims
    os.makedirs(HK.PREVIEW, exist_ok=True)
    preview(pieces, os.path.join(out_dir or HK.PREVIEW, f"{SHEET}_preview.png"))
    if "--order" in sys.argv:
        have = json.load(open(HK.ORDER, encoding="utf-8"))
        if SHEET not in have:
            have.append(SHEET)
            json.dump(have, open(HK.ORDER, "w", encoding="utf-8"), indent=1)
    print("wrote", SHEET, "to", out_dir or "the build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
