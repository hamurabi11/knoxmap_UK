"""Boundaries along 45-degree and 2:1 lines, to follow angled roads.

    python diag_walls.py   -> build/sheets/<group>/boundaries_diag_uk_01.png
                              build/preview/diag_boundaries.png

The game's boundaries stand on a square's west or north edge only (WallW,
WallN; Build 42 has no diagonal wall), so along an angled street a garden
front is a staircase. The road graph draws angled edges on lines through tile
corners (raster.lattice_k), so a boundary along one crosses each square in
one of CUTS (14 ways: 45 degrees corner to corner or mid-edge to mid-edge,
2:1 corner to mid-edge, shallow or steep). For each boundary style (STYLES, in Build's names,
knoxbuild/fences.py) one picture per cut, drawn along the line by walls.py's
projector, and three invisible pieces carrying the style's collision on a
west edge, a north edge or both (properties copied by pack.py from the
style's straight pieces: hoppable, climbable...). Build keeps a staircase's
edges as the invisible pieces and lays the pictures along the line
(fences.py, DIAG_*).

Sheet: 24 slots a style: 0-13 the cuts, 16-18 invisible W, N, NW, the rest
empty. Fences and railings (SOLID) are drawn as uk_fences.py's solid parts along the cut,
the three UK fences (uk_closeboard, uk_lap, uk_picket) after the first seven styles. (Walls north of a road are moved forward by Build, picture and
collision together, a whole square: no pictures of their own.)
Heights and colours measured on the straight pieces each style meets
(vanilla's fences and hedges, our brick walls), 2026-10-12.
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image
from scipy import ndimage

import flags
import floor_tiles as F
import uk_fences
import walls as W
from sheet_paths import sheet_file

SHEET = "boundaries_diag_uk_01"
# (p0, p1) on the square, wx wy 0..1; the same list in knoxbuild/fences.py.
CUTS = [((0, 1), (1, 0)), ((0, 0), (1, 1)),                              # 45 degrees, corner to corner
        ((0, 1), (1, .5)), ((0, .5), (1, 0)), ((0, 0), (1, .5)), ((0, .5), (1, 1)),   # 2:1 shallow
        ((0, 1), (.5, 0)), ((.5, 1), (1, 0)), ((0, 0), (.5, 1)), ((.5, 0), (1, 1)),   # 1:2 steep
        # 45 degrees, mid-edge to mid-edge: a boundary drawn down the middle of
        # its collision staircase cuts a square's corner off (user, 2026-10-12:
        # through the corners it stood up to 0.7 of a square off its collision).
        ((.5, 0), (0, .5)), ((1, .5), (.5, 1)), ((.5, 0), (1, .5)), ((0, .5), (.5, 1))]
SLOTS = 24                   # a style's slots: 0-13 the cuts, 16-18 invisible W, N, NW
SHADOW_W, SHADOW_ALPHA = 0.12, 110   # the contact shadow: squares wide, darkest alpha
STYLE_ORDER = ["uk_brick_low", "uk_brick_tall", "hedge_low", "hedge_tall",
               "short_wooden", "tall_wooden", "black_metal",
               "uk_closeboard", "uk_lap", "uk_picket",
               "uk_closeboard_low"]                               # (new styles at the end: the slots before keep their ids)
# Fences and railings as solid parts - posts, the infill with its thickness, rails, a cap -
# along the cut (uk_fences.piece_along; user 2026-10-28: the flat ones looked much thinner
# than vanilla's, and seen end-on a 45-degree one was a line).
SOLID = {"short_wooden", "tall_wooden", "black_metal", "uk_closeboard", "uk_lap", "uk_picket", "uk_closeboard_low"}
HEDGES = {"hedge_low", "hedge_tall"}            # leaves, lit and shaded as vanilla's (hedge_piece)


def _noise(shape, rng, scales=((1, 1.0), (3, 0.7), (8, 0.5))) -> np.ndarray:
    out = np.zeros(shape)
    for s, w in scales:
        out += w * ndimage.gaussian_filter(rng.normal(0, 1, shape), s)
    return out / (out.std() or 1)


def hedge_face(px: int, hpx: int, rng, base, ragged: bool = True) -> np.ndarray:
    """Clipped privet or beech: blotchy leaves, darker hollows, a ragged edge
    (not on a face under a top: the paving showed through)."""
    n = _noise((hpx, px), rng)
    rgb = np.array(base) * (1 + 0.22 * n)[..., None]
    rgb += rng.normal(0, 6, (hpx, px, 1))
    a = np.full((hpx, px), 255.0)
    top = (2.5 + 1.8 * ndimage.gaussian_filter1d(rng.normal(0, 1, px), 2)).astype(int)
    for x in range(px if ragged else 0):
        a[:max(0, top[x]), x] = 0
    return np.dstack([rgb, a])


# ---- hedges (user, 2026-10-28: "these diagonal hedge assets look pretty terrible") --------
# Vanilla's clipped hedge (vegetation_ornamental_01, measured): distinct leaves, lit from the
# top left, over dark pockets; its top the lightest, darkening to the foot. Ours was blurred
# noise, a flat card a piece, each piece its own pattern (a seam at every join). Now each
# pixel takes its leaf from LEAVES, a pattern fixed to the screen and repeating on the
# tile lattice (64, 32), so neighbouring pieces carry on the same leaves at any angle; the
# face's light and the height's shading on top of it; the top outline ragged.
HEDGE_DARK = np.array([24.0, 33.0, 14.0])
HEDGE_MID = np.array([47.0, 63.0, 25.0])
HEDGE_LIGHT = np.array([96.0, 126.0, 55.0])
HEDGE_TOP = 1.32                     # the clipped top, lit (vanilla's top row 103 134 60; 1.18 hardly showed)
HEDGE_FOOT = 0.58                    # its foot, in shade (vanilla's bottom rows 27 31 16)
_LEAVES: dict = {}


def leaves(height_px: int = 64, width_px: int = 128, seed: int = 21) -> np.ndarray:
    """The leaf pattern (RGB, 64 x 128): its value at screen pixel (x, y) is
    LEAVES[y % 64, x % 128], and it is the same again shifted by (64, 32) - the step from
    one square to the next - so it runs on unbroken across pieces."""
    if seed in _LEAVES:
        return _LEAVES[seed]
    r = np.random.default_rng(seed)
    img = np.zeros((height_px, width_px, 3)) + HEDGE_DARK
    pockets = ndimage.gaussian_filter(r.normal(0, 1, (height_px, width_px)), 3, mode="wrap")
    pockets /= pockets.std() or 1
    img *= (1 + 0.20 * pockets)[..., None]
    yy, xx = np.mgrid[-4:5, -4:5]
    for _k in range(1300):
        x, y = r.uniform(0, width_px), r.uniform(0, height_px)
        ang, rx, ry = r.uniform(0, math.pi), r.uniform(2.0, 3.4), r.uniform(1.2, 2.0)   # vanilla's leaves, 4-6 px
        f = r.beta(2.6, 1.4)                                   # mostly mid to light leaves
        col = HEDGE_MID + (HEDGE_LIGHT - HEDGE_MID) * f if f > 0.35 else HEDGE_DARK + (HEDGE_MID - HEDGE_DARK) * f / 0.35
        c, sn = math.cos(ang), math.sin(ang)
        u = (xx * c + yy * sn) / rx
        v = (-xx * sn + yy * c) / ry
        inside = u * u + v * v <= 1
        lit = (xx + yy < 0) & inside                           # the leaf's upper left, catching the light
        for ox, oy in ((0, 0), (width_px // 2, height_px // 2)):   # and its copy one square on
            px = (np.floor(x + ox + xx).astype(int)) % width_px
            py = (np.floor(y + oy + yy).astype(int)) % height_px
            img[py[inside], px[inside]] = col
            img[py[lit], px[lit]] = np.minimum(255, col * 1.18)
    # clumps: the hedge swells and dips (user, 2026-10-28: still blocky beside vanilla's) - a
    # coarser lightening and shading, made the same one square on as the leaves are
    img *= (1 + 0.10 * lattice_noise(height_px, width_px, seed + 1, 5.0))[..., None]   # (0.22: a grid of blobs)
    _LEAVES[seed] = img
    return img


def lattice_noise(h, w, seed, sigma) -> np.ndarray:
    """Smooth noise on the screen's tile lattice: wraps at (w, h) and equal to itself
    shifted by (w/2, h/2), one square on - so it carries across pieces as LEAVES does."""
    r = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(r.normal(0, 1, (h, w)), sigma, mode="wrap")
    n = (n + np.roll(np.roll(n, h // 2, 0), w // 2, 1)) / 2
    return n / (n.std() or 1)


def lumps(width_px: int = 64, seed: int = 33) -> np.ndarray:
    """How far (px, 0-HEDGE_LUMP) the top outline dips at each screen column: smooth, and
    repeating every 64 px (a square's step across), so the next piece's outline carries on."""
    r = np.random.default_rng(seed)
    n = ndimage.gaussian_filter1d(r.normal(0, 1, width_px), 3.0, mode="wrap")
    n = (n - n.min()) / ((n.max() - n.min()) or 1)
    return n * HEDGE_LUMP


HEDGE_FRONT_MAX = 0.12      # m along (1, 1) a hedge's front may stand off its line (a steep one's face ran off the picture)
HEDGE_OVERLAP = 0.3         # m past each end of its cut a hedge piece is drawn (hedge_piece)
HEDGE_LUMP = 5.0             # px: the top outline's bumps (vanilla's clipped hedge is lumpy, not ruled)
HEDGE_SHOULDER = 0.07        # of the face's height: the rounded top edge, catching the light


def _hedge_face(out, depth, o, a, b, light, hgt, top=False):
    """Paint the face o + s a + t b (walls._draw's mapping) with the leaves at each
    pixel's screen place, lit by `light` and shaded by its height z (0 foot .. hgt top)."""
    o, a, b = (np.array(v, float) for v in (o, a, b))
    proj = lambda q: np.array([63 + W.PX * (q[0] - q[1]), 192 + W.PX / 2 * (q[0] + q[1]) - W.PX * q[2]])
    so, sa, sb = proj(o), proj(o + a) - proj(o), proj(o + b) - proj(o)
    m = np.linalg.inv(np.stack([sa, sb], 1))
    ys, xs = np.mgrid[0:F.TILE_H, 0:F.TILE_W] + 0.5
    st = np.einsum("ij,jyx->iyx", m, np.stack([xs - so[0], ys - so[1]]))
    s_, t_ = st
    inside = (s_ >= 0) & (s_ < 1) & (t_ >= 0) & (t_ < 1)
    w = o[:, None, None] + s_ * a[:, None, None] + t_ * b[:, None, None]
    lv = leaves()
    col = lv[ys.astype(int) % lv.shape[0], xs.astype(int) % lv.shape[1]]
    if top:
        shade = HEDGE_TOP * (0.86 + 0.14 * np.clip(t_, 0, 1))      # its back edge rolls away, darker
    else:
        f = np.clip(w[2] / max(hgt, 1e-6), 0, 1)
        shade = HEDGE_FOOT + (1 - HEDGE_FOOT) * f ** 0.7
        shade = np.where(t_ < HEDGE_SHOULDER, shade * (1.0 + 0.14 * (1 - t_ / HEDGE_SHOULDER)), shade)
    out[inside, :3] = np.clip(col * (light * shade)[..., None], 0, 255)[inside]
    out[inside, 3] = 255
    if depth is not None:
        depth[inside] = (W.DEPTH_V0 - W.DEPTH_ALONG * (w[0] + w[1]) - W.DEPTH_UP * w[2])[inside]


def hedge_piece(p0, p1, hpx, tpx, rng, depth=None) -> np.ndarray:
    """A hedge along p0-p1: a box tpx thick, hpx high, centred on the line - its face
    towards the viewer and its top - in leaves (_hedge_face), the top outline ragged, and
    the contact shadow as the other boundaries'."""
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    H, t = hpx / W.PX, tpx / W.PX
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    length = math.hypot(*d)
    n = np.array([d[1], -d[0]]) / length
    if n.sum() < 0:
        n = -n
    light = W.EAST_LIGHT + (1 - W.EAST_LIGHT) * max(0.0, n[1]) / (abs(n[0]) + abs(n[1]))
    # Each piece runs HEDGE_OVERLAP past both ends of its cut: a tile draws nothing outside its
    # own 128 x 256 px, and on a steep line coming towards the viewer the face's foot falls
    # below the picture's bottom (a staircase of cut-off feet, 2026-10-29); its neighbour, a
    # tile on, draws that part again - the same pixels, the leaves being fixed to the screen.
    grow = d / length * HEDGE_OVERLAP
    cut0, cut_d = p0.copy(), d.copy()                      # (the cut itself: the shadow keeps to it)
    p0, d = p0 - grow, d + 2 * grow
    if n.sum() > 1e-9:
        # The front and back edges offset from the line along the world's (1, 1) - straight
        # down the screen - not square to it: the ends then stand on the very columns the
        # line's ends do. A tile draws nothing outside its own 128 px, and squared ends at a
        # piece's left or right corner fell in the next tile's column, a 6 px gap at every
        # such join of a 2:1 hedge (user's picture, 2026-10-28).
        # (k on both coordinates: along (1, 1)) - centred on the line, but the front no further
        # down the screen than HEDGE_FRONT_MAX (the picture's foot; the back takes the rest)
        k = t / 2 / n.sum()
        kf = min(k, HEDGE_FRONT_MAX)
        front, back = p0 + kf, p0 - (2 * k - kf)
        _hedge_face(out, depth, (front[0], front[1], H), (d[0], d[1], 0), (0, 0, -H), light, H)
        _hedge_face(out, depth, (back[0], back[1], H), (d[0], d[1], 0), (2 * k, 2 * k, 0), 1.0, H, top=True)
    else:                                                    # along the view: only its top shows
        front = p0 + n * t / 2
        _hedge_face(out, depth, (front[0] - n[0] * t, front[1] - n[1] * t, H), (d[0], d[1], 0),
                    (n[0] * t, n[1] * t, 0), 1.0, H, top=True)
    back = -n * t
    # the top outline lumpy: each column's top lowered by lumps() at its screen x (the
    # same along a run's pieces), then ragged leaf by leaf; the ends are left whole
    a = out[..., 3] > 0
    has = a.any(0)
    top_y = np.where(has, a.argmax(0), 0)
    dip = np.round(lumps()[np.arange(a.shape[1]) % 64]).astype(int)
    rows = np.arange(a.shape[0])[:, None]
    cut = has[None, :] & (rows < (top_y + dip)[None, :])
    out[cut] = 0
    if depth is not None:
        depth[cut] = np.nan
    r = np.random.default_rng(int(1000 * (p0[0] + 3 * p0[1] + 7 * p1[0] + 11 * p1[1])) % 2 ** 31)
    for share in (0.5, 0.25):
        a = out[..., 3] > 0
        edge = a & ~np.vstack([np.zeros((1, a.shape[1]), bool), a[:-1]])
        drop = edge & (r.random(a.shape) < share)
        out[drop] = 0
        if depth is not None:
            depth[drop] = np.nan
    shade = np.zeros((6, max(1, round(length * W.PX)), 4))
    shade[..., 3] = (np.linspace(1, 0, 6) ** 1.5 * SHADOW_ALPHA)[:, None]
    for side in (1, -1):                                   # each side of the line, the cut's length only
        base = cut0 + side * n * t / 2
        W._draw(out, (base[0], base[1], 0.001), (cut_d[0], cut_d[1], 0),
                (side * n[0] * SHADOW_W, side * n[1] * SHADOW_W, 0), shade, 1.0, soft=True, depth=depth)
    return out


def wood_face(px: int, hpx: int, rng, base) -> np.ndarray:
    """Close-board fence: vertical boards 6 px wide, a post every metre, a gravel board at the foot."""
    rgb = np.zeros((hpx, px, 3)) + base
    for x0 in range(0, px, 6):
        rgb[:, x0:x0 + 6] *= 1 + rng.normal(0, 0.07)
        rgb[:, x0] *= 0.72                                       # the board's edge
    rgb *= (1 + 0.05 * _noise((hpx, px), rng, ((1, 1.0),)))[..., None]
    for x0 in range(0, px, W.PX):
        rgb[:, x0:x0 + 4] = np.array(base) * 0.85                # post
    rgb[-6:] = np.array(base) * 0.6                              # gravel board
    return np.dstack([rgb, np.full((hpx, px), 255.0)])


def railing_face(px: int, hpx: int, rng, base) -> np.ndarray:
    """Black railings: a bar every 8 px, top and bottom rails, spear tops."""
    a = np.zeros((hpx, px))
    rgb = np.zeros((hpx, px, 3)) + base
    for x0 in range(2, px, 8):
        a[2:, x0:x0 + 2] = 255
        a[0:2, x0] = 255                                         # spear tip
    a[6:8] = 255
    a[-4:-2] = 255
    rgb[:, :, :] *= 1 + 0.25 * (np.arange(px) % 8 == 2)[None, :, None]   # a highlight on each bar
    return np.dstack([rgb, a])


def brick_face(faces, mortar):
    def face(px, hpx, rng, base, courses):
        return np.dstack([W.face_texture(px + W.BRICK, courses, faces, mortar, rng)[:, :px], np.full((hpx, px), 255.0)])
    return face


def styles():
    rng = np.random.default_rng(5)
    faces, _m = W.brick_library(rng)
    faces, mortar = W.styled(faces, flags.LEVEL), W.MORTAR
    brick = brick_face(faces, mortar)
    top = lambda px, tpx, rng: np.dstack([W.top_texture(px, faces, mortar, rng)[:tpx], np.full((tpx, px), 255.0)])
    green = lambda px, tpx, rng, base: hedge_face(px, tpx, rng, np.array(base) * 1.15)[..., :]
    # name: (height px, thickness px, face(px, hpx, rng), top(px, tpx, rng) or None)
    return {
        "uk_brick_low": (W.LOW * W.COURSE + W.COPING_H, W.T, lambda px, h, r: brick(px, h, r, None, W.LOW), top),
        "uk_brick_tall": (W.TALL * W.COURSE + W.COPING_H, W.T, lambda px, h, r: brick(px, h, r, None, W.TALL), top),
        "hedge_low": (60, 30, lambda px, h, r: hedge_face(px, h, r, (52, 70, 29), False), lambda px, t, r: green(px, t, r, (52, 70, 29))),
        "hedge_tall": (108, 34, lambda px, h, r: hedge_face(px, h, r, (49, 66, 27), False), lambda px, t, r: green(px, t, r, (49, 66, 27))),
        "short_wooden": (66, 4, lambda px, h, r: wood_face(px, h, r, (88, 64, 42)), None),
        "tall_wooden": (146, 4, lambda px, h, r: wood_face(px, h, r, (80, 46, 27)), None),
        "black_metal": (70, 2, lambda px, h, r: railing_face(px, h, r, (30, 30, 31)), None),
    }


def piece(p0, p1, spec, rng, depth=None) -> np.ndarray:
    """One style's picture along p0-p1 on the square: face (unless edge-on), then
    top; each pixel's depth value into `depth`, if given (walls._draw)."""
    hpx, tpx, face, top = spec
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    H, t = hpx / W.PX, tpx / W.PX
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    length = math.hypot(*d)
    n = np.array([d[1], -d[0]]) / length
    if n.sum() < 0:
        n = -n                                                   # the side facing the viewer
    light = W.EAST_LIGHT + (1 - W.EAST_LIGHT) * max(0.0, n[1]) / (abs(n[0]) + abs(n[1]))
    px = max(1, round(length * W.PX))
    grow = d / length * (2.0 / W.PX)                             # two pixels past each end: no seam between pieces
    p0, d = p0 - grow, d + 2 * grow
    front = p0 + n * t / 2                                       # the box centred on the line
    back = -n * (t + 1.5 / W.PX)                                 # the top a pixel and a half over the face: no seam
    if abs(d[0] - d[1]) > 1e-9:                                  # along the view a face is edge-on
        W._draw(out, (front[0], front[1], H), (d[0], d[1], 0), (0, 0, -H), face(px, hpx, rng), light, depth=depth)
    if top is not None and tpx > 1:
        W._draw(out, (front[0] + back[0], front[1] + back[1], H), (d[0], d[1], 0), (-back[0], -back[1], 0),
                top(px, tpx, rng), W.TOP_LIGHT, depth=depth)
    elif abs(d[0] - d[1]) <= 1e-9:                               # a thin fence seen end-on: a line
        W._draw(out, (front[0], front[1], H), (d[0], d[1], 0), (-n[0] * 0.05, -n[1] * 0.05, 0),
                face(px, max(2, hpx // 20), rng)[:2], 1.0, depth=depth)
    # A soft shadow on the ground along the foot, both sides: ties the
    # picture to the floor it crosses at an angle (user, 2026-10-12: some
    # 45-degree walls looked floaty). Drawn last, only where nothing is.
    shade = np.zeros((6, px, 4))
    shade[..., 3] = (np.linspace(1, 0, 6) ** 1.5 * SHADOW_ALPHA)[:, None]
    for side in (1, -1):
        base = front if side == 1 else front + back
        W._draw(out, (base[0], base[1], 0.001), (d[0], d[1], 0),
                (side * n[0] * SHADOW_W, side * n[1] * SHADOW_W, 0), shade, 1.0, soft=True, depth=depth)
    return out


def invisible() -> np.ndarray:
    """A sprite that draws nothing: one pixel at alpha 1 (an empty one is dropped from the pack)."""
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    out[F.TILE_H - 1, 63] = (0, 0, 0, 1)
    return out


depth_tile = W.depth_tile           # a sprite's depth picture (walls.py)


def build() -> tuple[list, list]:
    """The sheet's sprites and their depth pictures (DEPTH_<sheet>.png)."""
    specs, rng = styles(), np.random.default_rng(9)
    tiles, depths = [], []
    for name in STYLE_ORDER:
        for a, b in CUTS:
            dep = np.full((F.TILE_H, F.TILE_W), np.nan)
            if name in SOLID:
                tiles.append(uk_fences.piece_along(a, b, name, rng, dep))
            elif name in HEDGES:
                tiles.append(hedge_piece(a, b, specs[name][0], specs[name][1], rng, dep))
            else:
                tiles.append(piece(a, b, specs[name], rng, dep))
            depths.append(depth_tile(tiles[-1], dep))
        tiles += [None] * (16 - len(CUTS))
        depths += [None] * (16 - len(CUTS))
        for _k in range(3):
            tiles.append(invisible())
            depths.append(depth_tile(tiles[-1], np.full((F.TILE_H, F.TILE_W), np.nan)))
        tiles += [None] * (SLOTS - 19)
        depths += [None] * (SLOTS - 19)
    return tiles, depths


def preview(tiles) -> None:
    """Each style along a 45-degree and a 2:1 line, both ways, on our flags."""
    fl = F.sheet_tile(sheet_file("blends_street_uk_01.png"), 0)
    n, rows = 14, len(STYLE_ORDER)
    img = Image.new("RGBA", (n * 128 + 40, rows * 520), (40, 40, 40, 255))
    for r, name in enumerate(STYLE_ORDER):
        base = r * SLOTS
        things = {}
        for k in range(3):
            things[(1 + k, 4 - k)] = base + 0                    # 45, one way
            things[(5 + k, 2 + k)] = base + 1                    # 45, the other
        for k in range(2):
            things[(8 + 2 * k, 4 - k)] = base + 2
            things[(9 + 2 * k, 4 - k)] = base + 3
        sub = Image.new("RGBA", (n * 128, 12 * 64 + 192), (0, 0, 0, 0))
        cells = sorted({(x, y) for x in range(n) for y in range(7)}, key=lambda p: (p[0] + p[1], p[0]))
        for x, y in cells:
            sub.alpha_composite(Image.fromarray(fl), ((x - y) * 64 + 5 * 64, (x + y) * 32))
        for x, y in cells:
            if (x, y) in things:
                sub.alpha_composite(Image.fromarray(tiles[things[(x, y)]]), ((x - y) * 64 + 5 * 64, (x + y) * 32))
        img.alpha_composite(sub.crop((0, 160, n * 128, 680)), (0, r * 520))
    img.save(os.path.join(flags.BUILD, "preview", "diag_boundaries.png"))


def main() -> None:
    tiles, depths = build()
    F.write_sheet(sheet_file(SHEET + ".png"), tiles)
    F.write_sheet(sheet_file("DEPTH_" + SHEET + ".png"), depths)
    preview(tiles)
    print("wrote", SHEET, sum(t is not None for t in tiles), "pieces")


if __name__ == "__main__":
    main()
