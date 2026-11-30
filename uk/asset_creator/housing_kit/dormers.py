"""Dormer roofs and rooflights for KnoxMap UK attics (Mapping BACKLOG C2: gabled dormers).

    python dormers.py [covering ...] [--preview]   (KnoxMap's Python)

A dormer in the game is three things (Mapping LOG 2026-10-10, vanilla Muldraugh 6,35):
a pocket of the attic room out into the roof slope, its walls (two cheeks and a
front with a window: ordinary wall objects, here in a painted wall kit, so the
cheek's lower part is hidden by the main slope's tiles drawn after it), and its
own roof on the floor above the attic floor. This draws only that roof, and
rooflights; the walls come from the wall kits that exist.

Sheets (Tile_creator/build/sheets/roofs/):

- roofs_dormer_uk_01_<covering>  a gabled dormer, one tile wide, its pocket two deep
  and the eave square in front, 45 degrees, the covering of the main roof
  (roof_kit / housing_kit's coverings, drawn by the same code). Sixteen slots,
  four per facing (S, E, N, W), the squares from the front back:
      0 front  the eave square: the front gable (painted: the front wall's own
               kit, copied from its North / West piece so the two meet), the
               bargeboards, the roof's front end
      1, 2     over the pocket
      3 back   the square behind the attic wall: the valleys where the dormer's
               roof runs into the main roof's inner peak
  A facing's front faces that way (DormerS: the street is south). The far
  facings (N, W) show only what faces the camera (one roof plane, one bargeboard).
- roofs_dormer_uk_01_flat  a box dormer's flat top (felt, a fascia board):
  0-3 white fascia: top / fascia on the south edge / on the east edge / both;
  4-7 the same with a dark stained fascia (1960s-70s); 8-11 lead (an older dormer).
  A box dormer of any width and facing is these four per square: a fascia on
  each south and east edge that is the box's edge (the north and west ones face
  away from the camera).
- walls_house_uk_dormer_<covering>  a gabled dormer's cheeks: GABLE_WALL's whole kit cut to
  its outlines, hung with the roof's covering (lead under slate): cheek_sheet.
- walls_house_uk_dormer_cuts  a far-eave dormer's near cheek cut to the part above its slope
  (cut_sheet; CUT_WALLS' order, four pieces each).
- roofs_rooflight_uk_01  a rooflight lying on a slope, any covering, laid over the slope tile
  of its square: 0-2 on a 45-degree south slope's rows 1-3, 3-5 east; 6, 7 a small cast-iron
  Victorian one (S / E, row 2); 8, 9 a 30-degree south slope's rows 1-2, 10, 11 east.

Geometry: the game's 2x projection, a world point (x, y, z metres) to screen
u = 64 (x - y), v = 32 (x + y) - 64 z (a storey is 3 m: 192 px). A square's
sprite is 128 x 256 with its floor diamond at the bottom. The dormer is built
in 3D (front wall's top at the attic floor + 3 m, eaves level with it, ridge
half a metre higher, valleys down the main roof's 45-degree slope), drawn with
a depth buffer, and each pixel goes to the sprite of the square under it.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MAKERS = os.path.normpath(os.path.join(HERE, "..", "listed_building_maker", "makers"))
sys.path.insert(0, MAKERS)
import wall_kit as WK  # noqa: E402
import roof_kit as RK  # noqa: E402

F = WK.F
PREVIEW = os.path.join(HERE, "preview")
TW, TH = 128, 256
FACINGS = ("S", "E", "N", "W")
GABLE_WALL = "walls_house_uk_01_render_white"     # the front gable's paint: the cheeks' and front's kit
BARGE = (236, 234, 226)                            # painted bargeboard
WHITE_FASCIA = (238, 238, 234)
DARK_FASCIA = (70, 52, 40)
FELT = (58, 58, 60)
LEAD = (120, 124, 128)
OVER = 0.08                                        # the roof's overhang at the front (m)


def coverings() -> dict:
    sys.path.insert(0, HERE)
    import housing_kit as HK                       # its ROOFS only (read, never written)
    out = dict(RK.COVERINGS)
    out.update(HK.ROOFS)
    out.pop("iron_plate", None)
    return out


# --- a small renderer --------------------------------------------------------------------------

def to_screen(p):
    x, y, z = p
    return 64.0 * (x - y), 32.0 * (x + y) - 64.0 * z


class Canvas:
    """A depth-buffered picture of a few polygons, in screen pixels offset by (ox, oy)."""

    def __init__(self, w: int, h: int, ox: float, oy: float):
        self.w, self.h, self.ox, self.oy = w, h, ox, oy
        self.rgb = np.zeros((h, w, 3), float)
        self.alpha = np.zeros((h, w), bool)
        self.depth = np.full((h, w), -1e9)
        self.world = np.zeros((h, w, 3))           # the surface point under each pixel
        self.kind = np.zeros((h, w), np.int16)     # which surface (a label for texturing)
        self.a = np.full((h, w), 255.0)             # opacity (a shadow is laid over what is below)

    def poly(self, pts, kind: int, color=None):
        """A planar polygon (world points). Back faces (away from the camera, +x +y +z) are skipped."""
        P = np.array(pts, float)
        n = np.cross(P[1] - P[0], P[2] - P[0])
        if n @ np.array([1.0, 1.0, 1.0]) <= 1e-9:
            n = -n
            if n @ np.array([1.0, 1.0, 1.0]) <= 1e-9:
                return
        scr = np.array([to_screen(p) for p in P]) + [self.ox, self.oy]
        mask = Image.new("L", (self.w, self.h), 0)
        ImageDraw.Draw(mask).polygon([tuple(s) for s in scr], fill=255)
        m = np.asarray(mask) > 0
        if not m.any():
            return
        ys, xs = np.nonzero(m)
        u = xs + 0.5 - self.ox
        v = ys + 0.5 - self.oy
        # Solve the plane n . (p - P0) = 0 for the point on screen (u, v):
        # p = P0 + a * (1, -1, 0)/... -> parametrise by the view ray.
        # x - y = u/64, x + y - 2z = v/32; p = (s + u/128, s - u/128, (2s - v/32)/2) ... along (1,1,1).
        base = np.stack([u / 128.0, -u / 128.0, -v / 64.0], -1)   # a point on the ray (x+y = 0 there)
        ray = np.array([1.0, 1.0, 1.0])
        t = ((P[0] - base) @ n) / (ray @ n)
        world = base + t[:, None] * ray
        d = world.sum(-1)                           # nearer the camera: larger x + y + z
        keep = d > self.depth[ys, xs] - 1e-6
        ys, xs, world, d = ys[keep], xs[keep], world[keep], d[keep]
        self.depth[ys, xs] = d
        self.alpha[ys, xs] = True
        self.world[ys, xs] = world
        self.kind[ys, xs] = kind
        if color is not None:
            self.rgb[ys, xs] = color


def light(normal) -> float:
    """A face's light, matched to vanilla's roofs (roofs_02: SlopeS1 1.0, SlopeE1 measured) and
    walls (a North wall face lighter than a West one)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    return float(np.clip(0.62 + 0.30 * n[1] + 0.12 * n[0] + 0.12 * n[2], 0.45, 1.15))


_LIGHT = {}


def vanilla_lights():
    """SlopeS1 and SlopeE1 brightness of vanilla's roofs_02, the covering shading reference."""
    if not _LIGHT:
        s = max(RK.planes(WK.vanilla_tile("roofs_02", 0))[2])
        e = max(RK.planes(WK.vanilla_tile("roofs_02", 5))[2])
        _LIGHT["S"], _LIGHT["E"] = s, e
    return _LIGHT


# --- the gabled dormer, canonical frame (front faces +y, the dormer's column x 0..1) --------

def gabled_scene(cv: Canvas, tf):
    """Faces of a gabled dormer, through tf (canonical point -> world point). Kinds:
    1 west roof plane, 2 east roof plane, 3 front gable, 4 bargeboard, 5 roof edge, 6 ridge."""
    E, R = 3.0, 3.5                                 # eave and ridge height over the attic floor
    def P(x, y, z):
        return tf((x, y, z))
    # The roof planes, from the front overhang back to the valley on the main slope (z = 1 - y).
    cv.poly([P(0, OVER, E), P(0.5, OVER, R), P(0.5, -2.5, R), P(0, -2.0, E)], 1)
    cv.poly([P(1, OVER, E), P(0.5, OVER, R), P(0.5, -2.5, R), P(1, -2.0, E)], 2)
    # The roof's thickness at its front edge, then the bargeboards under it.
    t = 0.06
    cv.poly([P(0, OVER, E), P(0.5, OVER, R), P(0.5, OVER, R - t), P(0, OVER, E - t)], 5)
    cv.poly([P(1, OVER, E), P(0.5, OVER, R), P(0.5, OVER, R - t), P(1, OVER, E - t)], 5)
    b = 0.13
    cv.poly([P(-0.02, OVER, E - t), P(0.5, OVER, R - t), P(0.5, OVER, R - t - b), P(-0.02, OVER, E - t - b)], 4)
    cv.poly([P(1.02, OVER, E - t), P(0.5, OVER, R - t), P(0.5, OVER, R - t - b), P(1.02, OVER, E - t - b)], 4)
    # The front gable, in the wall's plane.
    cv.poly([P(0, 0, E), P(0.5, 0, R), P(1, 0, E)], 3)
    # A ridge of half-round tiles along the top, its two faces.
    r = 0.05
    cv.poly([P(0.5 - r, OVER, R + 0.01), P(0.5, OVER, R + r), P(0.5, -2.5, R + r), P(0.5 - r, -2.5 + r, R + 0.01)], 6)
    cv.poly([P(0.5 + r, OVER, R + 0.01), P(0.5, OVER, R + r), P(0.5, -2.5, R + r), P(0.5 + r, -2.5 + r, R + 0.01)], 6)


def frames():
    """canonical -> world, and canonical square j (0 front .. -3 back) -> world square, per facing."""
    return {
        "S": (lambda p: (p[0], p[1], p[2]), lambda j: (0, j)),
        "N": (lambda p: (p[0], 1 - p[1], p[2]), lambda j: (0, -j)),
        "E": (lambda p: (p[1], p[0], p[2]), lambda j: (j, 0)),
        "W": (lambda p: (1 - p[1], p[0], p[2]), lambda j: (-j, 0)),
    }


def wall_piece(sheet: str, idx: int) -> np.ndarray:
    return F.sheet_tile(WK.sheet_file(sheet + ".png"), idx)


def shade_covering(c: dict, d_index: int, seed: int, top: float, lum: float) -> np.ndarray:
    cover = RK.covering_pixels(c, RK.DIRS[d_index], None, seed)
    return np.clip(cover * np.clip(lum / top, 0.45, 1.15), 0, 255)


def slice_level(cv: Canvas, squares, level_z: float):
    """Cut a canvas into the sprites of `squares` [(sx, sy)] at height level_z: each pixel to
    the square under its surface point (clamped onto the listed ones)."""
    out = {}
    wx = np.floor(cv.world[..., 0] + 1e-6).astype(int)
    wy = np.floor(cv.world[..., 1] + 1e-6).astype(int)
    owner = np.full(cv.alpha.shape, -1)
    sq = list(squares)
    for k, (sx, sy) in enumerate(sq):
        owner[(wx == sx) & (wy == sy) & cv.alpha] = k
    # Overhang pixels (just past the listed squares) go to the nearest listed square.
    left = cv.alpha & (owner < 0)
    if left.any():
        ys, xs = np.nonzero(left)
        pts = cv.world[ys, xs, :2]
        cen = np.array([(sx + 0.5, sy + 0.5) for sx, sy in sq])
        best = np.argmin(((pts[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
        owner[ys, xs] = best
    for k, (sx, sy) in enumerate(sq):
        u0, v0 = to_screen((sx, sy, level_z))
        left_px = int(round(u0 - 64 + cv.ox))
        top_px = int(round(v0 - 192 + cv.oy))
        tile = np.zeros((TH, TW, 4), np.uint8)
        for yy in range(TH):
            Y = top_px + yy
            if not 0 <= Y < cv.h:
                continue
            X0, X1 = max(0, left_px), min(cv.w, left_px + TW)
            if X0 >= X1:
                continue
            sel = owner[Y, X0:X1] == k
            tile[yy, X0 - left_px:X1 - left_px][sel, :3] = np.clip(cv.rgb[Y, X0:X1][sel], 0, 255)
            tile[yy, X0 - left_px:X1 - left_px][sel, 3] = np.clip(cv.a[Y, X0:X1][sel], 0, 255)
        out[(sx, sy)] = tile
    return out


ROOF_SHEET = {"tile": "roofs_uk_01_tile", "slate": "roofs_uk_01_slate",
              "concrete_plain": "roofs_uk_02_concrete_plain", "concrete_brown": "roofs_uk_02_concrete_brown"}


def slope_texture(covering: str, facing: str, cv) -> np.ndarray | None:
    """The main roof's own covering, as its sheet draws it (so a dormer's roof is the same tiles
    in the same light, whatever the texture makers last did to the sheet): a continuous 45-degree
    slope of its SlopeE1-3 (or SlopeS1-3) pieces laid over the whole canvas, read back per pixel."""
    sheet = ROOF_SHEET.get(covering)
    if not sheet or not os.path.exists(WK.sheet_file(sheet + ".png")):
        return None
    slots = {"E": (5, 4, 3), "S": (0, 1, 2)}[facing]
    pieces = [F.sheet_tile(WK.sheet_file(sheet + ".png"), i) for i in slots]
    canvas = Image.new("RGBA", (cv.w, cv.h), (0, 0, 0, 0))
    squares = []
    for a in range(-24, 24):           # down the slope (to its eave): x for an E slope, y for S
        for b in range(-24, 24):       # along it
            h = -a                     # metres up the slope
            lvl, k = divmod(h, 3)
            x, y = (a, b) if facing == "E" else (b, a)
            squares.append((lvl, x + y, x, y, k))
    for lvl, _s, x, y, k in sorted(squares):
        u0, v0 = to_screen((x, y, 3.0 * lvl))
        left, top = int(round(u0 - 64 + cv.ox)), int(round(v0 - 192 + cv.oy))
        if -TW < left < cv.w and -TH < top < cv.h:
            canvas.paste(Image.fromarray(pieces[k]), (left, top), Image.fromarray(pieces[k]))
    return np.asarray(canvas).astype(float)


def gabled_tiles(covering: str, c: dict) -> list[np.ndarray]:
    lights = vanilla_lights()
    top = lights["S"]
    north = wall_piece(GABLE_WALL, 1)
    west = wall_piece(GABLE_WALL, 0)
    tiles = []
    for fi, facing in enumerate(FACINGS):
        tf, sqf = frames()[facing]
        cv = Canvas(900, 700, 450, 520)
        gabled_scene(cv, tf)
        # Colour each surface. Roof planes: the covering, its courses along the planes' eaves.
        for kind in (1, 2):
            m = cv.alpha & (cv.kind == kind)
            if not m.any():
                continue
            # The plane's normal in world terms, from three of its points.
            pa = np.array(tf((0 if kind == 1 else 1, 0, 3.0)))
            pb = np.array(tf((0.5, 0, 3.5)))
            pc = np.array(tf((0 if kind == 1 else 1, -1, 3.0)))
            n = np.cross(pb - pa, pc - pa)
            if n[2] < 0:
                n = -n
            n = n / np.linalg.norm(n)
            # Vanilla's own light for a slope facing that way (S, E); others between.
            lum = top * (0.5 + 0.5 * max(0.0, n[1] * np.sqrt(2))) + lights["E"] * (0.5 * max(0.0, n[0] * np.sqrt(2)))
            if n[0] > 0.1:
                lum = lights["E"]
            elif n[1] > 0.1:
                lum = top
            # Courses run along the eaves: along world y for an E/W facing plane, else x.
            d_index = 1 if abs(n[0]) > abs(n[1]) else 0
            # The covering drawn in screen space at its square's offset so courses match the
            # main roof's tiles (covering_pixels works on one 128 x 256 tile's frame).
            ys, xs = np.nonzero(m)
            tex = slope_texture(covering, "E" if d_index == 1 else "S", cv)
            if tex is not None and (tex[ys, xs, 3] > 0).mean() > 0.95:
                cv.rgb[ys, xs] = tex[ys, xs, :3]
                hole = tex[ys, xs, 3] == 0
                if hole.any():
                    cv.rgb[ys[hole], xs[hole]] = tex[..., :3][tex[..., 3] > 0].mean(0)
            else:
                cover = shade_covering(c, d_index, 9000 + 97 * fi + kind, top, lum)
                cv.rgb[ys, xs] = cover[(ys - cv.oy) % TH, (xs - cv.ox) % TW]
        rm = cv.alpha & ((cv.kind == 1) | (cv.kind == 2))
        roof_mean = cv.rgb[rm].mean(0) if rm.any() else np.array(c["rgb"], float)
        # Roof edge (tile ends seen end-on): the covering darkened.
        m = cv.alpha & (cv.kind == 5)
        cv.rgb[m] = roof_mean * 0.55
        # The ridge tiles: the covering's colour, darker (clay ridge, slate's grey ridge).
        m = cv.alpha & (cv.kind == 6)
        cv.rgb[m] = roof_mean * 0.72
        # The eaves' shadow: dark, half see-through.
        m = cv.alpha & (cv.kind == 7)
        cv.rgb[m] = (18, 16, 14)
        cv.a[m] = 120
        # Bargeboards.
        m = cv.alpha & (cv.kind == 4)
        cv.rgb[m] = np.array(BARGE) * (0.97 if facing in ("S", "N") else 0.86)
        # The front gable: the wall kit's own pixels where a wall on that edge would stand,
        # so it continues the front wall below it (North piece for S, West piece for E).
        m = cv.alpha & (cv.kind == 3)
        if m.any():
            piece = north if facing in ("S", "N") else west
            sx, sy = sqf(0)
            u0, v0 = to_screen((sx, sy, 3.0))
            ys, xs = np.nonzero(m)
            py = ys - int(round(v0 - 192 + cv.oy))
            px = xs - int(round(u0 - 64 + cv.ox))
            ok = (py >= 0) & (py < TH) & (px >= 0) & (px < TW) & (piece[np.clip(py, 0, TH - 1), np.clip(px, 0, TW - 1), 3] > 0)
            cv.rgb[ys, xs] = np.array(BARGE) * 0.95
            cv.rgb[ys[ok], xs[ok]] = piece[py[ok], px[ok], :3]
        squares = [sqf(j) for j in (0, -1, -2, -3)]
        sl = slice_level(cv, squares, 3.0)
        tiles += [sl[s] for s in squares]
    return tiles


# --- small dormers (review 2026-11-16: the Church St ones are hipped, the front nearly all window) --

# A small dormer, two squares along the eave, its pocket one square deep (the row by the attic
# wall), so its front stands two squares up from the eave where the slope is 2 m high: what shows
# of it is the top third of a storey, all window (a white three-light casement), under a roof
# whose eaves are level with the attic walls' tops. The game's front wall and window are there
# too (a wall is a storey high and its window a real one); these sprites, laid over the roof, are
# what the street sees. Per facing (S, E) ten squares: on the attic floor the front row's two and
# the pocket row's two (window, cheeks), then on the floor above three rows of two (the roof).
# roofs_dormer_uk_02_<covering>: gabled S 0-9, gabled E 10-19, hipped S 20-29, hipped E 30-39.
SMALL_SQUARES_Z = [(0, 0), (1, 0), (0, -1), (1, -1)]
SMALL_SQUARES_UP = [(0, 0), (1, 0), (0, -1), (1, -1), (0, -2), (1, -2)]
CASEMENT = (240, 240, 236)
GLASS = (58, 72, 82)


def small_scene(cv, tf, hipped: bool):
    """Kinds: 1 W roof plane, 2 E roof plane, 8 front hip plane, 3 front gable, 4 bargeboard,
    6 ridge and hips, 9 window front, 10 sill, 11 cheeks."""
    E, R, o = 3.0, 4.0, 0.1                    # eaves, ridge (45 degrees), overhang

    def P(x, y, z):
        return tf((x, y, z))
    # white boxed eaves and a dark gutter under them, along the front and both sides (they are
    # what draws a dormer's roof out of the same tiles as the roof behind it: Church St)
    fz, gz = 0.09, 0.05
    for a, b in (((-o, o), (2 + o, o)), ((-o, o), (-o, -1 + o)), ((2 + o, o), (2 + o, -1 + o))):
        (ax, ay), (bx, by) = a, b
        cv.poly([P(ax, ay, E - o), P(bx, by, E - o), P(bx, by, E - o - fz), P(ax, ay, E - o - fz)], 12)
        cv.poly([P(ax, ay, E - o - fz), P(bx, by, E - o - fz), P(bx, by, E - o - fz - gz), P(ax, ay, E - o - fz - gz)], 13)
    if hipped:
        cv.poly([P(-o, o, E - o), P(2 + o, o, E - o), P(1, -1, R)], 8)
        cv.poly([P(-o, o, E - o), P(1, -1, R), P(1, -2, R), P(-o, -1 + o, E - o)], 1)
        cv.poly([P(2 + o, o, E - o), P(1, -1, R), P(1, -2, R), P(2 + o, -1 + o, E - o)], 2)
        r = 0.08
        for a, b in (((-o, o, E - o), (1, -1, R)), ((2 + o, o, E - o), (1, -1, R)), ((1, -1, R), (1, -2, R))):
            a, b = np.array(a, float), np.array(b, float)
            cv.poly([P(*(a + (0, 0, r))), P(*(b + (0, 0, r))), P(*(b + (r, r, 0))), P(*(a + (r, r, 0)))], 6)
    else:
        cv.poly([P(-o, o, E - o), P(1, o, R), P(1, -2, R), P(-o, -1 + o, E - o)], 1)
        cv.poly([P(2 + o, o, E - o), P(1, o, R), P(1, -2, R), P(2 + o, -1 + o, E - o)], 2)
        cv.poly([P(0, 0, E), P(1, 0, R), P(2, 0, E)], 3)
        b = 0.12
        cv.poly([P(-o, o, E - o), P(1, o, R), P(1, o, R - b), P(-o, o, E - o - b)], 4)
        cv.poly([P(2 + o, o, E - o), P(1, o, R), P(1, o, R - b), P(2 + o, o, E - o - b)], 4)
        r = 0.05
        cv.poly([P(1 - r, o, R + 0.01), P(1, o, R + r), P(1, -2, R + r), P(1 - r, -2, R + 0.01)], 6)
        cv.poly([P(1 + r, o, R + 0.01), P(1, o, R + r), P(1, -2, R + r), P(1 + r, -2, R + 0.01)], 6)
    # the front: window from the slope (2 m) to the eaves, a sill under it
    cv.poly([P(0, 0, 2.0), P(2, 0, 2.0), P(2, 0, E), P(0, 0, E)], 9)
    cv.poly([P(0, 0.06, 2.02), P(2, 0.06, 2.02), P(2, 0.06, 2.1), P(0, 0.06, 2.1)], 10)
    # the cheeks: from the slope (z = 2 - y) to the eaves, over the pocket
    for x in (0, 2):
        cv.poly([P(x, 0, 2.0), P(x, 0, E), P(x, -1, E)], 11)


def window_front(u, z) -> np.ndarray:
    """A white three-light casement over the front: u along it (0-2 m), z up (2-3 m). RGB."""
    rgb = np.empty(u.shape + (3,))
    rgb[...] = GLASS
    sky = np.clip((z - 2.0) / 1.0, 0, 1)
    rgb += (np.array((120, 140, 154)) - np.array(GLASS)) * (sky[..., None] ** 2) * 0.6
    f = 0.075
    frame = (u < f) | (u > 2 - f) | (z < 2.0 + f + 0.02) | (z > 3.0 - f)
    mull = (np.abs(u - 2 / 3) < 0.03) | (np.abs(u - 4 / 3) < 0.03)
    transom = np.abs(z - 2.72) < 0.025
    rgb[frame | mull | transom] = CASEMENT
    return rgb


def sqf_small(facing: str, along: int, depth: int):
    """The world square of a small dormer's square (along the eave; depth 0 the front row)."""
    return (along, depth) if facing == "S" else (depth, along)


def small_tiles(covering: str, c: dict, hipped: bool) -> list:
    tiles = []
    for facing in ("S", "E"):
        tf, _sqf = frames()[facing]
        cv = Canvas(1000, 800, 500, 600)
        small_scene(cv, tf, hipped)
        we = facing == "S"
        for kind in (1, 2, 8):
            m = cv.alpha & (cv.kind == kind)
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            # the main roof's own pieces facing the same way (slope_texture): kind 2 faces +x on a
            # south dormer (+y on an east one), the hip's front plane faces the street
            face = {2: "E" if we else "S", 8: "S" if we else "E", 1: "E" if we else "S"}[kind]
            tex = slope_texture(covering, face, cv)
            if tex is not None:
                cv.rgb[ys, xs] = tex[ys, xs, :3]
                hole = tex[ys, xs, 3] == 0
                if hole.any():
                    cv.rgb[ys[hole], xs[hole]] = tex[..., :3][tex[..., 3] > 0].mean(0)
            else:
                cv.rgb[ys, xs] = np.array(c["rgb"])
        rm = cv.alpha & np.isin(cv.kind, (1, 2, 8))
        roof_mean = cv.rgb[rm].mean(0) if rm.any() else np.array(c["rgb"], float)
        m = cv.alpha & (cv.kind == 6)
        cv.rgb[m] = roof_mean * 0.6
        m = cv.alpha & (cv.kind == 8)                 # the hip's front plane: a shade lighter
        cv.rgb[m] = np.clip(cv.rgb[m] * 1.16, 0, 255)
        m = cv.alpha & (cv.kind == 4)
        cv.rgb[m] = np.array(BARGE) * (0.97 if we else 0.86)
        m = cv.alpha & (cv.kind == 12)
        cv.rgb[m] = np.array(BARGE) * 0.95
        m = cv.alpha & (cv.kind == 13)
        cv.rgb[m] = (34, 32, 30)
        m = cv.alpha & (cv.kind == 3)
        cv.rgb[m] = np.array(BARGE) * (0.93 if we else 0.82)
        m = cv.alpha & (cv.kind == 10)
        cv.rgb[m] = np.array(CASEMENT) * 0.9
        # cheeks: tile-hung in the roof's covering, in shade
        m = cv.alpha & (cv.kind == 11)
        if m.any():
            ys, xs = np.nonzero(m)
            tex = slope_texture(covering, "S" if we else "E", cv)
            cv.rgb[ys, xs] = (tex[ys, xs, :3] if tex is not None else np.array(c["rgb"])) * 0.62
        m = cv.alpha & (cv.kind == 9)
        if m.any():
            ys, xs = np.nonzero(m)
            w = cv.world[ys, xs]
            u = w[:, 0] if we else w[:, 1]
            cv.rgb[ys, xs] = window_front(u, w[:, 2]) * (1.0 if we else 0.88)
        # cut into squares: below the eaves on the attic floor, the rest on the floor above
        low = cv.alpha & (cv.world[..., 2] < 2.999)
        full = cv.alpha.copy()
        for level_z, squares, sel in ((0.0, SMALL_SQUARES_Z, low), (3.0, SMALL_SQUARES_UP, full & ~low)):
            cv.alpha = sel
            sq = [sqf_small(facing, a, d) for a, d in squares]
            sl = slice_level(cv, sq, level_z)
            tiles += [sl[q] for q in sq]
        cv.alpha = full
    return tiles


# --- small dormers, v3 (review 2 2026-11-16: a letterbox front; 2:3 glass, raised eaves) -----------

# The front still starts where the slope is 2 m up (the pocket by the attic wall), but its eaves
# stand at SMALL_EAVES (above the attic walls' 3 m: the sprites draw over the wall's top), so the
# glass is about 1.1 m tall: a three-light casement about 2:3 on a two-square dormer (over a pair
# of windows), a pair of casements on a one-square dormer (over a single window). Hipped or
# gabled, 45 degrees. roofs_dormer_uk_03_<covering>, per kind (hipped 0-41, gabled 42-83), per
# width (two squares at +0, one at +28), per facing (S, then E at +7 x width): on the attic floor
# the front row's, the pocket row's and the row behind's squares, then on the floor above rows
# 0, -1, -2, -3 (front to back), each row along the eave.
SMALL_EAVES = 3.3
SMALL_KINDS = ("hipped", "gabled")


def small3_base(kind: str, width: int, facing: str) -> int:
    return SMALL_KINDS.index(kind) * 42 + (0 if width == 2 else 28) + (0 if facing == "S" else 7 * width)


def small3_scene(cv, tf, hipped: bool, w: int):
    """Kinds as small_scene's."""
    E, o = SMALL_EAVES, 0.1
    R = E + w / 2
    ye, yr = 2 - (E - o), 2 - R                 # where the eaves and the ridge meet the main slope

    def P(x, y, z):
        return tf((x, y, z))
    fz, gz = 0.09, 0.05
    for (ax, ay), (bx, by) in (((-o, o), (w + o, o)), ((-o, o), (-o, ye)), ((w + o, o), (w + o, ye))):
        cv.poly([P(ax, ay, E - o), P(bx, by, E - o), P(bx, by, E - o - fz), P(ax, ay, E - o - fz)], 12)
        cv.poly([P(ax, ay, E - o - fz), P(bx, by, E - o - fz), P(bx, by, E - o - fz - gz), P(ax, ay, E - o - fz - gz)], 13)
    if hipped:
        ys = o - (R - (E - o))                  # the ridge's front end
        cv.poly([P(-o, o, E - o), P(w + o, o, E - o), P(w / 2, ys, R)], 8)
        cv.poly([P(-o, o, E - o), P(w / 2, ys, R), P(w / 2, yr, R), P(-o, ye, E - o)], 1)
        cv.poly([P(w + o, o, E - o), P(w / 2, ys, R), P(w / 2, yr, R), P(w + o, ye, E - o)], 2)
        r = 0.07
        for a, b in (((-o, o, E - o), (w / 2, ys, R)), ((w + o, o, E - o), (w / 2, ys, R)), ((w / 2, ys, R), (w / 2, yr, R))):
            a, b = np.array(a, float), np.array(b, float)
            cv.poly([P(*(a + (0, 0, r))), P(*(b + (0, 0, r))), P(*(b + (r, r, 0))), P(*(a + (r, r, 0)))], 6)
    else:
        cv.poly([P(-o, o, E - o), P(w / 2, o, R), P(w / 2, yr, R), P(-o, ye, E - o)], 1)
        cv.poly([P(w + o, o, E - o), P(w / 2, o, R), P(w / 2, yr, R), P(w + o, ye, E - o)], 2)
        cv.poly([P(0, 0, E), P(w / 2, 0, R), P(w, 0, E)], 3)
        b = 0.1
        cv.poly([P(-o, o, E - o), P(w / 2, o, R), P(w / 2, o, R - b), P(-o, o, E - o - b)], 4)
        cv.poly([P(w + o, o, E - o), P(w / 2, o, R), P(w / 2, o, R - b), P(w + o, o, E - o - b)], 4)
        r = 0.05
        cv.poly([P(w / 2 - r, o, R + 0.01), P(w / 2, o, R + r), P(w / 2, yr, R + r), P(w / 2 - r, yr, R + 0.01)], 6)
        cv.poly([P(w / 2 + r, o, R + 0.01), P(w / 2, o, R + r), P(w / 2, yr, R + r), P(w / 2 + r, yr, R + 0.01)], 6)
    cv.poly([P(0, 0, 2.0), P(w, 0, 2.0), P(w, 0, E), P(0, 0, E)], 9)
    cv.poly([P(-0.02, 0.07, 2.03), P(w + 0.02, 0.07, 2.03), P(w + 0.02, 0.07, 2.1), P(-0.02, 0.07, 2.1)], 10)
    for x in (0, w):
        cv.poly([P(x, 0, 2.0), P(x, 0, E), P(x, 2 - E, E)], 11)


def window_front3(u, z, w: int) -> np.ndarray:
    """The front: a white lining round a casement, w squares wide (u along it), 2 m to the eaves."""
    rgb = np.empty(u.shape + (3,))
    rgb[...] = GLASS
    top = SMALL_EAVES - 0.1
    sky = np.clip((z - 2.0) / (top - 2.0), 0, 1)
    rgb += (np.array((128, 148, 160)) - np.array(GLASS)) * (sky[..., None] ** 2) * 0.65
    f = 0.08
    frame = (u < f) | (u > w - f) | (z < 2.1 + 0.04) | (z > top - f)
    lights = 3 if w == 2 else 2
    mull = np.zeros(u.shape, bool)
    for k in range(1, lights):
        mull |= np.abs(u - k * w / lights) < 0.03
    transom = np.abs(z - (top - 0.3)) < 0.025
    rgb[frame | mull | transom] = CASEMENT
    # the lining round the frame, a shade off white, and its shadow under the eaves
    lining = (u < 0.04) | (u > w - 0.04) | (z > top - 0.035)
    rgb[lining] = np.array(CASEMENT) * 0.9
    return rgb


def small3_tiles(covering: str, c: dict, hipped: bool, w: int) -> list:
    tiles = []
    for facing in ("S", "E"):
        tf, _sqf = frames()[facing]
        cv = Canvas(1100, 900, 500, 650)
        small3_scene(cv, tf, hipped, w)
        we = facing == "S"
        for kind in (1, 2, 8, 11):
            m = cv.alpha & (cv.kind == kind)
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            face = {2: "E" if we else "S", 8: "S" if we else "E", 1: "E" if we else "S", 11: "E" if we else "S"}[kind]
            tex = slope_texture(covering, face, cv)
            if tex is not None:
                cv.rgb[ys, xs] = tex[ys, xs, :3]
                hole = tex[ys, xs, 3] == 0
                if hole.any():
                    cv.rgb[ys[hole], xs[hole]] = tex[..., :3][tex[..., 3] > 0].mean(0)
            else:
                cv.rgb[ys, xs] = np.array(c["rgb"])
            if kind == 11:
                cv.rgb[ys, xs] *= 0.82                     # the cheeks: tile-hung, in the eaves' shade
            if kind == 8:
                cv.rgb[ys, xs] = np.clip(cv.rgb[ys, xs] * 1.12, 0, 255)
        rm = cv.alpha & np.isin(cv.kind, (1, 2, 8))
        roof_mean = cv.rgb[rm].mean(0) if rm.any() else np.array(c["rgb"], float)
        for kind, rgb in ((6, roof_mean * 0.6), (4, np.array(BARGE) * (0.97 if we else 0.86)),
                          (12, np.array(BARGE) * 0.95), (13, np.array((34, 32, 30), float)),
                          (3, np.array(BARGE) * (0.93 if we else 0.82)), (10, np.array(CASEMENT) * 0.9)):
            m = cv.alpha & (cv.kind == kind)
            cv.rgb[m] = rgb
        m = cv.alpha & (cv.kind == 9)
        if m.any():
            ys, xs = np.nonzero(m)
            wp = cv.world[ys, xs]
            u = wp[:, 0] if we else wp[:, 1]
            cv.rgb[ys, xs] = window_front3(u, wp[:, 2], w) * (1.0 if we else 0.88)
        low = cv.alpha & (cv.world[..., 2] < 2.999)
        full = cv.alpha.copy()
        rows_z, rows_up = (0, -1, -2), (0, -1, -2, -3)
        for level_z, rows, sel in ((0.0, rows_z, low), (3.0, rows_up, full & ~low)):
            cv.alpha = sel
            sq = [sqf_small(facing, a, r) for r in rows for a in range(w)]
            sl = slice_level(cv, sq, level_z)
            tiles += [sl[q] for q in sq]
        cv.alpha = full
    return tiles


def small3_sheet(covering: str, c: dict) -> list:
    tiles = []
    for kind in SMALL_KINDS:
        for w in (2, 1):
            assert len(tiles) == small3_base(kind, w, "S"), (kind, w, len(tiles))
            tiles += small3_tiles(covering, c, kind == "hipped", w)
    return tiles


# --- box dormer tops ----------------------------------------------------------------------------

def box_tile(top_rgb, fascia_rgb, south: bool, east: bool, seed: int) -> np.ndarray:
    """One square of a box dormer's flat top at the attic floor + 3 m, its fascia on its south
    and / or east edge (3.0 to 3.16 m, 4 cm proud), the felt at 3.14."""
    cv = Canvas(TW, TH, 64, 192 + 192)             # square (0, 0), level base z = 3
    zt, zb, o = 3.14, 3.0, 0.0     # flush: a board proud of the edge left the sprite's column (seams)
    cv.poly([(0, 0, zt), (1, 0, zt), (1, 1, zt), (0, 1, zt)], 1)
    if south:
        cv.poly([(0, 1 + o, zb), (1 + (o if east else 0), 1 + o, zb), (1 + (o if east else 0), 1 + o, zt + 0.02),
                 (0, 1 + o, zt + 0.02)], 2)
        cv.poly([(0, 1, zt + 0.02), (1, 1, zt + 0.02), (1, 1 + o, zt + 0.02), (0, 1 + o, zt + 0.02)], 4)
    if east:
        cv.poly([(1 + o, 0, zb), (1 + o, 1 + (o if south else 0), zb), (1 + o, 1 + (o if south else 0), zt + 0.02),
                 (1 + o, 0, zt + 0.02)], 3)
        cv.poly([(1, 0, zt + 0.02), (1 + o, 0, zt + 0.02), (1 + o, 1, zt + 0.02), (1, 1, zt + 0.02)], 4)
    r = np.random.default_rng(seed)
    out = np.zeros((TH, TW, 4), np.uint8)
    m = cv.alpha
    rgb = np.zeros((TH, TW, 3))
    # Felt: mineral grain, faint lap lines along x; lead: rolls every 0.6 m along y.
    grain = r.normal(0, 1, (TH, TW))
    k1 = m & (cv.kind == 1)
    base = np.array(top_rgb, float) * 0.92
    rgb[k1] = base * (1 + 0.05 * grain[k1, None])
    if top_rgb == LEAD:
        w = cv.world[..., 0]
        roll = np.abs(((w * 1.0) % 0.5) - 0.25) < 0.02
        rgb[k1 & roll] *= 1.18
    else:
        lap = np.abs((cv.world[..., 1] % 0.33) - 0.0) < 0.02
        rgb[k1 & lap] *= 0.9
    rgb[m & (cv.kind == 2)] = np.array(fascia_rgb) * 0.98
    rgb[m & (cv.kind == 3)] = np.array(fascia_rgb) * 0.86
    rgb[m & (cv.kind == 4)] = np.array(fascia_rgb) * 1.02
    out[m, :3] = np.clip(rgb[m], 0, 255)
    out[m, 3] = 255
    return out


def flat_tiles() -> list[np.ndarray]:
    tiles = []
    for k, (top, fas) in enumerate(((FELT, WHITE_FASCIA), (FELT, DARK_FASCIA), (LEAD, (110, 114, 118)))):
        for s, e in ((False, False), (True, False), (False, True), (True, True)):
            tiles.append(box_tile(top, fas, s, e, 77 + k))
    return tiles


# --- rooflights ---------------------------------------------------------------------------------

ROOFLIGHT_FRAME = (58, 61, 64)        # dark grey aluminium (review 2026-11-16: the light frame read flat)


def rooflight_tile(facing: str, pitch: float, size=(0.62, 0.95), frame_rgb=ROOFLIGHT_FRAME,
                   glass=(52, 64, 74), row: int = 1) -> np.ndarray:
    """A rooflight on a slope of `pitch` degrees in square (0, 0) at level base 0, its sill 0.2 m
    up the slope from the square's low edge, standing 3 cm proud of the covering."""
    t = np.tan(np.radians(pitch))
    lift = 0.05 + (row - 1) * t        # on slope row `row` (SlopeS<row>): its low edge that much up
    # The slope rises away from its low edge: a south slope rises to the north (-y).
    w, l = size
    if facing == "S":
        def P(a, s):   # a across the slope (x), s up the slope (from the low edge y = 1)
            return (a, 1 - s, s * t + lift)
        a0, s0 = 0.5 - w / 2, 0.15
    else:
        def P(a, s):
            return (1 - s, a, s * t + lift)
        a0, s0 = 0.5 - w / 2, 0.15
    ls = l * np.cos(np.radians(pitch)) if pitch > 35 else l * 0.9
    cv = Canvas(TW, TH, 64, 192)
    cv.poly([P(a0, s0), P(a0 + w, s0), P(a0 + w, s0 + ls), P(a0, s0 + ls)], 1)
    f = 0.06
    cv.poly([P(a0 + f, s0 + f), P(a0 + w - f, s0 + f), P(a0 + w - f, s0 + ls - f), P(a0 + f, s0 + ls - f)], 2)
    # The frame's low edge, seen from the front: a sliver of upstand.
    out = np.zeros((TH, TW, 4), np.uint8)
    m = cv.alpha
    rgb = np.zeros((TH, TW, 3))
    rgb[m & (cv.kind == 1)] = frame_rgb
    g = m & (cv.kind == 2)
    # Glass: dark, the sky's reflection light at the top of the pane fading down it.
    s_coord = (cv.world[..., 2] - lift) / max(t, 1e-6)
    sky = np.clip((s_coord - s0) / max(ls, 1e-6), 0, 1)
    rgb[g] = np.array(glass) + (np.array((150, 170, 184)) - np.array(glass)) * (sky[g, None] ** 2.2) * 0.85
    out[m, :3] = np.clip(rgb[m], 0, 255)
    out[m, 3] = 255
    # A 1 px flashing shadow along its downslope edge and its right-hand edge on the covering.
    sh = np.zeros_like(m)
    sh[1:] |= m[:-1] & ~m[1:]
    sh[:, 1:] |= m[:, :-1] & ~m[:, 1:]
    out[sh] = (24, 24, 26, 150)
    return out


def rooflight_tiles() -> list[np.ndarray]:
    """0-2 on a 45-degree south slope's rows 1-3 (SlopeS1-3), 3-5 east (SlopeE1-3); 6, 7 a cast-iron
    one, S / E row 2; 8, 9 on a 30-degree south slope's rows 1, 2 (Slope30S1-2), 10, 11 east."""
    iron = dict(size=(0.42, 0.6), frame_rgb=(46, 48, 50))
    return ([rooflight_tile("S", 45, row=k) for k in (1, 2, 3)] + [rooflight_tile("E", 45, row=k) for k in (1, 2, 3)]
            + [rooflight_tile("S", 45, row=2, **iron), rooflight_tile("E", 45, row=2, **iron)]
            + [rooflight_tile("S", 30, row=k) for k in (1, 2)] + [rooflight_tile("E", 30, row=k) for k in (1, 2)])


# --- dormer cheeks -------------------------------------------------------------------------------

def cheek_sheet(covering: str, c: dict) -> list[np.ndarray]:
    """A gabled dormer's cheeks, walls_house_uk_dormer_<covering>: every piece of GABLE_WALL's
    kit (its 120 slots, so it is a full set for regional_uk.wall_entry) cut to the same
    outline and hung with the main roof's own covering, in its weathered colour - as
    Hampshire's tile-hung dormer cheeks are - or, under slate, dressed in lead. Tile-hung
    to match, the cheek reads as part of the roof, not as a white wedge (review
    2026-11-16), and darker than the roof (in the dormer's own shadow)."""
    sheet = WK.sheet_file(GABLE_WALL + ".png")
    n = len(json.load(open(WK.sheet_file(GABLE_WALL + ".slots.json"), encoding="utf-8")))
    west, north = wall_piece(GABLE_WALL, 0), wall_piece(GABLE_WALL, 1)
    lw = west[..., :3][west[..., 3] > 0].mean()
    ln = north[..., :3][north[..., 3] > 0].mean()
    # (review 2 2026-11-16: slate cheeks in slate, not plain lead; every covering's tone and
    # course scale the host roof's own: its sheet's SlopeE / SlopeS pieces, as the roofs are)
    class _C:
        w, h, ox, oy = TW, TH, 64, 192
    tex_w = slope_texture(covering, "E", _C)
    tex_n = slope_texture(covering, "S", _C)
    tiles = []
    for i in range(n):
        t = F.sheet_tile(sheet, i)
        a = t[..., 3] > 0
        out = np.zeros_like(t)
        if not a.any():
            tiles.append(out)
            continue
        # Which way the piece's faces run: a West piece's courses along world y (screen
        # slope -1/2), a North one's along x (+1/2); a corner has both, split at its middle.
        lum = t[..., :3].astype(float).mean(-1)
        rgb = np.zeros(t.shape[:2] + (3,))
        for d_index, face_light in ((1, lw), (0, ln)):
            tex = tex_w if d_index == 1 else tex_n
            if tex is not None and (tex[..., 3] > 0).any():
                face = tex[..., :3].copy()
                face[tex[..., 3] == 0] = tex[..., :3][tex[..., 3] > 0].mean(0)
            else:
                hung = dict(c, course=max(4, c.get("course", 6) - 1))
                face = RK.covering_pixels(hung, RK.DIRS[d_index], None, 500 + 7 * i + d_index)
            # a little darker than the roof (in the dormer's own shadow), the wall piece's own
            # light and shade across it
            shade = 0.84 * np.clip(lum / max(face_light, 1e-6), 0.8, 1.15)
            piece = face * shade[..., None]
            if d_index == 1:
                rgb[...] = piece
            else:
                # The North-running faces: where the source is lit as a North face.
                north_face = np.abs(lum - ln) < np.abs(lum - lw)
                rgb[north_face] = piece[north_face]
        out[a, :3] = np.clip(rgb[a], 0, 255).astype(np.uint8)
        out[a, 3] = t[a, 3]
        tiles.append(out)
    return tiles


# --- cut cheeks for the far eaves ----------------------------------------------------------------

# A dormer on a far eave (facing north or west) has its near cheek standing on a slope the game
# does not draw (a roof's far half draws nothing): a whole wall piece stood out of the roof as a
# box. Its cheek is cut to the part above that slope: walls_house_uk_dormer_cuts, four pieces per
# wall kit - a West piece over the first and second rows up from the eave (a north-facing
# dormer's east cheek), then a North piece over each (a west-facing one's south cheek).
CUT_WALLS = ["walls_house_uk_dormer_tile", "walls_house_uk_dormer_slate", "walls_house_uk_dormer_concrete_plain",
             "walls_house_uk_dormer_concrete_brown", "walls_house_uk_02_tilehung_clay_30s",
             "walls_house_uk_02_tilehung_concrete_70s", "walls_house_uk_02_weatherboard_white_70s"]


def cut_piece(t: np.ndarray, north: bool, row: int) -> np.ndarray:
    """A wall piece kept above a 45-degree slope rising from `row` m at its eave end (north end
    of a West piece, west end of a North piece) to row + 1 m at the other."""
    out = t.copy()
    ys, xs = np.mgrid[0:TH, 0:TW]
    tt = np.clip((xs - 64) / 64.0 if north else (64 - xs) / 64.0, 0, 1)
    # screen row of the slope's surface on the wall's line: 192 + 32 t - 64 h(t), h = row + t
    keep = ys <= 192 - 64 * row - 32 * tt
    out[~keep] = 0
    return out


def cut_sheet() -> tuple[list[np.ndarray], list]:
    tiles, donors = [], []
    for wall in CUT_WALLS:
        sheet = WK.sheet_file(wall + ".png")
        slots = json.load(open(WK.sheet_file(wall + ".slots.json"), encoding="utf-8"))
        west, north = F.sheet_tile(sheet, 0), F.sheet_tile(sheet, 1)
        for north_piece, src, donor in ((False, west, slots[0]), (True, north, slots[1])):
            for row in (1, 2):
                tiles.append(cut_piece(src, north_piece, row))
                donors.append(donor)
    return tiles, donors


# --- sheets -------------------------------------------------------------------------------------

def write(name: str, tiles: list[np.ndarray], donor: str) -> str:
    F.write_sheet(WK.sheet_file(name + ".png"), tiles)
    with open(WK.sheet_file(name + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump([donor if t[..., 3].any() else None for t in tiles], f)
    os.makedirs(PREVIEW, exist_ok=True)
    img = Image.new("RGBA", (8 * TW, -(-len(tiles) // 8) * TH), (70, 90, 70, 255))
    for k, t in enumerate(tiles):
        img.alpha_composite(Image.fromarray(t), ((k % 8) * TW, (k // 8) * TH))
    img.save(os.path.join(PREVIEW, f"kit_{name}.png"))
    return name


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    covs = coverings()
    written = []
    for cov in args or ["tile", "slate", "concrete_plain", "concrete_brown"]:
        written.append(write(f"roofs_dormer_uk_01_{cov}", gabled_tiles(cov, covs[cov]), "roofs_02_0"))
        cheeks = cheek_sheet(cov, covs[cov])
        donors = json.load(open(WK.sheet_file(GABLE_WALL + ".slots.json"), encoding="utf-8"))
        name = f"walls_house_uk_dormer_{cov}"
        F.write_sheet(WK.sheet_file(name + ".png"), cheeks)
        with open(WK.sheet_file(name + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(donors, f)
        written.append(name)
        written.append(write(f"roofs_dormer_uk_03_{cov}", small3_sheet(cov, covs[cov]), "roofs_02_0"))
        written.append(write(f"roofs_dormer_uk_02_{cov}",
                             small_tiles(cov, covs[cov], False) + small_tiles(cov, covs[cov], True), "roofs_02_0"))
    if not args:
        cuts, donors = cut_sheet()
        F.write_sheet(WK.sheet_file("walls_house_uk_dormer_cuts.png"), cuts)
        with open(WK.sheet_file("walls_house_uk_dormer_cuts.slots.json"), "w", encoding="utf-8") as f:
            json.dump(donors, f)
        written.append("walls_house_uk_dormer_cuts")
        written.append(write("roofs_dormer_uk_01_flat", flat_tiles(), "roofs_02_54"))
        written.append(write("roofs_rooflight_uk_01", rooflight_tiles(), "roofs_02_0"))
    print("wrote", written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
