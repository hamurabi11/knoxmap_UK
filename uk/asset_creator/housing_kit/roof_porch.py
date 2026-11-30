"""Roof and porch details for KnoxMap UK houses (detail batch B, 2026-11-16).

    python roof_porch.py [--out DIR] [--build]   (KnoxMap's Python)

Five sheets, every sprite drawn from planes in metres on its square (walls.py's camera:
x = 63 + 64 (wx - wy), y = 192 + 32 (wx + wy) - 64 z; a storey 3 m) with a depth test and
every pixel's depth into the DEPTH_ sheet (walls.py's encoding), as gutters.py:

trims_barge_uk_01 - bargeboards and finials on the gable ends the camera sees (an east
    gable: the caps on a West wall; a south gable: on a North wall). Laid by Build
    (knoxbuild/tbx.py `_lay_barges`) on the cap's own square, on a roof layer over it.
    Variant v (BARGES) at 80 v:
      +0..17   over the 45-degree caps: vanilla walls_exterior_roofs_04's index
      +18..63  over the 30-degree caps: 18 + walls_exterior_roofs_30_02's index
      +64, 65  over CapGapE3 / CapGapS3 (a wide gable's flat top)
    Finials (FINIALS) at 320 + 24 f:
      +0..9    on a West wall: the apex of PeakPt5E, PeakOnePt5E, PeakTwoPt5E, Rise3 (the
               depth-three apex, at the square's north end), CapPeak30E1..6
      +10..19  the same on a North wall (PeakPt5S ... FallS3's west end, CapPeak30S1..6)
      +20, 21  the depth-three finial's top, a level up (W, N)
      +22, 23  the apex of a depth-two gable (Rise2's / FallS2's end at 2 m; W, N)
- doorways_uk_03 - porches (PORCHES) over a front door, symmetric about it: type t at
    6 t: West wall [the square before the door's along the wall, the door's, the one
    after], then the North wall's three. A one-square porch leaves the others empty.
- roofs_pent_uk_01 - the Edwardian pent roof: a tiled lean-to along the front at the
    first floor's foot, from a bay to the door (PENTS: clay tile, slate), covering c at
    12 c: West wall [mid, start, end, single, start_post, end_post], then North.
- walls_conservatory_uk_01 - conservatories (CONSERVATORIES) at 32 k: slots 0-15 in
    greenhouse_kit's layout (walls, door frames, dwarf walls, doors, corner posts), then
    a lean-to roof on the level above: 16-19 falling south (eaves row, middle row, top
    row of a two-deep roof, top row of a three-deep one), 20-23 falling east; 24-26 the
    triangle under a south-falling roof at its ends (a West wall, rows 1-3 from the
    eaves), 27-29 under an east-falling one (a North wall).
- walls_conservatory_uk_02 - (SR9, 2026-11-17) the lean-to falling north and west, for a
    conservatory on a north or west back, at 16 k: 0-3 falling north, 4-7 falling west (as
    16-23 above), 8-10 the triangle under a north-falling roof (a West wall), 11-13 under a
    west-falling one (a North wall); 14, 15 free. The same pieces mirrored about the
    square, the slopes facing away from the light at walls.py's north/west 0.70.

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the reference
photos (asset_creator/reference/housing_periods: Victorian fretwork bargeboards with turned
finials - victorian 06_polychrome; Edwardian porches and pent roofs - edwardian 01-03).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MAKERS = os.path.normpath(os.path.join(HERE, "..", "listed_building_maker", "makers"))
sys.path.insert(0, MAKERS)
import wall_kit as WK  # noqa: E402

W, F = WK.W, WK.F
PX = 64
WALL = 2 / 64                       # a house wall's outer face
EAST, TOP = W.EAST_LIGHT, W.TOP_LIGHT
YS, XS = np.mgrid[0:F.TILE_H, 0:F.TILE_W] + 0.5
ORDER = os.path.join(HERE, "sheets.order.json")
PREVIEW = os.path.join(HERE, "preview")

BARGE_SHEET, PORCH_SHEET, PENT_SHEET, CONS_SHEET = (
    "trims_barge_uk_01", "doorways_uk_03", "roofs_pent_uk_01", "walls_conservatory_uk_01")
CONS2_SHEET = "walls_conservatory_uk_02"   # (SR9) the lean-to falling N and W

WHITE = (234, 232, 224)              # painted softwood
CREAM = (226, 216, 188)
BLACK = (46, 42, 40)
STAINED = (74, 52, 38)
TILE = (128, 70, 54)                 # clay tile
SLATE = (74, 78, 88)
BRICK_RED = (150, 84, 66)


def proj(p):
    return np.array([63 + PX * (p[0] - p[1]), 192 + PX / 2 * (p[0] + p[1]) - PX * p[2]])


def flat(rgb, h=4, w=4, a=255):
    return np.dstack([np.full((h, w, 3), rgb, float), np.full((h, w), float(a))])


def light_of(n) -> float:
    """A face's light from its normal (turned to the camera): east EAST, south 1.0, up TOP."""
    n = np.asarray(n, float)
    n = n / (np.linalg.norm(n) or 1)
    if n @ np.array((1.0, 1.0, 1.0)) < 0:
        n = -n
    e, s, u = max(n[0], 0), max(n[1], 0), max(n[2], 0)
    tot = e + s + u or 1
    return (e * EAST + s * 1.0 + u * TOP) / tot


class Scene:
    """Faces in wall terms (out from the wall, along it, up; a West wall's out is +x, a North
    wall's +y), drawn with a depth test; glass (alpha < 255 texels on a `glass` face) blended
    over what is behind it, and soft shadows only on what is drawn already or on nothing."""

    def __init__(self, north: bool = False):
        self.north = north
        self.ops = []

    def w(self, out, along, z):
        return np.array((along, out, z) if self.north else (out, along, z), float)

    def quad(self, o, a, b, tex, light=None, kind="solid"):
        """origin o + s a + t b in wall terms (s along a: tex columns; t along b: rows)."""
        o, a, b = self.w(*o), self.w(*a), self.w(*b)
        if light is None:
            light = light_of(np.cross(a, b))
        self.ops.append((o, a, b, tex, light, kind))

    def wquad(self, o, a, b, tex, light=None, kind="solid"):
        """The same in world terms (wx, wy, z)."""
        o, a, b = (np.array(v, float) for v in (o, a, b))
        if light is None:
            light = light_of(np.cross(a, b))
        self.ops.append((o, a, b, tex, light, kind))

    def box(self, o0, o1, a0, a1, z0, z1, rgb, top=None):
        """The faces the camera sees: the outer face (o1), the end at a1, the top. `rgb` "brick":
        each face in brick at its own size."""
        if isinstance(rgb, str):
            self.quad((o1, a0, z1), (0, a1 - a0, 0), (0, 0, -(z1 - z0)), _brick_tex(a1 - a0, z1 - z0))
            self.quad((o0, a1, z1), (o1 - o0, 0, 0), (0, 0, -(z1 - z0)), _brick_tex(o1 - o0, z1 - z0, seed=5))
            self.quad((o0, a0, z1), (o1 - o0, 0, 0), (0, a1 - a0, 0), flat(top or (150, 84, 66)))
            return
        tex = rgb if isinstance(rgb, np.ndarray) else flat(rgb)
        self.quad((o1, a0, z1), (0, a1 - a0, 0), (0, 0, -(z1 - z0)), tex)
        self.quad((o0, a1, z1), (o1 - o0, 0, 0), (0, 0, -(z1 - z0)), tex if not isinstance(rgb, np.ndarray)
                  else flat(tuple(rgb[..., :3].reshape(-1, 3).mean(0))))
        self.quad((o0, a0, z1), (o1 - o0, 0, 0), (0, a1 - a0, 0), flat(top or (rgb if not isinstance(rgb, np.ndarray)
                                                                               else tuple(rgb[..., :3].reshape(-1, 3).mean(0)))))

    def render(self, k: int = 0, first: bool = True, last: bool = True, shift=(0.0, 0.0, 0.0), zmin=None):
        """The part of the scene on the k-th square along the wall (the first takes all before it,
        the last all after), shifted by `shift` (wall terms) first; `zmin`: only what is at
        that height or over it (a piece split between levels)."""
        out = np.zeros((F.TILE_H, F.TILE_W, 4), float)
        depth = np.full((F.TILE_H, F.TILE_W), np.inf)
        lo, hi = (-np.inf if first else 0.0), (np.inf if last else 1.0)
        sh = self.w(*shift) - self.w(0, k, 0)
        order = sorted(range(len(self.ops)), key=lambda i: {"solid": 0, "glass": 1, "soft": 2}[self.ops[i][5]])
        for i in order:
            o, a, b, tex, light, kind = self.ops[i]
            o = o + sh
            so, sa, sb = proj(o), proj(o + a) - proj(o), proj(o + b) - proj(o)
            det = sa[0] * sb[1] - sa[1] * sb[0]
            if abs(det) < 1e-9:
                continue
            m = np.linalg.inv(np.stack([sa, sb], 1))
            s, t = np.einsum("ij,jyx->iyx", m, np.stack([XS - so[0], YS - so[1]]))
            inside = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
            if not inside.any():
                continue
            h, wdt = tex.shape[:2]
            texel = tex[np.clip((t * h).astype(int), 0, h - 1), np.clip((s * wdt).astype(int), 0, wdt - 1)]
            p = o[:, None, None] + s * a[:, None, None] + t * b[:, None, None]
            along = p[0] if self.north else p[1]
            inside &= (along >= lo) & (along < hi)
            if zmin is not None:
                inside &= p[2] >= zmin
            d = W.DEPTH_V0 - W.DEPTH_ALONG * (p[0] + p[1]) - W.DEPTH_UP * p[2]
            rgb = np.clip(texel[..., :3] * light, 0, 255)
            al = texel[..., 3]
            if kind == "solid":
                m_ = inside & (al > 127) & (d < depth - 1e-6)
                out[m_, :3] = rgb[m_]
                out[m_, 3] = 255
                depth[m_] = d[m_]
            elif kind == "glass":
                m_ = inside & (al > 0) & (d < depth - 1e-6)
                fa = al / 255
                had = out[..., 3] / 255
                na = fa + had * (1 - fa)
                with np.errstate(invalid="ignore", divide="ignore"):
                    col = (rgb * fa[..., None] + out[..., :3] * (had * (1 - fa))[..., None]) / na[..., None]
                out[m_, :3] = col[m_]
                out[m_, 3] = na[m_] * 255
                depth[m_] = d[m_]
            else:                                   # soft: a shadow, darkening what is there or alone
                m_ = inside & (al > 0) & (d < depth + 40)
                fa = al / 255
                drawn = m_ & (out[..., 3] > 0)
                out[drawn, :3] *= (1 - fa[drawn, None])
                alone = m_ & (out[..., 3] == 0)
                out[alone, :3] = 0
                out[alone, 3] = al[alone]
        tile = np.clip(out, 0, 255).astype(np.uint8)
        dep = np.where(np.isfinite(depth), depth, np.nan)
        return tile, dep


# ==== bargeboards ===============================================================================

def _verges():
    """{slot: (face "W"/"N", [(s, z), ...] the verge's line on the square, apex or None)} from the
    vanilla caps' outlines (measured: a cap's top edge, 1 m up for each square along a 45-degree
    gable, half that at 30)."""
    v = {}
    pk = lambda top: [(0.0, top - 0.5), (0.5, top), (1.0, top - 0.5)]      # noqa: E731
    for i in (1, 2, 3):
        v[i - 1] = ("W", [(0.0, i), (1.0, i - 1)])                           # CapRiseE i
        v[8 + i - 1] = ("W", [(0.0, i - 1), (1.0, i)])                       # CapFallE i
        v[6 - i] = ("N", [(0.0, i), (1.0, i - 1)])                           # CapFallS i (5, 4, 3)
        v[14 - i] = ("N", [(0.0, i - 1), (1.0, i)])                          # CapRiseS i (13, 12, 11)
    v[14], v[15], v[16] = ("W", pk(1.5)), ("W", pk(0.5)), ("W", pk(2.5))     # PeakOnePt5E, PeakPt5E, PeakTwoPt5E
    v[6], v[7], v[17] = ("N", pk(1.5)), ("N", pk(0.5)), ("N", pk(2.5))
    for i in range(1, 7):
        v[18 + i - 1] = ("W", [(0.0, 0.5 * i), (1.0, 0.5 * (i - 1))])        # CapSlope30RiseE i (0-5)
        v[18 + 14 - i] = ("W", [(0.0, 0.5 * (i - 1)), (1.0, 0.5 * i)])       # CapSlope30FallE i (13-8)
        v[18 + 15 + i] = ("N", [(0.0, 0.5 * (i - 1)), (1.0, 0.5 * i)])       # CapSlope30RiseS i (16-21)
        v[18 + 30 - i] = ("N", [(0.0, 0.5 * i), (1.0, 0.5 * (i - 1))])       # CapSlope30FallS i (29-24)
        top = 0.5 * (i - 1) + 0.25
        v[18 + 31 + i] = ("W", [(0.0, top - 0.25), (0.5, top), (1.0, top - 0.25)])   # CapPeak30E i (32-37)
        v[18 + 39 + i] = ("N", [(0.0, top - 0.25), (0.5, top), (1.0, top - 0.25)])   # CapPeak30S i (40-45)
    v[64] = ("W", [(0.0, 3.0), (1.0, 3.0)])                                  # CapGapE3
    v[65] = ("N", [(0.0, 3.0), (1.0, 3.0)])
    return v


VERGES = _verges()
# the finials' apexes: (face, s, z); index order as the module doc
APEXES = ([("W", 0.5, 0.5), ("W", 0.5, 1.5), ("W", 0.5, 2.5), ("W", 0.0, 3.0)]
          + [("W", 0.5, 0.5 * (i - 1) + 0.25) for i in range(1, 7)]
          + [("N", 0.5, 0.5), ("N", 0.5, 1.5), ("N", 0.5, 2.5), ("N", 0.0, 3.0)]
          + [("N", 0.5, 0.5 * (i - 1) + 0.25) for i in range(1, 7)])

OB = WALL + 0.09                     # the board's face, out from the gable wall
BARGES = {
    # name: (colour, board depth (m, vertical), pattern, per-square repeats at 45 / 30 degrees)
    "fret_white": (WHITE, 0.34, "fret", (4, 3)),         # Victorian: pierced, pointed drops
    "scallop_white": (WHITE, 0.30, "scallop", (5, 4)),   # Edwardian: a scalloped edge
    "plain_white": (WHITE, 0.22, "plain", (1, 1)),       # a plain painted board
    "plain_black": (BLACK, 0.22, "plain", (1, 1)),       # stained / black (1970s-80s, mock-Tudor)
}
BARGE_NAMES = list(BARGES)
BARGE_BLOCK = 80
FINIALS = {"turned_white": WHITE}
FINIAL_BASE, FINIAL_BLOCK = 320, 24


def _pattern(kind, u, v):
    """Is the board there at (u: phase along a repeat, 0..1; v: down the board, 0..1)?"""
    if kind == "plain":
        return np.ones_like(u, bool)
    if kind == "scallop":
        edge = 0.55 + 0.45 * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, 1))
        return v <= edge
    # fret: a solid band, a round piercing in each repeat, pointed drops below
    edge = 0.48 + 0.52 * np.clip(1 - np.abs(2 * u - 1), 0, 1) ** 1.6
    hole = ((u - 0.5) * 3.2) ** 2 + ((v - 0.30) * 6.0) ** 2 < 0.30
    return (v <= edge) & ~hole


def _board_tex(rgb, kind, s0, s1, reps, h=24, w=48):
    """The board between s0 and s1 of the square (rows: down the board; columns: along s),
    its pattern in phase with the square's ends so squares join; a darker line along the top
    and the bottom edge."""
    s = s0 + (np.arange(w) + 0.5) / w * (s1 - s0)
    u = (s * reps) % 1.0
    v = (np.arange(h) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    keep = _pattern(kind, uu, vv)
    tex = np.zeros((h, w, 4))
    tex[..., :3] = rgb
    tex[..., 3] = np.where(keep, 255, 0)
    tex[0, :, :3] = np.array(rgb) * 0.80                    # the top's arris in the verge's shadow
    # the lower edge: its last solid row darker (the board's thickness seen from above)
    below = np.vstack([keep[1:], np.zeros((1, w), bool)])
    tex[keep & ~below, :3] = np.array(rgb) * 0.72
    if kind == "plain":
        tex[h // 2, :, :3] = np.array(rgb) * 0.9            # a moulded fillet
    return tex


def barge_piece(name: str, slot: int):
    rgb, bh, kind, (r45, r30) = BARGES[name]
    face, pts = VERGES[slot]
    sc = Scene(north=face == "N")
    reps = r30 if 18 <= slot < 64 else r45
    top_x = 0.05                                             # the board's top over the cap's edge
    for (sa, za), (sb, zb) in zip(pts, pts[1:]):
        tex = _board_tex(rgb, kind, sa, sb, reps)
        # the half that falls along s draws steep on screen and thin: a deeper board there (review)
        bh_ = bh * 1.4 if zb < za else bh
        # the verge: the roof's edge carried out over the board, dark (tile ends in shadow)
        sc.quad((OB + 0.012, sa, za + top_x + 0.03), (0, sb - sa, zb - za), (0, 0, -0.03), flat((58, 52, 50)))
        # the board, and its shadow on the gable under it
        sc.quad((OB, sa, za + top_x), (0, sb - sa, zb - za), (0, 0, -bh_), tex)
        shadow = flat((0, 0, 0), a=105)
        sc.quad((WALL + 0.004, sa + 0.03, za + top_x - bh_ * 0.7), (0, sb - sa, zb - za), (0, 0, -0.08), shadow,
                1.0, kind="soft")
    return sc


def finial_scene(rgb, face, s, z):
    """A turned finial at the apex: a pendant below it, a post, a ball and a spike above."""
    sc = Scene(north=face == "N")
    o0, o1 = OB + 0.005, OB + 0.075
    r = 0.035
    sc.box(o0, o1, s - r, s + r, z - 0.30, z + 0.24, rgb)                         # the post
    sc.box(o0 - 0.012, o1 + 0.012, s - r - 0.012, s + r + 0.012, z - 0.36, z - 0.30, rgb)   # the pendant's knob
    sc.box(o0 + 0.02, o1 - 0.02, s - 0.012, s + 0.012, z - 0.44, z - 0.36, rgb)           # its drop
    sc.box(o0 - 0.01, o1 + 0.01, s - r - 0.01, s + r + 0.01, z + 0.06, z + 0.10, rgb)     # a collar
    sc.box(o0 - 0.016, o1 + 0.016, s - r - 0.016, s + r + 0.016, z + 0.24, z + 0.33, rgb)  # the ball
    sc.box(o0 + 0.022, o1 - 0.022, s - 0.012, s + 0.012, z + 0.33, z + 0.50, rgb)          # the spike
    return sc


def barge_tiles() -> list:
    tiles = [None] * (FINIAL_BASE + FINIAL_BLOCK * len(FINIALS))
    for v, name in enumerate(BARGE_NAMES):
        for slot in VERGES:
            tiles[BARGE_BLOCK * v + slot] = barge_piece(name, slot).render()
    for f, (name, rgb) in enumerate(FINIALS.items()):
        base = FINIAL_BASE + FINIAL_BLOCK * f
        for k, (face, s, z) in enumerate(APEXES):
            sc = finial_scene(rgb, face, s, z)
            tiles[base + k] = sc.render()
            if z >= 3.0:                                     # its top, a level up
                tiles[base + 20 + (face == "N")] = sc.render(shift=(0, 0, -3.0), zmin=0.0)
        for k, face in ((22, "W"), (23, "N")):              # a depth-two gable's apex: the square's end
            tiles[base + k] = finial_scene(rgb, face, 0.0, 2.0).render()
    return tiles


# ==== porches ===================================================================================

D0, D1, DH = 0.10, 0.87, 2.36        # the door's opening (house_walls.DOOR)
DC = (D0 + D1) / 2                   # its middle: every porch is symmetric about it
QUARRY = (150, 66, 50)


def _tiles_tex(rgb, h=24, w=40, course=3, unit=5):
    rng = np.random.default_rng(h * 7 + w)
    tex = np.zeros((h, w, 4))
    tex[..., :3] = rgb
    tone = rng.normal(0, 0.04, (h // course + 1, w // unit + 2, 1)).repeat(course, 0).repeat(unit, 1)[:h, :w]
    tex[..., :3] *= 1 + tone
    tex[course - 1::course, :, :3] *= 0.7
    for r in range(h):
        off = (r // course) % 2 * (unit // 2)
        tex[r, (np.arange(w) + off) % unit == 0, :3] *= 0.85
    tex[..., 3] = 255
    return tex


def _brick_tex(w_m, h_m, rgb=BRICK_RED, seed=3):
    """Stretcher-bond brick at 64 px a metre: 0.075 m courses, 0.225 m bricks."""
    rng = np.random.default_rng(seed)
    h, w = max(2, round(h_m * PX)), max(2, round(w_m * PX))
    tex = np.zeros((h, w, 4))
    course, brick = 5, 14
    for r in range(0, h, course):
        off = (r // course) % 2 * (brick // 2)
        for c0 in range(-brick, w, brick):
            tone = np.array(rgb) * rng.uniform(0.86, 1.10)
            tex[r:r + course, max(0, c0 + off):max(0, c0 + off + brick), :3] = tone
    tex[course - 1::course, :, :3] = (168, 160, 150)
    for r in range(0, h, course):
        off = (r // course) % 2 * (brick // 2)
        tex[r:r + course, [c % w for c in range(off, w + off, brick) if 0 <= c % w < w], :3] = (168, 160, 150)
    tex[..., 3] = 255
    return tex


def _glazing_tex(w_m, h_m, frame, bars=2, transom=None, sash=None, frame_px=3, glass=(150, 176, 180), ga=150,
                 dwarf=None, door=False):
    """A glazed panel w x h metres (rows from its top): a frame `frame_px` wide, `bars` lights
    across, a transom at `transom` m from the top; the glass see-through (alpha `ga`); `dwarf`
    (m): solid brick to that height. `door`: a door's lock rail and kick panel."""
    h, w = max(4, round(h_m * PX)), max(4, round(w_m * PX))
    tex = np.zeros((h, w, 4))
    yy = np.arange(h)[:, None]
    sheen = np.clip(0.25 + 0.5 * np.exp(-(((np.arange(w)[None] + 0.6 * yy) % 40 - 14) / 6.0) ** 2), 0, 1)
    tex[..., :3] = np.array(glass) * (1 - sheen[..., None] * 0.25) + np.array((228, 236, 238)) * sheen[..., None] * 0.25
    tex[..., 3] = ga + 50 * sheen
    fr = np.array(frame, float)

    def bar_h(y0, y1):
        tex[max(0, y0):min(h, y1), :, :3] = fr
        tex[max(0, y0):min(h, y1), :, 3] = 255

    def bar_v(x0, x1):
        tex[:, max(0, x0):min(w, x1), :3] = fr
        tex[:, max(0, x0):min(w, x1), 3] = 255
    bar_h(0, frame_px)
    bar_h(h - frame_px, h)
    bar_v(0, frame_px)
    bar_v(w - frame_px, w)
    for k in range(1, bars):
        x = round(k * w / bars)
        bar_v(x - frame_px // 2 - 1, x + frame_px // 2 + 1)
    if transom is not None:
        y = round(transom * PX)
        bar_h(y - 1, y + 2)
    if door:
        y = h - round(1.0 * PX)
        bar_h(y - 2, y + 2)
        bar_h(h - round(0.35 * PX), h)
        tex[y - 8:y + 8, w - 8:w - 5, :3] = (180, 172, 140)
    if dwarf is not None:
        d0 = h - round(dwarf * PX)
        tex[d0:, :, :] = _brick_tex(w_m, dwarf)[: h - d0, :w]
        tex[d0 - 3:d0, :, :3] = (196, 190, 178)                   # the cill
        tex[d0 - 3:d0, :, 3] = 255
    tex[0, :, :3] = fr * 1.05
    return tex


class Porch:
    """A porch's planes in wall terms (out, along, z) round the door square's middle; rendered
    square by square along the wall (porch_sprites)."""

    def __init__(self, north):
        self.sc = Scene(north)

    def box(self, *a, **k):
        self.sc.box(*a, **k)

    def face_out(self, o, a0, a1, z0, z1, tex, kind="solid"):
        """A face parallel to the wall at `o`, from a0 to a1 along it."""
        self.sc.quad((o, a0, z1), (0, a1 - a0, 0), (0, 0, -(z1 - z0)), tex, kind=kind)

    def face_side(self, a, o0, o1, z0, z1, tex, kind="solid"):
        """A face across the wall at `a`, from o0 out to o1."""
        self.sc.quad((o0, a, z1), (o1 - o0, 0, 0), (0, 0, -(z1 - z0)), tex, kind=kind)

    def floor(self, o0, o1, a0, a1, z, tex):
        self.sc.quad((o0, a0, z), (o1 - o0, 0, 0), (0, a1 - a0, 0), tex, TOP)

    def gable_roof(self, o0, o1, a0, a1, z_eave, z_ridge, rgb, end_rgb, barge=None, end_tex=None):
        """A small pitched roof running out from the wall (ridge across the wall), its gable
        end at o1; `barge` (rgb) a bargeboard on the end."""
        mid = (a0 + a1) / 2
        t = _tiles_tex(rgb, 16, 32)
        self.sc.quad((o0, mid, z_ridge), (o1 - o0, 0, 0), (0, a0 - mid, z_eave - z_ridge), t)
        self.sc.quad((o0, mid, z_ridge), (o1 - o0, 0, 0), (0, a1 - mid, z_eave - z_ridge), t)
        n = 32
        tri = np.zeros((n, n, 4))
        for r in range(n):
            half = (r + 1) / n / 2
            c0, c1 = int((0.5 - half) * n), int(np.ceil((0.5 + half) * n))
            tri[r, c0:c1, :3] = end_rgb
            tri[r, c0:c1, 3] = 255
        if end_tex is not None:                          # a brick gable
            src = end_tex[np.linspace(0, end_tex.shape[0] - 1, n).astype(int)][:, np.linspace(0, end_tex.shape[1] - 1, n).astype(int)]
            tri[..., :3] = np.where(tri[..., 3:] > 0, src[..., :3], 0)
        self.sc.quad((o1 - 0.04, a0 + 0.06, z_ridge - 0.04), (0, a1 - a0 - 0.12, 0),
                     (0, 0, -(z_ridge - z_eave - 0.04)), tri)
        if barge is not None:
            bw = 0.10
            for s0, s1 in ((a0, mid), (mid, a1)):
                za, zb = (z_eave, z_ridge) if s0 == a0 else (z_ridge, z_eave)
                self.sc.quad((o1 + 0.005, s0, za + 0.02), (0, s1 - s0, zb - za), (0, 0, -bw), flat(barge))
            self.sc.box(o1, o1 + 0.05, mid - 0.025, mid + 0.025, z_ridge - 0.12, z_ridge + 0.16, barge)

    def lean_to(self, o0, o1, a0, a1, z_wall, z_eave, rgb, fascia, cheeks=True):
        t = _tiles_tex(rgb, 12, 36)
        self.sc.quad((o0, a0, z_wall), (0, a1 - a0, 0), (o1 - o0, 0, z_eave - z_wall), t)
        self.face_out(o1, a0, a1, z_eave - 0.10, z_eave, flat(fascia))
        if cheeks:
            n = 16
            tri = np.zeros((n, n, 4))
            tri[..., :3] = fascia
            rr, cc = np.mgrid[0:n, 0:n]
            tri[..., 3] = np.where((cc + 0.5) / n <= 1 - (rr + 0.5) / n, 255, 0)
            for a in (a0, a1):
                self.sc.quad((o0, a, z_wall), (o1 - o0, 0, z_eave - z_wall), (0, 0, -(z_wall - z_eave)), tri)

    def sprites(self):
        """[before, door, after]: the parts on the square before the door's along the wall, the
        door's own (it takes anything past the others), the one after; None where empty."""
        out = []
        for k, first, last in ((-1, True, False), (0, False, False), (1, False, True)):
            t, d = self.sc.render(k, first, last)
            out.append((t, d) if (t[..., 3] > 0).sum() > 6 else None)
        if out[1] is None:
            out[1] = (np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8), np.full((F.TILE_H, F.TILE_W), np.nan))
        return out


def porch_timber_gable(north):
    """Edwardian / Arts and Crafts: an open porch, white posts on brick plinths, curved brackets,
    a little clay-tiled gable with a white bargeboard and finial, a quarry-tiled floor; 1.5 m wide."""
    p = Porch(north)
    hw, dep = 0.74, 1.05
    a0, a1 = DC - hw, DC + hw
    q = flat(QUARRY)
    q[::2, :, :3] *= 0.85
    p.floor(WALL, dep, a0, a1, 0.08, _tiles_tex(QUARRY, 16, 24, 4, 4))
    p.box(WALL, dep, a0, a1, 0.0, 0.08, (120, 64, 50))                         # the step
    for a in (a0 + 0.02, a1 - 0.14):
        p.box(dep - 0.14, dep - 0.02, a, a + 0.12, 0.08, 0.62, "brick", top=(186, 180, 168))   # plinths
        p.box(dep - 0.12, dep - 0.04, a + 0.02, a + 0.10, 0.62, 2.34, WHITE)            # posts
        p.box(dep - 0.11, dep - 0.05, a + 0.03, a + 0.09, 1.0, 1.06, (210, 206, 196))   # a rail's stub
    p.box(WALL, dep, a0 - 0.02, a1 + 0.02, 2.34, 2.44, WHITE)                  # the plate
    for a in (a0 + 0.12, a1 - 0.18):                                           # curved brackets
        for k in range(5):
            p.box(dep - 0.12 - 0.05 * k, dep - 0.07 - 0.05 * k, a, a + 0.06, 2.34 - 0.03 * (4 - k) ** 1.4 - 0.05,
                  2.34, WHITE)
    p.gable_roof(WALL, dep + 0.12, a0 - 0.12, a1 + 0.12, 2.44, 3.12, TILE, CREAM, barge=WHITE)
    return p.sprites()


def porch_brick_gable(north):
    """Inter-war council house: a brick porch closed at its sides, a round-headed opening in its
    front, a tiled gable, a quarry floor; 1.7 m wide, 1.05 m deep."""
    p = Porch(north)
    hw, dep = 0.84, 1.05
    a0, a1 = DC - hw, DC + hw
    p.floor(WALL, dep, a0, a1, 0.05, _tiles_tex(QUARRY, 16, 24, 4, 4))
    side = _brick_tex(dep, 2.40)
    for a in (a0, a1 - 0.22):                                                  # side walls, a brick thick
        p.box(WALL, dep, a, a + 0.22, 0.0, 2.40, "brick", top=(176, 168, 156))
        p.face_side(a + 0.22, WALL, dep, 0.0, 2.40, side)
    # the front: brick round an arched opening the door's width
    fw, fh = round(2 * hw * PX), round(2.40 * PX)
    front = _brick_tex(2 * hw, 2.40)
    yy, xx = np.mgrid[0:fh, 0:fw]
    ow = 0.92 * PX / 2
    cx = fw / 2
    spring = fh - round(1.95 * PX)
    hole = ((np.abs(xx - cx) < ow) & (yy > spring)) | (((xx - cx) ** 2 + (yy - spring) ** 2) < ow ** 2)
    ring = (((xx - cx) ** 2 + (yy - spring) ** 2) < (ow + 7) ** 2) & ~hole & (yy <= spring + 2)
    front[ring, :3] = np.array((132, 70, 56)) * (1 + 0.08 * ((xx[ring] // 5) % 2))[:, None]      # a header-brick arch
    front[hole, 3] = 0
    p.face_out(dep, a0, a1, 0.0, 2.40, front)
    p.box(dep - 0.02, dep + 0.02, a0, a1, 2.40, 2.48, (196, 190, 178))         # a stone band under the eaves
    p.gable_roof(WALL, dep + 0.10, a0 - 0.10, a1 + 0.10, 2.48, 3.20, TILE, (150, 84, 66), barge=WHITE,
                 end_tex=_brick_tex(2 * hw, 0.72))
    return p.sprites()


def hood_curved(north):
    """1930s: a thin rendered hood over the door, its front curved in plan (a half ellipse),
    on two small brackets; it fits the door's own square."""
    p = Porch(north)
    hw, dep = 0.56, 0.55
    n = 14
    zb, zt = DH + 0.14, DH + 0.24
    pts = [(DC + hw * np.cos(np.pi * (1 - k / n)), WALL + dep * np.sin(np.pi * k / n)) for k in range(n + 1)]
    for (a_, o_), (b_, q_) in zip(pts, pts[1:]):                               # the curved edge, rendered white
        p.sc.quad((o_, a_, zt), (q_ - o_, b_ - a_, 0), (0, 0, -(zt - zb)), flat((238, 236, 230)))
        p.sc.quad((WALL, a_, zt), (o_ - WALL, 0, 0), (0, b_ - a_, 0), flat((120, 124, 130)), TOP)    # its lead top
        p.sc.quad((WALL, b_, zt), (q_ - WALL, 0, 0), (0, a_ - b_, 0), flat((120, 124, 130)), TOP)
    p.sc.quad((WALL + 0.002, D0 - 0.02, zb - 0.002), (0, D1 - D0 + 0.04, 0), (0, 0, -0.06), flat((0, 0, 0), a=60),
              1.0, kind="soft")
    for a in (D0 - 0.06, D1):                                                   # scroll brackets
        for k in range(4):
            p.box(WALL, WALL + 0.30 - 0.07 * k, a, a + 0.06, zb - 0.07 * (k + 1), zb - 0.07 * k, (214, 212, 204))
    return p.sprites()


def porch_flat_60s(north):
    """1960s: an enclosed porch, a brick dwarf wall under stained-timber glazing, a glazed door
    in its front, a flat felt roof behind a deep white fascia; 1.8 m wide, 1.0 m deep."""
    p = Porch(north)
    hw, dep, top = 0.90, 1.0, 2.45
    a0, a1 = DC - hw, DC + hw
    frame = STAINED
    p.floor(WALL, dep, a0, a1, 0.05, _tiles_tex((120, 116, 108), 16, 24, 8, 8))
    for a in (a0, a1):                                                         # the sides: dwarf wall, glass
        p.face_side(a, WALL, dep, 0.0, top, _glazing_tex(dep - WALL, top, frame, 1, transom=0.45, dwarf=0.75),
                    kind="glass")
    fw = 2 * hw
    front = _glazing_tex(fw, top, frame, 4, transom=0.45, dwarf=0.75)
    # its door in the middle: glazed to the ground (no dwarf wall there)
    dw = 0.80
    c0, c1 = round((hw - dw / 2) * PX), round((hw + dw / 2) * PX)
    door = _glazing_tex(dw, top, frame, 1, transom=0.45, door=True, frame_px=4)
    front[:, c0:c1] = door[:, :c1 - c0]
    p.face_out(dep, a0, a1, 0.0, top, front, kind="glass")
    p.box(WALL, dep + 0.06, a0 - 0.06, a1 + 0.06, top, top + 0.20, (236, 236, 232))   # the fascia and roof
    p.box(WALL, dep + 0.03, a0 - 0.03, a1 + 0.03, top + 0.20, top + 0.22, (60, 58, 56))
    return p.sprites()


def porch_upvc(north):
    """1980s-90s: a white uPVC porch added to an older house, glazed over a brick dwarf wall,
    a uPVC door in its front with a side light each side, a tiled lean-to roof against the
    house with a white fascia; 2.0 m wide, 1.15 m deep."""
    p = Porch(north)
    hw, dep, top = 0.98, 1.15, 2.30
    a0, a1 = DC - hw, DC + hw
    frame = (240, 240, 236)
    p.floor(WALL, dep, a0, a1, 0.05, _tiles_tex((176, 168, 150), 16, 24, 8, 8))
    for a in (a0, a1):
        p.face_side(a, WALL, dep, 0.0, top, _glazing_tex(dep - WALL, top, frame, 1, dwarf=0.70, frame_px=4),
                    kind="glass")
    fw = 2 * hw
    front = _glazing_tex(fw, top, frame, 2, dwarf=0.70, frame_px=4)
    dw = 0.86
    c0, c1 = round((hw - dw / 2) * PX), round((hw + dw / 2) * PX)
    door = _glazing_tex(dw, top, frame, 1, door=True, frame_px=6)
    door[-round(0.70 * PX):, :, :3] = (236, 236, 232)                           # a solid panel, the dwarf wall's height
    door[-round(0.70 * PX):, :, 3] = 255
    door[-round(0.70 * PX), :, :3] = (200, 200, 196)
    front[:, c0:c1] = door[:, :c1 - c0]
    p.face_out(dep, a0, a1, 0.0, top, front, kind="glass")
    p.lean_to(WALL, dep + 0.10, a0 - 0.08, a1 + 0.08, top + 0.62, top + 0.10, (110, 74, 62), (244, 244, 240))
    p.box(dep - 0.02, dep + 0.10, a0 - 0.08, a1 + 0.08, top, top + 0.10, (244, 244, 240))   # the fascia
    return p.sprites()


PORCHES = [("timber_gable", porch_timber_gable), ("brick_gable", porch_brick_gable),
           ("hood_curved", hood_curved), ("flat_60s", porch_flat_60s), ("upvc", porch_upvc)]


def porch_tiles() -> list:
    tiles = []
    for _name, make in PORCHES:
        for north in (False, True):
            tiles += make(north)
    return tiles


# ==== the Edwardian pent roof ===================================================================

PENT_WALL, PENT_EAVE, PENT_OUT = 3.00, 2.62, 0.66
PENTS = {"tile": TILE, "slate": SLATE}
PENT_PIECES = ["mid", "start", "end", "single", "start_post", "end_post"]


def pent_piece(north, rgb, piece):
    sc = Scene(north)
    t = _tiles_tex(rgb, 12, 36)
    a0, a1 = 0.0, 1.0
    cheek0 = piece in ("start", "single", "start_post")
    cheek1 = piece in ("end", "single", "end_post")
    sc.quad((WALL, a0, PENT_WALL), (0, a1 - a0, 0), (PENT_OUT - WALL, 0, PENT_EAVE - PENT_WALL), t)
    sc.quad((PENT_OUT, a0, PENT_EAVE + 0.01), (0, a1 - a0, 0), (0, 0, -0.14), flat(WHITE))     # the fascia
    sc.quad((PENT_OUT - 0.02, a0, PENT_EAVE - 0.13), (0, a1 - a0, 0), (-(PENT_OUT - WALL - 0.02), 0, 0),
            flat((150, 146, 138)), 0.7)                                                       # the soffit
    n = 16
    tri = np.zeros((n, n, 4))
    tri[..., :3] = WHITE
    rr, cc = np.mgrid[0:n, 0:n]
    tri[..., 3] = np.where((cc + 0.5) / n <= 1 - (rr + 0.5) / n, 255, 0)
    for a, on in ((a0 + 0.002, cheek0), (a1 - 0.002, cheek1)):
        if on:
            sc.quad((WALL, a, PENT_WALL), (PENT_OUT - WALL, 0, PENT_EAVE - PENT_WALL),
                    (0, 0, -(PENT_WALL - PENT_EAVE)), tri)
            sc.quad((WALL, a, PENT_EAVE - 0.0), (PENT_OUT - WALL, 0, 0), (0, 0, -0.13), flat(WHITE))
            # a carved bracket under the end
            for k in range(5):
                sc.box(WALL, WALL + 0.4 - 0.07 * k, a - 0.03 if a > 0.5 else a, (a if a > 0.5 else a + 0.03) + 0.0,
                       PENT_EAVE - 0.13 - 0.07 * (k + 1), PENT_EAVE - 0.13 - 0.07 * k, (214, 210, 200))
    for a, on in ((a0 - 0.04, piece == "start_post"), (a1 - 0.03, piece == "end_post")):   # past the jambs
        if on:                                               # a post at the porch's outer corner
            sc.box(PENT_OUT - 0.12, PENT_OUT - 0.04, a, a + 0.07, 0.0, PENT_EAVE - 0.13, WHITE)
            sc.box(PENT_OUT - 0.14, PENT_OUT - 0.02, a - 0.01, a + 0.08, 0.0, 0.12, (196, 190, 178))
    sc.quad((WALL + 0.003, a0, PENT_EAVE - 0.16), (0, a1 - a0, 0), (0, 0, -0.10), flat((0, 0, 0), a=55), 1.0, "soft")
    return sc.render()


def pent_tiles() -> list:
    tiles = []
    for rgb in PENTS.values():
        for north in (False, True):
            tiles += [pent_piece(north, rgb, piece) for piece in PENT_PIECES]
    return tiles


# ==== conservatories ============================================================================

CONSERVATORIES = {
    # name: frame colour, its shade, glass tint, roof (polycarbonate / glass), cresting
    "upvc": ((242, 242, 238), (200, 200, 196), (176, 196, 200), "poly", False),
    "victorian": ((236, 234, 226), (196, 194, 186), (160, 184, 186), "glass", True),
}
CONS_NAMES = list(CONSERVATORIES)
CONS_BLOCK = 32
CONS2_BLOCK = 16                   # (SR9) walls_conservatory_uk_02: a kind's N and W pieces
CONS_FALL = 0.22                   # the lean-to roof falls this much a square, from the house


def _cons_walls(name) -> list:
    """greenhouse_kit's 16 pieces in this conservatory's frame and glass."""
    import greenhouse_kit as GK
    frame, shade, tint, _roof, _crest = CONSERVATORIES[name]
    keep = {k: getattr(GK, k) for k in ("ALU", "ALU_SHADE", "ALU_LIT", "ALU_DARK", "GLASS_TINT", "GLASS_SHEEN",
                                        "ALGAE", "GLASS_A", "SHEEN_A", "BAR_U")}
    try:
        GK.ALU = np.array(frame, float)
        GK.ALU_SHADE = np.array(shade, float)
        GK.ALU_LIT = np.minimum(255, np.array(frame, float) * 1.04)
        GK.ALU_DARK = np.array(shade, float) * 0.8
        GK.GLASS_TINT = np.array(tint, float)
        GK.GLASS_SHEEN = np.array((226, 234, 236), float)
        GK.ALGAE = np.array(tint, float)               # a house's conservatory is kept clean
        GK.GLASS_A, GK.SHEEN_A = 90, 70
        GK.BAR_U = (0, 21, 42) if name == "victorian" else (0, 32)
        return GK.kit()
    finally:
        for k, v in keep.items():
            setattr(GK, k, v)


def _roof_tex(name, rows=48, cols=64):
    frame, shade, tint, kind, _crest = CONSERVATORIES[name]
    tex = np.zeros((rows, cols, 4))
    if kind == "poly":                                  # twin-wall polycarbonate: milky, fine ribs
        tex[..., :3] = (198, 204, 206)
        tex[..., 3] = 185
        tex[:, ::3, :3] *= 0.93
    else:
        tex[..., :3] = tint
        tex[..., 3] = 120
        sheen = np.exp(-((np.arange(cols)[None] + np.arange(rows)[:, None] * 0.7 - 30) / 9.0) ** 2)
        tex[..., :3] = tex[..., :3] * (1 - 0.3 * sheen[..., None]) + 230 * 0.3 * sheen[..., None]
        tex[..., 3] += 60 * sheen
    for c in (0, 21, 42) if name == "victorian" else (0, 32):   # glazing bars down the slope
        tex[:, c:c + 3, :3] = frame
        tex[:, c + 2, :3] = shade
        tex[:, c:c + 3, 3] = 255
    return tex


def light_away(n) -> float:
    """light_of for a face turned north or west too (walls.py's light: tops 1.12, south 1.0,
    east 0.80, north and west 0.70; street_objects._flat_light), its normal facing up."""
    n = np.asarray(n, float)
    n = n / (np.linalg.norm(n) or 1)
    if n[2] < 0:
        n = -n
    x, y, u = n
    tot = abs(x) + abs(y) + u or 1
    return (abs(x) * (EAST if x > 0 else 0.70) + abs(y) * (1.0 if y > 0 else 0.70) + u * TOP) / tot


def cons_roof(name, fall, k, top):
    """One square of the lean-to roof on the level above: falling `fall` ("S" or "E"; SR9: "N"
    or "W", the same mirrored about the square, its slope turned from the light), the k-th
    row from the eaves; `top`: the row against the house (a flashing; the Victorian's cresting)."""
    frame, shade, _tint, _kind, crest = CONSERVATORIES[name]
    if fall in "NW":                                   # (SR9) out runs back from the far edge
        sc = Scene(north=fall == "N")
        z_hi, z_lo = CONS_FALL * k, CONS_FALL * (k - 1)
        sc.quad((1.0, 0.0, z_hi), (0, 1.0, 0), (-1.0, 0, z_lo - z_hi), _roof_tex(name),
                0.95 * light_away(np.cross(sc.w(0, 1.0, 0), sc.w(-1.0, 0, z_lo - z_hi))),   # (review: shaded)
                kind="glass")
        for a in (0.0, 0.5):                           # rafters down the slope
            sc.quad((1.0, a, z_hi + 0.015), (-1.0, 0, z_lo - z_hi), (0, 0.045, 0), flat(frame), TOP)
        if k == 1:                                     # the eaves: the gutter along the far edge
            sc.box(-0.06, 0.08, 0.0, 1.0, -0.10, 0.02, frame)
            sc.box(-0.05, 0.07, 0.0, 1.0, -0.02, 0.01, (90, 92, 92))
        if top:
            sc.box(0.90, 1.0, 0.0, 1.0, z_hi - 0.02, z_hi + 0.06, (120, 118, 112) if not crest else frame)
            if crest:
                for j in range(6):
                    a = (j + 0.5) / 6
                    sc.box(0.94, 0.97, a - 0.012, a + 0.012, z_hi + 0.06, z_hi + 0.20, (60, 60, 62))
                    sc.box(0.935, 0.975, a - 0.025, a + 0.025, z_hi + 0.10, z_hi + 0.13, (60, 60, 62))
        return sc.render()
    sc = Scene(north=fall == "S")                      # wall terms: out = the fall's way, along the house
    z_hi, z_lo = CONS_FALL * k, CONS_FALL * (k - 1)
    sc.quad((0.0, 0.0, z_hi), (0, 1.0, 0), (1.0, 0, z_lo - z_hi), _roof_tex(name), kind="glass")
    for a in (0.0, 0.5):                               # rafters down the slope
        sc.quad((0.0, a, z_hi + 0.015), (1.0, 0, z_lo - z_hi), (0, 0.045, 0), flat(frame), TOP)
    if k == 1:                                         # the eaves: a white gutter along the front
        sc.box(0.92, 1.06, 0.0, 1.0, -0.10, 0.02, frame)
        sc.box(0.93, 1.05, 0.0, 1.0, -0.02, 0.01, (90, 92, 92))
    if top:
        sc.box(0.0, 0.10, 0.0, 1.0, z_hi - 0.02, z_hi + 0.06, (120, 118, 112) if not crest else frame)   # flashing
        if crest:                                      # Victorian cresting: a row of small spikes
            for j in range(6):
                a = (j + 0.5) / 6
                sc.box(0.03, 0.06, a - 0.012, a + 0.012, z_hi + 0.06, z_hi + 0.20, (60, 60, 62))
                sc.box(0.025, 0.065, a - 0.025, a + 0.025, z_hi + 0.10, z_hi + 0.13, (60, 60, 62))
    return sc.render()


def cons_cheek(name, fall, k):
    """The triangle of glazing under the lean-to at its end, a level up: for a roof falling
    south a West-wall piece (the east end), for one falling east a North-wall piece; (SR9) for
    one falling north a West-wall piece, west a North-wall piece, the triangle mirrored."""
    frame, shade, tint, _kind, _crest = CONSERVATORIES[name]
    sc = Scene(north=fall in "EW")                     # wall terms: along = the fall's way
    z_hi, z_lo = CONS_FALL * k, CONS_FALL * (k - 1)
    n = 32
    tex = np.zeros((n, n, 4))
    tex[..., :3] = tint
    tex[..., 3] = 130
    rr, cc = np.mgrid[0:n, 0:n]
    zt = z_hi + (z_lo - z_hi) * (cc + 0.5) / n          # the roof's height over this column
    zz = z_hi - (rr + 0.5) / n * z_hi                   # rows from z_hi down to 0
    tex[..., 3] = np.where(zz <= zt, tex[..., 3], 0)
    tex[(zz <= zt) & (zz >= zt - 0.03), :3] = frame
    tex[(zz <= zt) & (zz >= zt - 0.03), 3] = 255
    tex[(rr >= n - 2), :3] = frame
    tex[(rr >= n - 2), 3] = 255
    if fall in "NW":                                   # (SR9) high at the square's far end
        tex = tex[:, ::-1].copy()
    sc.quad((WALL, 0.0, z_hi), (0, 1.0, 0), (0, 0, -z_hi), tex, kind="glass")
    return sc.render()


def _wall_depth(tile):
    """A wall piece's depth, by its West (left half) or North face: the wall's plane at WALL."""
    xs, ys = XS, YS
    sw = (63 + PX * WALL - xs) / PX
    zw = (192 + PX / 2 * (WALL + sw) - ys) / PX
    sn = (xs - 63 + PX * WALL) / PX
    zn = (192 + PX / 2 * (sn + WALL) - ys) / PX
    west = xs < 64
    d = np.where(west, W.DEPTH_V0 - W.DEPTH_ALONG * (WALL + sw) - W.DEPTH_UP * zw,
                 W.DEPTH_V0 - W.DEPTH_ALONG * (sn + WALL) - W.DEPTH_UP * zn)
    return np.where(tile[..., 3] > 0, d, np.nan)


def cons_tiles() -> list:
    tiles = []
    for name in CONS_NAMES:
        block = [None] * CONS_BLOCK
        walls = _cons_walls(name)
        for i, t in enumerate(walls):
            block[i] = (t, None if i in (12, 13) else _wall_depth(t))
        for f, fall in enumerate("SE"):
            for j, (k, top) in enumerate(((1, False), (2, False), (2, True), (3, True))):
                block[16 + 4 * f + j] = cons_roof(name, fall, k, top)
            for k in (1, 2, 3):
                block[24 + 3 * f + k - 1] = cons_cheek(name, fall, k)
        tiles += block
    return tiles


def cons2_tiles() -> list:
    """(SR9) walls_conservatory_uk_02: each kind's lean-to falling N and W and its triangles."""
    tiles = []
    for name in CONS_NAMES:
        block = [None] * CONS2_BLOCK
        for f, fall in enumerate("NW"):
            for j, (k, top) in enumerate(((1, False), (2, False), (2, True), (3, True))):
                block[4 * f + j] = cons_roof(name, fall, k, top)
            for k in (1, 2, 3):
                block[8 + 3 * f + k - 1] = cons_cheek(name, fall, k)
        tiles += block
    return tiles


def cons_slots() -> list:
    import greenhouse_kit as GK
    one = [GK.slot_entry(n, like) for n, like in GK.SLOTS] + [None] * (CONS_BLOCK - len(GK.SLOTS))
    # the roof pieces: seen only, but a roof to the game where the player stands under them
    return one * len(CONS_NAMES)


# ==== writing ===================================================================================

def _depth_of(t, d):
    if d is None:                                          # a floor piece: the floor's depth
        d = np.full((F.TILE_H, F.TILE_W), np.nan)
    return W.depth_tile(t, d)


def write(out_dir: str | None) -> dict:
    """Every sheet: to `out_dir` (a staging folder), or with None into Tile_creator's
    build/sheets and the pack order."""
    from sheet_paths import sheet_file
    made = {}
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    for name, pairs, slots in ((BARGE_SHEET, barge_tiles(), None), (PORCH_SHEET, porch_tiles(), None),
                               (PENT_SHEET, pent_tiles(), None), (CONS_SHEET, cons_tiles(), cons_slots()),
                               (CONS2_SHEET, cons2_tiles(), [None] * CONS2_BLOCK * len(CONS_NAMES))):
        tiles = [p[0] if p is not None else None for p in pairs]
        depths = []
        for p in pairs:
            if p is None:
                depths.append(None)
            else:
                depths.append(_depth_of(*p))

        def path(fname):
            if out_dir is None:
                return sheet_file(fname)
            os.makedirs(out_dir, exist_ok=True)
            return os.path.join(out_dir, fname)
        F.write_sheet(path(name + ".png"), [t if t is not None else blank for t in tiles])
        if any(d is not None for d in depths):
            F.write_sheet(path(f"DEPTH_{name}.png"), [d if d is not None else blank for d in depths])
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
