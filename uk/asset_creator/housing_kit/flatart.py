"""Period details for the purpose-built flats (flatart package, 2026-11-17; the user said yes to
the flatstyles package's open questions): bay towers and a corner turret on the Victorian mansion
block, the 1930s moderne block's curved corner, corner windows and incised render bands, the
1950s block's tall stair window, gallery access on the Victorian model dwellings and the
inter-war council walk-up, and a Hampshire look for the 1960s-70s system-built flats.

    python flatart.py [--out DIR] [--build]   (KnoxMap's Python)

Look-only reference photos: asset_creator/reference/housing_periods/flats_periods (01-02 Southsea
mansion blocks, 04-06 model dwellings, 12 Battersea, 13 Hayling Island, 15 Lee-on-the-Solent,
16 Holly Bank, 25-30 the Hampshire system-built flats; catalogue.json there).

fixtures_flatart_uk_01 (8 x 6; drawn as balconies.py's pieces: planes in metres on the square
with a depth test, every pixel's depth into the DEPTH_ sheet; side 0 a West wall - the building's
east face, the piece on the square east of it - side 1 a North wall - the south face):

   0-23  mansion bay towers t (TOWERS: canted, square) at 12 t + 6 side + 3 top + k: a 1.9 m bay
         centred on a window's square, k 0 the square before it along the wall, 1 the window's,
         2 the one after; top 0 a storey of the shaft (a white band at its head), 1 the top
         storey under its own hipped slate roof. Red Flemish brick (the wall's), white stone
         quoins and cills, white one-over-one sashes (photos 01, 02). Laid on every storey.
  24-29  the mansion's corner turret, on the square diagonally out from the block's south-east
         corner (the corner both faces the camera sees meet at) and the wall squares west and
         north of it (24 + 3 piece + square, squares TURRET_SQUARES: corner, west, north; one
         drawing seen from each, as wide as it is): piece 0 a storey of an octagonal brick shaft
         1.9 m across, white quoins and a sash on its three outer faces; piece 1 on the roof's
         floor over the top storey: a glazed stage, a white cornice and an octagonal slate spire
         with a lead finial (02, Lennox Mansions).
  30-32  moderne corner windows (Crittall to the corner, 15 Lee-on-the-Solent): 30 the
         south-east corner (both faces, on the corner square); 31 the south face's west end (a
         North wall, its square at x 0); 32 the east face's north end (a West wall, at y 0).
         Each over the wall's own window, its glass carried to the corner.
  33-38  the moderne block's curved corner (33 + 3 piece + square, squares DRUM_SQUARES): piece 0
         a storey of a white rendered drum 2 m across with Crittall glass wrapping round it and
         the wall's incised bands; piece 1 on the roof's floor: its parapet, coping and felt (13,
         Hayling Island).
  39-46  the 1950s stair window at 39 + 4 side + piece (bottom, mid, top, single): one tall
         window of small square panes in a white frame up the wall over the communal entrance,
         from the first floor to under the eaves (16, Holly Bank); `single` the whole of it on a
         two-storey block's first floor.

fixtures_balconies_uk_04 (8 x 2): gallery access for flats2's deck mechanism (tbx._lay_flats_deck),
at 8 d + 4 side + piece, pieces as flats2's (mid, mid_top, stair, stair_top):
    vic_gallery   Victorian model dwellings: a stone slab on cast-iron brackets, black iron
                  railings, an open stone stair at the ends (refs 04-06: the trust blocks)
    iw_gallery    inter-war balcony access: a concrete slab, a brick parapet with a cream concrete
                  coping and a pale slab edge (12, Battersea)
Each carries its wall edge's collision, as flats2's decks.

Two wall kits (housing_kit.write_wall):
    walls_house_uk_02_render_white_incised   white render, incised horizontal bands under and
                                             over the windows (13, 15)
    walls_house_uk_02_brick_buff_spandrel_60s  yellow-buff brick, a sage-grey spandrel panel band
                                             under the cills and a pale slab edge at each floor
                                             (25-30: Thornhill, Havant, Gosport)

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the photos.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import housing_kit as HK  # noqa: E402
import roof_porch as RP  # noqa: E402
import parts as P  # noqa: E402
import flats2_parts as F2  # noqa: E402

WK, F, W = HK.WK, RP.F, RP.W
PX, WALL = RP.PX, RP.WALL
SHEET = "fixtures_flatart_uk_01"
DECK_SHEET = "fixtures_balconies_uk_04"
SIZE, DECK_SIZE = 48, 16
TOWERS = ("canted", "square")
# a corner piece wider than its square is drawn on it and on the wall squares beside it (each
# sprite the same drawing seen from its own square, so they meet pixel for pixel): offsets in
# squares from the corner's square (the one diagonally out from the block's south-east corner)
SQUARES = {"corner": (0, 0), "west": (-1, 0), "north": (0, -1)}
TURRET_SQUARES = DRUM_SQUARES = ("corner", "west", "north")
TOWER, TURRET, TURRET_CAP = 0, 24, 27              # a turret storey, its spire: 3 squares each
WRAP_SE, WRAP_S, WRAP_E = 30, 31, 32
DRUM, DRUM_TOP = 33, 36                            # a drum storey, its parapet: 3 squares each
STAIR = 39
STAIR_PIECES = ("bottom", "mid", "top", "single")
GALLERIES = ("vic_gallery", "iw_gallery")
GALLERY_PIECES = F2.DECK_PIECES

STONE = (214, 208, 194)            # white-painted stone dressings (01: ~173,167,159 in shade)
SASH = (232, 230, 222)             # painted softwood (housing_kit.WHITE)
SLATE = (74, 78, 88)
LEAD = (96, 100, 104)
RENDER = (230, 233, 233)           # the moderne wall's white (housing_kit render_white_bright, lit)
CRITTALL = HK.STEEL                # Crittall steel painted cream, as the block's own windows
IRON = (30, 28, 30)
GLASS = HK.PANE
SILL, HEAD = 1.06, 2.14            # the wide windows' opening (fixtures_windows_uk_03 10-13)


# ==== walls =======================================================================================

def incised(base, groups=((136, 171), (14, 44))):
    """`base` (a render) with incised horizontal bands: a group of grooves under the windows and
    one over them (rows down from the storey's top; 192 rows a storey): each groove a 2 px shadow
    over a 1 px lit lip, as a line cut into the render in the photos' raking light (13, 15); about
    0.55 m apart (the review: faint hairlines at 1x, irregular)."""
    def make(rng):
        tex = base(rng)
        for rows in groups:
            for r in rows:
                tex[r:r + 2] *= 0.76
                tex[r + 2] *= 1.07
        return np.clip(tex, 0, 255)
    return make


# Hampshire low-rise of the 1960s-70s (25 Thornhill: buff brick ~111,101,71 overcast, ~176,152,104
# lit; 27 Havant: sage-grey spandrel panels ~155,157,133; white slab edges and fascias ~194,201,204)
_BUFF_60S = ([(178, 154, 106), (168, 144, 100), (186, 162, 114), (150, 128, 90), (172, 150, 108)],
             [0.3, 0.25, 0.2, 0.12, 0.13], (152, 144, 126))
SPANDREL = (150, 156, 136)
SLAB_EDGE = (196, 198, 194)


def buff_spandrel(rng):
    """Buff brick, a spandrel band of sage-grey panels under the cills (0.15-0.85 m over the
    floor; a joint each metre, a slim white frame round it) and the floor slab's pale edge."""
    tex = HK.multi_brick(*_BUFF_60S, dark={3})(rng).astype(float)
    p0, p1 = 137, 182                                       # the panel's rows (192 a storey, row 0 its top)
    tex[p0:p1] = np.array(SPANDREL, float) * rng.uniform(0.97, 1.03) + rng.normal(0, 2.0, (p1 - p0, WK.FACE, 1))
    tex[p0:p1, 1::4] *= 0.97                                # a faint vertical grain (enamelled board)
    tex[p0 - 3:p0] = np.array((226, 226, 222), float)       # its white frame, top and foot
    tex[p1:p1 + 2] = np.array((206, 206, 202), float)
    tex[p0:p1, :2] = np.array((214, 214, 210), float)       # the joint each metre
    tex[p0:p0 + 2] *= 0.82                                   # the frame's shadow on the panel
    tex[186:] = np.array(SLAB_EDGE, float) + rng.normal(0, 2.0, (6, WK.FACE, 1))   # the slab's edge
    tex[186] *= 1.04
    tex[191] *= 0.84
    return np.clip(tex, 0, 255)


WALLS = {
    "render_white_incised": (incised(lambda rng: WK.render(rng, HK.RENDER_PAINTS.get("render_white_bright",
                                                                                     (228, 231, 232)))),
                             HK.PAINTED_CILL),
    "brick_buff_spandrel_60s": (buff_spandrel, {"cill": ((206, 206, 202), 3)}),
}
WALL_SHEETS = [f"walls_house_uk_02_{n}" for n in WALLS]


# ==== the mansion's bay towers ====================================================================

def _quoins(tex, margin):
    """White stone quoins up both edges of a face (`margin` px each side), long and short blocks
    alternating, over the brick; a white cill band and lintel band across the face (01, 02)."""
    h, w = tex.shape[:2]
    m = min(margin, w // 4)
    blk = round(0.30 * PX)
    for y0 in range(0, h, blk):
        long_ = (y0 // blk) % 2 == 0
        k = m + (3 if long_ else 0)
        for x0, x1 in ((0, min(k, w)), (max(0, w - k), w)):
            tex[y0:y0 + blk - 1, x0:x1, :3] = STONE
            tex[y0 + blk - 1:y0 + blk, x0:x1, :3] = np.array(STONE) * 0.78   # the joint
    return tex


SASH_SILL, SASH_HEAD = 1.14, 2.80   # the block's own sashes (fixtures_windows_uk_01_002: 1.14-2.83 m)


def _glass_lift(t, y0, y1):
    """The bay's glass to the block's own windows' (uk_01_002 ~78,100,110; review: the bays'
    ~74,88,88 read darker and greener, as boarded)."""
    sub = t[y0:y1]
    glass = (sub[..., 2] > sub[..., 0] + 4) & (sub[..., 0] < 140)
    sub[glass, :3] = np.clip(sub[glass, :3] * np.array((1.04, 1.12, 1.24)), 0, 255)


def tower_piece(kind, north, top):
    """A mansion bay tower's storey (`top`: the top one, under its roof), cut into the three
    squares it stands across: [(rgba, depth)] for k 0, 1, 2. Its windows' heads and cills with
    the block's sashes (the top storey's head lower, under the bay's roof below the eaves)."""
    mat = P._mat(WK.red_brick)
    canted = kind == "canted"
    orig, orig_light = P._window_face, P._light

    def dressed(mat_, width_m, z0, z1, sill, head, frame, panes, lead=False, margin=3, fascia=None, string=None):
        t = orig(mat_, width_m, z0, z1, sill, head, frame, panes, lead, margin, fascia, string)
        t = _quoins(t, margin)
        if fascia is None:
            t[:5, :, :3] = STONE                              # the white band at the storey's head
            t[5, :, :3] = np.array(STONE) * 0.7
        y1 = round((z1 - z0 - sill) * PX)
        t[y1:y1 + 4, :, :3] = STONE                           # the cill band right round the bay
        y0 = round((z1 - z0 - head) * PX)
        t[max(0, y0 - 5):y0, :, :3] = STONE                   # the lintel band
        _glass_lift(t, y0, y1)
        return t
    P._window_face = dressed
    # (review: a square bay's far side, facing away from the light, came out black) at least the
    # shade of a north face
    P._light = lambda north_, o, a: max(orig_light(north_, o, a), 0.62)
    try:
        got = P.bay(north, mat, SASH, (2, 2, None), roof=SLATE if top else None, margin=6,
                    fascia=(214, 208, 192), depth_m=0.62 if canted else 0.55, chamfer=0.42 if canted else 0.0,
                    a0=0.55, a1=2.45, sill=SASH_SILL, head=2.42 if top else SASH_HEAD, z1=2.66 if top else None,
                    span=3)
    finally:
        P._window_face, P._light = orig, orig_light
    return got


# ==== the corner pieces: world terms on the square diagonally out from the south-east corner ======

def _facet_tex(mat, width_m, z0, z1, window=None, quoins=0, bands=None, string=None):
    """A facet's texture (rows down from z1): `mat` rows as the wall's at the same height, a
    window (sill, head, frame, panes, kind) where given, quoins `quoins` px each side."""
    if window:
        sill, head, frame, panes = window
        t = P._window_face(mat, width_m, z0, z1, sill, head, frame, panes, margin=max(quoins, 2),
                           fascia=None, string=string)
    else:
        h, w = max(2, round((z1 - z0) * PX)), max(2, round(width_m * PX))
        t = np.zeros((h, w, 4))
        rows = np.arange(h) + round((P.STOREY_M - z1) * PX)
        t[..., :3] = mat[rows % mat.shape[0]][:, np.arange(w) % mat.shape[1]]
        t[..., 3] = 255
    if quoins:
        t = _quoins(t, quoins)
    return t


def _prism(sc, cx, cy, r, n, rot, z0, z1, tex_of, skip_back=True):
    """A regular n-gon prism (circumradius r, centre cx, cy in the square's world terms), its
    faces the camera sees: tex_of(i, width, normal angle) gives each face's texture."""
    for i in range(n):
        t0, t1 = rot + 2 * np.pi * i / n, rot + 2 * np.pi * (i + 1) / n
        tm = (t0 + t1) / 2
        if skip_back and np.cos(tm) + np.sin(tm) < -0.30:
            continue
        p0 = np.array((cx + r * np.cos(t0), cy + r * np.sin(t0)))
        p1 = np.array((cx + r * np.cos(t1), cy + r * np.sin(t1)))
        width = float(np.linalg.norm(p1 - p0))
        tex = tex_of(i, width, tm)
        sc.wquad((p0[0], p0[1], z1), (p1[0] - p0[0], p1[1] - p0[1], 0), (0, 0, -(z1 - z0)), tex,
                 light=RP.light_of((np.cos(tm), np.sin(tm), 0)))


def _disc(sc, cx, cy, r, z, rgb, r_in=0.0, n=64):
    """A flat disc (or a ring from r_in) at height z: one quad masked to the circle."""
    tex = np.zeros((n, n, 4))
    ys, xs = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    rr = np.hypot(xs, ys)
    tex[..., :3] = rgb
    tex[..., 3] = np.where((rr <= 1.0) & (rr >= r_in / r), 255, 0)
    sc.wquad((cx - r, cy - r, z), (2 * r, 0, 0), (0, 2 * r, 0), tex, light=W.TOP_LIGHT)


def _cone(sc, cx, cy, r, n, rot, z0, apex, rgb, rng):
    """An n-sided pyramid (a spire) from radius r at z0 to its apex: each face a triangle, a
    quad from the apex masked to s + t <= 1, slate courses across it."""
    for i in range(n):
        t0, t1 = rot + 2 * np.pi * i / n, rot + 2 * np.pi * (i + 1) / n
        tm = (t0 + t1) / 2
        if np.cos(tm) + np.sin(tm) < -0.30:
            continue
        a = np.array((cx, cy, apex))
        p0 = np.array((cx + r * np.cos(t0), cy + r * np.sin(t0), z0))
        p1 = np.array((cx + r * np.cos(t1), cy + r * np.sin(t1), z0))
        k = 48
        tex = np.zeros((k, k, 4))
        ss, tt = (np.mgrid[0:k, 0:k] + 0.5) / k
        tex[..., :3] = np.array(rgb) * (1 + rng.normal(0, 0.03, (k, k, 1)))
        course = ((ss + tt) * 14).astype(int)
        tex[(((ss + tt) * 14) % 1) < 0.18, :3] *= 0.78          # slate courses parallel to the eaves
        tex[(course % 2 == 0) & ((((tt - ss) * 9) % 1) < 0.08), :3] *= 0.85
        tex[..., 3] = np.where(tt + ss <= 1.0, 255, 0)
        nrm = np.cross(p1 - a, p0 - a)
        sc.wquad(a, p1 - a, p0 - a, tex, light=RP.light_of(nrm) * 0.95)


def _split(sc, names):
    """The scene drawn from each of `names`' squares (SQUARES): [(rgba, depth)]."""
    return [sc.render(0, True, True, shift=(-SQUARES[n][0], -SQUARES[n][1], 0.0)) for n in names]


def turret_piece(cap=False):
    """The mansion's octagonal corner turret, 1.9 m across: a storey of its shaft, or (`cap`) its
    glazed stage, cornice and spire on the roof's floor (02, Lennox Mansions: an octagonal corner
    tower rising a stage over the eaves under a steep spire). On TURRET_SQUARES."""
    rng = np.random.default_rng(83)
    mat = P._mat(WK.red_brick)
    sc = RP.Scene(False)
    cx = cy = 0.28
    r, n, rot = 0.95, 8, -np.pi / 8
    win = (SASH_SILL, SASH_HEAD, SASH, (1, 2, None))

    def outer(tm):
        return np.cos(tm) > 0.3 or np.sin(tm) > 0.3              # the faces east, south-east, south

    def shaft(i, width, tm):
        # (review: quoins on all eight angles read as stripes) quoins on the outer faces only
        t = _facet_tex(mat, width, 0, 3.0, win if outer(tm) else None, quoins=4 if outer(tm) else 0)
        t[:5, :, :3] = STONE                                    # the band at the storey's head
        y1 = round((3.0 - SASH_SILL) * PX)
        t[y1:y1 + 4, :, :3] = STONE
        _glass_lift(t, round((3.0 - SASH_HEAD) * PX), y1)
        return t
    if not cap:
        _prism(sc, cx, cy, r, n, rot, 0.0, 3.0, shaft)
        return _split(sc, TURRET_SQUARES)
    stage = 1.45

    def belvedere(i, width, tm):
        t = _facet_tex(mat, width, 0, stage, (0.30, 1.25, SASH, (1, 1, None)) if outer(tm) else None,
                       quoins=4 if outer(tm) else 0)
        t[:4, :, :3] = STONE
        _glass_lift(t, round((stage - 1.25) * PX), round((stage - 0.30) * PX))
        return t
    _prism(sc, cx, cy, r, n, rot, 0.0, stage, belvedere)
    _prism(sc, cx, cy, r + 0.07, n, rot, stage, stage + 0.16,
           lambda i, w, t: RP.flat(tuple(np.array(STONE) * 0.95), 4, 8))   # the cornice
    _disc(sc, cx, cy, r + 0.07, stage + 0.16, tuple(np.array(STONE) * 0.9))
    # the spire as high as the squares' sprites reach over its centre (the west and north ones
    # draw to about 3.7 m there; the corner's to 3.3)
    _cone(sc, cx, cy, r + 0.05, n, rot, stage + 0.16, 3.62, SLATE, rng)
    sc.box(cx - 0.025, cx + 0.025, cy - 0.025, cy + 0.025, 3.50, 3.76, LEAD, top=LEAD)   # the finial
    return _split(sc, TURRET_SQUARES)


def _crittall_tex(width_m, h_m, lights, frame=CRITTALL, transom=0.3, bars=2):
    """Crittall glazing (rows down from its head): a cream steel frame, `lights` lights across,
    a top vent row, horizontal glazing bars below it."""
    h, w = max(4, round(h_m * PX)), max(4, round(width_m * PX))
    t = np.zeros((h, w, 4))
    HK._pane(t, 0, 0, w, h)
    t[..., 3] = 255
    fr = np.array(frame, float)
    t[:2, :, :3] = fr
    t[-2:, :, :3] = fr
    ty = round(h * transom)
    t[ty - 1:ty + 1, :, :3] = fr
    for k in range(1, bars + 1):
        y = ty + round(k * (h - ty) / (bars + 1))
        t[y:y + 1, :, :3] = fr * 0.96
    for k in range(lights + 1):
        x = min(w - 1, round(k * (w - 1) / max(lights, 1)))
        t[:, max(0, x - 1):x + 1, :3] = fr
    return t


def drum_piece(parapet=False):
    """The moderne block's curved corner: a drum of 1 m radius about a point just inside the
    corner, standing 0.9 m out and meeting each face 1 m from it (13, Hayling Island; the review
    asked for 2-3 squares: a bigger one covers the entrance two squares from the corner, where
    Build puts it on most blocks). A storey of white render with the wall's incised
    bands and Crittall glass wrapping round it at the windows' heights, or (`parapet`) its parapet
    on the roof's floor: a 0.6 m upstand, its inner face in shade, a coping, the felt inside. On
    DRUM_SQUARES (one drawing seen from each)."""
    rng = np.random.default_rng(91)
    base = WALLS["render_white_incised"][0](rng)[:, :64].astype(float)
    sc = RP.Scene(False)
    cx = cy = -0.05
    r, n, rot = 1.0, 28, 0.0
    if parapet:
        top = 0.60
        _prism(sc, cx, cy, r, n, rot, 0.0, top, lambda i, w, t: _facet_tex(base, w, 0.0, top))
        inner = r - 0.15
        for i in range(n):                                      # the upstand's inner face, beyond the roof
            t0, t1 = rot + 2 * np.pi * i / n, rot + 2 * np.pi * (i + 1) / n
            tm = (t0 + t1) / 2
            if np.cos(tm) + np.sin(tm) > 0.3:
                continue
            p0 = (cx + inner * np.cos(t0), cy + inner * np.sin(t0))
            p1 = (cx + inner * np.cos(t1), cy + inner * np.sin(t1))
            sc.wquad((p0[0], p0[1], top), (p1[0] - p0[0], p1[1] - p0[1], 0), (0, 0, -top),
                     RP.flat((176, 178, 180)), light=0.8)
        _disc(sc, cx, cy, inner, 0.02, (78, 78, 80))                              # the felt inside it
        _disc(sc, cx, cy, r + 0.02, top, (238, 238, 234), r_in=inner)             # the coping
        return _split(sc, DRUM_SQUARES)

    def face(i, width, tm):
        t = _facet_tex(base, width, 0.0, 3.0)
        y0, y1 = round((3.0 - HEAD) * PX), round((3.0 - SILL) * PX)
        g = _crittall_tex(width, HEAD - SILL, 1, bars=2)
        t[y0:y1, :, :3] = g[:y1 - y0, :, :3]
        t[y1:y1 + 3, :, :3] = (242, 241, 236)                     # the painted cill, carried round
        return t
    _prism(sc, cx, cy, r, n, rot, 0.0, 3.0, face)
    return _split(sc, DRUM_SQUARES)


def wrap_piece(which):
    """Crittall glass carried to the corner (15, Lee-on-the-Solent): over the wall's own window on
    the square(s) by the corner. "se": on the corner square, both faces; "s": a North wall's square
    at the south face's west end; "e": a West wall's square at the east face's north end."""
    sc = RP.Scene(False)
    out = WALL + 0.012
    hgt = HEAD - SILL
    frame = np.array(CRITTALL, float)
    if which == "se":
        span = 0.98
        g = _crittall_tex(span, hgt, 3)
        sc.wquad((-span, out, HEAD), (span, 0, 0), (0, 0, -hgt), g, light=1.0)                   # south face
        sc.wquad((out, -span, HEAD), (0, span, 0), (0, 0, -hgt), g, light=W.EAST_LIGHT)          # east face
        sc.box(out - 0.02, out + 0.03, out - 0.02, out + 0.03, SILL, HEAD, tuple(frame), top=tuple(frame))
        for ax in ("s", "e"):                                    # the cills, carried round the corner
            if ax == "s":
                sc.box(-span, out + 0.05, out, out + 0.05, SILL - 0.05, SILL, (242, 241, 236))
            else:
                sc.box(out, out + 0.05, -span, out + 0.05, SILL - 0.05, SILL, (242, 241, 236))
        return sc.render(0, True, True)
    span = 0.98
    g = _crittall_tex(span, hgt, 3)
    if which == "s":           # the square's own north wall face (y = 0), glass from x 0 (the corner)
        sc.wquad((0.0, out, HEAD), (span, 0, 0), (0, 0, -hgt), g, light=1.0)
        sc.box(-0.03, 0.02, out - 0.02, out + 0.03, SILL, HEAD, tuple(frame), top=tuple(frame))
        sc.box(-0.03, span, out, out + 0.05, SILL - 0.05, SILL, (242, 241, 236))
    else:                      # the square's own west wall face (x = 0), glass from y 0
        sc.wquad((out, 0.0, HEAD), (0, span, 0), (0, 0, -hgt), g, light=W.EAST_LIGHT)
        sc.box(out - 0.02, out + 0.03, -0.03, 0.02, SILL, HEAD, tuple(frame), top=tuple(frame))
        sc.box(out, out + 0.05, -0.03, span, SILL - 0.05, SILL, (242, 241, 236))
    return sc.render(0, True, True)


# ==== the 1950s stair window ======================================================================

def stair_piece(side, piece):
    """A storey of the tall stair window over the communal entrance (16, Holly Bank): small square
    panes in a white frame, as wide as the square holds, carried through the floors; `bottom`
    begins over the entrance canopy, `top` ends 0.6 m under the eaves (review: it ran into the
    gutter); the pieces over the first reach a little under their floor line, over the wall's
    seam there (review: a brick line crossed the glass at the join)."""
    sc = RP.Scene(bool(side))
    out = WALL + 0.01
    a0, a1 = 0.08, 0.92                                        # (16: about 2 m wide in the photo; a square holds 0.84)
    z0 = 0.35 if piece in ("bottom", "single") else -0.10
    z1 = 2.40 if piece in ("top", "single") else 3.0
    h, w = round((z1 - z0) * PX), round((a1 - a0) * PX)
    t = np.zeros((h, w, 4))
    HK._pane(t, 0, 0, w, h)
    t[..., 3] = 255
    white = np.array((236, 236, 232), float)
    step = round(0.21 * PX)                                     # 0.21 m square panes, 4 across
    for x in range(0, w + 1, step):
        t[:, max(0, x - 1):min(w, x + 1), :3] = white
    off = round((3.0 - z1) * PX)                                # the bars at one pitch up the whole window
    for y in range(-off % step, h, step):
        t[y:y + 2, :, :3] = white
    t[:, :3, :3] = white                                        # its frame
    t[:, -3:, :3] = white
    if piece in ("top", "single"):
        t[:3, :, :3] = white
    if piece in ("bottom", "single"):
        t[-3:, :, :3] = white
    sc.quad((out, a0, z1), (0, a1 - a0, 0), (0, 0, -(z1 - z0)), t, light=1.0)
    for a in (a0 - 0.04, a1):                                   # its concrete surround, a little proud
        sc.box(WALL, out + 0.04, a, a + 0.04, z0, z1, (222, 220, 212))
    if piece in ("bottom", "single"):
        sc.box(WALL, out + 0.06, a0 - 0.04, a1 + 0.04, z0 - 0.06, z0, (222, 220, 212), top=(232, 230, 222))
    if piece in ("top", "single"):
        sc.box(WALL, out + 0.04, a0 - 0.04, a1 + 0.04, z1, z1 + 0.06, (222, 220, 212), top=(232, 230, 222))
    return sc.render(0, True, True)


# ==== galleries (flats2's deck pieces, period fronts) =============================================

YORK = (176, 170, 156)             # a York stone gallery slab
IWC_BRICK = (164, 108, 80)         # (review: 85-90% of the wall brick's value, its hue; 12's balustrades)
BRACKET = (40, 40, 45)             # cast iron, painted (review: pure black read as a hole)
RAIL = (35, 35, 38)
COPING = (204, 198, 180)           # 12: cream concrete copings and slab edges, lit


def _run(sc, o0, o1, z0, z1, face, top):
    """A run along the whole square (a slab, a coping): its outer face and top, no end faces (a box's
    end at each square read as a seam every metre)."""
    tex = face if isinstance(face, np.ndarray) else RP.flat(face)
    sc.quad((o1, 0.0, z1), (0, 1.0, 0), (0, 0, -(z1 - z0)), tex)
    sc.quad((o0, 0.0, z1), (o1 - o0, 0, 0), (0, 1.0, 0), RP.flat(top))


def gallery_piece(kind, side, piece):
    rng = np.random.default_rng(131 + 4 * side + GALLERY_PIECES.index(piece) + 16 * GALLERIES.index(kind))
    sc = RP.Scene(bool(side))
    out, top = 0.95, 1.0               # (beyond 0.97 the square's sprite cuts its near end off: a seam a square)
    vic = kind == "vic_gallery"
    slab = YORK if vic else COPING
    # the walkway's surface 0.10 m over the floor line, its edge from just under it (a slab hung
    # under the floor line runs off the foot of the square's sprite at its far end: a sawtooth
    # along the soffit, one tooth a square - review)
    sz = 0.10
    edge = F2._flat(slab, 10, 64, rng, 3.0)
    edge[0, :, :3] *= 1.10
    edge[-1, :, :3] *= 0.76
    _run(sc, WALL, out, -0.02, sz, edge, tuple(np.array(slab) * 0.74))
    if vic:
        for a in (0.25, 0.75):                                  # cast-iron brackets under the slab, by the wall
            for k in range(4):
                d = (k + 1) / 4 * 0.42
                sc.box(WALL, WALL + d, a - 0.02, a + 0.02, -0.30 + 0.07 * k, -0.24 + 0.07 * k, BRACKET)
    if piece.startswith("stair") and piece != "stair_top":
        steps = 10
        tread = YORK if vic else (178, 172, 160)
        for k in range(steps):
            a = 0.92 - k * 0.082
            z = (k + 1) * 3.0 / steps
            sc.box(0.22, out - 0.06, a - 0.082, a, max(0.0, z - 0.45), z, tuple(np.array(tread) * 0.92),
                   top=tuple(np.array(tread) * 1.06))
            sc.box(out - 0.09, out - 0.06, a - 0.082, a, z + 0.84, z + 0.88, RAIL)        # the handrail
            sc.box(out - 0.09, out - 0.06, a - 0.05, a - 0.03, z, z + 0.86, RAIL)          # its balusters
        sc.box(out - 0.09, out - 0.06, 0.08, 0.11, 1.0, 3.9, RAIL)
    if piece == "stair" or vic:
        # iron railings: balusters 0.15 m apart (review: 0.12 read as a solid band at 1x) under a
        # heavier flat top rail, a bottom rail
        step = 0.15 if vic else 0.33
        for a in np.arange(0.05, 1.0, step):
            sc.box(out - 0.04, out - 0.02, a - 0.008, a + 0.008, sz, sz + top, RAIL)
        for z, h_ in (((sz + top, 0.05), (sz + 0.09, 0.03)) if vic else ((sz + top, 0.035), (sz + 0.5, 0.035))):
            _run(sc, out - 0.05, out - 0.01, z - h_, z, RAIL, RAIL)
        if vic:
            for a in (0.0, 0.5):                                # standards a little heavier
                sc.box(out - 0.05, out - 0.01, a, a + 0.025, sz, sz + top + 0.02, RAIL)
    else:
        # a brick parapet 0.9 m high with a 0.1 m cream coping (12)
        hb = 0.80
        br = RP._brick_tex(1.0, hb, IWC_BRICK, seed=17 + side)
        sc.quad((out, 0.0, sz + hb), (0, 1.0, 0), (0, 0, -hb), br, light=1.0)
        _run(sc, out - 0.22, out + 0.02, sz + hb, sz + hb + 0.10, COPING, tuple(np.array(COPING) * 1.04))
    return sc.render(0, True, True)


# ==== the sheets ==================================================================================

def tiles() -> list:
    out = [None] * SIZE
    for t, kind in enumerate(TOWERS):
        for side in (0, 1):
            for top in (0, 1):
                for k, piece in enumerate(tower_piece(kind, bool(side), bool(top))):
                    out[TOWER + 12 * t + 6 * side + 3 * top + k] = piece
    for base, made in ((TURRET, turret_piece()), (TURRET_CAP, turret_piece(cap=True)),
                       (DRUM, drum_piece()), (DRUM_TOP, drum_piece(parapet=True))):
        for k, piece in enumerate(made):
            out[base + k] = piece
    out[WRAP_SE], out[WRAP_S], out[WRAP_E] = wrap_piece("se"), wrap_piece("s"), wrap_piece("e")
    for side in (0, 1):
        for p, piece in enumerate(STAIR_PIECES):
            out[STAIR + 4 * side + p] = stair_piece(side, piece)
    return out


def slots() -> list:
    """A roof over a piece (a tower's top storey, the turret's spire) takes the house bays' roof
    properties (bays_uk_01's); everything else is decoration, no properties."""
    roof = {"props": [["WestRoofB", ""], ["RoofGroup", "3"], ["BlockRain", ""]]}
    out = [None] * SIZE
    for t in range(len(TOWERS)):
        for side in (0, 1):
            for k in range(3):
                out[TOWER + 12 * t + 6 * side + 3 + k] = roof
    for k in range(len(TURRET_SQUARES)):
        out[TURRET_CAP + k] = roof
    return out


def deck_tiles() -> list:
    out = [None] * DECK_SIZE
    for d, kind in enumerate(GALLERIES):
        for side in (0, 1):
            for p, piece in enumerate(GALLERY_PIECES):
                out[8 * d + 4 * side + p] = gallery_piece(kind, side, piece)
    return out


def deck_slots() -> list:
    """Each piece its wall edge's collision, as flats2's decks (side 0 a West wall: collideW)."""
    return [{"props": [["collideW" if (i // 4) % 2 == 0 else "collideN", ""]]} for i in range(DECK_SIZE)]


def write_walls(out_dir: str | None) -> list:
    import shutil
    got = []
    for name, spec in WALLS.items():
        HK.WALLS[name] = spec
        sheet = HK.write_wall(name)
        got.append(sheet)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            for ext in (".png", ".slots.json"):
                shutil.copyfile(WK.sheet_file(sheet + ext), os.path.join(out_dir, sheet + ext))
        print("wrote", sheet)
    return got


def write(out_dir: str | None) -> dict:
    from sheet_paths import sheet_file
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)

    def path(fname):
        if out_dir is None:
            return sheet_file(fname)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, fname)
    made = {}
    for sheet, made_tiles, slot_props in ((SHEET, tiles(), slots()), (DECK_SHEET, deck_tiles(), deck_slots())):
        F.write_sheet(path(sheet + ".png"), [p[0] if p is not None else blank for p in made_tiles])
        F.write_sheet(path(f"DEPTH_{sheet}.png"), [blank if p is None else RP._depth_of(*p) for p in made_tiles])
        with open(path(sheet + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(slot_props, f)
        made[sheet] = made_tiles
        print("wrote", sheet, len(made_tiles), "slots")
    return made


def write_order() -> None:
    have = json.load(open(HK.ORDER, encoding="utf-8"))
    add = [s for s in WALL_SHEETS + [SHEET, DECK_SHEET] if s not in have]
    if add:
        json.dump(have + add, open(HK.ORDER, "w", encoding="utf-8"), indent=1)


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out is None and "--build" not in sys.argv:
        print("give --out DIR (a staging folder) or --build (Tile_creator's sheets and the pack order)")
        return 2
    write_walls(out)
    write(out)
    if out is None:
        write_order()
    return 0


if __name__ == "__main__":
    sys.exit(main())
