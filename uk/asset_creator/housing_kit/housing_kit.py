"""Housing style tile sets by sub-type (to-do K09.22; Mapping LOG 2026-10-19).

    python housing_kit.py [part ...] [--preview]   (KnoxMap's Python)

The sub-types (Mapping/Building_types/src/area/subtypes.py) each want a look of
their own. This draws the pieces with the listed building maker's machinery
(wall_kit's painting onto vanilla's wall shapes, roof_kit's coverings over
vanilla's roof pieces, window_kit's window states and projection) and writes
sheets of its own, so the two makers do not tread on each other:

- walls_house_uk_02_<material>   a wall kit (walls, window-shaped pieces, caps)
- roofs_uk_02_<covering>, roofs_30_uk_02_<covering>   a roof covering
- fixtures_windows_uk_02, _03     the sub-types' windows (closed, open, smashed, glass gone), 7 a sheet

Their order in the pack is housing_kit/sheets.order.json (Tile_creator's pack.py
appends it to KIT_SHEETS): a sheet's place fixes its tile ids, so new sheets go
at the end. Every part is reviewed by an agent against the game's look before
it is used (user, 2026-10-19).

The first set (K09.22, by count): the 1960s-70s estate house (e70_house) -
buff multi-brown stretcher-bond brick, brown concrete interlocking tiles at a
shallow pitch, dark-stained timber picture windows with top vents. Then the
commonest sub-type of each main type (LOG 2026-10-19 #8), and (K09.26,
2026-10-19) council housing (inter-war, post-war, 1960s-70s, 1980s housing
association), bungalows, 1980s starter terraces, flats, and mock-Tudor
gables (K09.23): the styles are palettes/english.json's uk_council_*,
uk_social_80s, uk_terrace_80s*, uk_bungalow_*, uk_flats_*, uk_*_tudor.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
MAKERS = os.path.normpath(os.path.join(HERE, "..", "listed_building_maker", "makers"))
sys.path.insert(0, MAKERS)
import wall_kit as WK  # noqa: E402
import roof_kit as RK  # noqa: E402
import window_kit as WIN  # noqa: E402

F, W = WK.F, WK.W
ORDER = os.path.join(HERE, "sheets.order.json")
PREVIEW = os.path.join(HERE, "preview")


# --- walls -------------------------------------------------------------------------------------

def buff_stretcher(rng):
    """1960s-70s facing brick: sand-faced buff and brown multis in stretcher
    bond, flush-pointed. Each brick one of a few fired tones (light buff,
    sand, toffee, a darker brown) in a narrow band, a fine sanded speckle.
    Review (2026-10-19): a wide spread and mortar lighter than the bricks read
    as stripes beside vanilla; the mortar is now just darker than the bricks,
    and no two dark bricks sit side by side."""
    tones = np.array([(186, 152, 112), (170, 138, 98), (158, 124, 88), (194, 162, 122), (140, 106, 76)], float)
    share = np.array([0.30, 0.28, 0.22, 0.12, 0.08])
    dark = {2, 4}
    last = [-1]

    def brick(w, h):
        k = rng.choice(len(tones), p=share)
        while k in dark and last[0] in dark:
            k = rng.choice(len(tones), p=share)
        last[0] = k
        face = np.full((h, w, 3), tones[k] * rng.uniform(0.97, 1.03)) + rng.normal(0, 3, (h, w, 1))
        speck = rng.random((h, w)) < 0.05
        face[speck] *= rng.uniform(0.86, 0.92)               # the sanded face's darker grains
        return face
    tex = WK.bond_texture(brick, (160, 150, 134), rng, "stretcher") * 0.96
    tex[:2] *= 0.8                                           # the wall's top edge, outlined as vanilla's
    return tex


KISS = (92, 58, 62)             # a Fletton's kiss mark (review round 2: darker)


def multi_brick(tones, share, mortar, kind="stretcher", sigma=3, dark=(), header=None, kiss=0.0):
    """A facing brick of a few fired tones in a narrow band, a fine speckle,
    the mortar just darker than the bricks, no two dark bricks side by side
    (the 1970s brick's review, 2026-10-19: wide tones and light mortar read
    as stripes beside vanilla). `kiss`: the share of bricks with a Fletton's
    "kiss mark", a darker slanting band where the next brick touched it in
    the kiln."""
    tones = np.array(tones, float)

    def make(rng):
        last = [-1]

        def brick(w, h):
            k = rng.choice(len(tones), p=share)
            while k in dark and last[0] in dark:
                k = rng.choice(len(tones), p=share)
            last[0] = k
            face = np.full((h, w, 3), tones[k] * rng.uniform(0.97, 1.03)) + rng.normal(0, sigma, (h, w, 1))
            speck = rng.random((h, w)) < 0.05
            face[speck] *= rng.uniform(0.86, 0.92)
            if kiss and rng.random() < kiss:
                # review (2026-10-19): a dark purple-brown band, not a pale smear
                ys, xs = np.mgrid[0:h, 0:w]
                c = rng.uniform(0.2 * w, 0.8 * w)
                band = np.exp(-((xs - c - 1.2 * (ys - h / 2)) / 1.3) ** 2)[..., None] * 0.85
                face = face * (1 - band) + np.array(KISS, float) * band
            return face
        head = (lambda w, h: brick(w, h) * 0.94) if header == "same" else None
        tex = WK.bond_texture(brick, mortar, rng, kind, head)
        tex[:2] *= 0.8                                       # the wall's top edge, outlined as vanilla's
        return tex
    return make


def pebbledash(rng, paint=(214, 204, 178), glint=(1.10, 1.16), cap=255, shade=(0.76, 0.82)):
    """1930s pebbledash, painted cream: stones thrown into the render in
    2 px clumps, lit on top, a 2 px shadow under each; a broad mottle.
    Review (2026-10-19): single-pixel stones 3-8% off the paint averaged
    away at 1x (it read as flat paint), and a dark top edge and dirt line
    on every storey read as panels."""
    tex = np.full((192, WK.FACE, 3), paint, float) + rng.normal(0, 5, (192, WK.FACE, 1))
    stones = ndimage.binary_dilation(rng.random((192, WK.FACE)) < 0.12, np.array([[0, 1], [1, 1]], bool))
    lit = stones & (rng.random((192, WK.FACE)) < 0.6)
    tex[lit] *= rng.uniform(*glint)
    under = (np.roll(stones, 1, 0) | np.roll(stones, 2, 0)) & ~stones
    tex[under] *= rng.uniform(*shade)
    mottle = ndimage.gaussian_filter(rng.normal(0, 1, (192, WK.FACE)), 3, mode="wrap")
    tex *= (1 + 0.02 * mottle / max(mottle.std(), 1e-6))[..., None]   # round 2: smaller and fainter (blotches at ±4%)
    return np.minimum(tex, cap)


def boards_70s(rng, rgb=(140, 85, 48), board=10):
    """Stained horizontal shiplap (1960s-70s upper floors). Review history:
    the listed maker's 12 px boards at a darker stain read as a glazed curtain
    wall (2026-10-19), so 5 px boards; style review (2026-11-16): 5 px boards
    averaged to a dark band at 1x, read as shadow, not timber. Now 10 px
    boards (150 mm shiplap), each its own stain, a lit top edge, the grain
    along it, a two-row lap shadow under it, butt joints staggered board to
    board. Texture review (2026-11-16): a stain of mean (85, 60, 45) sat on the
    brown brick value (a dark band); now a warm cedar / Sadolin orange-brown,
    the lit edge brighter. A timber string course
    at the floor line."""
    FACE = WK.FACE
    tex = np.zeros((192, FACE, 3))
    prof = np.ones(board)
    prof[0], prof[1] = 1.38, 1.18                                # the board's rounded, lit top edge
    prof[-3], prof[-2], prof[-1] = 0.92, 0.62, 0.42              # the lap's shadow
    for k, y in enumerate(range(0, 192, board)):
        n = min(board, 192 - y)
        tone = np.array(rgb, float) * rng.uniform(0.9, 1.1) * np.array([1, 1, rng.uniform(0.96, 1.04)])
        grain = ndimage.gaussian_filter(rng.normal(0, 1, (n, FACE)), (0.5, 5), mode="wrap")
        grain /= max(grain.std(), 1e-6)
        face = tone * (1 + 0.05 * grain)[..., None] * prof[:n, None, None]
        face += rng.normal(0, 1.5, (n, FACE, 1))
        if k % 3 == 1:                                          # a butt joint now and then (more read as brick)
            face[1:-2, int(rng.integers(0, FACE))] *= 0.78
        tex[y:y + n] = face
    tex[-3:] = (66, 48, 37)                                      # the string course at the floor
    tex[-3] *= 1.25
    return tex


def panel_70s(rng, rgb=(204, 202, 194)):
    """A plain white panel (painted board or render), warm off-white, a little
    darker under the eaves, a cover strip at each joint, a white string course
    at the floor line (review: a flat 217 sheet glared beside vanilla)."""
    tex = np.full((192, WK.FACE, 3), rgb, float) + rng.normal(0, 3, (192, WK.FACE, 1))
    tex *= (1 - 0.04 * np.exp(-np.arange(192) / 24))[:, None, None]
    tex[:, :1] *= 0.88                                       # the cover strip over each joint
    tex *= (1 - 0.035 * np.arange(WK.FACE) / WK.FACE)[None, :, None]   # each panel a little shaded across (round 3)
    # the eaves' shadow (drains package, 2026-11-17): the wall's thin top takes row 0 (wall_kit.paint),
    # lit; a 2 px 0.85 band under it read as a pale cap line along the eave over a darker one
    tex[:6] *= np.array([0.58, 0.64, 0.72, 0.82, 0.9, 0.96])[:, None, None]
    tex[-2:] = (230, 228, 220)
    return tex


def mock_tudor(rng, black=(50, 40, 34), render=(225, 221, 208)):
    """Inter-war and Edwardian mock-Tudor: black-stained boards planted on
    white render - studs a third of a metre apart, a rail at mid storey and a
    plate at the top and foot (Tudorbethan, 1900-1939; not the listed
    maker's oak frame: thinner, blacker, the render whiter and finer)."""
    # Review (2026-10-19): 4 px studs 21 px apart read as a barcode at 1x;
    # now 8 px boards half a metre apart, a heavy sole rail at the gable's
    # foot, the infill a fine roughcast, the boards a dark brown with grain.
    tex = pebbledash(rng, render, (1.04, 1.07), 236)
    bk = np.array(black, float)

    def board(ys, xs, along_x):
        n = (xs.stop - xs.start) if along_x else (ys.stop - ys.start)
        grain = rng.normal(0, 3, (1, n, 1)) if along_x else rng.normal(0, 3, (n, 1, 1))
        tex[ys, xs] = bk * rng.uniform(0.94, 1.06) + grain
    for x in (0, 32):                                   # studs, 8 px
        board(slice(0, 192), slice(x, x + 8), False)
        tex[:, x] *= 1.12                               # the board's lit edge
        tex[:, (x + 8) % WK.FACE] *= 0.86               # the render's shade beside it
    for y, h in ((92, 6), (182, 10)):                   # mid rail, sole rail
        board(slice(y, y + h), slice(0, WK.FACE), True)
        tex[y] *= 1.12
        if y + h < 192:
            tex[y + h] *= 0.84
    return tex


def shiplap(rng, rgb=(230, 226, 214), board=16):
    tex = np.zeros((192, WK.FACE, 3))
    for y in range(0, 192, board):
        tone = np.array(rgb, float) * rng.uniform(0.97, 1.02)
        for d in range(min(board, 192 - y)):
            k = (0.46, 0.6, 0.8)[d] if d < 3 else (1.05 if d == 3 else 1.0 - 0.004 * d)   # the lap's shadow (photos)
            tex[y + d] = tone * k + rng.normal(0, 2, (WK.FACE, 1))
    return tex


def banded(base, band, rows):
    """`base`'s bricks with the rows `rows` (whole courses) laid in `band`'s:
    both drawn from the same random state, so the band's bricks and joints
    are the wall's own (the two makers must take the same draws: the same
    number of tones, shares and dark set)."""
    import copy

    def make(rng):
        twin = copy.deepcopy(rng)
        tex = base(rng)
        tex[rows] = band(twin)[rows]
        return tex
    return make


def floor_band(base, rgb=(156, 152, 144), rows=5):
    """A concrete floor band (the slab's edge, 1950s-60s blocks of flats) at
    the foot of each storey: a lit top edge, a shadow line under it."""
    def make(rng):
        tex = base(rng)
        tex[-rows:] = np.array(rgb, float) + rng.normal(0, 5, (rows, WK.FACE, 1))
        tex[-rows:, ::21] *= 0.85                       # the slab's joints
        tex[-rows] *= 1.06
        tex[-rows - 1] *= 0.8
        return tex
    return make


# The window hole's foot (window_kit.opening(9): rows 9-118) is the cill line;
# a band of two courses under it (wall_kit.COURSES: rows 120-129).
CILL_BAND = slice(120, 140)      # review (2026-10-19): 2 courses read as a pin-stripe; now 4

# Inter-war council cottages: plain, rough red-brown "commons", darker and
# browner than the Edwardian pressed brick; cavity walls, so stretcher bond.
# Review (2026-10-19): at (126, 80, 67) it could not be told from the 1950s
# and Edwardian reds; now a purple-brown multi, a wider spread, about one
# brick in eight burnt dark, a few orange.
# Style review (2026-11-16): that read as a muddy purple; lifted to a soft red-brown, the dark and
# orange bricks kept for the spread.
_IW_COUNCIL = ([(145, 72, 55), (132, 66, 52), (154, 82, 62), (120, 67, 60), (166, 94, 64), (138, 78, 62)],
               [0.28, 0.24, 0.18, 0.12, 0.06, 0.12], (110, 100, 92))
# Post-war council: Fletton commons, salmon-pink with dark kiss marks.
_FLETTON = ([(170, 104, 86), (160, 96, 80), (178, 112, 92), (150, 90, 78), (166, 106, 90)],
            [0.3, 0.25, 0.2, 0.12, 0.13], (136, 128, 120))
# 1960s-70s council and bungalows: a dark brown multi.
_BROWN_70S = ([(112, 80, 64), (100, 72, 60), (124, 90, 70), (88, 64, 54), (134, 100, 78)],
              [0.3, 0.25, 0.2, 0.12, 0.13], (108, 100, 90))
# 1980s housing association and flats: a pale yellow buff, red brick arches.
_BUFF_80S = ([(200, 172, 120), (188, 160, 110), (208, 182, 130), (176, 148, 102), (192, 158, 112)],
             [0.3, 0.25, 0.2, 0.12, 0.13], (164, 150, 128))
# 1980s starter terraces: a red multi (redder, darker than the estate house's
# orange), a band of buff bricks under the cills.
_RED_80S = ([(160, 78, 58), (148, 70, 54), (168, 88, 64), (134, 66, 52), (154, 84, 66)],
            [0.3, 0.25, 0.2, 0.12, 0.13], (142, 128, 116))
# Victorian polychrome (2026-11-15): a soft red stock and a buff one for its
# bands, the same shares and dark set (banded draws both from one state).
_RED_VIC = ([(150, 70, 54), (138, 62, 50), (160, 80, 60), (120, 58, 48)], [0.4, 0.3, 0.2, 0.1], (150, 134, 116))
_BUFF_VIC = ([(204, 176, 124), (192, 164, 114), (212, 186, 134), (180, 152, 106)], [0.4, 0.3, 0.2, 0.1],
             (150, 134, 116))
# 1980s neo-Georgian: a brighter, smoother red than the starter terrace's.
_RED_NEO = ([(170, 74, 56), (160, 68, 52), (178, 84, 62), (146, 64, 50), (168, 80, 62)],
            [0.3, 0.25, 0.2, 0.12, 0.13], (156, 142, 128))
_BUFF_NEO = ([(206, 180, 128), (196, 170, 118), (212, 188, 136), (186, 160, 112), (200, 174, 124)],
             [0.3, 0.25, 0.2, 0.12, 0.13], (156, 142, 128))


def rustic_brick(rng):
    """Inter-war rustic facings (2026-11-15): wire-cut multis in brown-red,
    plum and orange, short dark scratch strokes across each face, a dark
    mortar; stretcher bond (cavity walls)."""
    tones = np.array([(132, 70, 54), (116, 62, 56), (148, 84, 58), (98, 56, 54), (156, 96, 66)], float)
    share = np.array([0.3, 0.24, 0.2, 0.13, 0.13])

    def brick(w, h):
        face = np.full((h, w, 3), tones[rng.choice(len(tones), p=share)] * rng.uniform(0.95, 1.05))
        face += rng.normal(0, 4, (h, w, 1))
        for _ in range(max(1, w // 5)):                      # the wire-cut scoring
            y, x = rng.integers(0, h), rng.integers(0, max(1, w - 3))
            face[y, x:x + rng.integers(2, 5)] *= 0.78
        return face
    tex = WK.bond_texture(brick, (92, 84, 78), rng, "stretcher")
    tex[:2] *= 0.8
    return tex


def airey(rng, rgb=(176, 166, 150), plank=16):
    """Airey precast planks: courses lapped about 250 mm deep, an exposed-
    aggregate concrete face, a deep shadow under each lap, a lit top edge.
    History: 12 px pale planks read as vinyl siding (2026-11-15); then 10 px
    with post lines (style review); reference photos (2026-11-16): 250 mm
    planks, a warm grey. Round 3 review: warmer sand-grey, coarse aggregate
    (2 px clumps at 2x), no regular upright joints (a butt joint here and
    there, staggered), a deeper lap shadow."""
    FACE = WK.FACE
    tex = np.zeros((192, FACE, 3))
    for y in range(0, 192, plank):
        tone = np.array(rgb, float) * rng.uniform(0.95, 1.04)
        n = min(plank, 192 - y)
        face = tone + rng.normal(0, 4, (n, FACE, 1))
        dark = ndimage.binary_dilation(rng.random((n, FACE)) < 0.05, np.ones((2, 2), bool))
        pale = ndimage.binary_dilation(rng.random((n, FACE)) < 0.025, np.ones((2, 2), bool)) & ~dark
        face[dark] *= 0.8                                    # dark aggregate
        face[pale] *= 1.12                                   # pale flint and quartz chips
        face *= np.linspace(1.04, 0.92, n)[:, None, None]    # the plank's face tips out at the foot
        face[0] *= 1.14
        if n == plank:
            face[-3] *= 0.6
            face[-2] *= 0.45
            face[-1] *= 0.36
            if rng.random() < 0.5:                           # a butt joint, staggered plank to plank
                face[1:-3, int(rng.integers(0, FACE))] *= 0.7
        tex[y:y + n] = face
    return tex


tile_hung_tinted = WK.tile_hung_tinted     # (moved to wall_kit 2026-11-16: the listed maker's tile_hung uses it too)


def concrete_panel_garage(rng, rgb=(152, 152, 145)):
    """Precast concrete sectional garage panels (1950s-70s council lock-up courts; garages
    package 2026-11-17, look-only photos asset_creator/reference/lockup_garages): a fine
    exposed-aggregate (pebble) face in a pale grey-buff, a slim post every 1.25 m (80 px) with
    a lit edge and a shadow, panels a little different in tone, a pale concrete coping at the
    top under the eaves' shadow, green-grey drip streaks under it and a darker damp foot."""
    FACE = WK.FACE                                           # a metre: a post every metre
    tex = np.zeros((192, FACE, 3))
    tex[:, :FACE // 2] = np.array(rgb, float) * rng.uniform(0.96, 1.04)
    tex[:, FACE // 2:] = np.array(rgb, float) * rng.uniform(0.96, 1.04)
    tex += rng.normal(0, 3.5, (192, FACE, 1))
    dark = rng.random((192, FACE)) < 0.10                    # the aggregate: dark and pale chips
    pale = (rng.random((192, FACE)) < 0.07) & ~dark
    tex[dark] *= 0.82
    tex[pale] *= 1.12
    tex[:, 0:4] *= 1.04                                      # the post at the joint
    tex[:, 0] *= 1.14
    tex[:, 4] *= 0.74
    tex[6:16] = np.array((172, 170, 162), float) * rng.uniform(0.97, 1.02, (10, FACE, 1))   # the coping
    tex[6] *= 0.62                                           # (review: a darker line along its top)
    tex[15] *= 0.66
    for x in rng.choice(FACE, 7, replace=False):             # rain streaks from the coping
        n = int(rng.integers(40, 130))
        tex[16:16 + n, x:x + 2] *= np.linspace(0.84, 1.0, n)[:, None, None] * np.array((0.97, 1.0, 0.96))
    tex[-20:] *= np.linspace(1.0, 0.74, 20)[:, None, None]   # the damp, dirty foot (about 30 cm)
    tex[:6] *= np.array([0.58, 0.64, 0.72, 0.82, 0.9, 0.96])[:, None, None]   # the eaves' shadow
    return np.clip(tex, 0, 255)


def concrete_panel_tower(rng, rgb=(158, 155, 143)):
    """Storey-high precast concrete cladding panels of a 1960s-70s council tower (system build:
    Bison, Wates, Reema; tower package 2026-11-17, look-only photos
    asset_creator/reference/housing_periods/council_towers: Harbour and Seaward Towers, Gosport;
    Shirley and Redbridge Towers, Southampton): an exposed-aggregate face in a grey-buff (lit
    about (155, 153, 142) in the photos, 2/3 of the way there from vanilla's flat grey), each
    panel its own weathered tone; a deep horizontal joint at each floor (a dark sealant line
    under a lit arris) carries the grid, the upright joint only a faint line (the art review:
    a strong one a metre read as boarding); short grey-green rain streaks from under the cill
    line only (review 2: from every joint they read as fluting), a dirtier band above the joint."""
    FACE = WK.FACE
    tex = np.array(rgb, float) * rng.uniform(0.95, 1.05) + np.zeros((192, FACE, 3))
    tex += rng.normal(0, 2.0, (192, FACE, 1))
    dark = ndimage.binary_dilation(rng.random((192, FACE)) < 0.03, np.ones((1, 2), bool))   # the aggregate
    pale = (rng.random((192, FACE)) < 0.04) & ~dark
    tex[dark] *= 0.91
    tex[pale] *= 1.05
    tex *= (1 - 0.03 * np.arange(FACE) / FACE)[None, :, None]           # each panel a little shaded across
    tex[:, 0] *= 0.95                                                    # the upright joint, faint
    tex[-4:] *= np.array([0.86, 0.5, 0.42, 0.9])[:, None, None]          # the floor joint (storey's foot)
    tex[-5] *= 1.1                                                       # its lit arris
    tex[-16:-5] *= np.linspace(1.0, 0.86, 11)[:, None, None]             # dirt gathers above the joint
    tex[:3] *= np.array([1.08, 0.96, 0.98])[:, None, None]               # the panel's top edge under the joint
    for x in rng.choice(FACE - 3, 2, replace=False) + 1:                 # rain streaks from under the cill
        n = int(rng.integers(40, 66))                                    # (review 2: not from every joint)
        tex[122:122 + n, x:x + 2] *= np.linspace(0.92, 1.0, n)[:, None, None] * np.array((0.96, 0.99, 0.95))
    return np.clip(tex, 0, 255)


def gained(make, gain):
    """`make`'s texture times a per-channel gain (reference photos, 2026-11-16:
    the colours moved 2/3 of the way from ours to the photos' lit faces)."""
    g = np.array(gain, float)
    return lambda rng: np.clip(make(rng) * g, 0, 255)


def plinth(base, rgb=(34, 34, 36), rows=10):
    """`base` with a black-painted plinth at the storey's foot (Church Street,
    Alton, 2026-11-16: each painted cottage on a thin tarred or painted
    plinth): for a style's ground floor; its upper floors take `base` alone
    (every storey takes the same piece, so the plinth is a sheet of its own).
    A lit top edge (the plinth stands a little proud), a soft sheen."""
    def make(rng):
        tex = base(rng)
        tex[-rows:] = np.array(rgb, float) + rng.normal(0, 2.5, (rows, WK.FACE, 1))
        tex[-rows:] *= np.linspace(1.12, 0.92, rows)[:, None, None]
        tex[-rows] = np.array(rgb, float) * 1.9                # the plinth's weathered top edge
        tex[-rows - 1] *= 0.86                                  # the render's drip over it
        tex[-rows - 9:-rows - 1] *= np.linspace(0.985, 0.94, 8)[:, None, None]   # rain splash above it
        return tex
    return make


# Painted lime render, a colour a cottage (Church Street, Alton: a terrace
# opposite St Lawrence's in white, pink, magnolia, ochre): wall_kit.render's
# trowel and float in each wash, white-painted cills. Each colour also as a
# `_plinth` sheet, for the ground floor.
RENDER_PAINTS = {
    "render_white_bright": (228, 231, 232),   # photo, capped about 230 lit (round 3 review)
    "render_white_cool": (226, 229, 230),
    "render_pink": (214, 186, 192),       # photo (173, 143, 150) in shade; round 3: 25% less saturated
    "render_magnolia": (235, 226, 205),   # review: (238, 222, 188) too yellow, near the ochre
    "render_ochre": (224, 198, 144),
}
PAINTED_CILL = {"cill": ((242, 241, 236), 3)}

WALLS = {
    # name: (texture maker, trim: window arches and cills as wall_kit.MATERIALS)
    "brick_buff_70s": (buff_stretcher, {"cill": ((150, 146, 138), 2)}),       # a concrete or tile cill
    # Edwardian: smooth, bright red pressed facing bricks, Flemish bond with
    # red headers, rubbed red arches and stone cills.
    # Review (2026-10-19): crimson, apart from the 1980s orange; a warm lime
    # mortar near the bricks' value (a pale one read as stripes); the arches
    # brighter and the cills deeper, to show at 1x.
    # User (2026-10-19): "a bit too crimson ... tone it down": a duller,
    # browner red, still redder and darker than the 1980s orange.
    # Style review SR7 (2026-11-17: "a bit too red"): towards the reference photos' orange-brown
    # (edwardian_1901_1914 bay-and-gable: hue about 14-16 degrees, not 10; less saturated),
    # the arches with it, about 8% lighter (the art review: it sat at vanilla's value); the bays,
    # plinths and 1930s porch drawn in it follow.
    "brick_red_edw": (multi_brick([(162, 94, 73), (151, 86, 67), (171, 102, 78), (136, 76, 59)],
                                  [0.4, 0.3, 0.2, 0.1], (131, 108, 95), "flemish", dark={3}, header="same"),
                      {"arch": ((196, 116, 86), 7), "cill": (WK.STONE, 3)}),
    # 1930s: cream-painted pebbledash, a painted cill.
    # reference photos (2026-11-16): grey-beige, not yellow-cream
    "pebbledash_cream": (lambda rng: pebbledash(rng, (212, 203, 192)), {"cill": ((226, 222, 210), 2)}),
    # The 1960s-70s estate house's upper-floor panel between its brick ends
    # (user's references, 2026-10-19): dark-stained timber boarding, or a
    # plain white panel (painted render or board).
    "boards_stained_70s": (lambda rng: boards_70s(rng), {"cill": ((60, 44, 34), 2)}),
    "panel_white_70s": (lambda rng: panel_70s(rng, (230, 230, 228)), {"cill": ((226, 226, 224), 2)}),   # photos: white, not grey
    # Edwardian upper floors: white roughcast (the 1930s pebbledash, finer, white).
    # review (2026-10-19): highlights clipped at 255 and glared; warmer, capped, a quarter less speckle
    "roughcast_white": (lambda rng: pebbledash(rng, (226, 223, 219), (1.02, 1.04), 232, (0.88, 0.92)), {"cill": ((236, 234, 228), 2)}),   # painted white (photos)
    # 1950s: red-brown mottled facing brick in stretcher bond, grey cement mortar, tile cills.
    "brick_red_50s": (gained(multi_brick([(142, 76, 58), (128, 68, 54), (154, 88, 66), (118, 72, 60), (148, 96, 74)],
                                         [0.3, 0.25, 0.2, 0.12, 0.13], (124, 116, 108), dark={1, 3}), (1.28, 1.44, 1.41)),
                      {"cill": ((74, 50, 42), 3)}),                   # review: darker and deeper, to show
    # 1980s: orange-red and brown multi facing brick, stretcher bond, a soldier course over windows.
    "brick_orange_80s": (multi_brick([(176, 98, 66), (164, 88, 60), (152, 86, 62), (184, 112, 76), (132, 76, 56)],
                                     [0.3, 0.26, 0.2, 0.14, 0.1], (150, 138, 124), dark={2, 4}),
                         {"arch": ((128, 70, 50), 6), "cill": ((136, 80, 60), 2)}),   # review: the soldier course darker, to show
    # --- K09.26 (2026-10-19): council housing, flats, bungalows, 1980s terraces ---
    # Inter-war council (Addison / Wheatley cottages): rough red-brown commons,
    # a plain tile cill; their upper floors or whole fronts often in
    # unpainted grey roughcast.
    "brick_red_iwc": (gained(multi_brick(*_IW_COUNCIL, dark={3}, sigma=4), (1.35, 1.53, 1.5)), {"cill": ((96, 58, 50), 3)}),
    "roughcast_grey": (lambda rng: pebbledash(rng, (184, 180, 168)), {"cill": ((200, 196, 186), 2)}),
    # Post-war council: Flettons, a concrete cill.
    "brick_fletton": (multi_brick(*_FLETTON, dark={1, 3}, kiss=0.17), {"cill": ((168, 164, 156), 3)}),
    # 1950s-60s council flats: the same brick, the floor slab's edge at each floor.
    "brick_fletton_band": (floor_band(multi_brick(*_FLETTON, dark={1, 3}, kiss=0.17)), {"cill": ((168, 164, 156), 3)}),
    # 1960s-70s council and bungalows: dark brown multi, a concrete cill.
    "brick_brown_70s": (gained(multi_brick(*_BROWN_70S, dark={1, 3}), (1.05, 1.02, 1.09)), {"cill": ((150, 146, 138), 2)}),
    # 1980s housing association and flats: pale buff, red soldier arches, a brick-on-edge cill.
    # round 2: the soldier course red on the buff, bricks on end, 4 px past the opening each side
    "brick_buff_80s": (multi_brick(*_BUFF_80S, dark={3}), {"soldier": ((150, 72, 56), 8), "cill": ((142, 84, 64), 2)}),
    # 1980s starter terrace: red multi, a buff band under the cills, a dark soldier course.
    "brick_red_80s_band": (banded(multi_brick(*_RED_80S, dark={1, 3}),
                                  multi_brick([(196, 170, 120), (186, 160, 112), (202, 178, 128), (178, 150, 106),
                                               (190, 162, 116)], _BUFF_80S[1], _RED_80S[2], dark={1, 3}), CILL_BAND),
                           {"soldier": ((104, 50, 42), 8), "cill": ((112, 58, 46), 2)}),
    # K09.23 mock-Tudor: black-stained boards on white render, for gables
    # (a style's caps) and upper floors.
    "mocktudor": (lambda rng: mock_tudor(rng), None),
    # The 1960s-70s council upper floor (review, 2026-10-19: the listed maker's
    # 12 px boards read too fine there): white shiplap, 16 px boards, a 2 px shadow.
    "weatherboard_white_70s": (lambda rng: shiplap(rng), {"cill": ((206, 204, 198), 2)}),
    # --- two more styles an era (user, 2026-11-15; showcase review) ---
    # Victorian polychrome: red stock brick in Flemish bond, a band of two
    # buff courses at the cill line and under the eaves / floor, buff arches.
    "brick_red_poly": (banded(banded(multi_brick(*_RED_VIC, "flemish", dark={3}, header="same"),
                                     multi_brick(*_BUFF_VIC, "flemish", dark={3}, header="same"), CILL_BAND),
                              multi_brick(*_BUFF_VIC, "flemish", dark={3}, header="same"), slice(10, 20)),
                       {"arch": ((206, 176, 122), 7), "cill": (WK.STONE, 3)}),
    # 1930s rustic: wire-cut, scored multi facings - brown-red, plum and
    # orange, the face scratched in short horizontal strokes; dark mortar.
    "brick_rustic_30s": (rustic_brick, {"arch": ((110, 60, 48), 6), "cill": ((84, 54, 46), 3)}),
    # Post-war system house (Airey): precast concrete planks lapped like
    # weatherboard, an exposed-aggregate face, a dark lap shadow.
    "concrete_airey": (airey, {"cill": ((168, 166, 158), 3)}),
    # (garages package, 2026-11-17) precast concrete sectional panels: council lock-up courts
    "concrete_panel_garage": (concrete_panel_garage, None),
    # 1960s-70s upper floors hung with brown concrete plain tiles.
    # Style review (2026-11-16: a dark band at 1x): lighter, the joints and each course's drip deeper, a bell-cast foot.
    # Texture review (2026-11-16): redder (it sat on the brown brick's value), the butt joints darker, a lit lip.
    # reference photos (2026-11-16): a warmer, lighter brown, the course rhythm dense, the joints gone
    "tilehung_concrete_70s": (lambda rng: tile_hung_tinted(rng, (154, 104, 84), dark=0.06), None),   # round 3: browner, greyer
    # Edwardian upper floors hung with orange-red clay tiles (brighter and
    # more orange than the brick below), a band of club tiles a storey.
    # Style review (2026-11-16: read as orange brick at 1x): redder, a deeper drip under each course.
    # reference photos (2026-11-16): lighter and oranger than the brick below, a dense course rhythm.
    "tilehung_clay_edw": (lambda rng: tile_hung_tinted(rng, (230, 146, 106), club_rows=(16,)), None),   # round 3: redder-browner, 1/3 to the Alton photo
    # 1980s neo-Georgian: a bright red multi, a buff string course under each
    # storey's top (the first floor's line, the eaves' band), white-painted
    # flat arches and cills (the builders' "Georgian" look).
    "brick_red_80s_string": (banded(multi_brick(*_RED_NEO, dark={3}),
                                    multi_brick(*_BUFF_NEO, dark={3}), slice(5, 15)),
                             {"arch": ((222, 218, 206), 6), "cill": ((222, 218, 206), 3)}),
}
# (appended after the dict's own entries: a sheet's place in the order fixes its ids)
for _name, _rgb in RENDER_PAINTS.items():
    WALLS[_name] = ((lambda c: lambda rng: WK.render(rng, c))(_rgb), PAINTED_CILL)
    WALLS[_name + "_plinth"] = (plinth((lambda c: lambda rng: WK.render(rng, c))(_rgb)), dict(PAINTED_CILL, clamp_foot=True))
# (tower package, 2026-11-17) a council tower's precast concrete cladding panels, a concrete cill
# (appended after the render paints: a sheet's place in the order fixes its ids)
WALLS["concrete_panel_tower"] = (concrete_panel_tower, {"cill": ((178, 174, 162), 3)})
# ...and its end walls and plant room: the 1960s-70s brown multi, darker and more neutral (the art
# review: Gosport's dark brick ends, about (92, 76, 64) lit, where brick_brown_70s is red-brown)
# (review 2: more neutral, the shade cooler - red cut more than blue; the bricks 30% closer to their mean
# so the end wall reads as one dark slab at 1x)
def _calmed(make, k):
    def calm(rng):
        tex = make(rng)
        mean = tex.reshape(-1, 3).mean(0)
        return np.clip(mean + (tex - mean) * k, 0, 255)
    return calm


# (coordinator's review: the panel front and a plain brick flank read as two buildings) the floor
# slab's edge carried round the brick at each storey's foot, in the panels' concrete, so the floor
# lines run on round every face as the photos' frames do
WALLS["brick_brown_tower"] = (floor_band(_calmed(gained(multi_brick(*_BROWN_70S, dark={1, 3}), (0.78, 0.88, 0.9)), 0.7),
                                         (170, 167, 156), rows=6),   # (review 3: as light as the panels)
                              {"cill": ((150, 146, 138), 2)})
# Inter-war rustic upper floors (2026-11-16): hung with browner, sand-faced
# machine-made clay tiles - duller than the Edwardian's orange-red, a sanded
# speckle, a deep drip under each course.
# Texture review (2026-11-16): at (150, 80, 58) with the Edwardian's drip it read as the red brick
# below it at 1x: browner and lighter, the drip deeper, a lit lip, so each course is a line.
WALLS["tilehung_clay_30s"] = (lambda rng: tile_hung_tinted(rng, (236, 156, 110), sand=0.07), None)   # browner than edw, lighter than brick
# (flats2 package, 2026-11-17) 1950s-60s council flats in buff brick (reference flats 01-03: a
# yellow-brown multi, lit about 147,114,83, darker and browner than the 1980s pale buff), the floor
# slab's edge at each floor as the Fletton blocks'; a concrete cill.
_BUFF_PW = ([(180, 144, 102), (168, 132, 94), (188, 154, 112), (150, 116, 84), (174, 140, 100)],
            [0.3, 0.25, 0.2, 0.12, 0.13], (150, 140, 124))
WALLS["brick_buff_pw_band"] = (floor_band(multi_brick(*_BUFF_PW, dark={3})), {"cill": ((168, 164, 156), 3)})


def write_wall(name: str) -> str:
    WK.MATERIALS["_housing_" + name] = WALLS[name]
    tiles, depths = WK.kit("_housing_" + name)
    del WK.MATERIALS["_housing_" + name]
    sheet = f"walls_house_uk_02_{name}"
    blank = np.zeros((256, 128, 4), np.uint8)
    F.write_sheet(WK.sheet_file(sheet + ".png"), [t if t is not None else blank for t in tiles])
    slots = [None] * WK.SLOTS
    for slot, vsheet, idx in WK.LAYOUT:
        slots[slot] = f"{vsheet}_{idx}"
    with open(WK.sheet_file(sheet + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    _sheet_preview(sheet, tiles, 8)
    return sheet


# --- roofs -------------------------------------------------------------------------------------

ROOFS = {
    # Marley Modern / Redland 49: big, near-flat interlocking concrete tiles in
    # a dull brown, a faint granule texture, no lichen yet (fifteen years old).
    # Review (2026-10-19): rolls, a deeper course shadow and joints in line make
    # it concrete, not shingle; weathered gently (concrete greys, it does not fade
    # purple as clay does).
    # Round 2: the profile, not dark lines, carries it (a lined-up grid read as plaid).
    "concrete_brown": dict(course=11, unit=16, rgb=(100, 79, 66), spread=0.05, kind="units",
                           stagger=False, roll=8, roll_depth=0.18, shadow=(2, 0.55), joint=0.82,
                           weather=dict(tones=[(1, 1, 1), (0.92, 0.92, 0.9), (1.05, 1.03, 0.98)],
                                        p=[0.6, 0.25, 0.15], sat=0.85, lichen=0.0025, moss=0.003,
                                        clump=True, lichen_rgb=(132, 128, 104))),
    # 1950s-60s concrete plain tile (Marley Plain): small, flat, a dull
    # brown-grey, joints broken course to course as clay plain tile.
    # Review: darker and greyer than the 1970s brown, lichen fainter.
    "concrete_plain": dict(course=6, unit=10, rgb=(84, 72, 66), spread=0.04, kind="units",
                           shadow=(1, 0.6), joint=0.82,
                           weather=dict(tones=[(1, 1, 1), (0.9, 0.9, 0.9), (1.04, 1.03, 1.0)],
                                        p=[0.6, 0.25, 0.15], sat=0.7, lichen=0.0012, moss=0.002,
                                        clump=True, lichen_rgb=(110, 108, 90))),
    # 1980s concrete pantile (Redland Grovebury, Marley Ludlow): a big S-roll
    # each tile, laid in line, a brown-red through-colour, barely weathered.
    # Review: a sine roll as wide as the tile, a strong course shadow and joints
    # read as plaid; a skewed roll (crest 35%), the joint in the trough, the
    # courses longer. Round 2: the course ends back (it read as corrugated sheet).
    "pantile_brown": dict(course=16, unit=20, rgb=(104, 72, 60), spread=0.04, kind="units",
                          stagger=False, roll=20, roll_skew=0.35, roll_depth=0.32, shadow=(2, 0.68), joint=1.0,
                          weather=dict(tones=[(1, 1, 1), (0.94, 0.93, 0.92), (1.04, 1.02, 1.0)],
                                       p=[0.65, 0.2, 0.15], sat=0.9, lichen=0.0015, moss=0.0015,
                                       clump=True, lichen_rgb=(132, 128, 104))),
    # 1960s-70s council and flats (K09.26): Marley Modern / Redland 49 in
    # grey, the same big interlocking tile as concrete_brown, weathered darker.
    # Review (2026-10-19): at the brown one's 11 px courses it read as felt;
    # 4-5 courses a face, two bold rolls a tile, a tile-to-tile spread.
    "concrete_grey": dict(course=17, unit=22, rgb=(92, 90, 88), spread=0.07, kind="units",
                          stagger=False, roll=11, roll_depth=0.22, shadow=(2, 0.5), joint=0.9,   # round 2: joints softer (plaid)
                          weather=dict(tones=[(1, 1, 1), (0.9, 0.9, 0.9), (1.05, 1.04, 1.02)],
                                       p=[0.6, 0.25, 0.15], sat=0.6, lichen=0.003, moss=0.003,
                                       clump=True, lichen_rgb=(128, 126, 106))),
    # (tower package, 2026-11-17) a flat roof's bitumen felt, chippings rolled in: a dark grey, near
    # flat (the art review: the tiled grey read as tiles laid over a flat roof), wide faint laps
    # (review 2: no lap or unit edge inside a tile - they read as a grid of diamonds; darker)
    "felt_grey": dict(course=1000, unit=1000, rgb=(66, 66, 68), spread=0.02, kind="units",
                      stagger=False, shadow=(0, 1.0), joint=1.0,
                      weather=dict(tones=[(1, 1, 1), (0.94, 0.94, 0.94), (1.04, 1.04, 1.03)],
                                   p=[0.6, 0.25, 0.15], sat=0.6, lichen=0.0, moss=0.0015,
                                   clump=True, lichen_rgb=(110, 112, 100))),
}


# (tower package, 2026-11-17) a covering whose flat top is walked on: that slot keeps its vanilla
# piece's properties and is a floor too (a council tower's roof, reached by its motor room's door;
# the palette's `flat_tops` names the piece), as vanilla's tar roofs are
ROOF_WALKABLE = {"felt_grey": {"roofs_02": (22,)}}


def _roof_slot(covering: str, vsheet: str, i: int):
    if i in ROOF_WALKABLE.get(covering, {}).get(vsheet, ()):
        return {"like": f"{vsheet}_{i}", "props": [["solidfloor", ""]]}
    return f"{vsheet}_{i}"


def write_roof(covering: str) -> list[str]:
    c = ROOFS[covering]
    written = []
    # Both sets shaded against the 45-degree set's lit slope: each against its
    # own made the 30-degree set 10% darker, where vanilla's is lighter (review).
    top = max(RK.planes(WK.vanilla_tile("roofs_02", 0))[2])
    for pattern, vsheet in RK.SHEETS.items():
        name = pattern.replace("uk_01", "uk_02").format(c=covering)
        vt = [WK.vanilla_tile(vsheet, i) for i in range(128)]
        tiles = []
        for i, t in enumerate(vt):
            if vsheet == "roofs_02" and i in RK.SKIP_45:
                t = np.zeros_like(t)
            tiles.append(RK.paint(t, c, None, 1000 * i + 11, top)[0])
        F.write_sheet(WK.sheet_file(name + ".png"), tiles)
        with open(WK.sheet_file(name + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump([_roof_slot(covering, vsheet, i) if t[..., 3].any() else None for i, t in enumerate(tiles)], f)
        _sheet_preview(name, tiles, 8)
        written.append(name)
    return written


# --- windows ------------------------------------------------------------------------------------

STAINED = (74, 52, 38)          # dark-stained softwood (Sadolin teak), the 1970s look
WHITE = (232, 230, 222)         # painted softwood
UPVC = (238, 238, 234)          # white uPVC, new in the 1980s
STEEL = (214, 206, 182)         # Crittall steel, painted cream (review: apart from the 1980s white uPVC)
WINDOWS = [
    # name, WindowShape, frame, kind. All shape 9: the hole the wall kit's
    # window pieces cut (vanilla's tall sash), filled to its head - a shorter
    # window left the top of the hole open (review, 2026-10-19).
    ("picture_70s", 9, STAINED, "picture"),      # 1967-82: a big fixed pane, a top-hung vent across its head
    ("sash_edwardian", 9, WHITE, "sash_edw"),    # 1901-14: a six-pane upper sash over a plain lower one
    ("casement_30s", 9, WHITE, "casement_30s"),  # 1919-39: two casements, leaded top lights over them
    ("crittall_50s", 9, STEEL, "crittall"),      # 1945-66: slim steel casements, horizontal glazing bars
    ("upvc_80s", 9, UPVC, "upvc"),               # 1983-95: white uPVC, a top opener over two fixed lights
    ("timber_80s", 9, STAINED, "upvc"),          # the same in dark-stained softwood: most 1980s estates kept theirs in 1993 (review)
    ("bay_hidden", 9, (0, 0, 0), "hidden"),      # the house window behind a bay: a working window, drawn by the bay (QA)
    # K09.26 (2026-10-19), appended: slots move otherwise
    ("casement_iwc", 9, WHITE, "casement_small"),  # inter-war council: white timber casements, small panes
    ("casement_pw", 9, WHITE, "casement_plain"),   # post-war council: plain white casements, a top vent each side
    ("picture_white_70s", 9, WHITE, "picture"),    # 1960s-70s council: the picture window, painted white
    # 2026-11-15, appended: the 1980s neo-Georgian estate house's white uPVC with Georgian bars
    ("upvc_georgian_80s", 9, UPVC, "upvc_georgian"),
    # 2026-11-16, appended (reference photos: 1919-1980 windows are wider than tall, 1.5-2:1, three
    # or four lights with top vents). WindowShape 14: vanilla's full-width lower window, a hole the
    # whole metre of the wall wide (about 1 m by 1 m); two on neighbouring squares meet frame to
    # frame as one window 2 m wide, its middle a heavy mullion - the wide window of the photos.
    ("casement_wide_30s", 14, WHITE, "wide3"),     # 1919-39: white timber, three lights, leaded top vents
    ("crittall_wide", 14, STEEL, "wide_crittall"),  # 1930s-50s: Crittall steel, three lights, horizontal bars
    ("upvc_wide_70s", 14, UPVC, "wide3_plain"),     # 1970s-80s: white (uPVC or painted), three lights, top vents
    # 2026-11-16, appended (fixtures_windows_uk_04: a sheet holds 7): the 1960s-70s estate house's
    # dark-stained softwood, as its picture_70s, in the wide pair
    ("stained_wide_70s", 14, STAINED, "wide3_plain"),
]
# kind: frame width (px on the face), transom (share down the opening; None:
# none), the lights below it split by a mullion, the glazing bars
# (cols, rows) above / below, leaded top lights, what opens.
LAYOUTS = {
    "picture": dict(f=4, transom=0.28, mullion=False, bars=((1, 1), (1, 1)), lead=False, opens="top"),
    "upvc": dict(f=5, transom=0.28, mullion=True, bars=((1, 1), (1, 1)), lead=False, opens="top"),
    "sash_edw": dict(f=3, transom=0.5, mullion=False, bars=((3, 2), (1, 1)), lead=False, opens="sash"),
    "casement_30s": dict(f=3, transom=0.3, mullion=True, bars=((1, 1), (1, 1)), lead=True, opens="side"),
    "crittall": dict(f=2, transom=None, mullion=True, bars=((1, 1), (1, 3)), lead=False, opens="side"),
    "casement_small": dict(f=3, transom=0.3, mullion=True, bars=((1, 1), (1, 3)), lead=False, opens="side"),
    "upvc_georgian": dict(f=5, transom=0.28, mullion=True, bars=((2, 1), (2, 3)), lead=False, opens="top"),
    "casement_plain": dict(f=4, transom=0.26, mullion=True, bars=((1, 1), (1, 1)), lead=False, opens="side"),
    # wide windows: `lights` upright lights, each with a top vent over it
    "wide3": dict(f=3, transom=0.3, mullion=False, lights=3, bars=((1, 1), (1, 1)), lead=True, opens="top"),
    "wide_crittall": dict(f=2, transom=0.3, mullion=False, lights=3, bars=((1, 1), (1, 2)), lead=False, opens="top"),
    "wide3_plain": dict(f=4, transom=0.3, mullion=False, lights=3, bars=((1, 1), (1, 1)), lead=False, opens="top"),
}
PANE = (96, 114, 114)           # paler and clearer than the listed maker's old glass


def _pane(a, x0, y0, x1, y1, lift=0):
    """Glass, a sky reflection band, the head rail's shade along its top."""
    h, w = y1 - y0, x1 - x0
    if h <= 0 or w <= 0:
        return
    ys, xs = np.mgrid[0:h, 0:w]
    refl = np.clip(1 - np.abs((xs + ys * 0.6) / max(w, 1) - 0.45) * 3, 0, 1) * 24
    rgb = np.array(PANE, float) + lift + refl[..., None]
    rgb[:2] *= 0.82
    a[y0:y1, x0:x1, :3] = np.clip(rgb, 0, 255)
    a[y0:y1, x0:x1, 3] = 200


def _smash(a, x0, y0, x1, y1, rng, teeth=7):
    """Shards left round the frame: jagged teeth from each edge (value noise
    along it), a corner triangle or two, the broken edge catching the light,
    two cracks running into the frame."""
    h, w = y1 - y0, x1 - x0
    ys, xs = np.mgrid[0:h, 0:w]

    def edge_noise(n):
        pts = rng.random(rng.integers(6, 10))
        return np.interp(np.linspace(0, len(pts) - 1, n), np.arange(len(pts)), pts)
    reach = np.minimum.reduce([
        ys - 1 - teeth * edge_noise(w)[None, :] ** 2,
        h - 1 - ys - 1 - teeth * edge_noise(w)[None, :] ** 2,
        xs - 1 - teeth * edge_noise(h)[:, None] ** 2,
        w - 1 - xs - 1 - teeth * edge_noise(h)[:, None] ** 2])
    keep = reach < 0
    for _ in range(rng.integers(1, 3)):                       # corner triangles
        L = rng.integers(8, 13)
        cx, cy = rng.choice([0, w - 1]), rng.choice([0, h - 1])
        keep |= (np.abs(xs - cx) + np.abs(ys - cy) * 0.7) < L
    rim = keep & ~ndimage.binary_erosion(keep)
    sub = a[y0:y1, x0:x1]
    sub[rim, :3] = np.clip(sub[rim, :3].astype(int) + 35, 0, 255)
    for _ in range(2):                                        # cracks into the frame from the shards
        t = rng.uniform(0, 2 * np.pi)
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        for r in range(0, max(w, h)):
            x, y = int(cx + r * np.cos(t)), int(cy + r * np.sin(t))
            if not (0 <= x < w and 0 <= y < h):
                break
            if keep[y, x]:
                sub[y, x, :3] = np.clip(sub[y, x, :3].astype(int) + 30, 0, 255)
    sub[~keep, 3] = 0


def draw_window(kind: str, frame, state: str, box, rng) -> np.ndarray:
    """The window on a 64 x 192 west-face texture, as window_kit.draw: a
    bevelled frame and sill, then the lights of its LAYOUTS entry."""
    if kind == "hidden":                          # one pixel, all but transparent: the pack keeps a sprite
        a = np.zeros((192, 64, 4), np.uint8)
        a[box[2] + 4, (box[0] + box[1]) // 2] = (0, 0, 0, 1)
        return a
    L = LAYOUTS[kind]
    a = np.zeros((192, 64, 4), np.uint8)
    u0, u1, v0, v1 = box
    f, fr = L["f"], np.array(frame, float)
    lit, shade = tuple(np.minimum(fr + 30, 255)), tuple(fr * 0.7)
    WIN._rect(a, u0, v0, u1, v1, frame)
    WIN._rect(a, u0, v0, u1, v0 + 1, lit)                       # bevel: lit top and left
    WIN._rect(a, u0, v0, u0 + 1, v1, lit)
    WIN._rect(a, u0, v1 - 1, u1, v1, shade)                     # shade: bottom and right
    WIN._rect(a, u1 - 1, v0, u1, v1, shade)
    WIN._rect(a, u0 - 1, v1, u1 + 1, v1 + 3, tuple(fr * 0.85))  # the sill
    WIN._rect(a, u0 - 1, v1, u1 + 1, v1 + 1, tuple(np.minimum(fr + 40, 255)))
    if L.get("lights"):                                          # a wide window: the reveal's shadow on its top and left
        a[v0:v0 + 2, u0:u1, :3] = (a[v0:v0 + 2, u0:u1, :3] * 0.5).astype(np.uint8)
        a[v0:v1, u0:u0 + 1, :3] = (a[v0:v1, u0:u0 + 1, :3] * 0.6).astype(np.uint8)
    ix0, iy0, ix1, iy1 = u0 + f, v0 + f, u1 - f, v1 - f
    rail = max(2, f - 1)
    # The lights: (x0, y0, x1, y1, bars, upper?)
    lights = []
    if L["transom"] is None:
        top_y = iy0
    else:
        t = iy0 + round((iy1 - iy0) * L["transom"])
        WIN._rect(a, ix0, t - rail // 2, ix1, t - rail // 2 + rail, frame)
        top_y = t - rail // 2 + rail
    midx = (ix0 + ix1) // 2
    n = L.get("lights", 0)
    if n >= 2:
        edges = [round(ix0 + (ix1 - ix0) * k / n) for k in range(n + 1)]
        y1 = (t - rail // 2) if L["transom"] is not None else None
        for e in edges[1:-1]:
            WIN._rect(a, e - rail // 2, iy0, e - rail // 2 + rail, iy1, frame)
        for k in range(n):
            x0 = edges[k] + (rail - rail // 2 if k else 0)
            x1 = edges[k + 1] - (rail // 2 if k < n - 1 else 0)
            if y1 is not None:
                lights.append((x0, iy0, x1, y1, L["bars"][0], True))
            lights.append((x0, top_y, x1, iy1, L["bars"][1], False))
    elif L["transom"] is not None:
        y1 = t - rail // 2
        if L["lead"]:                                               # a top light over each casement
            WIN._rect(a, midx - rail // 2, iy0, midx - rail // 2 + rail, y1, frame)
            lights += [(ix0, iy0, midx - rail // 2, y1, L["bars"][0], True),
                       (midx - rail // 2 + rail, iy0, ix1, y1, L["bars"][0], True)]
        else:
            lights.append((ix0, iy0, ix1, y1, L["bars"][0], True))
    if n >= 2:
        pass
    elif L["mullion"]:
        WIN._rect(a, midx - rail // 2, top_y, midx - rail // 2 + rail, iy1, frame)
        lights += [(ix0, top_y, midx - rail // 2, iy1, L["bars"][1], False),
                   (midx - rail // 2 + rail, top_y, ix1, iy1, L["bars"][1], False)]
    else:
        lights.append((ix0, top_y, ix1, iy1, L["bars"][1], False))
    opener = {"top": 0, "sash": len(lights) - 1, "side": len(lights) - (2 if L["mullion"] else 1)}[L["opens"]]
    for k, (x0, y0, x1, y1, (cols, rows), upper) in enumerate(lights):
        if state == "open" and k == opener:
            if L["opens"] == "top":                                 # pushed out on its top hinge
                WIN._rect(a, x0, y0, x1, y1, (40, 40, 40))         # review: (30, 24, 20) read as a black bar
                g = y0 + 3 + round((y1 - y0 - 3) * 0.6)
                _pane(a, x0, y0 + 3, x1, g, lift=25)
                WIN._rect(a, x0 - 1, g, x1 + 1, g + 2, frame)
            elif L["opens"] == "sash":                              # the lower sash raised behind the upper
                WIN._rect(a, x0, y0, x1, y1, (0, 0, 0), 0)
                WIN._rect(a, x0, y0, x1, y0 + rail, frame)
            else:                                                   # swung out: its edge only, on the hinge
                WIN._rect(a, x0, y0, x1, y1, (0, 0, 0), 0)
                WIN._rect(a, x0, y0, x0 + 2, y1, tuple(fr * 0.8))
            continue
        leaded = L["lead"] and upper
        if state == "noglass":
            WIN._rect(a, x0, y0, x1, y1, (0, 0, 0), 0)
        else:
            _pane(a, x0, y0, x1, y1, lift=48 if leaded else 0)   # review: leaded lights paler than the panes, not a grille
            if state == "smashed":
                _smash(a, x0, y0, x1, y1, rng, 9 if k == 0 else 7)    # each light breaks its own way
        if leaded:
            WIN.lattice(a, x0, y0, x1, y1, (90, 90, 90), step=5)    # review: lighter, finer (read as blinds)
        elif cols > 1 or rows > 1:
            WIN.bars(a, x0, y0, x1, y1, cols, rows, frame, width=1 if f <= 2 else 2)
    return a


# A window sheet takes vanilla's layout (window_kit.STATES): its glass-gone
# row holds 8 windows, so the windows fill sheets of PER_SHEET in turn
# (fixtures_windows_uk_02, _03 ...); the first sheet's ids never move.
PER_SHEET = 7


def window_sheets() -> list[str]:
    n = (len(WINDOWS) + PER_SHEET - 1) // PER_SHEET
    return [f"fixtures_windows_uk_{2 + k:02d}" for k in range(n)]


def write_windows() -> list[str]:
    rng = np.random.default_rng(3)                 # one draw across the sheets, in order
    written = []
    for n, sheet in enumerate(window_sheets()):
        group = WINDOWS[n * PER_SHEET:(n + 1) * PER_SHEET]
        tiles, slots = [None] * 104, [None] * 104
        for k, (name, shape, frame, kind) in enumerate(group):
            box = WIN.opening(shape)
            for state, off in WIN.STATES.items():
                tex = draw_window(kind, frame, state, box, rng)
                for j, side in enumerate(("W", "N")):
                    slot = off + 2 * k + j
                    tiles[slot] = WIN.project(tex, side)
                    # the vanilla window of the same WindowShape (white_16/17 the tall sash, shape 9)
                    like = WIN.VANILLA_SLOT[state] - 16 + 2 * (shape - 1) + j
                    slots[slot] = {"like": f"fixtures_windows_white_{like}",
                                   "WindowShape": shape, "name": name}
        blank = np.zeros((256, 128, 4), np.uint8)
        F.write_sheet(WK.sheet_file(sheet + ".png"), [t if t is not None else blank for t in tiles])
        with open(WK.sheet_file(sheet + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(slots, f, indent=0)
        img = Image.new("RGBA", (128 * 2 * len(group), 256 * 4), (176, 140, 100, 255))
        for r, off in enumerate(WIN.STATES.values()):
            for c in range(2 * len(group)):
                img.alpha_composite(Image.fromarray(tiles[off + c]), (c * 128, r * 256))
        os.makedirs(PREVIEW, exist_ok=True)
        img.save(os.path.join(PREVIEW, f"{sheet}.png"))
        written.append(sheet)
    return written


def window_tile(name: str) -> str:
    """A window's first tile (its west face, closed), as a sprite name."""
    k = [w[0] for w in WINDOWS].index(name)
    return f"{window_sheets()[k // PER_SHEET]}_{2 * (k % PER_SHEET):03d}"


# --- the order, previews -------------------------------------------------------------------------

def sheets() -> list[str]:
    """Every sheet this kit makes, in pack order (new ones only ever appended)."""
    out = [f"walls_house_uk_02_{m}" for m in WALLS] + window_sheets()
    for c in ROOFS:
        out += [f"roofs_uk_02_{c}", f"roofs_30_uk_02_{c}"]
    return out


def write_order() -> None:
    have = json.load(open(ORDER, encoding="utf-8")) if os.path.exists(ORDER) else []
    for s in sheets():
        if s not in have:
            have.append(s)
    json.dump(have, open(ORDER, "w", encoding="utf-8"), indent=1)


def _sheet_preview(name: str, tiles, cols: int) -> None:
    os.makedirs(PREVIEW, exist_ok=True)
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGBA", (cols * 128, rows * 256), (70, 90, 70, 255))
    for k, t in enumerate(tiles):
        if t is not None:
            img.alpha_composite(Image.fromarray(t), ((k % cols) * 128, (k // cols) * 256))
    img.resize((img.width // 2, img.height // 2), Image.LANCZOS).save(os.path.join(PREVIEW, f"{name}.png"))


def main() -> int:
    parts = [a for a in sys.argv[1:] if not a.startswith("--")] or ["walls", "roofs", "windows"]
    if "walls" in parts:
        for m in WALLS:
            print("wrote", write_wall(m))
    if "roofs" in parts:
        for c in ROOFS:
            print("wrote", write_roof(c))
    if "windows" in parts:
        print("wrote", write_windows())
    write_order()
    return 0


if __name__ == "__main__":
    sys.exit(main())
