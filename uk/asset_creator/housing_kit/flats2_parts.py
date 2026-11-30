"""Blocks of flats, part 2 (flats2 package, 2026-11-17): balcony doors, solid balconies, deck access,
and a council block's drying green and bin store.

    python flats2_parts.py [--out DIR] [--build]   (KnoxMap's Python)

Drawn as balconies.py draws (roof_porch.py's Scene: planes in metres on their square, walls.py's
camera, a depth test). Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the
photos (look-only: asset_creator/reference/housing_periods/flats, catalogue period "Flats", and the
drying-green photo added with this package). Three sheets:

doors_balcony_uk_01 (8 x 3): doors as vanilla's lie (fixtures_doors_01_0-3, whose properties and
depth pictures each slot takes): closed W, closed N, open W, open N, at 4 k for DOORS[k]:
   french_upvc      1980s: a white uPVC French door pair, a solid panel at the foot (ref 06)
   french_timber    Edwardian: a white-painted timber French door pair, glazing bars (08, 09)
   balcony_pw       1950s-60s council: a dark green painted timber door, glazed over a panel (01)
   communal_glazed  1950s-60s council: the communal entrance, an aluminium-framed glazed door,
                    wired glass, a push rail and a kick plate (10, 11)
   flat_green       a flat's own door onto a deck: dark green, two narrow glazed slots (01, 10)
   french_stained   1980s: a dark-stained hardwood French door pair, for a block with stained
                    windows (review: white doors beside brown windows)

fixtures_balconies_uk_02 (8 x 4): wall pieces on the square beyond a West wall (side 0) or a North
wall (side 1), each carrying that wall edge's collision (collideW / collideN: a door behind one
opens, nobody steps off):
   0-15  solid-fronted balconies s (SOLIDS) at 8 s + 4 side + piece (balconies.PIECES: mid, start,
         end, single), a concrete slab 0.9 m out:
           pw_panel   dark brown solid infill panels between slim black steel posts, a steel top
                      rail; the end returns open but for the rail (reference 02, 03)
           pw_brick   a buff brick upstand 1.0 m high with a concrete coping, returns in brick
  16-19  Juliet guards at a door's foot (full height French door): 16 + 2 j + side, j black, iron
  20-23  (empty)
  24-31  deck access d (DECKS) at 24 + 8 d + 4 side + piece, piece (DECK_PIECES):
           mid        the walkway: a concrete deck slab 1.0 m out, a white solid parapet 1.0 m (04)
           mid_top    the same under its roof: a thin flat canopy slab on slim steel posts
           stair      a stair at the run's end: a landing, a flight up to the storey over it,
                      its white parapet and a steel handrail
           stair_top  the top landing under the canopy

roofs_flat_uk_01 (8 x 1): flat-roof felt, a floor tile (Build's FlatTop, a style's `flat_tops`), 8
variants (lap seams along x, some damp or weathered): dark grey mineral felt, no slab grid; its lip is the
style's fascia (wall_trim cornice_white). Each slot takes vanilla's floors_exterior_street_01_16's
properties and depth.

fixtures_flats_yard_uk_01 (8 x 3): a council block's drying green and bin store:
   0-7   a drying line on galvanised T-posts (three lines on the T's arms), one square a piece:
         along x 0 post_W, 1 post_E, 2 lines, 3 lines_washing; along y 4 post_N, 5 post_S, 6 lines,
         7 lines_washing
   8-19  a brick bin store 1.4 m high, a flat concrete slab roof, a pair of slatted timber doors a
         bay (a dustbin store, 1993: galvanised bins inside), its doors facing S, E, N, W at
         8 + 3 f + piece (start, mid, end along the run: west to east, north to south); solid
  20-23  a Eurobin (a 1100 litre galvanised wheeled bin, domed lid), its front S, E, N, W
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roof_porch as RP  # noqa: E402

W, F, PX, WALL = RP.W, RP.F, RP.PX, RP.WALL
ORDER = RP.ORDER
DOOR_SHEET = "doors_balcony_uk_01"
BAL_SHEET = "fixtures_balconies_uk_02"
YARD_SHEET = "fixtures_flats_yard_uk_01"
FELT_SHEET = "roofs_flat_uk_01"
SHEETS = (DOOR_SHEET, BAL_SHEET, YARD_SHEET, FELT_SHEET)
FELT_SIZE = 8

DOORS = ("french_upvc", "french_timber", "balcony_pw", "communal_glazed", "flat_green", "french_stained")
DOOR_STATES = ("closed_W", "closed_N", "open_W", "open_N")
SOLIDS = ("pw_panel", "pw_brick")
PIECES = ("mid", "start", "end", "single")
JULIETS = ("black", "iron")
DECKS = ("pw_deck",)
DECK_PIECES = ("mid", "mid_top", "stair", "stair_top")
SOLID, DOOR_JULIET, DECK = 0, 16, 24
BAL_SIZE, DOOR_SIZE, YARD_SIZE = 32, 4 * len(DOORS), 24
FACINGS = ("S", "E", "N", "W")

DOOR_W, DOOR_H, DOOR_T, DOOR_A0 = 0.80, 2.35, 0.045, 0.10        # vanilla's door leaf (street_objects)
GLASS = (82, 98, 106)
UPVC = (236, 236, 232)
TIMBER_WHITE = (230, 228, 220)
GREEN_PW = (30, 70, 56)              # 01: balcony doors ~2,49,40 (dark green), lifted to read at 1x
GREEN_FLAT = (38, 84, 64)
ALU = (178, 182, 184)                # 10: aluminium ~187,192,198
CONCRETE = (190, 188, 180)
SLAB_PW = (128, 120, 112)            # a council balcony slab's weathered edge (02: ~84,77,74 in shade)
STAINED = (74, 52, 38)               # dark-stained hardwood (housing_kit.STAINED)
PANEL_BROWN = (78, 64, 52)           # 02: solid infill ~68,57,47 in shade
STEEL_DARK = (40, 40, 42)
PARAPET = (196, 200, 202)            # 04: the deck's white parapet ~178,185,191 (in light)
BUFF = (164, 130, 94)                # 01-02: buff brick ~147,114,83 lit (review: as the wall kit's, not pinker)
GALV = (150, 154, 150)
SLAT = (104, 74, 52)                 # stained timber doors


def _rng(seed):
    return np.random.default_rng(seed)


def _flat(rgb, h=4, w=4, rng=None, sigma=0.0):
    t = np.zeros((h, w, 4))
    t[..., :3] = rgb
    if rng is not None and sigma:
        t[..., :3] += rng.normal(0, sigma, (h, w, 1))
    t[..., 3] = 255
    return t


def _brick(w_m, h_m, rgb=BUFF, seed=3):
    t = RP._brick_tex(w_m, h_m, rgb, seed)
    t[..., :3] = np.where(t[..., :3] == 168, np.array(rgb) * 0.86, t[..., :3])    # a darker joint on buff
    return t


# ==== doors ========================================================================================

def _sheen(h, w):
    yy = np.arange(h)[:, None]
    return np.clip(0.2 + 0.6 * np.exp(-(((np.arange(w)[None] + 0.7 * yy) % 36 - 12) / 5.0) ** 2), 0, 1)


def door_face(kind) -> np.ndarray:
    """The leaf's face, rows from its top (64 px a metre): DOOR_W x DOOR_H."""
    h, w = round(DOOR_H * PX), round(DOOR_W * PX)
    t = np.zeros((h, w, 4))
    t[..., 3] = 255
    sh = _sheen(h, w)[..., None]
    glass = np.array(GLASS) * (1 - 0.3 * sh) + np.array((214, 226, 230)) * 0.3 * sh

    def fill(y0, y1, x0, x1, rgb):
        t[max(0, y0):min(h, y1), max(0, x0):min(w, x1), :3] = rgb

    def pane(y0, y1, x0, x1):
        t[y0:y1, x0:x1, :3] = glass[y0:y1, x0:x1]
        t[y0:y0 + 1, x0:x1, :3] *= 0.7                          # the pane's shadowed head
    if kind in ("french_upvc", "french_timber", "french_stained"):
        fr = np.array({"french_upvc": UPVC, "french_timber": TIMBER_WHITE}.get(kind, STAINED))
        fill(0, h, 0, w, fr)
        mid = w // 2
        foot = h - round((0.55 if kind == "french_timber" else 0.42) * PX)    # the solid panel's top
        for x0, x1 in ((4, mid - 2), (mid + 2, w - 4)):
            pane(5, foot - 3, x0, x1)
            # the foot panel: an inset line
            fill(foot + 3, h - 5, x0 + 2, x0 + 3, fr * 0.84)
            fill(foot + 3, h - 5, x1 - 3, x1 - 2, fr * 1.03)
            fill(foot + 3, foot + 4, x0 + 2, x1 - 2, fr * 0.84)
            fill(h - 6, h - 5, x0 + 2, x1 - 2, fr * 1.03)
            if kind == "french_timber":                       # glazing bars: 2 across, 4 down a leaf
                cx = (x0 + x1) // 2
                fill(5, foot - 3, cx, cx + 1, fr)
                for k in range(1, 4):
                    y = 5 + round(k * (foot - 8) / 4)
                    fill(y, y + 1, x0, x1, fr)
        fill(0, h, mid - 2, mid + 2, fr * 0.9)                 # the meeting stiles
        fill(round(1.0 * PX) - 3, round(1.0 * PX) + 2, mid + 3, mid + 5, (150, 150, 146))    # the handle
        fill(0, 2, 0, w, fr * 1.06)
    elif kind == "balcony_pw":
        fr = np.array(GREEN_PW)
        fill(0, h, 0, w, fr)
        foot = h - round(0.9 * PX)
        pane(5, foot - 3, 5, w - 5)
        y = 5 + (foot - 8) // 2
        fill(y, y + 2, 5, w - 5, fr)                          # one glazing bar across
        fill(foot + 4, h - 6, 6, w - 6, fr * 1.12)            # the panel, a little proud
        fill(foot + 4, foot + 5, 6, w - 6, fr * 0.7)
        fill(foot - 8, foot, w - 9, w - 6, (196, 190, 160))   # a brass lever
    elif kind == "communal_glazed":
        fr = np.array(ALU)
        fill(0, h, 0, w, fr)
        kick = h - round(0.28 * PX)
        pane(4, kick - 2, 5, w - 5)
        for yy in range(8, kick - 4, 6):                      # wired glass
            t[yy, 5:w - 5, :3] = t[yy, 5:w - 5, :3] * 0.85 + 30
        for xx in range(9, w - 6, 6):
            t[4:kick - 2, xx, :3] = t[4:kick - 2, xx, :3] * 0.85 + 30
        y = h - round(1.05 * PX)
        fill(y - 3, y + 3, 5, w - 5, fr * 0.78)               # the push rail
        fill(y - 3, y - 2, 5, w - 5, fr * 1.05)
        fill(kick, h - 2, 3, w - 3, fr * 0.92)                # the kick plate
        fill(0, h, 0, 2, fr * 0.8)
    else:                                                     # flat_green
        fr = np.array(GREEN_FLAT)
        fill(0, h, 0, w, fr)
        for x0 in (round(0.18 * w), round(0.60 * w)):          # two tall narrow glazed slots
            pane(round(0.15 * PX), round(1.25 * PX), x0, x0 + 7)
            t[round(0.15 * PX):round(1.25 * PX), x0:x0 + 7, :3] = t[round(0.15 * PX):round(1.25 * PX), x0:x0 + 7, :3] * 0.7 + 60   # (review: lighter)
        fill(round(1.05 * PX), round(1.05 * PX) + 4, round(0.3 * w), round(0.7 * w), (60, 62, 60))   # letter plate
        fill(round(0.07 * PX), round(0.07 * PX) + 8, w // 2 - 3, w // 2 + 3, (226, 222, 210))      # its number
        fill(round(1.0 * PX), round(1.0 * PX) + 4, w - 9, w - 6, (196, 190, 160))
        fill(h - round(0.2 * PX), h - 1, 0, w, fr * 0.85)     # a kicked foot
    t[:, :1, :3] *= 0.85
    t[:, -1:, :3] *= 0.85
    return t


def door_piece(kind, state):
    face = door_face(kind)
    edge = tuple(np.array(face[face.shape[0] // 2, 1, :3]))
    north = state.endswith("N")
    sc = RP.Scene(north)
    if state.startswith("closed"):
        o0 = 0.0015
        sc.quad((o0 + DOOR_T, DOOR_A0, DOOR_H), (0, DOOR_W, 0), (0, 0, -DOOR_H), face)
        sc.quad((o0, DOOR_A0 + DOOR_W, DOOR_H), (DOOR_T, 0, 0), (0, 0, -DOOR_H), _flat(edge))
        sc.quad((o0, DOOR_A0, DOOR_H), (DOOR_T, 0, 0), (0, DOOR_W, 0), _flat(edge))
    else:                                       # swung 90 degrees into the square about its hinge
        o0, a0 = 0.024, DOOR_A0
        sc.quad((o0, a0 + DOOR_T, DOOR_H), (DOOR_W, 0, 0), (0, 0, -DOOR_H), face[:, ::-1])
        sc.quad((o0 + DOOR_W, a0, DOOR_H), (0, DOOR_T, 0), (0, 0, -DOOR_H), _flat(edge))
        sc.quad((o0, a0, DOOR_H), (DOOR_W, 0, 0), (0, DOOR_T, 0), _flat(edge))
    return sc.render(0, True, True)


# ==== solid balconies, door-height Juliets, decks ==================================================

def solid_piece(kind, side, piece):
    out, thick = 0.90, 0.16
    rng = _rng(41 + SOLIDS.index(kind))
    sc = RP.Scene(bool(side))
    end0 = piece in ("start", "single")
    end1 = piece in ("end", "single")
    a0 = 0.08 if end0 else 0.0
    a1 = 0.95 if end1 else 1.0
    edge = _flat(SLAB_PW, 10, 64, rng, 3.0)          # (review: the photos' slab edge reads dark, ~84,77,74)
    edge[0, :, :3] *= 1.10
    edge[-1, :, :3] *= 0.78
    sc.box(WALL, out, a0, a1, -thick, 0.0, edge, top=tuple(np.array(SLAB_PW) * 0.8))
    top = 1.0
    if kind == "pw_panel":
        n = max(1, round((a1 - a0) * PX))
        panel = _flat(PANEL_BROWN, round(0.86 * PX), n, rng, 2.5)
        panel[::9, :, :3] *= 0.9                               # boarded infill's joints (03)
        panel[:2, :, :3] *= 1.15
        sc.box(out - 0.05, out - 0.03, a0, a1, 0.06, 0.92, panel, top=PANEL_BROWN)
        for a in [a0 + 0.02] * end0 + [a1 - 0.02] * end1 + [0.5]:      # slim black steel posts
            sc.box(out - 0.05, out - 0.01, a - 0.015, a + 0.015, 0.0, top, STEEL_DARK)
        sc.box(out - 0.06, out - 0.01, a0, a1, top - 0.08, top, STEEL_DARK)   # the top rail
        for a, on in ((a0 + 0.01, end0), (a1 - 0.01, end1)):          # returns: a rail back to the wall
            if on:
                sc.box(WALL, out, a - 0.012, a + 0.012, top - 0.05, top, STEEL_DARK)
                sc.box(WALL, out, a - 0.012, a + 0.012, 0.45, 0.48, STEEL_DARK)
    else:                                                             # pw_brick: a buff brick upstand
        sc.quad((out, a0, top - 0.06), (0, a1 - a0, 0), (0, 0, -(top - 0.06)), _brick(a1 - a0, top - 0.06), light=1.0)
        sc.quad((out - 0.10, a0, top - 0.06), (0.10, 0, 0), (0, a1 - a0, 0), _flat(BUFF), light=None)
        sc.box(out - 0.12, out + 0.02, a0, a1, top - 0.06, top, (196, 194, 186), top=(208, 206, 198))   # coping
        for a, on in ((a0, end0), (a1 - 0.10, end1)):
            if on:
                sc.quad((WALL, a + 0.10, top - 0.06), (out - WALL, 0, 0), (0, 0, -(top - 0.06)),
                        _brick(out - WALL, top - 0.06, seed=5))
                sc.box(WALL, out, a, a + 0.10, top - 0.06, top, (196, 194, 186), top=(208, 206, 198))
    return sc.render(0, True, True)


def door_juliet_piece(j, side):
    """A Juliet guard across a French door's foot: the door's width, 1.05 m high, 0.15 m out."""
    import balconies as B
    sc = RP.Scene(bool(side))
    a0, a1 = DOOR_A0 - 0.04, DOOR_A0 + DOOR_W + 0.04
    h, o = 1.0, WALL + 0.10          # (review: its foot at the door's sill, not below it)
    col = B.IRON if j == 1 else (40, 40, 42)
    z0 = 0.08
    front = B.bars_tex(a1 - a0, h - z0, col, 0.10 if j == 0 else 0.09, scroll=j == 1, seed=11 + j)
    sc.quad((o, a0, h), (0, a1 - a0, 0), (0, 0, -(h - z0)), front, light=1.0)
    for a in (a0, a1):
        sc.box(WALL, o + 0.02, a - 0.012, a + 0.012, h - 0.03, h + 0.01, col)
        sc.box(WALL, o + 0.02, a - 0.012, a + 0.012, z0 + 0.04, z0 + 0.07, col)
        sc.box(o - 0.02, o + 0.02, a - 0.015, a + 0.015, z0, h, col)
    sc.box(o - 0.02, o + 0.02, a0, a1, h - 0.03, h + 0.01, col)
    return sc.render(0, True, True)


def deck_piece(kind, side, piece):
    rng = _rng(61 + 4 * side + DECK_PIECES.index(piece))
    sc = RP.Scene(bool(side))
    out, thick, top = 0.97, 0.20, 1.0
    edge = _flat(CONCRETE, 12, 64, rng, 3.0)
    edge[0, :, :3] *= 1.10
    edge[-1, :, :3] *= 0.78
    sc.box(WALL, out, 0.0, 1.0, -thick, 0.0, edge, top=tuple(np.array(CONCRETE) * 0.74))
    par = _flat(PARAPET, round(top * PX), 64, rng, 2.0)
    par[:, ::21, :3] *= 0.9                                    # the panels' joints
    par[:3, :, :3] *= 1.05
    par[-4:, :, :3] *= 0.8                                     # a damp foot
    if piece.startswith("stair") and piece != "stair_top":
        # a flight up along the wall to the storey over this: treads seen over the parapet
        # (a concrete flight: each step a block, its soffit stepping with it; rising away from the
        # camera along the wall, so its treads and risers show over the parapet)
        steps = 10
        for k in range(steps):
            a = 0.92 - k * 0.082
            z = (k + 1) * 3.0 / steps
            sc.box(0.22, out - 0.06, a - 0.082, a, max(0.0, z - 0.55), z, (170, 168, 160), top=(204, 202, 194))
            sc.box(out - 0.09, out - 0.06, a - 0.082, a, z + 0.84, z + 0.88, STEEL_DARK)   # the handrail
        sc.box(out - 0.09, out - 0.06, 0.08, 0.11, 1.0, 3.9, STEEL_DARK)                    # its top post
    if piece == "stair":
        # (review: a solid parapet at the stair's foot read as a stray block) a steel tube railing
        for a in (0.05, 0.5, 0.95):
            sc.box(out - 0.05, out - 0.02, a - 0.015, a + 0.015, 0.0, top, STEEL_DARK)
        for z in (top, 0.5):
            sc.box(out - 0.05, out - 0.02, 0.0, 1.0, z - 0.03, z, STEEL_DARK)
    else:
        sc.quad((out, 0.0, top), (0, 1.0, 0), (0, 0, -top), par, light=1.0)
        sc.box(out - 0.10, out + 0.01, 0.0, 1.0, top - 0.05, top, (210, 212, 212), top=(220, 222, 222))   # coping
    if piece.endswith("_top"):
        # the roof over the top walkway: a thin flat canopy slab, a white fascia, a slim post
        ch = 2.82
        fas = _flat((226, 228, 226), 10, 64, rng, 2.0)
        fas[-2:, :, :3] *= 0.8
        sc.box(WALL, out + 0.03, 0.0, 1.0, ch, ch + 0.16, fas, top=(120, 118, 114))
        if piece == "stair_top":     # (review: no post down the walkway, across the flats' doors)
            sc.box(out - 0.06, out - 0.02, 0.92, 0.96, top, ch, STEEL_DARK)
    return sc.render(0, True, True)


# ==== the drying green and the bin store ===========================================================

def tpost_piece(axis, piece, washing=False):
    """A drying line on T-posts along `axis` ("x": east-west; "y": north-south) through the square's
    middle: a galvanised post 1.9 m with a T arm 0.9 m across, three lines on the arm's ends and
    middle; piece "start" (the post at the middle, lines leaving towards +axis), "end", "lines"."""
    sc = RP.Scene(axis == "x")       # wall terms: along = the line's axis, out = across it
    post, arm = 1.9, 0.9
    c = 0.5
    rng = _rng(71 + (axis == "y"))
    if piece in ("start", "end"):
        sc.box(c - 0.03, c + 0.03, c - 0.03, c + 0.03, 0.0, post, GALV)
        sc.box(c - arm / 2, c + arm / 2, c - 0.025, c + 0.025, post - 0.05, post, GALV)
        sc.box(c - 0.05, c + 0.05, c - 0.05, c + 0.05, 0.0, 0.04, (150, 148, 140))     # its concrete foot
    a0, a1 = {"start": (c, 1.0), "end": (0.0, c), "lines": (0.0, 1.0)}[piece]
    for o in (c - arm / 2 + 0.03, c, c + arm / 2 - 0.03):
        sc.box(o - 0.006, o + 0.006, a0, a1, post - 0.045, post - 0.03, (206, 208, 206))     # taut line
    if washing and piece == "lines":
        # (review: muted 1993 colours, sizes varied, not a cluster of flags)
        items = [(c - arm / 2 + 0.03, 0.04, 0.62, (226, 224, 214), 0.90),     # a sheet
                 (c - arm / 2 + 0.03, 0.72, 0.20, (150, 160, 170), 0.30),     # a grey sock pair
                 (c, 0.12, 0.36, (150, 172, 196), 0.58),                       # a pale blue shirt
                 (c, 0.58, 0.30, (214, 200, 170), 0.44),                       # a cream towel
                 (c + arm / 2 - 0.03, 0.30, 0.26, (168, 140, 150), 0.36)]      # a faded pink tea towel
        for o, a, w, rgb, h in items:
            cloth = _flat(rgb, 12, 12, rng, 4.0)
            cloth[:, ::5, :3] *= 0.88
            sc.quad((o, a, post - 0.10), (0, w, 0), (0, 0, -h), cloth)
            sc.quad((o - 0.004, a, post - 0.10), (0, w, 0), (0, 0, -h), cloth * np.array((0.85, 0.85, 0.85, 1)))
    return sc.render(0, True, True)


def binstore_piece(facing, piece):
    """One bay of a brick bin store along a run (west-east for S / N facings, north-south for E /
    W), its doors on the `facing` side: 0.9 m deep, 1.4 m high, a flat slab roof, a pair of slatted
    timber doors between brick piers."""
    north = facing in ("S", "N")          # wall terms: along the run; out across it, +out = S or E
    sc = RP.Scene(north)
    front = facing in ("S", "E")
    o0, o1, h = 0.06, 0.94, 1.4
    a0 = 0.04 if piece == "start" else 0.0
    a1 = 0.96 if piece == "end" else 1.0
    rng = _rng(81 + FACINGS.index(facing))
    if front:
        # the doors' face at o1: piers at the bay's ends, two slatted doors between
        sc.quad((o1, a0, h), (0, a1 - a0, 0), (0, 0, -h), _brick(a1 - a0, h, seed=7), light=None)
        slats = _flat(SLAT, round(1.18 * PX), round(0.76 * PX), rng, 4.0)
        slats[::4, :, :3] *= 0.72
        slats[:, slats.shape[1] // 2 - 1:slats.shape[1] // 2 + 1, :3] *= 0.6        # the doors' meeting line
        slats[round(0.55 * PX):round(0.55 * PX) + 3, 4:9, :3] = (40, 40, 40)          # a hasp
        sc.quad((o1 + 0.005, 0.12, 1.22), (0, 0.76, 0), (0, 0, -1.18), slats, light=None)
    else:
        # seen from behind: a plain brick back wall
        sc.quad((o1, a0, h), (0, a1 - a0, 0), (0, 0, -h), _brick(a1 - a0, h, seed=9), light=None)
    if piece == "end" or piece == "single":
        sc.quad((o0, a1, h), (o1 - o0, 0, 0), (0, 0, -h), _brick(o1 - o0, h, seed=11), light=None)
    sc.box(o0 - 0.03, o1 + 0.04, a0 - (0.03 if piece == "start" else 0), a1 + (0.03 if piece == "end" else 0),
           h, h + 0.10, (176, 174, 166), top=(160, 158, 150))
    return sc.render(0, True, True)


def eurobin_piece(facing):
    """A 1100 litre Eurobin, galvanised, on four castors: 0.9 x 0.8 m (cut to the square), 1.2 m to
    its domed lid's crown; its front (the lid's lip and the handles) towards `facing`."""
    rng = _rng(91 + FACINGS.index(facing))
    north = facing in ("S", "N")          # wall terms: out = towards S (or E), along the bin's width
    sc = RP.Scene(north)
    o0, o1, a0, a1 = 0.10, 0.90, 0.05, 0.95
    body = _flat(GALV, 40, 40, rng, 6.0)
    body[:, ::7, :3] *= 0.9                                   # vertical streaks of wear
    body[::13, :, :3] *= 0.86                                 # its pressed ribs
    z0, z1 = 0.16, 1.02
    sc.box(o0, o1, a0, a1, z0, z1, body, top=(140, 144, 140))
    lid = _flat((128, 132, 128), 8, 40, rng, 4.0)
    for k in range(4):                                         # the domed lid, stepped
        d = 0.04 * k
        sc.box(o0 + d, o1 - d, a0 + 0.02, a1 - 0.02, z1 + 0.05 * k, z1 + 0.05 * (k + 1), lid,
               top=(150, 154, 150))
    lip = o1 if facing in ("S", "E") else o0 - 0.03
    sc.box(lip, lip + 0.03, a0 + 0.1, a1 - 0.1, z1 - 0.12, z1 - 0.04, (110, 112, 110))   # the handle bar
    for a in (a0 + 0.08, a1 - 0.08):
        for o in (o0 + 0.08, o1 - 0.08):
            sc.box(o - 0.04, o + 0.04, a - 0.04, a + 0.04, 0.0, z0, (36, 36, 38))      # castors
    return sc.render(0, True, True)


# ==== flat-roof felt =================================================================================

FELT = (62, 64, 68)                  # charcoal mineral felt (review: darker, it read as tarmac at 70)


def felt_piece(k):
    """A flat roof's top (Build's FlatTop tiles, a style's `flat_tops`): charcoal mineral-surfaced
    felt, a fine chipping speckle, a faint lap seam along x across the square's middle (a roll a
    square), a damp patch or a lighter weathered area by variant. No slab grid (the borrowed tar
    tile read as paving)."""
    rng = _rng(101 + k)
    n = 64
    tex = np.zeros((n, n, 4))
    base = np.array(FELT, float) * rng.uniform(0.97, 1.03)
    tex[..., :3] = base + rng.normal(0, 4.0, (n, n, 1))
    speck = rng.random((n, n)) < 0.08
    tex[speck, :3] *= rng.uniform(1.12, 1.25)                # the mineral chippings catch the light
    yy, xx = np.mgrid[0:n, 0:n]
    blot = np.exp(-(((xx - rng.uniform(10, 54)) / 14) ** 2 + ((yy - rng.uniform(10, 54)) / 10) ** 2))
    tex[..., :3] *= (1 - 0.12 * blot[..., None] * (k % 4 >= 2))   # a damp patch or a repair on some
    if k % 4 == 1:
        tex[..., :3] *= (1 + 0.08 * blot[..., None])                    # a weathered, lighter area
    # (review: every lap one way, a roll a square, so the seams run as long parallel strips; never
    # across, which would bring the grid back)
    seam = n // 2
    tex[seam, :, :3] *= 0.80
    tex[seam + 1, :, :3] *= 1.06
    tex[..., 3] = 255
    sc = RP.Scene(False)
    # (a hair past the square, so no dark seam at its edges makes a grid across the roof)
    sc.wquad((-0.02, -0.02, 0), (1.04, 0, 0), (0, 1.04, 0), tex, light=RP.TOP)
    return sc.render(0, True, True)


# ==== sheets =======================================================================================

def door_tiles() -> list:
    return [door_piece(k, s) for k in DOORS for s in DOOR_STATES]


def bal_tiles() -> list:
    out = [None] * BAL_SIZE
    for s, kind in enumerate(SOLIDS):
        for side in (0, 1):
            for p, piece in enumerate(PIECES):
                out[SOLID + 8 * s + 4 * side + p] = solid_piece(kind, side, piece)
    for j in range(len(JULIETS)):
        for side in (0, 1):
            out[DOOR_JULIET + 2 * j + side] = door_juliet_piece(j, side)
    for d, kind in enumerate(DECKS):
        for side in (0, 1):
            for p, piece in enumerate(DECK_PIECES):
                out[DECK + 8 * d + 4 * side + p] = deck_piece(kind, side, piece)
    return out


def yard_tiles() -> list:
    out = [None] * YARD_SIZE
    for i, axis in enumerate("xy"):
        out[4 * i + 0] = tpost_piece(axis, "start")
        out[4 * i + 1] = tpost_piece(axis, "end")
        out[4 * i + 2] = tpost_piece(axis, "lines")
        out[4 * i + 3] = tpost_piece(axis, "lines", washing=True)
    for f, facing in enumerate(FACINGS):
        for p, piece in enumerate(("start", "mid", "end")):
            out[8 + 3 * f + p] = binstore_piece(facing, piece)
        out[20 + f] = eurobin_piece(facing)
    return out


def door_slots() -> list:
    return [f"fixtures_doors_01_{i}" for i in range(4)] * len(DOORS)


def bal_slots() -> list:
    """Each piece the collision of its wall edge (side 0 a West wall: collideW; 1 North: collideN)."""
    out = [None] * BAL_SIZE
    for i in range(BAL_SIZE):
        if 20 <= i < 24:
            continue
        side = (i // 4) % 2 if (i < 16 or i >= 24) else i % 2
        out[i] = {"props": [["collideW" if side == 0 else "collideN", ""]]}
    return out


def yard_slots() -> list:
    out = [None] * YARD_SIZE
    for i in range(8, 20):
        out[i] = {"props": [["solid", ""], ["CustomName", "Bin Store"], ["BlocksPlacement", ""]]}
    for i in range(20, 24):
        out[i] = {"props": [["solidtrans", ""], ["CustomName", "Eurobin"], ["container", "bin"],
                            ["ContainerCapacity", "50"], ["BlocksPlacement", ""]]}
    return out


def felt_tiles() -> list:
    return [felt_piece(k) for k in range(FELT_SIZE)]


def write(out_dir: str | None) -> dict:
    from sheet_paths import sheet_file
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)

    def path(fname):
        if out_dir is None:
            return sheet_file(fname)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, fname)
    made = {}
    for sheet, tiles, slots, depth in ((DOOR_SHEET, door_tiles(), door_slots(), False),
                                       (BAL_SHEET, bal_tiles(), bal_slots(), True),
                                       (YARD_SHEET, yard_tiles(), yard_slots(), True),
                                       # a floor: vanilla's tar roof top's properties and depth
                                       (FELT_SHEET, felt_tiles(), ["floors_exterior_street_01_16"] * FELT_SIZE, False)):
        F.write_sheet(path(sheet + ".png"), [p[0] if p is not None else blank for p in tiles])
        if depth:      # (the doors take vanilla's door depth pictures, by their slots)
            F.write_sheet(path(f"DEPTH_{sheet}.png"), [blank if p is None else RP._depth_of(*p) for p in tiles])
        with open(path(sheet + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(slots, f)
        made[sheet] = tiles
        print("wrote", sheet, len(tiles), "slots")
    if out_dir is None:
        have = json.load(open(ORDER, encoding="utf-8"))
        for s in SHEETS:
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
