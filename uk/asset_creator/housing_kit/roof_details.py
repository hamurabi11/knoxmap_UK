"""Roof and eaves details for KnoxMap UK houses (external details batch ED2, 2026-11-16).

    python roof_details.py [--out DIR] [--build]   (KnoxMap's Python)

Three sheets, drawn with roof_porch.py's Scene (planes in metres on their square, walls.py's
camera: x = 63 + 64 (wx - wy), y = 192 + 32 (wx + wy) - 64 z; a storey 3 m; every pixel's depth
into the DEPTH_ sheet):

roofs_crest_uk_01 - crested ridge tiles and terracotta finials (Victorian slate roofs, some
    Edwardian), laid by Build (knoxbuild/tbx.py `_ed2_lay_crest`) on each square of a ridge the
    camera sees, on the roof's floor (Roof2), a finial at a ridge end that is an outside gable
    (RoofTop). Kind c (CREST_KINDS) at CREST_BLOCK c:
      +0..10   a ridge along x (PeakWE, Peak30WE) at height h (CREST_HEIGHTS)
      +11..21  a ridge along y (PeakNS, Peak30NS)
      +22..32  a finial at the west end of an x ridge (the square's west edge)
      +33..43  ... at its east end;  +44..54 the north end of a y ridge;  +55..65 its south end
      +72 + s  the part of slot s over the square's tile (a level up), empty if none
    CREST_HEIGHTS h: 0-2 a 45-degree ridge of depth One, Two, Three (its square's north / west
    edge, 1-3 m up), 3-5 depth Point5, OnePoint5, TwoPoint5 (the square's middle, 0.5-2.5 m),
    6-10 a 30-degree ridge of k = 1..5 rows a side (the middle, 0.5 k + 0.25 m).
fixtures_chimneys_uk_01 - chimney stacks (chimneys package, 2026-11-17): vanilla's one-square stack
    drawn again in the walls' brick colours, slot k = STACK_NAMES[k]; the pots below sit on it.
fixtures_chimney_pots_uk_01 - chimney pots on vanilla's one-square stack (fixtures_fireplaces_01
    64-70, its rim 2.66 m up), in place of its pair (72, 73), on the stack's Furniture2:
      slot 16 c + 8 w + 2 (n - 1) + o: colour c (POT_COLOURS: buff, red, grey), w 1 with cowls,
      n pots (1-4) in a row along x (o 0) or y (o 1), on a mortar flaunching.
trims_eaves_uk_01 - eaves courses on brick fronts (Georgian and Victorian), on the top storey's
    wall under each eave the camera sees (the gutter's square: tbx.py `_ed2_lay_eaves`): kind e
    (EAVES_KINDS) at 8 e: + 2 p + side, p 0 a run, 1 its end (the end face at the square's
    east / south end), 2 a run's square with a tall window (the course stops either side of
    its opening), 3 the same at the run's end; side 0 a West wall, 1 a North wall.

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the reference photos
(asset_creator/reference/housing_periods: red crested ridges and finials - victorian
06_polychrome; stacks of 2-4 pots - victorian 01_terrace, roof_details 04/05_chimney; brick
dentil and corbel courses, white dentils under the white eaves cornice - georgian 05_stock_brick).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roof_porch as RP  # noqa: E402

F, W = RP.F, RP.W
Scene, flat = RP.Scene, RP.flat
WALL = RP.WALL
ORDER = RP.ORDER
CREST_SHEET, POT_SHEET, EAVES_SHEET = "roofs_crest_uk_01", "fixtures_chimney_pots_uk_01", "trims_eaves_uk_01"


def _noise(h, w, rgb, amp=0.05, seed=1, alpha=255):
    rng = np.random.default_rng(seed)
    tex = np.zeros((h, w, 4))
    tex[..., :3] = np.array(rgb, float) * (1 + rng.normal(0, amp, (h, w, 1)))
    tex[..., 3] = alpha
    return tex


def box(sc, x0, x1, y0, y1, z0, z1, rgb):
    """A world box (Scene with north=False takes (out, along) as (x, y)): the faces seen."""
    sc.box(x0, x1, y0, y1, z0, z1, rgb)


def frustum(sc, cx, cy, z0, z1, r0, r1, rgb, n=14, tex=None):
    """A round pot's side (r0 at z0 to r1 at z1) as n faces, each lit by its own normal."""
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p0 = (cx + r0 * math.cos(a0), cy + r0 * math.sin(a0), z0)
        p1 = (cx + r0 * math.cos(a1), cy + r0 * math.sin(a1), z0)
        q0 = (cx + r1 * math.cos(a0), cy + r1 * math.sin(a0), z1)
        a = np.subtract(p1, p0)
        b = np.subtract(q0, p0)
        sc.wquad(p0, a * 1.06, b, tex if tex is not None else flat(rgb))


def disc(sc, cx, cy, z, r, rgb, hole=None, hole_rgb=(34, 28, 26)):
    """A flat disc (a pot's top, a cowl's hood) as a square with a round alpha; `hole`: a dark
    middle of that radius (a pot's open flue)."""
    n = 24
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    rr = np.sqrt(xx ** 2 + yy ** 2)
    tex = np.zeros((n, n, 4))
    tex[..., :3] = rgb
    tex[..., 3] = np.where(rr <= 1.0, 255, 0)
    if hole:
        tex[rr <= hole / r, :3] = hole_rgb
    sc.wquad((cx - r, cy - r, z), (2 * r, 0, 0), (0, 2 * r, 0), tex, W.TOP_LIGHT)


def lathe(sc, cx, cy, z0, profile, rgb, n=14):
    """A turned shape: `profile` [(height, radius), ...] up from z0, the side face by face and
    the top a disc."""
    z = z0
    for (h0, r0), (h1, r1) in zip(profile, profile[1:]):
        if h1 > h0:
            frustum(sc, cx, cy, z0 + h0, z0 + h1, r0, r1, rgb, n)
        z = z0 + h1
    if profile[-1][1] > 0.004:
        disc(sc, cx, cy, z, profile[-1][1], tuple(c * 1.05 for c in rgb))


# ==== crested ridges and finials ================================================================

CREST_KINDS = {"red": (142, 70, 52), "dark": (66, 64, 74)}        # terracotta; blue-black Staffordshire
CREST_NAMES = list(CREST_KINDS)
CREST_BLOCK, CREST_UP = 144, 72
# (z of the ridge, its place across the square (0 the north / west edge, 0.5 the middle), the
# slope's fall a metre out from the ridge)
CREST_HEIGHTS = ([(1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0), (0.5, 0.5, 1.0), (1.5, 0.5, 1.0),
                  (2.5, 0.5, 1.0)] + [(0.5 * k + 0.25, 0.5, 0.5) for k in range(1, 6)])
NH = len(CREST_HEIGHTS)
LIFT = 0.025                 # the ridge tiles' underside over the slope's plane
ROLL_W = 0.10                # each side of the ridge, down the slope (horizontal)
FIN_H = 0.22                 # the cresting's height over the roll
FIN_REPS = 3                 # ridge tiles a square (~0.33 m)
CREST_REPS = 2               # cresting units a square


def _crest_tex(rgb, h=20, w=60):
    """The pierced cresting along a square (rows down, columns along): in each unit a
    fleur-like tip between two shoulders, a round piercing under it; joins in phase."""
    u = ((np.arange(w) + 0.5) / w * CREST_REPS) % 1.0
    v = (np.arange(h) + 0.5) / h                       # 0 at the top
    uu, vv = np.meshgrid(u, v)
    d = np.abs(uu - 0.5) * 2                           # 0 at the unit's middle, 1 at its ends
    tip = 0.0 + 1.4 * d                                # the spear tip in the middle
    lobe = 0.20 + 2.6 * (d - 0.62) ** 2                # a round lobe either side
    top = np.minimum(np.minimum(tip, lobe), 0.50)
    keep = vv >= top
    hole = ((uu - 0.5) * 3.4) ** 2 + ((vv - 0.62) * 4.6) ** 2 < 0.13   # big enough to read at 1x
    hole |= (((d - 0.64) * 4.2) ** 2 + ((vv - 0.58) * 6.0) ** 2) < 0.10
    keep &= ~hole
    keep |= vv > 0.84                                  # the base strip
    tex = np.zeros((h, w, 4))
    tex[..., :3] = rgb
    tex[..., 3] = np.where(keep, 255, 0)
    above = np.vstack([np.zeros((1, w), bool), keep[:-1]])
    tex[keep & ~above, :3] = np.array(rgb) * 1.12      # the lit top edge
    tex[keep & ~np.vstack([keep[1:], np.ones((1, w), bool)]), :3] = np.array(rgb) * 0.7
    return tex


def _roll_tex(rgb, h=8, w=48):
    """A ridge tile's face down the slope: joints three a square, the lower edge darker."""
    tex = _noise(h, w, rgb, 0.04, seed=11)
    tex[:, [round(w * k / FIN_REPS) % w for k in range(FIN_REPS)], :3] *= 0.66
    tex[-1, :, :3] *= 0.6
    return tex


def crest_scene(rgb, h: int, along_y: bool) -> Scene:
    z, c, fall = CREST_HEIGHTS[h]
    sc = Scene()

    def P(s, t, zz):            # s along the ridge, t across it (+ toward the camera), z up
        return (c + t, s, zz) if along_y else (s, c + t, zz)

    def V(s, t, zz):
        return (t, s, zz) if along_y else (s, t, zz)
    roll = _roll_tex(rgb)
    # the ridge tiles: their two halves down the slopes (the far one is edge-on at 45 degrees)
    for side in (1, -1):
        sc.wquad(P(0, 0, z + LIFT + 0.03), V(1, 0, 0), V(0, side * ROLL_W, -ROLL_W * fall - 0.03), roll)
    # the roll along the top
    rr = 0.035
    o, a = P(0, -rr, z + LIFT + 0.03), V(1, 0, 0)
    sc.wquad(P(0, -rr, z + LIFT + 0.065), a, V(0, 2 * rr, 0), flat(tuple(x * 1.0 for x in rgb)), W.TOP_LIGHT)
    sc.wquad(P(0, rr, z + LIFT + 0.065), a, V(0, 0, -0.04), flat(rgb))
    del o
    # the cresting: a pierced fin on the roll, in the ridge's plane
    sc.wquad(P(0, 0, z + LIFT + 0.06 + FIN_H), V(1, 0, 0), V(0, 0, -FIN_H), _crest_tex(rgb))
    return sc


def finial_scene(rgb, h: int, along_y: bool, end: int) -> Scene:
    """A terracotta finial at a ridge's end (`end` 0 the west / north edge of the square, 1 the
    east / south): a ridge-end block, a turned stem, a ball and a spike."""
    z, c, _fall = CREST_HEIGHTS[h]
    sc = Scene()
    s = 0.07 if end == 0 else 0.93
    cx, cy = (c, s) if along_y else (s, c)
    zb = z + LIFT + 0.03
    box(sc, cx - 0.06, cx + 0.06, cy - 0.06, cy + 0.06, zb - 0.02, zb + 0.06, tuple(x * 0.95 for x in rgb))
    lathe(sc, cx, cy, zb + 0.06, [(0.0, 0.045), (0.03, 0.03), (0.10, 0.028), (0.12, 0.05), (0.14, 0.05),
                                   (0.15, 0.03), (0.17, 0.055), (0.21, 0.068), (0.25, 0.055), (0.27, 0.025),
                                   (0.36, 0.006)], rgb)
    return sc


def _needs_up(sc: Scene) -> bool:
    """Whether a scene reaches above its tile's top (y < 0): then a level-up part too."""
    for o, a, b, *_ in sc.ops:
        for p in (o, o + a, o + b, o + a + b):
            if RP.proj(p)[1] < 1.0:
                return True
    return False


def _split(sc: Scene):
    """(the tile on the square's level, the part above 3 m a level up or None)."""
    main = sc.render()
    if not _needs_up(sc):
        return main, None
    up = sc.render(shift=(0.0, 0.0, -3.0), zmin=0.0)
    return main, (up if (up[0][..., 3] > 0).sum() > 4 else None)


def crest_tiles() -> list:
    tiles = [None] * (CREST_BLOCK * len(CREST_NAMES))
    for k, name in enumerate(CREST_NAMES):
        rgb, base = CREST_KINDS[name], CREST_BLOCK * k
        for h in range(NH):
            slots = [(crest_scene(rgb, h, False), h), (crest_scene(rgb, h, True), NH + h),
                     (finial_scene(rgb, h, False, 0), 2 * NH + h), (finial_scene(rgb, h, False, 1), 3 * NH + h),
                     (finial_scene(rgb, h, True, 0), 4 * NH + h), (finial_scene(rgb, h, True, 1), 5 * NH + h)]
            for sc, slot in slots:
                main, up = _split(sc)
                tiles[base + slot] = main
                tiles[base + CREST_UP + slot] = up
    return tiles


# ==== chimney pots ==============================================================================

STACK_TOP = 2.66                     # vanilla's stack (fixtures_fireplaces_01 64-70): its rim, m
POT_COLOURS = {"buff": (190, 160, 114), "red": (176, 90, 60), "grey": (126, 126, 124)}
POT_NAMES = list(POT_COLOURS)
MORTAR = (122, 117, 109)
COWL = (58, 58, 62)                  # a black / galvanised-gone-dark cowl
# a pot's turned profile by colour: [(height, radius)] - red the tall tapered Victorian pot with a
# rolled rim, buff a roll-top "cannon", grey a plain short pot
PROFILES = {"red": [(0.0, 0.10), (0.03, 0.105), (0.05, 0.096), (0.33, 0.074), (0.35, 0.086), (0.39, 0.086),
                    (0.40, 0.072)],
            "buff": [(0.0, 0.095), (0.04, 0.10), (0.06, 0.092), (0.29, 0.086), (0.31, 0.104), (0.35, 0.104),
                     (0.36, 0.08)],
            "grey": [(0.0, 0.118), (0.02, 0.118), (0.24, 0.104), (0.26, 0.114), (0.29, 0.114), (0.295, 0.085)]}
HEIGHT_STEP = (0.0, -0.035, 0.015, -0.02)     # a row's pots not quite the same


def _flaunching(sc):
    """The mortar slab over the stack's open top, sloping up to the pots."""
    # out to the coping's inner edge, over vanilla's open flue (its brick rim left showing)
    i0, i1, z0, z1 = 0.105, 0.28, STACK_TOP + 0.006, STACK_TOP + 0.05
    sc.wquad((i1, i1, z1), (1 - 2 * i1, 0, 0), (0, 1 - 2 * i1, 0), _noise(8, 8, MORTAR, 0.05, 3), W.TOP_LIGHT)
    sc.wquad((i0, 1 - i0, z0), (1 - 2 * i0, 0, 0), (0, -(i1 - i0), z1 - z0), _noise(8, 8, MORTAR, 0.05, 4))
    sc.wquad((1 - i0, i0, z0), (0, 1 - 2 * i0, 0), (-(i1 - i0), 0, z1 - z0), _noise(8, 8, MORTAR, 0.05, 5))
    sc.wquad((i0, i0, z0), (1 - 2 * i0, 0, 0), (0, i1 - i0, z1 - z0), _noise(8, 8, MORTAR, 0.05, 6))      # the back
    sc.wquad((i0, i0, z0), (0, 1 - 2 * i0, 0), (i1 - i0, 0, z1 - z0), _noise(8, 8, MORTAR, 0.05, 7))      # slopes


def pot_scene(colour: str, n: int, cowl: bool, along_y: bool) -> Scene:
    sc = Scene()
    _flaunching(sc)
    rgb = POT_COLOURS[colour]
    scale = 1.0 if n <= 2 else 0.9 if n == 3 else 0.8
    sp = 0.25 if n <= 2 else 0.21 if n == 3 else 0.175
    for i in range(n):
        t = 0.5 + (i - (n - 1) / 2) * sp
        cx, cy = (0.5, t) if along_y else (t, 0.5)
        prof = [(h * (1 + HEIGHT_STEP[i] / 0.4), r * scale) for h, r in PROFILES[colour]]
        z0 = STACK_TOP + 0.04
        lathe(sc, cx, cy, z0, prof[:-1], rgb)
        top = z0 + prof[-2][0]
        disc(sc, cx, cy, top + 0.001, prof[-2][1], tuple(c * 1.06 for c in rgb), hole=prof[-1][1])
        if cowl and i % 2 == 0:
            r = prof[-2][1]
            lathe(sc, cx, cy, top, [(0.0, r * 0.55), (0.06, r * 0.55), (0.065, r * 1.25), (0.09, r * 1.15),
                                    (0.12, r * 0.25), (0.125, 0.0)], COWL)
    return sc


def pot_tiles() -> list:
    tiles = [None] * (16 * len(POT_NAMES))
    for c, colour in enumerate(POT_NAMES):
        for w in (0, 1):
            for n in range(1, 5):
                for o in (0, 1):
                    tiles[16 * c + 8 * w + 2 * (n - 1) + o] = pot_scene(colour, n, bool(w), bool(o)).render()
    return tiles


# ==== chimney stacks ============================================================================
# (chimneys package, 2026-11-17: vanilla's stacks, fixtures_fireplaces_01 64-70, were a pink-red
# brick that read pink against the browner clay roof and the walls' brick.) Vanilla's one-square
# stack drawn again (its size: 0.94 m square, its rim 2.66 m up, so the pots sit on it as on
# vanilla's) in the walls' own brick colours: a palette style names its stack (`chimney`), the
# stack of its wall's brick, or the warm stock brick where the walls are not brick (render,
# roughcast, tile hanging, timber, flint). Each stack: stretcher bond, each brick its own tone,
# a few burnt; an oversailing course under the top; the top a brick rim round the flue.
# Look: roof_details 04/05_chimney, victorian 01_terrace, edwardian 04_tile_hung.

STACK_SHEET = "fixtures_chimneys_uk_01"
STACK_LIKE = "fixtures_fireplaces_01_64"        # the vanilla piece each stack stands in for
# kind: (brick, mortar), the brick as the walls' kits' lit (north) face reads it
STACK_KINDS = {
    # (review 2026-11-17: darker and redder than the walls' lit faces at first, so a stack sits at or
    # just over its wall's brick; a warm mid-grey mortar, not a pale grid)
    "stock": ((148, 96, 72), (150, 142, 128)),         # warm orange-brown stock brick (render, tile-hung...)
    "flemish": ((140, 86, 64), (152, 144, 130)),       # walls_house_uk_01_brick_flemish / chequer: Flemish bond
    "red_edw": ((140, 86, 66), (150, 142, 128)),       # walls_house_uk_02_brick_red_edw
    "orange": ((160, 98, 64), (154, 146, 130)),        # walls_house_uk_02_brick_orange_80s (Bedford Park)
    "red_50s": ((152, 98, 74), (148, 140, 128)),       # walls_house_uk_02_brick_red_50s
    "red_poly": ((146, 74, 56), (152, 144, 130)),      # walls_house_uk_02_brick_red_poly
    "red_iwc": ((164, 104, 80), (150, 142, 130)),      # walls_house_uk_02_brick_red_iwc
    "fletton": ((152, 98, 76), (148, 142, 132)),       # walls_house_uk_02_brick_fletton (review: not salmon)
    "rustic": ((116, 76, 58), (128, 120, 110)),        # walls_house_uk_02_brick_rustic_30s
}
STACK_NAMES = list(STACK_KINDS)
STACK_LO, STACK_HI = 0.11, 0.89                 # the shaft (vanilla's: about 0.78 m square)
# the capping: two oversailing courses up to the rim, (z0, z1, inset): vanilla's wider cap, its rim
# 0.03-0.97 round the flue (0.105 in: the pots' flaunching covers it)
STACK_CAP = ((2.505, 2.58, 0.07), (2.58, STACK_TOP, 0.03))


def _brick_face(rgb, mortar, w_m, h_m, seed, phase=0, flemish=False, lit=True):
    """A face of brick, 64 px a metre, its top row the face's top: courses 5 px (0.078 m), half
    bond; stretchers 14 px (0.22 m), or in Flemish bond stretcher and header (7 px) by turns, a
    quarter of the headers burnt darker (a Georgian front's pattern); a 1 px joint under and after
    each brick; each brick its own tone (+-11%, 5% overburnt), soot over the top fifth."""
    rng = np.random.default_rng(seed)
    h, w = max(5, round(h_m * 64)), max(4, round(w_m * 64))
    tex = np.zeros((h, w, 4))
    tex[..., 3] = 255
    base, mort = np.array(rgb, float), np.array(mortar, float)
    units = (14, 7) if flemish else (14,)
    for r0 in range(0, h, 5):
        c0 = -((7 * ((r0 // 5) % 2) + phase) % 14) - (4 if flemish and (r0 // 5) % 2 else 0)
        k = 0
        while c0 < w:
            u = units[k % len(units)]
            tone = base * (0.74 if rng.random() < 0.05 else rng.uniform(0.89, 1.11)) * rng.uniform(0.97, 1.03, 3)
            if u == 7 and rng.random() < 0.25:
                tone = base * 0.72 * np.array([0.96, 0.98, 1.06])     # a burnt header, a little blue-grey
            a, b = max(c0, 0), min(c0 + u, w)
            if a < b:
                tex[r0:r0 + 5, a:b, :3] = tone
                if lit:
                    tex[r0, a:b, :3] *= 1.05                      # each course's lit top edge
                if 0 <= c0 + u - 1 < w:
                    tex[r0:r0 + 5, c0 + u - 1, :3] = mort
            c0 += u
            k += 1
        tex[min(r0 + 4, h - 1), :, :3] = mort
    tex[..., :3] *= 1 + rng.normal(0, 0.025, (h, w, 1))
    soot = np.clip(1 - np.linspace(0, 1, h) / 0.2, 0, 1)[:, None, None] * 0.1   # soot over the top fifth
    tex[..., :3] *= 1 - soot
    return tex


def stack_scene(kind: str) -> Scene:
    rgb, mortar = STACK_KINDS[kind]
    sc = Scene()
    seed = 11 + STACK_NAMES.index(kind)
    parts = [(0.0, STACK_CAP[0][0], STACK_LO)] + list(STACK_CAP)
    for k, (z0, z1, a) in enumerate(parts):
        b, h = 1 - a, z1 - z0
        # the south face (along x at y = b) and the east face (along y at x = b)
        fl, lit = kind == "flemish", k == 0              # the oversail courses: plain, no lit edge (review)
        sc.wquad((a, b, z1), (b - a, 0, 0), (0, 0, -h), _brick_face(rgb, mortar, b - a, h, seed + k, 0, fl, lit))
        sc.wquad((b, b, z1), (0, -(b - a), 0), (0, 0, -h), _brick_face(rgb, mortar, b - a, h, seed + 50 + k, 5, fl, lit))
        if k + 1 < len(parts):                                # the course over it oversails: its shadow
            sc.wquad((a, b + 0.001, z1), (b - a, 0, 0), (0, 0, -0.02), flat((0, 0, 0), a=100), 1.0, "soft")
            sc.wquad((b + 0.001, b, z1), (0, -(b - a), 0), (0, 0, -0.02), flat((0, 0, 0), a=100), 1.0, "soft")
    # the top: a brick rim round a cement flaunching (flat, filled to the rim's inner edge; the pots'
    # own flaunching goes over it), a 1 px shade along its two far edges
    a, i0, n = STACK_CAP[-1][2], 0.105, 48
    rim = _noise(n, n, tuple(c * 0.86 for c in rgb), 0.07, seed + 3)
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    e = (i0 - a) / (1 - 2 * a)
    inner = (xx > e) & (xx < 1 - e) & (yy > e) & (yy < 1 - e)
    rim[inner, :3] = np.array((140, 138, 132)) * (1 + np.random.default_rng(seed).normal(0, 0.03, (inner.sum(), 1)))
    far = inner & ((xx < e + 1.5 / n) | (yy < e + 1.5 / n))
    rim[far, :3] *= 0.8
    sc.wquad((a, a, STACK_TOP + 0.002), (1 - 2 * a, 0, 0), (0, 1 - 2 * a, 0), rim, W.TOP_LIGHT)
    return sc


def stack_tiles() -> list:
    return [stack_scene(k).render() for k in STACK_NAMES]


# ==== eaves courses =============================================================================

EAVES_KINDS = ("dentil_red", "dentil_buff", "dentil_white", "corbel_red", "corbel_buff")
BRICK = {"red": ((156, 88, 64), (176, 164, 146)), "buff": ((198, 168, 118), (184, 176, 160))}
PAINT = (236, 234, 226)
COURSE = 0.075                       # a brick course (with its joint)
TOP_Z = 2.86                         # the course's top: under a bare gutter's lip, below what it hides


def _course_tex(rgb, mortar, w_m, unit=0.225, seed=2, header=False):
    """One course of brick along w_m metres, 64 px a metre: bricks `unit` long, a joint under."""
    h, w = max(3, round(COURSE * 64)), max(2, round(w_m * 64))
    rng = np.random.default_rng(seed)
    tex = np.zeros((h, w, 4))
    tex[..., 3] = 255
    step = max(2, round((0.11 if header else unit) * 64))
    for c0 in range(0, w, step):
        tex[:, c0:c0 + step, :3] = np.array(rgb) * rng.uniform(0.88, 1.08)
        tex[:, c0, :3] = mortar
    tex[-1, :, :3] = mortar
    return tex


class Course:
    """An eaves course's boxes in wall terms along a square (`cut`: the opening's span along
    the wall where a tall window rises into it; `end`: the run ends at this square's far end)."""

    def __init__(self, north: bool, cut=None, end=False):
        self.sc, self.cut, self.end = Scene(north), cut, end

    def spans(self):
        if not self.cut:
            return [(0.0, 1.0, self.end)]
        a0, a1 = self.cut
        return [(0.0, a0, True), (a1, 1.0, self.end)]

    def layer(self, o, z0, z1, rgb, mortar=None, header=False, seed=1, every=None, width=None):
        """A course from the wall's face out to `o` between z0 and z1, its front in brick (or
        painted); `every`/`width`: a dentil row - blocks `width` long each `every` metres."""
        for a0, a1, end in self.spans():
            blocks = [(a0, a1)]
            if every:
                blocks = []
                n = round(1 / every)
                for k in range(n):
                    b0 = k * every + (every - width) / 2
                    b0, b1 = max(a0, b0), min(a1, b0 + width)
                    if b1 - b0 > 0.02:
                        blocks.append((b0, b1))
            for b0, b1 in blocks:
                full = b1 - b0
                front = _course_tex(rgb, mortar, full, seed=seed, header=header) if mortar else \
                    _noise(4, max(2, round(full * 32)), rgb, 0.02, seed)
                self.sc.quad((o, b0, z1), (0, full, 0), (0, 0, -(z1 - z0)), front)
                self.sc.quad((WALL, b0, z1), (o - WALL, 0, 0), (0, full, 0), flat(tuple(c * 1.02 for c in rgb)),
                             W.TOP_LIGHT * 0.9)
                if every or (end and b1 == a1) or b1 < a1:
                    self.sc.quad((WALL, b1, z1), (o - WALL, 0, 0), (0, 0, -(z1 - z0)), flat(rgb))

    def shadow(self, z1, depth, o, alpha=95):
        """The shadow a projecting course casts on the wall (and what is under it)."""
        for a0, a1, _end in self.spans():
            self.sc.quad((WALL + 0.004, a0, z1), (0, a1 - a0, 0), (0, 0, -depth), flat((0, 0, 0), a=alpha), 1.0,
                         kind="soft")
        del o


def eaves_scene(kind: str, north: bool, cut=None, end=False) -> Scene:
    c = Course(north, cut, end)
    t = TOP_Z
    if kind.startswith("dentil_") and kind != "dentil_white":
        rgb, mortar = BRICK[kind.split("_")[1]]
        lit = tuple(min(255, x * (1.08 if "red" in kind else 1.2)) for x in rgb)
        c.layer(WALL + 0.08, t - COURSE, t, lit, mortar, seed=3)                       # oversailing course
        c.shadow(t - COURSE, COURSE, WALL + 0.08, 150 if "red" in kind else 175)       # dark between the dentils
        c.layer(WALL + 0.06, t - 2 * COURSE, t - COURSE, lit, mortar, header=True, seed=5,
                every=0.25, width=0.12)                                               # the dentils
        c.layer(WALL + 0.03, t - 3 * COURSE, t - 2 * COURSE, rgb, mortar, seed=7)      # a plain course under
        c.shadow(t - 2 * COURSE, 0.05, WALL + 0.06)
    elif kind.startswith("corbel_"):
        rgb, mortar = BRICK[kind.split("_")[1]]
        for k, o in enumerate((0.075, 0.05, 0.025)):
            c.layer(WALL + o, t - (k + 1) * COURSE, t - k * COURSE, rgb, mortar, seed=3 + 2 * k)
            c.shadow(t - (k + 1) * COURSE, 0.03 + 0.01 * k, WALL + o)
    else:                                                    # dentil_white: under a white cornice
        # (trim_kit's cornice fills 2.70-3.0 m: the dentils hang under it, clear of it whatever
        # order the two are drawn in)
        c.layer(WALL + 0.10, 2.66, 2.705, PAINT, seed=2)                                # a bed mould, up to it
        c.shadow(2.66, 0.075, WALL + 0.10, 150)                                         # dark between the dentils
        c.layer(WALL + 0.08, 2.585, 2.66, tuple(x * 0.97 for x in PAINT), seed=4, every=0.125, width=0.0625)
        c.shadow(2.585, 0.03, WALL + 0.08)
    return c.sc


def _window_cut(side: int):
    """The tall window's opening (window_dress.hole, shape 9) along the wall, in metres, with a
    few px of reveal either side."""
    import window_dress as WD
    u0, u1, _vt, _vb = WD.hole(9, side)
    return (max(0.0, u0 / 64 - 0.04), min(1.0, u1 / 64 + 0.04))


def eaves_tiles() -> list:
    tiles = []
    for kind in EAVES_KINDS:
        for p in range(4):
            for side in (0, 1):
                cut = _window_cut(side) if p >= 2 else None
                tiles.append(eaves_scene(kind, side == 1, cut, end=p % 2 == 1).render())
    return tiles


# ==== writing ===================================================================================

def write(out_dir: str | None) -> dict:
    """Every sheet: to `out_dir` (a staging folder), or with None into Tile_creator's
    build/sheets and the pack order (appended at its end)."""
    from sheet_paths import sheet_file
    made = {}
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    for name, pairs in ((CREST_SHEET, crest_tiles()), (POT_SHEET, pot_tiles()), (EAVES_SHEET, eaves_tiles()),
                        (STACK_SHEET, stack_tiles())):
        tiles = [p[0] if p is not None else None for p in pairs]
        depths = [RP._depth_of(*p) if p is not None else None for p in pairs]

        def path(fname):
            if out_dir is None:
                return sheet_file(fname)
            os.makedirs(out_dir, exist_ok=True)
            return os.path.join(out_dir, fname)
        F.write_sheet(path(name + ".png"), [t if t is not None else blank for t in tiles])
        F.write_sheet(path(f"DEPTH_{name}.png"), [d if d is not None else blank for d in depths])
        with open(path(name + ".slots.json"), "w", encoding="utf-8") as f:
            # (a stack takes vanilla's stack's properties and depth picture: it is that piece drawn again)
            json.dump([STACK_LIKE if name == STACK_SHEET else None] * len(tiles), f)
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
