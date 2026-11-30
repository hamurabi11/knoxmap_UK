"""Doorsteps and fronts for KnoxMap UK houses (BACKLOG H1, first batch, 2026-11-17).

    python h1_fronts.py [--out DIR] [--build]   (KnoxMap's Python)

The small things a house's front has, laid by Build in the front garden beside the front path
(knoxbuild/fronts_uk.py), drawn as ed34_details.py draws the doorsteps: planes in metres on their
square with a depth test (roof_porch.py's Scene: walls.py's camera), each pixel's depth into the
DEPTH_ sheet. One sheet, doorsteps_uk_02 (8 x 6):

   0-7   a coir doormat on the top of h steps (0-3), on a West (side 0: the door faces east) or a
         North wall's door (side 1: faces south): 2 h + side. (No steps: vanilla's door mat,
         floors_rugs_01_56-59, is laid instead; slots 0, 1 stay for a flat step of ours.)
   8-23  a pot on the top step, in its corner by the door's near jamb: 8 + 8 k + 2 h + side,
         k 0 a clipped box ball in a terracotta pot, 1 red geraniums in one
  24-31  a pot on the ground beside the door, against the wall: 24 + 4 k + 2 hand + side (hand 0:
         the square before the door along the wall, the pot at its door end; 1: the square after)
  32-35  empty (a blue recycling bin was drawn here first; dropped 2026-11-17: the map is 1993, the
         front bins are the back gardens' - a galvanised dustbin or a charcoal wheelie bin,
         garden_uk_01 4 and 8-11)
  36-39  a bicycle leaning on the wall: 36 + 2 v + side (v 0 a grown-up's, maroon; 1 a child's, blue)
  40-42  a railing gate's brick pier (walls_garden_uk_02_5, uk_railings.py) with an ornament on its
         cap: 40 a stone ball, 41 a stone lion sejant facing south, 42 facing east (laid by
         knoxbuild/fences.py in place of the plain pier at some old houses' gates)

Small things are painted at the game's scale (64 px a metre) as upright cut-outs facing the camera
(a pot, a ball, a lion: `billboard`), the mat and the bicycle as planes. Look: vanilla resolution,
about 2/3 of the way from vanilla's detail to the reference photos (asset_creator/reference/
housing_periods: victorian and edwardian fronts' pots, mats and gate piers; 1980s_90s for the bicycles).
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
ORDER, PREVIEW = RP.ORDER, RP.PREVIEW
SHEET = "doorsteps_uk_02"
RAILING_SHEET, RAILING_PIER = "walls_garden_uk_02", 5

RISE, GOING = 0.15, 0.24             # ed34_details' steps
MAT, POT_STEP, POT_SIDE, BIKE, PIER_ORN = 0, 8, 24, 36, 40       # (32-35 empty)
POTS = ("box_ball", "geraniums")
BIKES = ("maroon", "child_blue")
ORNAMENTS = ("ball", "lion_S", "lion_E")

TERRACOTTA = np.array((178, 92, 58), float)
BOX_GREEN = np.array((54, 84, 44), float)
LEAF = np.array((70, 104, 52), float)
GERANIUM = np.array((206, 40, 44), float)
COIR = np.array((128, 94, 56), float)
STONE = np.array((192, 186, 170), float)
IRON = (34, 34, 36)


def _rng(seed):
    return np.random.default_rng(seed)


# ==== upright cut-outs ===========================================================================
def billboard(sc, foot, tex, kind="solid"):
    """`tex` (rows, columns, RGBA, already lit) standing upright at world point `foot` (its bottom
    middle), facing the camera at 64 px a metre."""
    h, w = tex.shape[:2]
    a = np.array((w / PX / 2, -w / PX / 2, 0.0))          # one screen pixel per texel, across
    o = np.asarray(foot, float) - a / 2 + (0, 0, h / PX)
    sc.wquad(tuple(o), tuple(a), (0, 0, -h / PX), tex, light=1.0, kind=kind)


def _ellipse(h, w, cy, cx, ry, rx):
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1


def _shade_x(t, mask, lo=0.80, hi=1.04):
    """Lit from the south-west (the camera's left), the right side in the east light."""
    w = t.shape[1]
    f = np.linspace(hi, lo, w)[None, :, None]
    t[mask, :3] = np.clip(t[..., :3] * f, 0, 255)[mask]


def pot_tex(k, seed, small=False):
    """A terracotta pot (0.36 m across the rim, 0.30 tall, tapering; `small` 0.28 m, for the top
    step), its plant over it."""
    rng = _rng(seed)
    h, w = 46, 26
    t = np.zeros((h, w, 4))
    top, bot, ph = (18, 13, 15) if small else (23, 17, 19)    # px: rim width, foot width, pot height
    y0 = h - ph
    for y in range(y0, h):
        f = (y - y0) / (ph - 1)
        half = (top + (bot - top) * f) / 2
        xs = slice(int(round(w / 2 - half)), int(round(w / 2 + half)))
        t[y, xs, :3] = TERRACOTTA * (1 + rng.normal(0, 0.03, (t[y, xs].shape[0], 1)))
        t[y, xs, 3] = 255
    t[y0:y0 + 3, 1:-1, :3] = TERRACOTTA * 1.10      # the rolled rim
    t[y0:y0 + 3, 1:-1, 3] = 255
    t[y0 + 3, 2:-2, :3] = TERRACOTTA * 0.80         # its shadow under the rim
    pot = t[..., 3] > 0
    _shade_x(t, pot)
    right = pot & ~np.roll(pot, -1, axis=1)
    t[right, :3] *= 0.72                            # its east edge and its foot outlined (review)
    t[h - 1, :, :3] *= 0.70
    if k == 0:                                       # a clipped box ball, 0.38 m
        r = 9.0 if small else 12.0
        cy, cx = y0 - r + 3 + r / 12, w / 2
        ball = _ellipse(h, w, cy, cx, r, r)
        yy, xx = np.mgrid[0:h, 0:w] + 0.5
        lit = 1.18 - 0.32 * np.clip(((xx - cx + 4) ** 2 + (yy - cy + 5) ** 2) ** 0.5 / (r * 1.6), 0, 1)
        tex = BOX_GREEN * lit[..., None] * (1 + rng.normal(0, 0.09, (h, w, 1)))
        speck = rng.random((h, w)) < 0.10                 # the clipped leaves catching the light
        tex[speck] *= 1.22
        t[ball, :3] = tex[ball]
        t[ball, 3] = 255
        edge = ball & ~_ellipse(h, w, cy, cx, r - 1.2, r - 1.2)
        nick = edge & (rng.random((h, w)) < 0.35)         # a clipped, not a perfect, outline
        t[nick, 3] = 0
    else:                                            # zonal geraniums: a mound of leaves, red heads
        cy, cx = y0 - 3, w / 2
        mound = _ellipse(h, w, cy, cx, 6 if small else 8, 10 if small else 13) & (np.mgrid[0:h, 0:w][0] < y0 + 2)
        tex = LEAF * (1 + rng.normal(0, 0.10, (h, w, 1)))
        t[mound, :3] = tex[mound]
        t[mound, 3] = 255
        _shade_x(t, mound, 0.78, 1.08)
        for _ in range(6):                           # ball heads on stalks over the leaves
            hx, hy = rng.uniform(7 if small else 5, w - (7 if small else 5)), rng.uniform(y0 - 12, y0 - 6)
            head = _ellipse(h, w, hy, hx, 2.6, 2.8)
            t[head, :3] = GERANIUM * rng.uniform(0.85, 1.05)
            t[head, 3] = 255
            t[int(hy) + 2:y0 - 3, int(hx), :3] = LEAF * 0.8
            t[int(hy) + 2:y0 - 3, int(hx), 3] = 255
            t[int(hy) - 1, int(hx) - 1, :3] = np.minimum(GERANIUM * 1.25, 255)
    return t


def ball_tex(seed):
    """A stone ball (0.30 m) on a square neck, as a gate pier's finial."""
    rng = _rng(seed)
    h, w = 30, 22
    t = np.zeros((h, w, 4))
    t[h - 5:h, 3:w - 3, :3] = STONE * 0.92           # the neck (a square base block)
    t[h - 5:h, 3:w - 3, 3] = 255
    t[h - 5, 3:w - 3, :3] = STONE * 1.06
    t[h - 5:h, w // 2:w - 3, :3] *= 0.84             # its east face
    t[h - 1, 3:w - 3, :3] *= 0.7                     # where it meets the cap
    r, cy, cx = 9.6, h - 5 - 9.2, w / 2
    ball = _ellipse(h, w, cy, cx, r, r)
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    d = ((xx - cx + 3.5) ** 2 + (yy - cy + 4) ** 2) ** 0.5 / (r * 1.7)
    lit = 1.16 - 0.42 * np.clip(d, 0, 1)
    tex = STONE * lit[..., None] * (1 + rng.normal(0, 0.025, (h, w, 1)))
    lichen = (rng.random((h, w)) < 0.05) & (yy > cy)
    tex[lichen] = tex[lichen] * 0.7 + np.array((120, 128, 70)) * 0.3
    t[ball, :3] = tex[ball]
    t[ball, 3] = 255
    return t


def lion_tex(east, seed):
    """A stone lion sejant (sitting up) on a block, 0.42 m: haunch, chest and forelegs, a maned
    head turned out; facing south (the camera's left), or east, mirrored."""
    rng = _rng(seed)
    h, w = 36, 30
    t = np.zeros((h, w, 4))
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    parts = []
    parts.append(((yy >= h - 5) & (xx >= 3) & (xx < w - 3), 0.90))                   # the block
    parts.append((_ellipse(h, w, h - 11, w * 0.62, 7.0, 8.0) & (yy < h - 5), 0.96))  # the haunch
    parts.append((_ellipse(h, w, h - 15, w * 0.40, 8.5, 5.5) & (yy < h - 5), 1.02))  # the chest
    parts.append(((((xx >= w * 0.30) & (xx < w * 0.36)) | ((xx >= w * 0.44) & (xx < w * 0.50)))
                  & (yy >= h - 14) & (yy < h - 5), 0.98))                            # forelegs
    parts.append((_ellipse(h, w, h - 25, w * 0.36, 7.5, 7.5), 0.78))                # the mane
    parts.append((_ellipse(h, w, h - 24, w * 0.26, 3.8, 3.6), 1.12))                # the face
    parts.append((_ellipse(h, w, h - 7.5, w * 0.84, 2.5, 3.0) & (yy < h - 5), 0.9))  # the tail's tuft
    for m, f in parts:
        t[m, :3] = STONE * f * (1 + rng.normal(0, 0.03, (int(m.sum()), 1)))
        t[m, 3] = 255
    # the block's top edge lit, the east sides in shade, the mane's curls, the eye and the mouth
    t[h - 5, 3:w - 3, :3] = STONE * 1.06
    t[h - 5:h, int(w * 0.62):w - 3, :3] *= 0.84
    mane = _ellipse(h, w, h - 25, w * 0.36, 7.5, 7.5)
    face = _ellipse(h, w, h - 24, w * 0.26, 3.8, 3.6)
    curls = mane & ~face & (rng.random((h, w)) < 0.22)
    t[curls, :3] *= 0.82
    rim = mane & ~_ellipse(h, w, h - 25, w * 0.36, 6.5, 6.5) & ~face
    t[rim, :3] *= 0.80                                # the mane's dark rim: the head off the chest
    legs = (xx >= w * 0.36) & (xx < w * 0.44) & (yy >= h - 13) & (yy < h - 5)
    t[legs & (t[..., 3] > 0), :3] *= 0.6              # between the forelegs
    for y, x, c in ((h - 25, int(w * 0.22), 0.50), (h - 22, int(w * 0.17), 0.55), (h - 21, int(w * 0.20), 0.58)):
        t[y, x, :3] = STONE * c                       # the eye, the muzzle, the mouth
    lit = 1.10 - 0.35 * (xx / w)
    body = t[..., 3] > 0
    t[body, :3] = np.clip(t[..., :3] * lit[..., None], 0, 255)[body]
    green = body & (yy < h - 20) & (rng.random((h, w)) < 0.06)                       # weathering
    t[green, :3] = t[green, :3] * 0.75 + np.array((96, 110, 64)) * 0.25
    return t[:, ::-1] if east else t


# ==== the mat and the bicycle (planes) ===========================================================
def mat_tex(seed):
    rng = _rng(seed)
    h, w = 20, 30
    t = np.zeros((h, w, 4))
    t[..., :3] = COIR * (1 + rng.normal(0, 0.07, (h, w, 1)))
    t[..., :3] *= (1 + 0.05 * np.sin(np.arange(w) * 2.1))[None, :, None]       # its tufted rows
    t[..., 3] = 255
    for edge in (t[0], t[-1], t[:, 0], t[:, -1]):
        edge[:, :3] *= 0.62                           # the dark bound edge
    return t


def mat_piece(h, side):
    """A coir mat (0.46 x 0.22 m on a step, 0.6 x 0.38 on the ground) before the door."""
    sc = RP.Scene(bool(side))
    z = h * RISE + 0.012                # (clear of the tread: review 2026-11-17)
    deep = 0.22 if h else 0.38
    a0, a1 = (0.21, 0.79) if h else (0.20, 0.80)
    sc.quad((WALL + 0.01, a0, z), (deep, 0, 0), (0, a1 - a0, 0), mat_tex(60 + h))
    return sc.render(0, True, True)


def _pot_place(sc, o, a, z, k, seed, small=False):
    foot = sc.w(o, a, z)
    billboard(sc, foot, pot_tex(k, seed, small))
    n = 12                                            # a soft round shadow under it (review)
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    sh = np.zeros((n, n, 4))
    sh[..., 3] = 60 * np.clip(1 - (xx ** 2 + yy ** 2), 0, 1)
    d = 0.26 if small else 0.32
    sc.quad((o - d / 2, a - d / 2, z + 0.002), (d, 0, 0), (0, d, 0), sh, kind="soft")


def pot_step_piece(k, h, side):
    """A pot on the top tread, in the corner by the door's near jamb (the boot scraper's place:
    Build lays one or the other)."""
    sc = RP.Scene(bool(side))
    _pot_place(sc, WALL + 0.10, 0.08, h * RISE, k, 80 + k, small=True)   # (clear of the door: review)
    return sc.render(0, True, True)


def pot_side_piece(k, hand, side):
    """A pot on the ground beside the door, against the wall, at the door's end of its square."""
    sc = RP.Scene(bool(side))
    _pot_place(sc, WALL + 0.20, 0.78 if hand == 0 else 0.22, 0.0, k, 90 + k)
    return sc.render(0, True, True)


def bike_tex(v, seed):
    """A bicycle side on, 64 px a metre: two wheels, a diamond (or a child's sloping) frame, a
    saddle, the bars, the chainring; columns along, rows down from 0.95 m."""
    rng = _rng(seed)
    L, H = (1.16, 0.95) if v == 0 else (0.98, 0.80)
    w, h = int(L * PX), int(H * PX)
    t = np.zeros((h, w, 4))
    frame = np.array((120, 30, 40) if v == 0 else (40, 86, 170), float)
    wr = 19.0 if v == 0 else 15.5                    # wheel radius px (26", 20")
    rear, front = (wr + 1, h - wr - 1), (w - wr - 2, h - wr - 1)
    yy, xx = np.mgrid[0:h, 0:w] + 0.5

    def line(p, q, col, thick=1.2):
        p, q = np.array(p, float), np.array(q, float)
        d = q - p
        s = np.clip(((xx - p[0]) * d[0] + (yy - p[1]) * d[1]) / (d @ d), 0, 1)
        m = np.hypot(xx - (p[0] + s * d[0]), yy - (p[1] + s * d[1])) <= thick
        t[m, :3] = col
        t[m, 3] = 255

    for cx, cy in (rear, front):
        r = np.hypot(xx - cx, yy - cy)
        for a in np.linspace(0, np.pi, 4, endpoint=False) + 0.4:          # spokes, few (review: shimmer)
            line((cx - wr * np.cos(a), cy - wr * np.sin(a)), (cx + wr * np.cos(a), cy + wr * np.sin(a)),
                 (128, 130, 134), 0.5)
        t[(r > wr - 3.2) & (r <= wr - 1.8), :3] = (176, 178, 182)          # the rim
        t[(r > wr - 3.2) & (r <= wr - 1.8), 3] = 255
        tyre = (r > wr - 1.8) & (r <= wr + 0.6)
        t[tyre, :3] = (30, 30, 32)
        t[tyre, 3] = 255
        t[r < 1.6, :3] = (150, 150, 152)
        t[r < 1.6, 3] = 255
    crank = (rear[0] + (front[0] - rear[0]) * 0.42, rear[1] + 2)
    seat_top = (rear[0] + wr * 0.75, h - (0.86 if v == 0 else 0.66) * PX)
    head = (front[0] - wr * 0.30, h - (0.80 if v == 0 else 0.66) * PX)
    line(rear, crank, frame, 1.4)                                            # chainstay
    line(rear, seat_top, frame, 1.4)                                         # seat stay
    line(crank, seat_top, frame, 1.7)                                        # seat tube
    line(crank, (head[0], head[1] + (5 if v == 0 else 9)), frame, 1.8)       # down tube
    if v == 0:
        line(seat_top, head, frame, 1.6)                                     # top tube
    line(head, front, frame, 1.4)                                            # the fork
    line((head[0] - 1, head[1]), (head[0] - 4, head[1] - 7), (60, 60, 64))   # the stem, the bars
    line((head[0] - 8, head[1] - 7), (head[0] + 1, head[1] - 7), (40, 40, 44), 1.3)
    line(seat_top, (seat_top[0] - 1, seat_top[1] - 5), (150, 150, 154), 0.8)  # the seat post
    s = (yy >= seat_top[1] - 8) & (yy < seat_top[1] - 5) & (xx >= seat_top[0] - 7) & (xx < seat_top[0] + 4)
    t[s, :3] = (28, 28, 30)                                                  # the saddle
    t[s, 3] = 255
    ring = np.hypot(xx - crank[0], yy - crank[1]) <= 4.2
    t[ring, :3] = (120, 122, 126)
    t[ring, 3] = 255
    line(crank, (crank[0] + 4, crank[1] + 5), (40, 40, 42), 0.9)             # a crank and pedal
    if v == 0:                                                               # a mudguard over the rear
        r = np.hypot(xx - rear[0], yy - rear[1])
        g = (r > wr + 1.0) & (r <= wr + 2.2) & (yy < rear[1] - 2) & (xx < rear[0] + wr * 0.6)
        t[g, :3] = (40, 40, 42)
        t[g, 3] = 255
    t[..., :3] *= (1 + rng.normal(0, 0.02, (h, w, 1)))
    return t


def bike_piece(v, side):
    """A bicycle leaning on the wall, side on, its plane 0.16 m out, from the square's north (a
    West wall) or west end."""
    sc = RP.Scene(bool(side))
    tex = bike_tex(v, 120 + v)
    h, w = tex.shape[:2]
    L, H = w / PX, h / PX
    a0 = 0.5 - L / 2
    tex = tex if side == 0 else tex[:, ::-1]       # (the front wheel towards the camera's side)
    sc.quad((WALL + 0.16, a0, H), (0, L, 0), (0, 0, -H), tex, light=1.0)
    sh = np.zeros((6, 40, 4))
    sh[..., 3] = 44
    sc.quad((WALL + 0.06, a0 + 0.05, 0.002), (0.24, 0, 0), (0, L - 0.1, 0), sh, kind="soft")
    return sc.render(0, True, True)


# ==== the pier with an ornament ==================================================================
PIER_TOP = 1.20                       # uk_railings.py: the pier's cap's top (FINIAL, _PH in pack.py)
PIER_MID = 14 / 64 / 2                # uk_railings.LINE: the pier centred on the wall's line


def pier_ornament(n):
    """walls_garden_uk_02's pier with ornament n (ORNAMENTS) on its cap: (tile, depth picture)."""
    from sheet_paths import sheet_file
    pier = F.sheet_tile(sheet_file(RAILING_SHEET + ".png"), RAILING_PIER).copy()
    pdep = F.sheet_tile(sheet_file(f"DEPTH_{RAILING_SHEET}.png"), RAILING_PIER).copy()
    sc = RP.Scene(False)
    foot = (PIER_MID, PIER_MID, PIER_TOP)
    tex = ball_tex(140) if n == 0 else lion_tex(n == 2, 141)
    billboard(sc, foot, tex)
    tile, dep = sc.render(0, True, True)
    odep = RP._depth_of(tile, dep)
    on = tile[..., 3] > 0
    pier[on] = tile[on]
    pdep[on] = odep[on]
    return pier, pdep


# ==== the sheet ==================================================================================
def tiles() -> list:
    """[(tile, depth) or (tile, depth picture, True) or None] for the 48 slots."""
    out = [None] * 48
    for h in range(4):
        for side in (0, 1):
            out[MAT + 2 * h + side] = mat_piece(h, side)
            for k in range(len(POTS)):
                out[POT_STEP + 8 * k + 2 * h + side] = pot_step_piece(k, h, side)
    for k in range(len(POTS)):
        for hand in (0, 1):
            for side in (0, 1):
                out[POT_SIDE + 4 * k + 2 * hand + side] = pot_side_piece(k, hand, side)
    for v in range(len(BIKES)):
        for side in (0, 1):
            out[BIKE + 2 * v + side] = bike_piece(v, side)
    for n in range(len(ORNAMENTS)):
        t, dpic = pier_ornament(n)
        out[PIER_ORN + n] = (t, dpic, True)
    return out


def slots() -> list:
    """The pack's slots: the piers as the plain pier (vanilla's black metal fence post, fencing_01_0);
    the rest decoration (no properties)."""
    out = [None] * 48
    for n in range(len(ORNAMENTS)):
        out[PIER_ORN + n] = {"like": "fencing_01_0", "drop": ["BurntTile", "SnowTile"]}
    return out


def write(out_dir: str | None) -> list:
    from sheet_paths import sheet_file
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    made = tiles()

    def path(fname):
        if out_dir is None:
            return sheet_file(fname)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, fname)
    F.write_sheet(path(SHEET + ".png"), [p[0] if p is not None else blank for p in made])
    F.write_sheet(path(f"DEPTH_{SHEET}.png"),
                  [blank if p is None else p[1] if len(p) == 3 else RP._depth_of(*p) for p in made])
    with open(path(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots(), f)
    print("wrote", SHEET, len(made), "slots")
    if out_dir is None:
        have = json.load(open(ORDER, encoding="utf-8"))
        if SHEET not in have:
            have.append(SHEET)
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
