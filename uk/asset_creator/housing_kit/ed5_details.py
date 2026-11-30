"""Later additions for KnoxMap UK houses (external details ED5, 2026-11-16): burglar alarm boxes,
meter boxes, satellite dishes, hanging baskets, window boxes and 1970s / older garage doors.

    python ed5_details.py [--out DIR] [--build]   (KnoxMap's Python)

The setting is 1993. Two sheets:

wall_details_uk_02 - wall pieces drawn from planes in metres on their square with a depth test
    (roof_porch.py's Scene; every pixel's depth into the DEPTH_ sheet), laid by Build on the walls
    the camera sees (knoxbuild/tbx.py `_ed5_paint`, regional_uk.ed5_style), on a channel of their
    own after the windows (buildtiles ED5_SHEETS): side 0 a West wall (seen from the east), 1 a
    North wall (seen from the south).
      alarm boxes a (ALARMS) at 6 a + 3 side + pos: high on the top storey (its middle 2.3 m up
        the storey), pos 0 centred on its square, 1 and 2 the two halves of one centred on the
        edge between two squares (a front with an even run keeps it on its middle).
      meter boxes m (METERS) at 32 + 2 m + side: low on the ground storey, one square.
      window boxes b (BOXES) at 40 + 6 b + 2 s + side, s the window shape (SHAPES 9, 13, 14:
        window_dress.hole), sat on the window's cill.
      hanging baskets k (BASKETS) at 52 + 2 k + side: on a bracket at the door's head height,
        in the middle of the square beside the door.
      satellite dishes v (DISHES) on a wall at 56 + 2 v + side, high on the top storey; on a
        chimney stack at 60 + 4 v + f, f the way it faces (FACINGS S E N W), drawn on the level
        over the stack (the stack 2.67 m of the 3 m storey: a pole on its top at a back corner,
        as the TV aerial's on its front corner, street_objects.tv_aerial).
garage_doors_uk_02 - more garage doors for the housing styles' garage kits (garages.py's layout:
    a block of 16 a (kit, door) pair, GARAGE_DOORS, appended only; vanilla walls_garage_01's
    properties per slot): 1970s coloured steel up-and-over doors (ribbed brown, a navy
    "cathedral" door, a green "Georgian" one, stained timber chevron boarding) and a pair of
    side-hung timber doors with a row of panes over (painted green or cream, or stained) for
    the older (1950s) garages. Open, a side-hung door leaves the opening clear (no up-and-over
    lip under the head: the game opens every garage door the same way).

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the photos (reference:
asset_creator/reference/housing_periods; Commons/Geograph look-only photos listed in ED5_REFS).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roof_porch as RP  # noqa: E402

W, F, PX, WALL = RP.W, RP.F, RP.PX, RP.WALL
ORDER, PREVIEW = RP.ORDER, RP.PREVIEW
WALL_SHEET, GARAGE_SHEET = "wall_details_uk_02", "garage_doors_uk_02"
SIZE = 72                                  # wall_details_uk_02's slots (9 rows of 8)

# Look-only references (licences recorded; nothing copied)
ED5_REFS = [
    ("Black Horse Inn patio flowers in Nuthurst West Sussex England.jpg", "CC BY-SA 4.0", "hanging baskets, window box"),
    ("Theydon Oak pub at Coopersale Street hamlet, Essex, England 02.jpg", "CC BY-SA 4.0", "hanging baskets"),
    ("Chimney pots and satellite dish, Burgess Road - geograph.org.uk - 991987.jpg", "CC BY-SA 2.0", "dish on a chimney pole"),
    ("Thatch and a Satellite Dish - geograph.org.uk - 5385457.jpg", "CC BY-SA 2.0", "dish on a chimney"),
    ("Satellite dish on a brick wall, Blaenavon - geograph.org.uk - 8390321.jpg", "CC BY-SA 2.0", "dish high on a gable wall"),
    ("Home Intruder Alarm system.JPG", "CC BY-SA 3.0", "alarm box under the eaves"),
    ("Garage Doors - geograph.org.uk - 5244122.jpg", "CC BY-SA 2.0", "up-and-over doors"),
    ("Mine has a blue door - geograph.org.uk - 601839.jpg", "CC BY-SA 2.0", "navy cathedral up-and-over"),
    ("Row of Garages near Singapore Drive - geograph.org.uk - 1729172.jpg", "CC BY-SA 2.0", "ribbed up-and-over"),
    ("Old garage door - geograph.org.uk - 1980182.jpg", "CC BY-SA 2.0", "side-hung boarded doors with panes"),
    # (garages package) asset_creator/reference/lockup_garages/catalogue.json: credits there
    ("Blue Garage Doors - geograph.org.uk - 815482.jpg", "CC BY-SA 2.0", "faded blue up-and-over doors"),
    ("Lock-up garages, Bilton - geograph.org.uk - 1189999.jpg", "CC BY-SA 2.0", "ribbed steel doors"),
    ("Lock-up garages, Rossefield Grove - geograph.org.uk - 6521624.jpg", "CC BY-SA 2.0", "concrete panel lock-ups"),
]

IRON = (36, 36, 38)
CREAM = (228, 222, 202)


def rgba(rgb, h, w, rng, sigma=2.0, a=255.0):
    t = np.zeros((h, w, 4))
    t[..., :3] = np.array(rgb, float) + rng.normal(0, sigma, (h, w, 1))
    t[..., 3] = a
    return t


def shade(t, top=1.08, bottom=0.82, left=1.0, right=0.9):
    """A raised face's edges: its top arris lit, its foot and right end in shadow."""
    t[0, :, :3] *= top
    t[-1, :, :3] *= bottom
    t[:, 0, :3] *= left
    t[:, -1, :3] *= right
    return t


# ==== alarm boxes ================================================================================
ALARMS = ["yellow", "red", "blue", "white", "bell"]
ALARM_Z = 2.30                             # its middle, up the top storey (under the eaves' gutter)
AW, AH, AD = 0.30, 0.25, 0.08              # a bell box: wide, high, deep


def _alarm_face(kind, rng):
    """The box's front, rows down (AH x AW at 64 px a metre): a bevelled lid, the company's name
    on a strip across it, a lens or a light where the kind has one."""
    w, h = int(round(AW * PX)), int(round(AH * PX))
    # (review 2026-11-16: yellow and red muted ~15% beside vanilla's brick)
    body = {"yellow": (214, 182, 66), "red": (172, 52, 46), "blue": (44, 68, 136), "white": (230, 230, 224)}[kind]
    ink = {"yellow": (34, 34, 40), "red": (240, 238, 232), "blue": (240, 238, 232), "white": (40, 64, 150)}[kind]
    t = rgba(body, h, w, rng, 1.6)
    t[1, 1:-1, :3] *= 1.08                                   # the bevel round the front: lit top,
    t[-2, 1:-1, :3] *= 0.86                                  # shadowed foot and right end
    t[1:-1, -2, :3] *= 0.9
    shade(t, 1.12, 0.74, 1.04, 0.8)
    y0 = h // 2 - 2                                          # the name strip
    t[y0:y0 + 4, 3:-3, :3] = np.array(ink, float)
    for x in range(4, w - 4):                                # its letters: body-coloured gaps
        if (x % 3 == 2) or rng.random() < 0.15:
            t[y0 + 1:y0 + 3, x, :3] = np.array(body, float) * 0.96
    if kind == "white":                                      # a blue strobe lens across its foot
        t[h - 6:h - 2, 3:-3, :3] = (44, 74, 168)             # (review: the top lens did not read)
        t[h - 6, 4:-4, :3] = (120, 150, 220)
    else:                                                    # a small amber or white tell-tale
        t[3:5, w - 6:w - 4, :3] = (240, 170, 60) if kind != "yellow" else (200, 60, 40)
    return t


def alarm_scene(kind, centre, side, rng):
    sc = RP.Scene(bool(side))
    a0, a1 = centre - AW / 2, centre + AW / 2
    z0, z1 = ALARM_Z - AH / 2, ALARM_Z + AH / 2
    o0, o1 = WALL + 0.004, WALL + AD
    if kind == "bell":
        # the older bell: a round red gong with a bright boss, on a grey back plate (1960s-70s)
        d = 0.32                                             # (review: a 24 cm gong read as a dot)
        zb = ALARM_Z - 0.12                                  # below the fascia's line
        plate = rgba((150, 150, 146), 14, 14, rng, 1.5)
        shade(plate)
        sc.quad((WALL + 0.012, centre - 0.11, zb + 0.11), (0, 0.22, 0), (0, 0, -0.22), plate)
        n = 20
        yy, xx = np.mgrid[0:n, 0:n] + 0.5
        r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
        g = np.zeros((n, n, 4))
        g[..., :3] = np.array((196, 40, 34), float)[None, None] * (1.12 - 0.3 * np.clip((yy - xx) / n + 0.5, 0, 1))[..., None]
        g[r < 0.30, :3] = (150, 152, 152)                    # the striker's boss, its highlight
        g[(r < 0.16) & (xx < n / 2) & (yy < n / 2), :3] = (226, 228, 228)
        g[(r > 0.86) & (r <= 1), :3] *= 0.78                 # its rim
        g[..., 3] = np.where(r <= 1, 255, 0)
        sc.quad((WALL + 0.06, centre - d / 2, zb + d / 2), (0, d, 0), (0, 0, -d), g)
        sh = np.zeros((n, n, 4))
        sh[..., 3] = np.where(r <= 1, 70, 0)
        sc.quad((WALL + 0.013, centre - d / 2 + 0.02, zb + d / 2 - 0.03), (0, d, 0), (0, 0, -d), sh, kind="soft")
        return sc
    face = _alarm_face(kind, rng)
    sc.quad((o1, a0, z1), (0, AW, 0), (0, 0, -AH), face)
    side_t = rgba(face[..., :3].reshape(-1, 3).mean(0) * 0.82, 16, 6, rng, 1.0)
    sc.quad((o0, a1, z1), (o1 - o0, 0, 0), (0, 0, -AH), side_t)                     # its end
    top_t = rgba(face[..., :3].reshape(-1, 3).mean(0) * 1.06, 6, 16, rng, 1.0)
    sc.quad((o0, a0, z1), (o1 - o0, 0, 0), (0, AW, 0), top_t)                       # its top
    sh = np.zeros((10, 20, 4))                                                     # its shadow down the wall
    sh[..., 3] = np.linspace(80, 10, 10)[:, None]
    sc.quad((WALL + 0.002, a0 + 0.02, z0), (0, AW, 0), (0, 0, -0.06), sh, kind="soft")
    return sc


def alarm_pieces(a, side, seed):
    """(centred, first half, second half) of alarm a on a West (0) or North (1) wall."""
    out = []
    for centre in (0.5, 1.0):
        sc = alarm_scene(ALARMS[a], centre, side, np.random.default_rng(seed))
        if centre == 0.5:
            out.append(sc.render(0, True, True))
        else:
            out.append(sc.render(0, True, False))
            out.append(sc.render(1, False, True))
    return out


# ==== meter boxes ================================================================================
METERS = ["elec", "gas", "pair", "gas_low"]
MW, MH, MD, MZ0 = 0.40, 0.55, 0.18, 0.50     # a wall meter box: wide, high, deep, its foot up the wall


def _meter_face(w, h, label, rng):
    """A cream GRP meter cabinet's door: a recessed edge, a reading window, a triangle-key
    lock, a small label; weathered at the foot."""
    t = rgba(CREAM, h, w, rng, 1.4)
    t[2, 2:-2, :3] *= 0.9                                    # the door's edge
    t[-3, 2:-2, :3] *= 0.92
    t[2:-2, 2, :3] *= 0.9
    t[2:-2, -3, :3] *= 0.9
    shade(t, 1.06, 0.78, 1.02, 0.84)
    wy = int(h * 0.22)
    t[wy:wy + 5, w // 2 - 6:w // 2 + 6, :3] = (60, 70, 76)   # the reading window
    t[wy, w // 2 - 6:w // 2 + 6, :3] = (120, 132, 138)
    t[int(h * 0.55), w - 6, :3] = (60, 60, 60)               # the lock
    ly = int(h * 0.72)
    t[ly:ly + 3, 5:13, :3] = {"elec": (64, 64, 70), "gas": (226, 186, 44)}[label]
    t[-8:, :, :3] *= np.linspace(1.0, 0.88, 8)[:, None, None]   # splashed from the ground
    return t


def meter_scene(kind, side, rng):
    sc = RP.Scene(bool(side))
    if kind == "gas_low":
        # the semi-concealed gas box: a cabinet sunk in the ground against the wall, its door
        # and lid showing (from about 1980)
        # (review: it read as a cool box on the grass - lower, duller, flush to the wall, a
        # contact shadow on the ground round it)
        w, h, d = 0.50, 0.24, 0.20
        a0 = 0.5 - w / 2
        dull = (186, 182, 168)
        sh = np.zeros((6, 32, 4))
        sh[..., 3] = np.linspace(90, 0, 6)[:, None]
        sc.quad((WALL + d, a0 - 0.02, 0.002), (0.10, 0, 0), (0, w + 0.06, 0), np.swapaxes(sh, 0, 1), kind="soft")
        face = rgba(dull, int(h * PX), int(w * PX), rng, 1.4)
        face[2, 2:-2, :3] *= 0.9
        face[2:-2, 2, :3] *= 0.9
        face[2:-2, -3, :3] *= 0.9
        face[int(h * PX * 0.5), int(w * PX) - 6, :3] = (60, 60, 60)
        face[-5:, :, :3] *= 0.86
        shade(face, 1.04, 0.8, 1.0, 0.86)
        sc.box(WALL, WALL + d, a0, a0 + w, -0.02, h, face, top=tuple(np.array(dull) * 0.98))
        lid = rgba(np.array(dull) * 1.02, 12, 32, rng, 1.0)
        lid[:, :, :3] *= np.linspace(0.92, 1.04, 12)[:, None, None]
        sc.quad((WALL, a0, h + 0.002), (d, 0, 0), (0, w, 0), lid)
        return sc
    centres = (0.5,) if kind != "pair" else (0.28, 0.72)
    labels = ("elec",) if kind == "elec" else ("gas",) if kind == "gas" else ("elec", "gas")
    for c, label in zip(centres, labels):
        w = MW if kind != "pair" else 0.38
        a0 = c - w / 2
        face = _meter_face(int(round(w * PX)), int(round(MH * PX)), label, rng)
        sc.box(WALL, WALL + MD, a0, a0 + w, MZ0, MZ0 + MH, face, top=tuple(np.array(CREAM) * 1.03))
        sh = np.zeros((6, 26, 4))
        sh[..., 3] = np.linspace(60, 0, 6)[:, None]
        sc.quad((WALL + 0.002, a0 + 0.03, MZ0), (0, w, 0), (0, 0, -0.08), sh, kind="soft")
    return sc


def meter_piece(m, side, seed):
    return meter_scene(METERS[m], side, np.random.default_rng(seed)).render(0, True, True)


# ==== plants: leaves and flowers on a plane, at 1 texel a pixel ===================================
GREENS = [(52, 92, 46), (70, 116, 54), (92, 138, 64), (40, 72, 40)]


def foliage(h, w, rng, mask, flowers=(), fshare=0.0, trail=None, ivy=False):
    """An RGBA plane of leaves (2-3 px clumps in four greens) inside `mask` (h x w bool), flowers
    (2 px heads, a lighter centre) on `fshare` of the clumps, and trailing stems from `trail`
    (a list of (x, y0, length)) hanging down."""
    t = np.zeros((h, w, 4))
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return t
    # a solid mass first (the plant's shadowed depths), its outline broken a little, so the
    # clumps read as a plant and not as loose pixels (review of the first draw)
    from scipy import ndimage
    rim = mask & ~ndimage.binary_erosion(mask)
    body = mask & ~(rim & (rng.random(mask.shape) < 0.45))
    t[body, :3] = np.array(GREENS[3], float) * 0.92
    t[body, 3] = 255
    n = int(mask.sum() * 0.7)
    pick = rng.integers(0, len(ys), n)
    for k in pick:
        y, x = ys[k], xs[k]
        g = np.array(GREENS[rng.integers(0, 4)], float) * rng.uniform(0.9, 1.1)
        if y < h * 0.35:
            g = g * 1.08                                      # the top of the plant in the light
        for dy, dx in ((0, 0), (0, 1), (1, 0)) if rng.random() < 0.6 else ((0, 0), (1, 1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w:
                t[yy, xx, :3] = g
                t[yy, xx, 3] = 255
    for (x, y0, length) in (trail or ()):
        x = float(x)
        for y in range(int(y0), min(h, int(y0 + length))):
            x += rng.uniform(-0.6, 0.6)
            xi = int(round(x))
            if 0 <= xi < w:
                t[y, xi, :3] = np.array(GREENS[3 if ivy else rng.integers(0, 3)], float)
                t[y, xi, 3] = 255
                if rng.random() < 0.45 and xi + 1 < w:      # a leaf on the stem
                    t[y, xi + 1, :3] = np.array(GREENS[rng.integers(0, 3)], float) * (0.85 if ivy else 1.0)
                    t[y, xi + 1, 3] = 255
            if flowers and not ivy and rng.random() < 0.18 and 0 <= xi < w:
                t[y, xi, :3] = flowers[rng.integers(0, len(flowers))]
    if flowers and fshare:
        on = np.argwhere(t[..., 3] > 0)
        heads = on[rng.random(len(on)) < fshare / 3]          # heads of 2-3 px, in clusters
        for y, x in heads:
            col = np.array(flowers[rng.integers(0, len(flowers))], float)
            for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1), (0, -1), (-1, 0)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w:
                    t[yy, xx, :3] = col * (1.08 if dy == 0 else 0.9)
                    t[yy, xx, 3] = 255
    return t


def mound(h, w, top, base=None):
    """A plant's outline: a rounded mound over the full width at the foot, `top` rows high in the
    middle (rows from its foot up)."""
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    u = (xx / w) * 2 - 1
    height = top * np.sqrt(np.clip(1 - u ** 4, 0, 1))
    return (h - yy) <= height


# ==== window boxes ===============================================================================
SHAPES = (9, 13, 14)
BOXES = {
    # kind: (the trough's front rgb, its trim, flowers, trailing (ivy?))
    "geranium": ((214, 212, 204), (196, 192, 182), [(206, 34, 38), (226, 52, 54), (184, 26, 34)], True),
    "mixed": ((170, 92, 62), (150, 78, 54), [(196, 64, 150), (150, 70, 170), (238, 236, 240), (232, 120, 170)], False),
}
BOX_NAMES = list(BOXES)
BOX_H, BOX_D = 0.13, 0.16                  # the trough: high, out from the wall
LOBELIA = (72, 92, 200)


def _hole(shape, side):
    import window_dress as WD
    return WD.hole(shape, side)


def box_scene(kind, shape, side, rng):
    front_rgb, trim, flowers, ivy = BOXES[kind]
    u0, u1, _vt, vb = _hole(shape, side)
    a0, a1 = (u0 - 3) / PX, (u1 + 3) / PX
    zc = 3 - vb / PX + 0.012                 # on the cill (window_dress: its top at the hole's foot)
    sc = RP.Scene(bool(side))
    o0, o1 = WALL + 0.01, WALL + BOX_D
    w = max(4, int(round((a1 - a0) * PX)))
    hpx = int(round(BOX_H * PX))
    front = rgba(front_rgb, hpx, w, rng, 1.8)
    if kind == "geranium":                   # painted boards: a joint along it, a capping rail
        front[hpx // 2, :, :3] *= 0.9
        front[0:2, :, :3] = np.array(trim, float) * 1.04
    else:                                    # a moulded trough: a rim, a swag band
        front[0:2, :, :3] *= 1.1
        front[hpx // 2:hpx // 2 + 1, :, :3] *= 0.88
    shade(front, 1.06, 0.78, 1.0, 0.86)
    sc.box(o0, o1, a0, a1, zc, zc + BOX_H, front, top=(70, 52, 40))          # top: the soil
    # the plants: a back row over the soil and a front row spilling over the trough's lip
    ph = int(0.22 * PX)
    back = foliage(ph, w, rng, mound(ph, w, ph * 0.95), flowers, 0.10 if kind == "geranium" else 0.08)
    sc.quad((o0 + 0.05, a0, zc + BOX_H + 0.20), (0, a1 - a0, 0), (0, 0, -0.22), back)
    fh = int(0.30 * PX)
    m = mound(fh, w, fh * 0.42)
    m[int(fh * 0.55):] = False
    m[:int(fh * 0.55)] &= mound(int(fh * 0.55), w, fh * 0.42)
    trails = [(x, int(fh * 0.45), rng.integers(4, 11)) for x in range(2, w - 2, 3) if rng.random() < 0.55]
    fr = foliage(fh, w, rng, m, flowers, 0.16 if kind == "geranium" else 0.10, trails, ivy=ivy)
    if kind == "mixed":                      # blue lobelia down the front
        for y, x in np.argwhere(fr[..., 3] > 0):
            if y > fh * 0.4 and rng.random() < 0.35:
                fr[y, x, :3] = LOBELIA
    sc.quad((o1 + 0.012, a0 - 0.01, zc + BOX_H + 0.12), (0, a1 - a0 + 0.02, 0), (0, 0, -0.30), fr)
    sh = np.zeros((5, w, 4))
    sh[..., 3] = np.linspace(80, 0, 5)[:, None]
    sc.quad((WALL + 0.003, a0 + 0.02, zc - 0.002), (0, a1 - a0, 0), (0, 0, -0.08), sh, kind="soft")
    return sc


def box_piece(b, s, side, seed):
    return box_scene(BOX_NAMES[b], SHAPES[s], side, np.random.default_rng(seed)).render(0, True, True)


# ==== hanging baskets ============================================================================
BASKETS = {
    "red": [(214, 36, 48), (232, 70, 120), (196, 28, 90), (240, 240, 236)],
    "pastel": [(156, 84, 186), (236, 234, 242), (226, 128, 182), (120, 70, 160)],
}
BASKET_NAMES = list(BASKETS)
BRACKET_Z, BRACKET_OUT = 2.25, 0.40        # the bracket's arm: up the storey, out from the wall


def basket_scene(kind, side, rng):
    flowers = BASKETS[kind]
    sc = RP.Scene(bool(side))
    a = 0.5
    # the bracket: a back plate, an arm out from the wall, a scrolled brace under it
    sc.box(WALL, WALL + 0.012, a - 0.02, a + 0.02, BRACKET_Z - 0.16, BRACKET_Z + 0.02, IRON)
    sc.box(WALL, WALL + BRACKET_OUT, a - 0.005, a + 0.005, BRACKET_Z - 0.006, BRACKET_Z + 0.006, (62, 62, 64))
    for k in range(1, 8, 2):                              # (review: the brace drew the eye: lighter)                                    # the brace: a quarter circle of short bars
        t0, t1 = k / 8 * math.pi / 2, (k + 1) / 8 * math.pi / 2
        r = 0.15
        o_0, z_0 = WALL + r * math.sin(t0), BRACKET_Z - r * math.cos(t0)
        o_1, z_1 = WALL + r * math.sin(t1), BRACKET_Z - r * math.cos(t1)
        sc.box(min(o_0, o_1), max(o_0, o_1) + 0.01, a - 0.008, a + 0.008, min(z_0, z_1), max(z_0, z_1) + 0.01, IRON)
    sc.box(WALL + BRACKET_OUT - 0.02, WALL + BRACKET_OUT, a - 0.012, a + 0.012, BRACKET_Z - 0.02, BRACKET_Z + 0.03, IRON)
    # the chains, from the arm's end down to the basket's rim
    cx, cz = WALL + BRACKET_OUT - 0.01, BRACKET_Z
    rim = 1.92
    centre = np.array(sc.w(cx, a, 0.0))
    for dx, dy in ((-0.13, 0.0), (0.07, 0.11), (0.07, -0.11)):
        p1 = centre + np.array((dx, dy, 0.0)) * (1 if not side else 1) + np.array((0, 0, rim))
        p0 = centre + np.array((0, 0, cz - 0.01))
        chain = np.zeros((10, 1, 4))
        chain[..., :3] = (70, 70, 72)
        chain[::2, :, :3] = (110, 110, 112)
        chain[..., 3] = 255
        sc.wquad(p0, p1 - p0, np.array((0.012, -0.012, 0.0)), chain, light=1.0)
    # the basket and its plants, as billboards facing the camera (screen-sized texels)
    R = 0.24                                              # the plants' half width
    tw, th = int(round(128 * R)), int(round(0.62 * PX))
    yy, xx = np.mgrid[0:th, 0:tw] + 0.5
    u = (xx / tw) * 2 - 1
    # the bowl: a dark moss-lined wire half sphere, its rim at 1.92, 0.16 deep
    bh = int(0.16 * PX)
    bowl = np.zeros((bh, tw, 4))
    by, bx = np.mgrid[0:bh, 0:tw] + 0.5
    bu = (bx / tw) * 2 - 1
    inside = (by / bh) <= np.sqrt(np.clip(1 - (bu / 0.82) ** 2, 0, 1))
    bowl[inside, :3] = np.array((70, 76, 48), float)
    bowl[inside & ((bx.astype(int) + by.astype(int)) % 4 == 0), :3] = (40, 40, 38)       # the wire
    bowl[inside, :3] *= (1.06 - 0.25 * (by[inside] / bh))[:, None]
    bowl[..., 3] = np.where(inside, 255, 0)
    centre_b = centre + np.array((0, 0, rim))
    left = np.array((-R, R, 0.0)) / 1.0
    sc.wquad(centre_b + left * 0.85 + np.array((0.02, 0.02, 0)), -2 * left * 0.85, np.array((0, 0, -0.16)), bowl, light=1.0)
    # the plants: a ball over the rim and trails down past the bowl
    top_rows = int(0.26 * PX)
    ball = (yy < top_rows + 6) & ((top_rows + 2 - yy) <= top_rows * np.sqrt(np.clip(1 - u ** 2, 0, 1)) + 0.5)
    ball &= (yy > 0)
    trails = [(x, top_rows, rng.integers(10, th - top_rows)) for x in range(1, tw - 1, 2) if abs((x / tw) * 2 - 1) > 0.25
              or rng.random() < 0.3]
    pl = foliage(th, tw, rng, ball, flowers, 0.22, trails)
    for y, x in np.argwhere(pl[..., 3] > 0):              # lit from the right (south faces), shade left
        pl[y, x, :3] *= 0.9 + 0.16 * (x / tw)
    back = pl.copy()
    back[top_rows + 2:] = 0                               # the back of the ball, behind the bowl
    sc.wquad(centre_b + left + np.array((-0.03, -0.03, 0.26)), -2 * left, np.array((0, 0, -0.62)), back, light=1.0)
    front = pl.copy()
    front[:int(top_rows * 0.55)] = 0                      # the front: its lower half and the trails,
    front[top_rows + 2:top_rows + 2 + bh // 2, int(tw * 0.25):int(tw * 0.75)] = 0   # the bowl showing
    sc.wquad(centre_b + left + np.array((0.05, 0.05, 0.26)), -2 * left, np.array((0, 0, -0.62)), front, light=1.0)
    sh = np.zeros((12, 12, 4))                            # its shadow on the wall
    sh[..., 3] = 46
    sc.quad((WALL + 0.003, a - 0.12, rim + 0.15), (0, 0.26, 0), (0, 0, -0.5), sh, kind="soft")
    return sc


def basket_piece(k, side, seed):
    return basket_scene(BASKET_NAMES[k], side, np.random.default_rng(seed)).render(0, True, True)


# ==== satellite dishes ===========================================================================
DISHES = ["sky", "squarial"]
FACINGS = "SENW"
DISH_Z = 2.30                              # its middle, up the top storey


def _rod(sc, p0, p1, thick, rgb):
    """A thin rod from p0 to p1 (world terms), as a strip turned to the camera."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    a = p1 - p0
    view = np.array((1.0, 1.0, 1.0))
    b = np.cross(a, view)
    n = np.linalg.norm(b)
    if n < 1e-9:
        b = np.array((thick, -thick, 0.0))
    else:
        b = b / n * thick
    tex = np.zeros((2, 2, 4))
    tex[..., :3] = rgb
    tex[..., 3] = 255
    sc.wquad(p0 - b / 2, a, b, tex, light=1.0)


def _dish_tex(kind, rng):
    """The dish's face as seen from its front: the Sky minidish of 1989-90 (a solid pale grey
    oval, a little taller than wide, shaded as a shallow bowl lit from the south-east), or BSB's
    'squarial' (1990: a flat white square plate with its grid)."""
    if kind == "squarial":
        n = 24
        t = rgba((226, 226, 222), n, n, rng, 1.2)
        t[::4, :, :3] *= 0.95
        t[:, ::4, :3] *= 0.95
        shade(t, 1.08, 0.72, 1.0, 0.8)
        t[1, 1:-1, :3] *= 1.05
        return t
    h, w = 40, 36
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    t = np.zeros((h, w, 4))
    base = np.array((182, 184, 184), float)
    bowl = 0.84 + 0.22 * np.clip(((xx - w * 0.25) + (yy - h * 0.2)) / (w + h) * 1.6, 0, 1)   # its far rim darker
    t[..., :3] = base * bowl[..., None] + rng.normal(0, 1.0, (h, w, 1))
    t[r > 0.88, :3] = base * 1.08                        # the rolled rim catching the light
    t[(r > 0.88) & (yy > h * 0.6), :3] = base * 0.86
    t[..., 3] = np.where(r <= 1.0, 255, 0)
    t[int(h * 0.80):int(h * 0.80) + 2, w // 2 - 4:w // 2 + 4, :3] = (150, 40, 40)   # its maker's red badge
    return t


def _dish(sc, centre, n, kind, rng, size=0.60):
    """A dish at `centre` (world terms) facing n (a horizontal unit vector): its face, the feed
    arm up from its foot to the LNB in front of it (an offset dish), its mount behind."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    across = np.array((-n[1], n[0], 0.0))                 # its horizontal axis
    up = np.array((0.0, 0.0, 1.0))
    tex = _dish_tex(kind, rng)
    if kind == "squarial":
        s = 0.38
        o = centre - across * s / 2 + up * s / 2
        # (turned to the camera: the plate's face with its normal's camera-ward side)
        if (n @ np.array((1.0, 1.0, 0.0))) >= 0:
            sc.wquad(o, across * s, -up * s, tex, light=1.0)
        else:
            sc.wquad(o, across * s, -up * s, np.dstack([tex[..., :3] * 0.7, tex[..., 3:]]), light=0.9)
        edge = np.zeros((2, 2, 4))
        edge[..., :3] = (150, 150, 148)
        edge[..., 3] = 255
        sc.wquad(o - n * 0.035, n * 0.035, -up * s, edge, light=0.9)
        _rod(sc, centre - n * 0.03, centre - n * 0.16, 0.025, (120, 120, 122))
        return
    hgt = size * 1.1
    o = centre - across * size / 2 + up * hgt / 2
    front = (n @ np.array((1.0, 1.0, 0.0))) >= 0
    face = tex if front else np.dstack([tex[..., :3] * 0.84, tex[..., 3:]])
    sc.wquad(o, across * size, -up * hgt, face, light=1.0 if front else 0.9)
    foot = centre - up * hgt * 0.45
    lnb = centre + n * 0.70 * size - up * 0.16 * size
    _rod(sc, foot + n * 0.01, lnb, 0.018, (150, 152, 152))                       # the feed arm
    lnb_t = np.zeros((4, 4, 4))
    lnb_t[..., :3] = (72, 74, 78)
    lnb_t[..., 3] = 255
    sc.wquad(lnb - across * 0.03 + up * 0.03, across * 0.06, -up * 0.07, lnb_t, light=1.0)   # the LNB
    _rod(sc, centre - n * 0.02, centre - n * 0.12, 0.03, (110, 110, 112))        # its mount


def dish_wall_piece(v, side, seed):
    """A dish on a wall bracket, high on the top storey, turned 30 degrees from the wall's out
    towards the south-east (where Astra is, and the camera)."""
    rng = np.random.default_rng(seed)
    sc = RP.Scene(bool(side))
    a = 0.5
    out = WALL + 0.32
    # the bracket: a wall plate and an arm (a thin box), then the dish on its end
    sc.box(WALL, WALL + 0.010, a - 0.02, a + 0.02, DISH_Z - 0.14, DISH_Z + 0.02, (96, 96, 98))   # (review: a thin plate)
    sc.box(WALL, out - 0.08, a - 0.015, a + 0.015, DISH_Z - 0.10, DISH_Z - 0.07, (128, 128, 130))
    sc.box(WALL, out - 0.08, a - 0.015, a + 0.015, DISH_Z - 0.01, DISH_Z + 0.02, (128, 128, 130))
    t = math.radians(55)              # (review: face-on read as a white plate; turned more to the south-east)
    n = (math.cos(t), math.sin(t), 0.0) if not side else (math.sin(t), math.cos(t), 0.0)
    _dish(sc, np.array(sc.w(out, a, DISH_Z)), n, DISHES[v], rng, size=0.42)
    sh = np.zeros((10, 10, 4))
    sh[..., 3] = 40
    sc.quad((WALL + 0.003, a - 0.18, DISH_Z + 0.2), (0, 0.4, 0), (0, 0, -0.5), sh, kind="soft")
    return sc.render(0, True, True)


STACK_TOP = -0.33                           # the stack's top, on the level over it (2.67 m of 3)


def dish_chimney_piece(v, f, seed):
    """A dish on a short pole lashed to a chimney stack, facing FACINGS[f] (the map's way to the
    satellite), at the stack's corner on that side away from the aerial's (0.8, 0.8)."""
    rng = np.random.default_rng(seed)
    sc = RP.Scene(False)
    face = FACINGS[f]
    n = {"S": (0, 1, 0), "E": (1, 0, 0), "N": (0, -1, 0), "W": (-1, 0, 0)}[face]
    pole = {"S": (0.22, 0.78), "E": (0.78, 0.22), "N": (0.78, 0.22), "W": (0.22, 0.78)}[face]
    p0 = np.array((pole[0], pole[1], STACK_TOP))
    p1 = np.array((pole[0], pole[1], 0.55))
    _rod(sc, p0, p1, 0.035, (128, 130, 132))
    clamp = np.zeros((3, 3, 4))
    clamp[..., :3] = (84, 84, 86)
    clamp[..., 3] = 255
    sc.wquad(p0 + np.array((-0.04, 0.04, 0.10)), np.array((0.08, -0.08, 0.0)), np.array((0, 0, -0.06)), clamp, light=1.0)
    centre = np.array((pole[0], pole[1], 0.28)) + np.array(n, float) * 0.10
    _dish(sc, centre, n, DISHES[v], rng)
    return sc.render(0, True, True)


# ==== garage doors ===============================================================================
# (kit, door): a block of 16 in garages.py's layout; appended only (a block's place fixes its ids)
GARAGE_DOORS = [
    ("brick_buff_70s", "updown_brown"),
    ("brick_buff_70s", "updown_cathedral_blue"),
    ("brick_buff_70s", "updown_chevron"),
    ("brick_brown_70s", "updown_georgian_green"),
    ("brick_brown_70s", "updown_cathedral_blue"),
    ("brick_red_50s", "sidehung_green"),
    ("brick_red_50s", "sidehung_stained"),
    ("brick_red_50s", "sidehung_cream"),
    # (garages package, 2026-11-17) the lock-ups' doors: faded galvanised steel, faded paint
    ("brick_red_50s", "updown_galv"),
    ("brick_red_50s", "updown_faded_green"),
    ("brick_buff_70s", "updown_galv"),
    ("concrete_panel_garage", "updown_galv"),
    ("concrete_panel_garage", "updown_faded_green"),
    ("concrete_panel_garage", "updown_faded_blue"),
]
LOCKUP_LINTELS = {"concrete_panel_garage": (176, 172, 160)}   # a wall with no garages.py kit: its lintel


def _garage_door(kind: str, rng) -> np.ndarray:
    """The door's face, OPEN_H x OPEN_W RGB (garages.py's opening: 64 px a metre)."""
    import garages as G
    h, w = G.OPEN_H, G.OPEN_W
    ys, xs = np.mgrid[0:h, 0:w]
    if kind == "updown_brown":                           # ribbed pressed steel, chocolate brown
        base = np.array((96, 66, 46), float)
        rib = xs % 8
        tex = base * np.where(rib == 0, 0.8, np.where(rib == 1, 1.12, 1.0))[..., None]
        tex = tex + rng.normal(0, 1.4, (h, w, 1))
    elif kind.startswith("updown_cathedral"):            # steel, pressed in arched panels: navy
        base = np.array((50, 62, 96), float)
        tex = base + rng.normal(0, 1.2, (h, w, 3)) * 0 + rng.normal(0, 1.2, (h, w, 1))
        cols = 4
        pw = w // cols
        for c in range(cols):
            x0, x1 = c * pw + 5, (c + 1) * pw - 5
            y0, y1 = 18, h - 12
            cx, r = (x0 + x1) / 2, (x1 - x0) / 2
            inner = (xs >= x0) & (xs < x1) & (ys < y1) & ((ys >= y0) | (np.hypot(xs - cx, ys - y0) <= r))
            inner &= ys >= y0 - r
            edge_l = inner & ~np.roll(inner, 1, axis=1)
            edge_t = inner & ~np.roll(inner, 1, axis=0)
            edge_r = inner & ~np.roll(inner, -1, axis=1)
            edge_b = inner & ~np.roll(inner, -1, axis=0)
            tex[inner] *= 1.10                            # the pressed panel, raised
            tex[edge_l | edge_t] *= 1.35                  # its lit edges (review: the arches did not read)
            tex[edge_r | edge_b] *= 0.62
    elif kind.startswith("updown_georgian"):             # steel in rectangular raised panels: green
        base = np.array((58, 92, 66), float)
        tex = base + rng.normal(0, 1.2, (h, w, 1))
        for r in range(3):
            for c in range(5):
                x0, x1 = 4 + c * 27, 4 + c * 27 + 22
                y0, y1 = 6 + r * 43, 6 + r * 43 + 36
                tex[y0:y1, x0:x1] *= 1.04
                tex[y0, x0:x1] *= 1.22
                tex[y0:y1, x0] *= 1.16
                tex[y1 - 1, x0:x1] *= 0.72
                tex[y0:y1, x1 - 1] *= 0.76
    elif kind == "updown_chevron":                       # stained timber, boards in a chevron
        base = np.array((112, 72, 44), float)
        tex = np.zeros((h, w, 3))
        half = w // 2
        d = np.where(xs < half, xs + ys, (w - 1 - xs) + ys)
        board = d // 6
        tone = 0.9 + 0.2 * ((board * 37) % 11) / 10
        tex[:] = base * tone[..., None] + rng.normal(0, 2.0, (h, w, 1))
        tex[d % 6 == 0] *= 0.7                            # the grooves
        tex[:, half - 1:half + 1] *= 0.6                  # the middle joint
        tex[:, :3] = base * 0.9                           # the frame
        tex[:, -3:] = base * 0.9
        tex[-4:] = base * 0.86
    elif kind in ("updown_galv", "updown_faded_green", "updown_faded_blue"):
        # (garages package, 2026-11-17) a lock-up's pressed steel up-and-over door, horizontal
        # ribs: plain galvanised steel gone dull, or paint faded chalky and blotchy (look-only
        # photos asset_creator/reference/lockup_garages: every door of a row its own shade)
        base = np.array({"updown_galv": (144, 150, 150), "updown_faded_green": (96, 146, 136),
                         "updown_faded_blue": (110, 146, 186)}[kind], float) * rng.uniform(0.94, 1.05)
        tex = base + rng.normal(0, 1.6, (h, w, 1))
        blot = np.asarray(Image.fromarray(rng.normal(0, 1, (h // 12 + 2, w // 12 + 2)).astype(np.float32))
                          .resize((w, h), Image.BILINEAR))
        tex *= (1 + (0.02 if kind == "updown_galv" else 0.035) * blot)[..., None]   # chalky, blotchy
        rib = ys % 12
        tex *= np.where(rib == 0, 1.14, np.where(rib <= 2, 0.78, 1.0))[..., None]
        if kind == "updown_galv":
            tex[rng.random((h, w)) < 0.03] *= 1.06                                # the zinc's spangle
        tex[-14:] *= np.linspace(1.0, 0.82, 14)[:, None, None] * np.array((1.02, 0.97, 0.92))   # dirt at the foot
        tex[:, :3] *= 0.74                                    # the frame (review: darker, the door set in)
        tex[:, -3:] *= 0.74
    else:                                                # side-hung: two boarded leaves
        rgb = {"sidehung_green": (54, 90, 62), "sidehung_stained": (92, 64, 44),
               "sidehung_cream": (214, 204, 176)}[kind]
        base = np.array(rgb, float)
        tex = np.zeros((h, w, 3))
        for x0 in range(0, w, 6):
            tone = base * rng.uniform(0.94, 1.06)
            tex[:, x0:x0 + 6] = tone + rng.normal(0, 2.0, (h, min(6, w - x0), 1))
            tex[:, x0] *= 0.72                            # the groove between boards
        half = w // 2
        top = int(h * 0.26)
        for leaf in (0, 1):                               # a row of three panes over each leaf
            lx0 = leaf * half
            tex[top - 2:top + 1, lx0:lx0 + half] = base * 0.88       # the rail under the panes
            for p in range(3):
                px0 = lx0 + 5 + p * ((half - 10) // 3)
                px1 = px0 + (half - 10) // 3 - 4
                tex[6:top - 5, px0:px1] = (58, 66, 72)
                tex[6, px0:px1] = (104, 116, 122)
                tex[6:top - 5, px0] = (96, 108, 114)
            tex[:, lx0:lx0 + 3] = base * 0.9                         # the stiles
            tex[:, lx0 + half - 3:lx0 + half] = base * 0.9
            for hy in (int(h * 0.38), int(h * 0.82)):                # black strap hinges
                if leaf == 0:
                    tex[hy:hy + 2, 0:24] = IRON
                else:
                    tex[hy:hy + 2, w - 24:w] = IRON
        tex[:, half - 1:half + 1] = base * 0.55                       # where the leaves meet
        tex[h // 2:h // 2 + 6, half + 3:half + 5] = IRON              # the handle
        tex[h // 2 - 4:h // 2 - 2, half - 4:half + 4] = (120, 120, 120)   # the hasp
        if kind == "sidehung_cream":
            tex[-12:] *= np.linspace(1.0, 0.82, 12)[:, None, None]    # weathered at the foot
    if not kind.startswith("sidehung"):
        tex[:3] *= 0.7                                    # the head's shadow on the door
        tex[3] *= 0.85
        hx, hy = w // 2, h // 2 + 8                       # the handle
        tex[hy:hy + 2, hx - 2:hx + 3] = (190, 190, 186)
    return np.clip(tex, 0, 255)


def _garage_face(kit, door, lintel, state, north, rng):
    """garages.face_texture with an ED5 door (a side-hung door opens clear: no lip)."""
    import garages as G
    WK, PL = G.WK, G.PL
    wall = PL.wall_texture(kit)[:, (64 if north else 0):(128 if north else 64)]
    tex = np.concatenate([np.tile(wall, (1, 5, 1)), np.full((WK.STOREY, 5 * G.PX, 1), 255.0)], 2)
    u0, u1 = G.PX + G.OPEN_U0, G.PX + G.OPEN_U0 + G.OPEN_W
    v0 = G.OPEN_V0
    tex[v0 - G.LINTEL:v0, u0 - 4:u1 + 4, :3] = np.array(lintel, float) * np.linspace(1.08, 0.92, G.LINTEL)[:, None, None]
    if state == "closed":
        tex[v0:, u0:u1, :3] = _garage_door(door, rng)
        tex[v0:, u0:u0 + 2, :3] *= 0.6
        tex[v0:, u1 - 2:u1, :3] *= 0.75
    else:
        tex[v0:, u0:u1, 3] = 0
        if not door.startswith("sidehung"):
            lip = _garage_door(door, rng)[-8:] * 0.62
            tex[v0:v0 + 8, u0:u1, :3] = lip
            tex[v0:v0 + 8, u0:u1, 3] = 255
        else:
            # the two leaves swung back flat against the wall either side of the opening (review:
            # an empty opening read as doors taken off); seen as a strip of their boards
            leaf = _garage_door(door, rng)
            sw = G.OPEN_U0 - 3
            tex[v0:, G.PX + 1:G.PX + 1 + sw, :3] = leaf[:, -sw:] * 0.82
            tex[v0:, u1 + 2:u1 + 2 + sw, :3] = leaf[:, :sw] * 0.92
            tex[v0:, G.PX + 1:G.PX + 1 + sw, 3] = 255
            tex[v0:, u1 + 2:u1 + 2 + sw, 3] = 255
        tex[v0:, u0 - 2:u0, :3] *= 0.6
        tex[v0:, u1:u1 + 2, :3] *= 0.75
    return tex


def garage_block(kit, door) -> list:
    import garages as G
    lintel = next((l for k, _d, l in G.GARAGE_KITS if k == kit), None) or LOCKUP_LINTELS[kit]
    rng = np.random.default_rng(sum(map(ord, kit + door)))
    tiles = [None] * 16
    for state, off in (("closed", 0), ("open", 8)):
        for side in ("W", "N"):
            tex = _garage_face(kit, door, lintel, state, side == "N", rng)
            for piece in range(3):
                slot = off + (2 - piece if side == "W" else 3 + piece)
                tiles[slot] = G.project(tex, side, piece)[0]
    return tiles


# ==== the sheets =================================================================================
ALARM_BASE, METER_BASE, BOX_BASE, BASKET_BASE, DISH_WALL_BASE, DISH_CHIMNEY_BASE = 0, 32, 40, 52, 56, 60


def wall_tiles() -> list:
    out = [None] * SIZE
    for a in range(len(ALARMS)):
        for side in (0, 1):
            for k, piece in enumerate(alarm_pieces(a, side, 500 + 10 * a + side)):
                out[ALARM_BASE + 6 * a + 3 * side + k] = piece
    for m in range(len(METERS)):
        for side in (0, 1):
            out[METER_BASE + 2 * m + side] = meter_piece(m, side, 600 + 10 * m + side)
    for b in range(len(BOX_NAMES)):
        for s in range(len(SHAPES)):
            for side in (0, 1):
                out[BOX_BASE + 6 * b + 2 * s + side] = box_piece(b, s, side, 700 + 10 * b + 3 * s + side)
    for k in range(len(BASKET_NAMES)):
        for side in (0, 1):
            out[BASKET_BASE + 2 * k + side] = basket_piece(k, side, 800 + 10 * k + side)
    for v in range(len(DISHES)):
        for side in (0, 1):
            out[DISH_WALL_BASE + 2 * v + side] = dish_wall_piece(v, side, 900 + 10 * v + side)
        for f in range(4):
            out[DISH_CHIMNEY_BASE + 4 * v + f] = dish_chimney_piece(v, f, 950 + 10 * v + f)
    return out


def garage_tiles() -> list:
    out = []
    for kit, door in GARAGE_DOORS:
        out += garage_block(kit, door)
    return out


def preview(wall, garage, path):
    """Each wall piece on its own, and each garage block's north-wall door closed and open."""
    img = Image.new("RGBA", (8 * 132, (SIZE // 8) * 260), (90, 104, 92, 255))
    for i, p in enumerate(wall):
        if p is not None:
            r, c = divmod(i, 8)
            img.alpha_composite(Image.fromarray(p[0]), (c * 132, r * 260))
    img.save(path)
    sub = Image.new("RGBA", (len(GARAGE_DOORS) * 330, 2 * 360), (90, 104, 92, 255))
    for k in range(len(GARAGE_DOORS)):
        for r, off in enumerate((0, 8)):
            for piece, slot in enumerate((3, 4, 5)):
                sub.alpha_composite(Image.fromarray(garage[16 * k + off + slot]), (k * 330 + 64 * piece, r * 360 + 32 * piece))
    sub.save(path.replace(".png", "_garages.png"))


def write(out_dir: str | None) -> dict:
    from sheet_paths import sheet_file
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    made = {}

    def path(fname):
        if out_dir is None:
            return sheet_file(fname)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, fname)
    wall = wall_tiles()
    F.write_sheet(path(WALL_SHEET + ".png"), [p[0] if p is not None else blank for p in wall])
    F.write_sheet(path(f"DEPTH_{WALL_SHEET}.png"), [RP._depth_of(*p) if p is not None else blank for p in wall])
    with open(path(WALL_SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump([None] * len(wall), f)
    made[WALL_SHEET] = wall
    print("wrote", WALL_SHEET, len(wall), "slots")
    garage = garage_tiles()
    F.write_sheet(path(GARAGE_SHEET + ".png"), garage)
    with open(path(GARAGE_SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump([f"walls_garage_01_{k % 16}" if garage[k] is not None else None for k in range(len(garage))], f)
    made[GARAGE_SHEET] = garage
    print("wrote", GARAGE_SHEET, len(garage), "slots")
    os.makedirs(PREVIEW, exist_ok=True)
    preview(wall, garage, os.path.join(out_dir or PREVIEW, "ed5_details.png"))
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
