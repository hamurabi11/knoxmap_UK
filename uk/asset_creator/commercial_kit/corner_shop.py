"""A corner shop / newsagent as it stood in 1993, inside and out (the "newsagent" and
"convenience" trades: names.py, fascias.py has their boards).

    python corner_shop.py [--preview]   (KnoxMap's Python)

What an English newsagent or corner shop of the early 1990s had (reference/corner_shop:
Geograph and Commons, CC BY-SA - looked at and measured, nothing copied): the papers on a
stepped rack by the counter, the magazines on tiered wall shelves, a counter with jars of
sweets on it and the chocolate bars behind its glass front, the cigarette gantry on the
wall behind the till over a back counter, slatwall beside it hung with batteries,
lighters, films and phonecards, a drinks fridge with its lit header, an ice cream chest
freezer, bread trays and milk crates; plain painted walls. Outside the boxed fascia
(fascias.py), a projecting ice cream sign, the evening paper's headline board on the
pavement, cards in the window and crates under it. (No lottery sign: the National
Lottery began in November 1994.)

Sheet commercial_cornershop_uk_01 (its DEPTH_ sheet, .slots.json), interior wall set
walls_commercial_uk_01_inside_shop_magnolia, and built/corner_shop.json for Build (the form
chippy.py's has). Facings as catalog.FURNITURE (the wall a piece stands against); the
headline board stands free (N faces south, W faces east). Appended only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chippy as CH  # noqa: E402
import shop_props as SP  # noqa: E402

FA, WK = SP.FA, SP.WK
SHEET = "commercial_cornershop_uk_01"
T = SP.T
TEAK = (128, 86, 54)
WHITE = (204, 204, 198)                      # review 2026-10-29: vanilla's fridges are 180-190
# the packs' and wrappers' colours (the period's own: measured off the photos, no pack drawn)
WRAPPERS = [(92, 40, 130), (200, 30, 36), (240, 200, 40), (30, 80, 170), (230, 120, 30), (40, 130, 70),
            (240, 240, 236), (120, 60, 30), (30, 30, 30), (210, 60, 120)]
PACKS = [((200, 30, 36), (246, 246, 240)), ((196, 160, 70), (30, 30, 30)), ((110, 50, 140), (246, 246, 240)),
         ((30, 70, 160), (246, 246, 240)), ((40, 110, 70), (246, 246, 240)), ((170, 176, 186), (30, 60, 140)),
         ((30, 30, 30), (200, 170, 80))]


def _teak(rng, w=32, h=32):
    t = SP.flat(TEAK, rng, n=max(w, h), grain=3)[:h, :w]
    t[..., :3] *= (1 + 0.08 * np.sin(np.arange(w) * 0.9 + rng.random() * 6))[None, :, None]
    return t


# --- the papers and magazines -------------------------------------------------------------------

def _papers(rng, w=64, h=14):
    """A tier's papers seen from above, their mastheads at the back: tabloids' red tops,
    broadsheets' black titles over columns of text, each with its photograph."""
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = (236, 234, 224)
    x = 1
    k = int(rng.integers(0, 3))
    while x < w - 4:
        pw = 20 if k % 3 else 14
        x1 = min(x + pw - 1, w - 1)
        if k % 3 == 1:                                     # a red top
            t[1:4, x:x1, :3] = (210, 30, 34)
            t[2, x + 2:x1 - 2:2, :3] = (250, 250, 250)
            t[5:10, x + 1:x + pw // 2, :3] = (110, 100, 96)    # its photograph
        else:                                              # a broadsheet
            t[1:3, x:x1, :3] = (30, 30, 30)
            t[4:h - 1:2, x:x1, :3] = (160, 158, 150)
            t[5:9, x1 - 7:x1 - 1, :3] = (96, 96, 104)
        t[:, x1:x1 + 1, :3] = (190, 188, 178)
        x += pw
        k += 1
    return t


def news_rack(rng):
    """A stepped wooden rack of the day's papers, its high step at the back."""
    p = SP.Prop(1)
    wood = SP.flat((150, 108, 70), rng)
    edge = np.ones((8, 64, 4)) * 255.0
    edge[..., :3] = (236, 234, 224)
    edge[::2, :, :3] = (214, 212, 202)                     # the stacked papers' edges
    for y0, y1, z1 in ((0.12, 0.38, 0.92), (0.38, 0.62, 0.74), (0.62, 0.88, 0.56)):
        p.box(0.04, 0.96, y0, y1, 0.0, z1 - 0.06, wood, top=wood)
        p.box(0.06, 0.94, y0 + 0.01, y1 - 0.01, z1 - 0.06, z1, edge, top=_papers(rng, 64, 17))
    return p


def _covers(rng, w=64, h=20):
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = (60, 60, 60)
    x = 0
    while x < w:
        cw = int(rng.integers(9, 13))
        bg = np.array(WRAPPERS[int(rng.integers(0, len(WRAPPERS)))], float)
        t[:, x:x + cw - 1, :3] = bg * 0.85 + 30
        t[1:4, x:x + cw - 1, :3] = WRAPPERS[int(rng.integers(0, len(WRAPPERS)))]     # its masthead
        t[6:h - 3, x + 2:x + cw - 3, :3] = bg * 0.6 + rng.normal(0, 18, 3)          # its cover photograph
        x += cw
    return t


def magazine_shelf(rng, header=True):
    """Tiered wall shelving of magazines, the covers leaning back on five shelves."""
    p = SP.Prop(1)
    frame = SP.flat((214, 212, 204), rng)
    p.box(0.0, 0.04, 0.06, 0.48, 0.0, 1.95, frame)
    p.box(0.96, 1.0, 0.06, 0.48, 0.0, 1.95, frame)
    p.box(0.04, 0.96, 0.04, 0.08, 0.0, 1.95, frame)
    p.box(0.04, 0.96, 0.08, 0.48, 0.0, 0.2, frame)
    for k in range(5):
        z = 0.24 + 0.34 * k
        depth = 0.36 - 0.04 * k                              # a little shallower each shelf up
        p.box(0.04, 0.96, 0.08, 0.08 + depth, z - 0.03, z, frame, top=frame)
        # the covers, leaning back against the shelf above's back
        p.quad((0.05, 0.08 + depth - 0.12, z + 0.3), (0.9, 0, 0), (0, 0.1, -0.3), _covers(rng), (0, 0.95, 0.3))
    head = SP.text_image(64, 10, (190, 30, 36),
                         [("MAGAZINES", "sans", 7, (250, 250, 250), (32, 5), "mm")] if header else [])
    p.box(0.0, 1.0, 0.04, 0.48, 1.95, 2.1, frame, front=SP.arr(head), top=frame)
    return p


# --- the counter, the gantry, slatwall ----------------------------------------------------------

def _sweets_window(rng, w=64, h=34):
    """The counter's glass front: rows of chocolate bars and sweets in their boxes."""
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = (70, 66, 60)
    for r, y in enumerate(range(2, h - 4, 8)):
        x = 1 + (r % 2) * 3
        while x < w - 3:
            bw = int(rng.integers(5, 9))
            c = np.array(WRAPPERS[int(rng.integers(0, len(WRAPPERS)))], float)
            t[y:y + 6, x:x + bw - 1, :3] = c
            t[y:y + 1, x:x + bw - 1, :3] = np.minimum(c * 1.3 + 20, 255)
            x += bw
        t[y + 6:y + 7, :, :3] = (200, 200, 196)              # the glass shelf
    t[..., :3] = t[..., :3] * 0.86 + 26                       # the glass over it
    t[:, 8:10, :3] = np.minimum(t[:, 8:10, :3] + 30, 255)
    t[:2, :, :3] = t[-2:, :, :3] = (90, 62, 40)
    return t


def _jar(rng, colour):
    side = np.ones((16, 16, 4)) * 255.0
    side[..., :3] = (214, 222, 222)
    fill = rng.random((16, 16)) < 0.75
    side[4:, :, :3][fill[4:]] = np.array(colour, float) * (0.8 + 0.4 * rng.random((int(fill[4:].sum()), 1)))
    side[:, 3:5, :3] = (250, 250, 250)                       # the glass's highlight
    return side


def sweets_counter(rng, till=False):
    p = SP.Prop(1)
    teak = _teak(rng)
    front = _teak(rng, 64, 58)
    front[10:44, 4:60] = _sweets_window(rng, 56, 34)
    p.box(0.0, 1.0, 0.2, 0.86, 0.0, 0.9, teak, front=front)
    top = SP.flat((190, 176, 150), rng, n=32, grain=2)       # its laminate top, a pale oatmeal
    p.box(0.0, 1.0, 0.16, 0.9, 0.9, 0.94, teak, top=top)
    lid = SP.flat((200, 30, 36), rng)
    if till:
        body = SP.flat((70, 72, 76), rng, grain=1.5)
        keys = SP.flat((70, 72, 76), rng, grain=1.5)
        keys[2:14:3, 2:14, :3] = (190, 190, 186)
        p.box(0.34, 0.74, 0.3, 0.62, 0.94, 1.06, body, top=keys)
        disp = SP.flat((40, 40, 42), rng)
        disp[3:9, 2:14, :3] = (100, 200, 120)
        p.box(0.44, 0.64, 0.32, 0.38, 1.06, 1.2, body, back=disp, front=disp)
        p.cyl(0.16, 0.36, 0.94, 1.16, 0.07, _jar(rng, (240, 120, 160)), lid)
    else:
        for k, (x, colour) in enumerate(((0.16, (240, 120, 160)), (0.36, (240, 200, 60)), (0.56, (120, 200, 90)),
                                         (0.76, (200, 60, 40)))):
            p.cyl(x, 0.34, 0.94, 1.16, 0.075, _jar(rng, colour), lid)
        tray = SP.flat((230, 226, 210), rng, n=16)
        for y in range(2, 14, 4):
            for x in range(2, 14, 4):
                tray[y:y + 3, x:x + 3, :3] = WRAPPERS[(x + y) % len(WRAPPERS)]
        p.box(0.2, 0.8, 0.56, 0.82, 0.94, 0.98, SP.flat((200, 196, 180), rng), top=tray)   # the penny tray
    return p


def _gantry_face(rng, w=64, h=64):
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = (36, 36, 38)
    for r, y in enumerate(range(3, h - 4, 9)):
        x = 2
        k = r * 3
        while x < w - 4:
            ground, band = PACKS[k % len(PACKS)]
            t[y:y + 7, x:x + 4, :3] = ground
            t[y + 2:y + 3, x:x + 4, :3] = band
            x += 5
            k += 1 if rng.random() < 0.6 else 0
        t[y + 7:y + 8, :, :3] = (120, 120, 124)               # each shelf's price strip
    return t


def cigarette_gantry(rng, header=True, end=None):
    """The back counter with its cigarette gantry on the wall over it, TOBACCO across its head
    (header=False: the run's other squares, so a run does not say it twice). Square to square
    across the whole square, so a run has no gap; end "l" / "r" closes the run on that side
    (as the customers see it) with a side panel."""
    p = SP.Prop(1)
    a0 = 0.0 if end == "l" else -0.5
    a1 = 1.0 if end == "r" else 1.5
    grey = SP.flat((70, 70, 74), rng)
    drawers = SP.flat((70, 70, 74), rng, n=32)
    drawers[10::10, :, :3] *= 0.6
    drawers[4:6, 12:20, :3] = (180, 180, 180)
    p.box(a0, a1, 0.06, 0.5, 0.0, 0.88, grey, front=np.tile(drawers, (1, 2, 1)))
    p.box(a0, a1, 0.04, 0.52, 0.88, 0.92, SP.flat((90, 90, 94), rng))
    p.box(a0, a1, T, 0.26, 1.2, 2.2, grey, front=_gantry_face(rng, 128))
    head = SP.text_image(64, 10, (24, 24, 26), [("TOBACCO", "sans", 7, (214, 178, 80), (32, 5), "mm")] if header else [])
    p.box(a0, a1, T, 0.28, 2.2, 2.36, grey, front=np.pad(SP.arr(head), ((0, 0), (32, 32), (0, 0)), mode="edge"))
    if end:                                                          # the side panel, full height
        xe = 0.0 if end == "l" else 0.96
        panel = SP.flat((56, 56, 60), rng)
        panel[:, :1, :3] = (110, 110, 114)
        p.box(xe, xe + 0.04, T, 0.3, 1.2, 2.36, panel)
        p.box(xe, xe + 0.04, 0.04, 0.52, 0.0, 0.92, panel)
    return p


def slatwall(rng, stocked=True):
    """Slatwall panelling (grooves every 10 cm) at counter height and above, and on its hooks
    the small things a newsagent sold from behind the counter."""
    p = SP.Prop(1)
    face = np.ones((90, 64, 4)) * 255.0
    face[..., :3] = (226, 222, 212)
    face[::8, :, :3] = (150, 146, 138)                         # grooves 8 px apart (review r2)
    face[1::8, :, :3] = (246, 244, 236)
    p.box(-0.5, 1.5, T, T + 0.02, 0.95, 2.35, SP.flat((210, 206, 196), rng), front=np.tile(face, (1, 2, 1)))
    if stocked:
        goods = [((210, 170, 40), (30, 30, 30)), ((40, 130, 70), (240, 240, 236)), ((240, 200, 40), (200, 30, 36)),
                 ((30, 80, 170), (240, 240, 236)), ((200, 30, 36), (240, 240, 236))]
        for r, z in enumerate((2.0, 1.66, 1.32)):
            for c in range(4):
                g, band = goods[(r * 4 + c) % len(goods)]
                f = SP.flat(g, rng, n=8, grain=2)
                f[2:4, :, :3] = band
                x = 0.1 + 0.21 * c
                p.box(x, x + 0.14, T + 0.03, T + 0.06, z - 0.22, z, SP.flat(g, rng), front=f)
                p.box(x + 0.06, x + 0.08, T + 0.02, T + 0.1, z + 0.02, z + 0.035, SP.flat((200, 200, 200), rng))
    return p


# --- cold cabinets ----------------------------------------------------------------------------------

def _fridge_glass(rng, w=54, h=104):
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = (120, 134, 140)
    cans = [(200, 30, 36), (230, 120, 30), (30, 80, 170), (40, 130, 70), (190, 192, 196), (240, 200, 40),
            (20, 20, 22)]
    for r, y in enumerate(range(4, h - 6, 20)):
        x = 2
        k = r * 2
        while x < w - 4:
            c = cans[k % len(cans)]
            tall = 14 if k % 4 == 3 else 9                          # a bottle among the cans
            t[y + 18 - tall:y + 18, x:x + 4, :3] = c
            t[y + 18 - tall:y + 18 - tall + 1, x:x + 4, :3] = (220, 220, 220)
            x += 5
            k += 1
        t[y + 18:y + 20, :, :3] = (160, 164, 166)                    # the wire shelf
    t[..., :3] = t[..., :3] * 0.7 + 12                                # behind tinted glass (review: it read open)
    t[:, 6:8, :3] = np.minimum(t[:, 6:8, :3] + 30, 255)
    return t


def drinks_fridge(rng, header=True):
    p = SP.Prop(1)
    white = SP.flat(WHITE, rng)
    front = np.ones((128, 56, 4)) * 255.0
    front[..., :3] = WHITE
    front[2:110, 0:56, :3] = (54, 56, 60)                               # the door's frame
    front[6:106, 4:52] = _fridge_glass(rng, 48, 100)
    front[44:68, 48:51, :3] = (176, 180, 182)                        # its handle
    front[108:, :, :3] = (60, 60, 62)                                 # the grille at its foot
    front[110::3, :, :3] = (30, 30, 30)
    p.box(0.0, 1.0, 0.08, 0.86, 0.0, 1.66, white, front=front)
    head = SP.text_image(56, 22, (200, 30, 36), [("COLD", "sans", 10, (250, 250, 250), (28, 6), "mm"),
                                                   ("DRINKS", "sans", 10, (250, 250, 250), (28, 16), "mm")]
                         if header else [])
    p.box(0.0, 1.0, 0.08, 0.86, 1.66, 2.0, white, front=SP.arr(head))
    return p


def _lollies(rng, w=56, h=40):
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = (200, 214, 220)
    for y in range(2, h - 6, 9):
        for x in range(2, w - 8, 9):
            c = np.array(WRAPPERS[(x * 3 + y) % len(WRAPPERS)], float)
            t[y:y + 7, x:x + 8, :3] = c * 0.8 + 30
            t[y + 2:y + 3, x + 1:x + 7, :3] = (250, 250, 250)
    t[..., :3] = t[..., :3] * 0.8 + 40                                # under the glass lid
    t[:, w // 2 - 1:w // 2 + 1, :3] = (150, 154, 156)                 # the lids' meeting rail
    t[:, :2, :3] = t[:, -2:, :3] = t[:2, :, :3] = t[-2:, :, :3] = (150, 154, 156)
    return t


def ice_cream_freezer(rng):
    p = SP.Prop(1)
    white = SP.flat(WHITE, rng)
    front = np.ones((54, 58, 4)) * 255.0
    front[..., :3] = WHITE
    band = SP.arr(SP.text_image(58, 18, (200, 30, 36), [("ICE CREAM", "sans", 8, (250, 230, 120), (34, 9), "mm")]))
    d = Image.fromarray(band.astype(np.uint8))
    dr = ImageDraw.Draw(d)
    dr.polygon([(3, 6), (11, 6), (7, 16)], fill=(220, 170, 90, 255))               # a cone
    dr.ellipse([3, 1, 11, 8], fill=(250, 240, 220, 255))
    front[14:32] = SP.arr(d)
    front[48:, :, :3] = (90, 92, 94)
    p.box(0.04, 0.96, 0.18, 0.86, 0.0, 0.84, white, front=front, top=_lollies(rng))
    return p


# --- crates -------------------------------------------------------------------------------------

def bread_trays(rng):
    p = SP.Prop(1)
    for k in range(4):
        c = ((40, 120, 70), (40, 80, 160), (40, 120, 70), (200, 120, 30))[k]
        side = SP.flat(c, rng, n=16, grain=2)
        side[4:8, 2:14:4, :3] = np.array(c) * 0.45                    # its hand holds and vents
        z = 0.16 * k
        top = SP.flat(np.array(c) * 0.55, rng, n=32)
        if k == 3:                                                   # the top tray's loaves
            for x0 in (2, 10, 18, 26):
                top[4:28, x0:x0 + 6, :3] = (238, 236, 226) if x0 % 16 == 2 else (176, 120, 66)
                top[4:28, x0 + 5:x0 + 6, :3] = (200, 196, 186)
        p.box(0.1, 0.9, 0.16, 0.84, z, z + 0.15, side, top=top)
    return p


def milk_crates(rng):
    p = SP.Prop(1)
    for k, (x0, y0, z0) in enumerate(((0.06, 0.1, 0.0), (0.5, 0.1, 0.0), (0.28, 0.44, 0.0), (0.06, 0.1, 0.3))):
        c = (40, 80, 160) if k % 2 == 0 else (200, 30, 36)
        side = SP.flat(c, rng, n=16, grain=2)
        side[3:13, 2:14:3, :3] = (40, 40, 40)
        top = SP.flat((30, 30, 30), rng, n=16)
        for y in range(2, 16, 5):
            for x in range(2, 16, 5):
                top[y:y + 3, x:x + 3, :3] = (240, 240, 236)             # the bottles' foil tops
        p.box(x0, x0 + 0.42, y0, y0 + 0.42, z0, z0 + 0.3, side, top=top)
    return p


# --- outside -----------------------------------------------------------------------------------

HEADLINE = [("BYPASS", 8, 26, (20, 20, 20)), ("ROW!", 11, 42, (20, 20, 20))]


def headline_board(rng):
    """The evening paper's headline bill in its wire A-frame: the paper's masthead in its blue,
    two big words under it (review: only a few words read at the game's scale)."""
    return CH.a_board(rng, HEADLINE, ground=(246, 244, 236), masthead=((30, 60, 150), "HERALD"))


def window_card(rng, kind):
    p = SP.Prop(1)
    if kind == "small_ads":                                  # the postcard adverts board
        img = Image.new("RGBA", (40, 34), (170, 126, 80, 255))
        d = ImageDraw.Draw(img)
        r = np.random.default_rng(5)
        for y in range(2, 30, 8):
            for x in range(2, 36, 10):
                c = [(250, 250, 246), (250, 240, 170), (210, 230, 250), (250, 210, 220)][int(r.integers(0, 4))]
                d.rectangle([x, y, x + 8, y + 6], fill=c + (255,))
                d.line([x + 1, y + 2, x + 7, y + 2], fill=(90, 90, 110, 255))
                d.line([x + 1, y + 4, x + 5, y + 4], fill=(90, 90, 110, 255))
        p.box(0.18, 0.82, T + 0.02, T + 0.03, 0.95, 1.48, SP.flat((170, 126, 80), rng), front=SP.arr(img))
    else:                                                    # papers delivered
        face = CH._card([("PAPERS", "sans", 8, (200, 30, 36), 7), ("DELIVERED", "sans", 6, (30, 30, 30), 18)], 40, 26)
        p.box(0.2, 0.82, T + 0.02, T + 0.03, 1.3, 1.71, SP.flat((250, 250, 246), rng), front=face)
    return p


def ice_cream_sign(rng):
    return CH.projecting_sign(rng, (("ICE", 11, 9), ("CREAM", 9, 20)), ground=(246, 246, 240), ink=(200, 30, 36),
                              fish=False)


def wall_texture(rng):
    """Magnolia emulsion over a dark varnished skirting, scuffed low down."""
    h, w = WK.STOREY, 128
    t = np.ones((h, w, 3)) * np.array((228, 216, 186), float) + rng.normal(0, 1.4, (h, w, 1))
    t[h - 40:h - 8] -= (rng.random((32, w, 1)) < 0.04) * 14
    t[h - 8:] = (96, 70, 48)
    t[h - 8] = (130, 100, 72)
    t[:5] = (236, 232, 222)                                  # the ceiling's edge
    return t


# --- the sheet ----------------------------------------------------------------------------------

SHELF_LIKE = {"W": "location_shop_generic_01_75", "N": "location_shop_generic_01_72",
              "E": "location_shop_generic_01_79", "S": "location_shop_generic_01_76"}
COUNTER_LIKE = {"W": "location_shop_zippee_01_19", "N": "location_shop_zippee_01_21",
                "E": "location_shop_zippee_01_23", "S": "location_shop_zippee_01_17"}
FRIDGE_LIKE = {"W": "appliances_refrigeration_01_23", "N": "appliances_refrigeration_01_22",
               "E": "appliances_refrigeration_01_37", "S": "appliances_refrigeration_01_36"}
FREEZER_LIKE = {"W": "appliances_refrigeration_01_49", "N": "appliances_refrigeration_01_48",
                "E": "appliances_refrigeration_01_51", "S": "appliances_refrigeration_01_50"}
WALL_SET = "walls_commercial_uk_01_inside_shop_magnolia"


def build():
    sh = SP.Sheet(SHEET)
    sh.piece("uk_news_rack", news_rack, SHELF_LIKE, "Newspaper Rack")
    sh.piece("uk_magazine_shelf", magazine_shelf, SHELF_LIKE, "Magazine Shelves")
    top = [["Surface", SP.surface(0.94)]]
    sh.piece("uk_sweets_counter", lambda r: sweets_counter(r), COUNTER_LIKE, "Counter", extra=top)
    sh.piece("uk_sweets_counter_till", lambda r: sweets_counter(r, True), COUNTER_LIKE, "Counter", extra=top)
    sh.piece("uk_cigarette_gantry", cigarette_gantry, SHELF_LIKE, "Cigarette Gantry")
    sh.piece("uk_slatwall", lambda r: slatwall(r), CH.WALL_LIKE, "Slatwall", orients=("W", "N"))
    sh.piece("uk_slatwall_bare", lambda r: slatwall(r, False), CH.WALL_LIKE, "Slatwall", orients=("W", "N"))
    sh.piece("uk_drinks_fridge", drinks_fridge, FRIDGE_LIKE, "Drinks Fridge")
    sh.piece("uk_ice_cream_freezer", ice_cream_freezer, FREEZER_LIKE, "Ice Cream Freezer",
             extra=[["Surface", SP.surface(0.84)]])
    sh.piece("uk_bread_trays", bread_trays, CH.CRATE_LIKE, "Bread Trays", orients=("N",),
             extra=[["Surface", SP.surface(0.63)]])
    sh.piece("uk_milk_crates", milk_crates, CH.CRATE_LIKE, "Milk Crates", orients=("N",),
             extra=[["Surface", SP.surface(0.6)]])
    for role in ("uk_bread_trays", "uk_milk_crates"):
        sh.parts[role].update({o: sh.parts[role]["N"] for o in ("W", "E", "S")})
    sh.piece("uk_headline_board", headline_board, None, "Headline Board", orients=("N", "W"))
    sh.piece("uk_ice_cream_sign", ice_cream_sign, CH.WALL_LIKE, "Ice Cream Sign", orients=("W", "N"))
    sh.piece("uk_shop_card_small_ads", lambda r: window_card(r, "small_ads"), CH.WALL_LIKE, "Sign", orients=("W", "N"))
    sh.piece("uk_shop_card_papers", lambda r: window_card(r, "papers"), CH.WALL_LIKE, "Sign", orients=("W", "N"))
    # a run's other squares, no header (review: TOBACCO, MAGAZINES, COLD DRINKS said twice)
    sh.piece("uk_cigarette_gantry_plain", lambda r: cigarette_gantry(r, False), SHELF_LIKE, "Cigarette Gantry")
    sh.piece("uk_magazine_shelf_plain", lambda r: magazine_shelf(r, False), SHELF_LIKE, "Magazine Shelves")
    sh.piece("uk_drinks_fridge_plain", lambda r: drinks_fridge(r, False), FRIDGE_LIKE, "Drinks Fridge")
    # a gantry run's ends (review r2): end_l carries the header, end_r plain; middles between
    sh.piece("uk_cigarette_gantry_end_l", lambda r: cigarette_gantry(r, True, "l"), SHELF_LIKE, "Cigarette Gantry")
    sh.piece("uk_cigarette_gantry_end_r", lambda r: cigarette_gantry(r, False, "r"), SHELF_LIKE, "Cigarette Gantry")
    # (2026-10-29) the front's wall pieces for a front facing north or west, appended
    for role, make, name in (("uk_ice_cream_sign", ice_cream_sign, "Ice Cream Sign"),
                             ("uk_shop_card_small_ads", lambda r: window_card(r, "small_ads"), "Sign"),
                             ("uk_shop_card_papers", lambda r: window_card(r, "papers"), "Sign")):
        sh.piece(role, make, CH.BACK_LIKE, name, orients=CH.BACK, merge=True)
    sh.write()
    walls = {"shop_magnolia": SP.wall_set(WALL_SET, wall_texture(np.random.default_rng(11)))}
    built = {"sheet": SHEET, "wall_sheets": [WALL_SET], "furniture": sh.parts, "wall_sets": walls,
             "rooms": {"conveniencestore": {
                 "walls": ["shop_magnolia"], "counter": ["uk_sweets_counter_till", "uk_sweets_counter"],
                 "behind_counter": ["uk_cigarette_gantry", "uk_slatwall"],
                 "gantry_run": {"end_l": "uk_cigarette_gantry_end_l", "middle": "uk_cigarette_gantry_plain",
                                "end_r": "uk_cigarette_gantry_end_r", "one": "uk_cigarette_gantry"},
                 "wall": ["uk_magazine_shelf", "uk_drinks_fridge"], "back": ["uk_drinks_fridge", "uk_drinks_fridge"],
                 "front": ["uk_news_rack", "uk_ice_cream_freezer"], "storage": ["uk_bread_trays", "uk_milk_crates"]}},
             "outside": {"sign": "uk_ice_cream_sign", "window": ["uk_shop_card_small_ads", "uk_shop_card_papers"],
                         "a_board": "uk_headline_board", "under_window": ["uk_bread_trays", "uk_milk_crates"]}}
    with open(os.path.join(SP.BUILT, "corner_shop.json"), "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1)
    return sh, built


def preview_interior(sh, built):
    P = sh.parts
    sc = SP.Scene(8, 6)
    floor = SP.vanilla("floors_interior_tilesandwood_01", 11)
    SP.room(sc, floor, CH.wall_entry_tiles(built["wall_sets"]["shop_magnolia"]), 0, 0, 8, 6)
    SP.put_piece(sc, sh, P["uk_cigarette_gantry_end_l"], "N", 1, 0)
    SP.put_piece(sc, sh, P["uk_cigarette_gantry_end_r"], "N", 2, 0)
    SP.put_piece(sc, sh, P["uk_slatwall"], "N", 3, 0)
    SP.put_piece(sc, sh, P["uk_slatwall_bare"], "N", 0, 0)
    for x in (5, 6, 7):
        SP.put_piece(sc, sh, P["uk_drinks_fridge" if x == 6 else "uk_drinks_fridge_plain"], "N", x, 0)
    for x, role in ((1, "uk_sweets_counter"), (2, "uk_sweets_counter_till"), (3, "uk_sweets_counter")):
        SP.put_piece(sc, sh, P[role], "N", x, 2)
    for y in (1, 2, 3):
        SP.put_piece(sc, sh, P["uk_magazine_shelf" if y == 2 else "uk_magazine_shelf_plain"], "W", 0, y + 1)
    SP.put_piece(sc, sh, P["uk_news_rack"], "N", 2, 4)
    SP.put_piece(sc, sh, P["uk_news_rack"], "N", 3, 4)
    SP.put_piece(sc, sh, P["uk_ice_cream_freezer"], "N", 5, 3)
    SP.put_piece(sc, sh, P["uk_bread_trays"], "N", 7, 2)
    SP.put_piece(sc, sh, P["uk_milk_crates"], "N", 7, 3)
    return SP.save(sc.render(), "corner_shop_interior")


def preview_front(sh, built):
    P = sh.parts
    sc = SP.Scene(8, 4, bg=(84, 96, 104))
    pave = CH._paving(np.random.default_rng(3))
    for y in range(1, 4):
        for x in range(8):
            sc.put(x, y, pave, 0)
    CH.shop_front(sc, 2, 4, 3, finish=0, fascia="ind_newsagent_2", upper="walls_house_uk_01_brick_painted")
    sc.put(2, 1, SP.tile_of(sh, P["uk_shop_card_small_ads"]["N"]["0,0"]), 3)
    sc.put(4, 1, SP.tile_of(sh, P["uk_shop_card_papers"]["N"]["0,0"]), 3)
    sc.put(6, 1, SP.tile_of(sh, P["uk_ice_cream_sign"]["N"]["0,0"]), 3)
    sc.put(4, 2, SP.tile_of(sh, P["uk_headline_board"]["W"]["0,0"]), 3)
    sc.put(5, 1, SP.tile_of(sh, P["uk_bread_trays"]["N"]["0,0"]), 3)
    return SP.save(sc.render(), "corner_shop_front")


def main(argv) -> int:
    sh, built = build()
    print("wrote", SHEET, len(sh.tiles), "and", WALL_SET)
    if "--preview" in argv:
        print(preview_interior(sh, built))
        print(preview_front(sh, built))
        print(CH.preview_parts(sh))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
