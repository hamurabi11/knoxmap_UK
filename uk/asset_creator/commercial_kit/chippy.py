"""A fish and chip shop as it stood in 1993, inside and out (the independents' "fish_chips"
trade: names.py, fascias.py has their boards).

    python chippy.py [--preview]   (KnoxMap's Python)

The range is the counter (user, 2026-10-29, and the user's own photograph of a range from
the fryer's side): one stainless unit across the shop. On the customers' side a plain
stainless front with the heated display along its top - battered fish, battered sausages
and sausages piled on a shelf lit warm from the gantry, behind sloped glass; on the
fryer's side, a little lower, the deck: the pans set into it under hinged stainless lids
with bar handles (one up, a wire chip basket hooked on its edge), the chip scuttle heaped
with chips; over it all the long stainless gantry. The fryer stands between it and the back
wall (prep counters, fridges, the menu). Also a short stainless counter, plain or with the
till, for the end of the line; a tiled serving counter (plain, condiments, till) for a
smaller shop; the backlit menu, a chalked price board, a fly killer, a chrome queue rail;
out the back a potato rumbler and sacks. Outside the boxed fascia (fascias.py), a lit box
sign, a fish-shaped sign standing out from the wall and a fish plaque by the fascia,
cards in the window and a chalked A-board. White glazed wall tiles with a coloured band.

Reference: reference/fish_and_chips (Geograph and Commons, CC BY-SA: looked at and
measured, nothing copied) and the user's photograph.

Sheet commercial_chippy_uk_01 (its DEPTH_ sheet, .slots.json); interior wall sets
walls_commercial_uk_01_inside_chippy_white, _chippy_cream, _kitchen_white (vanilla's
interior wall outlines, each slot that piece's properties; shop_props.wall_post); and
built/chippy.json for Build: {"furniture": {role: {orient: {"dx,dy": tile}}} (catalog.FURNITURE's
form), "wall_sets": {name: interior_walls entry}, "rooms", "outside"}.

Facings as catalog.FURNITURE, the key the wall a piece backs onto. The range's pieces: the
key is the fryer's side (N: the fryer works from the north, the customers are to the south).
They join square to square along a run: middle pieces have no ends of their own; end_l
closes the run at its left as the customers see it, end_r at its right. Wall pieces (menu,
chalkboard, fly killer, signs, cards) are W and N only, each taking vanilla's wall
decoration's properties (attached to its wall). The A-board and the queue rail stand free:
N faces south (and north), W faces east (and west).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shop_props as SP  # noqa: E402

FA, WK = SP.FA, SP.WK
SHEET = "commercial_chippy_uk_01"
WALL_SHEET = "walls_commercial_uk_01_inside_{}"
T = SP.T

STEEL = (150, 154, 156)                      # review 2026-10-29: mid grey, vanilla's steel
WARM = (176, 150, 112)                       # steel under the heat lamps
NAVY = (30, 50, 104)
WHITE_TILE = (226, 226, 220)
CREAM_TILE = (224, 214, 180)
GREEN_TILE = (44, 108, 82)
OIL = (92, 64, 22)
BATTER = (214, 152, 58)
CHIP = (226, 192, 104)
KICK = (40, 40, 42)
DECK, SHELF, GANTRY = 0.9, 1.0, (1.74, 1.94)  # m: the pans' deck, the display shelf, the gantry

# 1993: cod 1.65 and chips 60p, so "cod and chips 2.25" on the boards
MENU = [("COD", "1.65"), ("PLAICE", "1.75"), ("CHIPS", "60p"), ("PIE", "80p"),
        ("SCAMPI", "1.90"), ("SAUSAGE", "55p"), ("PEAS", "35p"), ("CURRY", "35p")]
CHALK = [("COD", 10, 14, (240, 220, 120)), ("1.65", 10, 32, None)]      # two words, big (review r2)
CHIPPY_BOARD = [("FISH &", 8, 10, None), ("CHIPS", 8, 21, None), ("2.25", 11, 40, (240, 220, 120))]


def _small(size):
    return ImageFont.truetype(os.path.join(FA.FONTS, "DejaVuSans.ttf"), size)


def _warm(t, k=0.35):
    """The heat lamps' glow over a texture."""
    t = t.copy()
    t[..., :3] = t[..., :3] * (1 - k) + np.array((255, 190, 90)) * k
    return np.clip(t, 0, 255)


# --- the range-counter ----------------------------------------------------------------------------

def _customer_front(rng):
    """The customers' side: plain stainless panels, a trim at the top, a dark kick."""
    t = SP.steel(rng, 64, 58, STEEL)
    t[:3, :, :3] = (186, 190, 192)
    t[3:4, :, :3] = (96, 98, 100)
    t[30:31, :, :3] *= 0.8
    t[-6:, :, :3] = KICK
    return t


def _fryer_front(rng):
    """The fryer's side under the deck: each pan's cupboard door, its drain cock."""
    t = SP.steel(rng, 64, 56, STEEL)
    t[:2, :, :3] = (186, 190, 192)
    t[:, 0:1, :3] *= 0.7
    t[:, 63:64, :3] *= 0.7
    t[10:13, 26:38, :3] = (30, 30, 30)
    t[-6:, :, :3] = KICK
    return t


def _food(p, rng, x0, x1):
    """The display shelf's fried food, piled close: battered fish, battered sausages, sausages."""
    batter = SP.flat(BATTER, rng, n=8, grain=10)
    dark = SP.flat((178, 112, 40), rng, n=8, grain=8)
    sausage = SP.flat((140, 76, 44), rng, n=8, grain=5)
    x = x0 + 0.02
    k = int(rng.integers(0, 3))
    while x < x1 - 0.08:
        kind = k % 4
        if kind in (0, 2):                                            # a fish fillet, two deep
            for y in (0.56, 0.7):
                p.box(x, x + 0.2, y, y + 0.12, SHELF + 0.04, SHELF + 0.08, dark, top=batter)
            x += 0.22
        elif kind == 1:                                               # battered sausages
            for y in (0.55, 0.64, 0.73):
                p.box(x, x + 0.18, y, y + 0.06, SHELF + 0.04, SHELF + 0.08, dark, top=batter)
            x += 0.2
        else:                                                         # sausages
            for y in (0.56, 0.66, 0.76):
                p.box(x, x + 0.16, y, y + 0.05, SHELF + 0.04, SHELF + 0.07, sausage)
            x += 0.18
        k += 1


def range_piece(rng, kind="pan", end=None):
    """One square of the range-counter. kind: pan (its lid down), pan_open (the lid up, a chip
    basket on the edge), scuttle (heaped chips), end (a plain worktop on the deck); end: None
    (a middle square: it runs on into the next), "l" or "r" (the run closed on that side)."""
    p = SP.Prop(1)
    x0 = 0.02 if end == "l" else -0.5
    x1 = 0.98 if end == "r" else 1.5
    s = SP.steel(rng, 16, 16, STEEL)
    p.box(x0, x1, 0.06, 0.94, 0.0, 0.08, SP.flat(KICK, rng))
    p.box(x0, x1, 0.08, 0.92, 0.08, DECK, s, front=_customer_front(rng), back=_fryer_front(rng))
    # the deck on the fryer's side
    deck = SP.steel(rng, 64, 32, (158, 162, 164))
    if kind in ("pan", "pan_open"):
        deck[3:29, 4:60, :3] = (110, 112, 114)                       # the pan's rim
        deck[5:27, 6:58, :3] = np.array(OIL) + rng.normal(0, 4, (22, 52, 1))
        deck[8:10, 10:54, :3] = (176, 124, 52)                       # hot oil's glint
    elif kind == "scuttle":
        deck[3:29, 4:60, :3] = (110, 112, 114)
        chips = np.array(CHIP) + rng.normal(0, 16, (24, 54, 1))
        deck[4:28, 5:59, :3] = chips
        deck[4:28, 5:59, :3][rng.random((24, 54)) < 0.2] = (244, 220, 140)
    p.box(x0, x1, 0.06, 0.5, DECK - 0.02, DECK, s, top=deck)
    if kind == "scuttle":                                            # the chips heaped over the rim
        for k, (a, b, c, d) in enumerate(((0.1, 0.9, 0.11, 0.45), (0.2, 0.8, 0.15, 0.4), (0.32, 0.68, 0.19, 0.35))):
            heap = np.array(CHIP, float) + rng.normal(0, 18, (16, 16, 1))
            t = np.ones((16, 16, 4)) * 255.0
            t[..., :3] = np.clip(heap * (1.0 + 0.05 * k), 0, 255)
            t[..., :3][rng.random((16, 16)) < 0.2] = (246, 224, 146)
            side = t.copy()
            side[..., :3] *= 0.86
            p.box(a, b, c, d, DECK + 0.04 * k, DECK + 0.04 * (k + 1), side, top=t)
    if kind == "pan":                                                # its hinged lid down, a bar handle
        lid = SP.steel(rng, 32, 16, (164, 168, 170))
        lid[:1, :, :3] = lid[-1:, :, :3] = lid[:, :1, :3] = lid[:, -1:, :3] = (40, 40, 42)   # its dark rim
        lid[-3:-2, 1:-1, :3] = (70, 72, 74)                           # the hinge line by the display
        p.box(0.07, 0.93, 0.08, 0.48, DECK, DECK + 0.03, SP.flat((60, 62, 64), rng), top=lid)
        black = SP.flat((22, 22, 24), rng)
        p.box(0.22, 0.78, 0.09, 0.12, DECK + 0.04, DECK + 0.08, black)   # the bar handle, 0.94-0.98 m
        for x in (0.22, 0.74):
            p.box(x, x + 0.04, 0.09, 0.12, DECK + 0.03, DECK + 0.04, black)
    elif kind == "pan_open":                                         # the lid up against the case
        lid = SP.steel(rng, 32, 16, (164, 168, 170))
        p.quad((0.07, 0.44, DECK + 0.45), (0.86, 0, 0), (0, 0.04, -0.44), lid, (0, -1, 0.1))
        wire = np.ones((16, 16, 4)) * 255.0                           # the chip basket: wire mesh
        wire[..., :3] = (186, 190, 190)
        wire[1::3, :, 3] = 0
        wire[:, 1::3, 3] = 0
        p.box(0.3, 0.68, 0.14, 0.38, DECK - 0.05, DECK + 0.12, wire, top=wire)
        p.box(0.46, 0.5, 0.02, 0.15, DECK + 0.1, DECK + 0.13, SP.flat((40, 40, 40), rng))   # its handle
    elif kind == "end":
        p.box(0.05, 0.6, 0.1, 0.42, DECK, DECK + 0.04, SP.flat((238, 236, 226), rng, grain=1),
              top=SP.flat((242, 240, 230), rng, grain=1))             # the wrapping paper
    # the display: a warm-lit shelf of food, sloped glass to the customers, the gantry over
    p.box(x0, x1, 0.5, 0.92, DECK, SHELF, s, top=_warm(SP.steel(rng, 32, 32, STEEL), 0.45),
          back=_warm(SP.steel(rng, 32, 8, STEEL), 0.3))
    p.box(x0, x1, 0.9, 0.94, DECK, SHELF + 0.06, s, front=SP.steel(rng, 64, 8, (176, 180, 182)))
    _food(p, rng, x0 + 0.06 if end == "l" else -0.02, x1 - 0.06 if end == "r" else 1.02)
    p.glass((x0, 0.82, 1.52), (x1 - x0, 0, 0), (0, 0.12, -0.46), (236, 214, 170), 0.22, (0, 0.97, 0.25))
    p.box(x0, x1, 0.8, 0.84, 1.52, 1.56, SP.steel(rng, 16, 4, (176, 180, 182)))
    g = SP.steel(rng, 64, 16, (164, 168, 170))
    g[:2, :, :3] = (200, 204, 206)
    g[-2:, :, :3] = (255, 214, 130)                                   # the lamps' glow under its edge
    p.box(x0, x1, 0.1, 0.9, GANTRY[0], GANTRY[1], s, top=SP.steel(rng, 32, 32, (140, 144, 146)), front=g, back=g)
    if end:                                                           # the run's end: a steel cheek, a post
        xe = 0.02 if end == "l" else 0.94
        cheek = SP.steel(rng, 16, 32, STEEL)
        p.box(xe, xe + 0.04, 0.5, 0.94, SHELF, 1.56, cheek)
        p.box(xe, xe + 0.04, 0.12, 0.2, DECK, GANTRY[0], cheek)
        p.box(xe, xe + 0.04, 0.8, 0.88, 1.56, GANTRY[0], cheek)
    return p


def range_counter(rng, till=False):
    """The end of the line: the range's stainless front and worktop, no display; the till on it
    (its display to the customers)."""
    p = SP.Prop(1)
    s = SP.steel(rng, 16, 16, STEEL)
    p.box(0.0, 1.0, 0.08, 0.92, 0.0, 0.08, SP.flat(KICK, rng))
    p.box(0.0, 1.0, 0.08, 0.92, 0.08, DECK, s, front=_customer_front(rng), back=_fryer_front(rng))
    p.box(0.0, 1.0, 0.04, 0.96, DECK, DECK + 0.03, s, top=SP.steel(rng, 32, 32, (166, 170, 172)))
    if till:
        body = SP.flat((196, 190, 176), rng, grain=1.5)
        keys = SP.flat((196, 190, 176), rng, grain=1.5)
        keys[2:14:3, 2:14, :3] = (70, 70, 72)
        p.box(0.3, 0.7, 0.3, 0.62, DECK + 0.03, DECK + 0.15, body, top=keys)
        disp = SP.flat((50, 52, 50), rng)
        disp[3:9, 2:14, :3] = (90, 180, 110)
        p.box(0.4, 0.6, 0.62, 0.68, DECK + 0.15, DECK + 0.29, body, back=disp, front=disp)
    else:
        p.cyl(0.25, 0.7, DECK + 0.03, DECK + 0.15, 0.035, SP.flat((226, 226, 224), rng), SP.flat((150, 152, 154), rng))
        p.cyl(0.36, 0.72, DECK + 0.03, DECK + 0.23, 0.035, SP.flat((92, 48, 20), rng), SP.flat((30, 30, 30), rng))
        p.cyl(0.47, 0.7, DECK + 0.03, DECK + 0.2, 0.032, SP.flat((196, 26, 30), rng), SP.flat((200, 200, 196), rng))
    return p


# --- the tiled serving counter (a smaller shop) -----------------------------------------------------

def _tile_front(rng, w=64, h=58):
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = SP.glazed_tiles(h, w, 64 / 6, WHITE_TILE, rng)
    t[18:29, :, :3] = SP.glazed_tiles(11, w, 64 / 6, NAVY, rng, grout=(60, 70, 96))
    t[h - 6:, :, :3] = KICK
    return t


def counter(rng, what="plain"):
    p = SP.Prop(1)
    side = SP.flat((210, 210, 204), rng)
    p.box(0.0, 1.0, 0.2, 0.86, 0.0, 0.92, side, front=_tile_front(rng))
    p.box(0.0, 1.0, 0.14, 0.92, 0.92, 0.96, SP.steel(rng, 16, 8, STEEL), top=SP.steel(rng, 32, 32, (166, 170, 172)))
    if what == "condiments":
        p.cyl(0.22, 0.62, 0.96, 1.08, 0.035, SP.flat((228, 228, 226), rng), SP.flat((150, 152, 154), rng))  # salt
        p.cyl(0.32, 0.66, 0.96, 1.16, 0.035, SP.flat((92, 48, 20), rng), SP.flat((30, 30, 30), rng))       # vinegar
        p.cyl(0.42, 0.62, 0.96, 1.13, 0.032, SP.flat((196, 26, 30), rng), SP.flat((200, 200, 196), rng))   # sauce
        paper = SP.flat((236, 234, 222), rng, grain=1)
        paper[::3, :, :3] *= 0.94
        p.box(0.6, 0.94, 0.24, 0.52, 0.96, 1.02, paper, top=SP.flat((240, 238, 228), rng, grain=1))
    elif what == "till":
        body = SP.flat((196, 190, 176), rng, grain=1.5)
        keys = SP.flat((196, 190, 176), rng, grain=1.5)
        keys[2:14:3, 2:14, :3] = (70, 70, 72)
        p.box(0.32, 0.72, 0.3, 0.62, 0.96, 1.08, body, top=keys)
        disp = SP.flat((60, 62, 60), rng)
        disp[3:9, 2:14, :3] = (90, 180, 110)
        p.box(0.42, 0.62, 0.32, 0.38, 1.08, 1.22, body, back=disp, front=disp)
    return p


# --- on the walls inside ----------------------------------------------------------------------------

def _menu_board() -> np.ndarray:
    """Big words only (review: the small print was a smudge at the game's scale)."""
    w, h = 123, 48
    img = Image.new("RGBA", (w, h), (244, 244, 240, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 12], fill=NAVY + (255,))
    d.text((w // 2, 6), "FISH & CHIPS", font=FA._font("sans", 10), fill=(250, 250, 250, 255), anchor="mm")
    col = w / 4
    for k, (item, price) in enumerate(MENU):
        x = col * (k % 4) + col / 2
        y = 15 + 17 * (k // 4)
        d.text((x, y + 3), item, font=FA._font("sans", 6), fill=(24, 24, 30, 255), anchor="mm")
        d.text((x, y + 11), price, font=FA._font("sans", 8), fill=(196, 32, 36, 255), anchor="mm")
    d.rectangle([0, 0, w - 1, h - 1], outline=(130, 132, 136, 255))
    return SP.arr(img)


def menu_board(rng):
    p = SP.Prop(2)
    edge = SP.flat((130, 132, 136), rng)
    p.box(0.05, 1.95, T, T + 0.05, 2.12, 2.86, edge, front=_menu_board(), top=edge)
    return p


def chalkboard(rng):
    """A wood-framed blackboard of the day's prices, chalked: a few big words."""
    p = SP.Prop(1)
    w, h = 58, 46
    img = Image.new("RGBA", (w, h), (36, 40, 38, 255))
    d = ImageDraw.Draw(img)
    for text, size, y, col in CHALK:
        d.text((w // 2, y), text, font=FA._font("sans", size), fill=tuple(col or (236, 236, 226)) + (255,), anchor="mm")
    face = SP.arr(img)
    face[..., :3] += rng.normal(0, 3, (h, w, 1))                     # the chalk's smear
    frame = (128, 92, 58)
    face[:3, :, :3] = face[-3:, :, :3] = face[:, :3, :3] = face[:, -3:, :3] = frame
    p.box(0.05, 0.95, T, T + 0.04, 1.2, 1.92, SP.flat(frame, rng), front=np.clip(face, 0, 255))
    return p


def fly_killer(rng):
    p = SP.Prop(1)
    face = SP.flat((196, 198, 198), rng, n=16)
    face[4:12, 1:15, :3] = (96, 150, 255)                         # the blue tubes behind
    face[4:12, 1:15:2, :3] = (140, 142, 146)                      # its grille
    p.box(0.3, 0.7, T, T + 0.09, 1.98, 2.16, SP.flat((186, 188, 188), rng), front=face)
    return p


def queue_rail(rng):
    """A square of chrome queue rail: top and middle rails running on into the next square,
    a post at its middle on a floor plate."""
    p = SP.Prop(1)
    chrome = SP.steel(rng, 8, 8, (196, 200, 202))
    p.box(0.47, 0.53, 0.47, 0.53, 0.0, 1.0, chrome)
    p.box(0.42, 0.58, 0.42, 0.58, 0.0, 0.02, SP.flat((130, 132, 134), rng))
    p.box(0.0, 1.0, 0.48, 0.52, 0.94, 0.99, chrome)
    p.box(0.0, 1.0, 0.485, 0.515, 0.5, 0.53, chrome)
    return p


# --- out the back --------------------------------------------------------------------------------

def potato_peeler(rng):
    """The rumbler: an aluminium drum on its stand, the chute to the front."""
    p = SP.Prop(1)
    alu = SP.steel(rng, 24, 24, (160, 164, 166))
    for x, y in ((0.22, 0.25), (0.72, 0.25), (0.22, 0.7), (0.72, 0.7)):
        p.box(x, x + 0.05, y, y + 0.05, 0.0, 0.42, SP.flat((90, 92, 94), rng))
    side = alu.copy()
    side[::6, :, :3] *= 0.86
    p.cyl(0.5, 0.5, 0.42, 0.95, 0.28, side, SP.steel(rng, 16, 16, (140, 144, 146)))
    p.box(0.42, 0.58, 0.74, 0.92, 0.46, 0.6, alu, top=SP.flat((120, 124, 126), rng))
    p.box(0.46, 0.54, 0.44, 0.56, 0.95, 1.12, SP.flat((60, 62, 64), rng))     # the water feed
    return p


SACKS_TOP = 0.68


def potato_sacks(rng):
    """25 kg paper sacks of potatoes standing on a pallet, their necks folded over."""
    p = SP.Prop(1)
    pallet = SP.flat((150, 116, 76), rng)
    pallet[:, ::5, :3] *= 0.7
    p.box(0.06, 0.94, 0.08, 0.92, 0.0, 0.12, pallet)
    for cx, cy in ((0.28, 0.3), (0.7, 0.3), (0.3, 0.7), (0.72, 0.72)):
        sack = SP.flat((184, 160, 118), rng, n=16, grain=4)
        sack[5:8, :, :3] = (150, 50, 40)                          # the grower's red print round it
        sack[:, ::4, :3] *= 0.92                                   # its creases
        p.cyl(cx, cy, 0.12, 0.62, 0.2, sack, SP.flat((170, 146, 106), rng, grain=4), n=10)
        p.box(cx - 0.14, cx + 0.14, cy - 0.06, cy + 0.06, 0.62, SACKS_TOP, SP.flat((172, 148, 108), rng))
    return p


# --- outside -------------------------------------------------------------------------------------

def _sign_face(lines, ground, ink, w=45, h=37, fish=True):
    img = Image.new("RGBA", (w, h), tuple(ground) + (255,))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=(220, 222, 224, 255))
    for text, size, y in lines:
        d.text((w // 2, y), text, font=FA._font("sans", size), fill=tuple(ink) + (255,), anchor="mm")
    if fish:
        d.ellipse([w // 2 - 9, h - 10, w // 2 + 5, h - 4], fill=(240, 200, 60, 255))
        d.polygon([(w // 2 + 4, h - 7), (w // 2 + 10, h - 11), (w // 2 + 10, h - 3)], fill=(240, 200, 60, 255))
    return SP.arr(img)


def projecting_sign(rng, lines=(("FISH", 11, 9), ("& CHIPS", 8, 20)), ground=NAVY, ink=(250, 250, 250), fish=True):
    """A lit box sign standing out from the front wall at a storey's top (2.2 m to 2.8 m up);
    lettered both sides, each read from its own side."""
    p = SP.Prop(1)
    face = _sign_face(lines, ground, ink, fish=fish)
    edge = SP.flat((200, 202, 204), rng)
    p.box(0.44, 0.56, 0.1, 0.8, 2.2, 2.78, edge, left=face, right=face)
    p.box(0.48, 0.52, 0.0, 0.12, 2.7, 2.74, SP.flat((30, 30, 30), rng))         # the bracket
    p.box(0.48, 0.52, 0.0, 0.12, 2.26, 2.3, SP.flat((30, 30, 30), rng))
    return p


def _fish(w, h, words=("FISH",), size=8, flip=False):
    """A fish's outline in its own paint: a blue-grey back, a pale belly, a yellow tail and
    fin, an eye; lettered along its body. Outside it, see-through. flip: the fish turned the
    other way, its lettering still read left to right (review 2026-10-29: a mirrored face
    read HSIF)."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    body = [2, 2, int(w * 0.78), h - 3]
    d.ellipse(body, fill=(52, 104, 150, 255), outline=(24, 40, 60, 255))
    d.chord([2, h // 2 - 2, int(w * 0.78), h - 3], 0, 180, fill=(196, 214, 222, 255))
    d.polygon([(int(w * 0.72), h // 2), (w - 2, 2), (w - 2, h - 3)], fill=(232, 186, 50, 255), outline=(150, 110, 20, 255))
    d.polygon([(int(w * 0.32), 3), (int(w * 0.5), 0), (int(w * 0.52), 4)], fill=(232, 186, 50, 255))
    d.ellipse([7, h // 2 - 5, 11, h // 2 - 1], fill=(250, 250, 250, 255))
    d.point((9, h // 2 - 3), fill=(0, 0, 0, 255))
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        d = ImageDraw.Draw(img)
    y = h // 2 - (len(words) - 1) * (size // 2 + 1)
    for k, word in enumerate(words):
        d.text((int(w * (0.58 if flip else 0.42)), y + k * (size + 2)), word, font=FA._font("sans", size), fill=(250, 250, 250, 255),
               anchor="mm")
    return SP.arr(img)


def fish_sign(rng):
    """A fish-shaped sign standing out from the front wall on a black bracket, painted both
    sides (each fish swims away from the wall)."""
    p = SP.Prop(1)
    p.quad((0.505, 0.88, 2.78), (0, -0.8, 0), (0, 0, -0.44), _fish(52, 28, ("FISH",), 9), (1, 0, 0))
    p.quad((0.495, 0.08, 2.78), (0, 0.8, 0), (0, 0, -0.44), _fish(52, 28, ("FISH",), 9, flip=True), (-1, 0, 0))
    p.box(0.48, 0.52, 0.0, 0.5, 2.8, 2.83, SP.flat((30, 30, 30), rng))         # the bracket over it
    for y in (0.3, 0.7):
        p.box(0.49, 0.51, y, y + 0.02, 2.72, 2.8, SP.flat((30, 30, 30), rng))   # its hangers
    return p


def fish_plaque(rng):
    """A fish plaque flat on the wall by the fascia, on the pier at the front's end."""
    p = SP.Prop(1)
    face = _fish(56, 28)
    p.quad((0.06, T + 0.03, 2.62), (0.88, 0, 0), (0, 0, -0.44), face, (0, 1, 0))
    # its back, the board's dark timber in its outline (seen on a south or east wall; review r1:
    # turned there the one face looked away and the tile was empty)
    back = np.ascontiguousarray(face[:, ::-1]).copy()
    back[..., :3] = (44, 38, 32)
    p.quad((0.94, T + 0.025, 2.62), (-0.88, 0, 0), (0, 0, -0.44), back, (0, -1, 0))
    return p


def _card(lines, w, h, ground=(250, 250, 246), border=(30, 30, 30)):
    img = Image.new("RGBA", (w, h), tuple(ground) + (255,))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=tuple(border) + (255,))
    for text, face, size, ink, y in lines:
        f = _small(size) if face == "thin" else FA._font(face, size)
        d.text((w // 2, y), text, font=f, fill=tuple(ink) + (255,), anchor="mm")
    return SP.arr(img)


def window_card(rng, kind, back=False):
    """A card inside the shop window, against the glass (the glazed squares of the front).
    back: the south / east wall's, the OPEN card centred as the others (review r1: turned, its
    offset along the wall put it 0.13 of a square from them)."""
    p = SP.Prop(1)
    if kind == "open":
        x = -0.07 if back else 0.0
        face = _card([("OPEN", "sans", 9, (200, 28, 30), 6)], 26, 12, border=(200, 28, 30))
        p.box(0.37 + x, 0.77 + x, T + 0.02, T + 0.03, 1.55, 1.74, SP.flat((250, 250, 246), rng), front=face)
        p.box(0.41 + x, 0.42 + x, T + 0.02, T + 0.03, 1.74, 1.92, SP.flat((180, 180, 180), rng))     # its chain
        p.box(0.72 + x, 0.73 + x, T + 0.02, T + 0.03, 1.74, 1.92, SP.flat((180, 180, 180), rng))
    elif kind == "hours":
        face = _card([("OPEN", "sans", 7, (30, 30, 30), 7), ("7 DAYS", "sans", 7, (196, 32, 36), 18)], 34, 25)
        p.box(0.22, 0.76, T + 0.02, T + 0.03, 1.0, 1.39, SP.flat((250, 250, 246), rng), front=face)
    else:                                                           # "eat in or take away" vinyl
        face = _card([("EAT IN", "sans", 8, (250, 250, 250), 6), ("TAKE AWAY", "sans", 6, (250, 250, 250), 15)],
                     50, 21, ground=NAVY, border=NAVY)
        p.box(0.1, 0.88, T + 0.02, T + 0.03, 1.0, 1.33, SP.flat(NAVY, rng), front=face)
    return p


def a_board(rng, lines, ground=(34, 36, 34), ink=(236, 236, 226), masthead=None):
    """An A-board on the pavement: two boards leaning together, lettered both ways; `masthead`
    (colour, word): a coloured band across its top with the word on it."""
    p = SP.Prop(1)
    w, h = 38, 54
    img = Image.new("RGBA", (w, h), tuple(ground) + (255,))
    d = ImageDraw.Draw(img)
    if masthead:
        d.rectangle([0, 0, w, 13], fill=tuple(masthead[0]) + (255,))
        d.text((w // 2, 7), masthead[1], font=FA._font("sans", 7), fill=(250, 250, 250, 255), anchor="mm")
    d.rectangle([0, 0, w - 1, h - 1], outline=(132, 98, 62, 255) if not masthead else (90, 92, 94, 255), width=2)
    for text, size, y, col in lines:
        d.text((w // 2, y), text, font=FA._font("sans", size), fill=tuple(col or ink) + (255,), anchor="mm")
    face = SP.arr(img)
    p.quad((0.2, 0.52, 0.86), (0.6, 0, 0), (0, 0.2, -0.86), face, (0, 0.86, 0.2))
    p.quad((0.8, 0.48, 0.86), (-0.6, 0, 0), (0, -0.2, -0.86), face.copy(), (0, -0.86, 0.2))
    rim = SP.flat((132, 98, 62) if not masthead else (90, 92, 94), rng)
    p.quad((0.2, 0.48, 0.88), (0.6, 0, 0), (0, 0.04, 0), rim, (0, 0, 1))         # its hinged top
    return p


# --- interior walls -----------------------------------------------------------------------------

def _paint(h, w, rgb, rng, grain=1.4):
    out = np.ones((h, w, 3)) * np.array(rgb, float) + rng.normal(0, grain, (h, w, 1))
    return out


def wall_texture(kind, rng):
    """A storey (192 rows from its top) by two faces (west, north) of 64 columns."""
    h, w = WK.STOREY, 128
    tile = 64 / 6                                                # six to the metre: 6.5 in tiles
    if kind == "chippy_white":                                   # white to the ceiling, a navy band and skirting
        t = SP.glazed_tiles(h, w, tile, WHITE_TILE, np.random.default_rng(1), y0=-h % tile)
        band = slice(int(h - tile * 7), int(h - tile * 6))      # the seventh row up: about 1.1 m
        t[band] = SP.glazed_tiles(band.stop - band.start, w, tile, NAVY, rng, grout=(60, 70, 96))
        t[h - int(tile):] = SP.glazed_tiles(int(tile), w, tile, NAVY, rng, grout=(60, 70, 96))
        t[:6] = _paint(6, w, (232, 232, 226), rng)               # the ceiling's edge
        return t
    if kind == "chippy_cream":                                   # cream tiles to 1.5 m, a green border, paint over
        t = _paint(h, w, (236, 232, 214), rng)
        top = int(h - tile * 9)
        t[top:] = SP.glazed_tiles(h - top, w, tile, CREAM_TILE, rng, y0=0)
        t[top:top + int(tile)] = SP.glazed_tiles(int(tile), w, tile, GREEN_TILE, rng, grout=(70, 96, 80))
        t[top - 2:top] = np.array(GREEN_TILE) * 0.8               # its bullnose edge
        return t
    if kind == "kitchen_white":                                  # the back kitchen: white tiles to 1.8 m
        t = _paint(h, w, (230, 230, 224), rng)
        top = int(h - tile * 11)
        t[top:] = SP.glazed_tiles(h - top, w, tile, WHITE_TILE, rng)
        t[top - 2:top] = (200, 200, 194)
        t[h - 4:] = (60, 60, 60)                                  # a coved vinyl skirting
        return t
    raise KeyError(kind)


WALL_SETS = ("chippy_white", "chippy_cream", "kitchen_white")


# --- preview helpers ---------------------------------------------------------------------------

def _wall_tiles(sheet):
    img = Image.open(WK.sheet_file(sheet + ".png")).convert("RGBA")
    cols = img.width // 128

    def get(name):
        k = int(name.rsplit("_", 1)[1])
        r, c = divmod(k, cols)
        return img.crop((c * 128, r * 256, c * 128 + 128, r * 256 + 256))
    return get


def wall_entry_tiles(entry):
    sheet = entry["tiles"]["West"].rsplit("_", 1)[0]
    get = _wall_tiles(sheet)
    return {k: get(v) for k, v in entry["tiles"].items() if k in ("West", "North", "NorthWest", "WestDoor", "NorthDoor")}



def _paving(rng):
    p = SP.Prop(1)
    slab = SP.flat((150, 150, 144), rng, n=32, grain=3)
    slab[::11, :, :3] *= 0.82
    slab[:, ::11, :3] *= 0.82
    p.quad((0, 0, 0), (1, 0, 0), (0, 1, 0), slab, (0, 0, 1))
    return p.draw()[0]


def shop_front(sc, x0, n, door_at, finish=7, fascia=None, upper="walls_house_uk_01_brick_flemish"):
    """A shop front along a south front: the house wall's N pieces either side, the front's pane,
    start, end and door pieces (shopfronts_uk_01's block `finish`), the fascia over it; an upper
    storey of the wall kit with windows."""
    fr = _wall_tiles("shopfronts_uk_01")
    base = finish * 12
    house = _wall_tiles(upper)
    for x in range(x0 - 1, x0 + n + 1):
        if x < x0 or x >= x0 + n:
            sc.put(x, 1, house(f"{upper}_1"), 1)
        else:
            k = base + (3 if x == x0 else 5 if x == x0 + n - 1 else 7 if x == door_at else 1)
            sc.put(x, 1, fr(f"shopfronts_uk_01_{k}"), 1)
        sc.put(x, 1, house(f"{upper}_{9 if (x - x0) % 2 == 0 else 1}"), 1, z=1)
    if fascia:
        sheets = json.load(open(os.path.join(SP.BUILT, "fascias.json"), encoding="utf-8"))
        ver = next(v for v in sheets["signs"][fascia]["versions"] if v["length"] <= n)
        start = x0 + (n - ver["length"]) // 2
        for i, name in enumerate(ver["N"]):
            sc.put(start + i, 1, _wall_tiles(name.rsplit("_", 1)[0])(name), 2)



def preview_parts(sh):
    """Every tile of the sheet in a row, on a grey ground, for a reviewer."""
    n = len(sh.tiles)
    cols = 12
    img = Image.new("RGBA", (cols * 132 + 8, -(-n // cols) * 262 + 8), (96, 100, 96, 255))
    d = ImageDraw.Draw(img)
    for k, t in enumerate(sh.tiles):
        x, y = 8 + 132 * (k % cols), 4 + 262 * (k // cols)
        img.alpha_composite(Image.fromarray(t), (x, y))
        d.text((x + 2, y + 246), str(k), fill=(255, 255, 0, 255))
    return SP.save(img, f"{sh.name}_sheet")




# --- the sheet -----------------------------------------------------------------------------------

OPP = {"N": "S", "S": "N", "W": "E", "E": "W"}
COUNTER_LIKE = {"W": "fixtures_counters_01_35", "N": "fixtures_counters_01_37",
                "E": "fixtures_counters_01_39", "S": "fixtures_counters_01_33"}
FRYER_LIKE = {"W": "appliances_cooking_01_52", "N": "appliances_cooking_01_53",
              "E": "appliances_cooking_01_54", "S": "appliances_cooking_01_55"}
# the range's fryer works from the side its key names: the fryer and counter it is like face
# that way (vanilla's N fryer backs onto a north wall and is worked from the south)
RANGE_FRYER = {o: FRYER_LIKE[OPP[o]] for o in FRYER_LIKE}
RANGE_COUNTER = {o: COUNTER_LIKE[OPP[o]] for o in COUNTER_LIKE}
# a wall piece: vanilla's wall decoration (a picture), its WallOverlay and attachedW / N
WALL_LIKE = {"W": "walls_decoration_01_34", "N": "walls_decoration_01_35"}
CRATE_LIKE = {"W": "furniture_storage_02_16", "N": "furniture_storage_02_17",
              "E": "furniture_storage_02_18", "S": "furniture_storage_02_19"}
WALL = ("W", "N")
# a wall piece on a south or east wall (a front facing north or west: on the square outside it,
# hung on that square's south / east edge), as vanilla's: Facing N attachedS, Facing W attachedE
BACK_LIKE = {"S": "walls_decoration_01_38", "E": "walls_decoration_01_39"}
BACK = ("S", "E")


def build() -> tuple[SP.Sheet, dict]:
    sh = SP.Sheet(SHEET)
    deck = [["Surface", SP.surface(DECK)]]
    # the range-counter, a square a piece
    for role, kind, end, like in (("uk_range_pan", "pan", None, RANGE_FRYER),
                                  ("uk_range_pan_open", "pan_open", None, RANGE_FRYER),
                                  ("uk_range_scuttle", "scuttle", None, RANGE_COUNTER),
                                  ("uk_range_end_l", "end", "l", RANGE_COUNTER),
                                  ("uk_range_end_r", "end", "r", RANGE_COUNTER)):
        sh.piece(role, lambda r, kind=kind, end=end: range_piece(r, kind, end), like, "Frying Range",
                 extra=deck if like is RANGE_COUNTER else None)
    sh.piece("uk_range_counter", lambda r: range_counter(r), RANGE_COUNTER, "Counter", extra=deck)
    sh.piece("uk_range_counter_till", lambda r: range_counter(r, True), RANGE_COUNTER, "Counter", extra=deck)
    top = [["Surface", SP.surface(0.96)]]
    sh.piece("uk_chippy_counter", lambda r: counter(r), COUNTER_LIKE, "Counter", extra=top)
    sh.piece("uk_chippy_counter_condiments", lambda r: counter(r, "condiments"), COUNTER_LIKE, "Counter", extra=top)
    sh.piece("uk_chippy_counter_till", lambda r: counter(r, "till"), COUNTER_LIKE, "Counter", extra=top)
    sh.piece("uk_chippy_menu", menu_board, WALL_LIKE, "Menu Board", orients=WALL)
    sh.piece("uk_chippy_chalkboard", chalkboard, WALL_LIKE, "Price Board", orients=WALL)
    sh.piece("uk_fly_killer", fly_killer, WALL_LIKE, "Fly Killer", orients=WALL)
    sh.piece("uk_queue_rail", queue_rail, None, "Queue Rail", orients=("N", "W"), extra=[["solidtrans", ""]])
    sh.piece("uk_potato_peeler", potato_peeler, None, "Potato Peeler", extra=[["solidtrans", ""]])
    sh.piece("uk_potato_sacks", potato_sacks, CRATE_LIKE, "Potato Sacks", orients=("N",),
             extra=[["Surface", SP.surface(SACKS_TOP)]])
    sh.parts["uk_potato_sacks"].update({o: sh.parts["uk_potato_sacks"]["N"] for o in ("W", "E", "S")})
    # outside: on the front's wall (attached to it, as a wall decoration)
    sh.piece("uk_chippy_sign", projecting_sign, WALL_LIKE, "Fish & Chips Sign", orients=WALL)
    sh.piece("uk_chippy_fish_sign", fish_sign, WALL_LIKE, "Fish & Chips Sign", orients=WALL)
    sh.piece("uk_chippy_fish_plaque", fish_plaque, WALL_LIKE, "Fish Sign", orients=WALL)
    sh.piece("uk_chippy_card_open", lambda r: window_card(r, "open"), WALL_LIKE, "Sign", orients=WALL)
    sh.piece("uk_chippy_card_hours", lambda r: window_card(r, "hours"), WALL_LIKE, "Sign", orients=WALL)
    sh.piece("uk_chippy_card_eat_in", lambda r: window_card(r, "eat_in"), WALL_LIKE, "Sign", orients=WALL)
    sh.piece("uk_chippy_a_board", lambda r: a_board(r, CHIPPY_BOARD), None, "A-Board", orients=("N", "W"))
    # (2026-10-29) the front's wall pieces for a front facing north or west, appended
    for role, make, name in (("uk_chippy_sign", projecting_sign, "Fish & Chips Sign"),
                             ("uk_chippy_fish_sign", fish_sign, "Fish & Chips Sign"),
                             ("uk_chippy_fish_plaque", fish_plaque, "Fish Sign"),
                             ("uk_chippy_card_open", lambda r: window_card(r, "open", back=True), "Sign"),
                             ("uk_chippy_card_hours", lambda r: window_card(r, "hours"), "Sign"),
                             ("uk_chippy_card_eat_in", lambda r: window_card(r, "eat_in"), "Sign")):
        sh.piece(role, make, BACK_LIKE, name, orients=BACK, merge=True)
    sh.write()
    walls = {}
    for k in WALL_SETS:
        walls[k] = SP.wall_set(WALL_SHEET.format(k), wall_texture(k, np.random.default_rng(7)))
    built = {"sheet": SHEET, "wall_sheets": [WALL_SHEET.format(k) for k in WALL_SETS],
             "furniture": sh.parts, "wall_sets": walls,
             # what goes where (for Build: the integration note)
             "rooms": {"restaurantdining": {
                 "walls": ["chippy_white", "chippy_cream"],
                 # the range-counter across the shop, its fryer's side to the back wall: end_l,
                 # then the middle pieces in this order, repeated, then end_r; a counter at the end
                 "range": {"end_l": "uk_range_end_l", "middle": ["uk_range_scuttle", "uk_range_pan",
                                                                 "uk_range_pan_open", "uk_range_pan"],
                           "end_r": "uk_range_end_r", "line_end": ["uk_range_counter_till", "uk_range_counter"],
                           "behind": 1},
                 "small": ["uk_chippy_counter_till", "uk_chippy_counter", "uk_chippy_counter_condiments"],
                 "back_wall": ["uk_chippy_menu"], "wall": ["uk_chippy_chalkboard", "uk_fly_killer"],
                 "queue": "uk_queue_rail"},
                 "seafoodkitchen": {"walls": ["kitchen_white"], "kit": ["uk_potato_peeler", "uk_potato_sacks"]}},
             "outside": {"sign": ["uk_chippy_fish_sign", "uk_chippy_sign"], "plaque": "uk_chippy_fish_plaque",
                         "window": ["uk_chippy_card_open", "uk_chippy_card_hours", "uk_chippy_card_eat_in"],
                         "a_board": "uk_chippy_a_board"}}
    os.makedirs(SP.BUILT, exist_ok=True)
    with open(os.path.join(SP.BUILT, "chippy.json"), "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1)
    return sh, built


# --- previews ------------------------------------------------------------------------------------

RUN = ["uk_range_end_l", "uk_range_scuttle", "uk_range_pan", "uk_range_pan_open", "uk_range_pan", "uk_range_end_r"]


def _vput(sc, sheet, idx, x, y, layer=3):
    sc.put(x, y, SP.vanilla(sheet, idx), layer)


def preview_interior(sh, built, variant="chippy_white"):
    """From the customers' side: the range-counter across the shop, its fryer's side to the
    back wall (the prep counters, a fridge, the menu over them), the queue rail in front."""
    P = sh.parts
    sc = SP.Scene(11, 8)
    quarry = SP.vanilla("floors_interior_tilesandwood_01", 48)
    lino = SP.vanilla("floors_interior_tilesandwood_01", 16)
    shop = wall_entry_tiles(built["wall_sets"][variant])
    kitchen = wall_entry_tiles(built["wall_sets"]["kitchen_white"])
    SP.room(sc, lino, kitchen, 0, 0, 3, 8)
    SP.room(sc, quarry, shop, 3, 0, 11, 8, door=(3, 1, "W"))
    SP.put_piece(sc, sh, P["uk_chippy_menu"], "N", 5, 0)
    SP.put_piece(sc, sh, P["uk_chippy_menu"], "N", 7, 0)
    _vput(sc, "appliances_refrigeration_01", 22, 4, 0)                 # the back wall: a fridge,
    for x in (5, 6, 7, 8):
        _vput(sc, "fixtures_counters_01", 37, x, 0)                    # the prep counters
    SP.put_piece(sc, sh, P["uk_fly_killer"], "N", 10, 0)
    for x, role in zip(range(4, 10), RUN):
        SP.put_piece(sc, sh, P[role], "N", x, 2)
    SP.put_piece(sc, sh, P["uk_range_counter_till"], "N", 10, 2)
    for x in (5, 6, 7, 8):
        SP.put_piece(sc, sh, P["uk_queue_rail"], "N", x, 5)
    SP.put_piece(sc, sh, P["uk_chippy_chalkboard"], "W", 3, 4)
    SP.put_piece(sc, sh, P["uk_fly_killer"], "W", 3, 6)
    SP.put_piece(sc, sh, P["uk_potato_peeler"], "W", 0, 2)
    SP.put_piece(sc, sh, P["uk_potato_sacks"], "N", 0, 4)
    SP.put_piece(sc, sh, P["uk_potato_sacks"], "N", 1, 5)
    return SP.save(sc.render(), f"chippy_interior_{variant}")


def preview_fryer_side(sh, built, variant="chippy_white"):
    """From the fryer's side, a cutaway: the shop's door end at the back (north), the
    customers and the queue rail beyond the range; the range turned, its fryer's side to the
    camera; the back wall behind the fryer (south) cut away."""
    P = sh.parts
    sc = SP.Scene(9, 7)
    shop = wall_entry_tiles(built["wall_sets"][variant])
    SP.room(sc, SP.vanilla("floors_interior_tilesandwood_01", 48), shop, 0, 0, 9, 7)
    SP.put_piece(sc, sh, P["uk_chippy_chalkboard"], "N", 2, 0)
    SP.put_piece(sc, sh, P["uk_chippy_chalkboard"], "N", 6, 0)
    SP.put_piece(sc, sh, P["uk_fly_killer"], "W", 0, 3)
    for x in (2, 3, 4, 5):
        SP.put_piece(sc, sh, P["uk_queue_rail"], "N", x, 1)
    # turned (fryer's side south): the customers' left is now the camera's right
    for x, role in zip(range(1, 7), RUN[::-1]):
        SP.put_piece(sc, sh, P[role], "S", x, 3)
    SP.put_piece(sc, sh, P["uk_range_counter_till"], "S", 7, 3)
    SP.put_piece(sc, sh, P["uk_potato_sacks"], "N", 0, 6)
    return SP.save(sc.render(), "chippy_interior_fryer_side")


def preview_front(sh, built):
    P = sh.parts
    sc = SP.Scene(9, 4, bg=(84, 96, 104))
    pave = _paving(np.random.default_rng(3))
    for y in range(1, 4):
        for x in range(9):
            sc.put(x, y, pave, 0)
    shop_front(sc, 2, 5, 4, finish=7, fascia="ind_fish_chips_1")
    sc.put(3, 1, SP.tile_of(sh, P["uk_chippy_card_open"]["N"]["0,0"]), 3)
    sc.put(5, 1, SP.tile_of(sh, P["uk_chippy_card_hours"]["N"]["0,0"]), 3)
    sc.put(2, 1, SP.tile_of(sh, P["uk_chippy_card_eat_in"]["N"]["0,0"]), 3)
    sc.put(1, 1, SP.tile_of(sh, P["uk_chippy_fish_plaque"]["N"]["0,0"]), 3)
    sc.put(7, 1, SP.tile_of(sh, P["uk_chippy_fish_sign"]["N"]["0,0"]), 3)
    sc.put(5, 2, SP.tile_of(sh, P["uk_chippy_a_board"]["W"]["0,0"]), 3)
    sc.put(8, 2, SP.vanilla("trashcontainers_01", 21), 3)
    return SP.save(sc.render(), "chippy_front")


def main(argv) -> int:
    sh, built = build()
    print("wrote", SHEET, len(sh.tiles), "and wall sets", ", ".join(built["wall_sheets"]))
    if "--preview" in argv:
        for v in ("chippy_white", "chippy_cream"):
            print(preview_interior(sh, built, v))
        print(preview_fryer_side(sh, built))
        print(preview_front(sh, built))
        print(preview_parts(sh))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
