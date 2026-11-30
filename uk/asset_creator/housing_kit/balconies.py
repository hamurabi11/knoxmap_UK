"""Balconies and communal-entrance pieces for KnoxMap UK blocks of flats (flats package, 2026-11-17).

    python balconies.py [--out DIR] [--build]   (KnoxMap's Python)

Drawn as ed5_details.py draws its wall pieces: planes in metres on their square with a depth test
(roof_porch.py's Scene: walls.py's camera), every pixel's depth into the DEPTH_ sheet. Side 0 a
West wall (the building's east face: the piece on the square east of it), 1 a North wall (the
building's south face: the piece on the square south of it). Laid by Build on the upper storeys of
a block's camera-facing fronts (knoxbuild/tbx.py `_lay_flats_parts`, regional_uk.flats_kit), never
over a road or pavement. One sheet, fixtures_balconies_uk_01 (8 x 4):

   0-23  balconies b (BALCONIES) at 8 b + 4 side + piece, piece (PIECES) mid, start (its end rail
         at the square's start along the wall: north on a West wall, west on a North one), end,
         single (both end rails): a slab on the storey's floor line, a railing round its edge.
           pw_steel     1950s-60s council: a thin concrete slab 0.9 m out, dark green painted steel
                        balusters under a flat top rail (reference/flats 01-03)
           e80_white    1980s: a slab 0.8 m out, white painted steel railing, close bars (05, 06)
           period_iron  Edwardian mansion block: a stone slab 0.75 m out on two white shaped
                        brackets, black iron railing with scroll heads (08, 09)
  24-27  Juliet guards j (JULIETS) at 24 + 2 j + side: across the foot of the square's window
         (window_dress.hole's opening), 0.15 m out: black steel bars (80s, 07), black iron with a
         scroll band (period)
  28-31  a door-entry panel (brushed steel, a column of call buttons, a speaker grille) beside a
         block's communal door at 28 + 2 hand + side: on the square before the door along the wall
         (hand 0: the panel at that square's door end) or after it (hand 1) (reference/flats 10)

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the photos (look-only:
asset_creator/reference/flats/catalogue.json, Geograph photos, CC BY-SA 2.0).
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
SHEET = "fixtures_balconies_uk_01"
SIZE = 32

BALCONIES = ("pw_steel", "e80_white", "period_iron")
PIECES = ("mid", "start", "end", "single")
JULIETS = ("black", "iron")
BALCONY, JULIET, PANEL = 0, 24, 28

CONCRETE = (190, 188, 180)           # a council slab's edge (reference 02-03: a pale line)
STONE = (204, 198, 184)
GREEN = (32, 66, 56)                 # painted steel (01: about 25,80,69; review: darker against Fletton)
WHITE = (226, 228, 228)              # 06: about 220,224,227
IRON = (30, 28, 30)
STEEL = (122, 128, 126)              # an entry panel's brushed steel (10: about 75,81,79 in shade)

# per kind: (slab out from the wall, slab thickness, slab colour, rail colour, bar spacing m,
#            rail height, top rail depth)
KINDS = {
    "pw_steel": (0.90, 0.16, CONCRETE, GREEN, 0.11, 1.00, 0.05),
    "e80_white": (0.80, 0.12, (214, 212, 204), WHITE, 0.09, 1.00, 0.04),
    "period_iron": (0.75, 0.12, STONE, IRON, 0.13, 0.95, 0.06),
}


def _rng(seed):
    return np.random.default_rng(seed)


def _flat(rgb, h=4, w=4, rng=None, sigma=0.0):
    t = np.zeros((h, w, 4))
    t[..., :3] = rgb
    if rng is not None and sigma:
        t[..., :3] += rng.normal(0, sigma, (h, w, 1))
    t[..., 3] = 255
    return t


def bars_tex(length_m, height_m, rgb, spacing, scroll=False, mid_rail=None, seed=0):
    """A railing's bars as a texture (rows down, 64 px a metre): a bar every `spacing`, 1 px wide
    (2 for the iron's), a bottom rail; `scroll`: a band of small loops under the top rail and over
    the bottom (the iron's: one band of 3 x 3 px loops under the top rail, review); `mid_rail`: a rail that far up (m)."""
    h, w = max(4, int(round(height_m * PX))), max(2, int(round(length_m * PX)))
    t = np.zeros((h, w, 4))
    col = np.array(rgb, float)
    step = max(3, int(round(spacing * PX)))
    for c in range(step // 2, w, step):
        t[:, c, :3] = col
        t[:, c, 3] = 255
        if scroll and c + 1 < w:
            t[:, c + 1, :3] = col * 0.9
            t[:, c + 1, 3] = 255
    t[-2:, :, :3] = col                                 # the bottom rail
    t[-2:, :, 3] = 255
    if mid_rail:
        r = h - int(round(mid_rail * PX))
        t[r:r + 1, :, :3] = col
        t[r:r + 1, :, 3] = 255
    if scroll:                                          # loops between the bars, top and foot
        for band in (6,):
            for c in range(step // 2 + step // 2, w, step):
                for (dy, dx) in ((0, -1), (0, 0), (0, 1), (1, -1), (1, 1), (2, -1), (2, 0), (2, 1)):   # a 3 x 3 loop
                    y, x = band + dy, c + dx
                    if 0 <= y < h and 0 <= x < w:
                        t[y, x, :3] = col
                        t[y, x, 3] = 255
            t[band - 2, :, :3] = col
            t[band - 2, :, 3] = 255
    return t


def balcony_piece(kind, side, piece):
    out, thick, slab, rail, spacing, top, tr = KINDS[kind]
    rng = _rng(7 + BALCONIES.index(kind))
    sc = RP.Scene(bool(side))
    end0 = piece in ("start", "single")
    end1 = piece in ("end", "single")
    # the slab runs the whole square (a run of pieces is one balcony); a single or end piece stops
    # a little short of the square's end, as the photos' slabs stop past the window
    a0 = 0.08 if end0 else 0.0
    a1 = 0.95 if end1 else 1.0          # (review: flush with the corner post)
    edge = _flat(slab, 8, 48, rng, 3.0)
    edge[0, :, :3] *= 1.10                              # the slab's lit arris
    edge[-1, :, :3] *= 0.80
    sc.box(WALL, out, a0, a1, -thick, 0.0, edge, top=tuple(np.array(slab) * 0.72))   # (review: a mid-grey floor)
    if kind == "period_iron":                            # a moulded edge, and two white brackets
        sc.box(out - 0.02, out + 0.03, a0 - (0.03 if end0 else 0), a1 + (0.03 if end1 else 0),
               -thick - 0.04, -thick + 0.02, (226, 222, 210))
        for a in ((0.16,) if end0 else ()) + ((0.84,) if end1 else ()):
            for k in range(4):                           # a white corbel: the slab's depth at the top, 0.4 of it at the foot
                o1 = WALL + (out - WALL) * (1 - 0.6 * (k / 3) ** 1.3)    # (0.32 m deep: a deeper one is cut by
                sc.box(WALL, o1, a - 0.05, a + 0.05, -thick - 0.08 * (k + 1), -thick - 0.08 * k, (226, 222, 210))  # the tile's foot)
    # the railing: front, and its end returns
    scroll = kind == "period_iron"
    mid = 0.45 if kind == "pw_steel" else None
    front = bars_tex(a1 - a0, top, rail, spacing, scroll, mid, seed=3)
    sc.quad((out - 0.03, a0, top), (0, a1 - a0, 0), (0, 0, -top), front, light=1.0)
    for a, on in ((a0 + 0.005, end0), (a1 - 0.005, end1)):
        if on:
            ret = bars_tex(out - 0.03 - WALL, top, rail, spacing, scroll, mid, seed=4)
            sc.quad((WALL, a, top), (out - 0.03 - WALL, 0, 0), (0, 0, -top), ret, light=0.86)
            sc.box(WALL, out, a - 0.015, a + 0.015, top - tr * 0.5, top + tr * 0.5, rail)
            sc.box(out - 0.06, out, a - 0.02, a + 0.02, 0.0, top, rail)    # the corner post
    # the top rail: a flat bar (council, 80s) or a rounded handrail (iron)
    sc.box(out - 0.03 - tr / 2, out - 0.03 + tr / 2, a0, a1, top - 0.03, top + 0.01, rail)
    return sc.render(0, True, True)


def juliet_piece(j, side):
    import window_dress as WD
    u0, u1, _vt, vb = WD.hole(9, side)
    a0, a1 = u0 / PX - 0.05, u1 / PX + 0.05
    cill = 3 - vb / PX
    h = 0.52
    sc = RP.Scene(bool(side))
    o = WALL + 0.15
    col = IRON if j == 1 else (40, 40, 42)
    front = bars_tex(a1 - a0, h, col, 0.10 if j == 0 else 0.09, scroll=j == 1, seed=11 + j)
    sc.quad((o, a0, cill + h), (0, a1 - a0, 0), (0, 0, -h), front, light=1.0)
    for a in (a0, a1):                                    # its ends, back to the wall
        sc.box(WALL, o + 0.02, a - 0.012, a + 0.012, cill + h - 0.03, cill + h + 0.01, col)
        sc.box(WALL, o + 0.02, a - 0.012, a + 0.012, cill + 0.02, cill + 0.05, col)
        sc.box(o - 0.02, o + 0.02, a - 0.015, a + 0.015, cill, cill + h, col)
    sc.box(o - 0.02, o + 0.02, a0, a1, cill + h - 0.03, cill + h + 0.01, col)          # the top rail
    return sc.render(0, True, True)


def panel_piece(hand, side):
    """A door-entry panel 0.16 x 0.34 m, its middle 1.4 m up, 0.12 m from the door's jamb on the
    square beside the door: brushed steel, a column of call buttons and a speaker grille."""
    rng = _rng(31 + hand)
    pw, ph = 0.16, 0.34
    a0 = 1.0 - 0.12 - pw if hand == 0 else 0.12
    z0 = 1.40 - ph / 2
    hp, wp = int(round(ph * PX)), int(round(pw * PX))
    t = _flat(STEEL, hp, wp, rng, 3.0)
    t[:, :, :3] *= np.linspace(1.08, 0.92, wp)[None, :, None]   # brushed, lit from the left
    t[2:7, 2:-2, :3] = (52, 54, 54)                     # the speaker grille
    t[3:6:2, 2:-2, :3] = (92, 96, 96)
    for r in range(9, hp - 3, 3):                       # the call buttons, a name strip by each
        t[r:r + 2, 2:4, :3] = (200, 204, 204)
        t[r:r + 2, 5:-2, :3] = (228, 226, 214)
    t[0, :, :3] *= 1.12
    t[-1, :, :3] *= 0.75
    t[:, -1, :3] *= 0.8
    sc = RP.Scene(bool(side))
    sc.box(WALL, WALL + 0.03, a0, a0 + pw, z0, z0 + ph, t, top=(150, 154, 152))
    return sc.render(0, True, True)


def tiles() -> list:
    out = [None] * SIZE
    for b, kind in enumerate(BALCONIES):
        for side in (0, 1):
            for p, piece in enumerate(PIECES):
                out[BALCONY + 8 * b + 4 * side + p] = balcony_piece(kind, side, piece)
    for j in range(len(JULIETS)):
        for side in (0, 1):
            out[JULIET + 2 * j + side] = juliet_piece(j, side)
    for hand in (0, 1):
        for side in (0, 1):
            out[PANEL + 2 * hand + side] = panel_piece(hand, side)
    return out


def slots() -> list:
    """(flats2 package) Each balcony and Juliet piece the collision of its wall edge (a West wall's
    piece collideW, a North wall's collideN): a French door behind one opens, but nobody steps off
    an upper storey; the entry panels decoration, no properties."""
    out = [None] * SIZE
    for i in range(BALCONY, JULIET):
        out[i] = {"props": [["collideW" if (i // 4) % 2 == 0 else "collideN", ""]]}
    for i in range(JULIET, PANEL):
        out[i] = {"props": [["collideW" if i % 2 == 0 else "collideN", ""]]}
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
    F.write_sheet(path(f"DEPTH_{SHEET}.png"), [blank if p is None else RP._depth_of(*p) for p in made])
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
