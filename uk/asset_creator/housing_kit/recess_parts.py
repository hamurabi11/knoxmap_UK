"""Recessed-balcony fronts in two more blocks' materials (recessbal package, 2026-11-19).

    python recess_parts.py [--out DIR] [--build]   (KnoxMap's Python)

The user: put the slab block's recessed ("inner") balconies on the point tower (uk_council_tower)
and the 1960s-70s system-built low-rise flats (uk_flats_60s_system). The balcony itself is the
slab's (slab_tower.py: the recess pieces, the rail, the washing, the dish); only the solid front
under the rail changes, so it reads as the block's own: look-only, open-licence photos in
asset_creator/reference/housing_periods/recessed_balconies (Holy Rood, Sturminster and Horatia
Houses, Hawthorn Crescent) and flats_periods 26 (Havant: sage spandrel-panel blocks with their
balconies set in behind fronts of the same sage panels) and 29.

One sheet, fixtures_recess_uk_01 (8 x 3), drawn as slab_tower.py's upstands (planes in metres on
their square, roof_porch.Scene, every pixel's depth into the DEPTH_ sheet): slot
8 m + 2 k + side, m the material (FRONTS), k the kind (KINDS), side 0 a West wall's piece (the
block's east face), 1 a North wall's (its south face):

    panel     the tower's exposed-aggregate precast panel (housing_kit.concrete_panel_tower): a
              storey-high grey-buff panel's lower part, its floor joint at the foot, a lit coping
    spandrel  the system-built block's sage-grey spandrel panel (flatart.buff_spandrel): the band
              under its cills carried across the balcony, its white frame, the slab's pale edge

    kinds     plain, washing a, washing b, an early Sky dish (slab_tower's, over this front)

Slots 16-23, the far faces' balconies (a flat whose living room is on the block's north or west
side: tbx._recess_far): one picture a square, 16 + 4 m + 2 n + side (n 0 the first square along
the wall, 1 the next): the balcony's concrete floor (lit at its open front, darker at the back),
the front's inner face (the material's plain concrete) and rail on the square's own N / W edge,
and on the first square the recess's shadow on its side wall.

Slots 24-31 (recessart package, 2026-11-19; the sheet 8 x 4): the slab's balcony square (its floor,
the shade on its back and side walls) with a lighter, tinted shade for these blocks, so the recess's
walls read in the face's own material and the door shows: 24 + 4 m + 2 n + side, as 16-23. No
collision (as fixtures_slab_uk_01's 10-13).

Slots 0-23 all collideW / collideN, not hoppable (as fixtures_slab_uk_01's upstands). A void flat's boarded
balcony (slab_tower's, 1 on a block of 24+ balconies) stays on the slab's sheet.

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
import slab_tower as S  # noqa: E402

F = RP.F
SHEET = "fixtures_recess_uk_01"
FRONTS = ("panel", "spandrel")                       # regional_uk.RECESS_FRONTS
KINDS = ("plain", "washing_a", "washing_b", "dish")  # regional_uk.RECESS_KINDS
FAR = 8 * len(FRONTS)                                # regional_uk.RECESS_FAR
SHADE = FAR + 4 * len(FRONTS)                        # regional_uk.RECESS_SHADE
SIZE = SHADE + 4 * len(FRONTS)
ORDER = HK.ORDER

PANEL = (158, 155, 143)          # housing_kit.concrete_panel_tower's face (photos ~155,153,142 lit)
SPANDREL = (150, 156, 136)       # flatart.SPANDREL (Havant ~155,157,133)
FRAME = (226, 226, 222)          # its white frame (flatart.buff_spandrel)
FRAME_FOOT = (206, 206, 202)
SLAB_EDGE = (196, 198, 194)      # flatart.SLAB_EDGE
DISH = (0.34, (200, 200, 196))   # a 60 cm early Sky minidish, light grey (review 1: the slab's read large, white)
FLOORS = {"panel": S.FLOOR, "spandrel": (146, 146, 142)}   # each block one concrete family (review 1)


def panel_face(rng):
    """The tower's precast panel as a balcony front (64 rows for the upstand's 0.875 m, row 0 its
    top): the wall's aggregate (dark and pale chips, each panel its own tone), a lit coping arris
    and its drip, dirt gathering above the floor joint and the joint itself at the foot (the wall
    kit's, so the floor line runs on across the recess), two short rain streaks."""
    face = np.zeros((64, 64, 4))
    face[..., :3] = np.array(PANEL, float) * rng.uniform(0.97, 1.03)
    face[..., :3] += rng.normal(0, 2.0, (64, 64, 1))
    chips = rng.random((64, 64))
    face[chips < 0.03, :3] *= 0.91
    face[(chips > 0.03) & (chips < 0.07), :3] *= 1.05
    face[..., :3] *= (1 - 0.03 * np.arange(64) / 64)[None, :, None]   # a little shaded across
    face[:2, :, :3] *= 1.08                                          # the coping's lit arris
    face[2:4, :, :3] *= np.array([0.80, 0.92])[:, None, None]        # its drip: the front its own precast unit
    for x in rng.choice(58, 2, replace=False) + 3:                   # rain streaks off the coping
        n = int(rng.integers(14, 30))
        face[4:4 + n, x:x + 2, :3] *= np.linspace(0.9, 1.0, n)[:, None, None] * np.array((0.96, 0.99, 0.95))
    face[-14:-4, :, :3] *= np.linspace(1.0, 0.88, 10)[:, None, None]  # dirt above the floor joint
    face[-4:, :, :3] *= np.array([0.86, 0.5, 0.42, 0.9])[:, None, None]   # the floor joint (as the wall)
    face[..., 3] = 255
    top = S._tex(np.array(PANEL) * 0.9, 8, 64, rng, 1.5)
    return np.clip(face, 0, 255), top


def spandrel_face(rng):
    """The system-built block's spandrel band as a balcony front: its white frame at the top (the
    coping), the sage-grey enamelled panel with a faint vertical grain and the frame's shadow under
    its top, the frame's foot, then the floor slab's pale edge (the wall kit's rows 137-191 of a
    storey, so the band runs on across the recess); a joint at the metre's edge."""
    face = np.zeros((64, 64, 4))
    face[..., :3] = np.array(SPANDREL, float) * 1.02                  # (review 1: as the wall band, +-3)
    face[..., :3] += rng.normal(0, 2.0, (64, 64, 1))
    face[:, 1::4, :3] *= 0.98                                        # the board's grain (calmer: review 1)
    face[:3, :, :3] = FRAME                                          # the frame over it: the coping
    face[3:5, :, :3] *= 0.82                                         # the frame's shadow on the panel
    face[3:55, :1, :3] = np.array(SPANDREL, float) * 1.12              # a thin joint, not a white side frame
    face[55:57, :, :3] = FRAME_FOOT                                  # the frame's foot
    face[57:, :, :3] = np.array(SLAB_EDGE, float) + rng.normal(0, 2.0, (7, 64, 1))   # the slab's edge
    face[57, :, :3] *= 1.04
    face[63, :, :3] *= 0.84
    face[..., 3] = 255
    top = S._tex(np.array(FRAME) * 0.9, 8, 64, rng, 1.2)
    return np.clip(face, 0, 255), top


MAKERS = {"panel": panel_face, "spandrel": spandrel_face}


def front_piece(front, kind, side):
    rng = np.random.default_rng(131 + 17 * FRONTS.index(front) + 3 * KINDS.index(kind) + side)
    face, top = MAKERS[front](rng)
    sc = RP.Scene(bool(side))
    S._upstand(sc, rng, kind, face=face, top=top, dish=DISH)
    return sc.render(0, True, True)


def far_piece(front, side, first):
    """A far-face balcony square (its open front its own N / W edge, at the wall line): the floor
    lit at the front and shading to the back, the side wall's shadow (first square), the front's
    inner face in the material's plain concrete, the rail over it."""
    rng = np.random.default_rng(171 + 7 * FRONTS.index(front) + 2 * side + first)
    rgb = np.array(PANEL if front == "panel" else SLAB_EDGE, float) * 0.86
    sc = RP.Scene(bool(side))
    fl = S._tex(FLOORS[front], 64, 64, rng, 2.0)
    fl[..., :3] *= np.linspace(0.96, 0.62, 64)[None, :, None]    # out from the open front: darker at the back
    sc.quad((0.0, 0.0, 0.004), (1.0, 0, 0), (0, 1.0, 0), fl, light=1.0)
    if first:
        sh = np.zeros((192, 64, 4))
        sh[..., :3] = (40, 36, 32)                                    # a tinted, softer shade (review 1: read as a hole)
        sh[..., 3] = np.clip(np.linspace(150, 110, 192), 0, 255)[:, None] * np.linspace(0.7, 1.0, 64)[None, :]
        sc.quad((0.0, RP.WALL + 0.004, 3.0), (1.0, 0, 0), (0, 0, -3.0), sh, kind="soft")
    inner = S._tex(rgb, 64, 64, rng, 1.8)
    inner[:2, :, :3] *= 1.06                                      # the coping's edge
    inner[-3:, :, :3] *= 0.86                                     # dirt at its foot
    S._upstand(sc, rng, "plain", face=inner, top=S._tex(rgb * 1.04, 8, 64, rng, 1.2))
    return sc.render(0, True, True)


def shade_piece(front, side, first):
    """(recessart) The slab's recess piece (slab_tower.recess_piece: the balcony square's floor, the
    shade on its back wall and, on the first square, its side wall) with a lighter, tinted shade, so
    the recess's walls read in the face's own material (the panel, the brick) and its door shows:
    on the tower's panel about three fifths of the wall's tone at the head, a third at the foot,
    on the low-rise's brick less (the slab's: three quarters to a half)."""
    rng = np.random.default_rng(271 + 7 * FRONTS.index(front) + 2 * side + first)
    sc = RP.Scene(bool(side))
    fl = S._tex(FLOORS[front], 64, 64, rng, 2.0)
    fl[..., :3] *= np.linspace(0.70, 0.96, 64)[None, :, None]    # out from the back wall: darker at the back
    fl[:, :2, :3] *= 0.85
    sc.quad((0.0, 0.0, 0.004), (1.0, 0, 0), (0, 1.0, 0), fl, light=1.0)
    rows = 192
    tint = SHADE_TINT[front]
    sh = np.zeros((rows, 64, 4))
    sh[..., :3] = tint
    sh[..., 3] = np.linspace(*SHADE_BACK[front], rows)[:, None]       # under the slab, then lighter
    sc.quad((RP.WALL + 0.004, 0.0, 3.0), (0, 1.0, 0), (0, 0, -3.0), sh, kind="soft")
    if first:
        side_sh = np.zeros((rows, 64, 4))
        side_sh[..., :3] = tint
        side_sh[..., 3] = (np.linspace(*SHADE_SIDE[front], rows)[:, None]
                           * np.linspace(1.0, 0.6, 64)[None, :])                  # lighter towards the open front
        sc.quad((0.0, RP.WALL + 0.004, 3.0), (1.0, 0, 0), (0, 0, -3.0), side_sh, kind="soft")
    return sc.render(0, True, True)


SHADE_TINT = {"panel": (44, 40, 36), "spandrel": (40, 40, 36)}    # (far_piece's warm shade; neutral)
# alpha, head to foot: the back wall's, the side wall's (review 1: on the pale tower panel the recess
# vanished at 1x, the photos' dark slots; the brick low-rise reads with less)
SHADE_BACK = {"panel": (150, 95), "spandrel": (110, 60)}
SHADE_SIDE = {"panel": (130, 85), "spandrel": (120, 70)}


def tiles():
    """[(tile, depth picture)] in slot order."""
    out = [None] * SIZE
    for m, front in enumerate(FRONTS):
        for n in (0, 1):
            for side in (0, 1):
                t, d = far_piece(front, side, 1 - n)
                out[FAR + 4 * m + 2 * n + side] = (t, RP._depth_of(t, d))
    for m, front in enumerate(FRONTS):
        for k, kind in enumerate(KINDS):
            for side in (0, 1):
                t, d = front_piece(front, kind, side)
                out[8 * m + 2 * k + side] = (t, RP._depth_of(t, d))
    for m, front in enumerate(FRONTS):         # (recessart) the lighter recess pieces: 24 + 4 m + 2 n + side
        for n in (0, 1):
            for side in (0, 1):
                t, d = shade_piece(front, side, 1 - n)
                out[SHADE + 4 * m + 2 * n + side] = (t, RP._depth_of(t, d))
    return out


def slots() -> list:
    """Every piece its wall edge's collision (West collideW, North collideN; no Hoppable)."""
    return [{"props": [["collideW" if i % 2 == 0 else "collideN", ""],       # (sight passes: walk_balconies.RAIL_PROPS)
                       ["transparentW" if i % 2 == 0 else "transparentN", ""],
                       ["HoppableW" if i % 2 == 0 else "HoppableN", ""]]} if i < SHADE else None   # (recessart)
            for i in range(SIZE)]


def write(out_dir: str | None) -> list:
    """fixtures_recess_uk_01 (+ DEPTH_, slots) into Tile_creator's build/sheets, and into
    `out_dir` (a staging folder) as well when given."""
    import shutil
    from sheet_paths import sheet_file
    made = tiles()
    paths = [sheet_file(f) for f in (SHEET + ".png", f"DEPTH_{SHEET}.png", SHEET + ".slots.json")]
    F.write_sheet(paths[0], [p[0] for p in made])
    F.write_sheet(paths[1], [p[1] for p in made])
    with open(paths[2], "w", encoding="utf-8") as f:
        json.dump(slots(), f)
    print("wrote", SHEET, len(made), "slots")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for p in paths:
            shutil.copyfile(p, os.path.join(out_dir, os.path.basename(p)))
    return [SHEET]


def write_order() -> None:
    raw = open(ORDER, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    have = json.loads(raw)
    if SHEET not in have:
        text = json.dumps(have + [SHEET], indent=1)
        open(ORDER, "wb").write((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out is None and "--build" not in sys.argv:
        print("give --out DIR (a staging folder) or --build (Tile_creator's sheets and the pack order)")
        return 2
    write(out)
    if "--build" in sys.argv:
        write_order()
    return 0


if __name__ == "__main__":
    sys.exit(main())
