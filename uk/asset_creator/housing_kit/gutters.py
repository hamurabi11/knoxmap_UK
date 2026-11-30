"""Eaves gutters and plastic downpipes for KnoxMap UK houses (Mapping: gutters, phase 1).

    python gutters.py   (KnoxMap's Python)

Vanilla B42 draws no gutters: a roof's eave is the bottom edge of its slope tile
(roofs_02 SlopeS1 / roofs_30_02 Slope30S1: the south edge of the square, at the
floor of the roof's level, i.e. the top of the wall under it), outlined dark.
Its roofs_accents_* sheets are flat-roof edge trims laid by hand, not gutters.

Here a gutter is a wall attachment, like the downpipes (drain_kit.py): drawn on
the top storey, on the square just outside the eave (the square whose North or
West wall is the eave's wall), in front of the wall's face and just under the
eave line, so the roof tile's edge (the level above) meets its back edge. Each
sprite has its depth picture, so in the game a hopper in front of the fascia
shows over it whatever the layers' order.

Sheets (Tile_creator/build/sheets/...):

- trims_gutter_uk_01: six variants of eight slots (variant v: slots 8 v + k)
      v 0 cast iron, ogee, black, no fascia      (Georgian, Victorian, Edwardian)
      v 1 cast iron, ogee, black, white fascia   (Georgian / Victorian with a painted eaves board)
      v 2 plastic half-round, black, no fascia   (1960s on, re-guttered older houses)
      v 3 plastic half-round, black, white fascia (post-war, inter-war re-guttered, 1980s-90s)
      v 4 uPVC square-line, white, no fascia
      v 5 uPVC square-line, white, white fascia  (1970s-90s)
  k 0 south eave run (a North wall's square: along x)       k 4 the corner square: S and E runs meet (a hip)
    1 east eave run (a West wall's square: along y)         5 the corner square: the S run's east stop end
    2 south run, a stop end at its west (start) end         6 the corner square: the E run's south stop end
    3 east run, a stop end at its north (start) end         7 an inner corner (one square: N and W walls)
- drains_uk_02: plastic downpipes in drains_uk_01's layout ([side W, N][near start, end]
  [foot, middle, top, one storey]; 16 slots), slots 0-15 black, 16-31 white: a 68 mm pipe,
  a socket at each storey's joint, a straight top into the gutter's outlet (no hopper).

Geometry: wall coordinates (out from the wall's face, along it, up), metres, 64 px
a metre as walls.py; the eave line at z = 3 m over the top storey's floor.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MAKERS = os.path.normpath(os.path.join(HERE, "..", "listed_building_maker", "makers"))
sys.path.insert(0, MAKERS)
import wall_kit as WK  # noqa: E402

W, F = WK.W, WK.F
SHEET = "trims_gutter_uk_01"
DRAINS = "drains_uk_02"
PREVIEW = os.path.join(HERE, "preview")
FACE = 2 / 64                    # a house wall's outer face (house_walls.T)
ZT = 3.0                         # the eave line: the wall's top, the roof's floor
TOP = ZT - 0.008                 # the gutter's top edge, just under the roof tile's edge
FASCIA_H = 0.17                  # a fascia board, 0.17 m deep
FASCIA_T = 0.022
STOP_PAST = 0.03                 # a stop end stands this far past the wall's corner

# materials: front (lit like a North face), bead (the lit roll along the top), upper,
# shade (its underside), inside (the channel seen from above)
MATERIALS = {
    "iron": dict(front=(40, 40, 43), bead=(128, 130, 136), upper=(70, 71, 76), shade=(20, 20, 22), inside=(16, 16, 18)),
    "black": dict(front=(44, 44, 46), bead=(118, 118, 122), upper=(66, 66, 70), shade=(24, 24, 26), inside=(18, 18, 20)),
    "white": dict(front=(226, 226, 222), bead=(252, 252, 250), upper=(238, 238, 234), shade=(168, 168, 166),
                  inside=(112, 112, 110)),
}
WHITE_FASCIA = (236, 236, 232)   # dormers.py's white fascia
EAVE_SHADOW = (34, 31, 30)


def ogee(m):
    """A cast-iron OG gutter, 0.088 x 0.06 m: bead, cove, the ogee's swell, its underside."""
    return [(0.0, 0.008, -0.014, 0.0, m["front"]),            # the back lip
            (0.008, 0.074, -0.030, -0.012, m["inside"]),       # the channel
            (0.070, 0.085, -0.014, 0.0, m["bead"]),            # the bead along its front edge
            (0.060, 0.078, -0.026, -0.014, m["shade"]),        # the cove under it
            (0.0, 0.088, -0.046, -0.026, m["upper"]),          # the swell
            (0.012, 0.072, -0.060, -0.046, m["shade"])]        # the flat sole


def half_round(m):
    """A plastic half-round gutter, 0.08 x 0.055 m."""
    return [(0.0, 0.008, -0.012, 0.0, m["front"]),
            (0.008, 0.068, -0.030, -0.010, m["inside"]),
            (0.066, 0.080, -0.012, 0.0, m["bead"]),
            (0.010, 0.079, -0.030, -0.012, m["upper"]),
            (0.020, 0.070, -0.045, -0.030, m["front"]),
            (0.034, 0.056, -0.055, -0.045, m["shade"])]


def square_line(m):
    """A uPVC square-line gutter, 0.082 x 0.058 m: a flat front, a lit top edge."""
    return [(0.0, 0.008, -0.010, 0.0, m["front"]),
            (0.008, 0.070, -0.030, -0.008, m["inside"]),
            (0.068, 0.082, -0.010, 0.0, m["bead"]),
            (0.0, 0.082, -0.052, -0.010, m["front"]),
            (0.010, 0.076, -0.058, -0.052, m["shade"])]


VARIANTS = [("iron", ogee, False), ("iron", ogee, True), ("black", half_round, False), ("black", half_round, True),
            ("white", square_line, False), ("white", square_line, True)]
VARIANT_NAMES = ["cast_iron", "cast_iron_fascia", "black", "black_fascia", "white", "white_fascia"]


class Sprite:
    """One 128 x 256 sprite drawn from world boxes, depth-tested (nearer: smaller depth value)."""

    def __init__(self):
        self.out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
        self.depth = np.full((F.TILE_H, F.TILE_W), np.nan)

    def face(self, origin, a, b, rgb, light, alpha=255):
        tex = np.dstack([np.full((4, 4, 3), rgb, float), np.full((4, 4), 255.0)])
        o = np.zeros_like(self.out)
        d = np.full_like(self.depth, np.nan)
        W._draw(o, origin, a, b, tex, light, depth=d)
        new = (o[..., 3] > 0) & (np.isnan(self.depth) | (d < self.depth - 1e-6))
        if alpha < 255:                                    # a shadow on the wall: only over nothing drawn yet
            new &= self.out[..., 3] == 0
            o[..., 3] = np.where(new, alpha, 0)
        self.out[new] = o[new]
        self.depth[new] = d[new]

    def box(self, x0, x1, y0, y1, z0, z1, rgb):
        """The faces the camera sees: south (+y), east (+x), top."""
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            return
        self.face((x0, y1, z1), (x1 - x0, 0, 0), (0, 0, -(z1 - z0)), rgb, 1.0)
        self.face((x1, y0, z1), (0, y1 - y0, 0), (0, 0, -(z1 - z0)), rgb, W.EAST_LIGHT)
        self.face((x0, y0, z1), (x1 - x0, 0, 0), (0, y1 - y0, 0), rgb, W.TOP_LIGHT)


def gutter_back(fascia: bool) -> float:
    return FACE + (FASCIA_T if fascia else 0.012)


def run(sp: Sprite, axis: str, a0: float, a1: float, profile, fascia: bool, stop0=False, stop1=False,
        fascia_a=None):
    """A straight gutter along `axis` ("x": a South eave, on a North wall; "y": an East eave, on a
    West wall) from a0 to a1, its fascia board behind it (over fascia_a, default a0..a1) and a
    stop end at either end."""
    g0 = gutter_back(fascia)

    def box(o0, o1, b0, b1, z0, z1, rgb):
        if axis == "x":
            sp.box(b0, b1, o0, o1, z0, z1, rgb)
        else:
            sp.box(o0, o1, b0, b1, z0, z1, rgb)

    f0, f1 = fascia_a or (a0, a1)
    # the roof's edge over the gutter's back: a dark strip on the wall's top (the tiles' underside
    # in shadow), so no wall top or fascia shows between the eave and the gutter
    box(0.0, g0 + 0.008, f0, f1, ZT - 0.012, ZT + 0.001, EAVE_SHADOW)
    if fascia:
        box(FACE, FACE + FASCIA_T, f0, f1, ZT - FASCIA_H, ZT - 0.002, WHITE_FASCIA)
        box(FACE, FACE + FASCIA_T + 0.004, f0, f1, ZT - FASCIA_H - 0.012, ZT - FASCIA_H, (196, 196, 192))   # its lower edge
    for o0, o1, z0, z1, rgb in profile:
        box(g0 + o0, g0 + o1, a0, a1, TOP + z0, TOP + z1, rgb)
    w = max(p[1] for p in profile)
    h = -min(p[2] for p in profile)
    front = profile[3][4] if len(profile) > 3 else profile[0][4]
    for at, on in ((a0, stop0), (a1 - 0.008, stop1)):
        if on:
            box(g0, g0 + w, at, at + 0.008, TOP - h + 0.006, TOP, front)
    # the gutter's shadow on the wall (no fascia: the wall shows under it)
    if not fascia:
        sh0 = TOP - h - 0.05
        if axis == "x":
            sp.face((a0, FACE + 0.001, TOP - h), (a1 - a0, 0, 0), (0, 0, -(TOP - h - sh0)), (0, 0, 0), 1.0, alpha=70)
        else:
            sp.face((FACE + 0.001, a0, TOP - h), (0, a1 - a0, 0), (0, 0, -(TOP - h - sh0)), (0, 0, 0), 1.0, alpha=70)


def gutter_tiles(mat: str, prof_fn, fascia: bool) -> list[Sprite]:
    m = MATERIALS[mat]
    prof = prof_fn(m)
    w = max(p[1] for p in prof)
    g1 = gutter_back(fascia) + w                     # the gutter's front, out from the wall
    out = []
    # 0, 1: plain runs; 2, 3: a stop end at the start (the corner past the wall: -STOP_PAST)
    for axis, stop in (("x", False), ("y", False), ("x", True), ("y", True)):
        sp = Sprite()
        a0 = -FACE - STOP_PAST if stop else 0.0
        run(sp, axis, a0, 1.0, prof, fascia, stop0=stop, fascia_a=(-FACE, 1.0) if stop else None)
        out.append(sp)
    # 4: the corner square (the building's corner at its (0, 0)): both runs' ends, mitred
    sp = Sprite()
    run(sp, "x", 0.0, g1, prof, fascia, fascia_a=(0.0, FACE + FASCIA_T if fascia else 0.0))
    run(sp, "y", 0.0, g1, prof, fascia, fascia_a=(0.0, FACE + FASCIA_T if fascia else 0.0))
    out.append(sp)
    # 5, 6: the corner square: one run's stop end past the corner
    for axis in ("x", "y"):
        sp = Sprite()
        run(sp, axis, 0.0, FACE + STOP_PAST, prof, fascia, stop1=True, fascia_a=(0.0, FACE + 0.004))
        out.append(sp)
    # 7: an inner corner: a South run from the inner corner east and an East run from it south,
    # both on this square (its North and West walls), meeting on the mitre
    sp = Sprite()
    run(sp, "x", gutter_back(fascia), 1.0, prof, fascia, fascia_a=(FACE, 1.0))
    run(sp, "y", gutter_back(fascia), 1.0, prof, fascia, fascia_a=(FACE, 1.0))
    out.append(sp)
    return out


# --- plastic downpipes (drain_kit.py's layout) --------------------------------------------------

PIPES = {"black": dict(pipe=(42, 42, 44), lit=(96, 96, 100), sock=(30, 30, 32)),
         "white": dict(pipe=(224, 224, 220), lit=(250, 250, 248), sock=(190, 190, 186))}
ALONG = (0.08, 0.92)             # drain_kit.ALONG: clear of a window
POFF = FACE + 0.030              # the pipe's back, off the wall on clips
PD = 0.068                       # its diameter
STOREY = 3.0


def pipe_piece(colour: str, side: str, along: float, part: str) -> Sprite:
    c = PIPES[colour]
    sp = Sprite()
    top = part in ("top", "single")
    foot = part in ("foot", "single")
    z_hi = TOP - 0.05 if top else STOREY          # into the gutter's outlet
    a0, a1 = along - PD / 2, along + PD / 2

    def box(o0, o1, b0, b1, z0, z1, rgb):
        if side == "N":
            sp.box(b0, b1, o0, o1, z0, z1, rgb)
        else:
            sp.box(o0, o1, b0, b1, z0, z1, rgb)

    box(POFF, POFF + PD, a0, a1, 0.10 if foot else 0.0, z_hi, c["pipe"])
    box(POFF + PD - 0.012, POFF + PD, a0 + 0.012, a0 + 0.026, 0.10 if foot else 0.0, z_hi, c["lit"])   # its sheen
    # sockets: one at the top of each storey's length, a clip under it
    for z in ([z_hi - 0.12] if True else []):
        box(POFF - 0.004, POFF + PD + 0.006, a0 - 0.006, a1 + 0.006, z, z + 0.07, c["sock"])
    box(FACE, POFF, along - 0.01, along + 0.01, 1.6, 1.64, c["sock"])
    if top:                                        # the outlet's spigot into the gutter's sole
        box(POFF + 0.004, POFF + PD - 0.004, a0 + 0.004, a1 - 0.004, z_hi, TOP - 0.03, c["sock"])
    if foot:                                       # the shoe over a gully grate
        box(POFF, POFF + PD + 0.04, a0, a1, 0.04, 0.12, c["pipe"])
        g0, g1 = along - 0.09, along + 0.09
        for k in range(6):                         # the grate: bars
            box(FACE + 0.02, FACE + 0.2, g0 + k * 0.03, g0 + k * 0.03 + 0.018, 0.0, 0.004, (70, 70, 72))
        box(FACE + 0.02, FACE + 0.2, g0, g1, -0.001, 0.001, (36, 36, 38))
    return sp


def pipe_tiles(colour: str) -> list[Sprite]:
    return [pipe_piece(colour, side, along, part) for side in ("W", "N") for along in ALONG
            for part in ("foot", "mid", "top", "single")]


def write(name: str, sprites: list[Sprite]) -> None:
    tiles = [s.out for s in sprites]
    F.write_sheet(WK.sheet_file(name + ".png"), tiles)
    F.write_sheet(WK.sheet_file(f"DEPTH_{name}.png"), [W.depth_tile(s.out, s.depth) for s in sprites])
    with open(WK.sheet_file(name + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump([None] * len(tiles), f)          # seen only: no properties (as drains_uk_01)
    os.makedirs(PREVIEW, exist_ok=True)
    img = Image.new("RGBA", (8 * 128, -(-len(tiles) // 8) * 256), (80, 100, 80, 255))
    for k, t in enumerate(tiles):
        img.alpha_composite(Image.fromarray(t), ((k % 8) * 128, (k // 8) * 256))
    img.save(os.path.join(PREVIEW, f"kit_{name}.png"))


def main() -> int:
    sprites = []
    for mat, prof, fascia in VARIANTS:
        sprites += gutter_tiles(mat, prof, fascia)
    write(SHEET, sprites)
    write(DRAINS, pipe_tiles("black") + pipe_tiles("white"))
    print("wrote", SHEET, DRAINS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
