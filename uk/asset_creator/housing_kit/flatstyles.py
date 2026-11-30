"""Purpose-built flats by period: two wall kits and a sheet of solid-fronted balconies (flatstyles
package, 2026-11-17; the user: "a couple of designs in terms of Victorian, Edwardian, interwar and a
few post-war flat designs").

    python flatstyles.py [--out DIR] [--build]   (KnoxMap's Python)

Only what the existing kits cannot give (look-only reference photos:
asset_creator/reference/housing_periods/flats_periods, catalogue.json there):

- walls_house_uk_02_brick_stock_vic   Victorian yellow London stock brick in Flemish bond, a
                                      red-brick string course at the floor line and red gauged
                                      flat arches (model dwellings: photos 05, 06)
- walls_house_uk_02_concrete_panel_system   1960s-70s precast concrete panels: a pale grey
                                      exposed-aggregate face, a joint at each floor and each
                                      metre, a darker spandrel band under the windows (19-21)
- walls_house_uk_02_tilehung_dark_70s 1970s dark grey-brown concrete tile-hanging (22, 23)
  (both drawn by housing_kit's own wall machinery: housing_kit.write_wall)
- fixtures_balconies_uk_03 (8 x 4)    balconies with SOLID fronts, at 8 b + 4 side + piece as
                                      balconies.py's (piece mid, start, end, single):
    iw_cream    inter-war council walk-up: a concrete slab 0.9 m out, a solid parapet painted
                cream with a coping (photo 11; 12's solid balustrade bands)
    moderne     1930s moderne: a slab 1.0 m out, a solid white rendered front with ROUNDED ends,
                a dark tubular rail over it (13, 14, 15)
    festival    1950s Festival / Swedish low-rise: a thin slab 0.8 m out, light-blue painted
                panel fronts in slim white steel frames (17; 18's white railings)
    precast     1960s-70s system-built: a deep slab 1.1 m out, a front of vertically ribbed grey
                precast concrete (19, 20, 21)

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the photos (colours from
found features, 2/3 of the way from the kit's to the photo's).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import housing_kit as HK  # noqa: E402
import balconies as B  # noqa: E402

RP, WK, F = B.RP, HK.WK, B.F
PX, WALL = B.PX, B.WALL
SHEET = "fixtures_balconies_uk_03"
SIZE = 32
BALCONIES = ("iw_cream", "moderne", "festival", "precast")
PIECES = B.PIECES

# --- walls ---------------------------------------------------------------------------------------

# Yellow London stock (photo 05 sunlit ~181,160,120 / 179,167,136; 06 lit ~163,156,143): a yellow
# to grey-buff stock with a few sooty brown bricks; the mortar a little darker, lime-grey.
_STOCK = ([(188, 166, 122), (180, 164, 130), (168, 158, 136), (194, 174, 130), (146, 130, 102)],
          [0.32, 0.27, 0.22, 0.14, 0.05], (150, 142, 122))      # review: 12% sooty bricks clumped into patches
# its red-brick string course (05: ~127,118,100 in shade, a soft red)
_STOCK_RED = ([(150, 84, 64), (140, 78, 60), (158, 92, 68), (152, 98, 76), (124, 72, 58)],
              [0.32, 0.27, 0.22, 0.14, 0.05], (150, 142, 122))


def system_panel(rng, rgb=(180, 180, 174)):
    """Precast concrete cladding (Bison-type, 1960s-70s; photos 19-21): a pale grey exposed-aggregate
    face, a dark joint at the floor line (the storey's foot) with a lit edge over it, a fainter
    vertical joint each metre, each metre's panel its own tone, a darker spandrel band under the
    windows' cill (19, 20: the strong horizontal bands) and rain streaks under the joint."""
    FACE = WK.FACE
    tex = np.zeros((192, FACE, 3))
    tex[:] = np.array(rgb, float) * rng.uniform(0.96, 1.04)
    tex += rng.normal(0, 3.0, (192, FACE, 1))
    dark = rng.random((192, FACE)) < 0.09                    # the aggregate's chips
    pale = (rng.random((192, FACE)) < 0.06) & ~dark
    tex[dark] *= 0.84
    tex[pale] *= 1.10
    tex[120:186] *= np.array((0.64, 0.65, 0.66))             # the ribbed spandrel under the cill (19: ~86,88,87)
    tex[120:186, 0::3] *= 1.14                               # its ribs: a lit and a shaded column every 3 px
    tex[120:186, 2::3] *= 0.86
    tex[120] *= 0.78                                         # its top edge's shadow
    tex[:, 0] *= 0.60                                        # the vertical joint, a lit edge beside it
    tex[:, 1] *= 1.06
    tex[186:190] *= 0.62                                     # the floor joint
    tex[190:] *= 1.07
    for x in rng.choice(FACE, 5, replace=False):             # streaks from the joint under the cill
        n = int(rng.integers(20, 60))
        tex[121:121 + n, x:x + 2] *= np.linspace(0.88, 1.0, n)[:, None, None]
    tex[:2] *= 0.8                                           # the wall's top edge, as vanilla's
    return np.clip(tex, 0, 255)


WALLS = {
    # Victorian model dwellings: stock brick, Flemish bond, a red string course at the floor line
    # (05; review: at the storey's top it merged with the window arches into one red line), red
    # gauged flat arches, stone cills
    "brick_stock_vic": (HK.banded(HK.multi_brick(*_STOCK, "flemish", dark={4}, header="same"),
                                  HK.multi_brick(*_STOCK_RED, "flemish", dark={4}, header="same"), slice(170, 190)),
                        {"arch": ((150, 86, 64), 7), "cill": (WK.STONE, 3)}),
    "concrete_panel_system": (system_panel, {"cill": ((170, 170, 164), 3)}),
    # late-1970s neo-vernacular upper floors hung with dark grey-brown concrete plain tiles (photo
    # 22: ~65,69,69 to 93,96,98; 23's strips ~83,83,81), 2/3 of the way from the 1970s kit's warm
    # brown: apart from the brown brick below, never a darker band of it
    # review: read as weatherboard (butt joints now 0.55, not 0.8), a pale kick line at every storey
    # (no kick: the hanging runs on floor to floor), dark tiles read as grime (0.02)
    "tilehung_dark_70s": (lambda rng: WK.tile_hung_tinted(rng, (112, 108, 104), joint=0.55, kick=False, cill=None,
                                                          dark=0.02), None),
}
WALL_SHEETS = [f"walls_house_uk_02_{n}" for n in WALLS]


# --- balconies -----------------------------------------------------------------------------------

CREAM = (178, 166, 142)            # 11: ~144,133,117 in the photo's light; painted, 2/3 towards it
WHITE = (226, 228, 226)            # 13: lit ~222,223,225
RENDER = (246, 248, 246)           # the moderne front, lit (review: it rendered ~180, too grey for white render)
NAVY = (44, 58, 80)                # 14: tubular rails, dark blue
BLUE = (140, 166, 168)             # 17: ~133,157,159
FRAME = (222, 224, 222)
PRECAST = (150, 150, 148)          # 21: ~133,132,132
SLAB = (184, 182, 176)

# per kind: (out, slab thickness, slab colour, front colour, front height, front thickness)
KINDS = {
    "iw_cream": (0.90, 0.16, SLAB, CREAM, 0.95, 0.10),
    "moderne": (1.00, 0.14, WHITE, RENDER, 0.85, 0.10),
    "festival": (0.80, 0.10, SLAB, BLUE, 0.95, 0.04),
    "precast": (1.10, 0.20, (170, 170, 166), PRECAST, 1.05, 0.10),
}


def _tex(rgb, h_m, w_m, rng, sigma=2.5, ribs=None):
    h, w = max(4, int(round(h_m * PX))), max(2, int(round(w_m * PX)))
    t = B._flat(rgb, h, w, rng, sigma)
    if ribs:                                    # vertical ribs: a lit and a shaded column each step
        step = max(3, int(round(ribs * PX)))
        t[:, 0::step, :3] *= 1.12
        t[:, 1::step, :3] *= 1.05
        t[:, step - 1::step, :3] *= 0.80
    t[:1, :, :3] *= 1.10                        # the lit top arris
    t[-2:, :, :3] *= 0.86                       # the foot's shade
    t[-1:, :, :3] *= 0.80                       # (review: a line at the foot parts it from a wall of its colour)
    return t


def _return(sc, o0, o1, a, z0, z1, tex):
    """A return's face across the wall, its texture drawn (Scene.box gives a side face one colour)."""
    sc.quad((o0, a, z1), (o1 - o0, 0, 0), (0, 0, -(z1 - z0)), tex, light=0.86)


def balcony_piece(kind, side, piece):
    out, thick, slab, front, top, ft = KINDS[kind]
    rng = B._rng(41 + BALCONIES.index(kind))
    sc = RP.Scene(bool(side))
    end0 = piece in ("start", "single")
    end1 = piece in ("end", "single")
    a0 = 0.08 if end0 else 0.0
    a1 = 0.95 if end1 else 1.0
    edge = B._flat(slab, 8, 48, rng, 3.0)
    edge[0, :, :3] *= 1.10
    edge[-1, :, :3] *= 0.80
    sc.box(WALL, out, a0, a1, -thick, 0.0, edge, top=tuple(np.array(slab) * 0.72))
    ribs = 0.10 if kind == "precast" else None
    if kind == "festival":
        # light-blue panels in slim white steel frames: a post every half metre, a top rail
        sc.box(out - ft, out, a0, a1, 0.08, top - 0.06, _tex(front, top - 0.14, a1 - a0, rng))
        for a in np.arange(a0 + 0.02, a1, 0.5):
            sc.box(out - ft - 0.01, out + 0.01, a, a + 0.03, 0.0, top, FRAME)
        sc.box(out - ft - 0.01, out + 0.02, a0, a1, top - 0.06, top, FRAME, top=FRAME)
        for a, on in ((a0, end0), (a1 - 0.03, end1)):
            if on:
                sc.box(WALL, out, a, a + 0.03, 0.08, top - 0.06, _tex(front, top - 0.14, out - WALL, rng))
                sc.box(WALL, out, a, a + 0.03, top - 0.06, top, FRAME)
                sc.box(out - 0.04, out + 0.01, a, a + 0.03, 0.0, top, FRAME)
        return sc.render(0, True, True)
    r = 0.30 if kind == "moderne" else 0.0      # the moderne front's rounded end (plan radius)
    s0 = a0 + (r if end0 else 0.0)
    s1 = a1 - (r if end1 else 0.0)
    sigma = 1.2 if kind == "moderne" else 2.5          # render is smooth
    sc.box(out - ft, out, s0, s1, 0.0, top, _tex(front, top, s1 - s0, rng, sigma, ribs=ribs), top=tuple(np.array(front) * 0.92))
    for a, on, sgn in ((a0, end0, 1), (a1, end1, -1)):
        if not on:
            continue
        if r:
            # a quarter round from the front to the end return, in short straight facets
            c_o, c_a = out - r, a + sgn * r
            # (review: 12 facets read as a fluted column; now 5, shaded 4% across, one top colour,
            # the tubular rail carried round the curve)
            for k in range(5):
                t0, t1 = np.radians(18 * k), np.radians(18 * (k + 1))
                pts = [(c_o + r * np.cos(t), c_a - sgn * r * np.sin(t)) for t in (t0, t1)]
                o0, o1 = min(p[0] for p in pts) - ft * 0.5, max(p[0] for p in pts)
                b0, b1 = sorted((pts[0][1], pts[1][1]))
                shade = 1.0 - 0.04 * (k + 0.5) / 5
                # the facet's outer face only (a box's side faces striped the curve), over a solid core
                (po0, pa0), (po1, pa1) = pts
                sc.box(o0, o1 - 0.03, b0, b1, 0.0, top, tuple(np.array(front) * shade),
                       top=tuple(np.array(front) * 0.92))
                sc.quad((po0, pa0, top), (po1 - po0, pa1 - pa0, 0), (0, 0, -top),
                        B._flat(tuple(np.array(front) * shade), 8, 8), light=1.0)
                rail = top + 0.18
                rm = ((po0 + po1) / 2 - ft * 0.5)
                sc.box(rm - 0.02, rm + 0.02, b0 - 0.03, b1 + 0.03, rail - 0.03, rail, NAVY)
            ret = (WALL, out - r) if out - r > WALL else None
        else:
            ret = (WALL, out)
        if ret:
            b0, b1 = (a, a + ft) if sgn > 0 else (a - ft, a)
            rt = _tex(front, top, ret[1] - ret[0], rng, ribs=ribs)
            sc.box(ret[0], ret[1], b0, b1, 0.0, top, rt, top=tuple(np.array(front) * 0.92))
            for f in (b0 - 0.003, b1 + 0.003):                     # (review: the returns were flat colour)
                _return(sc, ret[0], ret[1], f, 0.0, top, rt)
            if kind == "iw_cream":                                 # its coping along the return too
                sc.box(ret[0], ret[1], b0 - 0.02, b1 + 0.02, top, top + 0.04, tuple(np.array(CREAM) * 1.06),
                       top=tuple(np.array(CREAM) * 1.08))
    if kind == "iw_cream":                      # a coping a little proud of the parapet
        sc.box(out - ft - 0.02, out + 0.02, a0, a1, top, top + 0.04, tuple(np.array(CREAM) * 1.06),
               top=tuple(np.array(CREAM) * 1.08))
    if kind == "moderne":                       # the tubular rail, on two stanchions a square
        rail = top + 0.18
        sc.box(out - ft * 0.5 - 0.02, out - ft * 0.5 + 0.02, a0 if not end0 else s0, a1 if not end1 else s1,
               rail - 0.03, rail, NAVY)
        for a in (s0 + 0.15, s1 - 0.15):
            sc.box(out - ft * 0.5 - 0.015, out - ft * 0.5 + 0.015, a - 0.015, a + 0.015, top, rail, NAVY)
    return sc.render(0, True, True)


def tiles() -> list:
    out = [None] * SIZE
    for b, kind in enumerate(BALCONIES):
        for side in (0, 1):
            for p, piece in enumerate(PIECES):
                out[8 * b + 4 * side + p] = balcony_piece(kind, side, piece)
    return out


def write_balconies(out_dir: str | None) -> list:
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
        json.dump([None] * SIZE, f)                     # decoration: no properties
    print("wrote", SHEET, len(made), "slots")
    return made


def write_walls(out_dir: str | None) -> list:
    """housing_kit.write_wall for each of WALLS (into Tile_creator's sheets; `out_dir`: copied there)."""
    import shutil
    got = []
    for name, spec in WALLS.items():
        HK.WALLS[name] = spec
        sheet = HK.write_wall(name)
        got.append(sheet)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            for ext in (".png", ".slots.json"):
                shutil.copyfile(WK.sheet_file(sheet + ext), os.path.join(out_dir, sheet + ext))
        print("wrote", sheet)
    return got


def write_order() -> None:
    have = json.load(open(HK.ORDER, encoding="utf-8"))
    add = [s for s in WALL_SHEETS + [SHEET] if s not in have]
    if add:
        json.dump(have + add, open(HK.ORDER, "w", encoding="utf-8"), indent=1)


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out is None and "--build" not in sys.argv:
        print("give --out DIR (a staging folder) or --build (Tile_creator's sheets and the pack order)")
        return 2
    write_walls(out)
    write_balconies(out)
    if out is None:
        write_order()
    return 0


if __name__ == "__main__":
    sys.exit(main())
