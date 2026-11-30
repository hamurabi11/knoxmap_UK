"""A 1960s council slab block's walls and recessed balconies (slabtower package, 2026-11-18).

    python slab_tower.py [--out DIR] [--build]   (KnoxMap's Python)

The user: "a wider tower block too with the inner style balconies". A London or Hampshire slab of
the 1960s (look-only, open-licence photos: asset_creator/reference/housing_periods/council_slabs):
continuous off-white precast bands at every floor with the windows as a dark strip between them,
balconies set into the block behind a solid concrete upstand with a thin rail, an almost black
panel flank with small windows in pairs, a thin canopy at the roof's edge.

Walls (housing_kit.write_wall's kit, walls_house_uk_02_<name>):
    concrete_band_slab     cream precast bands (the floor slab and the spandrel under the cills),
                           the window strip between them dark grey infill panels, pale frame lines
    panel_dark_slab        near-black cladding panels a storey high, a joint at each floor
    brick_buff_band_slab   buff brick infill, a white concrete band at each floor

One fixtures sheet, fixtures_slab_uk_01 (8 x 2), drawn as balconies.py draws its pieces (planes in
metres on their square, roof_porch.Scene, every pixel's depth into the DEPTH_ sheet). "W" a West
wall's piece (the block's east face), "N" a North wall's (its south face):

    0-9    the upstand at a recessed balcony's open front, on the square beyond it (UPSTANDS at
           2 k + side): a solid concrete upstand flush with the face, a thin steel rail on posts
           over it; plain, hung with washing (two kinds), an early Sky dish on a bracket, boarded
           up (a void flat: plywood over the opening). collideW / collideN, not hoppable.
    10-13  the balcony square itself: its concrete floor and the shadow in the recess on its back
           wall and (the first square along the wall) its side wall: 10 an east front's first
           square, 11 a south front's first, 12 an east front's next, 13 a south front's next.
           Decoration (its floor to the game is walkbal's invisible floor).
    14-15  the roof's edge on a slab's near faces: the tower's white parapet (wall_trim_uk_01 14,
           15, as fixtures_tower_uk_01) over a thin projecting concrete canopy. collideW /
           collideN.

Look: vanilla resolution, about 2/3 of the way from vanilla's detail to the photos.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import housing_kit as HK  # noqa: E402
import roof_porch as RP  # noqa: E402

WK, F, PX, WALL = HK.WK, RP.F, RP.PX, RP.WALL
SHEET = "fixtures_slab_uk_01"
SIZE = 16
ORDER = HK.ORDER

UPSTANDS = ("plain", "washing_a", "washing_b", "dish", "boarded")   # regional_uk.SLAB_UPSTANDS
RECESS, CANOPY = 10, 14
PARAPET_SRC = ("wall_trim_uk_01", 14, 15)        # the tower's parapet (tower_parts.py's source)

CREAM = (212, 206, 188)          # the precast bands, lit (photo: off-white / cream)
INFILL = (66, 66, 68)            # the window strip's infill panels
FRAME = (196, 198, 194)          # their pale frame lines (the windows' white frames carried on)
DARK = (82, 78, 72)              # the flank's dark brown-grey panels (review: Nevil House ~87,79,68 lit)
WHITE_BAND = (220, 220, 214)     # the buff block's white floor bands
RAIL = (170, 174, 172)           # galvanised steel
STRIP = (30, 136)                # the cream wall's dark strip, rows of a storey (0.55 of it)
FLOOR = (150, 147, 138)          # a balcony's concrete floor


# ==== walls =======================================================================================

def _concrete(rng, rgb, rows, sigma=2.0):
    """A precast concrete face `rows` px high: a fine aggregate, each metre's panel its own tone."""
    tex = np.array(rgb, float) * rng.uniform(0.97, 1.03) + np.zeros((rows, WK.FACE, 3))
    tex += rng.normal(0, sigma, (rows, WK.FACE, 1))
    tex[rng.random((rows, WK.FACE)) < 0.04] *= 0.93
    tex[rng.random((rows, WK.FACE)) < 0.03] *= 1.04
    return tex


def concrete_band(rng):
    """Cream precast bands with a dark window strip between (rows 0-191 a storey, row 0 its top):
    the band over the windows (the next floor's slab edge, rows 0-29) and the spandrel under the
    cills (rows 136-191) one continuous band with the storey above's, 0.45 of the storey; between
    them (2.53 m down to 0.87 m, 0.55: the art review, from the photos) dark grey infill panels, a
    pale frame line at the strip's top and foot and at each metre, so the windows (1.06-2.14 m) sit
    in a continuous dark ribbon. A shadow under the band's lip, a lit arris on the spandrel's top,
    a faint joint each metre and short rain streaks."""
    s0, s1 = STRIP
    tex = np.zeros((192, WK.FACE, 3))
    tex[:s0] = _concrete(rng, CREAM, s0)
    tex[s1:] = _concrete(rng, CREAM, 192 - s1)
    strip = np.array(INFILL, float) * rng.uniform(0.97, 1.03) + np.zeros((s1 - s0, WK.FACE, 3))
    strip += rng.normal(0, 1.5, (s1 - s0, WK.FACE, 1))
    strip *= np.linspace(0.92, 1.05, s1 - s0)[:, None, None]      # a faint sheen, darker under the band
    tex[s0:s1] = strip
    tex[s0:s0 + 2] = np.array(FRAME, float) * 0.9                  # the strip's frame, top and foot
    tex[s1 - 2:s1] = np.array(FRAME, float)
    tex[s0:s1, 0:2] = np.array(FRAME, float) * 0.95               # a mullion each metre
    tex[s0 + 2:s0 + 6] *= np.array([0.55, 0.7, 0.84, 0.93])[:, None, None]   # the band's shadow on the strip
    tex[s0 - 2:s0] *= 0.86                                         # the band's lip, underside
    tex[s1] *= 1.08                                                # the spandrel's lit arris
    tex[:, 0] *= 0.96                                              # the panels' joints, faint
    tex[s1:, 0] *= 0.95
    tex[0] *= 0.9                                                  # the floor joint (storey's top)
    tex[189:] *= np.array([0.94, 0.9, 0.86])[:, None, None]
    for x in rng.choice(WK.FACE - 3, 2, replace=False) + 2:       # rain streaks from under the cills
        n = int(rng.integers(14, 30))
        tex[s1 + 2:s1 + 2 + n, x:x + 2] *= np.linspace(0.94, 1.0, n)[:, None, None] * np.array((0.98, 0.99, 0.98))
    return np.clip(tex, 0, 255)


def panel_dark(rng):
    """Dark brown-grey cladding panels a storey high (the photo's flank; the art review: lifted from
    near black to Nevil House's ~87,79,68), a third of a metre wide, each its own tone, an upright
    joint between them, a faint sheen down each; a thin white floor band at each storey's foot
    (1/12 of a storey: Nevil House's floor edges, tying the flank to the cream bands), dust above it."""
    tex = np.zeros((192, WK.FACE, 3))
    for a, b in ((0, 21), (21, 43), (43, WK.FACE)):
        tex[:, a:b] = np.array(DARK, float) * rng.uniform(0.95, 1.05)
        tex[:, a] *= 0.86                                          # the joint, 2 px darker
        tex[:, a + 1] *= 0.93
    tex += rng.normal(0, 1.2, (192, WK.FACE, 1))
    tex *= np.linspace(1.04, 0.96, 192)[:, None, None]
    tex[:2] *= 1.1
    tex[-26:-16] *= np.linspace(1.0, 1.08, 10)[:, None, None]     # dust gathers above the band
    tex[-16:] = _concrete(rng, WHITE_BAND, 16, 1.6)
    tex[-16] *= 1.05
    tex[-17] *= 0.7                                                # the band's shadow line
    tex[-2:] *= 0.88
    return np.clip(tex, 0, 255)


_BUFF = ([(180, 150, 104), (170, 140, 98), (188, 158, 112), (154, 124, 88), (176, 146, 102)],
         [0.3, 0.25, 0.2, 0.12, 0.13], (152, 142, 124))


def brick_buff_band(rng):
    """Buff brick infill (the 1960s yellow-buff multi) between white concrete floor bands: the
    slab's edge and a shallow spandrel at each floor (rows 0-29 and 182-191), a shadow under it."""
    tex = HK.multi_brick(*_BUFF, dark={3})(rng).astype(float)
    tex[:30] = _concrete(rng, WHITE_BAND, 30, 1.6)
    tex[182:] = _concrete(rng, WHITE_BAND, 10, 1.6)
    tex[30:33] *= np.array([0.6, 0.78, 0.92])[:, None, None]       # the band's shadow on the brick
    tex[182] *= 1.06
    tex[0] *= 0.9
    tex[:30, 0] *= 0.95
    return np.clip(tex, 0, 255)


WALLS = {
    "concrete_band_slab": (concrete_band, {"cill": ((200, 194, 176), 3)}),
    "panel_dark_slab": (panel_dark, {"cill": ((150, 150, 148), 2)}),
    "brick_buff_band_slab": (brick_buff_band, {"cill": ((206, 206, 200), 3)}),
}
WALL_SHEETS = [f"walls_house_uk_02_{n}" for n in WALLS]


# ==== the recessed balcony's pieces ===============================================================

def _tex(rgb, h, w, rng=None, sigma=0.0, a=255):
    t = np.zeros((h, w, 4))
    t[..., :3] = rgb
    if rng is not None and sigma:
        t[..., :3] += rng.normal(0, sigma, (h, w, 1))
    t[..., 3] = a
    return t


UP_TOP = (192 - STRIP[1]) / PX   # the upstand's top (m): the spandrel band's (0.875 m)
UP_BACK = 0.16            # its thickness, back from the face into the recess
RAIL_TOP = 1.12           # the rail's top


def _upstand(sc, rng, kind, face=None, top=None, dish=(0.5, (214, 214, 208))):
    """The upstand and its rail on the square beyond the recess's open front (wall terms: out from
    the wall line, along it, up), flush with the face (out = WALL). `face` (64 x 64) and `top`
    (8 x 64), RGBA textures: a front in another block's material, `dish` the dish's (diameter m,
    colour) (recessbal: recess_parts.py)."""
    if face is None:
        face = _tex(CREAM, 64, 64, rng, 2.0)
        face[:2, :, :3] *= 0.86                           # the coping's drip, under its lip
        face[2:4, :, :3] *= 0.94
        face[-3:, :, :3] *= 0.9
        for x in rng.choice(60, 2, replace=False) + 2:    # rain streaks down the front
            n = int(rng.integers(16, 36))
            face[4:4 + n, x:x + 2, :3] *= np.linspace(0.9, 1.0, n)[:, None, None]
    sc.quad((WALL, 0.0, UP_TOP), (0, 1.0, 0), (0, 0, -UP_TOP), face)     # (lit as its face: as the band)
    if top is None:
        top = _tex(np.array(CREAM) * 0.86, 8, 64, rng, 1.5)             # (the art review: it read too bright)
    sc.quad((WALL - UP_BACK, 0.0, UP_TOP), (UP_BACK, 0, 0), (0, 1.0, 0), top)
    rail = (RAIL_TOP - UP_TOP)
    for a in (0.06, 0.5, 0.94):                           # the rail's posts, and its flat top bar
        sc.box(WALL - 0.09, WALL - 0.07, a - 0.012, a + 0.012, UP_TOP, RAIL_TOP, RAIL)
    sc.box(WALL - 0.10, WALL - 0.06, 0.0, 1.0, RAIL_TOP - 0.025, RAIL_TOP, RAIL, top=tuple(np.array(RAIL) * 1.08))
    if kind in ("washing_a", "washing_b"):
        # washing a: a T-shirt, a striped tea towel and a towel, small and irregular (the art review:
        # one white block read as a storage heater); washing b: a sheet over the rail, soft folds and an
        # uneven hem (review 2: the ribbed sheet still read as a radiator), a child's yellow top beside it
        items = ([(0.06, 0.30, (132, 166, 198), 0.30, "shirt"), (0.36, 0.52, (214, 210, 196), 0.26, "stripe"),
                  (0.60, 0.82, (188, 88, 92), 0.36, "towel")] if kind == "washing_a"
                 else [(0.08, 0.66, (232, 228, 214), 0.31, "sheet"), (0.74, 0.90, (222, 190, 70), 0.22, "shirt")])
        for a0, a1, rgb, drop, shape in items:            # draped over the top bar, down the front
            n, m = int(round((a1 - a0) * PX)), int(round(drop * PX))
            t = _tex(rgb, m, n, rng, 3.0)
            yy, xx = np.mgrid[0:m, 0:n]
            if shape == "sheet":                          # three soft folds, an uneven hem
                for c in (n // 4, n // 2 + 2, 3 * n // 4):
                    t[:, c - 1:c + 1, :3] -= 15
                t[..., 3] = np.where(yy < m - 1 - (2 * np.sin(xx / 3.0) + 2).astype(int), 255, 0)
            else:
                t[:, ::5, :3] *= 0.9                      # folds
            t[:3, :, :3] *= 1.06                          # over the bar
            t[-2:, :, :3] *= 0.85
            if shape == "shirt":                          # hung by its hem: the sleeves at the foot
                t[..., 3] = np.where(((xx >= n // 4) & (xx < n - n // 4)) | (yy < m * 0.55), 255, 0)
            elif shape == "stripe":
                t[(yy // 3) % 3 == 0, :3] = (176, 48, 52)
            elif shape == "jeans":                        # two legs
                t[..., 3] = np.where((yy < m * 0.3) | (abs(xx - n / 2) > n * 0.08), 255, 0)
            t[-1, ::3, 3] = 0                             # a ragged hem
            sc.quad((WALL + 0.012, a0, RAIL_TOP + 0.01), (0, a1 - a0, 0), (0, 0, -drop), t)
            sc.quad((WALL - 0.10, a0, RAIL_TOP + 0.012), (0.112, 0, 0), (0, a1 - a0, 0), _tex(rgb, 4, 4))
    elif kind == "dish":                                  # a 60 cm Sky minidish on a bracket off the rail
        d = dish[0]
        yy, xx = np.mgrid[0:32, 0:32] + 0.5
        disc = _tex(dish[1], 32, 32)
        disc[..., :3] *= (1.06 - 0.12 * ((xx - 12) ** 2 + (yy - 12) ** 2) / 512)[..., None]
        disc[..., 3] = np.where((xx - 16) ** 2 + (yy - 16) ** 2 <= 256, 255, 0)
        c = np.array((WALL + 0.20, 0.72, RAIL_TOP + 0.36))   # its centre, out from the rail
        u = np.array((0.18, 0.46, 0.0))                       # across the dish (turned to the south-east)
        u = u / np.linalg.norm(u) * d
        v = np.array((0.0, 0.0, -d))
        o = c - u / 2 - v / 2
        sc.quad(tuple(o), tuple(u), tuple(v), disc)
        sc.box(WALL - 0.08, WALL + 0.24, 0.70, 0.73, RAIL_TOP - 0.02, RAIL_TOP + 0.01, (120, 122, 120))   # its bracket
        sc.box(WALL + 0.20, WALL + 0.23, 0.70, 0.73, RAIL_TOP, RAIL_TOP + 0.18, (120, 122, 120))
        sc.box(WALL + 0.36, WALL + 0.44, 0.60, 0.66, RAIL_TOP + 0.30, RAIL_TOP + 0.38, (60, 62, 64))    # the LNB
        sc.box(WALL + 0.22, WALL + 0.40, 0.625, 0.64, RAIL_TOP + 0.32, RAIL_TOP + 0.34, (150, 150, 146))
    elif kind == "boarded":                               # a void flat: plywood over the opening
        h = 2.9 - RAIL_TOP
        t = _tex((178, 146, 102), int(round(h * PX)), 64, rng, 4.0)
        t[:, 31:33, :3] *= 0.7                            # two sheets, butted
        for r in (6, int(h * PX) // 2, int(h * PX) - 6):
            t[r:r + 1, 4:60:6, :3] *= 0.5                 # the nails
        t[..., :3] *= np.linspace(1.04, 0.92, t.shape[0])[:, None, None]
        sc.quad((WALL - 0.04, 0.03, 2.9), (0, 0.94, 0), (0, 0, -h), t)


def upstand_piece(kind, side):
    rng = np.random.default_rng(41 + UPSTANDS.index(kind) * 3 + side)
    sc = RP.Scene(bool(side))
    _upstand(sc, rng, kind)
    return sc.render(0, True, True)


def recess_piece(side, first):
    """The balcony square: its concrete floor (lit at the open front, the recess's shade deepening
    to the back), the shadow on its back wall (deeper under the slab above) and, on the first
    square along the wall, on its side wall."""
    rng = np.random.default_rng(71 + 2 * side + first)
    sc = RP.Scene(bool(side))
    fl = _tex(FLOOR, 64, 64, rng, 2.0)
    fl[..., :3] *= np.linspace(0.62, 0.96, 64)[None, :, None]   # out from the back wall: darker at the back
    fl[:, :2, :3] *= 0.8
    sc.quad((0.0, 0.0, 0.004), (1.0, 0, 0), (0, 1.0, 0), fl, light=1.0)
    rows = 192
    sh = np.zeros((rows, 64, 4))
    sh[..., 3] = np.clip(np.linspace(190, 140, rows), 0, 255)[:, None]   # under the slab, then the recess's shade
    # (alpha is the share darkened: review 2, a recess in brick read light; now about half its tone)
    sc.quad((WALL + 0.004, 0.0, 3.0), (0, 1.0, 0), (0, 0, -3.0), sh, kind="soft")
    if first:
        side_sh = np.zeros((rows, 64, 4))
        side_sh[..., 3] = (np.clip(np.linspace(200, 150, rows), 0, 255)[:, None]
                           * np.linspace(1.0, 0.7, 64)[None, :])          # lighter towards the open front
        sc.quad((0.0, WALL + 0.004, 3.0), (1.0, 0, 0), (0, 0, -3.0), side_sh, kind="soft")
    return sc.render(0, True, True)


def canopy_piece(side, base, base_depth):
    """The tower's parapet picture (`base`, its DEPTH `base_depth`) over a thin concrete canopy
    projecting 0.36 m from the face at the roof's edge: its top, its lit front edge, a dark
    shadow line under it. The parapet's own pixels stay; the canopy's fill around them."""
    rng = np.random.default_rng(91 + side)
    sc = RP.Scene(bool(side))
    edge = _tex((216, 214, 204), 8, 64, rng, 1.5)
    edge[0, :, :3] *= 1.06
    edge[-1, :, :3] *= 0.7
    sc.box(0.0, WALL + 0.36, 0.0, 1.0, -0.14, 0.0, edge, top=(206, 204, 196))
    soff = np.zeros((10, 64, 4))
    soff[..., 3] = np.linspace(150, 0, 10)[:, None]
    sc.quad((WALL + 0.002, 0.0, -0.14), (0, 1.0, 0), (0, 0, -0.16), soff, kind="soft")
    tile, dep = sc.render(0, True, True)
    can_depth = RP._depth_of(tile, dep)
    keep = base[..., 3] > 0
    out = tile.copy()
    out[keep] = base[keep]
    out_d = can_depth.copy()
    out_d[keep] = base_depth[keep]
    return out, out_d


def _parapet():
    from sheet_paths import sheet_file
    src, i_w, i_n = PARAPET_SRC
    im = np.asarray(Image.open(sheet_file(f"{src}.png")).convert("RGBA"))
    dp = np.asarray(Image.open(sheet_file(f"DEPTH_{src}.png")).convert("RGBA"))

    def cut(a, i):
        c, r = i % 8, i // 8
        return a[r * F.TILE_H:(r + 1) * F.TILE_H, c * F.TILE_W:(c + 1) * F.TILE_W].copy()
    return [(cut(im, i), cut(dp, i)) for i in (i_w, i_n)]


def tiles():
    """[(tile, depth picture)] in slot order (depth pictures as DEPTH_ wants them)."""
    out = [None] * SIZE
    for k, kind in enumerate(UPSTANDS):
        for side in (0, 1):
            t, d = upstand_piece(kind, side)
            out[2 * k + side] = (t, RP._depth_of(t, d))
    for first, base in ((1, RECESS), (0, RECESS + 2)):
        for side in (0, 1):
            t, d = recess_piece(side, first)
            out[base + side] = (t, RP._depth_of(t, d))
    for side, (pt, pd) in enumerate(_parapet()):
        out[CANOPY + side] = canopy_piece(side, pt, pd)
    return out


def slots() -> list:
    """The upstands and the canopied parapet: their wall edge's collision (a West piece collideW, a
    North one collideN; no Hoppable: not to be vaulted); the recess pieces decoration."""
    out = [None] * SIZE
    for i in list(range(0, RECESS)) + [CANOPY, CANOPY + 1]:
        out[i] = {"props": [["collideW" if i % 2 == 0 else "collideN", ""],      # (sight passes: walk_balconies.RAIL_PROPS)
                            ["transparentW" if i % 2 == 0 else "transparentN", ""],
                       ["HoppableW" if i % 2 == 0 else "HoppableN", ""]]}
    return out


def write(out_dir: str | None) -> list:
    """The three wall sheets and fixtures_slab_uk_01 into `out_dir` (a staging folder) as well,
    or with None only into Tile_creator's build/sheets; the pack order gets them (--build)."""
    import shutil
    from sheet_paths import sheet_file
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
    made = tiles()
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    paths = [sheet_file(f) for f in (SHEET + ".png", f"DEPTH_{SHEET}.png", SHEET + ".slots.json")]
    F.write_sheet(paths[0], [p[0] if p is not None else blank for p in made])
    F.write_sheet(paths[1], [p[1] if p is not None else blank for p in made])
    with open(paths[2], "w", encoding="utf-8") as f:
        json.dump(slots(), f)
    print("wrote", SHEET, len(made), "slots")
    got.append(SHEET)
    if out_dir:
        for p in paths:
            shutil.copyfile(p, os.path.join(out_dir, os.path.basename(p)))
    return got


def write_order() -> None:
    raw = open(ORDER, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    have = json.loads(raw)
    add = [s for s in WALL_SHEETS + [SHEET] if s not in have]
    if add:
        text = json.dumps(have + add, indent=1)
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
