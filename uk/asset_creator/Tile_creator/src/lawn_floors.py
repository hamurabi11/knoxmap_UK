"""A freshly mown, striped English lawn: blends_natural_01_uk04.

    python lawn_floors.py [--level L]
        -> build/sheets/ground/blends_natural_01_uk04.png, blends_natural_01_uk04.slots.json
           ../build/preview/garden/lawn_stripes_y.png, lawn_stripes_x.png   an 8 x 12 lawn, striped along
               y / along x, ordinary grass (blends_natural_uk_01 medium) on one side, a crazy-paving patio
               (floors_garden_uk_01) on another, at game zoom
           ../build/preview/garden/lawn_both_half.png (the two at half zoom), lawn_zoom.png (3x), lawn_sheet.png

A back-garden lawn just cut with a roller mower: stripes one mower width wide, alternately light (mown
away from the viewer: the grass leans away and its blades' sides catch the light) and dark (mown
towards: we look into the shaded tips). One square (1 m) is one stripe: a lawn is laid as whole squares
alternating light / dark across the stripes, the same kind of square all along a stripe. Named
blends_natural_01_* from the start: the game knows natural ground by that prefix (pack.py NATURAL_NAMES:
erosion, digging, footsteps, ground cover).

Slots (8 columns, 1 row; every slot a full floor square, laid whole as loose floor tiles - as
floors_garden_uk_01 by Building_types gardens/dress.py - each as vanilla's medium grass, blends_natural_01_32):

    0  mown_light_x    a light stripe running along x (mown towards -x, west: the blades lean up-left)
    1  mown_dark_x     a dark stripe running along x  (mown towards +x: the blades lean down-right, at us)
    2  mown_light_y    a light stripe running along y (mown towards -y, north: the blades lean up-right)
    3  mown_dark_y     a dark stripe running along y  (mown towards +y: the blades lean down-left)
    4-7                the same four again, their own blades (another seed): pick 0/4, 1/5, 2/6, 3/7 at
                       random along a stripe so a long stripe does not repeat every metre

How (as grass.py, which drew the ordinary grass, at flags.LEVEL, the user's 2/3):
- blades 1 px wide standing up the screen, drawn on grass.HI x HI texels a square (a pixel up the
  screen is two texels along (-1, -1)) and projected with grass.project_hi; the colours are grass.py's
  medium set (the user's Leafy_Grass photo, LEVEL of the way from vanilla's olive to its green), but
  shorter blades (mown), denser, their colour spread cut to EVEN (an even, healthy sward);
- light / dark: each blade leans LEAN px sideways per px up, the way the stripe was mown; a light
  stripe's blades longer with bright tips (sheen), a dark stripe's short (seen end-on) and dim; then the
  whole square STRIPE brighter or darker, a little paler / greener (SAT). The pair's mean is set to the
  ordinary medium grass's measured mean, channel by channel: a lawn beside grass is the same grass, cut;
- seams: blades wrap (the texture is a torus); along a stripe the slow mottle (MOTTLE, the mower's
  pressure) is one fixed field near the edges where squares of a stripe meet and each variant's own
  inside (garden_floors' fixed_then_own), so any variant meets any other; across a stripe the light / dark difference fades to
  nothing over EDGE_SOFT texels at the two edges the stripe runs along, so a light square and a dark one
  meet in a straight, slightly soft line (no step, no halo) and either meets plain grass at its tone;
- all eight quantised together to grass.COLOURS; then a few flecks inside the square (never near an
  edge): a daisy on three of the eight, a clover patch on two.
check() prints the seams and the colour against the ordinary grass.
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

import flags
import floor_tiles as F
import grass as G
import pavements as P
from sheet_paths import sheet_file

SHEET = "blends_natural_01_uk04"
AC = os.path.normpath(os.path.join(flags.ROOT, ".."))           # asset_creator
PREVIEW = os.path.join(AC, "build", "preview", "garden")
LIKE = "blends_natural_01_32"           # vanilla's medium grass: Grass_Medium, grassFloor, natureFloor, solidfloor
GRASS = ("blends_natural_uk_01", [16 + i for i in (0, 5, 6, 7)])   # the ordinary grass: our medium set's full squares
BASE = 32                                # grass.SETS: the medium set's photo and colours
H = G.HI                                 # texels a square for blades (128)

BLADES = 5000                            # blades a square (grass.py 5200; 7600 overdrew them into speckle: review)
BLADE_LEN = {"light": (3, 6), "dark": (2, 5)}    # px tall, 3-5 / 2-4 (grass.py 2-6): mown; a dark stripe's seen end-on
TIP = {"light": (0.84, 1.16), "dark": (0.80, 1.06)}   # root -> tip shade; a light stripe's tips catch the light
LEAN = 0.2                               # px sideways a px up: the way the stripe was mown (0.45 chopped
LEAN_JITTER = 0.1                        #   every blade into diagonal fragments: review)
EVEN = 0.85                              # of grass.py's blade-to-blade colour spread: short, even grass
GAP_SHADE = 0.74                         # the shade between blades, against the blades' colour (grass.py 0.72)
STRIPE = 0.07                            # light x (1 + STRIPE), dark x (1 - STRIPE)
SAT = {"light": -0.06, "dark": 0.08}     # colour against grey: a light stripe silvered, a dark one deeper
EDGE_SOFT = 5                            # texels (of H) over which light / dark fades out at a stripe's edge
MOTTLE = 0.018                           # slow tone along a stripe
MOTTLE_SIGMA = (5.0, 22.0)               # its blur across / along the stripe, texels
FIXED_EDGE = (4, 8)                      # the mottle the same in every variant within 4 texels (fading to each
                                         #   variant's own by 8) of an edge where squares of a stripe meet; 10-26
                                         #   made the dark stripes repeat every metre (review 2026-11-12)
FIXED_SHARE = 0.5                        # the held mottle at half strength
DAISY = np.array([226.0, 224.0, 206.0])
CLOVER = np.array([0.86, 1.04, 1.12])    # a clover leaf against the grass: bluer, a shade lighter
DAISY_SLOTS = (0, 3, 6)                  # one daisy each, on 3 of the 8 (more lined up in a grid: review)
CLOVER_SLOTS = (1, 7)                    # one irregular clover patch each
FLECK_MARGIN = 18                        # texels: no fleck nearer an edge (the same 2 x 8 squares repeat)

KINDS = [("light", "x"), ("dark", "x"), ("light", "y"), ("dark", "y")]
SLOT_NAMES = [f"mown_{s}_{a}" + ("" if v == 0 else "_b") for v in range(2) for s, a in KINDS]

_yy, _xx = np.mgrid[0:H, 0:H]


def rng_for(*key) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(repr(("lawn",) + key).encode()))


def periodic_noise(rng, sigma: tuple[float, float]) -> np.ndarray:
    """A smooth H x H field that tiles with itself, std 1; sigma along (y, x)."""
    f = ndimage.gaussian_filter(rng.normal(size=(H, H)), sigma, mode="wrap")
    return (f - f.mean()) / (f.std() or 1)


def palette(level: float) -> tuple[np.ndarray, np.ndarray]:
    """grass.blades' colours for the medium set: its target colour and the blades' spread about it."""
    photo, sample, _worn = G.SETS[BASE]
    a = G.area(photo, sample).reshape(-1, 3)
    green = a[(a[:, 1] > a[:, 0]) & (a[:, 1] > a[:, 2])]
    vmean = np.mean([t[F.DIAMOND][:, :3].astype(float).mean(0) for t in G.vanilla_full(BASE)], 0)
    pmean = green.mean(0)
    target = vmean + (pmean - vmean) * level
    target *= vmean.mean() / max(target.mean(), 1)
    dev = (green - pmean) * (0.6 + 0.4 * level) * G.BLADE_SPREAD
    grey = dev.mean(-1, keepdims=True)
    dev = grey + (dev - grey) * 0.6
    return target, dev * EVEN


def across(axis: str) -> np.ndarray:
    """Texels from the nearer of the two edges a stripe runs along (along x: the north and south
    edges, y = 0 and H)."""
    d = np.minimum(_yy + 0.5, H - _yy - 0.5) if axis == "x" else np.minimum(_xx + 0.5, H - _xx - 0.5)
    return d


def sward(stripe: str, axis: str, v: int, target: np.ndarray, dev: np.ndarray) -> np.ndarray:
    """The blades of one square (H x H x 3, a torus), leaning the way it was mown, at the target's
    mean brightness: the light / dark tone is laid on after (tone)."""
    rng = rng_for("blades", stripe, axis, v)
    tex = np.tile(target * GAP_SHADE, (H, H, 1))
    # screen x of the way it was mown: -x (west) is up-left, +x down-right, -y (north) up-right, +y down-left
    away = -1 if axis == "x" else 1
    side = away if stripe == "light" else -away
    lo, hi = TIP[stripe]
    for _ in range(BLADES):
        x, y = rng.integers(0, H, 2)
        n = rng.integers(*BLADE_LEN[stripe])
        col = target + dev[rng.integers(len(dev))]
        lean = side * LEAN + rng.normal(0, LEAN_JITTER)
        for k in range(n):                                     # root (dark) to tip (light)
            shade = lo + (hi - lo) * k / max(1, n - 1)
            dx = int(round(lean * k))                          # a px right is a texel (+1, -1)
            for dd in (0, 1):                                  # a px up is two texels (-1, -1): fill both
                tex[(y - 2 * k - dd - dx) % H, (x - 2 * k - dd + dx) % H] = col * shade
    return tex * (target.mean() / tex.reshape(-1, 3).mean(0).mean())


def flecks(tex: np.ndarray, slot: int) -> None:
    """A daisy (one pale pixel) on DAISY_SLOTS, a clover patch (one irregular cluster of rounder, bluer
    pixels) on CLOVER_SLOTS, well inside the square; drawn after quantising (the palette had no room
    for them: review). Each slot's own place, so no fleck recurs from square to square."""
    rng = rng_for("flecks", slot)
    inside = lambda: rng.integers(FLECK_MARGIN, H - FLECK_MARGIN, 2)
    if slot in DAISY_SLOTS:
        x, y = inside()
        for dd in (0, 1):                                      # a pixel: two texels along (-1, -1)
            tex[y - dd, x - dd] = tex[y - dd, x - dd] * 0.25 + DAISY * 0.75
    if slot in CLOVER_SLOTS:
        x, y = inside()
        for _ in range(rng.integers(5, 9)):                    # leaves on a random walk: a ragged patch
            for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
                tex[y + b, x + a] = tex[y + b, x + a] * CLOVER * rng.uniform(1.0, 1.08)
            x, y = x + rng.integers(-2, 3), y + rng.integers(-2, 3)


def tone(tex: np.ndarray, stripe: str, axis: str, v: int) -> np.ndarray:
    """The stripe's light or dark (and its colour against grey), fading out at the edges it runs
    along; the slow mottle along it, fixed near the edges where squares of the stripe meet; then each
    line along the stripe set to its intended mean (a light stripe came out darker along one edge, the
    blades' and the mottle's chance: review), so both long edges meet their neighbours alike."""
    k = np.clip(across(axis) / EDGE_SOFT, 0, 1)
    k = k * k * (3 - 2 * k)                                    # smoothstep: no kink, no halo
    sign = 1 if stripe == "light" else -1
    grey = tex.mean(-1, keepdims=True)
    out = grey + (tex - grey) * (1 + SAT[stripe] * k[..., None])
    sig = MOTTLE_SIGMA if axis == "x" else MOTTLE_SIGMA[::-1]   # (y, x): long along the stripe
    along = np.minimum(_xx + 0.5, H - _xx - 0.5) if axis == "x" else np.minimum(_yy + 0.5, H - _yy - 0.5)
    inner = np.clip((along - FIXED_EDGE[0]) / (FIXED_EDGE[1] - FIXED_EDGE[0]), 0, 1)
    fixed = periodic_noise(rng_for("mottle", axis), sig)
    own = periodic_noise(rng_for("mottle", axis, stripe, v), sig)
    out = out * (1 + MOTTLE * (FIXED_SHARE * fixed * (1 - inner) + own * inner))[..., None]
    line_axis = 1 if axis == "x" else 0                        # averaging along the stripe
    have = out.mean(-1).mean(line_axis, keepdims=True)
    want = tex.mean() * (1 + sign * STRIPE * k).mean(line_axis, keepdims=True)
    return out * (want / have)[..., None]


def build(level: float = flags.LEVEL) -> list[np.ndarray]:
    """The eight squares' textures (H x H x 3 uint8), in slot order, the light + dark pair's mean set
    to the ordinary grass's, the eight quantised together, then their flecks."""
    target, dev = palette(level)
    texs = []
    for v in range(2):
        for stripe, axis in KINDS:
            texs.append(tone(sward(stripe, axis, v, target, dev), stripe, axis, v))
    want = grass_mean()
    have = np.mean([diamond_mean(G.project_hi(np.clip(t, 0, 255).astype(np.uint8))) for t in texs], 0)
    texs = [t * (want / have) for t in texs]
    both = np.clip(np.concatenate(texs, 1), 0, 255).astype(np.uint8)
    both = np.asarray(Image.fromarray(both).quantize(G.COLOURS, method=Image.Quantize.MEDIANCUT).convert("RGB"))
    out = [t.astype(float) for t in np.split(both, len(texs), 1)]
    for slot, t in enumerate(out):
        flecks(t, slot)
    return [np.clip(t, 0, 255).astype(np.uint8) for t in out]


def diamond_mean(tile: np.ndarray) -> np.ndarray:
    return tile[F.DIAMOND][:, :3].astype(float).mean(0)


def grass_tiles() -> list[np.ndarray]:
    return [F.sheet_tile(sheet_file(GRASS[0] + ".png"), i) for i in GRASS[1]]


def grass_mean() -> np.ndarray:
    return np.mean([diamond_mean(t) for t in grass_tiles()], 0)


def write_slots() -> str:
    """<sheet>.slots.json in the format pack.py's _add_slots reads: each slot like vanilla's medium grass."""
    path = sheet_file(SHEET + ".slots.json")
    json.dump([{"like": LIKE, "name": n} for n in SLOT_NAMES], open(path, "w", encoding="utf-8"), indent=1)
    return path


# ---- seams and colour ------------------------------------------------------------------------------

def check(texs: list[np.ndarray], tiles: list[np.ndarray]) -> None:
    """Along a stripe: the step across the seam between any two variants of a kind, against the step
    between neighbouring texels inside (about 1: no seam). Across: the mean step at a light / dark
    edge against the full light / dark difference (small: they meet softly), and the pair's colour
    against the ordinary grass."""
    lum = [t.astype(float).mean(-1) for t in texs]
    inner = np.mean([np.abs(np.diff(l, axis=a)).mean() for l in lum for a in (0, 1)])
    for k, (stripe, axis) in enumerate(KINDS):
        a_, b_ = lum[k], lum[k + 4]
        if axis == "x":            # along x: east edge of one against the west edge of the other
            seam = np.mean([np.abs(p[:, -1] - q[:, 0]).mean() for p in (a_, b_) for q in (a_, b_)])
        else:
            seam = np.mean([np.abs(p[-1] - q[0]).mean() for p in (a_, b_) for q in (a_, b_)])
        print(f"  {SLOT_NAMES[k]:14s} along-stripe seam/inside step {seam / inner:.2f}")
    for axis, (li, di) in (("x", (0, 1)), ("y", (2, 3))):
        L, D = lum[li], lum[di]
        if axis == "x":            # a dark square south of a light one: L's south row against D's north row
            edge = abs(L[-8:].mean() - D[:8].mean())
        else:
            edge = abs(L[:, -8:].mean() - D[:, :8].mean())
        full = L.mean() - D.mean()
        print(f"  stripes along {axis}: light - dark {full:.1f} grey levels ({full / D.mean() * 100:.0f}%), "
              f"step at their edge (8 texels each side) {edge:.1f}")
    light = np.mean([diamond_mean(tiles[i]) for i in (0, 2, 4, 6)], 0)
    dark = np.mean([diamond_mean(tiles[i]) for i in (1, 3, 5, 7)], 0)
    g = grass_mean()
    print(f"  light {light.round().astype(int).tolist()}  dark {dark.round().astype(int).tolist()}  "
          f"pair {((light + dark) / 2).round(1).tolist()}  ordinary grass {g.round(1).tolist()}")


# ---- previews ----------------------------------------------------------------------------------------

def lawn_scene(tiles: list[np.ndarray], axis: str, seed: int = 3) -> Image.Image:
    """An 8 x 12 lawn (12 along the stripes) striped along `axis`, ordinary grass on its west
    (stripes along y) or south (along x) side and round the rest, a crazy-paving patio on its north
    (along y) or east (along x) side; the grass's blend strips on the patio where it meets grass or
    lawn (the bitmap paints grass under the lawn, stone under the patio)."""
    rng = np.random.default_rng(seed)
    garden = [F.sheet_tile(sheet_file("floors_garden_uk_01.png"), i) for i in range(4)]
    grass = grass_tiles()
    strips = {d: F.sheet_tile(sheet_file(GRASS[0] + ".png"), 16 + i)        # medium grass's blend strips
              for d, i in (("n", 8), ("w", 9), ("e", 10), ("s", 11))}
    if axis == "y":
        nx, ny = 12, 16
        lawn = {(x, y) for x in range(3, 11) for y in range(3, 15)}
        patio = {(x, y) for x in range(1, 12) for y in range(0, 3)}
    else:
        nx, ny = 16, 12
        lawn = {(x, y) for x in range(1, 13) for y in range(1, 9)}
        patio = {(x, y) for x in range(13, 16) for y in range(0, 11)}
    light, dark = ((0, 4), (1, 5)) if axis == "x" else ((2, 6), (3, 7))
    cells = {}
    for x in range(nx):
        for y in range(ny):
            if (x, y) in lawn:
                across_i = x if axis == "y" else y            # stripes alternate across their direction
                pick = light if across_i % 2 == 0 else dark
                cells[(x, y)] = [tiles[pick[rng.integers(2)]]]
            elif (x, y) in patio:
                cells[(x, y)] = [garden[rng.integers(4)]]
                for d, (dx, dy) in (("n", (0, -1)), ("w", (-1, 0)), ("e", (1, 0)), ("s", (0, 1))):
                    nb = (x + dx, y + dy)
                    if nb not in patio and 0 <= nb[0] < nx and 0 <= nb[1] < ny:
                        cells[(x, y)].append(strips[d])
            else:
                cells[(x, y)] = [grass[rng.integers(len(grass))]]
    return P.scene(cells, nx, ny)


def previews(tiles: list[np.ndarray]) -> None:
    os.makedirs(PREVIEW, exist_ok=True)
    pics = {a: lawn_scene(tiles, a) for a in ("y", "x")}
    for a, p in pics.items():
        p.save(os.path.join(PREVIEW, f"lawn_stripes_{a}.png"))
    w = sum(p.width for p in pics.values()) + 20
    h = max(p.height for p in pics.values())
    both = Image.new("RGBA", (w, h), (40, 40, 40, 255))
    both.alpha_composite(pics["y"], (0, 0))
    both.alpha_composite(pics["x"], (pics["y"].width + 20, 0))
    both.resize((w // 2, h // 2), Image.LANCZOS).save(os.path.join(PREVIEW, "lawn_both_half.png"))
    # 3x: a 4 x 4 patch striped along y, then along x, nearest-neighbour (the pixels as drawn)
    zooms = []
    for light, dark, by_x in (((2, 6), (3, 7), True), ((0, 4), (1, 5), False)):
        cells = {(x, y): [tiles[(light if ((x if by_x else y) % 2 == 0) else dark)[(x * 7 + y * 3) % 2]]]
                 for x in range(4) for y in range(4)}
        z = P.scene(cells, 4, 4)
        zooms.append(z.resize((z.width * 3, z.height * 3), Image.NEAREST))
    zw, zh = zooms[0].size
    z = Image.new("RGBA", (2 * zw + 20, zh), (40, 40, 40, 255))
    z.alpha_composite(zooms[0], (0, 0))
    z.alpha_composite(zooms[1], (zw + 20, 0))
    z.save(os.path.join(PREVIEW, "lawn_zoom.png"))
    sheet = Image.new("RGBA", (128 * 8, 72), (255, 0, 255, 255))
    for i, t in enumerate(tiles):
        sheet.alpha_composite(Image.fromarray(t[186:258]), (i * 128, 0))
    sheet.resize((128 * 8 * 2, 72 * 2), Image.NEAREST).save(os.path.join(PREVIEW, "lawn_sheet.png"))


def main() -> None:
    level = float(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else flags.LEVEL
    texs = build(level)
    tiles = [G.project_hi(t) for t in texs]
    check(texs, tiles)
    path = sheet_file(SHEET + ".png")
    F.write_sheet(path, tiles)
    print("wrote", path, "and", write_slots())
    for i, t in enumerate(tiles):
        print(flags.stats(f"  {i} {SLOT_NAMES[i]}", t))
    previews(tiles)
    print("previews in", PREVIEW)


if __name__ == "__main__":
    main()
