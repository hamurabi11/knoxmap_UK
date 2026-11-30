"""More UK pavement surfaces, in vanilla's 16-slot floor sets (floor_tiles.floor_set).

    python pavements.py [--level L] [--only blends_street_uk_05,...]
        -> build/sheets/<group>/blends_street_uk_04.png ... _10.png
           build/preview/pavements_<sheet>_street.png   each on a short stretch of street
           build/preview/pavements_<sheet>_sheet.png    its 16 slots
           build/preview/pavements_all.png, pavements_all_zoom.png

What each sheet is (SURFACES): the 1990s tarmac footway, red brindle and buff
block paving in 90-degree herringbone, granite setts in courses, York stone
flags, and blister tactile paving in buff (uncontrolled crossings) and red
(controlled: zebra and signals). Integration (pack, register, ground colours,
where Build lays each) is in the note returned with this work, not done here.

How they are made (APPROACH.md section 6, at flags.LEVEL, the user's 2/3):
- The units are drawn, not taken from a photo: a layout per surface on the
  square's 64 x 64 texels (64 px a metre), with its joints drawn the way
  flags.py draws them (flags.at MORTAR / SHADOW for flags, a bevel and a dark
  joint for blocks and setts). Every layout meets itself across the square's
  edges in every variant: a unit that crosses an edge (a herringbone block, a
  sett) is the same unit, same colour and grain, in all four variants; only
  the units inside a square change.
- The grain in the faces is the user's own photos' (flags.samples: the
  concrete flags of UK_Pavement_Urban and Kerb_Top_Example; tarmac.area for
  the footway), cut to vanilla's level as flags.face cuts it (its own detail
  scaled from FACE_STD at 0 to the photo's at 1).
- Colours, tone ratios and unit sizes are measured from Geograph and Commons
  photos (reference/found/pavements: sources.json, measured.json; CC BY-SA,
  so look only - no pixel of them is in a tile): each surface's palette is
  the photo's colours relative to their grey, the colour cast kept at
  CHROMA (flags.CHROMA_KEEP at 0 -> the photo's at 1), unit-to-unit tone at
  flags.TONE_KEEP -> 1, brightness set against our own flags and tarmac
  (LUM), not the camera's exposure.
- Sizes on the tile grid (whole texels, joints on the 0.5 m lines where the
  surface has flags): herringbone blocks 16 x 8 texels (250 x 125 mm against
  the real 200 x 100: the period has to divide the square), setts in 125 mm
  courses 150-250 mm long, York stone flags 0.34-0.69 m long in fixed courses
  0.28-0.38 m wide, tactile slabs 0.5 m (real 400 mm) with 6 x 6
  domes each (real 66 mm pitch).
"""
from __future__ import annotations

import os
import sys
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

import flags
import floor_tiles as F
import tarmac
from sheet_paths import sheet_file

T = F.TEX                     # 64 texels a square
PREVIEW = os.path.join(flags.BUILD, "preview")

# Each surface: what it is, its layout, its palette [(photo colour, share)],
# its brightness (LUM, mean grey of the faces), its joints, the grain's
# strength against the concrete flags' (GRAIN), the measured source.
# Palettes are the measured clusters (measured.json) of the photo named; LUM
# is set against our flags (blends_street_uk_01, 125) and carriageway (102).
SURFACES = {
    "blends_street_uk_04": dict(
        name="tarmac footway (1990s, dense bitumen macadam)", layout="tarmac",
        lum=112.0, cast=(1.0, 0.99, 1.02),
        src="tactile/geograph_6595142 (footway beside buff blister: tarmac 0.79 of the buff)"),
    "blends_street_uk_05": dict(
        name="block paving, red brindle, 90-degree herringbone", layout="herringbone",
        palette=[((176, 104, 82), 0.34), ((160, 92, 74), 0.30), ((140, 84, 72), 0.26), ((96, 80, 76), 0.10)],
        lum=97.0, grain=0.9, chroma=0.9, joint=("bevel", 1.05, 0.70),      # review 2026-10-29: red by the flags; then 10% less cast and light (user)
        src="block_red/geograph_4613217 (a drive), commons pale grey/pink herringbone (joint 4% of a block)"),
    "blends_street_uk_06": dict(
        name="block paving, buff, 90-degree herringbone", layout="herringbone",
        palette=[((196, 176, 132), 0.35), ((184, 164, 122), 0.30), ((205, 188, 146), 0.20), ((170, 150, 112), 0.15)],
        lum=135.0, grain=0.9, joint=("bevel", 1.05, 0.74),                 # review 2026-10-29: yellower, apart from 05
        src="block_buff/geograph_6345369 (Coventry precinct), geograph_4493936"),
    "blends_street_uk_07": dict(
        name="granite setts in courses", layout="setts",
        palette=[((213, 209, 200), 0.30), ((198, 194, 184), 0.30), ((182, 178, 169), 0.22), ((229, 226, 218), 0.10),
                 ((200, 172, 165), 0.02), ((150, 155, 165), 0.03)],
        lum=116.0, grain=0.95, joint=("bevel", 1.06, 0.54),
        src="setts/commons Somerset House courtyard (joint 0.63 of a face), geograph_4124770 Wisbech, "
            "commons High Street Guildford"),
    "blends_street_uk_08": dict(
        name="York stone flags (riven sandstone)", layout="york",
        palette=[((133, 119, 93), 0.37), ((139, 125, 101), 0.31), ((127, 112, 86), 0.24), ((150, 136, 113), 0.08)],
        lum=114.0, grain=1.25, tone=1.6, stains=True, joint=("flags",),
        src="yorkstone/geograph_6427696 (stone pavement, joints 0.43 of a face)"),
    "blends_street_uk_09": dict(
        name="tactile paving, blister, buff (uncontrolled crossings)", layout="tactile",
        palette=[((192, 180, 145), 0.6), ((204, 191, 156), 0.4)],     # the mean of t3 (193, 171, 148) and 7864621 (91, 90, 67) at t3's grey, and a paler slab
        lum=141.0, grain=0.35, joint=("flags",),
        src="tactile/geograph_6595142 (buff 1.26 x the footway beside it), geograph_5258669 and geograph_7864621 (colour)"),
    "blends_street_uk_10": dict(
        name="tactile paving, blister, red (zebra and signal crossings)", layout="tactile",
        palette=[((170, 85, 70), 0.55), ((178, 90, 74), 0.45)],     # "red buff" tactile, a clear brick red (coordinator, 2026-10-29: it read brown); apart from the blocks
        lum=110.0, grain=0.35, chroma=1.0, joint=("flags",),
        src="tactile/geograph_7850303 (zebra crossing, Beeston), geograph_2978629"),
}


def at(level: float, a: float, b: float) -> float:
    return a + (b - a) * level


# ---- grain from the user's own photos ---------------------------------------------------------

_GRAIN: list | None = None


def grain_faces(level: float) -> list[np.ndarray]:
    """The user's flag faces as unit-free grain (32 x 32, luminance), each
    scaled as flags.face scales it: FACE_STD at level 0, the photo's own at 1."""
    global _GRAIN
    if _GRAIN is None:
        out = []
        for _k, im in sorted(flags.samples().items()):
            if _k == "E":                                    # the cracked flag: its crack is not grain
                continue
            small = np.asarray(im.resize((flags.FLAG, flags.FLAG), Image.BOX), float).mean(-1)
            blur = ndimage.gaussian_filter(small, 6)
            detail, mottle = small - blur, blur - blur.mean()
            out.append((detail, mottle, float(np.concatenate([detail, mottle]).std() or 1.0)))
        _GRAIN = out
    faces = []
    for detail, mottle, d in _GRAIN:
        std = flags.FACE_STD + (d - flags.FACE_STD) * level
        faces.append((detail + (0.6 + 0.4 * level) * mottle) / d * std)
    return faces


def grain_patch(faces: list[np.ndarray], rng) -> np.ndarray:
    """A 64 x 64 grain field from one face turned and mirrored round itself."""
    f = np.rot90(faces[rng.integers(len(faces))], rng.integers(4))
    f = np.concatenate([f, f[:, ::-1]], 1)
    f = np.concatenate([f, f[::-1]], 0)
    return np.roll(f, (rng.integers(T), rng.integers(T)), (0, 1))


# ---- layouts: (uid map, {uid: (origin x, origin y, w, h, fixed key or None)}) ----------------

def layout_herringbone(_rng) -> tuple[np.ndarray, dict]:
    """90-degree herringbone of 2:1 blocks, a unit U texels: bands of an
    east-pointing block at (n + 4m, n) and a south-pointing one below its
    west end, repeating every 4 units across and down. The layout is the same
    in every variant; the blocks across an edge keep their colour (fixed)."""
    U = 8
    n_units = T // U
    uid = -np.ones((T, T), int)
    units = {}
    k = 0
    for m in range(n_units // 4):
        for n in range(n_units):
            for horiz in (True, False):
                x0 = n + 4 * m
                y0 = n if horiz else n + 1
                w, h = (2, 1) if horiz else (1, 2)
                cells = [((x0 + i) % n_units, (y0 + j) % n_units) for i in range(w) for j in range(h)]
                wraps = (x0 % n_units + w > n_units) or (y0 % n_units + h > n_units)
                for cx, cy in cells:
                    assert uid[cy * U, cx * U] < 0, "herringbone overlaps"
                    uid[cy * U:(cy + 1) * U, cx * U:(cx + 1) * U] = k
                units[k] = ((x0 % n_units) * U, (y0 % n_units) * U, w * U, h * U, ("hb", x0 % n_units, y0 % n_units, horiz)
                            if wraps else None)
                k += 1
    assert (uid >= 0).all()
    return uid, units


SETT_COURSE = 8                 # texels: 125 mm courses
SETT_LEN = (10, 16)             # texels: 150-250 mm


def layout_setts(rng) -> tuple[np.ndarray, dict]:
    """Courses along x; in each, one sett across the square's west/east edge
    at a place fixed for that course (FIXED_RNG: the same in every variant),
    the rest of the course cut into setts of SETT_LEN at random."""
    fixed = np.random.default_rng(101)
    uid = np.zeros((T, T), int)
    units = {}
    k = 0
    for r in range(T // SETT_COURSE):
        y0 = r * SETT_COURSE
        length = int(fixed.integers(SETT_LEN[0], SETT_LEN[1] + 1))
        start = -int(fixed.integers(2, length - 1))           # the edge sett: from start to start + length
        xs = np.arange(T)
        rows = slice(y0, y0 + SETT_COURSE)
        on = ((xs - start) % T) < length
        uid[rows, on] = k
        units[k] = (start % T, y0, length, SETT_COURSE, ("sett", r))
        k += 1
        x, end = start + length, start + T                     # the rest: [x, end)
        room = end - x
        parts = max(1, round(room / 13))
        cuts = sorted(rng.choice(np.arange(SETT_LEN[0], room - SETT_LEN[0] + 1), parts - 1, replace=False)) if parts > 1 else []
        # keep every sett within SETT_LEN-ish: redraw a few times if a part is too short
        for _ in range(20):
            bounds = [0, *cuts, room]
            if all(b - a >= SETT_LEN[0] - 2 for a, b in zip(bounds, bounds[1:])):
                break
            cuts = sorted(rng.choice(np.arange(SETT_LEN[0], room - SETT_LEN[0] + 1), parts - 1, replace=False))
        bounds = [0, *cuts, room]
        for a, b in zip(bounds, bounds[1:]):
            cols = (np.arange(x + a, x + b)) % T
            uid[rows, cols] = k
            units[k] = ((x + a) % T, y0, b - a, SETT_COURSE, None)
            k += 1
    return uid, units


YORK_COURSES = (24, 18, 22)      # texels: course widths across y, fixed in every variant (0.28-0.38 m)
YORK_LEN = (22, 44)              # texels: a flag's length along its course (0.34-0.69 m)


def layout_york(rng) -> tuple[np.ndarray, dict]:
    """Random-length York stone flags in courses along x, as layout_setts lays
    setts: the course lines fixed in every variant, in each course one flag
    across the square's west/east edge at a place fixed for that course (so a
    square's edge is not a joint everywhere), the rest of the course cut at
    random per variant into flags of YORK_LEN."""
    fixed = np.random.default_rng(202)
    uid = np.zeros((T, T), int)
    units = {}
    k, y0 = 0, 0
    for r, cw in enumerate(YORK_COURSES):
        rows = slice(y0, y0 + cw)
        length = int(fixed.integers(YORK_LEN[0], YORK_LEN[1] + 1))
        start = -int(fixed.integers(4, length - 4))
        xs = np.arange(T)
        uid[rows, ((xs - start) % T) < length] = k
        units[k] = (start % T, y0, length, cw, ("york", r))
        k += 1
        x, room = start + length, T - length
        bounds = [0, room]
        if room >= 2 * YORK_LEN[0]:                      # one cut, or two where there is room
            parts = 2 if room < 2 * YORK_LEN[1] - 8 else 3
            for _ in range(50):
                cuts = sorted(rng.choice(np.arange(YORK_LEN[0], room - YORK_LEN[0] + 1), parts - 1, replace=False))
                bounds = [0, *cuts, room]
                if all(b - a >= YORK_LEN[0] for a, b in zip(bounds, bounds[1:])):
                    break
        for a, b in zip(bounds, bounds[1:]):
            uid[rows, np.arange(x + a, x + b) % T] = k
            units[k] = ((x + a) % T, y0, b - a, cw, None)
            k += 1
        y0 += cw
    assert y0 == T
    return uid, units


def layout_flags(_rng) -> tuple[np.ndarray, dict]:
    """Four 0.5 m slabs, as flags.py lays them."""
    uid = np.zeros((T, T), int)
    units = {}
    for k in range(4):
        v, u = divmod(k, 2)
        uid[v * 32:(v + 1) * 32, u * 32:(u + 1) * 32] = k
        units[k] = (u * 32, v * 32, 32, 32, None)
    return uid, units


LAYOUTS = {"herringbone": layout_herringbone, "setts": layout_setts, "york": layout_york, "tactile": layout_flags}


# ---- colour ----------------------------------------------------------------------------------

def palette(spec: dict, level: float) -> tuple[np.ndarray, np.ndarray]:
    """The photo's colours at our brightness: each colour's cast (against
    its own grey) kept at CHROMA, its tone against the palette's mean kept at
    TONE, the whole set's mean grey LUM."""
    cols = np.array([c for c, _s in spec["palette"]], float)
    share = np.array([s for _c, s in spec["palette"]], float)
    share /= share.sum()
    grey = cols.mean(1, keepdims=True)
    chroma = spec.get("chroma", at(level, flags.CHROMA_KEEP, 1.0))   # a surface may keep the photo's full cast
    tone = at(level, flags.TONE_KEEP, 1.0)
    mean_grey = float((grey[:, 0] * share).sum())
    rel = 1 + (grey / mean_grey - 1) * tone                # tone against the set's mean
    cast = 1 + (cols / grey - 1) * chroma
    return spec["lum"] * rel * cast, share


def unit_tile(spec: dict, layout, rng, level: float, faces) -> np.ndarray:
    """One square of a unit surface (64 x 64 x 3, float)."""
    uid, units = layout
    cols, share = palette(spec, level)
    tex = np.zeros((T, T, 3))
    yy, xx = np.mgrid[0:T, 0:T]
    tone_jitter = spec.get("tone", 1.0) * 3.0 * at(level, flags.TONE_KEEP, 1.0)
    for k, (ox, oy, w, h, key) in units.items():
        r = np.random.default_rng(zlib.crc32(repr(key).encode())) if key is not None else rng
        c = cols[r.choice(len(cols), p=share)] + r.normal(0, tone_jitter)
        g = grain_patch(faces, r) * spec.get("grain", 1.0)
        m = uid == k
        lx, ly = (xx[m] - ox) % T, (yy[m] - oy) % T
        face = c + g[ly, lx][:, None]
        if spec["layout"] == "setts":                        # a cushioned top: lit on the north-west
            s = (lx / max(w - 1, 1) + ly / max(h - 1, 1)) / 2
            face = face * (1 + 0.07 * (0.5 - s))[:, None]
        if spec.get("stains") and r.random() < 0.45:          # a dark stain within the flag
            cx, cy = r.uniform(0.25, 0.75) * w, r.uniform(0.25, 0.75) * h
            rad = r.uniform(4, 9)
            d = np.hypot(lx - cx, ly - cy) / rad
            face = face * (1 - 0.09 * level * np.clip(1 - d, 0, 1) ** 1.5)[:, None]
        tex[m] = face
    joints(tex, uid, spec["joint"], level)
    if spec["layout"] == "tactile":
        domes(tex, level)
    return tex


def joints(tex: np.ndarray, uid: np.ndarray, style: tuple, level: float) -> None:
    """Joints between units, drawn: on the texel row/column each side of a
    change of unit (the square's edges compared across the wrap: every layout
    meets itself there). 'flags': flags.py's pale mortar on a unit's north and
    west edge, its shadow on the south and east. 'bevel': a lit north-west
    arris (nw x) and a dark joint south-east (se x)."""
    nw = (uid != np.roll(uid, 1, 0)) | (uid != np.roll(uid, 1, 1))
    se = (uid != np.roll(uid, -1, 0)) | (uid != np.roll(uid, -1, 1))
    mean = tex.reshape(-1, 3).mean(0)
    if style[0] == "flags":
        tex[se] *= flags.at("SHADOW", level)
        tex[nw] = mean * flags.at("MORTAR", level)
    else:
        _s, k_nw, k_se = style
        tex[nw & ~se] *= k_nw
        tex[se] = tex[se] * 0.35 + mean * k_se * 0.65       # a sand-and-grit joint, a little of the block's own colour


DOME_PITCH, DOME_OFF = 5, 3       # domes at 3-29 of a 32-texel slab: an even border


def domes(tex: np.ndarray, level: float) -> None:
    """6 x 6 domes a slab: a lit texel north-west, the dome's body, a shadow
    texel south-east (the game's light comes from the north-west on floors)."""
    lit, body, shade = 1.38 - 0.04 * level, 1.10, 0.74 - 0.04 * level
    for v0 in (0, 32):
        for u0 in (0, 32):
            for j in range(6):
                for i in range(6):
                    y, x = v0 + DOME_OFF + j * DOME_PITCH, u0 + DOME_OFF + i * DOME_PITCH
                    tex[y:y + 2, x:x + 2] *= body
                    tex[y, x] *= lit / body
                    tex[y + 2, x + 1] *= shade
                    tex[y + 1, x + 2] *= shade


def footway(spec: dict, level: float) -> list[np.ndarray]:
    """The footway's tarmac: tarmac.py's route on the user's Walking_Path_Asphalt
    (a footway: its own grain at level 2/3, the photo's 6 mm chip), a shade paler
    and warmer than the carriageway. (A trench patch in one variant was tried and
    dropped: at one square in four it read as a regular grid of stains.)"""
    a = tarmac.area("Walking_Path_Asphalt.jpeg", "clean")
    slow = np.stack([ndimage.gaussian_filter(a[..., c], tarmac.GRAIN_SIGMA) for c in range(3)], -1)
    grain = a - slow
    lum = grain.mean(-1, keepdims=True)
    cast = grain - lum
    std = lum.std() or 1.0
    vstd = 8.4
    amp = (vstd + (std - vstd) * level) / std
    base = spec["lum"] * np.array(spec["cast"])
    tex = base + lum * amp + cast * level
    h, w = tex.shape[:2]
    rng = np.random.default_rng(41)
    out = []
    for k in range(4):
        y, x = rng.integers(0, h - T + 1), rng.integers(0, w - T + 1)
        t = np.rot90(tex[y:y + T, x:x + T], k).copy()
        t = t[:, ::-1] if k % 2 else t
        if False:                                           # the trench patch: dropped (review 2026-10-29: read as a stain grid)
            x0, y0 = int(rng.integers(6, 20)), int(rng.integers(6, 20))
            pw, ph = int(rng.integers(26, 38)), int(rng.integers(10, 16))
            patch = t[y0:y0 + ph, x0:x0 + pw]
            mean = patch.reshape(-1, 3).mean(0)
            patch[:] = mean * 0.96 + (patch - mean) * 0.8
            t[y0, x0:x0 + pw] *= 1.06                       # the cut's lit north edge
            t[y0:y0 + ph, x0] *= 1.06
            t[y0 + ph - 1, x0:x0 + pw] *= 0.9
            t[y0:y0 + ph, x0 + pw - 1] *= 0.9
        out.append(t)
    return out


def build(sheet: str, level: float = flags.LEVEL) -> list[np.ndarray]:
    """The four full tiles of a surface (RGBA, projected)."""
    spec = SURFACES[sheet]
    if spec["layout"] == "tarmac":
        texs = footway(spec, level)
    else:
        faces = grain_faces(level)
        rng = np.random.default_rng(zlib.crc32(sheet.encode()))
        lay = LAYOUTS[spec["layout"]]
        fixed_layout = spec["layout"] in ("herringbone", "tactile")
        base = lay(rng) if fixed_layout else None
        texs = [unit_tile(spec, base if fixed_layout else lay(rng), rng, level, faces) for _ in range(4)]
    both = np.clip(np.concatenate(texs, 1), 0, 255).astype(np.uint8)
    if level < 1:
        n = min(int(round(flags.at("COLOURS", level))) * 2 if spec["layout"] != "tarmac" else tarmac.COLOURS, 256)
        both = np.asarray(Image.fromarray(both).quantize(n, method=Image.Quantize.MEDIANCUT).convert("RGB"))
    return [F.project(t) for t in np.split(both, 4, 1)]


# ---- previews ----------------------------------------------------------------------------------

def _tile(sheet: str, i: int) -> np.ndarray:
    return F.sheet_tile(sheet_file(sheet + ".png"), i)


def scene(cells: dict, nx: int, ny: int) -> Image.Image:
    """Squares drawn back to front as the game draws them: cells[(x, y)] = [RGBA tiles, bottom first]."""
    pad = 64
    w, h = (nx + ny) * 64 + 2, (nx + ny) * 32 + F.TOP + pad
    img = Image.new("RGBA", (w, h), (40, 40, 40, 255))
    for s in range(nx + ny):
        for wx in range(nx):
            wy = s - wx
            if not 0 <= wy < ny:
                continue
            px, py = (wx - wy) * 64 + (ny - 1) * 64, (wx + wy) * 32 + pad
            for t in cells.get((wx, wy), []):
                img.alpha_composite(Image.fromarray(t, "RGBA"), (px, py))
    return img.crop((0, F.TOP - 40 + pad, w, h))


def street(sheet: str, full: list[np.ndarray], set16: list) -> Image.Image:
    """A short stretch: carriageway (3 rows), a kerb, two rows of footway, a
    grass verge or front garden (2 rows). Footways and blocks run the whole
    stretch, with our flags at the west end meeting them (this set's west
    blend strip laid on the first flag square past them, as Blends.txt would)
    and grass blending onto the footway; tactile and setts sit as they do in
    a street: a crossing's tactile in a flag pavement, setts as a carriageway
    sample under the kerb too (an old town-centre lane)."""
    rng = np.random.default_rng(3)
    nx, ny = 12, 7
    road = [_tile("blends_street_uk_02", i) for i in (0, 5, 6, 7)]
    flagt = [_tile("blends_street_uk_01", i) for i in (0, 5, 6, 7)]
    grass = [_tile("blends_natural_uk_01", 16 + i) for i in (0, 5, 6, 7)]
    grass_s = _tile("blends_natural_uk_01", 16 + 11)        # medium grass, its south... strip (dir s)
    kerb_n = _tile("street_curbs_uk_01", 41)
    spec = SURFACES[sheet]
    pick = lambda ts: ts[rng.integers(len(ts))]
    cells = {}
    for x in range(nx):
        for y in range(ny):
            if y < 3:
                cells[(x, y)] = [pick(full if spec["layout"] == "setts" and 3 <= x < 9 else road)]
            elif y < 5:
                if spec["layout"] == "tactile":
                    mine = 5 <= x < 7                                # a dropped crossing two squares wide
                else:
                    mine = x >= 3
                cells[(x, y)] = [pick(full) if mine else pick(flagt)]
                if not mine and spec["layout"] != "tactile" and x == 2:
                    cells[(x, y)].append(set16[10])                  # strip on the east edge: the set to the east (dir e)
                if spec["layout"] == "tactile" and x in (4, 7):
                    cells[(x, y)].append(set16[10 if x == 4 else 9])
            else:
                cells[(x, y)] = [pick(grass)]
                if spec["layout"] == "herringbone" and 6 <= x < 9:  # a block-paved drive through the verge
                    cells[(x, y)] = [pick(full)]
            if y == 3:
                cells[(x, y)].append(kerb_n)
            if y == 4 and not (spec["layout"] == "herringbone" and 6 <= x < 9):
                cells[(x, y)].append(grass_s)
            if y == 5 and spec["layout"] == "herringbone" and x in (5, 9):
                cells[(x, y)].append(set16[10 if x == 5 else 9])
    return scene(cells, nx, ny)


def contact(set16: list) -> Image.Image:
    img = Image.new("RGBA", (128 * 8, 72 * 2), (255, 0, 255, 255))
    for i, t in enumerate(set16):
        if t is not None:
            r, c = divmod(i, 8)
            img.alpha_composite(Image.fromarray(t[186:258]), (c * 128, r * 72))
    return img.resize((128 * 8 * 2, 72 * 2 * 2), Image.NEAREST)


def main() -> None:
    level = float(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else flags.LEVEL
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(SURFACES)
    os.makedirs(PREVIEW, exist_ok=True)
    patches, zooms = [], []
    for sheet in only:
        full = build(sheet, level)
        set16 = F.floor_set(full)
        F.write_sheet(sheet_file(sheet + ".png"), set16)
        print(flags.stats(f"{sheet} ({SURFACES[sheet]['name']})", full[0]))
        street(sheet, full, set16).save(os.path.join(PREVIEW, f"pavements_{sheet}_street.png"))
        contact(set16).save(os.path.join(PREVIEW, f"pavements_{sheet}_sheet.png"))
        patches.append(F.patch(full, 5))
        zooms.append(F.patch(full, 2).resize((2 * 128 * 3, 2 * 64 * 3), Image.NEAREST))
    ref = [F.patch([_tile("blends_street_uk_01", i) for i in (0, 5, 6, 7)], 5),
           F.patch([_tile("blends_street_uk_02", i) for i in (0, 5, 6, 7)], 5)]
    for name, ims in (("pavements_all.png", ref + patches), ("pavements_all_zoom.png", zooms)):
        w, h = ims[0].size
        cols = 3 if name.endswith("zoom.png") else 3
        rows = -(-len(ims) // cols)
        out = Image.new("RGBA", (cols * (w + 16), rows * (h + 16)), (40, 40, 40, 255))
        for k, p in enumerate(ims):
            r, c = divmod(k, cols)
            out.alpha_composite(p, (c * (w + 16), r * (h + 16)))
        out.save(os.path.join(PREVIEW, name))
    print("wrote", len(only), "sheets at level", round(level, 3))


if __name__ == "__main__":
    main()
