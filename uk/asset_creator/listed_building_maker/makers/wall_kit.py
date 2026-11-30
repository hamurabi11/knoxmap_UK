"""House wall kits for the listed buildings: a whole palette style per material.

    python wall_kit.py [material ...]   (KnoxMap's Python; all materials by default)

Writes Tile_creator/build/sheets/<group>/walls_house_uk_01_<material>.png (+ .slots.json, each
slot's vanilla piece, and a preview in Tile_creator/build/preview/kit_<material>.png): everything a
palette style needs (Building_types/palettes/english.json `add`), at fixed
places in one sheet (LAYOUT):

    0-15    the wall set: west, north, corner, post, window W/N, door W/N,
            in two variants (A 0-3 and 8-11, B 4-7 and 12-15)   -> "wall"
    16-47   the 16 window-shaped pieces, W and N                 -> "shaped"
    48-61   gable caps at 45 degrees                             -> "caps"
    64-71   shallow gable caps                                   -> "caps_shallow"
    72-117  gable caps at 30 degrees                             -> "caps_30"

Every piece has the outline of the vanilla piece it stands in for (sizes and
anchoring measured from the vanilla sprite's alpha, as kerb_shapes.py does for
the kerbs; no vanilla pixel is copied): the outline is filled by projecting
our own material onto the wall faces (walls.py's camera: x = 63 + 64 (wx - wy),
y = 192 + 32 (wx + wy) - 64 z), west faces at walls.EAST_LIGHT. A 1 px reveal
darkens the edge of every opening; brick materials get rubbed or gauged brick
arches over openings and stone cills under windows; each slot's depth picture is the one
vanilla gives the piece it stands in for (pack.py, tileDepthTextureAssignments.txt).

Materials (MATERIALS): Flemish-bond red brick (the user's brick photo, as the
garden walls), painted brick, white and cream lime render (Poly Haven CC0),
black-and-white and oak-and-brick timber framing, flint with brick dressings
(Commons CC0), clay tile-hanging, black and white weatherboarding, and
chequer brick. Drawn procedurally where no photo is used.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
TC = os.path.normpath(os.path.join(HERE, "..", "..", "Tile_creator", "src"))
sys.path.insert(0, TC)
import flags  # noqa: E402
import floor_tiles as F  # noqa: E402
import house_walls as HW  # noqa: E402
import walls as W  # noqa: E402
from sheet_paths import sheet_file  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # asset_creator: acpaths
import acpaths  # noqa: E402
VANILLA = acpaths.TOOLS_TILES
PREVIEW = os.path.join(flags.BUILD, "preview")
STOREY = 192
T = 2 / 64                     # a house wall's thickness as vanilla draws it (house_walls.T)
REVEAL = 0.72

# (our slot, vanilla sheet, vanilla index): the outline each slot takes.
_SET = [4, 5, 6, 7, None, None, None, None, 12, 13, 14, 15]
LAYOUT = ([(k, "walls_exterior_house_01", v) for k, v in enumerate(_SET) if v is not None]
          + [(k + 4, "walls_exterior_house_01", v) for k, v in enumerate(_SET[:4])]
          + [(k + 12, "walls_exterior_house_01", v) for k, v in zip(range(4), _SET[8:])]
          + [(16 + k, "walls_exterior_house_05", 32 + k) for k in range(32)]
          # gable caps: all 18 of vanilla's (in game, 2026-10-19: with 14, the
          # caps regional_uk._recap asks for at 62-65 - PeakOnePt5E, PeakPt5E,
          # PeakTwoPt5E/S - were empty or shallow pieces: '???' and gables
          # with no apex), then the shallow and the 30-degree sets
          + [(48 + k, "walls_exterior_roofs_02", k) for k in range(18)]
          + [(66 + k, "walls_exterior_roofs_02", 48 + k) for k in range(8)]
          + [(74 + k, "walls_exterior_roofs_30_02", k) for k in range(46)])
SLOTS = 120                    # 15 rows of 8
FIRST = {"wall": 0, "shaped": 16, "caps": 48, "caps_shallow": 66, "caps_30": 74}

_sheet_cache: dict[str, np.ndarray] = {}


def vanilla_tile(sheet: str, idx: int) -> np.ndarray:
    if sheet not in _sheet_cache:
        _sheet_cache[sheet] = np.asarray(Image.open(os.path.join(VANILLA, sheet + ".png")).convert("RGBA"))
    a = _sheet_cache[sheet]
    cols = a.shape[1] // 128
    r, c = divmod(idx, cols)
    return a[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128]


# ---- the faces: where each pixel of a tile lies on the west or north wall ----
_ys, _xs = np.mgrid[0:256, 0:128] + 0.5


def _face_coords():
    """Per pixel, for the west face (wx = T) and the north face (wy = T): the
    texture column (0-63 along the wall) and row (0 at the top of a storey),
    whether the pixel is on the face's storey-high panel, and its depth."""
    out = {}
    for side in ("W", "N"):
        if side == "W":
            s = (63 + 64 * T - _xs) / 64
            z = (192 + 32 * (T + s) - _ys) / 64
            wx, wy = T, s
        else:
            s = (_xs - 63 + 64 * T) / 64
            z = (192 + 32 * (s + T) - _ys) / 64
            wx, wy = s, T
        # Wrapped, not clamped (to-do K09.25): a piece's outline runs a pixel
        # or two past its square, over the next piece along; clamped, those
        # pixels repeated column 0 where the next square has column 63, so
        # every join lost a column and doubled one - the seam on plain walls.
        u = np.floor(s * 64).astype(int) % 64
        v = (3 - z) * 64
        panel = (s >= 0) & (s < 1) & (z >= 0) & (z < 3)
        depth = W.DEPTH_V0 - W.DEPTH_ALONG * (wx + wy) - W.DEPTH_UP * np.clip(z, 0, None)
        out[side] = (u, v, panel, depth)
    return out


FACES = _face_coords()


def paint(mask: np.ndarray, tex: np.ndarray, trim: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fill a vanilla piece's outline from our material. `tex` is a storey
    (192 rows) by two faces (128 columns: 0-63 the west face, 64-127 the
    north); `trim` draws arches and cills round openings (see `_trim`)."""
    alpha = mask[..., 3] > 0
    out = np.zeros((256, 128, 4), np.uint8)
    depth = np.full((256, 128), np.nan)
    # Which face each pixel is on: a west wall's sprite runs x = 0-65, a north
    # wall's x = 60-127 (measured on vanilla's), so a piece within one of
    # those is that wall; a corner or post has both, split at the middle.
    xs = np.nonzero(alpha.any(0))[0]
    if len(xs) and xs.max() <= 67:
        split = 999
    elif len(xs) and xs.min() >= 58:
        split = -1
    else:
        split = 64
    # The outer corner's post (a few columns wide) stands where a face's texture begins: on a
    # panelled ashlar its columns were the panel's dark border moulding - a dark seam down every
    # SE corner (review, 2026-10-24). A post takes its columns from mid-face instead.
    post = len(xs) > 0 and xs.max() - xs.min() <= 8
    for side, cols in (("W", _xs < split), ("N", _xs >= split)):
        u, v, panel, dep = FACES[side]
        if post:
            u = (u + 24) % 64
        here = alpha & cols
        # Below the storey's foot (vanilla's outline runs a pixel or two
        # past it, over the storey below) the texture runs on into the
        # next storey's top rows; clamped, it repeated the bottom row - a
        # mortar joint - as a pale line at every floor (K09.25).
        vi = np.where(v >= STOREY, np.floor(v) - STOREY, np.clip(v, 0, STOREY - 1)).astype(int)
        if trim and trim.get("clamp_foot"):
            # a ground-floor-only piece (a plinth at its foot): below the foot
            # is the ground, not another storey - the foot row runs on
            vi = np.where(v >= STOREY, STOREY - 1, vi)
        col = tex[vi, u + (0 if side == "W" else 64)].astype(float)
        col *= W.EAST_LIGHT if side == "W" else 1.0
        top = v < 0                                    # the wall's thin top, above the storey's face
        col[top] *= W.TOP_LIGHT / (W.EAST_LIGHT if side == "W" else 1.0)
        # Openings: inside this face's panel (two pixels in from its edges:
        # vanilla's outline stops a pixel short of them, which is no opening),
        # not in the outline.
        hole = ndimage.binary_erosion(panel & cols, iterations=2) & ~alpha
        rim = here & ndimage.binary_dilation(hole, iterations=1) & ~top
        col[rim] *= REVEAL
        if trim:
            _trim(col, here, hole, v, trim, W.EAST_LIGHT if side == "W" else 1.0)
            if "dress" in trim:
                kind = "post" if post else ("corner" if split == 64 else "face")
                _dress(col, here & ~top, hole, u, v, kind, trim["dress"], W.EAST_LIGHT if side == "W" else 1.0)
        out[here, :3] = np.clip(col[here], 0, 255).astype(np.uint8)
        out[here, 3] = 255
        depth[here] = dep[here]
    return out, depth


def _trim(col, here, hole, v, trim, side_light) -> None:
    """Arches over openings and cills under windows, column by column (a wall
    face is upright on screen). trim = {"arch": (rgb, rows), "cill": (rgb, rows)}.
    Only real openings: an arch where there is wall over the opening, a cill
    where there is wall over and under it (a window, not a door; not the sky
    above a gable's slope)."""
    light = lambda x: side_light
    if "soldier" in trim:
        _soldier(col, here, hole, trim["soldier"], side_light)
    for x in np.nonzero(hole.any(0))[0]:
        ys = np.nonzero(hole[:, x])[0]
        runs = np.split(ys, np.nonzero(np.diff(ys) > 1)[0] + 1)
        for run in runs:
            top, bot = run[0], run[-1]
            above = top > 0 and here[top - 1, x]
            below = bot < 255 and here[bot + 1, x]
            if "arch" in trim and above:
                rgb, rows = trim["arch"]
                for k, y in enumerate(range(top - rows, top)):
                    if 0 <= y and here[y, x]:
                        shade = 0.88 if (x + k // 2) % 3 == 0 else 1.0     # the arch's radiating joints
                        col[y, x] = np.array(rgb) * shade * light(x)
            if "cill" in trim and above and below:
                rgb, rows = trim["cill"]
                for y in range(bot + 1, bot + 1 + rows):
                    if y < 256 and here[y, x]:
                        col[y, x] = np.array(rgb) * light(x) * (1.08 if y == bot + 1 else 0.9)


def _dress(col, here, hole, u, v, kind, spec, side_light) -> None:
    """Brick dressings on a flint (or stone) wall (2026-11-16, style review:
    Hampshire flint has red brick quoins at its corners and jambs): bricks in
    courses (COURSES' 4.8 px), alternately long and short, laid up beside each
    opening (where there is wall both sides of it: not a gable's sky), up the
    corner of a corner piece (the faces' meeting, u = 0) and the whole of a
    post (the outer corner). spec = (brick rgb, mortar rgb, (long, short) px).
    Each brick's tone from its course and place, so pieces agree."""
    rgb, mortar, (long_, short) = spec
    rgb, mortar = np.array(rgb, float), np.array(mortar, float)
    vv = np.where(np.isfinite(v), v, 0)
    course = np.floor(vv / 4.8).astype(int)
    seam = (vv / 4.8 - course) > 0.79                          # the bed joint, 1 px of 4.8
    width = np.where(course % 2 == 0, long_, short)

    def lay(mask, dist):
        tone = 0.9 + 0.2 * (((course * 7919 + (dist >= short) * 104729) % 97) / 97.0)
        c = rgb[None, :] * tone[mask][:, None]
        c[seam[mask]] = mortar
        end = (dist[mask] == width[mask] - 1)                  # the head joint at each brick's end
        c[end & ~seam[mask]] = mortar * 0.9
        col[mask] = c * side_light
    if kind == "post":
        lay(here, np.zeros_like(course))
        return
    if kind == "corner":
        m = here & (u < width)
        lay(m, u.astype(int))
    # jambs: per screen row, the bricks either side of each run of the opening
    dist = np.full(col.shape[:2], 999)
    for y in np.nonzero(hole.any(1))[0]:
        xs = np.nonzero(hole[y])[0]
        for run in np.split(xs, np.nonzero(np.diff(xs) > 1)[0] + 1):
            x0, x1 = run[0], run[-1]
            if x0 - 1 < 0 or x1 + 1 >= col.shape[1] or not (here[y, x0 - 1] and here[y, x1 + 1]):
                continue                                       # no wall one side: not a window or door
            for d in range(long_):
                for x in (x0 - 1 - d, x1 + 1 + d):
                    if 0 <= x < col.shape[1]:
                        dist[y, x] = min(dist[y, x], d)
    m = here & (dist < width) & ~hole
    lay(m, dist)


def _soldier(col, here, hole, spec, side_light, past=4) -> None:
    """A soldier course over each opening with wall over it (bricks on end:
    a joint every 3 px), `past` px beyond it each side (housing kits, review
    2026-10-19: a plain darker band vanished at 1x). The opening's head
    slants with the wall on screen: the course follows it column by column,
    carried on past the opening along the same slant."""
    rgb, rows = spec
    cols = np.nonzero(hole.any(0))[0]
    if not len(cols):
        return
    for run in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1):
        tops = np.array([np.nonzero(hole[:, x])[0][0] for x in run], float)
        slope, icept = np.polyfit(run, tops, 1) if len(run) > 1 else (0.0, tops[0])
        mid = run[len(run) // 2]
        if not here[max(0, int(round(slope * mid + icept)) - 2), mid]:
            continue                                   # no wall over it (a gable's sky)
        for k, x in enumerate(range(run[0] - past, run[-1] + past + 1)):
            if not 0 <= x < col.shape[1]:
                continue
            top = int(round(slope * x + icept))
            for y in range(max(0, top - rows), top):
                if here[y, x] and not hole[y, x]:
                    joint = 0.62 if k % 3 == 0 else (1.06 if y == top - rows else 1.0)
                    col[y, x] = np.array(rgb) * side_light * joint


# ---- the materials: a storey high, two faces wide (192 x 128 x 3) ----
COURSES = [5, 5, 5, 5, 4] * 8          # 40 courses of 4.8 px: a storey (75 mm courses at 64 px a metre)
FLEMISH = [(15, "S"), (7, "H"), (14, "S"), (7, "H"), (14, "S"), (7, "H")]   # 64 px: three pairs (with joints)
FACE = 64                              # a material is made a face (a metre) at a time, seamless across it:
                                       # wall pieces repeat every metre, so anything wider shows a seam


def bond_texture(brick_of, mortar, rng, kind="flemish", header_of=None) -> np.ndarray:
    """Bricks laid course by course; `brick_of(w, h)` gives one brick's face,
    `header_of` a header's (Flemish bond). 1 px joints. Seamless both ways."""
    tex = np.tile(np.array(mortar, float), (STOREY, FACE, 1))
    y = 0
    for c, h in enumerate(COURSES):
        if kind == "flemish":
            units, off = FLEMISH, (11 if c % 2 else 0)
        else:                                           # stretcher bond
            units, off = [(16, "S")] * 4, (8 if c % 2 else 0)
        x = -off
        for w, k in units * 2:
            if x >= FACE:
                break
            face = (header_of or brick_of)(w - 1, h - 1) if k == "H" else brick_of(w - 1, h - 1)
            for dx in range(w - 1):
                tex[y:y + h - 1, (x + dx) % FACE] = face[:, dx]
            x += w
        y += h
    return tex


def _photo_bricks(rng, level):
    faces, mortar = W.brick_library(rng)
    faces = W.styled(faces, level)
    def brick(w, h):
        f = faces[rng.integers(len(faces))]
        return np.resize(f, (h, w, 3)) if f.shape[1] < w else f[:h, :w]
    return brick, mortar


# Vitrified headers (user, 2026-10-18, a photo of Georgian Flemish bond): the
# header ends burnt to a blue-grey glaze in the kiln. Reference photos
# (2026-11-16, Odiham and Farnham Georgian fronts): the walls read orange-red,
# the glazed headers few; most headers are the stretchers' red, some burnt
# darker, a few still glazed grey.
HEADER_TONES = [("red", 0.66), ((112, 72, 60), 0.26), ((104, 104, 110), 0.05), ((128, 128, 130), 0.03)]
OLD_RED_GAIN = (1.09, 1.06, 0.84)      # the photo bricks towards Odiham's orange-red (2/3 of the way to the photos)
LIME = (186, 176, 158)                 # lime mortar (round 3 review: at full pale lime the wall read salmon)


def _thin_joints(tex, mortar):
    """The head joints (perpends) half mortar, half the brick beside them: a
    1 px joint at 2x is the finest drawable, and at full strength mortar was
    28% of the face (round 3 review); bed joints kept, so the courses read."""
    m = np.all(np.abs(tex - mortar) < 0.5, -1)
    perp = m & ~np.roll(m, 1, 1) & ~np.roll(m, -1, 1)
    tex[perp] = tex[perp] * 0.45 + np.roll(tex, 1, 1)[perp] * 0.55
    return tex


def _old_red(rng, level):
    brick, _mortar = _photo_bricks(rng, level)
    gain = np.array(OLD_RED_GAIN)
    return (lambda w, h: brick(w, h) * gain), np.array(LIME, float)


def red_brick(rng, level=flags.LEVEL):
    brick, mortar = _old_red(rng, level)
    shares = np.array([p for _t, p in HEADER_TONES])

    def header(w, h):
        k = rng.choice(len(HEADER_TONES), p=shares)
        if HEADER_TONES[k][0] == "red":
            return brick(w, h) * rng.uniform(0.86, 0.96)
        face = np.full((h, w, 3), np.array(HEADER_TONES[k][0], float) * rng.uniform(0.92, 1.08)) + rng.normal(0, 5, (h, w, 1))
        face[:, :1] = face[:, :1] * 0.6 + brick(1, h)[:, :1] * 0.4      # the red showing at the glaze's edge
        face[:1] *= 1.1                                                  # the glaze catching the light
        return face
    return _thin_joints(bond_texture(brick, mortar, rng, "flemish", header), mortar)


def chequer_brick(rng, level=flags.LEVEL):
    brick, mortar = _old_red(rng, level)
    # round 3 review: the headers darker and bluer, about half of them (about 15% of the face)
    def head(w, h):
        if rng.random() < 0.5:
            return brick(w, h) * rng.uniform(0.86, 0.96)
        return np.full((h, w, 3), np.array((84, 86, 98), float) * rng.uniform(0.92, 1.08)) + rng.normal(0, 4, (h, w, 1))
    return _thin_joints(bond_texture(brick, mortar, rng, "flemish", head), mortar)


def painted_brick(rng, paint=(226, 222, 208)):
    brick = lambda w, h: np.full((h, w, 3), paint, float) + rng.normal(0, 2.5, (h, w, 1)) + rng.normal(0, 3)
    # (No tarred plinth: every storey takes the same piece, so it would band each floor.)
    return bond_texture(brick, np.array(paint) * 0.86, rng, "flemish")


def _photo_face(name, rng, **over):
    """A face of a photo material (house_walls.py), wrapped to repeat every metre."""
    HW.MATERIALS["_face"] = dict(HW.MATERIALS[name], **over)
    tex = HW.material("_face", flags.LEVEL, rng)
    del HW.MATERIALS["_face"]
    return HW.seamless(tex[:, :FACE])


def _field(rng, sigma, shared_seed=None, aniso=1.0):
    """A smooth noise field over a storey by a metre, unit spread, seamless
    both ways. Faces meet at their edges, so what changes from face to face
    must agree there: a `shared_seed` field (the same on every face) plus one
    of the face's own, faded to nothing at its left and right edges
    (separately made fields side by side showed a seam at each join)."""
    # Each column's mean taken out: a column darker down the whole storey
    # repeats every metre along the wall as a faint upright stripe (review).
    def one(r):
        f = ndimage.gaussian_filter(r.normal(0, 1, (STOREY, FACE)), (sigma * aniso, sigma), mode="wrap")
        f -= f.mean(0, keepdims=True)
        return f / max(f.std(), 1e-6)
    own = one(rng)
    if shared_seed is None:
        return own
    u = np.arange(FACE) + 0.5
    fade = np.clip(np.minimum(u, FACE - u) / 12, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    f = one(np.random.default_rng(shared_seed)) * 0.4 + own * fade[None, :] * 0.9
    return f / max(f.std(), 1e-6)


def render(rng, rgb=(232, 228, 218)):
    """Lime render, limewashed (2026-11-16; was the white_stucco photo, which
    read as flat grey panels with seams at 1x): a warm wash, broad trowel and
    float blotches (about +-6 in value), a few fainter float sweeps, a fine
    sand speckle (no upright streaks: they repeat every metre as stripes). Every face
    the same mean tone (a face lighter or darker than its neighbour read as a
    sheet panel)."""
    base = np.array(rgb, float)
    blot = _field(rng, 7, 4101)                              # the trowel's blotches
    sweep = _field(rng, 3, 4102, aniso=0.45)                 # the float's sweeps, wider than tall
    v = 2.4 * blot + 1.0 * sweep                             # texture review: 5.5 / 2.2 read as dirty, marbled
    tex = base[None, None, :] + v[..., None] * np.array([1.0, 1.0, 1.06])  # the darker blotches a little greyer-warm
    tex += rng.normal(0, 4.5, (STOREY, FACE, 1))             # the sand in it
    grains = rng.random((STOREY, FACE))
    tex[grains < 0.035] -= 9
    tex[grains > 0.985] += 6
    return np.clip(tex, 0, 255)


FLINT_TONES = [((70, 72, 76), 0.30),       # black, glassy knapped faces (review: less contrast)
               ((98, 101, 106), 0.25),     # blue-grey
               ((124, 124, 122), 0.19),    # mid grey
               ((114, 105, 95), 0.12),     # brown-grey, iron-stained
               ((170, 166, 156), 0.14)]    # white cortex
FLINT_MORTAR = (165, 155, 135)
FLINT_BRICK = (154, 76, 56)


def flint(rng, band=(178, 192)):
    """Hampshire knapped flint (2026-11-16; was the Mickleham photo, too dark
    and even at 1x): cobbles laid roughly in courses in plenty of pale lime
    mortar, each its own tone - black and blue-grey knapped faces, grey,
    white cortex - lit along the top, a shadow under each, a glint on the
    glassy ones; averaging about (120, 120, 118). A lacing course of red
    brick at each storey's foot (rows `band`); the quoins and jamb dressings
    are drawn by the trim (`_dress`). Seamless both ways."""
    tex = np.array(FLINT_MORTAR, float) + rng.normal(0, 4, (STOREY, FACE, 1))
    tex += 3 * _field(rng, 2)[..., None]                     # the lime's own unevenness
    tones = np.array([t for t, _p in FLINT_TONES], float)
    share = np.array([p for _t, p in FLINT_TONES])
    ys, xs = np.mgrid[0:STOREY, 0:FACE]
    y = 0.0
    while y < STOREY:
        h = rng.uniform(5.0, 9.5)                              # a course of cobbles, loosely kept
        x = rng.uniform(0, 6)
        while x < FACE:
            w = 8.0 * rng.uniform(0.6, 1.4)                    # sizes +-40% (review)
            rx, ry = w / 2 - 0.3, rng.uniform(2.2, max(2.4, min(h, w) / 2 + 0.6))
            cx, cy = x + w / 2, y + h / 2 + rng.uniform(-2.0, 2.0)   # off the course line
            dx = (xs - cx + FACE / 2) % FACE - FACE / 2       # wrapped across the face
            dy = (ys - cy + STOREY / 2) % STOREY - STOREY / 2
            r = (dx / rx) ** 2 + (dy / ry) ** 2
            m = r < 1
            k = rng.choice(len(tones), p=share)
            tone = tones[k] * rng.uniform(0.9, 1.1)
            shade = 1.0 - 0.28 * (dy[m] / ry) - 0.10 * (dx[m] / rx)   # lit from the top left
            c = tone[None, :] * shade[:, None] + rng.normal(0, 4, (m.sum(), 1))
            if k <= 1 and rng.random() < 0.6:                  # a glint on a glassy knapped face
                g = (np.abs(dx[m] + rx * 0.3) < 1) & (np.abs(dy[m] + ry * 0.35) < 1)
                c[g] = c[g] * 0.5 + 110
            tex[m] = c
            under = (r >= 1) & (r < 2.3) & (dy > 0)            # its shadow on the mortar below
            tex[under] *= 0.80
            x += w + rng.uniform(0.3, 1.4)
        y += h
    if band:
        b0, b1 = band
        for c0 in range(b0, b1, 5):                            # brick courses, stretcher bond
            off = 0 if (c0 // 5) % 2 else 8
            for bx in range(-off, FACE, 16):
                t = np.array(FLINT_BRICK) * rng.uniform(0.88, 1.1)
                for d in range(15):
                    tex[c0:min(c0 + 4, b1), (bx + d) % FACE] = t + rng.normal(0, 4, (min(4, b1 - c0), 1))
            tex[min(c0 + 4, b1 - 1)] = np.array(FLINT_MORTAR) * 0.92
        tex[b0 - 1] = np.array(FLINT_MORTAR) * 0.9
    return np.clip(tex, 0, 255)


def _line(tex, p0, p1, width, rgb, rng):
    """A timber member from p0 to p1 (x, y), `width` px, with grain."""
    n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) * 2) + 1
    for k in range(n):
        x = p0[0] + (p1[0] - p0[0]) * k / (n - 1)
        y = p0[1] + (p1[1] - p0[1]) * k / (n - 1)
        for d in range(width):
            if abs(p1[0] - p0[0]) > abs(p1[1] - p0[1]):
                xx, yy = int(x) % FACE, int(y) + d - width // 2
            else:
                xx, yy = int(x + d - width // 2) % FACE, int(y)
            if 0 <= yy < STOREY:
                tex[yy, xx] = np.array(rgb) * (0.92 + 0.12 * ((d + k // 3) % 3 == 0))


def herringbone(rng, rgb=(190, 130, 104), mortar=(200, 188, 168), course=6, step=5) -> np.ndarray:
    """Brick nogging laid herringbone: courses `course` px high, each course's
    bricks tilted 45 degrees, the next course the other way (the zigzag a
    nogged panel shows), a diagonal joint every `step` px along a course.
    Old soft reds, each brick its own tone. Seamless both ways (64 and 192
    divide by step and course)."""
    tex = np.tile(np.array(mortar, float), (STOREY, FACE, 1)) + rng.normal(0, 3, (STOREY, FACE, 1))
    tones = np.array([(1.0, 1.0, 1.0), (0.9, 0.88, 0.9), (1.06, 1.02, 0.96), (0.8, 0.78, 0.8), (1.03, 0.94, 0.9)])
    share = [0.36, 0.22, 0.18, 0.1, 0.14]
    ys, xs = np.mgrid[0:STOREY, 0:FACE]
    c = ys // course
    sgn = np.where(c % 2 == 0, 1, -1)
    t = xs + sgn * (ys - c * course)                           # along the course, slanted
    idx = np.floor(t / step).astype(int)
    pick = rng.choice(len(tones), (STOREY // course + 1, FACE // step + 4), p=share)
    tone = tones[pick[c, idx % (FACE // step)]]
    face = np.array(rgb, float) * tone * rng.uniform(0.97, 1.03, (STOREY, FACE, 1))
    brick = ((t % step) != 0) & ((ys % course) != course - 1)
    tex[brick] = face[brick] + rng.normal(0, 3, (brick.sum(), 1))
    return tex


def _member(tex, mask, rgb, rng, along_x, lit_edge=None):
    """Paint a timber member (mask), silvered oak: each its own tone, grain
    and a few checks (splits) running along it."""
    n = mask.sum()
    if not n:
        return
    tone = np.array(rgb, float) * rng.uniform(0.9, 1.1)
    ys, xs = np.nonzero(mask)
    key = ys if along_x else xs                                 # grain runs along the member
    gr = rng.normal(0, 1, 256)
    g = ndimage.gaussian_filter1d(gr, 0.7)[(key * 3 + 7) % 256]
    c = tone[None, :] * (1 + 0.06 * g[:, None]) + rng.normal(0, 3, (n, 1))
    check = (rng.random(n) < 0.02)
    c[check] *= 0.7
    tex[ys, xs] = c


def timber_frame(rng, infill="render", oak=(55, 50, 45), wash=(236, 232, 222), brace=0.6):
    """A timber box frame, a metre of it. Reference photos (2026-11-16, Upton
    Grey, Crondall): charcoal or silvered timbers on white limewash, about
    15-20% of the wall timber. Texture review round 3 (each face a closed box,
    posts on both edges, three panel rows: graph paper at 1x): a post on the
    face's left edge only (none on some faces was tried: a facing has only two
    faces, so whole walls lost their posts); a wall plate, one mid rail and a sole plate, so the panels are about
    1 x 1.4 m; members 4 px (at 2x); a curved brace in some faces (none, left,
    right), a stud at mid-metre on a few. Infill limewash, or herringbone
    brick nogging. Each member a little proud: a lit edge, a shadow beside it."""
    if infill == "render":
        tex = render(rng, wash)
    else:
        tex = herringbone(rng)
    frame = np.zeros((STOREY, FACE), bool)
    ys, xs = np.mgrid[0:STOREY, 0:FACE]
    members = []
    post = xs < 4                                              # (a wall repeats one face: a face without a post left whole walls without)
    stud = (xs >= 30) & (xs < 34) & (rng.random() < 0.15)
    plate = ys < 4
    rail = (ys >= 94) & (ys < 98)
    sole = ys >= STOREY - 5
    members += [(post, False), (stud, False)]
    which = rng.choice(3, p=[1 - brace, brace / 2, brace / 2])   # none, left, right
    if which:
        band = (4, 94) if rng.random() < 0.5 else (98, STOREY - 5)
        x0, x1 = (4, 36) if which == 1 else (FACE - 1, FACE - 33)
        tt = np.linspace(0, 1, 160)
        px = x0 + (x1 - x0) * tt
        py = band[1] - (band[1] - band[0]) * np.sin(tt * np.pi / 2) ** 1.4
        m = np.zeros_like(frame)
        for xx, yy in zip(px, py):                                # a curved brace, 4 px
            m |= (xs - xx) ** 2 + (ys - yy) ** 2 < 4.2
        members.append((m & (ys >= band[0]) & (ys < band[1]), True))
    members += [(plate, True), (rail, True), (sole, True)]
    for m, ax in members:
        frame |= m
    shadow = (np.roll(frame, 1, 0) | np.roll(frame, 1, 1)) & ~frame
    tex[shadow] *= 0.82
    for m, ax in members:
        _member(tex, m, oak, rng, ax)
    lit = frame & ~np.roll(frame, 1, 0)
    tex[lit] *= 1.2
    lit = frame & ~np.roll(frame, 1, 1)
    tex[lit] *= 1.12
    return np.clip(tex, 0, 255)


TILE_W = [11, 11, 10, 11, 11, 10]                       # 64 px: six plain tiles a metre (0.165 m)


HUNG_W = [8] * 8                                        # 64 px: tiles 8 px wide at 2x (texture review: joints every 4 px at 1x)


def tile_hung_tinted(rng, rgb, club_rows=(), course=6, joint=0.8, drip=(0.36, 0.56), kick=True, sand=0.0,
                     lip=None, cill=(236, 232, 222), dark=0.06):
    """Clay (or concrete) plain tiles hung on battens. History: the listed
    maker's 6 px tiles read as brick (2026-11-15); 8 px courses with a drip
    shadow (housing kit); reference photos (2026-11-16): lighter and oranger
    than the brick below, a dense course rhythm. Texture review round 3 (it
    read as orange weatherboard): each tile drawn - 8 px wide, half-bond
    course to course, a 1 px dark joint, each its own tone (+-12%, `dark` of
    them a burnt brown), a lit top edge under the drip line of the course
    above, a lit lower lip. `club_rows`: a course of rounded club tiles, a
    little browner, their feet cut round into the shadow. `kick`: a bell-cast
    foot over a white-painted cill line (`cill`, None for none). `sand`: a
    sand-faced tile's speckle.
    Round 4 review (it read as orange stretcher-bond brick): the course's drip
    shadow is the dominant line (2 px, `drip`), the joints between tiles faint
    (`joint`, about 40% of the drip's darkening) and only in each tile's lower
    half (the upper part is under the course above), each tile shaded from
    light at its top to darker at its foot (cambered), tones +-7%, 6% burnt;
    tiles 10-11 px wide (165 mm), courses 6 px (94 mm, against brick's 75)."""
    tex = np.zeros((STOREY, FACE, 3))
    base = np.array(rgb, float)
    prof = np.linspace(1.12, 0.88, course)[:, None]             # light at the top, darker towards the drip
    streak = 1 + ndimage.gaussian_filter1d(rng.normal(0, 0.04, FACE), 1.5, mode="wrap")
    burnt = np.array([0.66, 0.56, 0.5])                           # a dark brown tile, as a share of the base
    for c, y in enumerate(range(0, STOREY, course)):
        n = min(course, STOREY - y)
        club = c in club_rows and n == course
        x = -5 if c % 2 else 0                                    # half-bond
        for w in TILE_W * 2:
            if x >= FACE:
                break
            if rng.random() < dark:
                tone = base * (1 - 0.6 * (1 - burnt)) * rng.uniform(0.95, 1.05)
            else:
                tone = base * rng.uniform(0.93, 1.07) + rng.normal(0, 2.0, 3)
            if club:
                tone = tone * np.array([0.93, 0.9, 0.9])          # the club tiles a little browner
            for dx in range(w):
                col = (x + dx) % FACE
                t = tone * prof[:n] * streak[col] + rng.normal(0, 2.0, (n, 1))
                if dx == w - 1:
                    t[n // 2:] *= joint                           # the joint, in the tile's lower half only
                if club:
                    edge = min(dx, w - 1 - dx)
                    cut = (3, 1)[edge] if edge < 2 else 0         # the rounded foot
                    if cut:
                        t[course - cut:] = base * 0.36
                tex[y:y + n, col] = t
            x += w
    if sand:
        grains = rng.random((STOREY, FACE))
        tex[grains < sand] *= 0.86
        tex[grains > 1 - sand / 2] *= 1.08
    for y in range(course, STOREY, course):                       # the drip line under each course
        tex[y] *= drip[0]
        if y + 1 < STOREY:
            tex[y + 1] *= drip[1]
    if kick:
        foot = STOREY - (5 if cill else 2)
        k = foot - course
        tex[k:foot - 1] *= 1.14                                   # the bell-cast: the last course tipped out, lit
        tex[foot - 1] *= 0.5                                      # its underside, in shade
        if cill:
            tex[foot:] = np.array(cill, float)                    # the white cill line it overhangs
            tex[foot] *= 0.7                                      # the flare's shadow on it
            tex[-1] *= 0.82
    return np.clip(tex, 0, 255)


def tile_hung(rng):
    """Old Wealden clay tile-hanging (the listed maker's): the same drawing,
    a mellow orange clay lighter than the brick below it (reference photos)."""
    return tile_hung_tinted(rng, (226, 148, 108))   # (round 3 review: 1/3 towards the Alton photo)


def weatherboard(rng, rgb=(46, 46, 48)):
    """Feather-edged boards lapped 12 px a board (16 a storey): a shadow under each lap, lighter to its foot."""
    tex = np.zeros((STOREY, FACE, 3))
    for k, y in enumerate(range(0, STOREY, 12)):
        tone = np.array(rgb) * rng.uniform(0.94, 1.06)
        for d in range(12):
            k = (0.46, 0.6, 0.8)[d] if d < 3 else (1.06 if d == 3 else 0.93 + 0.01 * d)   # the lap's shadow (photos)
            tex[y + d] = tone * k + rng.normal(0, 2, (FACE, 1))
    return tex


STONE = (196, 190, 172)
RUBBED = (188, 108, 74)                 # rubbed red flat arches (2026-11-16: brighter with the orange-red brick)


def flint_church(rng):
    """A medieval church's walling: flint with blocks of clunch (chalk stone)
    and a few lacing courses of brick (materials.flint; All Saints, Odiham,
    looked at in photos only). A storey by a metre, seamless across the metre."""
    import materials as MAT
    rows, cols = np.mgrid[0:STOREY, 0:FACE] + 0.5
    u, v = cols.ravel() / 64.0, rows.ravel() / 64.0
    shift = float(rng.integers(0, 50)) * 0.22          # each face its own stretch of wall
    rgb = MAT.flint(u, v + shift, np.array([1.0, 0, 0]), {"clunch": 0.09, "lacing": 0.9, "wrap": 1.0})
    return np.clip(rgb.reshape(STOREY, FACE, 3), 0, 255)


def _material_face(name, spec):
    """A storey by a metre of a materials.py material, seamless across the metre."""
    import materials as MAT
    rows, cols = np.mgrid[0:STOREY, 0:FACE] + 0.5
    fn, ms = MAT.material(dict(spec, name=name, wrap=1.0))
    rgb = fn(cols.ravel() / 64.0, rows.ravel() / 64.0, np.array([1.0, 0, 0]), ms)
    return np.clip(rgb.reshape(STOREY, FACE, 3), 0, 255)


ANSTON_TRIM = (206, 180, 146)                          # matches materials.ANSTON, a little paler (was 208,172,128)
MATERIALS = {
    # name: (texture maker, trim)
    "brick_flemish": (red_brick, {"arch": (RUBBED, 6), "cill": (STONE, 2)}),
    "brick_painted": (painted_brick, {"cill": ((60, 58, 56), 2)}),
    "brick_chequer": (chequer_brick, {"arch": (RUBBED, 6), "cill": (STONE, 2)}),
    # Lime render (2026-11-16): limewash white and an ochre-cream wash, warm, not the photo's cool grey.
    "render_white": (lambda rng: render(rng), {"cill": ((206, 202, 192), 2)}),
    "render_cream": (lambda rng: render(rng, (226, 218, 198)), {"cill": ((206, 202, 192), 2)}),
    # Box frame (reference photos, 2026-11-16): black or silvered timbers on white limewash, or on
    # herringbone nogging (the user, 2026-10-19: "timber on brick needs to be darker").
    "timber_white": (lambda rng: timber_frame(rng), None),
    "timber_brick": (lambda rng: timber_frame(rng, "brick", (48, 44, 40)), None),
    # Hampshire flint (2026-11-16): red brick arches, cills, jambs, quoins and a lacing course.
    "flint": (flint, {"arch": ((156, 80, 60), 6), "cill": ((150, 84, 64), 2),
                      "dress": (FLINT_BRICK, (170, 160, 146), (18, 9))}),   # long and short quoins
    "flint_church": (flint_church, {"arch": (STONE, 6), "cill": (STONE, 3)}),
    # Gothic Revival: Anston limestone, close blind Perpendicular panelling (the
    # Palace of Westminster's fronts), and plain coursed for courts and towers
    "ashlar_perp": (lambda rng: _material_face("perp_panel", {}), {"cill": (ANSTON_TRIM, 3)}),
    "ashlar_anston": (lambda rng: _material_face("anston", {}), {"arch": (ANSTON_TRIM, 4), "cill": (ANSTON_TRIM, 3)}),
    "tile_hung": (tile_hung, None),
    # SR2 (style review, 2026-11-16: "definitely needs more contrast"): tarred boards a dark grey,
    # not near black, so each lap's shadow reads at 1x, a touch warm (was the default 46, 46, 48)
    "weatherboard_black": (lambda rng: weatherboard(rng, (68, 66, 64)), None),
    "weatherboard_white": (lambda rng: weatherboard(rng, (222, 222, 216)), None),
}


def kit(name: str) -> tuple[list, list]:
    make, trim = MATERIALS[name]
    rng = np.random.default_rng(sum(map(ord, name)))
    # Variants A and B, each a west face and a north face made apart.
    textures = [np.concatenate([make(rng), make(rng)], 1) for _ in range(2)]
    tiles, depths = [None] * SLOTS, [None] * SLOTS
    for slot, sheet, idx in LAYOUT:
        tex = textures[1] if slot in (4, 5, 6, 7, 12, 13, 14, 15) else textures[0]
        tiles[slot], depths[slot] = paint(vanilla_tile(sheet, idx), tex, trim)
    return tiles, depths


def write(name: str) -> str:
    tiles, depths = kit(name)
    sheet = f"walls_house_uk_01_{name}"
    blank = np.zeros((256, 128, 4), np.uint8)
    F.write_sheet(sheet_file(sheet + ".png"), [t if t is not None else blank for t in tiles])
    # Each slot's vanilla piece, whose properties pack.py copies (wall, window, door, cap).
    slots = [None] * SLOTS
    for slot, vsheet, idx in LAYOUT:
        slots[slot] = f"{vsheet}_{idx}"
    with open(sheet_file(sheet + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    preview(name, tiles)
    return sheet


def preview(name: str, tiles) -> None:
    """The sheet on grass, at half size."""
    os.makedirs(PREVIEW, exist_ok=True)
    img = Image.new("RGBA", (8 * 128, 15 * 256), (70, 90, 70, 255))
    for k, t in enumerate(tiles):
        if t is not None:
            img.alpha_composite(Image.fromarray(t), ((k % 8) * 128, (k // 8) * 256))
    img.resize((img.width // 2, img.height // 2), Image.LANCZOS).save(os.path.join(PREVIEW, f"kit_{name}.png"))


def main() -> None:
    for name in sys.argv[1:] or MATERIALS:
        print("wrote", write(name))


if __name__ == "__main__":
    main()
