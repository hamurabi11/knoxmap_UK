"""English roof coverings: clay plain tile, Welsh slate and thatch, as roof sets.

    python roof_kit.py [covering ...]   (KnoxMap's Python; all by default)

Writes Tile_creator/build/sheets/<group>/roofs_uk_01_<covering>.png (45-degree and
shallow pieces: every slot of vanilla's roofs_02) and roofs_30_uk_01_<covering>.png
(30-degree pieces: every slot of roofs_30_02), each with its .slots.json
(the vanilla piece per slot: pack.py copies its properties and its depth picture), and previews. A style takes them through regional_uk's
`roof_sheet` / `roof_sheet_30` (the donor style's roof with these sheets'
names in place of its own: the slots are the same in every vanilla roof set).

Each piece is cut to the vanilla piece's outline, as wall_kit.py does. What
is measured from the vanilla sprite (geometry and light, no pixel copied):
its planes (a hip or valley piece has two: split by brightness, 2-means), each
plane's course direction (on screen a roof's courses run at a slope of +1/2,
along world x, or -1/2, along world y: whichever the sprite's own texture
varies least along), and each plane's light (its mean brightness against the
south slope's, SlopeS1). Then our covering is drawn along those courses: each
tile or slate its own tone, a shadow line under each course, joints broken
course to course; thatch as straw streaks running down the slope. A dark line
marks a hip or valley where two planes meet.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wall_kit as WK  # noqa: E402

F, W = WK.F, WK.W
SHEETS = {"roofs_uk_01_{c}": "roofs_02", "roofs_30_uk_01_{c}": "roofs_30_02"}

# covering: course spacing (px across the courses on screen), unit length
# along a course (px), base colour, tone spread, kind
COVERINGS = {
    # Hampshire clay plain tile, old and weathered (user, 2026-10-18: "too red/vibrant
    # and not worn enough"): a brown clay, each tile its own weathered tone, lichen.
    # Reference photos (2026-11-16): lighter and warmer than the flat chocolate it was, more lichen.
    # SR7 (style review, 2026-11-17: "roof bricks are clashing" with the tile hanging; pinker than
    # the photos): a warm orange-brown clay, the tile hanging's hue (about 20 degrees) a shade
    # darker and duller, its purplish tile tones browned; still weathered, not the fired red.
    # (review: browner and duller than the hanging, as the photos' roofs; some charcoal-brown tiles)
    "tile": dict(course=6, unit=10, rgb=(146, 100, 78), spread=0.09, kind="units", weather=True,
                 tones=((1.0, 1.0, 1.0), (0.80, 0.74, 0.70), (1.0, 0.94, 0.86), (0.88, 0.81, 0.75),
                        (1.02, 1.0, 0.96), (0.56, 0.52, 0.52)), sat=0.72),
    "slate": dict(course=8, unit=16, rgb=(97, 99, 108), spread=0.06, kind="units"),   # Welsh slate: mid grey in daylight (photos)
    # long straw / combed wheat reed (style review 2026-11-16: a uniform brown slab): a straw-gold top
    # coat, thick rounded eaves on the bottom row of pieces, a block-cut ridge on the flat ridge pieces
    # Shape (user, 2026-11-16: "hard to see their shape"): paint_thatch - each facing's light pushed
    # further apart than vanilla's (straw has no tile lines to show the facing), raised hip and ridge
    # rolls, thick dark eaves with an undercut; the straw drawn in world coordinates (no tile seams).
    # Slots per vanilla sheet: eaves = the bottom row's pieces (their foot on screen), eaves_top = the
    # far slopes' bottom row (their eave is their top edge on screen), ridge = the ridge's half pieces
    # (their top edge), cap = the flat ridge pieces (block-cut, scalloped).
    # reference photos (2026-11-16): weathered thatch is grey-brown; the straw a little gold still
    "thatch": dict(course=0, unit=0, rgb=(139, 122, 101), spread=0.10, kind="thatch", contrast=1.6,
                   slots={"roofs_02": dict(eaves=(0, 5), ridge=(70, 71), cap=(22, 23)),
                          "roofs_30_02": dict(eaves=(0, 13), eaves_top=(16, 29),
                                              far=tuple(range(16, 22)) + tuple(range(24, 30)))}),
    # Barry's cast-iron roof plates (Palace of Westminster, 1840s-50s), painted and weathered to a
    # mid lead-grey: wide plates in long courses, little tone between them (user, 2026-10-24: the
    # palace's roofs read light grey from above, our slate too dark and blue)
    # course and unit divide the 64 x 32 tile offset (57.24 px across, 71.55 along): the courses run on
    # unbroken from tile to tile over a wide flat roof (review, 2026-10-24)
    "iron_plate": dict(course=9.54, unit=23.85, rgb=(112, 116, 120), spread=0.035, kind="units"),
}
# Old roofs' moss and lichen (_moss; BACKLOG Buildings "Polish", 2026-11-17): the clay tile and the
# slate again, a share of their tiles greened at the foot, cushions, lichen. A pre-1919 style takes
# them on a share of its houses (palette `roof_moss`; knoxbuild regional_uk.roof_moss_style).
MOSS = dict(share=0.22, amount=0.85, rgb=(84, 100, 58), cushions=0.009, cushion_rgb=(74, 86, 48),
            lichen=0.006, lichen_rgb=(128, 132, 106), gold=0.0004, gold_rgb=(160, 140, 70))
COVERINGS["tile_moss"] = dict(COVERINGS["tile"], moss=MOSS)
COVERINGS["slate_moss"] = dict(COVERINGS["slate"], moss=dict(MOSS, share=0.16, amount=0.8, rgb=(86, 98, 62),
                                                                     lichen=0.005, lichen_rgb=(150, 150, 140)))
# A weathered covering's tile tones (burnt dark, brown, purplish, faded), as a share of its base
WEATHER_TONES = ((1.0, 1.0, 1.0), (0.80, 0.76, 0.76), (1.04, 0.96, 0.86), (0.86, 0.80, 0.86),
                 (1.06, 1.04, 1.0), (0.72, 0.70, 0.68))
# roofs_02 32-63: another roof group (RoofGroup 4) that no style uses: left empty.
SKIP_45 = set(range(32, 64))
DIRS = [np.array([2.0, 1.0]) / np.sqrt(5), np.array([-2.0, 1.0]) / np.sqrt(5)]
_ys, _xs = np.mgrid[0:256, 0:128] + 0.5


def planes(tile: np.ndarray):
    """The sprite's planes: a label per pixel (0, 1; -1 outside), each plane's
    course direction (index into DIRS) and light (0-1)."""
    alpha = tile[..., 3] > 0
    lab = np.full(alpha.shape, -1)
    if alpha.sum() < 8:
        return lab, [], []
    # Brightness averaged over a few tiles' width (the sprite's own tiles and
    # their highlights averaged out), inside the outline only.
    raw = tile[..., :3].astype(float).mean(-1)
    num = ndimage.gaussian_filter(np.where(alpha, raw, 0), 6)
    den = ndimage.gaussian_filter(alpha.astype(float), 6)
    lum = num / np.maximum(den, 1e-6)
    # Two planes meet on a straight line: a hip or valley of an equal-pitch
    # roof is a world diagonal, upright on screen; a ridge runs at +-1/2. The
    # best such line (most of the brightness explained), if it explains enough.
    vals = lum[alpha]
    total = ((vals - vals.mean()) ** 2).sum()
    best = (0.0, None)
    for coord in (_xs, _xs - 2 * _ys, _xs + 2 * _ys):
        c = coord[alpha]
        for cut in np.unique(np.round(c))[3:-3:1]:
            side = c >= cut
            n1 = side.sum()
            if n1 < 0.12 * len(c) or n1 > 0.88 * len(c):
                continue
            m0, m1 = vals[~side].mean(), vals[side].mean()
            gain = n1 * (len(c) - n1) / len(c) * (m1 - m0) ** 2
            if gain > best[0]:
                best = (gain, (coord, cut))
    if best[1] is None or best[0] < 0.6 * total or abs(np.diff([vals.min(), vals.max()]))[0] < 6:
        lab[alpha] = 0
    else:
        coord, cut = best[1]
        lab[alpha] = (coord[alpha] >= cut).astype(int)
    gy, gx = np.gradient(raw)
    dirs, light = [], []
    for k in range(lab.max() + 1):
        m = (lab == k) & ndimage.binary_erosion(alpha, iterations=2)
        if m.sum() < 4:
            m = lab == k
        e = [np.abs(gx[m] * d[0] + gy[m] * d[1]).mean() for d in DIRS]
        dirs.append(int(np.argmin(e)))
        light.append(raw[lab == k].mean())
    return lab, dirs, light


def covering_pixels(c: dict, d: np.ndarray, rng, seed: int) -> np.ndarray:
    """The covering over the whole tile, its courses along screen direction d."""
    n = np.array([-d[1], d[0]])
    along = _xs * d[0] + _ys * d[1]
    across = _xs * n[0] + _ys * n[1]
    base = np.array(c["rgb"], float)
    if c["kind"] == "thatch":
        # Straw down the slope: noise stretched along the fall (across the courses).
        r = np.random.default_rng(seed)
        fine = r.normal(0, 1, (64, 512))
        streak = ndimage.gaussian_filter(fine, (0.6, 8))
        i = (np.round(along).astype(int) % 64, np.round(across * 2).astype(int) % 512)
        tone = 1 + 0.16 * streak[i] / max(streak.std(), 1e-6) * c["spread"] * 6
        tone *= 1 + 0.05 * np.sin(across / 9)               # the courses of the coat, faintly
        # (no broad weathering patches: indexed by the tile's own screen place they repeated per tile, quilted)
        return base * tone[..., None]
    course = np.floor(across / c["course"]).astype(int)
    # Optional (housing_kit's concrete tiles, 2026-10-19; defaults as before):
    # stagger=False lays the joints in line course to course (interlocking
    # tiles); shadow= the course shadow's px and darkening; joint= the joint's
    # darkening; roll= px per roll of a profiled tile (Redland 49), its
    # light and shade across each unit; weather= a dict of its own tones.
    half = (course % 2) * c["unit"] / 2 if c.get("stagger", True) else 0
    unit = np.floor((along + half) / c["unit"]).astype(int)
    r = np.random.default_rng(seed)
    table = 1 + r.normal(0, c["spread"], (64, 64))
    tone = table[course % 64, unit % 64]
    out = base * tone[..., None]
    if c.get("roll"):
        ph = ((along + half) / c["roll"]) % 1
        crest = c.get("roll_skew")                            # a pantile: a narrow lit crest, a wide trough
        wave = (np.sin(2 * np.pi * ph) if crest is None else
                np.where(ph < crest, np.sin(np.pi * ph / crest), -np.sin(np.pi * (ph - crest) / (1 - crest))))
        out *= (1 + c.get("roll_depth", 0.14) * wave)[..., None]
    frac = across / c["course"] - np.floor(across / c["course"])
    px, dark = c.get("shadow", (1, 0.62))
    out[frac > 1 - px / c["course"]] *= dark                  # the shadow under each course
    if c.get("roll"):
        out[(frac > 1 - (px + 1) / c["course"]) & (frac <= 1 - px / c["course"])] *= 1.12   # the tile's lit nose
    jfrac = (along + half) / c["unit"]
    out[(jfrac - np.floor(jfrac)) < 1 / c["unit"]] *= c.get("joint", 0.8)     # the joints between tiles
    if isinstance(c.get("weather"), dict):
        w = c["weather"]
        tones = np.array(w["tones"])
        pick = r.choice(len(tones), (64, 64), p=w["p"])
        out = out * tones[pick[course % 64, unit % 64]]
        grey = out.mean(-1, keepdims=True)
        out = grey + (out - grey) * w["sat"]
        spots = r.random(out.shape[:2])
        lichen = spots < w["lichen"]
        if w.get("clump"):                                    # 2 px clumps, not single pale pixels
            lichen = ndimage.binary_dilation(lichen, np.array([[0, 1], [1, 1]], bool))
        out[(spots >= w["lichen"]) & (spots < w["lichen"] + w["moss"])] = (62, 62, 46)
        out[lichen] = w.get("lichen_rgb", (150, 146, 118))
    elif c.get("weather"):
        # Each tile one of a few weathered tones (burnt dark, brown, purplish,
        # faded); per tile, not in patches across the roof (a roof is many
        # sprites: a patch would end at each one's edge).
        tones = np.array(c.get("tones", WEATHER_TONES))
        pick = r.choice(len(tones), (64, 64), p=[0.34, 0.18, 0.18, 0.12, 0.10, 0.08])
        out = out * tones[pick[course % 64, unit % 64]]
        grey = out.mean(-1, keepdims=True)
        out = grey + (out - grey) * c.get("sat", 0.7)        # dulled: the clay's fired red long gone
        spots = r.random(out.shape[:2])
        lichen = ndimage.binary_dilation(spots < 0.007, np.array([[0, 1], [1, 1]], bool))   # 2 px clumps
        out[lichen] = (156, 152, 120)                        # lichen (photos: more of it)
        out[(spots >= 0.006) & (spots < 0.011)] = (62, 62, 46)   # moss, soot
    if c.get("moss"):
        out = _moss(out, c["moss"], course, unit, frac, np.random.default_rng(seed + 31))
    return out + r.normal(0, 2.5, out.shape)


def _moss(out, m: dict, course, unit, frac, r):
    """An old roof's moss and lichen (BACKLOG Buildings "Polish", 2026-11-17), the `<covering>_moss`
    sheets a palette style takes on a share of its houses (`roof_moss`): per tile, as the weathering
    (a patch across the roof would end at each sprite's edge) - a share of the tiles greened at
    their foot, under the course above, where moss holds the damp; small dark cushions along the
    course lines; pale and yellow-orange lichen spots. Subtle: the covering still reads first."""
    tile = (course % 64, unit % 64)
    mossy = r.random((64, 64))[tile] < m["share"]
    amount = r.uniform(0.3, 1.0, (64, 64))[tile] * m["amount"]
    foot = np.clip((frac - 0.3) / 0.55, 0, 1)                 # 0 at a tile's head, 1 at its foot
    k = (mossy * amount * foot)[..., None]
    out = out * (1 - k) + np.array(m["rgb"], float) * out.mean(-1, keepdims=True) / 100.0 * k
    spots = r.random(out.shape[:2])
    cushion = ndimage.binary_dilation((spots < m["cushions"]) & (frac > 0.55), np.array([[0, 1], [1, 1]], bool))
    out[cushion] = m["cushion_rgb"]
    pale = ndimage.binary_dilation(spots > 1 - m["lichen"], np.array([[0, 1], [1, 1]], bool))
    out[pale] = m["lichen_rgb"]
    gold = (spots > 0.5) & (spots < 0.5 + m["gold"])               # Xanthoria: single yellow-orange spots
    out[gold] = m["gold_rgb"]
    return out


def _thatch_eaves(out, m, band=16):
    """Thick, rounded thatch eaves along a bottom-row piece's foot: per column
    the plane's lowest pixel is its eave; above it the thatch's cut face (dark),
    its rounded-over underside, then a lit roll before the slope runs on."""
    prof = np.array([0.36, 0.42, 0.48, 0.56, 0.7, 0.86, 1.0, 1.12, 1.2, 1.24, 1.22, 1.17, 1.11, 1.06, 1.03, 1.01])[:band]
    for x in np.nonzero(m.any(0))[0]:
        ys = np.nonzero(m[:, x])[0]
        bot = ys.max()
        for d in range(band):
            y = bot - d
            if y >= 0 and m[y, x]:
                out[y, x, :3] = np.clip(out[y, x, :3] * prof[d], 0, 255)


def _thatch_ridge(out, m, rng):
    """A block-cut ridge on a flat ridge piece: the ridge's straw lighter and
    cut square, its edge a band of scallops (the pattern cut into a block
    ridge), a shadow under them."""
    inside = ndimage.distance_transform_edt(m)
    ys, xs = np.nonzero(m)
    scallop = 4 + 3 * np.abs(np.sin(np.pi * xs / 7.0))
    edge = inside[ys, xs] < scallop
    rim = (inside[ys, xs] >= scallop) & (inside[ys, xs] < scallop + 1.5)
    col = out[ys, xs, :3].astype(float)
    col[~edge] *= 1.2                                         # the ridge's own fresher, paler straw
    col[edge] *= 0.98
    col[rim] *= 0.62                                          # the scallops' cut shadow
    out[ys, xs, :3] = np.clip(col + rng.normal(0, 2, col.shape), 0, 255)


def paint(tile: np.ndarray, c: dict, rng, seed: int, top_light: float, slot: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    lab, dirs, light = planes(tile)
    out = np.zeros((256, 128, 4), np.uint8)
    depth = np.full((256, 128), np.nan)
    if not dirs:
        return out, depth
    cover = [covering_pixels(c, DIRS[d], rng, seed + k) for k, d in enumerate(dirs)]
    for k in range(len(dirs)):
        m = lab == k
        shade = np.clip(light[k] / top_light, 0.45, 1.15)
        out[m, :3] = np.clip(cover[k][m] * shade, 0, 255).astype(np.uint8)
        out[m, 3] = 255
    if len(dirs) > 1:                                         # the hip or valley line
        edge = (lab == 0) & ndimage.binary_dilation(lab == 1)
        out[edge, :3] = (out[edge, :3] * 0.7).astype(np.uint8)
    if slot is not None and len(dirs) == 1:
        if slot in c.get("eaves", ()):
            _thatch_eaves(out, lab == 0)
        if slot in c.get("ridge", ()):
            _thatch_ridge(out, lab == 0, np.random.default_rng(seed))
    return out, depth


_STRAW: dict = {}


def _straw(F, seed=11, n=128):
    """The straw over the world, as a texture periodic in world tile coordinates
    (p = x/128 + y/64, q = -x/128 + y/64 on a sprite: every sprite's origin is a
    whole number of tiles from its neighbours', so the texture runs on across
    every join, where one drawn in each sprite's own coordinates showed its
    edges as seams). Streaked along F, the fall line on screen."""
    key = (round(float(F[0]), 1), round(float(F[1]), 1), seed)
    if key not in _STRAW:
        r = np.random.default_rng(seed)
        dp, dq = F[0] / 128 + F[1] / 64, -F[0] / 128 + F[1] / 64
        L = np.hypot(dp, dq)
        step = np.array([dq, dp]) / L * n / 128              # about a screen pixel along the fall, in grid cells
        base = r.normal(0, 1, (n, n))
        acc = np.zeros_like(base)
        for t in range(-9, 10):
            acc += ndimage.shift(base, t * step, order=1, mode="grid-wrap")
        acc /= acc.std()
        clump = ndimage.gaussian_filter(r.normal(0, 1, (n, n)), 7, mode="wrap")
        clump /= clump.std()
        # coarse straw: streaks about 4 px apart (2 px at 1x; round 3 review: the fine ones read as felt)
        cb = ndimage.gaussian_filter(r.normal(0, 1, (n, n)), 1.6, mode="wrap")
        coarse = np.zeros_like(cb)
        for t in range(-14, 15):
            coarse += ndimage.shift(cb, t * step, order=1, mode="grid-wrap")
        coarse /= coarse.std()
        _STRAW[key] = (acc, clump, coarse)
    return _STRAW[key]


def _fall(mask, d):
    """A piece's fall line on screen: its outline's longest edge that is not
    along its courses (d) nor upright (a hip). Each slope piece is a
    parallelogram of course edges and fall edges."""
    from scipy.spatial import ConvexHull
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    pts = np.c_[xs, ys].astype(float)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:
        return None
    best, F = 0.0, None
    for a, b in zip(hull, np.roll(hull, -1, 0)):
        v = b - a
        ln = np.hypot(*v)
        if ln < 6:
            continue
        u = v / ln
        if abs(u[0] * d[0] + u[1] * d[1]) > 0.97 or abs(u[0]) < 0.15:
            continue
        if ln > best:
            best, F = ln, (u if u[1] >= 0 else -u)
    if F is None:
        return None
    # snapped to the fall lines vanilla's pitches make (45 and 30 degrees, near and far slopes),
    # so every piece of one facing shares one straw texture and it runs on across their joins
    cands = np.array([(-64, 96), (64, 96), (64, 32), (-64, 32), (-64, 64), (64, 64), (64, 0)], float)
    cos = np.abs(cands @ F) / np.hypot(cands[:, 0], cands[:, 1])
    return cands[int(np.argmax(cos))]


def _edge_band(out, m, prof, d, side):
    """Multiply the band of m along its course-direction edge (the eave or
    ridge line, not the slanted ends) by prof, prof[0] at the edge: side
    "bottom" the lower such edge on screen, "top" the upper."""
    ys, xs = np.nonzero(m)
    if not len(xs):
        return
    t = ys - xs * (d[1] / d[0])                               # constant along the course direction
    dist = (t.max() - t) if side == "bottom" else (t - t.min())
    k = np.floor(dist).astype(int)
    sel = k < len(prof)
    f = np.array(prof)[k[sel]]
    out[ys[sel], xs[sel], :3] = np.clip(out[ys[sel], xs[sel], :3] * f[:, None], 0, 255)


EAVES = [0.30, 0.34, 0.38, 0.44, 0.52, 0.62, 0.76, 0.92, 1.06, 1.16, 1.20, 1.17, 1.11, 1.06, 1.03, 1.01]
EAVES_TOP = [0.45, 0.55, 0.68, 0.82, 0.95, 1.08, 1.12, 1.06]       # a far slope's eave, seen from above
RIDGE = [0.62, 1.30, 1.34, 1.26, 1.12, 0.66, 0.78, 0.9]            # its top edge: lit roll, shadow under


def _block_ridge(out, m, d, depth=23):
    """A block-cut ridge along a ridge piece's top edge: about 0.4 m of paler
    straw, a lit roll on top, its lower edge cut in scallops with a shadow
    under them (reference photos, 2026-11-16)."""
    ys, xs = np.nonzero(m)
    if not len(xs):
        return
    t = ys - xs * (d[1] / d[0])
    dist = t - t.min()
    cut = depth - 5 + 5 * np.abs(np.sin(np.pi * xs / 9.0))     # the scalloped lower edge
    f = np.ones(len(xs))
    f[dist < cut] = 1.36                                      # round 3 review: paler, taller
    f[dist < 3] = np.array([0.7, 1.46, 1.4])[np.floor(dist[dist < 3]).astype(int)]
    f[(dist >= cut) & (dist < cut + 3)] = 0.5                # the scallops' shadow
    out[ys, xs, :3] = np.clip(out[ys, xs, :3] * f[:, None], 0, 255)


def paint_thatch(tile, c, top_light, vsheet, slot, seed):
    """Thatch on one vanilla piece (see COVERINGS["thatch"])."""
    lab, dirs, light = planes(tile)
    out = np.zeros((256, 128, 4), np.uint8)
    depth = np.full((256, 128), np.nan)
    if not dirs:
        return out, depth
    sl = c.get("slots", {}).get(vsheet, {})
    xs, ys = _xs - 0.5, _ys - 0.5
    p, q = xs / 128 + ys / 64, -xs / 128 + ys / 64
    base = np.array(c["rgb"], float)
    k_c = c.get("contrast", 1.0)
    for k, di in enumerate(dirs):
        m = lab == k
        F = np.array([64.0, 0.0]) if slot in sl.get("far", ()) else _fall(m, DIRS[di])
        if F is None:
            F = np.array([-64.0, 80.0]) if di == 0 else np.array([64.0, 80.0])
        streak, clump, coarse = _straw(F)
        n = streak.shape[0]
        iq, ip = (np.floor(q * n).astype(int) % n), (np.floor(p * n).astype(int) % n)
        tone = 1 + 0.06 * streak[iq, ip] + 0.08 * coarse[iq, ip] + 0.012 * clump[iq, ip]  # (broad clumps repeat every tile: kept faint)
        lit = light[k] / top_light
        # vanilla's light per facing, pushed apart (a far slope at 0.87 read as the lit one's
        # colour), flattening off so the shaded side keeps its gold; each facing's light rounded
        # (pieces of one facing differ by a percent: amplified, that showed the tile grid)
        x = max(0.0, 1 - round(lit * 20) / 20)
        shade = float(np.clip(1 - 1.55 * k_c / 1.6 * x + 0.9 * x * x, 0.5, 1.12))
        col = base[None, None, :] * tone[..., None] * shade
        out[m, :3] = np.clip(col[m], 0, 255).astype(np.uint8)
        out[m, 3] = 255
    if len(dirs) > 1:
        # the hip (or valley): a raised roll of straw along the join, lit on the brighter
        # plane's side, its shadow cast on the darker plane
        bright = int(np.argmax(light))
        a, b = lab == bright, lab == 1 - bright
        roll = a & ndimage.binary_dilation(b, iterations=3)
        roll2 = a & ndimage.binary_dilation(b, iterations=1)
        shad = b & ndimage.binary_dilation(a, iterations=3)
        out[roll, :3] = np.clip(out[roll, :3] * 1.22, 0, 255).astype(np.uint8)
        out[roll2, :3] = np.clip(out[roll2, :3] * 1.06, 0, 255).astype(np.uint8)
        out[shad, :3] = (out[shad, :3] * 0.62).astype(np.uint8)
    sl = c.get("slots", {}).get(vsheet, {})
    whole = lab >= 0
    d0 = DIRS[dirs[0]]
    if slot in sl.get("eaves", ()):
        _edge_band(out, whole, EAVES, d0, "bottom")
    if slot in sl.get("eaves_top", ()):
        _edge_band(out, whole, EAVES_TOP, d0, "top")
    if slot in sl.get("ridge", ()):
        _block_ridge(out, whole, d0)
    if slot in sl.get("cap", ()):
        _thatch_ridge(out, whole, np.random.default_rng(seed))
    return out, depth


def write(covering: str) -> list[str]:
    c = COVERINGS[covering]
    rng = np.random.default_rng(sum(map(ord, covering)))
    written = []
    for pattern, vsheet in SHEETS.items():
        name = pattern.format(c=covering)
        n = 128
        vt = [WK.vanilla_tile(vsheet, i) for i in range(n)]
        top = max(planes(vt[0])[2])                     # SlopeS1 / Slope30S1: a south slope at full light
        tiles, depths = [], []
        for i, t in enumerate(vt):
            if vsheet == "roofs_02" and i in SKIP_45:
                t = np.zeros_like(t)
            if c["kind"] == "thatch":
                tl, dp = paint_thatch(t, c, top, vsheet, i, 1000 * i + 7)
            else:
                tl, dp = paint(t, c, rng, 1000 * i + 7, top, i)
            tiles.append(tl)
            depths.append(dp)
        F.write_sheet(WK.sheet_file(name + ".png"), tiles)
        with open(WK.sheet_file(name + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump([f"{vsheet}_{i}" if t[..., 3].any() else None for i, t in enumerate(tiles)], f)
        img = Image.new("RGBA", (8 * 128, 16 * 256), (70, 90, 70, 255))
        for k, t in enumerate(tiles):
            img.alpha_composite(Image.fromarray(t), ((k % 8) * 128, (k // 8) * 256))
        img.resize((512, 2048), Image.LANCZOS).save(os.path.join(WK.PREVIEW, f"kit_{name}.png"))
        written.append(name)
    return written


def main() -> None:
    for covering in sys.argv[1:] or COVERINGS:
        print("wrote", write(covering))


if __name__ == "__main__":
    main()
