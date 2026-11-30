"""Eaves and verge overhangs for timber-frame and thatched houses (SR5, 2026-11-17).

    python overhangs.py [--out DIR] [--build]   (KnoxMap's Python)

The game's roofs sit on the wall line: a slope tile's eave is the bottom edge of its square, at
the top of the wall under it, and its verge is the gable's cap. In the reference photos
(asset_creator/reference/housing_periods/vernacular_pre1714: timber frame and thatch) the roof
runs on past the wall - a thatch's eave a hand's breadth or more, with a deep shadow on the wall
under it, a plain-tile roof's a little, its verge past the gable. Vanilla B42 has no such piece
(roofs_accents_* are flat-roof edge trims; its slopes all stop on the wall line), and a roof a
square wider than the house would stand a whole square (a metre, and its ridge a storey) past
the wall, open underneath. So the overhang is drawn as a slab of the roof's covering on the wall
side of the eave: sprites that continue the slope's plane a few pixels past the wall face.

One sheet, trims_overhang_uk_01, 96 slots a covering (COVERINGS: plain tile, plain tile with a
cast-iron gutter at its lip, thatch), at 96 c:
  +0..7    the eaves, 45-degree roofs: on the top storey, on the square beyond the eave's wall
           (as housing_kit/gutters.py's gutters: knoxbuild/tbx.py `_lay_overhangs`, on a roof
           layer so it is laid over the wall's window and downpipe):
             0 south eave run (a North wall's square)    4 the corner square: S and E runs meet (a hip)
             1 east eave run (a West wall's square)      5 the corner square: the S run past an east gable
             2 south run, carried on past a west gable   6 the corner square: the E run past a south gable
             3 east run, carried on past a north gable   7 an inner corner (N and W walls)
  +8..15   the same under a 30-degree roof
  +16..81  the verges: on the cap squares of the gables the camera sees (an east gable's caps on a
           West wall, a south gable's on a North wall), a roof layer over them, slot 16 + k for
           the cap whose bargeboard is roof_porch.VERGES slot k (tbx._BARGE_SLOT)
  +82..85  thatch only: its eave pieces with no thick eaves band (roof_kit.paint_thatch with no
           `eaves` slots: SlopeS1, SlopeE1, Slope30S1, Slope30E1), which Build lays in place of
           the covering's own under an overhang (the band is the overhang's lip now)

Every sprite is drawn from planes in metres on its square (walls.py's camera, as roof_porch.py:
x = 63 + 64 (wx - wy), y = 192 + 32 (wx + wy) - 64 z, a storey 3 m), with a depth test and every
pixel's depth into the DEPTH_ sheet. The covering is shaded in world terms (straw streaks across
the eave, tile courses along it, periodic over a square) so runs join without seams, its colour
the roof sheet's own (measured off roofs_uk_01_<c> / roofs_30_uk_01_<c>'s eave pieces).

Look: vanilla resolution, 2/3 of the way from vanilla's flat edge to the photos: the thatch a
thick cut eave with a lit roll and a dark undercut, its shadow deep on the wall under it; the
plain tile a thin dark tile edge and a soft shadow line.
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
import roof_kit as RK  # noqa: E402

sys.path.insert(0, HERE)
import roof_porch as RP  # noqa: E402  (VERGES: the caps' outlines)
import gutters as G  # noqa: E402  (the cast-iron gutter's profile)

W, F = WK.W, WK.F
SHEET = "trims_overhang_uk_01"
SHEETS = ("trims_overhang_uk_01", "trims_overhang_uk_02", "trims_overhang_uk_03")   # a covering each (COVERINGS)
ORDER = os.path.join(HERE, "sheets.order.json")
PREVIEW = os.path.join(HERE, "preview")
YS, XS = np.mgrid[0:F.TILE_H, 0:F.TILE_W] + 0.5
FACE = 2 / 64                        # a house wall's outer face
ZT = 3.0                             # the eave line over the top storey's floor
BLOCK = 192
EAVES45, EAVES30, VERGE0, CLEAN0, FAR0 = 0, 8, 16, 82, 88
# The far gables' verges (a west gable of a roof ridged west-east, a north one of a ridge north-south):
# the slope the camera sees carried past the gable as a strip of its covering, on the gable's caps
# (the verge's edge faces away). One kind per cap row: the row's plane z = m (i - s) (s down the
# row, 0-1), with a tail over the next row up the slope (that row's plane, "t"; a wide gable's flat
# top, "f"; nothing past a ridge, "n") - a strip past the gable leaves the square's sprite at the
# row's foot, so the next row down draws that part as its tail; the ridge rows' near half, the flat
# top's rows, and the eave's corner (the square past the eave, carrying on the first row's plane
# over the eave slab's end). Each kind for a West wall's gable (W), then a North wall's (N), at
# FAR0 + 2 k (+1: the same piece's part a level up, where it rises past the roof floor's sprite).
FAR_KINDS = ([("rise", i, "t", 45) for i in (1, 2)] + [("rise", i, "n", 45) for i in (1, 2, 3)]
             + [("rise", 3, "f", 45)] + [("peak", i, "", 45) for i in (1, 2, 3)]
             + [("gap", 3, "f", 45), ("gap", 3, "n", 45), ("corner", 0, "", 45)]
             + [("rise", i, "t", 30) for i in range(1, 7)] + [("peak", i, "", 30) for i in range(1, 7)]
             + [("corner", 0, "", 30)])
FAR_TAIL = 0.36                      # the tail's reach up the slope (past a strip's clipped foot)
COVERINGS = ["tile", "tile_gutter", "thatch"]
# A slab starts this far back on the square before its own (the same plane, so seamless): that
# square's wall, drawn after it, showed its top corner over the slab's first pixels otherwise.
LAP = 0.06

# Each covering: eave projection past the wall face (m, level), the lip's depth under the
# slope's plane (m), the verge's projection past the gable and its depth, the shadow on the wall
# seen under the lip at full strength (shf, m) then fading out (sh) and its strength (alpha), and
# the colours (S- and E-facing slope:
# the roof sheet's eave pieces' mean, measured 2026-11-17; the lip's own).
DIMS = {
    "tile": dict(oh=0.24, t=0.08, ohv=0.16, tv=0.09, shf=0.08, sh=0.14, sha=140,
                 s45=(110.4, 82.8, 72.1), e45=(74.2, 55.7, 48.6), s30=(112.1, 83.8, 72.9), e30=(81.1, 61.0, 53.2)),
    "thatch": dict(oh=0.32, t=0.38, ohv=0.26, tv=0.30, shf=0.14, sh=0.24, sha=170,
                   s45=(134.6, 118.1, 97.7), e45=(76.1, 66.8, 55.2), s30=(137.2, 120.3, 99.5), e30=(91.6, 80.3, 66.4)),
}
DIMS["tile_gutter"] = DIMS["tile"]
TILE_EDGE = (50, 36, 32)             # a plain tile's lower edge in shadow
CLEAN = [("roofs_02", 0), ("roofs_02", 5), ("roofs_30_02", 0), ("roofs_30_02", 13)]


def _noise(n, seed, smooth=1):
    """A periodic 1-D noise, n samples a period, zero mean, unit spread."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)
    for _ in range(smooth):
        v = (np.roll(v, 1) + 2 * v + np.roll(v, -1)) / 4
    return (v - v.mean()) / (v.std() or 1)


STRAW = _noise(160, 3, 1)            # straw-to-straw tone across the eave (160 a metre)


def _noise2(n, seed, smooth=2):
    """A periodic 2-D noise, n x n a square metre, zero mean, unit spread."""
    v = np.random.default_rng(seed).normal(size=(n, n))
    for _ in range(smooth):
        v = (np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1) + 4 * v) / 8
    return (v - v.mean()) / (v.std() or 1)


BLOTCH = _noise2(48, 7, 3)           # the thatch's weathered patches (roof_kit's look: blotchy, no rows)
FINE = _noise2(96, 8, 1)
CLUMP = _noise(16, 5, 2)             # bundles
TILE_TONE = np.random.default_rng(9).normal(size=(64, 64))


# ---- the rasterizer ----------------------------------------------------------------------------

class Scene:
    """Faces in world terms on one square (wx, wy, z: metres, the square's north-west corner at
    0, its floor at 0), shaded by functions of the world point, drawn with a depth test (nearer:
    smaller depth, walls.py's encoding); `keep` limits a face to the points it is true at; soft
    faces (shadows on the wall) are drawn translucent where the sprite has nothing else."""

    def __init__(self):
        self.ops = []

    def face(self, o, a, b, shade, kind="solid", tri=False, keep=None):
        self.ops.append((np.array(o, float), np.array(a, float), np.array(b, float), shade, kind, tri, keep))

    def render(self, dz: float = 0.0):
        """The sprite with everything moved down by dz (a piece drawn a level up)."""
        out = np.zeros((F.TILE_H, F.TILE_W, 4), float)
        depth = np.full((F.TILE_H, F.TILE_W), np.inf)
        for o, a, b, shade, kind, tri, keep in sorted(self.ops, key=lambda op: op[4] == "soft"):
            o = o - (0, 0, dz)
            so, sa, sb = RP.proj(o), RP.proj(o + a) - RP.proj(o), RP.proj(o + b) - RP.proj(o)
            det = sa[0] * sb[1] - sa[1] * sb[0]
            if abs(det) < 1e-9:
                continue
            m = np.linalg.inv(np.stack([sa, sb], 1))
            s, t = np.einsum("ij,jyx->iyx", m, np.stack([XS - so[0], YS - so[1]]))
            inside = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
            if tri:
                inside &= s + t <= 1
            if not inside.any():
                continue
            p = o[:, None, None] + s * a[:, None, None] + t * b[:, None, None]
            if keep is not None:
                inside &= keep(p + np.array([0, 0, dz])[:, None, None])
            rgba = shade(p + np.array([0, 0, dz])[:, None, None], s, t)
            d = W.DEPTH_V0 - W.DEPTH_ALONG * (p[0] + p[1]) - W.DEPTH_UP * p[2]
            al = rgba[..., 3]
            if kind == "solid":
                m_ = inside & (al > 127) & (d < depth - 1e-6)
                out[m_, :3] = rgba[m_, :3]
                out[m_, 3] = 255
                depth[m_] = d[m_]
            else:                         # a shadow on the wall: where this sprite draws nothing else
                alone = inside & (al > 0) & (out[..., 3] == 0)
                out[alone, :3] = 0
                out[alone, 3] = al[alone]
                depth[alone] = d[alone]
        tile = np.clip(out, 0, 255).astype(np.uint8)
        return tile, np.where(np.isfinite(depth), depth, np.nan)


# ---- shading -----------------------------------------------------------------------------------

def _rgba(rgb, a=255.0):
    rgb = np.asarray(rgb, float)
    return np.concatenate([rgb, np.full(rgb.shape[:-1] + (1,), a)], -1)


# The covering's own picture: the roof sheet's eave piece of each facing and pitch (roof_kit.py's
# sheets: Tile_creator's build/sheets, else the map tools' Tiles/2x), sampled a little up its
# slope for the overhang's top - the same tiles or straw, light and colour as the roof it carries on.
ROOF_SHEETS = {"tile": "uk_01_tile", "tile_gutter": "uk_01_tile", "thatch": "uk_01_thatch"}
ROOF_SLOT = {("S", 45): 0, ("E", 45): 5, ("S", 30): 0, ("E", 30): 13, ("flat", 45): 22}   # (22: the flat top)
_ROOF_CACHE: dict = {}


def roof_sprite(cov, facing, pitch):
    """The roof sheet's SlopeS1 / SlopeE1 (Slope30S1 / Slope30E1) sprite, or None."""
    name = f"roofs_{'30_' if pitch == 30 else ''}{ROOF_SHEETS[cov]}"
    if name not in _ROOF_CACHE:
        from sheet_paths import sheet_file
        path = sheet_file(name + ".png")
        if not os.path.exists(path):
            path = os.path.join(WK.acpaths.TOOLS_TILES, name + ".png")
        _ROOF_CACHE[name] = np.asarray(Image.open(path).convert("RGBA")) if os.path.exists(path) else None
    sheet = _ROOF_CACHE[name]
    if sheet is None:
        return None
    i = ROOF_SLOT[(facing, pitch)]
    return sheet[(i // 8) * 256:(i // 8 + 1) * 256, (i % 8) * 128:(i % 8 + 1) * 128].astype(float)


def sample_roof(src, wx, wy, z):
    """(rgb, ok) of the sprite `src` at points on its own square (its floor's level)."""
    q = np.stack([wx, wy, z])
    x = np.clip((63 + 64 * (q[0] - q[1])).astype(int), 0, F.TILE_W - 1)
    y = np.clip((192 + 32 * (q[0] + q[1]) - 64 * q[2]).astype(int), 0, F.TILE_H - 1)
    px = src[y, x]
    return px[..., :3], px[..., 3] > 200


def _from_roof(src, m, along, out):
    """A slope piece's covering for points `along` its eave and `out` from it (0-1): sampled from
    the piece's middle rows, its edges' outline left out."""
    a = 0.06 + 0.88 * (along % 1.0)
    o = 0.28 + np.clip(out, 0, 1) * 0.6
    return a, o, m * (1 - o)


def top_shader(cov, base, along_axis, fall_axis, pitch=45):
    """The slope's plane carried out over the eave: `along_axis` 0 (x) / 1 (y) runs along the eave,
    `fall_axis` the way it falls (+1: away from the wall to positive)."""
    base = np.array(base, float)
    src = roof_sprite(cov, "S" if along_axis == 0 else "E", pitch)
    m = 1.0 if pitch == 45 else 0.5

    def shade(p, s, t):
        u = p[along_axis] % 1.0
        v = np.abs(p[fall_axis])
        if src is not None:
            a, o, z = _from_roof(src, m, p[along_axis], v)
            rgb, ok = sample_roof(src, a, o, z) if along_axis == 0 else sample_roof(src, o, a, z)
            if ok.all():
                return _rgba(rgb)
        if cov == "thatch":
            iu, iv = (u * 48).astype(int) % 48, (v * 48).astype(int) % 48
            ju, jv = (u * 96).astype(int) % 96, (v * 96 * 0.5).astype(int) % 96
            tone = (1 + 0.07 * BLOTCH[iv, iu] + 0.05 * FINE[jv, ju]
                    + 0.03 * STRAW[(u * len(STRAW)).astype(int) % len(STRAW)])
        else:
            # plain tile courses along the eave, about 0.11 m a course down the slope, joints
            # every 0.165 m along, broken course to course; each tile its own tone
            course = np.floor(v / 0.11 + 0.3).astype(int)
            pos = (u / 0.165 + 0.5 * (course % 2))
            tid = np.floor(pos).astype(int)
            tone = 1 + 0.10 * TILE_TONE[course % 64, tid % 64]
            frac_c = (v / 0.11 + 0.3) % 1.0
            tone = np.where(frac_c < 0.16, tone * 0.66, tone)     # the shadow under the course above
            tone = np.where((pos % 1.0) < 0.05, tone * 0.8, tone)  # the joint
        return _rgba(base[None, None, :] * tone[..., None])
    return shade


def lip_shader(cov, base, along_axis, light=1.0):
    """The eave's cut face (thatch: the straw's butt ends, a lit roll at the top, a dark
    undercut and a ragged foot; tile: the bottom course's edge in shadow)."""
    base = np.array(base, float)

    def shade(p, s, t):
        u = p[along_axis] % 1.0
        if cov == "thatch":
            n = STRAW[(u * len(STRAW) * 1.7).astype(int) % len(STRAW)]
            tone = 0.78 - 0.30 * t + 0.06 * n                     # the brow darkening down its face
            tone = np.where(t < 0.12, 1.02 + 0.04 * n, tone)       # the roll's lit top
            tone = np.where(t > 0.72, 0.40 - 0.10 * (t - 0.72) / 0.28, tone)   # the rounded undercut
            rgb = base[None, None, :] * tone[..., None] * light
            ragged = t < 0.93 + 0.07 * (n > 0.6)                  # a ragged foot: straws hang lower
            return np.concatenate([rgb, np.where(ragged, 255.0, 0.0)[..., None]], -1)
        rgb = np.broadcast_to(np.array(TILE_EDGE, float) * light, s.shape + (3,))
        rgb = np.where((t < 0.25)[..., None], rgb * 1.35, rgb)     # the tile's lit nib
        return _rgba(rgb)
    return shade


def shadow_shader(alpha_top, z_seen, reach):
    """The overhang's shadow on the wall: full down to `z_seen` (where the lip stops hiding the
    wall, seen from the camera), fading out over `reach` under it."""
    def shade(p, s, t):
        a = alpha_top * np.clip((p[2] - (z_seen - reach)) / reach, 0, 1) ** 1.3
        return np.concatenate([np.zeros(s.shape + (3,)), a[..., None]], -1)
    return shade


def flat_shader(rgb):
    def shade(p, s, t):
        return _rgba(np.broadcast_to(np.array(rgb, float), s.shape + (3,)))
    return shade


# ---- the eaves ---------------------------------------------------------------------------------

def _slab(sc, cov, d, side, a0, a1, m, colour, lip=True, end=None, keep=None, shadow=True):
    """The eave slab along a North wall (side "S": out is +y, along x) or a West wall ("E": out
    +x, along y) from a0 to a1: its top on the slope's plane carried out to the lip, the lip's
    face, its shadow on the wall (this square's: `shadow` False on a square past the wall's end);
    `end` the along value of an end face the camera sees (a verge's edge: the verge's depth)."""
    oh, t = FACE + d["oh"], d["t"]
    if side == "S":
        W_ = lambda o, a, z: (a, o, z)  # noqa: E731
        along_axis, fall_axis = 0, 1
    else:
        W_ = lambda o, a, z: (o, a, z)  # noqa: E731
        along_axis, fall_axis = 1, 0
    top = top_shader(cov, colour, along_axis, fall_axis, 45 if m == 1.0 else 30)
    sc.face(W_(0, a0, ZT), W_(0, a1 - a0, 0), W_(oh, 0, -m * oh), top, keep=keep)
    if lip:
        light = 1.0 if side == "S" else 0.80
        lcol = colour if cov != "thatch" else DIMS[cov]["s45"]
        sc.face(W_(oh, a0, ZT - m * oh), W_(0, a1 - a0, 0), W_(0, 0, -t), lip_shader(cov, lcol, along_axis, light),
                keep=keep)
    if end is not None:
        light = 0.80 if side == "S" else 1.0              # the end of a S run faces east
        lcol = colour if cov != "thatch" else DIMS[cov]["s45"]
        tv = d["tv"]
        sc.face(W_(0, end, ZT), W_(oh, 0, -m * oh), W_(0, 0, -tv), lip_shader(cov, lcol, fall_axis, light))
    if shadow:
        # (the lip hides the wall to `oh` under its foot, seen from the camera: the shadow reaches past it)
        # (from the lip's foot down: higher up, a sliver of it showed past the next square's slab)
        z_seen = ZT - (m * oh + t + oh) - d["shf"]
        z0 = ZT - m * oh - t
        w0, w1 = max(a0, 0.0), min(a1, 1.0)      # on this square's wall only (none past a gable)
        sc.face(W_(FACE + 0.002, w0, z0), W_(0, w1 - w0, 0), W_(0, 0, -(z0 - z_seen + d["sh"])),
                shadow_shader(d["sha"], z_seen, d["sh"]), kind="soft", keep=keep)


def _gutter(sc, cov, d, side, a0, a1, m, stop0=False, stop1=False):
    """A cast-iron ogee gutter hung under the lip (tile_gutter)."""
    if cov != "tile_gutter":
        return
    # near-black cast iron (review: gutters.py's iron, lit from above, read as zinc here): darkened,
    # its bead a thin highlight
    prof = [(o0, o1, z0, z1, tuple(c * (0.75 if k == 2 else 0.55) for c in rgb))
            for k, (o0, o1, z0, z1, rgb) in enumerate(G.ogee(G.MATERIALS["iron"]))]
    g0 = FACE + d["oh"] - 0.03
    top = ZT - m * (FACE + d["oh"]) - d["t"] + 0.01

    def box(o0, o1, b0, b1, z0, z1, rgb):
        if side == "S":
            _box(sc, b0, b1, o0, o1, z0, z1, rgb)
        else:
            _box(sc, o0, o1, b0, b1, z0, z1, rgb)
    for o0, o1, z0, z1, rgb in prof:
        box(g0 + o0, g0 + o1, a0, a1, top + z0, top + z1, rgb)
    w = max(p[1] for p in prof)
    h = -min(p[2] for p in prof)
    for at, on in ((a0, stop0), (a1 - 0.008, stop1)):
        if on:
            box(g0, g0 + w, at, at + 0.008, top - h + 0.006, top, prof[3][4])


def _box(sc, x0, x1, y0, y1, z0, z1, rgb):
    """The faces of a box the camera sees: south (+y), east (+x), top."""
    rgb = np.array(rgb, float)
    sc.face((x0, y1, z1), (x1 - x0, 0, 0), (0, 0, -(z1 - z0)), flat_shader(rgb))
    sc.face((x1, y0, z1), (0, y1 - y0, 0), (0, 0, -(z1 - z0)), flat_shader(rgb * W.EAST_LIGHT))
    sc.face((x0, y0, z1), (x1 - x0, 0, 0), (0, y1 - y0, 0), flat_shader(np.minimum(rgb * W.TOP_LIGHT, 255)))


def eaves_piece(cov: str, k: int, pitch: int) -> Scene:
    d = DIMS[cov]
    m = 1.0 if pitch == 45 else 0.5
    cs, ce = d[f"s{pitch}"], d[f"e{pitch}"]
    oh, ohv = FACE + d["oh"], FACE + d["ohv"]
    sc = Scene()
    if k == 0:
        _slab(sc, cov, d, "S", -LAP, 1.0, m, cs)
        _gutter(sc, cov, d, "S", 0.0, 1.0, m)
    elif k == 1:
        _slab(sc, cov, d, "E", -LAP, 1.0, m, ce)
        _gutter(sc, cov, d, "E", 0.0, 1.0, m)
    elif k == 2:                      # the run's west end, past a west gable by the verge's projection
        _slab(sc, cov, d, "S", -ohv, 1.0, m, cs)
        _gutter(sc, cov, d, "S", -ohv + 0.02, 1.0, m, stop0=True)
    elif k == 3:
        _slab(sc, cov, d, "E", -ohv, 1.0, m, ce)
        _gutter(sc, cov, d, "E", -ohv + 0.02, 1.0, m, stop0=True)
    elif k == 4:                      # a hip's corner: each run's slab to the mitre
        _slab(sc, cov, d, "S", -LAP, oh, m, cs, keep=lambda p: p[1] >= p[0] - 1e-6, shadow=False)
        _slab(sc, cov, d, "E", -LAP, oh, m, ce, keep=lambda p: p[0] >= p[1] - 1e-6, shadow=False)
        _gutter(sc, cov, d, "S", 0.0, oh + 0.06, m)
        _gutter(sc, cov, d, "E", 0.0, oh + 0.06, m)
    elif k == 5:                      # the S run past an east gable: its end the verge's edge
        _slab(sc, cov, d, "S", -LAP, ohv, m, cs, end=ohv, shadow=False)
        _gutter(sc, cov, d, "S", 0.0, ohv - 0.02, m, stop1=True)
    elif k == 6:
        _slab(sc, cov, d, "E", -LAP, ohv, m, ce, end=ohv, shadow=False)
        _gutter(sc, cov, d, "E", 0.0, ohv - 0.02, m, stop1=True)
    elif k == 7:                      # an inner corner: both runs from the corner, the valley the higher
        _slab(sc, cov, d, "S", 0.0, 1.0, m, cs, keep=lambda p: (p[0] >= oh - 1e-6) | (p[2] >= ZT - m * p[0] - 1e-6))
        _slab(sc, cov, d, "E", 0.0, 1.0, m, ce, keep=lambda p: (p[1] >= oh - 1e-6) | (p[2] >= ZT - m * p[1] - 1e-6))
        _gutter(sc, cov, d, "S", oh, 1.0, m)
        _gutter(sc, cov, d, "E", oh, 1.0, m)
    return sc


# ---- the verges --------------------------------------------------------------------------------

def verge_piece(cov: str, slot: int) -> Scene:
    """The roof carried past a gable the camera sees, over its cap: the slope's plane out to the
    verge (on the half falling to the camera), the verge's edge, its shadow on the gable."""
    d = DIMS[cov]
    face, pts = RP.VERGES[slot]
    thirty = 18 <= slot < 64
    ohv = FACE + d["ohv"]
    sc = Scene()
    if face == "W":                    # an east gable: out is +x, along y
        W_ = lambda o, a, z: (o, a, z)  # noqa: E731
        along_axis = 1
        col = d["s30" if thirty else "s45"]
        light = 0.80
    else:                              # a south gable: out +y, along x
        W_ = lambda o, a, z: (a, o, z)  # noqa: E731
        along_axis = 0
        col = d["e30" if thirty else "e45"]
        light = 1.0
    for (sa, za), (sb, zb) in zip(pts, pts[1:]):
        if zb < za or (zb == za and za >= 3.0):
            # the plane falling to the camera (or a wide gable's flat top), carried out
            sc.face(W_(0, sa, za), W_(0, sb - sa, zb - za), W_(ohv, 0, 0),
                    _verge_top(cov, col, sa, za, sb, zb, face, 30 if thirty else 45))
        lcol = d["s45"] if cov == "thatch" else col
        sc.face(W_(ohv, sa, za), W_(0, sb - sa, zb - za), W_(0, 0, -d["tv"]), lip_shader(cov, lcol, along_axis, light))
        sc.face(W_(FACE + 0.002, sa, za - d["tv"]), W_(0, sb - sa, zb - za), W_(0, 0, -(ohv + d["shf"] + d["sh"])),
                _verge_shadow(d["sha"] * 0.8, sa, za, sb, zb, d["tv"] + ohv + d["shf"], d["sh"]), kind="soft")
    return sc


def _verge_shadow(alpha_top, sa, za, sb, zb, hidden, reach):
    """A verge's shadow on the gable: full to `hidden` under the verge's line, fading over `reach`."""
    def shade(p, s, t):
        under = (za + s * (zb - za)) - p[2]
        a = alpha_top * np.clip((hidden + reach - under) / reach, 0, 1) ** 1.3
        return np.concatenate([np.zeros(s.shape + (3,)), a[..., None]], -1)
    return shade


def _verge_top(cov, col, sa, za, sb, zb, face="W", pitch=45):
    """The slope's plane over the verge: the roof's own covering (its eave piece, as the eaves'),
    else shaded by the distance down the slope (s) for the courses, along the verge's run for the
    straw."""
    col = np.array(col, float)
    src = roof_sprite(cov, "S" if face == "W" else "E", pitch) if zb < za else None
    flat = roof_sprite(cov, "flat", 45) if zb == za else None
    m = 1.0 if pitch == 45 else 0.5

    def shade(p, s, t):
        if flat is not None:                  # a wide gable's flat top: the roof's flat top tile
            rgb, ok = sample_roof(flat, 0.2 + 0.6 * t, 0.1 + 0.8 * s, 0 * s)
            if ok.all():
                return _rgba(rgb)
        if src is not None:
            # down the slope: s along the verge; across it: out past the gable (t)
            down = (sa + s * (sb - sa)) % 1.0
            a, o, z = _from_roof(src, m, t * 0.3, down)
            rgb, ok = sample_roof(src, a, o, z) if face == "W" else sample_roof(src, o, a, z)
            if ok.all():
                rgb = np.where((t > 0.85)[..., None], rgb * 0.84, rgb)    # the verge's edge rolls over
                return _rgba(rgb)
        if cov == "thatch":
            v = sa + s * (sb - sa)
            tone = 1 + 0.07 * STRAW[(v * len(STRAW) * 1.3).astype(int) % len(STRAW)]
            tone = np.where(t > 0.8, tone * 0.86, tone)            # the verge's roll over
        else:
            dist = (za + s * (zb - za))                            # height: courses run level
            course = np.floor(dist / 0.078).astype(int)
            tone = 1 + 0.10 * TILE_TONE[course % 64, (t * 3).astype(int) % 64]
            tone = np.where((dist / 0.078) % 1.0 < 0.18, tone * 0.66, tone)
            tone = np.where(t > 0.85, tone * 0.82, tone)          # the verge tiles' edge
        return _rgba(col[None, None, :] * tone[..., None])
    return shade


# ---- the far gables' verges ---------------------------------------------------------------------

def far_piece(cov: str, face: str, kind: str, i: int, tail: str, pitch: int) -> Scene:
    """A far verge's strip (FAR_KINDS) on a West wall's gable (face "W": out is -x, down the row +y)
    or a North wall's ("N": out -y, down the row +x)."""
    d = DIMS[cov]
    m = 1.0 if pitch == 45 else 0.5
    ohv = FACE + d["ohv"]
    segs = []                                  # (s0, s1, z at s0, z at s1)
    if kind == "rise":
        segs.append((0.0, 1.0, m * i, m * (i - 1)))
        if tail == "t":
            segs.append((-FAR_TAIL, 0.0, m * (i + FAR_TAIL), m * i))
        elif tail == "f":
            segs.append((-FAR_TAIL, 0.0, 3.0, 3.0))
    elif kind == "peak":
        segs.append((0.5, 1.0, m * (i - 0.5), m * (i - 1)))
    elif kind == "gap":
        segs.append((-FAR_TAIL if tail == "f" else 0.0, 1.0, 3.0, 3.0))
    else:                                      # the eave's corner: the first row's plane over the slab's end
        oh = FACE + d["oh"]
        segs.append((-FAR_TAIL, oh, m * FAR_TAIL, -m * oh))
    pt = (lambda o, a, z: (o, a, z)) if face == "W" else (lambda o, a, z: (a, o, z))
    sc = Scene()
    for s0, s1, z0, z1 in segs:
        sc.face(pt(-ohv, s0, z0), pt(0, s1 - s0, z1 - z0), pt(ohv, 0, 0), _far_top(cov, face, pitch, s0, s1, z0, z1))
    return sc


def _far_top(cov, face, pitch, s0, s1, z0, z1):
    """The strip's covering: the roof's own (as the verges'), the flat top's on a flat strip, a
    dark line along its outer edge (the tiles' or the straw's edge, the verge's thickness)."""
    flat = z0 == z1
    src = roof_sprite(cov, "flat", 45) if flat else roof_sprite(cov, "S" if face == "W" else "E", pitch)
    m = 1.0 if pitch == 45 else 0.5
    col = np.array(DIMS[cov]["s45" if face == "W" else "e45"], float)

    def shade(p, s, t):
        rgb = None
        if src is not None:
            if flat:
                rgb, ok = sample_roof(src, 0.2 + 0.6 * t, 0.1 + 0.8 * s, 0 * s)
            else:
                down = (s0 + s * (s1 - s0)) % 1.0
                a, o, z = _from_roof(src, m, 0.7 + 0.3 * t, down)
                rgb, ok = sample_roof(src, a, o, z) if face == "W" else sample_roof(src, o, a, z)
            if not ok.all():
                rgb = None
        if rgb is None:
            rgb = np.broadcast_to(col, s.shape + (3,))
        rgb = np.where((t < 0.10)[..., None], rgb * 0.55, rgb)       # its outer edge
        return _rgba(rgb)
    return shade


# ---- the thatch's own eave pieces with no eaves band --------------------------------------------

def clean_thatch():
    """[(tile, depth)] for CLEAN: roof_kit's thatch pieces as its sheets draw them, less the band."""
    c = dict(RK.COVERINGS["thatch"])
    c["slots"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("eaves",)} for k, v in c["slots"].items()}
    out = []
    tops = {}
    for vsheet, i in CLEAN:
        if vsheet not in tops:
            tops[vsheet] = max(RK.planes(WK.vanilla_tile(vsheet, 0))[2])
        t = WK.vanilla_tile(vsheet, i)
        tl, dp = RK.paint_thatch(t, c, tops[vsheet], vsheet, i, 1000 * i + 7)
        out.append((tl, dp))
    return out


# ---- the sheet ---------------------------------------------------------------------------------

def tiles():
    """[(tile, depth) or None] and the slots' vanilla pieces (.slots.json)."""
    out = [None] * (BLOCK * len(COVERINGS))
    slots = [None] * len(out)
    for c, cov in enumerate(COVERINGS):
        base = BLOCK * c
        for k in range(8):
            out[base + EAVES45 + k] = eaves_piece(cov, k, 45).render()
            out[base + EAVES30 + k] = eaves_piece(cov, k, 30).render()
        for slot in RP.VERGES:
            out[base + VERGE0 + slot] = verge_piece(cov, slot).render()
        if cov == "thatch":
            for j, ((vsheet, i), td) in enumerate(zip(CLEAN, clean_thatch())):
                out[base + CLEAN0 + j] = td
                slots[base + CLEAN0 + j] = f"{vsheet}_{i}"
        for k, (kind, i, tail, pitch) in enumerate(FAR_KINDS):
            for f, face in enumerate("WN"):
                sc = far_piece(cov, face, kind, i, tail, pitch)
                at = base + FAR0 + 4 * k + 2 * f
                out[at] = sc.render()
                hi = sc.render(dz=3.0)
                if hi[0][..., 3].any():
                    out[at + 1] = hi
    return out, slots


def far_high() -> list:
    """The FAR_KINDS indices whose piece has a part a level up (as tiles() finds it): for Build's table."""
    return [k for k, (kind, i, tail, pitch) in enumerate(FAR_KINDS)
            if any(far_piece("tile", face, kind, i, tail, pitch).render(dz=3.0)[0][..., 3].any() for face in "WN")]


def write(out_dir: str | None) -> list:
    from sheet_paths import sheet_file
    pairs, slots = tiles()
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    tl = [p[0] if p is not None else blank for p in pairs]
    dp = [W.depth_tile(p[0], p[1]) if p is not None else blank for p in pairs]

    def path(fname):
        if out_dir is None:
            return sheet_file(fname)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, fname)
    # (2026-11-17, found in game) one sheet a covering, BLOCK slots (24 rows, 6144 px) each: the
    # single 72-row sheet (18432 px, 576 tiles) was past the game's limits, and the game silently
    # stopped loading the tile pack there - every sheet after it was missing in game.
    os.makedirs(PREVIEW, exist_ok=True)
    for k, sheet in enumerate(SHEETS):
        a, b = k * BLOCK, (k + 1) * BLOCK
        F.write_sheet(path(sheet + ".png"), tl[a:b])
        F.write_sheet(path(f"DEPTH_{sheet}.png"), dp[a:b])
        with open(path(sheet + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(slots[a:b], f)
        img = Image.new("RGBA", (8 * 128, -(-BLOCK // 8) * 256), (80, 100, 80, 255))
        for j, t in enumerate(tl[a:b]):
            img.alpha_composite(Image.fromarray(t), ((j % 8) * 128, (j // 8) * 256))
        img.save(os.path.join(out_dir or PREVIEW, f"kit_{sheet}.png"))
        print("wrote", sheet, len(tl[a:b]), "slots")
    if out_dir is None:
        have = json.load(open(ORDER, encoding="utf-8"))
        add = [s for s in SHEETS if s not in have]
        if add:
            have.extend(add)
            json.dump(have, open(ORDER, "w", encoding="utf-8"), indent=1)
    return tl


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out is None and "--build" not in sys.argv:
        print("give --out DIR (a staging folder) or --build (Tile_creator's sheets and the pack order)")
        return 2
    write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
