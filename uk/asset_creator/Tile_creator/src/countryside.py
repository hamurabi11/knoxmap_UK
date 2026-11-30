"""English countryside for KnoxMap UK: field hedges, the ground of fields, hedge-foot
plants, and the field furniture vanilla does not have.

    python countryside.py [--only hedges,ground,flora,tracks,corners,furniture,slots,preview]
        -> build/sheets/<group>/countryside_hedges_uk_01.png   (+ DEPTH_)  straight pieces
           build/sheets/<group>/countryside_hedges_uk_02.png   (+ DEPTH_)  angled pieces
           build/sheets/<group>/countryside_flora_uk_01.png    hedge-foot strips, ditch
           build/sheets/<group>/blends_fields_uk_01.png ...    field ground, 16-slot sets
           build/sheets/<group>/countryside_furniture_uk_01.png (+ DEPTH_)
           build/sheets/<group>/countryside_fences_uk_02.png   (+ DEPTH_)  angled stock fence
           build/preview/countryside/*.png

What vanilla already has and is used as it is (build/preview/countryside/
vanilla_farm_survey.png): small square bales, troughs, timber post-and-barbed-wire,
standing wheat, tilled soil, long-grass tufts; ours already (countryside_uk_01,
vegetation_uk_01): five-bar gates, stile, kissing gate, nettles, cow parsley,
brambles, rushes as single plants. Everything here is new.

How it is drawn. Vanilla's plants are painted leaf by leaf, lit from the top left,
lumpy, darkest at the foot. Ours are built, not painted: a hedge or a crown is a
cloud of leaf clumps (spheres) inside an envelope - a lumpy, ragged box along the
hedge's line - each clump shaded as a ball (light from the screen's top left),
darkened deep in the hedge and towards its foot, and its pixels taking their tone
from a leaf pattern fixed to the screen (as diag_walls.leaves: it carries on across
pieces); a clump's rim is cut leaf by leaf, so outlines are leafy, not round.
Every clump and the envelope's lumps come from fields fixed to the world, so a
piece and its neighbours are cut from one continuous hedge: each piece draws only
the clumps whose centres are its own (by square, or by length along an angled cut),
with its neighbours' clumps in front of and behind them for occlusion.

Sizes (64 px a metre, walls.PX), colours measured on Geograph photos (look only,
reference/found/countryside: sources.json, measured.json) and set flags.LEVEL (2/3)
of the way from vanilla's clipped hedge (vegetation_ornamental_01: 52 68 28 mean)
to them, at vanilla's brightness.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import flags
import floor_tiles as F
import walls as W
from sheet_paths import sheet_file

PX = W.PX                                   # 64 px a metre, along and up
PREVIEW = os.path.join(flags.BUILD, "preview", "countryside")
REF = os.path.join(flags.ROOT, "reference", "found", "countryside")
VANILLA = flags.VANILLA
LIGHT = np.array([-0.2, -0.72, 0.66])       # screen x right, y down, out of the screen: from above, a little left (review 2: less diagonal)
LIGHT = LIGHT / np.linalg.norm(LIGHT)
LEVEL = flags.LEVEL


def mix(van, photo, level=LEVEL):
    """A colour LEVEL of the way from vanilla's to the photo's hue, at vanilla's brightness."""
    van, photo = np.asarray(van, float), np.asarray(photo, float)
    c = van + (photo - van) * level
    return c * van.mean() / max(c.mean(), 1)


# ---- leaf patterns, fixed to the screen ----------------------------------------------------------

_LEAF: dict = {}


def leaf_pattern(size: float, seed: int, n: int | None = None) -> np.ndarray:
    """Leaf tone (0 the dark between leaves .. 1 a lit leaf edge), 64 x 128, the same again
    one square on (shifted 64, 32): pixel (x, y) reads [y % 64, x % 128]. size: a leaf's
    long radius in px (review 2026-10-29: vanilla's hedge leaf is about 6 x 3 px, leaning up
    to the right). Each leaf a flat body, a 1 px dark rim on its lower right and a 1 px lit
    rim on its upper left, laid over the leaves before it."""
    key = (size, seed)
    if key in _LEAF:
        return _LEAF[key]
    r = np.random.default_rng(seed)
    h, w = 64, 128
    t = np.zeros((h, w)) + 0.06
    n = n or int(600 * (3.6 / size) ** 2)
    R = int(math.ceil(size)) + 2
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    for _ in range(n):
        x, y = r.uniform(0, w), r.uniform(0, h)
        # every way round (review 2, 2026-10-29: up-right streaks, orientation strength 0.37 against
        # vanilla's 0.10-0.15), a slight lean to upright
        ang = r.uniform(0, math.pi) if r.random() < 0.8 else math.pi / 2 + r.normal(0, 0.4)
        rx, ry = size * r.uniform(0.85, 1.1), LEAF_RY * r.uniform(0.9, 1.1)
        f = r.beta(2.4, 1.8)
        c, s_ = math.cos(ang), math.sin(ang)
        q = lambda ox, oy: ((xx - ox) * c + (yy - oy) * s_) ** 2 / rx ** 2 + (-(xx - ox) * s_ + (yy - oy) * c) ** 2 / ry ** 2 <= 1
        inside = q(0, 0)
        nx_, ny_ = -s_, c                                           # across the leaf, the side facing down
        if ny_ < 0:
            nx_, ny_ = -nx_, -ny_
        ox_, oy_ = int(round(nx_ * 1.2)), max(1, int(round(ny_ * 1.2)))
        dark = inside & ~q(-ox_, -oy_)                              # its lower rim, across the leaf (light from above)
        lit = inside & ~q(ox_, oy_) & ~dark                         # its upper rim
        body = 0.4 + 0.35 * f
        for ox, oy in ((0, 0), (w // 2, h // 2)):
            px = (np.floor(x + ox + xx).astype(int)) % w
            py = (np.floor(y + oy + yy).astype(int)) % h
            t[py[inside], px[inside]] = body
            t[py[dark], px[dark]] = body * RIM_DARK
            t[py[lit], px[lit]] = min(1.0, body + RIM_LIT)
    _LEAF[key] = t
    return t


# ---- species: (dark, mid, light), leaf size, gloss ---------------------------------------------------
# Measured (measured.json, quartiles dark..light) and mixed towards vanilla's hedge
# (dark 24 33 14, mid 47 63 25, light 96 126 55).
VAN_DARK, VAN_MID, VAN_LIGHT = (24, 33, 14), (47, 63, 25), (96, 126, 55)
SPECIES = {
    # hawthorn in leaf (hedge_flailed_b 67 84 16 / 111 127 47 / 153 171 115): yellower than vanilla
    "hawthorn": dict(cols=[mix(VAN_DARK, (34, 50, 12)), mix(VAN_MID, (70, 96, 30)), mix(VAN_LIGHT, (132, 162, 76))],
                     leaf=3.4),
    # hazel: broad paler leaves (hedge_overgrown 58 67 35 / 135 143 95, the lit leaves)
    "hazel": dict(cols=[mix(VAN_DARK, (34, 46, 16)) * 1.05, mix(VAN_MID, (74, 92, 36)) * 1.12,
                        mix(VAN_LIGHT, (150, 170, 92)) * 1.08], leaf=4.0),
    # blackthorn: small dark, a grey-blue cast
    "blackthorn": dict(cols=[mix(VAN_DARK, (22, 30, 20)) * 0.9, mix(VAN_MID, (50, 62, 42)) * 0.9,
                             mix(VAN_LIGHT, (100, 116, 82)) * 0.92], leaf=3.0),
    # field maple: mid green
    "maple": dict(cols=[mix(VAN_DARK, (30, 42, 14)), mix(VAN_MID, (66, 88, 28)), mix(VAN_LIGHT, (128, 158, 62))],
                  leaf=3.6),
    # holly (hedge_holly 20 20 10 / 54 57 19 / 90 92 33, its light is the gloss): very dark, glossy
    "holly": dict(cols=[mix(VAN_DARK, (12, 20, 12)) * 0.7, mix(VAN_MID, (30, 46, 28)) * 0.72,
                        mix(VAN_LIGHT, (96, 118, 80)) * 0.85], leaf=3.6, gloss=0.22),
    # ivy over the stems
    "ivy": dict(cols=[mix(VAN_DARK, (14, 22, 12)) * 0.8, mix(VAN_MID, (36, 52, 26)) * 0.8,
                      mix(VAN_LIGHT, (90, 112, 64)) * 0.85], leaf=3.6, gloss=0.12),
    # rough grass on a bank (our medium grass, blends_natural_uk_01, longer and lit)
    "grass": dict(cols=[np.array([36.0, 46.0, 18.0]), np.array([66.0, 80.0, 32.0]), np.array([108.0, 120.0, 56.0])],   # (GAIN lifts it: darker)
                  leaf=1.6),
    # oak crown (oak_crown 30 47 6 / 59 79 21 / 95 116 53): a dark, olive green
    "oak": dict(cols=[mix((29, 49, 31), (26, 40, 8)), mix((54, 79, 46), (56, 76, 22)), mix((112, 139, 82), (104, 126, 56))],
                leaf=3.2),
}
BARK = np.array([66.0, 58.0, 48.0])            # hawthorn/hazel stems: grey-brown
OAK_BARK = np.array([92.0, 86.0, 76.0])        # oak: grey (vanilla trunks 84 72 70)
EARTH = np.array([80.0, 73.0, 58.0])           # a bank's earth, to show about 84 76 60 (review 2: 66 53 39 read red)


# ---- the splat renderer ----------------------------------------------------------------------------

RIM_DARK, RIM_LIT = 0.55, 0.12   # the rims softer (their diagonal light was half the 45-degree streaking)
LEAF_RY = 2.6               # px: a leaf's half width (fatter, flat-bodied: review 2)
TOPLIT = 0.3               # the leaves facing up, in the sun (vanilla's top rows 80 108 43 against 48 64 25 mid)
SOFT = 1.0                  # px: the blur on the balls' shading (3 read blurry beside vanilla: review 2026-10-29)
RAW_LIGHT = 0.6             # share of each ball's own light kept unblurred
AMB, DIF = 0.5, 0.6
GAIN = 1.3                  # the palettes are vanilla's colours; its shading averages lighter than ours (median 45 v 33)
BASE_FULL, BASE_LOW = 0.3, 0.6
FOOT_PX, FOOT_BAND = 5, 0.45
_OLD_SOFT = 3.0                  # px: the blur on the balls' shading


class Canvas:
    """Balls drawn into a nearness buffer (nearness = wx + wy + z, the view direction)."""

    def __init__(self, w=F.TILE_W, h=F.TILE_H, ox=63.0, oy=192.0):
        self.w, self.h, self.ox, self.oy = w, h, ox, oy
        self.near = np.full((h, w), -np.inf)
        self.tone = np.zeros((h, w))
        self.lam = np.zeros((h, w))
        self.ao = np.ones((h, w))
        self.z = np.zeros((h, w))
        self.xy = np.zeros((h, w))
        self.kind = np.full((h, w), -1, int)          # index into self.kinds
        self.own = np.zeros((h, w), bool)
        self.offx = np.zeros((h, w), int)         # the owner's tile, in px from this one
        self.offy = np.zeros((h, w), int)
        self.spec = np.zeros((h, w))
        self.up = np.zeros((h, w))                   # how far a pixel's ball surface faces up the screen
        self.kinds: list = []
        self.ys, self.xs = np.mgrid[0:h, 0:w]

    def proj(self, x, y, z):
        return self.ox + PX * (x - y), self.oy + PX / 2 * (x + y) - PX * z

    def kind_id(self, name):
        if name not in self.kinds:
            self.kinds.append(name)
        return self.kinds.index(name)

    def ball(self, x, y, z, r, kind, own=(0, 0), ao=1.0, leafy=True, rag=0.7, tone=0.0, flat=0.0):
        """own: the square (dx, dy) of the piece whose ball it is, from this one's (None: nobody's;
        True / False: this one's or nobody's). A pixel is shown by its ball's own piece, and by its
        neighbours where that piece's tile cannot reach (past its 128 x 256 px)."""
        if own is True:
            own = (0, 0)
        elif own is False:
            own = None
        sx, sy = self.proj(x, y, z)
        R = max(r * PX, 0.7)
        x0, x1 = int(max(0, math.floor(sx - R))), int(min(self.w, math.ceil(sx + R) + 1))
        y0, y1 = int(max(0, math.floor(sy - R))), int(min(self.h, math.ceil(sy + R) + 1))
        if x0 >= x1 or y0 >= y1:
            return
        xs, ys = self.xs[y0:y1, x0:x1], self.ys[y0:y1, x0:x1]
        dx, dy = (xs + 0.5 - sx) / R, (ys + 0.5 - sy) / R
        d2 = dx * dx + dy * dy
        inside = d2 < 1
        if leafy:
            sp = SPECIES.get(kind)
            lp = leaf_pattern(sp["leaf"] if sp else 2.6, 7)
            lt = lp[ys % 64, xs % 128]
            rim = 0.45
            inside &= ~((d2 > rim) & (lt < (d2 - rim) / (1 - rim) * rag + 0.1 * rag))
        else:
            lt = np.full(d2.shape, 0.6)
        nz = np.sqrt(np.clip(1 - d2, 0, 1))
        near = (x + y + z) + nz * r * 1.2
        sub = self.near[y0:y1, x0:x1]
        upd = inside & (near > sub)
        if not upd.any():
            return
        lam = np.clip(dx * LIGHT[0] + dy * LIGHT[1] + nz * LIGHT[2], 0, 1)
        lam = flat + (1 - flat) * lam
        sl = (slice(y0, y1), slice(x0, x1))
        sub[upd] = near[upd]
        self.tone[sl][upd] = np.clip(lt + tone, 0, 1)[upd]
        self.lam[sl][upd] = lam[upd]
        self.up[sl][upd] = np.clip(-dy, 0, 1)[upd] * (1 if leafy else 0)
        self.ao[sl][upd] = ao
        self.z[sl][upd] = (z - dy * r * 0.9)[upd]
        self.xy[sl][upd] = x + y
        self.kind[sl][upd] = self.kind_id(kind)
        self.own[sl][upd] = own is not None
        if own is not None:
            self.offx[sl][upd] = int(round(PX * (own[0] - own[1])))
            self.offy[sl][upd] = int(round(PX / 2 * (own[0] + own[1])))
        if leafy and kind in SPECIES and SPECIES[kind].get("gloss"):
            # a glossy leaf: a highlight where the ball faces the light and the leaf is lit
            hl = (lam > 0.82) & (lt > 0.8)
            self.spec[sl][upd] = (hl * SPECIES[kind]["gloss"])[upd]
        else:
            self.spec[sl][upd] = 0

    def colour(self, height: float, foot: float = 0.45, amb: float = AMB, dif: float = DIF):
        """RGBA of the owned pixels; height: the hedge's height (shading foot to top)."""
        out = np.zeros((self.h, self.w, 4), np.uint8)
        rgb = np.zeros((self.h, self.w, 3))
        for k, name in enumerate(self.kinds):
            m = self.kind == k
            if not m.any():
                continue
            t = self.tone[m][:, None]
            if name in SPECIES:
                d, mi, li = (np.asarray(c) for c in SPECIES[name]["cols"])
                c = np.where(t < 0.25, d + (mi - d) * (t / 0.25), mi + (li - mi) * np.clip((t - 0.25) / 0.7, 0, 1))
            else:
                base = {"bark": BARK, "oakbark": OAK_BARK, "earth": EARTH}.get(name, BARK)
                c = base * (0.82 + 0.36 * t)
            rgb[m] = c
        f = np.clip(self.z / max(height, 1e-6), 0, 1)
        # the base's shadow (review 2026-10-29, measured on vanilla's hedge): full light down to
        # BASE_FULL of the height, a ramp to BASE_LOW at the ground, and a band FOOT_PX deep at FOOT_BAND
        vshade = np.where(f >= BASE_FULL, 1.0, BASE_LOW + (1 - BASE_LOW) * f / BASE_FULL)
        vshade = np.where(self.z * PX < FOOT_PX, FOOT_BAND, vshade)
        # the light on the leaves facing up (vanilla's top is its lightest), not a band of height
        up = ndimage.gaussian_filter(self.up, 0.8)
        vshade = vshade * (1 + TOPLIT * np.clip(up, 0, 1) ** 1.5 * (self.tone > 0.2))
        # each ball's shading softened into its neighbours': lumps, not a pile of balls
        m = (self.kind >= 0).astype(float)
        wsum = ndimage.gaussian_filter(m, SOFT) + 1e-6
        lam = ndimage.gaussian_filter(self.lam * m, SOFT) / wsum
        ao = ndimage.gaussian_filter(self.ao * m, SOFT * 0.7) / (ndimage.gaussian_filter(m, SOFT * 0.7) + 1e-6)
        lam = RAW_LIGHT * self.lam + (1 - RAW_LIGHT) * lam      # a lit cap and a shadow side on each clump
        shade = (amb + dif * lam) * ao * vshade * GAIN
        rgb = rgb * shade[..., None] + self.spec[..., None] * 255 * self.lam[..., None]
        show = self.shown()
        out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        out[..., 3] = np.where(show, 255, 0)
        return out

    def shown(self) -> np.ndarray:
        mine = (self.offx == 0) & (self.offy == 0)
        tx, ty = self.xs - self.offx, self.ys - self.offy
        beyond = (tx < 0) | (tx >= self.w) | (ty < 0) | (ty >= self.h)
        before = self.offy < 0                       # a neighbour's drawn before this tile: up the screen
        return self.own & (self.kind >= 0) & (mine | beyond | before)

    def depth(self) -> np.ndarray:
        d = np.where(self.shown(), W.DEPTH_V0 - W.DEPTH_ALONG * self.xy - W.DEPTH_UP * self.z, np.nan)
        return d


def ground_shadow(out: np.ndarray, inside_fn, alpha: float = 110, soft: float = 0.14, where=None) -> None:
    """A soft contact shadow on the ground round a footprint, only where the sprite is empty and
    the ground point is in the square: inside_fn(wx, wy) -> distance outside the footprint (m, <=0 in)."""
    wx, wy = F.WX, F.WY
    m = (out[..., 3] == 0) & (wx >= 0) & (wx < 1) & (wy >= 0) & (wy < 1)
    if where is not None:               # not over a neighbour's leaves (they stand in front of this ground)
        m &= where
    d = inside_fn(wx, wy)
    a = np.clip(1 - d / soft, 0, 1) ** 1.6 * alpha
    a = np.where(m, a, 0)
    sel = a > 2
    out[sel, :3] = 0
    out[sel, 3] = a[sel].astype(np.uint8)


# ---- world-fixed fields ------------------------------------------------------------------------------

class Field:
    """Smooth noise over the world, periodic with PERIOD squares in x and y (so a straight run's
    pieces alternate in two, as Build lays west1/west2), from sums of sines."""

    def __init__(self, seed, period=2.0, kmax=4, n=14, zscale=0.0):
        r = np.random.default_rng(seed)
        self.terms = []
        for _ in range(n):
            kx, ky = r.integers(-kmax, kmax + 1, 2)
            if kx == 0 and ky == 0:
                kx = 1
            kz = r.normal(0, zscale)                  # up the hedge: bulges, not columns
            self.terms.append((kx, ky, r.uniform(0, 2 * math.pi), 1.0 / math.hypot(kx, ky), kz))
        self.period = period
        s = sum(t[3] ** 2 for t in self.terms) / 2
        self.norm = 1 / math.sqrt(s)

    def __call__(self, x, y, z=0.0):
        v = 0.0
        for kx, ky, ph, a, kz in self.terms:
            v = v + a * np.sin(2 * math.pi * (kx * x + ky * y) / self.period + ph + kz * z)
        return v * self.norm


def candidates(seed: int, spacing: float, zmax: float, period: int = 2):
    """Random 3D points (x, y, z, r01, s01), about one in each spacing^3, over a period x
    period block of squares; repeated over the world with that period. (A jittered grid
    stacked the balls in columns: vertical stripes down the hedge.)"""
    r = np.random.default_rng(seed)
    n = int(period * period * zmax / spacing ** 3)
    return np.stack([r.uniform(0, period, n), r.uniform(0, period, n), r.uniform(0, zmax, n),
                     r.random(n), r.random(n)], 1)


def tiled(pts: np.ndarray, period: int, x0, x1, y0, y1) -> np.ndarray:
    """The candidate points over [x0, x1) x [y0, y1)."""
    out = []
    for ox in range(int(math.floor(x0 / period)) * period, int(math.ceil(x1)) + period, period):
        for oy in range(int(math.floor(y0 / period)) * period, int(math.ceil(y1)) + period, period):
            p = pts.copy()
            p[:, 0] += ox
            p[:, 1] += oy
            m = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
            out.append(p[m])
    return np.concatenate(out)


# ---- hedge styles ------------------------------------------------------------------------------------
# height m, half width m at the foot, taper (top narrower), lump (top's ups and downs, m),
# shag (outward sprays, m), clump radius (m), species mix, gaps (share of holes), stems,
# bank (m of earth under it).
HEDGES = {
    # the key piece (LiDAR: 82% of field edges, median 2.8 m): unclipped hawthorn and hazel,
    # a ragged top and sides, some blackthorn and field maple
    "field_tall": dict(h=2.6, w=0.40, taper=0.10, lump=0.42, shag=0.17, r=(0.08, 0.15), spacing=0.095,
                       mix={"hawthorn": 0.5, "hazel": 0.28, "blackthorn": 0.12, "maple": 0.10}, gaps=0.0, stems=6),
    "field_low": dict(h=1.8, w=0.38, taper=0.10, lump=0.30, shag=0.14, r=(0.08, 0.14), spacing=0.09,
                      mix={"hawthorn": 0.55, "hazel": 0.25, "blackthorn": 0.12, "maple": 0.08}, gaps=0.0, stems=6),
    # flailed roadside hawthorn, about 1.5 m: square-cut (an A-section, flat top) but leafy
    "flailed": dict(h=1.45, w=0.40, taper=0.30, lump=0.04, shag=0.025, r=(0.06, 0.1), spacing=0.07, side=0.05,
                    mix={"hawthorn": 0.8, "blackthorn": 0.2}, gaps=0.0, stems=0),
    # gappy, thin, its stems showing (an old hedge grown out at the foot)
    "gappy": dict(h=2.1, w=0.30, taper=0.0, lump=0.32, shag=0.14, r=(0.07, 0.13), spacing=0.1,
                  mix={"hawthorn": 0.6, "hazel": 0.25, "blackthorn": 0.15}, gaps=0.45, stems=10),
    # holly with ivy and hawthorn: dark, glossy, dense
    "holly": dict(h=2.2, w=0.40, taper=0.12, lump=0.22, shag=0.08, r=(0.08, 0.13), spacing=0.085,
                  mix={"holly": 0.6, "ivy": 0.15, "hawthorn": 0.25}, gaps=0.0, stems=0),
    # a hedge on a bank (holloways, old parish boundaries): 0.9 m of earth, hedge on top
    "bank": dict(h=2.0, w=0.34, taper=0.10, lump=0.3, shag=0.14, r=(0.08, 0.14), spacing=0.095,
                 mix={"hawthorn": 0.45, "hazel": 0.35, "maple": 0.2}, gaps=0.0, stems=4, bank=0.9),
}
CUT = 2                     # a segment end flag: stop square (a corner's arms), no rounding
END_LEN = 1.0               # m over which a run's end rounds down (0.45 left a cliff)
REACH = 0.46               # m: as far across its line as a straight piece's clumps reach (the tile's edge)
CENTRE = 0.5                # a straight hedge stands mid-square, as vanilla's (vegetation_ornamental_01, measured)


class Hedge:
    """One hedge style's world: its fields and candidate clumps."""

    def __init__(self, name: str, period: int = 2, lump_scale: float = 1.0):
        self.name, self.s, self.period = name, dict(HEDGES[name]), period
        self.s["lump"] *= lump_scale            # angled pieces: a swell a square repeats along the line (review 2)
        seed = sum(map(ord, name)) * 7 + period
        self.f_top = Field(seed + 1, period, kmax=1, n=8)        # the longest swell a 2-square repeat allows
        self.f_top2 = Field(seed + 11, period, kmax=6, n=14)
        self.f_side = Field(seed + 2, period, kmax=3, zscale=1.2)      # (3.0: horizontal bands on a 45-degree run)
        self.f_shag = Field(seed + 3, period, kmax=9, n=22, zscale=6.0)
        self.f_sp = Field(seed + 4, period, kmax=3, zscale=2.0)
        self.f_gap = Field(seed + 5, period, kmax=4, zscale=2.0)
        self.f_tone = Field(seed + 6, period, kmax=7, zscale=2.0)
        s = self.s
        self.zbase = s.get("bank", 0.0)
        self.pts = candidates(seed + 8, s["spacing"], s["h"] + s["lump"] + s["shag"] + 0.1, period)
        self.pts[:, 2] += self.zbase * 0.6
        self.rng = np.random.default_rng(seed + 9)
        self.reach = None                       # set per piece: which clumps the tile can draw
        self.shift = (0, 0)                     # the world square drawn as the tile's own

    def species(self, x, y, z):
        v = (self.f_sp(x, y, z) + 1) / 2 * 0.999
        v = np.clip(v, 0, 0.999)
        cum, names = 0.0, list(self.s["mix"])
        out = np.empty(np.shape(v), object)
        for nm in names:
            cum2 = cum + self.s["mix"][nm]
            out[(v >= cum) & (v < cum2)] = nm
            cum = cum2
        out[out == None] = names[0]   # noqa: E711
        return out

    def depth_in(self, segs, q):
        """How far (m) q lies inside the hedge's envelope (negative: outside) and its height there.
        segs: [(p0, p1, end0, end1)] centre lines on the ground; end: the line stops there (a
        rounded end) or carries on."""
        s = self.s
        best, hbest = np.full(len(q), -9.0), np.zeros(len(q))
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        for p0, p1, e0, e1 in segs:
            p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
            d = p1 - p0
            L = math.hypot(*d)
            d = d / L
            n = np.array([-d[1], d[0]])
            rel = np.stack([x - p0[0], y - p0[1]], 1)
            u = rel @ d
            v = rel @ n
            top = self.zbase + s["h"] + s["lump"] * (0.35 * self.f_top(x, y) + 0.3 * self.f_top2(x, y))
            # rounded ends: the top falls and the sides close in over the last 0.45 m
            endf = np.ones(len(q))                  # the sides: a rounded plan
            endt = np.ones(len(q))                  # the top: a slope down to the end, not a cliff
            for e, uu in ((e0, -u), (e1, u - L)):
                if e is True:                       # (CUT: the line stops square, as at a corner, no rounding)
                    k = np.clip((uu + END_LEN) / END_LEN, 0, 1)
                    endf = np.minimum(endf, np.sqrt(np.clip(1 - k ** 2, 0, 1)))
                    endt = np.minimum(endt, 1 - k ** 1.3)
            top = self.zbase + (top - self.zbase) * (0.2 + 0.8 * endt)
            # no higher than the tile's picture reaches (its top row) above this point: squashed, not cut flat
            sx_, sy_ = self.shift
            cap = (186 + 32 * ((x - sx_) + (y - sy_))) / PX - 0.12
            over = np.clip(top - (cap - 0.35), 0, None)
            top = np.minimum(top - over * 0.7, cap)
            hz = np.clip((z - self.zbase) / s["h"], 0, 1.2)
            half = s["w"] * (1 + s.get("side", 0.25) * self.f_side(x, y, z)) * (1 - s["taper"] * hz) * (0.3 + 0.7 * endf)
            if s.get("bank"):                   # on the bank the hedge stands on its crest
                half = np.where(z < self.zbase, 0.0, half)
            dv = half - np.abs(v)
            dz = top - z
            du = np.full(len(q), 9.0)
            if e0:
                du = np.minimum(du, u + 0.05)
            if e1:
                du = np.minimum(du, L - u + 0.05)
            dd = np.minimum(np.minimum(dv, dz), du)
            better = dd > best
            best = np.where(better, dd, best)
            hbest = np.where(better, top, hbest)
        return best, hbest

    def clumps(self, segs, x0, x1, y0, y1):
        """The clumps (x, y, z, r, species, ao, tone) inside the envelope of segs over a region."""
        s = self.s
        p = tiled(self.pts, self.period, x0, x1, y0, y1)
        if not len(p):
            return []
        q = p[:, :3]
        dd, top = self.depth_in(segs, q)
        rr = s["r"][0] + (s["r"][1] - s["r"][0]) * p[:, 3]
        shag = s["shag"] * np.clip(self.f_shag(q[:, 0], q[:, 1], q[:, 2]) * 0.8 + 0.6 * (p[:, 4] - 0.5), -1, 1.3)
        shell = (dd > -np.maximum(shag, 0) * 0.6) & (dd < 2.2 * s["r"][1])     # (further out they floated free)
        if s["gaps"]:
            g = self.f_gap(q[:, 0], q[:, 1], q[:, 2] * 0.6) + 0.9 * (q[:, 2] - self.zbase < 0.6) * 0.9
            g = g + 0.6 * (q[:, 2] - self.zbase < 0.9)
            shell &= ~((g > 1.0 - 2 * s["gaps"]) & (q[:, 2] < top - 0.35))
        core = (dd >= 2.2 * s["r"][1]) & (p[:, 4] < 0.25) & (s["gaps"] == 0)
        keep = shell | core
        if self.reach is not None:              # across a straight line: inside the tile's picture
            keep &= self.reach(q[:, 0], q[:, 1], rr)
        sp = self.species(q[keep, 0], q[keep, 1], q[keep, 2])
        ao = np.clip(1 - 0.4 * np.clip(dd[keep], 0, None) / (2.2 * s["r"][1]), 0.5, 1.0)
        ao = np.where(dd[keep] < 0, 1.0, ao)                               # a spray out in the light
        rr = np.where(dd[keep] < 0, rr[keep] * 0.75, rr[keep])
        tone = 0.12 * self.f_tone(q[keep, 0], q[keep, 1], q[keep, 2])
        return [(a[0], a[1], a[2], b, c, d, e) for a, b, c, d, e in zip(q[keep], rr, sp, ao, tone)]

    def stems(self, segs, x0, x1, y0, y1, seed):
        """Stems as chains of small balls: from the foot up into the hedge, leaning, forking."""
        s = self.s
        out = []
        if not s["stems"]:
            return out
        for p0, p1, e0, e1 in segs:
            p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
            L = math.hypot(*(p1 - p0))
            dvec = (p1 - p0) / L
            nvec = np.array([-dvec[1], dvec[0]])
            # stems at world-fixed places along the line: hash of their rounded position
            n = int(math.ceil(L * s["stems"]))
            for k in range(-2, n + 2):
                u = (k + 0.5) / s["stems"]
                base = p0 + dvec * u
                key = int((round(base[0] * 97) * 7919 + round(base[1] * 97) * 104729) % (2 ** 31))
                r = np.random.default_rng(key + seed)
                base = base + nvec * r.uniform(-0.6, 0.6) * s["w"]
                if not (x0 <= base[0] < x1 and y0 <= base[1] < y1):
                    continue
                pos = np.array([base[0], base[1], self.zbase * 0.85])
                lean = np.array([r.normal(0, 0.18), r.normal(0, 0.18), 1.0])
                rad = r.uniform(0.022, 0.034)
                hmax = self.zbase + s["h"] * r.uniform(0.5, 0.85)
                while pos[2] < hmax:
                    dd, _t = self.depth_in(segs, np.array([pos]))
                    if dd[0] > -0.02 or self.s["gaps"]:
                        out.append((pos[0], pos[1], pos[2], rad))
                    pos = pos + lean / np.linalg.norm(lean) * rad * 1.2
                    lean = lean + np.array([r.normal(0, 0.05), r.normal(0, 0.05), 0])
                    rad = max(0.012, rad * 0.995)
                    if r.random() < 0.03:                      # a fork
                        lean = lean + np.array([r.normal(0, 0.3), r.normal(0, 0.3), 0])
        return out


BANK_HALF = 0.47           # m: a bank's half-width at its foot


def bank_balls(hedge: Hedge, segs, x0, x1, y0, y1, own_fn, cv: Canvas):
    """An earth bank under the hedge: a rounded ridge HALF_BANK each side of the line, grassed
    (rough grass, ferns) with the earth showing in patches on its steep shoulders."""
    s = hedge.s
    hb = s["bank"]
    halfb = BANK_HALF
    r = np.random.default_rng(55)
    f = Field(91, hedge.period, kmax=6)
    area = (x1 - x0) * (y1 - y0)
    n = int(area * 2700)                                # a dense skin (review 2: 3x)
    gx, gy = r.uniform(x0, x1, n), r.uniform(y0, y1, n)
    best = np.full(n, 9.0)
    for p0, p1, e0, e1 in segs:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = math.hypot(*(p1 - p0))
        d = (p1 - p0) / L
        u = (gx - p0[0]) * d[0] + (gy - p0[1]) * d[1]
        v = np.abs(-(gx - p0[0]) * d[1] + (gy - p0[1]) * d[0])
        endv = np.where(bool(e0) & (u < 0), -u, 0) + np.where(bool(e1) & (u > L), u - L, 0)
        best = np.minimum(best, np.hypot(v, endv))
    for i in np.where(best < halfb)[0]:
        b_ = best[i] / halfb
        zt = hb * math.cos(b_ * math.pi / 2) ** 0.7
        earthy = (0.3 < b_ < 0.8) and f(gx[i], gy[i]) > 0.8
        rad = min(r.uniform(0.045, 0.07), (halfb - best[i]) + 0.02)    # no ball past the bank's half-width
        cv.ball(gx[i], gy[i], zt - 0.03, rad, "earth" if earthy else "grass",
                own=own_fn(gx[i], gy[i]), ao=0.8 + 0.2 * (1 - b_), leafy=not earthy, rag=0.5,
                tone=r.uniform(-0.1, 0.1), flat=0.35)


def render_hedge(hedge: Hedge, segs_ctx, own_fn, region, seed=0, shift=(0, 0)) -> tuple[np.ndarray, np.ndarray]:
    """Draw a hedge's clumps over region (x0, x1, y0, y1) into a tile; own_fn(x, y) -> (dx, dy),
    the square of the piece whose clump it is, from this one. shift: the world square drawn as
    the tile's own (a run's odd phase is square 1).

    Two passes: the whole hedge round the piece, and the piece's own clumps alone. A pixel
    whose front clump is a neighbour's drawn after this one (further down the screen) shows
    this piece's own clump under it - the neighbour paints over it; where its picture differs
    (a corner's, an end's), nothing is left open. A neighbour's drawn before shows as it is."""
    sx, sy = shift
    x0, x1, y0, y1 = region
    s = hedge.s
    stems = hedge.stems(segs_ctx, x0, x1, y0, y1, seed)
    clumps = hedge.clumps(segs_ctx, x0, x1, y0, y1)
    tiles, deps, cvs = [], [], []
    for alone in (False, True):
        cv = Canvas(ox=63.0 - PX * (sx - sy), oy=192.0 - PX / 2 * (sx + sy))
        def put(x, y):
            o = own_fn(x, y)
            return None if (alone and o != (0, 0)) else o
        if s.get("bank"):
            bank_balls(hedge, segs_ctx, x0, x1, y0, y1, put, cv)
        for (x, y, z, rad) in stems:
            o = put(x, y)
            if o is not None or not alone:
                cv.ball(x, y, z, rad, "bark", own=o, ao=0.85, leafy=False, flat=0.25)
        for (x, y, z, r, sp, ao, tone) in clumps:
            o = put(x, y)
            if o is not None or not alone:
                cv.ball(x, y, z, r, sp, own=o, ao=ao, tone=tone)
        tiles.append(cv.colour(hedge.zbase + s["h"], foot=0.42))
        deps.append(cv.depth())
        cvs.append(cv)
    full, mine = cvs
    after = full.own & ((full.offx != 0) | (full.offy != 0)) & (full.offy > 0)       # drawn after: lower on screen
    tile = tiles[0].copy()
    dep = deps[0].copy()
    fill = after & (tiles[1][..., 3] > 0) & (tile[..., 3] == 0)
    tile[fill] = tiles[1][fill]
    dep[fill] = deps[1][fill]
    if sx or sy:                # depth is measured from the tile's own square
        dep = dep + W.DEPTH_ALONG * (sx + sy)
    tile, dep = clean_specks(tile, dep)
    return tile, dep, full.kind < 0          # (where the whole scene shows the ground)


def clean_specks(tile, dep, min_px=12):
    """Single-pixel holes and lone dark pixels filled from their neighbours; bits of leaf
    floating free (under min_px) dropped (review 2026-10-29: specks and floaters)."""
    a = tile[..., 3] > 0
    rgb = tile[..., :3].astype(float)
    k = np.ones((3, 3))
    wsum = ndimage.convolve(a.astype(float), k, mode="constant")
    avg = np.stack([ndimage.convolve(rgb[..., c] * a, k, mode="constant") for c in range(3)], -1) / np.maximum(wsum, 1)[..., None]
    hole = ~a & ndimage.binary_closing(a, structure=np.ones((3, 3))) & (wsum >= 6)
    lum = rgb.mean(-1)
    med = ndimage.median_filter(np.where(a, lum, np.nan_to_num(lum)), 3)
    lone = a & (lum < 0.55 * med) & (wsum >= 8)
    out = tile.copy()
    fix = hole | lone
    out[fix, :3] = np.clip(avg[fix], 0, 255).astype(np.uint8)
    out[hole, 3] = 255
    d = dep.copy()
    if hole.any():
        dv = np.where(np.isnan(dep), 0, dep)
        dw = ndimage.convolve((~np.isnan(dep)).astype(float), k, mode="constant")
        dm = ndimage.convolve(dv, k, mode="constant") / np.maximum(dw, 1)
        d[hole] = dm[hole]
    for _ in range(2):                                          # 1-2 px strays on the outline
        al = out[..., 3] > 0
        nb = ndimage.convolve(al.astype(int), np.ones((3, 3), int), mode="constant") - al
        spur = al & (nb <= 1)
        out[spur] = 0
        d[spur] = np.nan
    lab, n = ndimage.label(out[..., 3] > 0, structure=np.ones((3, 3)))
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        small = np.isin(lab, np.where(sizes < min_px)[0] + 1)
        out[small] = 0
        d[small] = np.nan
    return out, d


# ---- straight pieces ---------------------------------------------------------------------------------
# A style's 16 slots (two sheet rows), Build's order first (knoxbuild/fences.py STYLES): west1, west2,
# north1, north2, nw (corner), post (a loose end); then a run's rounded last square (west_end: its
# south end, north_end: its east end) and first square (west_start: north end, north_start: west end),
# for Build to lay in place of west / north where a run stops (a gateway, a gap); 10-15 empty.
STRAIGHT = ["west1", "west2", "north1", "north2", "nw", "post", "west_end", "north_end", "west_start", "north_start"]
STYLE_SLOTS = 16


def straight_piece(hedge: Hedge, kind: str):
    c = CENTRE
    # each piece: the centre lines round it (context) and which clumps it owns
    if kind in ("north1", "north2", "north_end", "north_start"):
        ox = 0 if kind != "north2" else 1                      # the run's phase: x even / odd
        end, start = kind == "north_end", kind == "north_start"
        segs = [((ox + 0.25 if start else ox - 2, c), (ox + (0.75 if end else 3), c), start, end)]
        region = (ox - 1, ox + 2, -1, 2)
        # by square along the run (sprays across are its own); an end owns all past its square
        own = lambda x, y, ox=ox, e=end, st=start: (0, 0) if (e and x >= ox) or (st and x < ox + 1) else (math.floor(x) - ox, 0)
        shift = (ox, 0)
    elif kind in ("west1", "west2", "west_end", "west_start"):
        oy = 0 if kind != "west2" else 1
        end, start = kind == "west_end", kind == "west_start"
        segs = [((c, oy + 0.25 if start else oy - 2), (c, oy + (0.75 if end else 3)), start, end)]
        region = (-1, 2, oy - 1, oy + 2)
        own = lambda x, y, oy=oy, e=end, st=start: (0, 0) if (e and y >= oy) or (st and y < oy + 1) else (0, math.floor(y) - oy)
        shift = (0, oy)
    elif kind == "nw":
        # the boundary turns here: the N run goes on east, the W run south
        segs = [((c - 0.45, c), (3, c), CUT, False), ((c, c - 0.45), (c, 3), CUT, False)]
        region = (-1, 2, -1, 2)
        own = lambda x, y: (1, 0) if x >= 1 else (0, 1) if y >= 1 else (0, 0)   # the runs on from it own x, y >= 1
        shift = (0, 0)
    else:                                                     # post: a loose end, a single bush
        segs = [((0.22, 0.5), (0.78, 0.5), True, True), ((0.5, 0.22), (0.5, 0.78), True, True)]
        region = (-1, 2, -1, 2)
        own = lambda x, y: (0, 0)
        shift = (0, 0)
    return segs, region, own, shift


def draw_straight(hedge: Hedge, kind: str):
    segs, region, own, (sx, sy) = straight_piece(hedge, kind)
    # a clump must lie where this tile can draw it: no further across its line than REACH
    if kind.startswith("north"):
        hedge.reach = lambda x, y, r: np.abs(y - CENTRE) + r * 0.8 < REACH
    elif kind.startswith("west"):
        hedge.reach = lambda x, y, r: np.abs(x - CENTRE) + r * 0.8 < REACH
    else:
        hedge.reach = lambda x, y, r: (x + r * 0.8 < 1 - (1 - CENTRE - REACH)) | (y + r * 0.8 < 1 - (1 - CENTRE - REACH)) | True
    hedge.shift = (sx, sy)
    tile, dep, ground = render_hedge(hedge, segs, own, region, seed=1, shift=(sx, sy))
    _shadow(tile, segs, hedge, sx, sy, ground)
    return tile, dep


def _shadow(tile, segs, hedge, sx=0, sy=0, ground=None):
    w = hedge.s["w"] + 0.05

    def dist(wx, wy):
        best = np.full(wx.shape, 9.0)
        for p0, p1, e0, e1 in segs:
            p0 = np.asarray(p0, float) - (sx, sy)
            p1 = np.asarray(p1, float) - (sx, sy)
            d = p1 - p0
            L = math.hypot(*d)
            d = d / L
            rx, ry = wx - p0[0], wy - p0[1]
            u = np.clip(rx * d[0] + ry * d[1], 0, L)
            px, py = p0[0] + u * d[0], p0[1] + u * d[1]
            half = max(w, BANK_HALF + 0.03) if hedge.s.get("bank") else w     # the bank's own outline
            best = np.minimum(best, np.hypot(wx - px, wy - py) - half)
        return best
    ground_shadow(tile, dist, where=ground)


# ---- angled pieces (diag_walls.CUTS: one picture per way a 45-degree or 2:1 line crosses a square) ----

def cut_step(p0, p1):
    """The world step between one square of an angled line and the next with the same cut:
    (1, +-1) at 45 degrees, (2, +-1) shallow 2:1, (1, +-2) steep."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    m = min(abs(v) for v in d if abs(v) > 1e-9)
    return tuple(int(round(v / m)) for v in d)


def draw_diag(hedge: Hedge, p0, p1, variant=0):
    """A hedge along the cut p0-p1 of square (0, 0): the line carried on 1.6 m each way for the
    clumps round it; a clump is the piece's whose foot, along the line, falls within the cut.
    variant 1 is the same cut one step on along the line (cut_step) in the hedge's 2-periodic
    world, so laying a and b in turn along a line halves the repeat (review 2026-10-29)."""
    st = np.array(cut_step(p0, p1)) * variant
    q0, q1 = np.asarray(p0, float), np.asarray(p1, float)
    p0, p1 = q0 + st, q1 + st
    d = p1 - p0
    L = math.hypot(*d)
    d = d / L
    ext = 1.6
    segs = [(tuple(p0 - d * ext), tuple(p1 + d * ext), False, False)]
    xs = [p0[0] - d[0] * ext, p1[0] + d[0] * ext]
    ys = [p0[1] - d[1] * ext, p1[1] + d[1] * ext]
    region = (min(xs) - 0.8, max(xs) + 0.8, min(ys) - 0.8, max(ys) + 0.8)

    def own(x, y):
        u = (x - p0[0]) * d[0] + (y - p0[1]) * d[1]
        if 0 <= u < L:
            return (0, 0)
        q = p0 + d * u
        return (int(math.floor(q[0] + 1e-6 * d[0])) - int(st[0]), int(math.floor(q[1] + 1e-6 * d[1])) - int(st[1]))
    hedge.reach = None
    hedge.shift = (int(st[0]), int(st[1]))
    tile, dep, ground = render_hedge(hedge, segs, own, region, seed=3, shift=hedge.shift)

    def dist(wx, wy):
        rx, ry = wx - q0[0], wy - q0[1]
        dd = (q1 - q0) / L
        u = np.clip(rx * dd[0] + ry * dd[1], -0.2, L + 0.2)
        return np.hypot(wx - (q0[0] + u * dd[0]), wy - (q0[1] + u * dd[1])) - (hedge.s["w"] + 0.05)
    ground_shadow(tile, dist, where=ground)
    return tile, dep


def invisible() -> np.ndarray:
    """A sprite that draws nothing: one pixel at alpha 1 (diag_walls.invisible)."""
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    out[F.TILE_H - 1, 63] = (0, 0, 0, 1)
    return out


HEDGE_SHEET = "countryside_hedges_uk_01"       # straight: a style a row of 8 (STRAIGHT)
DIAG_SHEET = "countryside_hedges_uk_02"        # angled: a style 48 slots, blocks a and b of diag_walls' 24
STRAIGHT_STYLES = ["field_tall", "field_low", "flailed", "gappy", "holly", "bank"]
DIAG_STYLES = ["field_tall", "field_low"]
DIAG_LUMP = 0.35            # the angled pieces' swell, of the straight's: it repeats a square or two along a line


def build_hedges(styles=None, diag=True):
    import diag_walls as DW
    styles = styles or STRAIGHT_STYLES
    tiles, depths, pieces = [], [], {}
    for st in styles:
        h = Hedge(st)
        for k in STRAIGHT:
            t, dp = draw_straight(h, k)
            tiles.append(t)
            depths.append(W.depth_tile(t, dp))
            pieces[(st, k)] = t
        tiles += [None] * (STYLE_SLOTS - len(STRAIGHT))
        depths += [None] * (STYLE_SLOTS - len(STRAIGHT))
        print("hedge", st, "straight done")
    F.write_sheet(sheet_file(HEDGE_SHEET + ".png"), tiles)
    F.write_sheet(sheet_file("DEPTH_" + HEDGE_SHEET + ".png"), depths)
    if diag:
        tiles, depths = [], []
        for st in DIAG_STYLES:
            h = Hedge(st, period=2, lump_scale=DIAG_LUMP)
            for variant in (0, 1):                  # a style's block a, then block b (laid in turn along a line)
                for a, b in DW.CUTS:
                    t, dp = draw_diag(h, a, b, variant)
                    tiles.append(t)
                    depths.append(W.depth_tile(t, dp))
                    pieces[(st, "cut", a, b, variant)] = t
                tiles += [None] * (16 - len(DW.CUTS))
                depths += [None] * (16 - len(DW.CUTS))
                for _k in range(3):
                    tiles.append(invisible())
                    depths.append(W.depth_tile(tiles[-1], np.full((F.TILE_H, F.TILE_W), np.nan)))
                tiles += [None] * 5
                depths += [None] * 5
            print("hedge", st, "angled done")
        F.write_sheet(sheet_file(DIAG_SHEET + ".png"), tiles)
        F.write_sheet(sheet_file("DEPTH_" + DIAG_SHEET + ".png"), depths)
    return pieces


# ---- field ground: 16-slot floor sets (floor_tiles.floor_set, as pavements.py) -------------------------
# Each surface: four full squares that meet each other on every edge (textures wrap), their
# halves and blend strips. Rows and furrows run along x or y (an _x and a _y set). Colours:
# measured.json, LEVEL of the way from the vanilla floor each stands beside, at about its
# brightness; grain from the user's own photos where a photo fits (grass.blades: Leafy_Grass,
# dirt.area: Muddy_Path), drawn where none does (stubble, furrows, rape flowers).
import grass as G                              # noqa: E402
import dirt as D                               # noqa: E402

HI = G.HI                                      # 128 texels a square: one screen pixel up is two texels


def wrap_noise(shape, sigma, rng):
    n = ndimage.gaussian_filter(rng.normal(0, 1, shape), sigma, mode="wrap")
    return n / (n.std() or 1)


def strokes(tex, rng, n, length, col_fn, root=0.78, tip=1.18, lean=0.0, mask=None):
    """Upright strokes (blades, stalks), one screen pixel wide, root dark to tip light, on a HI
    texture (wrapped), as grass.blades draws them."""
    for _ in range(n):
        x, y = rng.integers(0, HI, 2)
        if mask is not None and not mask[y, x]:
            continue
        L = int(rng.integers(*length))
        col = col_fn(x, y)
        side = 1 if rng.random() < 0.5 else -1
        for k in range(L):
            shade = root + (tip - root) * k / max(1, L - 1)
            bend = int(round(lean * side * (k / max(1, L)) ** 2 * L))
            for dd in (0, 1):
                tex[(y - 2 * k - dd - bend) % HI, (x - 2 * k - dd + bend) % HI] = col * shade


def pasture(seed, level=LEVEL, tussocks=True):
    """Grazed pasture: the user's grass blades (grass.blades, the dark set's photo), a slow
    lighter-yellower and darker (clover) mottle, and tussocks - knots of longer, paler blades
    with a shadow on their south-east side, kept inside the square."""
    rng = np.random.default_rng(seed)
    tex = G.blades(16, level, seed)
    yy, xx = np.mgrid[0:HI, 0:HI]
    edge = np.minimum(np.minimum(yy, xx), np.minimum(HI - 1 - yy, HI - 1 - xx))
    fade = np.clip((edge - 4) / 24, 0, 1)                     # slow tone kept off the edges: no checkerboard
    mott = ndimage.gaussian_filter(rng.normal(0, 1, (HI, HI)), 12)
    mott = mott / (mott.std() or 1) * fade
    dry = np.array([0.05, 0.02, -0.06])                        # the lighter patches a little yellower
    tex = tex * (1 + 0.06 * mott[..., None] + np.clip(mott, 0, None)[..., None] * dry)
    tex = tex * np.array([0.93, 0.95, 1.0])                    # to our dark grass's hue (blends_natural_uk_01 69 90 38)
    if tussocks:
        base = tex.reshape(-1, 3).mean(0)
        yy, xx = np.mgrid[0:HI, 0:HI]
        for _ in range(rng.integers(3, 6)):
            cx, cy = rng.integers(22, HI - 22, 2)
            rad = rng.uniform(7, 12)
            d = np.hypot(xx - cx - rad * 0.5, yy - cy - rad * 0.5) / (rad * 1.3)
            tex *= (1 - 0.25 * np.clip(1 - d, 0, 1) ** 1.5)[..., None]      # its shadow
            m = np.hypot(xx - cx, yy - cy) < rad
            strokes(tex, rng, int(rad * rad * 1.6), (5, 11),
                    lambda x, y: base * np.array([1.12, 1.08, 0.86]) * rng.uniform(0.9, 1.15), lean=0.5, mask=m)
    return tex


def margin(seed, level=LEVEL):
    """A field margin: long, uncut grass gone to seed - paler, straw-tinted blades (margin 150 131
    67), longer and leaning, seed heads at their tips."""
    rng = np.random.default_rng(seed)
    tex = G.blades(32, level, seed) * 0.82
    base = mix((80, 91, 51), (150, 131, 67), level) * 1.05
    strokes(tex, rng, 2600, (5, 12), lambda x, y: base * rng.uniform(0.8, 1.2), lean=0.6)
    for _ in range(420):                                          # seed heads
        x, y = rng.integers(0, HI, 2)
        tex[y, x] = tex[(y + 1) % HI, x] = base * 1.45
    return tex


STUBBLE_ROW = 16             # HI texels between drill rows (0.125 m)


def stubble(seed, axis, level=LEVEL):
    """Wheat stubble: pale gold straw litter on the ground and the cut stalks standing in drill
    rows every 0.125 m, each a short stub lit at its top, a shadow at its foot."""
    rng = np.random.default_rng(seed)
    gold = mix((157, 137, 89), (163, 140, 112), level)            # vanilla's hay floor -> the stubble photos' straw
    soil = mix((128, 112, 84), (114, 92, 66), level)              # the ground between the rows, dusty
    tex = np.tile(soil, (HI, HI, 1))
    tex *= (1 + 0.06 * wrap_noise((HI, HI), 10, rng))[..., None]
    for _ in range(650):                                          # straw litter, lying every way
        x, y = rng.integers(0, HI, 2)
        a = rng.uniform(0, math.pi)
        L = rng.integers(3, 8)
        c = gold * rng.uniform(0.85, 1.2)
        for k in range(L):
            tex[int(y + k * math.sin(a)) % HI, int(x + k * math.cos(a)) % HI] = c
    for r0 in range(0, HI, STUBBLE_ROW):                          # the rows: stubs every 3-5 texels
        pos = 0
        while pos < HI:
            jitter = rng.integers(-1, 2)
            x, y = (pos, r0 + jitter) if axis == "x" else (r0 + jitter, pos)
            L = int(rng.integers(2, 5))
            c = gold * rng.uniform(1.05, 1.3)
            tex[(y + 1) % HI, (x + 1) % HI] *= 0.6                 # its shadow
            tex[(y + 2) % HI, (x + 2) % HI] *= 0.7
            for k in range(L):
                for dd in (0, 1):
                    tex[(y - 2 * k - dd) % HI, (x - 2 * k - dd) % HI] = c * (0.8 + 0.4 * k / max(1, L - 1))
            pos += int(rng.integers(2, 4))
    return tex


FURROW = 32                  # HI texels a furrow (0.25 m)


def plough(seed, axis, level=LEVEL):
    """Ploughed earth: furrow slices every 0.25 m, the steep turned face lit and the long back in
    shade, broken into clods, a scatter of pale flints (Hampshire chalk)."""
    rng = np.random.default_rng(seed)
    soil = mix((85, 59, 20), (93, 82, 60), level)
    soil = soil * 66 / soil.mean()                                # a third of the way to the photos' brightness
    t = (np.arange(HI) % FURROW) / FURROW
    prof = np.where(t < 0.35, t / 0.35, 1 - (t - 0.35) / 0.65)
    slope = np.where(t < 0.35, 1.0, -0.55)
    if axis == "x":                                              # rows along x: the profile across y
        P, S = prof[:, None] * np.ones((1, HI)), slope[:, None] * np.ones((1, HI))
    else:
        P, S = prof[None, :] * np.ones((HI, 1)), slope[None, :] * np.ones((HI, 1))
    clods = wrap_noise((HI, HI), 2.2, rng)
    clods2 = wrap_noise((HI, HI), 6, rng)
    light = 1 + 0.16 * S + 0.10 * clods + 0.06 * clods2 + 0.10 * (P - 0.5)
    tex = soil[None, None, :] * light[..., None]
    edge = (np.roll(clods, -1, 0) - clods) > 0.9                 # a dark pixel under each lit lump
    tex[edge] *= 0.8
    for _ in range(140):                                         # flints
        x, y = rng.integers(0, HI, 2)
        c = np.array([168.0, 164.0, 150.0]) * rng.uniform(0.8, 1.05)
        tex[y, x] = c
        if rng.random() < 0.5:
            tex[y, (x + 1) % HI] = c * 0.9
        tex[(y + 1) % HI, (x + 1) % HI] *= 0.7
    return tex


def mud(seed, level=LEVEL):
    """A muddy gateway: the user's footpath earth (dirt.area) darker and wetter, poached by
    hooves (dark rings), standing puddles (the sky's grey, a dark rim) inside the square."""
    rng = np.random.default_rng(seed)
    a = D.area()
    h, w = a.shape[:2]
    y, x = rng.integers(0, h - F.TEX + 1), rng.integers(0, w - F.TEX + 1)
    t = a[y:y + F.TEX, x:x + F.TEX]
    t = np.asarray(Image.fromarray(np.clip(t, 0, 255).astype(np.uint8)).resize((HI, HI), Image.BILINEAR), float)
    slow = np.stack([ndimage.gaussian_filter(t[..., c], 6, mode="reflect") for c in range(3)], -1)
    grain = t - slow
    target = mix((96, 89, 77), (72, 68, 62), level) * np.array([0.9, 0.82, 0.7])   # our dirt -> the gateway photo, wet and brown
    tex = tileable(target + grain * 1.3)
    # its slow tone off (each variant's differs: a seam at every square, review 2), a mottle kept
    # inside the square instead
    tex = tex - np.stack([ndimage.gaussian_filter(tex[..., c], 5, mode="wrap") for c in range(3)], -1) + target
    yy0, xx0 = np.mgrid[0:HI, 0:HI]
    edge = np.minimum(np.minimum(yy0, xx0), np.minimum(HI - 1 - yy0, HI - 1 - xx0))
    mott = ndimage.gaussian_filter(rng.normal(0, 1, (HI, HI)), 10)
    tex *= (1 + 0.08 * mott / (mott.std() or 1) * np.clip((edge - 4) / 24, 0, 1))[..., None]
    yy, xx = np.mgrid[0:HI, 0:HI]
    for _ in range(rng.integers(6, 12)):                        # hoof prints: a dark half-moon, its lip lit
        cx, cy = rng.integers(0, HI, 2)
        dx, dy = (xx - cx + HI // 2) % HI - HI // 2, (yy - cy + HI // 2) % HI - HI // 2
        d = np.hypot(dx, dy)
        tex[(d < 3.2) & (dx + dy > -1)] *= 0.7
        tex[(d < 3.6) & (d >= 2.6) & (dx + dy < -2)] *= 1.12
    k = seed % 4
    for _ in range((0, 1, 0, 2)[k]):                             # puddles in two of the four, of their own sizes
        cx, cy = rng.integers(36, HI - 36, 2)
        rx, ry = (rng.uniform(16, 26), rng.uniform(9, 15)) if k == 1 else (rng.uniform(7, 12), rng.uniform(5, 8))
        wob = wrap_noise((HI, HI), 4, rng) * 0.18
        d = np.hypot((xx - cx) / rx, (yy - cy) / ry) + wob
        water = d < 1
        sky = np.array([84.0, 84.0, 80.0])                        # an overcast sky in brown water
        tex[water] = sky * (0.86 + 0.14 * np.clip(1 - d[water], 0, 1) ** 2)[:, None]
        rim = (d >= 1) & (d < 1.12)
        tex[rim] *= 0.78
    return tex


def rape_pods(seed, level=LEVEL):
    """Oilseed rape in July (review 2026-10-29: the flowering yellow read garish for the map's
    summer): a tangled canopy of ripening pods and stems, green-brown, seen from above."""
    rng = np.random.default_rng(seed)
    base = np.array([74.0, 76.0, 44.0])
    tex = np.tile(base * 0.7, (HI, HI, 1)) * (1 + 0.12 * wrap_noise((HI, HI), 4, rng))[..., None]
    for _ in range(2600):                                        # pods and stems: short strokes every way
        x, y = rng.integers(0, HI, 2)
        a = rng.uniform(0, math.pi)
        L = int(rng.integers(3, 8))
        c = mix((120, 118, 60), (128, 116, 66), level) * rng.uniform(0.75, 1.15)
        for k in range(L):
            yy_, xx_ = int(y + k * math.sin(a)) % HI, int(x + k * math.cos(a)) % HI
            tex[yy_, xx_] = c * (0.9 + 0.2 * k / L)
            tex[(yy_ + 1) % HI, (xx_ + 1) % HI] *= 0.85
    return tex


def rape(seed, level=LEVEL):
    """Oilseed rape in flower (April-May; the spring variant): a dense canopy of yellow flower
    heads over dark blue-green leaves, seen from above."""
    rng = np.random.default_rng(seed)
    leaf = np.array([52.0, 72.0, 40.0])
    tex = np.tile(leaf, (HI, HI, 1)) * (1 + 0.15 * wrap_noise((HI, HI), 3, rng))[..., None]
    yellow = mix((150, 150, 40), (226, 196, 40), level)
    yellow = yellow * 150 / yellow.mean()
    yy, xx = np.mgrid[-3:4, -3:4]
    for _ in range(1900):                                        # flower heads, lit top-left
        x, y = rng.integers(0, HI, 2)
        r = rng.uniform(2.0, 3.4)
        m = xx * xx + yy * yy <= r * r
        c = yellow * rng.uniform(0.92, 1.06)
        px, py = (x + xx[m]) % HI, (y + yy[m]) % HI
        tex[py, px] = c[None, :] * np.where((xx[m] + yy[m]) < 0, 1.06, 0.92)[:, None]
        tex[(y + 3) % HI, (x + 3) % HI] *= 0.8
    return tex


def to_tiles(texs: list[np.ndarray], colours=256) -> list[np.ndarray]:
    both = np.clip(np.concatenate(texs, 1), 0, 255).astype(np.uint8)
    both = np.asarray(Image.fromarray(both).quantize(colours, method=Image.Quantize.MEDIANCUT).convert("RGB"))
    return [G.project_hi(t) for t in np.split(both, len(texs), 1)]


GROUND_SHEET = "blends_fields_uk_01"
GROUND = [("pasture", lambda k: pasture(100 + k)), ("margin", lambda k: margin(200 + k)),
          ("stubble_x", lambda k: stubble(300 + k, "x")), ("stubble_y", lambda k: stubble(300 + k, "y")),
          ("plough_x", lambda k: plough(400 + k, "x")), ("plough_y", lambda k: plough(400 + k, "y")),
          ("mud", lambda k: mud(500 + k)), ("rape", lambda k: rape_pods(600 + k)),
          ("rape_flowering", lambda k: rape(610 + k))]


def build_ground():
    sets, fulls = [], {}
    for name, fn in GROUND:
        full = to_tiles([fn(k) for k in range(4)])
        fulls[name] = full
        sets += floor_set_soft(full)
        print(flags.stats(name, full[0]))
    F.write_sheet(sheet_file(GROUND_SHEET + ".png"), sets)
    return fulls


def tileable(tex: np.ndarray) -> np.ndarray:
    """A texture made to wrap: cross-faded with itself shifted half a square, so its edges meet
    the opposite edges (a crop of a photo does not)."""
    h, w = tex.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    wgt = (np.sin(np.pi * (yy + 0.5) / h) * np.sin(np.pi * (xx + 0.5) / w))[..., None] ** 0.8
    rolled = np.roll(np.roll(tex, h // 2, 0), w // 2, 1)
    out = tex * wgt + rolled * (1 - wgt)
    m = out.reshape(-1, 3).mean(0)                             # the cross-fade's loss of contrast put back
    return m + (out - m) * 1.25


# ---- hedge-foot plants: strips along a square's edge ----------------------------------------------------
# Standing plants (the game draws them as objects over the floor, as vanilla's grass tufts),
# in a strip FOOT_W wide inside a square along its N, W, S or E edge - the side of the square
# that meets a hedge. Built of the splat renderer's balls: blades and stems as chains of tiny
# balls, leaves as small leafy balls. June: cow parsley in flower, brambles in flower.
FOOT_W = 0.32                    # m: the strip's width (vanilla's hedge leaves ~0.12 of its square open)
FLAT_COLS = {
    "blade": np.array([96.0, 104.0, 46.0]),        # long grass: our margin's mid blade
    "seedhead": np.array([168.0, 152.0, 98.0]),
    "stem_green": np.array([92.0, 114.0, 54.0]),
    "umbel": np.array([180.0, 186.0, 168.0]),     # (review 2026-10-29: smaller and greyer than 206 210 196)      # cow parsley's flowers (cow_parsley 162 174 124 the light quartile, sunlit)
    "bramble_stem": np.array([96.0, 52.0, 56.0]),
    "bramble_flower": np.array([224.0, 200.0, 206.0]),
    "rush": np.array([58.0, 78.0, 38.0]),
    "rush_tip": np.array([118.0, 92.0, 58.0]),
}
SPECIES.update({
    "nettle": dict(cols=[np.array([26.0, 38.0, 16.0]), np.array([50.0, 72.0, 30.0]), np.array([96.0, 122.0, 58.0])], leaf=3.0),
    "parsley_leaf": dict(cols=[np.array([30.0, 46.0, 16.0]), np.array([66.0, 92.0, 32.0]), np.array([124.0, 150.0, 70.0])], leaf=1.6),
    "bramble": dict(cols=[np.array([26.0, 38.0, 18.0]), np.array([54.0, 76.0, 34.0]), np.array([104.0, 128.0, 66.0])], leaf=3.2,
                    gloss=0.08),
})


def _edge_frame(edge):
    """(along, across) unit vectors and the strip's origin for a square edge: across points into
    the square, along runs the edge."""
    return {"N": ((1, 0), (0, 1), (0, 0)), "S": ((1, 0), (0, -1), (0, 1)),
            "W": ((0, 1), (1, 0), (0, 0)), "E": ((0, 1), (-1, 0), (1, 0))}[edge]


def _chain(cv, p, direc, n, step, r, kind, tone=0.0, curve=(0, 0, 0), flat=0.5, leafy=False):
    p = np.array(p, float)
    d = np.array(direc, float)
    for k in range(n):
        cv.ball(p[0], p[1], p[2], r, kind, ao=0.9, leafy=leafy, flat=flat, tone=tone)
        d = d + np.array(curve)
        p = p + d / (np.linalg.norm(d) or 1) * step
        if p[2] < 0:
            break


def foot_strip(kind, edge, seed):
    """One strip of hedge-foot plants along `edge`, as an RGBA tile."""
    rng = np.random.default_rng(seed)
    cv = Canvas()
    al, ac, o = (np.array(v, float) for v in _edge_frame(edge))

    def spot(depth=FOOT_W):
        u, v = rng.uniform(0.02, 0.98), rng.uniform(0.0, depth) ** 1.0
        q = o + al * u + ac * v
        return q[0], q[1]

    if kind in ("grass", "nettles", "parsley", "bramble"):     # long grass under every one
        for _ in range(260 if kind == "grass" else 140):
            x, y = spot()
            h = rng.uniform(0.25, 0.75 if kind == "grass" else 0.5)
            lean = rng.normal(0, 0.25, 2)
            n = int(h / 0.022)
            _chain(cv, (x, y, 0), (lean[0], lean[1], 1), n, 0.022, 0.011, "blade", tone=rng.uniform(-0.3, 0.3),
                   curve=(lean[0] * 0.04, lean[1] * 0.04, -0.02))
            if kind == "grass" and rng.random() < 0.3:
                cv.ball(x + lean[0] * h * 0.4, y + lean[1] * h * 0.4, h, 0.02, "seedhead", leafy=False, flat=0.6)
    if kind == "nettles":
        for _ in range(20):
            x, y = spot()
            h = rng.uniform(0.5, 1.0)
            _chain(cv, (x, y, 0), (rng.normal(0, 0.05), rng.normal(0, 0.05), 1), int(h / 0.03), 0.03, 0.012, "stem_green")
            for z in np.arange(0.12, h, 0.07):                 # pairs of leaves up the stalk, smaller to the top
                s = 0.04 * (1 - z / h) + 0.022
                for side in (-1, 1):
                    a = rng.uniform(0, math.pi)
                    cv.ball(x + side * s * math.cos(a), y + side * s * math.sin(a), z, s * 0.9, "nettle", ao=0.9,
                            rag=0.95, flat=0.35)
    if kind == "parsley":
        for _ in range(12):
            x, y = spot()
            cv.ball(x, y, 0.18, 0.12, "parsley_leaf", ao=0.85, rag=0.9)             # ferny leaves at the foot
            h = rng.uniform(0.8, 1.25)
            top = np.array([x + rng.normal(0, 0.06), y + rng.normal(0, 0.06), h])
            base = np.array([x, y, 0.0])
            for t in np.linspace(0, 1, int(h / 0.03)):
                p = base + (top - base) * t
                cv.ball(p[0], p[1], p[2], 0.009, "stem_green", leafy=False, flat=0.5)
            for _k in range(rng.integers(3, 6)):                # umbels: flat-topped white heads
                c = top + np.array([rng.normal(0, 0.08), rng.normal(0, 0.08), rng.uniform(-0.12, 0.02)])
                for _j in range(14):
                    a, r = rng.uniform(0, 2 * math.pi), 0.045 * math.sqrt(rng.random())
                    cv.ball(c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2] + rng.normal(0, 0.006),
                            0.009, "umbel", leafy=False, flat=0.55)
    if kind == "bramble":
        for _ in range(15):                                    # arching stems, leaves along them
            x, y = spot(FOOT_W * 0.8)
            ang = rng.uniform(0, 2 * math.pi)
            d0 = np.array([math.cos(ang) * 0.5, math.sin(ang) * 0.5, 1.0])
            p = np.array([x, y, 0.0])
            d = d0.copy()
            for k in range(60):
                cv.ball(p[0], p[1], p[2], 0.012, "bramble_stem", leafy=False, flat=0.4)
                if k % 2 == 1:
                    cv.ball(p[0] + rng.normal(0, 0.04), p[1] + rng.normal(0, 0.04), p[2] + 0.02, rng.uniform(0.03, 0.05),
                            "bramble", ao=1.0, rag=0.8, flat=0.5)
                    if rng.random() < 0.18:
                        cv.ball(p[0], p[1], p[2] + 0.06, 0.016, "bramble_flower", leafy=False, flat=0.6)
                d = d + np.array([0, 0, -0.07])
                p = p + d / np.linalg.norm(d) * 0.025
                # keep inside the square
                if not (0.01 < p[0] < 0.99 and 0.01 < p[1] < 0.99) or p[2] < 0:
                    break
    if kind == "rushes":
        for _ in range(9):                                     # rush clumps on the ditch's far bank
            x, y = spot(FOOT_W * 0.5)
            for _j in range(18):
                h = rng.uniform(0.5, 0.9)
                lean = rng.normal(0, 0.18, 2)
                _chain(cv, (x + rng.normal(0, 0.02), y + rng.normal(0, 0.02), 0), (lean[0], lean[1], 1), int(h / 0.022),
                       0.022, 0.011, "rush", tone=rng.uniform(-0.2, 0.2))
                if rng.random() < 0.25:
                    cv.ball(x + lean[0] * h, y + lean[1] * h, h * 0.9, 0.015, "rush_tip", leafy=False)
    if kind == "ditch":                                    # the water alone, a floor overlay (review 2: cutting
        return ditch_floor(np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8), edge)   # the grass must not take it)
    return _flat_colour(cv, 1.2)


def _flat_colour(cv: Canvas, height):
    """Canvas.colour, with the flat (non-leaf) kinds' own colours."""
    out = cv.colour(height, foot=0.55, amb=0.5, dif=0.65)
    for k, name in enumerate(cv.kinds):
        if name in FLAT_COLS:
            m = (cv.kind == k) & cv.shown()
            f = np.clip(cv.z[m] / height, 0, 1)
            sh = (0.5 + 0.65 * cv.lam[m]) * (0.6 + 0.4 * f ** 0.7)
            c = FLAT_COLS[name][None, :] * (0.85 + 0.3 * cv.tone[m])[:, None] * sh[:, None]
            out[m, :3] = np.clip(c, 0, 255).astype(np.uint8)
    return out


DITCH_W = 0.42                    # m: the ditch's width along the hedge


def ditch_floor(tile, edge):
    """The ditch under the rushes (review 2026-10-29: the old one read as a black rubber strip):
    a wet, dark-green line along the edge - damp grass darkening into the ditch, a thread of
    water half hidden in it, a few glints - its alpha soft on both sides, into the grass."""
    al, ac, o = (np.array(v, float) for v in _edge_frame(edge))
    wx, wy = F.WX, F.WY
    v = (wx - o[0]) * ac[0] + (wy - o[1]) * ac[1]                # distance into the square from the edge
    u = (wx - o[0]) * al[0] + (wy - o[1]) * al[1]
    rng = np.random.default_rng(3)
    centre = DITCH_W * 0.45 + 0.025 * np.sin(u * 2 * math.pi + 1.0)
    t = np.abs(v - centre) / (DITCH_W / 2)                        # 0 at the ditch's bottom, 1 at its lips
    n = ndimage.gaussian_filter(rng.random(wx.shape), 1.0)
    n = (n - n.min()) / (n.max() - n.min())
    wetgrass = np.array([44.0, 62.0, 30.0])
    deep = np.array([26.0, 38.0, 22.0])
    col = deep + (wetgrass - deep) * np.clip(t, 0, 1)[..., None] ** 0.8
    col *= (0.85 + 0.3 * n)[..., None]
    water = (t < 0.18) & (n > 0.35)
    col[water] = np.array([34.0, 44.0, 38.0]) * (0.9 + 0.3 * n[water])[:, None]
    glint = water & (n > 0.8)
    col[glint] = np.array([96.0, 106.0, 98.0])
    alpha = np.clip((1 - t) / 0.45, 0, 1) ** 1.2 * 255             # soft into the grass both sides
    out = tile.copy()
    paint = F.DIAMOND & (alpha > 2) & (out[..., 3] == 0)
    out[paint, :3] = np.clip(col[paint], 0, 255).astype(np.uint8)
    out[paint, 3] = alpha[paint].astype(np.uint8)
    return out


FLORA_SHEET = "countryside_flora_uk_01"
FLORA_KINDS = ["grass", "nettles", "parsley", "bramble", "ditch", "rushes"]   # ditch: the floor overlay; rushes stand on it


def build_flora():
    tiles, out = [], {}
    for i, kind in enumerate(FLORA_KINDS):
        for j, edge in enumerate("NWSE"):
            t = foot_strip(kind, edge, 1000 + 10 * i + j)
            tiles.append(t)
            out[(kind, edge)] = t
        print("flora", kind)
    F.write_sheet(sheet_file(FLORA_SHEET + ".png"), tiles)
    return out


# ---- farm tracks and country lanes: 16-slot floor sets ------------------------------------------------
# Tracks (OSM highway=track) are painted the Dirt colour now (roadgraph/handover.py COLOUR_OF),
# so they come out as our packed earth (blends_natural_uk_02) all across. These are their
# English kinds. A track is 2-4 squares wide (roadgraph/network.py): a twin-rut track is a
# rut square each side and the grass between (the rut tile has its bare rut down the middle
# of the square, grass either side). Vanilla's that pass are kept (vanilla_farm_survey.png):
# none of its dirt or gravel floors reads as an English track - blends_street_01_48
# (light gravel) is pale sand, floors_exterior_natural_01_8 is cobbles in grass.
import tarmac as TM                            # noqa: E402

_EARTH: list = []


def earth_grain(rng):
    """The user's footpath earth (dirt.area) as a wrapping HI x HI grain, mean 0."""
    if not _EARTH:
        a = D.area()
        _EARTH.append(a)
    a = _EARTH[0]
    h, w = a.shape[:2]
    y, x = rng.integers(0, h - F.TEX + 1), rng.integers(0, w - F.TEX + 1)
    t = np.asarray(Image.fromarray(np.clip(a[y:y + F.TEX, x:x + F.TEX], 0, 255).astype(np.uint8))
                   .resize((HI, HI), Image.BILINEAR), float)
    t = tileable(t)
    return t - t.reshape(-1, 3).mean(0)


def _across(axis):
    """Texel coordinate across a run along axis ('x': rows are y; 'd1': along x = y; 'd2': along x + y = 1)."""
    yy, xx = np.mgrid[0:HI, 0:HI] + 0.5
    if axis == "x":
        return yy / HI
    if axis == "y":
        return xx / HI
    if axis == "d1":                    # the run along the square's diagonal wx = wy: across is wx - wy
        return ((xx - yy) / HI + 1) / 2
    return ((xx + yy) / HI) / 2         # d2: along wx + wy = 1


def twin_rut(seed, axis, offset, level=LEVEL):
    """The English two-rut farm track (the default for highway=track; user's photo, measured
    only: track_photo_measure.txt): across its 3 m, long grass at each edge (EDGE), a wheel rut
    RUT wide of grey-brown compacted earth and small stones, pale and dusty, and the raised
    grass centre strip (CENTRE), tufted, clover and weeds in it. A square is drawn by where it
    lies across the track: `offset`, its centre's distance (m) from the track's centre line, so
    the ruts and the strip run on unbroken from square to square along a run and across it -
    on a 3-wide track the squares are at -1, 0, 1; on a 2-wide at -0.5, 0.5; on a 45-degree
    track at multiples of 0.707. axis: x or y, or d1 / d2 (the run along wx = wy / wx + wy = 1)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:HI, 0:HI] + 0.5
    u, v = xx / HI - 0.5, yy / HI - 0.5                           # m from the square's centre, wx and wy
    if axis == "x":
        d, along = v + offset, u
    elif axis == "y":
        d, along = u + offset, v
    elif axis == "d1":                                            # along (1, 1): across is (1, -1) / sqrt 2
        d, along = (u - v) / math.sqrt(2) + offset, (u + v) / math.sqrt(2)
    else:                                                         # d2: along (1, -1)
        d, along = (u + v) / math.sqrt(2) + offset, (u - v) / math.sqrt(2)
    # the ruts wander a little - a function of `along` with the square's period, so a run meets itself
    period = 1.0 if axis in ("x", "y") else math.sqrt(2) / 2     # a diagonal neighbour is 0.707 on
    k = 2 * math.pi / period
    wob = 0.03 * np.sin(k * along + 1.3) + 0.015 * np.sin(2 * k * along + 4.0)
    return _twin_paint(rng, np.abs(d + wob), seed, level)


def _twin_paint(rng, a, seed, level):
    """The two-rut track's texture from `a`, each texel's distance (m) from the track's centre
    line, its wander added (twin_rut, twin_corner)."""
    lipn = 0.02 * wrap_noise((HI, HI), 1.6, rng)
    centre = a < TRACK_CENTRE / 2 + lipn
    rutm = (a >= TRACK_CENTRE / 2 + lipn) & (a < TRACK_CENTRE / 2 + TRACK_RUT + lipn)
    # grass: the centre strip longer and tufted (margin), the edges long grass (margin) into
    # verge grass (our medium) beyond the track
    verge = pasture(seed + 70, level, tussocks=False)            # beyond the track: the fields' own grass
    tufted = margin(seed + 50, level) * np.array([0.82, 0.92, 0.86])
    clover = pasture(seed + 60, level, tussocks=False)
    edge_w = np.clip((a - (TRACK_CENTRE / 2 + TRACK_RUT)) / TRACK_EDGE, 0, 1)[..., None]
    tex = tufted * (1 - edge_w) + verge * edge_w
    cl = (wrap_noise((HI, HI), 3, rng) > 1.1) & centre
    tex[cl] = clover[cl] * 0.92                                    # clover in the strip
    earth = np.array([120.0, 112.0, 100.0]) + earth_grain(rng) * 1.0   # review 2026-10-29: 101 100 104 read as tarmac
    tex[rutm] = earth[rutm]
    # small stones in the ruts, lit top-left; the wheel line paler and dustier down the rut's middle
    rd = np.abs(a - (TRACK_CENTRE / 2 + TRACK_RUT / 2)) / (TRACK_RUT / 2)
    tex[rutm] *= (1 + 0.06 * np.clip(1 - rd[rutm], 0, 1))[:, None]
    for _ in range(2100):
        y, x = rng.integers(0, HI, 2)
        if rutm[y, x]:
            c = np.array([172.0, 166.0, 150.0]) * rng.uniform(0.75, 1.08)
            tex[y, x] = c
            tex[(y + 1) % HI, (x + 1) % HI] *= 0.75
    # the grass leaning over the rut's lips: dark shadow line on the rut side of each lip
    lip = rutm & ((np.abs(a - TRACK_CENTRE / 2 - lipn) < 0.025) | (np.abs(a - TRACK_CENTRE / 2 - TRACK_RUT - lipn) < 0.025))
    tex[lip] *= 0.72
    return tex


TRACK_CENTRE, TRACK_RUT, TRACK_EDGE = 0.5, 0.5, 0.5      # m: the grass centre strip, each rut, the grassy
# edges (the user's track photo, 2026-10-31: ruts about 0.5 m, the strip 0.5-0.6 m, the ruts close
# together - about 1.6 m across inside the verges; it was 0.56 / 0.65)


# The two-rut track's bends (2026-10-31): a 3-wide track's line runs from square centre to square
# centre (Building_types' country_ground.py squares it so), straight or at 45 degrees, so a bend's
# vertex is a square's centre. CORNERS: the two runs leaving it (unit steps, (dx, dy)) - every 45-
# degree turn (an axis run and a diagonal one) and every right-angled turn of the axis runs; a
# corner a set of CORNER_N x CORNER_N squares round its vertex, each square drawn from its texels'
# distance to the two rays, the same function as the straight sets' beyond the bend, so the ruts
# and the grass centre carry on through it (round the outside, meeting on the inside).
_DIRS8 = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
CORNERS = sorted({tuple(sorted((a, b))) for a in _DIRS8 for b in _DIRS8
                  if abs((a[0] * b[0] + a[1] * b[1]) / math.hypot(*a) / math.hypot(*b) + math.sqrt(0.5)) < 0.01   # 45-degree turns
                  or (a[0] * b[0] + a[1] * b[1] == 0 and 0 in a and 0 in b and a != b)})        # right angles
CORNER_N = 5                                       # squares a side, the vertex's in the middle
CORNER_SHEET = "blends_tracks_uk_03"


def _ray_axis(r):
    return "x" if r[1] == 0 else "y" if r[0] == 0 else "d1" if r[0] * r[1] > 0 else "d2"


def twin_corner(seed, rays, i, j, level=LEVEL):
    """The square (i, j) from a bend's vertex (the centre of square (0, 0)) of a 3-wide two-rut track
    whose two runs leave the vertex along `rays`: each texel drawn by its distance to the nearer
    ray (its foot on the ray, or the vertex), signed and wandering as that ray's straight set."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:HI, 0:HI] + 0.5
    u, v = xx / HI - 0.5, yy / HI - 0.5
    X, Y = i + u, j + v
    best = np.full((HI, HI), np.inf)
    d = np.zeros((HI, HI))
    wob = np.zeros((HI, HI))
    for r in rays:
        n = math.hypot(*r)
        rx, ry = r[0] / n, r[1] / n
        t = np.maximum(0.0, X * rx + Y * ry)
        fx, fy = t * rx, t * ry
        dist = np.hypot(X - fx, Y - fy)
        ax = _ray_axis(r)
        side = {"x": Y - fy, "y": X - fx, "d1": (X - Y) - (fx - fy), "d2": (X + Y) - (fx + fy)}[ax]
        along = {"x": u, "y": v, "d1": (u + v) / math.sqrt(2), "d2": (u - v) / math.sqrt(2)}[ax]
        k = 2 * math.pi / (1.0 if ax in ("x", "y") else math.sqrt(2) / 2)
        w = 0.03 * np.sin(k * along + 1.3) + 0.015 * np.sin(2 * k * along + 4.0)
        near = dist < best
        best = np.where(near, dist, best)
        d = np.where(near, np.where(side < 0, -dist, dist), d)
        wob = np.where(near, w, wob)
    return _twin_paint(rng, np.abs(d + wob), seed, level)


def _pool():
    import multiprocessing
    return multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2))


def build_corners():
    """blends_tracks_uk_03: CORNERS' squares, CORNER_N x CORNER_N a corner, row by row from its
    north-west square (one full tile each: a bend's squares are drawn once, no blends)."""
    tiles, h = [], CORNER_N // 2
    args = [(2000 + 100 * c + 5 * (j + h) + (i + h), rays, i, j)
            for c, rays in enumerate(CORNERS) for j in range(-h, h + 1) for i in range(-h, h + 1)]
    with _pool() as pool:
        texs = pool.starmap(twin_corner, args)
    n = CORNER_N * CORNER_N
    for c in range(len(CORNERS)):
        tiles += to_tiles(texs[n * c:n * c + n])
    F.write_sheet(sheet_file(CORNER_SHEET + ".png"), tiles)
    print("two-rut corners", len(CORNERS), "x", CORNER_N * CORNER_N)
    return tiles


def hardcore(seed, level=LEVEL):
    """A stoned (hardcore) farm track: crushed stone and chalk, grey-brown, pressed into earth;
    puddle hollows inside two of the four squares; a few weeds."""
    rng = np.random.default_rng(seed)
    base = mix((150, 150, 140), (118, 108, 92), level) * 0.9      # vanilla's light gravel -> grey-brown stone
    earthc = mix((96, 89, 77), (80, 68, 52), level)
    patch = ndimage.gaussian_filter(rng.normal(0, 1, (HI, HI)), 7, mode="wrap")
    patch = np.clip(patch / (patch.std() or 1) - 0.3, 0, 1)[..., None]   # earth showing through, worn wheel lines
    tex = np.tile(base * 0.8, (HI, HI, 1)) * (1 - patch) + earthc * patch + earth_grain(rng) * 0.6
    yy, xx = np.mgrid[-3:4, -3:4]
    for _ in range(1600):                                         # stones, lit top-left
        y, x = rng.integers(0, HI, 2)
        if patch[y, x, 0] > 0.5 and rng.random() < 0.7:
            continue
        r = rng.uniform(0.8, 2.6)
        m = xx * xx + yy * yy <= r * r
        c = base * rng.uniform(0.7, 1.12) * (np.array([1.12, 1.1, 1.08]) if rng.random() < 0.12 else 1)
        py, px = (y + yy[m]) % HI, (x + xx[m]) % HI
        tex[py, px] = c[None, :] * np.where(xx[m] + yy[m] < 0, 1.08, 0.9)[:, None]
        tex[(y + int(r) + 1) % HI, (x + int(r) + 1) % HI] *= 0.75
    if seed % 2 == 0:                                             # a puddle hollow
        cy, cx = rng.integers(44, HI - 44, 2)
        rx, ry = rng.uniform(20, 32), rng.uniform(12, 20)
        d = np.hypot((np.mgrid[0:HI, 0:HI][1] - cx) / rx, (np.mgrid[0:HI, 0:HI][0] - cy) / ry) + \
            0.15 * wrap_noise((HI, HI), 4, rng)
        tex[d < 1.25] *= 0.85
        tex[d < 1] = np.array([100.0, 102.0, 100.0]) * (0.84 + 0.1 * np.clip(1 - d[d < 1], 0, 1))[:, None]
    for _ in range(14):                                           # weeds
        y, x = rng.integers(0, HI, 2)
        for k in range(rng.integers(2, 5)):
            tex[(y - 2 * k) % HI, (x - 2 * k) % HI] = np.array([84.0, 104.0, 44.0]) * (0.8 + 0.1 * k)
    return tex


def concrete(seed, axis, level=LEVEL):
    """An old concrete farm road: weathered slabs, brushed across, stained and lichened, an
    expansion joint across the road in one variant (a slab is 4-5 m long; the game picks
    among the four, so joints fall at random spacings), a crack along it with grass in it."""
    rng = np.random.default_rng(seed)
    grey = mix((132, 129, 120), (150, 147, 138), level)           # vanilla's slab -> farm concrete, weathered
    tex = np.tile(grey, (HI, HI, 1)) + earth_grain(rng).mean(-1, keepdims=True) * 0.35
    yy, xx = np.mgrid[0:HI, 0:HI]
    across, along = (yy, xx) if axis == "x" else (xx, yy)
    tex *= (1 + 0.025 * np.sin(along * 2 * math.pi / 3.0))[..., None]   # brushed across the road
    stains = ndimage.gaussian_filter(rng.normal(0, 1, (HI, HI)), 9, mode="wrap")
    stains /= stains.std() or 1
    tex *= (1 - 0.06 * np.clip(stains, 0, None))[..., None]
    for _ in range(40):                                           # lichen spots
        y, x = rng.integers(0, HI, 2)
        r = rng.uniform(1, 3)
        m = (yy - y) ** 2 + (xx - x) ** 2 <= r * r
        tex[m] = tex[m] * 0.5 + np.array([168.0, 166.0, 140.0]) * 0.5
    grass = np.array([82.0, 102.0, 42.0])
    long_joint = (across == 0) | (across == HI - 1)               # the joint between half-width pours, on the edge
    tex[long_joint] *= 0.62
    if seed % 4 == 0:                                             # an expansion joint across the road
        j = HI // 2
        cut = (along >= j - 1) & (along <= j)
        tex[cut] = tex[cut] * 0.6
        tex[(along == j + 2)] *= 1.08
        for _ in range(26):
            a0 = rng.integers(0, HI)
            for k in range(rng.integers(2, 5)):
                p = (j - 2 * k, a0 - 2 * k) if axis == "x" else (a0 - 2 * k, j - 2 * k)
                tex[p[1] % HI, p[0] % HI] = grass * (0.8 + 0.12 * k)
    # a crack running along, wandering, grass in its widest parts
    c = rng.uniform(0.3, 0.7) * HI
    t0 = int(rng.integers(0, HI))
    for t in range(t0, t0 + int(rng.integers(20, 60))):
        c += rng.normal(0, 0.7)
        p = (t, int(c) % HI)
        y, x = (p[1], p[0]) if axis == "x" else (p[0], p[1])
        tex[y % HI, x % HI] *= 0.55
        if rng.random() < 0.08:
            tex[(y - 1) % HI, (x - 1) % HI] = grass
            tex[(y - 2) % HI, (x - 2) % HI] = grass * 1.15
    return tex


def lane(seed, axis, level=LEVEL):
    """A single-track country lane's middle square: worn tarmac (tarmac.py's worn sample, its
    grain at LEVEL) with the grass strip down its centre, crumbled at the strip's edges."""
    rng = np.random.default_rng(seed)
    a = TM.area("Leaffy_Asphalt_Path.jpeg", "worn")
    h, w = a.shape[:2]
    y, x = rng.integers(0, h - F.TEX + 1), rng.integers(0, w - F.TEX + 1)
    t = np.asarray(Image.fromarray(np.clip(a[y:y + F.TEX, x:x + F.TEX], 0, 255).astype(np.uint8))
                   .resize((HI, HI), Image.BILINEAR), float)
    t = tileable(t)
    t = t - np.stack([ndimage.gaussian_filter(t[..., c], 5, mode="wrap") for c in range(3)], -1) + t.reshape(-1, 3).mean(0)
    lum = t.mean(-1, keepdims=True)
    tex = 116.0 + (lum - lum.mean()) * 0.9 + (t - lum) * level           # vanilla's worn street4 grey (122), a shade darker
    grassy = G.blades(32, level, seed)
    acr = _across(axis)
    along = (np.mgrid[0:HI, 0:HI][1] if axis == "x" else np.mgrid[0:HI, 0:HI][0]) / HI
    wob = 0.03 * np.sin(2 * math.pi * along * 2 + rng.uniform(0, 6)) + 0.02 * wrap_noise((HI, HI), 2.5, rng)
    d = np.abs(acr - 0.5 + wob)
    strip = 0.2
    m = np.clip((strip - d) / 0.035, 0, 1)[..., None]
    out = tex * (1 - m) + grassy * m
    crumble = (d > strip - 0.01) & (d < strip + 0.06) & (rng.random((HI, HI)) < 0.35)
    out[crumble] = out[crumble] * 0.78                            # loose chip and broken edge
    return out


def lane_edge(seed, level=LEVEL):
    """Worn lane tarmac for the outer squares, whose blend strips (floor_set_ragged) crumble
    into the verge."""
    rng = np.random.default_rng(seed)
    a = TM.area("Leaffy_Asphalt_Path.jpeg", "worn")
    h, w = a.shape[:2]
    y, x = rng.integers(0, h - F.TEX + 1), rng.integers(0, w - F.TEX + 1)
    t = np.asarray(Image.fromarray(np.clip(a[y:y + F.TEX, x:x + F.TEX], 0, 255).astype(np.uint8))
                   .resize((HI, HI), Image.BILINEAR), float)
    t = tileable(t)
    t = t - np.stack([ndimage.gaussian_filter(t[..., c], 5, mode="wrap") for c in range(3)], -1) + t.reshape(-1, 3).mean(0)
    lum = t.mean(-1, keepdims=True)
    return 116.0 + (lum - lum.mean()) * 0.9 + (t - lum) * level


def soft_masks(seed=17, ragged=1.0):
    """Blend alphas as vanilla's (blends_natural_01 17-27, measured 2026-10-29: about 200 alpha
    levels; a strip 0.96 at its edge falling to 0 by 0.2 of a square, 0.09 of it covered; a
    half 0.5): a ramp, wobbled by smooth noise. ragged > 1: a crumblier edge (a lane's)."""
    rng = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(rng.normal(0, 1, F.WX.shape), 1.5)
    n = n / (n.std() or 1)
    s_, d_ = F.WX + F.WY, F.WX - F.WY
    strip = lambda dist: np.clip(1 - (dist - 0.03 * ragged * n) / (0.18 * ragged), 0, 1) * F.DIAMOND
    half = lambda dist: np.clip(0.5 + (1 - dist + 0.05 * ragged * n) / (0.2 * ragged), 0, 1) * F.DIAMOND
    return {"half_nw": half(s_), "half_se": half(2 - s_), "half_sw": half(d_ + 1), "half_ne": half(1 - d_),
            "strip_n": strip(F.WY), "strip_w": strip(F.WX), "strip_e": strip(1 - F.WX), "strip_s": strip(1 - F.WY)}


def floor_set_soft(full, seed=17, ragged=1.0):
    """floor_tiles.floor_set (second strips on), with soft_masks' alpha in place of on/off."""
    m, m2 = soft_masks(seed, ragged), soft_masks(seed + 6, ragged)

    def c(t, a):
        o = t.copy()
        o[..., 3] = np.round(a * 255).astype(np.uint8)
        return o
    a, b = full[0], full[1]
    return [a, c(a, m["half_nw"]), c(a, m["half_se"]), c(a, m["half_sw"]), c(a, m["half_ne"]),
            full[1], full[2], full[3], c(a, m["strip_n"]), c(a, m["strip_w"]), c(a, m["strip_e"]), c(a, m["strip_s"]),
            c(b, m2["strip_n"]), c(b, m2["strip_w"]), c(b, m2["strip_e"]), c(b, m2["strip_s"])]


def floor_set_ragged(full, seed=17):
    """A lane's broken edge: floor_set_soft, its cut wobbling twice as far."""
    return floor_set_soft(full, seed, ragged=1.8)


TRACK_SHEET = "blends_tracks_uk_01"          # the two-rut track, a set per (axis, offset across the track)
TRACK2_SHEET = "blends_tracks_uk_02"         # the exceptions and the lanes
D45 = math.sqrt(2) / 2
TWIN = [(ax, off) for ax in ("x", "y") for off in (-1.0, 0.0, 1.0, -0.5, 0.5)] +        [(ax, off) for ax in ("d1", "d2") for off in (0.0, -D45, D45, -2 * D45, 2 * D45)]
TRACKS = [("hardcore", lambda k: hardcore(720 + k)),
          ("concrete_x", lambda k: concrete(730 + k, "x")), ("concrete_y", lambda k: concrete(730 + k, "y")),
          ("lane_x", lambda k: lane(740 + k, "x")), ("lane_y", lambda k: lane(740 + k, "y")),
          ("lane_edge", lambda k: lane_edge(750 + k))]


def build_tracks():
    sets, fulls = [], {}
    with _pool() as pool:
        texs = pool.starmap(twin_rut, [(800 + 10 * i + k, ax, off) for i, (ax, off) in enumerate(TWIN) for k in range(4)])
    for i, (ax, off) in enumerate(TWIN):
        full = to_tiles(texs[4 * i:4 * i + 4])
        fulls[("twin", ax, round(off, 3))] = full
        sets += floor_set_soft(full)
    print("twin-rut sets", len(TWIN))
    F.write_sheet(sheet_file(TRACK_SHEET + ".png"), sets)
    sets = []
    for name, fn in TRACKS:
        full = to_tiles([fn(k) for k in range(4)])
        fulls[name] = full
        sets += floor_set_ragged(full) if name == "lane_edge" else floor_set_soft(full)
        print(flags.stats(name, full[0]))
    F.write_sheet(sheet_file(TRACK2_SHEET + ".png"), sets)
    return fulls


# ---- field furniture: solid objects as lit surface points ------------------------------------------------
# Hard things (posts, wire, bales, grids) are sampled as points on their surfaces, each with
# its normal, shaded as vanilla lights its walls - tops TOP (walls.TOP_LIGHT), south faces 1.0,
# east faces walls.EAST_LIGHT - and drawn as tiny discs into a nearness buffer.

class Solid:
    def __init__(self, w=F.TILE_W, h=F.TILE_H, ox=63.0, oy=192.0):
        self.w, self.h, self.ox, self.oy = w, h, ox, oy
        self.near = np.full((h, w), -np.inf)
        self.rgb = np.zeros((h, w, 3))
        self.a = np.zeros((h, w))
        self.wxy = np.zeros((h, w))
        self.wz = np.zeros((h, w))

    def pts(self, P, N, col, r=0.009, alpha=1.0):
        """Points P (n x 3, world m) with normals N, colour col (3 or n x 3)."""
        P, N = np.atleast_2d(P), np.atleast_2d(N)
        col = np.broadcast_to(np.asarray(col, float), (len(P), 3))
        n2 = N ** 2
        shade = W.TOP_LIGHT * n2[:, 2] * (N[:, 2] > 0) + 1.0 * n2[:, 1] * (N[:, 1] > 0) + \
            W.EAST_LIGHT * n2[:, 0] * (N[:, 0] > 0) + 0.62 * (n2[:, 0] * (N[:, 0] < 0) + n2[:, 1] * (N[:, 1] < 0)) + \
            0.5 * n2[:, 2] * (N[:, 2] < 0)
        c = col * shade[:, None]
        sx = self.ox + PX * (P[:, 0] - P[:, 1])
        sy = self.oy + PX / 2 * (P[:, 0] + P[:, 1]) - PX * P[:, 2]
        near = P[:, 0] + P[:, 1] + P[:, 2]
        R = max(r * PX, 0.5)
        k = int(math.ceil(R))
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                if dx * dx + dy * dy > (R + 0.35) ** 2:
                    continue
                ix, iy = np.floor(sx + dx).astype(int), np.floor(sy + dy).astype(int)
                ok = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
                ix, iy, nn, cc, pp = ix[ok], iy[ok], near[ok], c[ok], P[ok]
                order = np.argsort(nn)                      # nearest last: it wins the pixel
                ix, iy, nn, cc, pp = ix[order], iy[order], nn[order], cc[order], pp[order]
                better = nn > self.near[iy, ix]
                ix, iy, nn, cc, pp = ix[better], iy[better], nn[better], cc[better], pp[better]
                self.near[iy, ix] = nn
                self.rgb[iy, ix] = cc
                self.a[iy, ix] = alpha
                self.wxy[iy, ix] = pp[:, 0] + pp[:, 1]
                self.wz[iy, ix] = pp[:, 2]

    def tile(self):
        out = np.zeros((self.h, self.w, 4), np.uint8)
        m = self.near > -np.inf
        out[..., :3] = np.clip(self.rgb, 0, 255).astype(np.uint8)
        out[..., 3] = np.where(m, np.round(self.a * 255), 0).astype(np.uint8)
        dep = np.where(m, W.DEPTH_V0 - W.DEPTH_ALONG * self.wxy - W.DEPTH_UP * self.wz, np.nan)
        return out, dep

    # -- primitives --
    def box(self, x0, y0, z0, x1, y1, z1, col, step=0.008, tex=None):
        """An axis box; tex(P, N) -> colour multiplier (n,) for grain, if given."""
        for axis in range(3):
            for side in (0, 1):
                lo, hi = [x0, y0, z0], [x1, y1, z1]
                a, b = [i for i in range(3) if i != axis]
                ua = np.arange(lo[a], hi[a] + 1e-9, step)
                ub = np.arange(lo[b], hi[b] + 1e-9, step)
                if not len(ua) or not len(ub):
                    continue
                A, B = np.meshgrid(ua, ub)
                P = np.zeros((A.size, 3))
                P[:, a], P[:, b] = A.ravel(), B.ravel()
                P[:, axis] = hi[axis] if side else lo[axis]
                N = np.zeros_like(P)
                N[:, axis] = 1 if side else -1
                c = np.asarray(col, float)[None, :] * (tex(P, N)[:, None] if tex else 1)
                self.pts(P, N, c, r=step * 0.95)

    def cylinder(self, c0, c1, rad, col, step=0.008, caps=True, tex=None):
        """A cylinder from c0 to c1 (world), radius rad."""
        c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
        ax = c1 - c0
        L = np.linalg.norm(ax)
        ax = ax / L
        t = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(ax, t)
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        n_th = max(8, int(2 * math.pi * rad / step))
        th = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
        s = np.arange(0, L + 1e-9, step)
        TH, S = np.meshgrid(th, s)
        Nn = np.cos(TH.ravel())[:, None] * u + np.sin(TH.ravel())[:, None] * v
        P = c0 + S.ravel()[:, None] * ax + rad * Nn
        cc = np.asarray(col, float)[None, :] * (tex(P, Nn, TH.ravel(), S.ravel()) [:, None] if tex else 1)
        self.pts(P, Nn, cc, r=step * 0.95)
        if caps:
            rr = np.arange(0, rad, step)
            for end, sgn in ((c0, -1), (c1, 1)):
                R_, TH2 = np.meshgrid(rr, np.linspace(0, 2 * math.pi, n_th, endpoint=False))
                P = end + R_.ravel()[:, None] * (np.cos(TH2.ravel())[:, None] * u + np.sin(TH2.ravel())[:, None] * v)
                Nn2 = np.tile(ax * sgn, (len(P), 1))
                cc = np.asarray(col, float)[None, :] * (tex(P, Nn2, TH2.ravel(), -R_.ravel()) [:, None] if tex else 1)
                self.pts(P, Nn2, cc, r=step * 0.95)

    def line(self, p0, p1, col, r=0.006, normal=(0, 1, 0.3)):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = int(np.linalg.norm(p1 - p0) / 0.006) + 2
        t = np.linspace(0, 1, n)[:, None]
        P = p0 + (p1 - p0) * t
        N = np.tile(np.asarray(normal, float) / np.linalg.norm(normal), (n, 1))
        self.pts(P, N, col, r=r)


TREATED = np.array([106.0, 98.0, 80.0])                   # tanalised round posts, weathered grey-brown (photos; vanilla's 91 51 30 read American red)
GALV = np.array([150.0, 154.0, 156.0])                    # galvanised steel (bars, frames)
WIRE = np.array([112.0, 115.0, 116.0])                    # wire: thin, it reads darker than the steel
OAK_POST = np.array([120.0, 110.0, 90.0])                 # oak posts and rails, silvered (the track photo's rails)
EDGE_M = 0.07                                             # m in from the square's edge, as uk_fences.EDGE


def _post_round(s, x, y, h, rad=0.05, col=TREATED, top_cut=True):
    s.cylinder((x, y, 0), (x, y, h), rad, col, tex=lambda P, N, th, sl: 0.92 + 0.12 * np.sin(th * 3 + sl * 9))


def stock_fence(kind):
    """Post-and-wire stock fence (the field fence along tracks and between pastures): round
    treated posts 1.1 m every 2 m (a post on west1/north1, none on west2/north2), sheep netting -
    graduated horizontal wires 0.08-0.2 m apart up to 0.8 m, verticals every 0.3 m - and two
    barbed strands above. Straining posts (thicker, taller, a strut) at corners and run ends."""
    s = Solid()
    e = EDGE_M
    runs = []
    if kind in ("west", "west_np", "nw", "strain_w"):
        runs.append(("W", (e, 0), (e, 1)))
    if kind in ("north", "north_np", "nw", "strain_n"):
        runs.append(("N", (0, e), (1, e)))
    rows = [0.05, 0.13, 0.22, 0.32, 0.43, 0.56, 0.7, 0.82]
    for side, p0, p1 in runs:
        p0, p1 = np.array(p0, float), np.array(p1, float)
        for z in rows:
            s.line((*p0, z), (*p1, z), WIRE, r=0.005)
        for t in np.arange(0.0, 1.0, 0.3):
            q = p0 + (p1 - p0) * (t + 0.15)
            s.line((*q, 0.05), (*q, 0.82), WIRE * 0.92, r=0.005)
        for z in (0.95, 1.07):                                  # barbed strands, a barb every 0.12 m
            s.line((*p0, z), (*p1, z), WIRE * 0.8, r=0.005)
            for t in np.arange(0.05, 1.0, 0.12):
                q = p0 + (p1 - p0) * t
                s.line((q[0] - 0.01, q[1] - 0.01, z - 0.012), (q[0] + 0.01, q[1] + 0.01, z + 0.012), WIRE * 0.7, r=0.005)
    if kind in ("west", "north"):
        q = (e, 0.5) if kind == "west" else (0.5, e)
        _post_round(s, q[0], q[1], 1.12)
    if kind in ("nw", "post", "strain_w", "strain_n"):
        _post_round(s, e, e, 1.3, rad=0.075)                    # the straining post
        if kind == "strain_w":
            s.cylinder((e, e + 0.05, 0.95), (e, e + 0.75, 0.02), 0.035, TREATED)   # its strut down the run
        if kind == "strain_n":
            s.cylinder((e + 0.05, e, 0.95), (e + 0.75, e, 0.02), 0.035, TREATED)
    return s.tile()


def post_rail(kind):
    """Timber post-and-rail (the user's track photo: three rails, square posts, about 1.1 m;
    the cattle grid's wings): sawn posts every 2 m, three rails nailed on the field side."""
    s = Solid()
    e = EDGE_M
    _g = np.random.default_rng(4).random(4096)
    # grain running along the rail: streaks in z (and across), constant along the rail's length
    grain = lambda P, N: 0.9 + 0.12 * _g[(np.floor(P[:, 2] * 260).astype(int) * 7 +
                                          np.floor((P[:, 0] * (N[:, 0] == 0) + P[:, 1] * (N[:, 1] == 0)) * 4).astype(int)) % 4096]
    rails = (0.32, 0.66, 1.0)
    if kind in ("west", "west_np", "nw"):
        for z in rails:
            s.box(e - 0.015, 0.0, z - 0.07, e + 0.015, 1.0, z + 0.07, OAK_POST * 1.02, tex=grain)
    if kind in ("north", "north_np", "nw"):
        for z in rails:
            s.box(0.0, e - 0.015, z - 0.07, 1.0, e + 0.015, z + 0.07, OAK_POST * 1.02, tex=grain)
    if kind in ("west", "north", "nw", "post"):
        vgrain = lambda P, N: 0.9 + 0.12 * _g[np.floor((P[:, 0] + P[:, 1]) * 300).astype(int) % 4096]   # up the post
        s.box(e - 0.06, e - 0.06, 0, e + 0.06, e + 0.06, 1.18, OAK_POST * 0.86, tex=vgrain)
    return s.tile()


def bale(axis, wrapped):
    """A round bale, 1.2 m across and 1.2 m long, on its side (axis x or y): straw (round_bales
    photos 164 136 93 against vanilla's square bales 157 137 89) rolled in rings on its ends,
    or black silage wrap (the 1990s field-edge stack), its film creased and glossy."""
    s = Solid()
    R, L = 0.47, 0.95                                     # (0.6 x 1.15, then 0.52 x 1.0, were clipped by the tile)
    c0 = np.array([0.5, 0.5, R])
    ax = np.array([1.0, 0, 0]) if axis == "x" else np.array([0, 1.0, 0])
    a0, a1 = c0 - ax * L / 2, c0 + ax * L / 2
    rng = np.random.default_rng(7)
    if wrapped:
        base = np.array([48.0, 48.0, 50.0])
        tex = lambda P, N, th, sl: 0.9 + 0.5 * np.clip(N[:, 2], 0, 1) ** 8 + 0.1 * (np.sin(th * 6 + sl * 2.5) > 0.9) \
            + 0.06 * np.sin(sl * 40 + th * 3)
    else:
        base = mix((157, 137, 89), (164, 136, 93), LEVEL) * 0.95
        noise = rng.random(200000)

        def tex(P, N, th, sl):
            end = sl <= 0                                       # caps (their sl is minus the radius)
            ring = 0.92 + 0.1 * np.sin(-sl * 95)                # the rolled rings on the end
            streak = 0.88 + 0.18 * noise[(np.floor(th * 60).astype(int) * 37 + np.floor(sl * 40).astype(int)) % 200000]
            return np.where(end, ring, streak)
    s.cylinder(a0, a1, R, base, step=0.012, tex=tex)
    out, dep = s.tile()
    ground_shadow(out, lambda wx, wy: np.maximum(np.abs((wx - 0.5) if axis == "y" else (wy - 0.5)) - R,
                                                 np.abs((wy - 0.5) if axis == "y" else (wx - 0.5)) - L / 2), alpha=120)
    return out, dep


GRID = mix(GALV * 0.8, (100, 112, 104), LEVEL)            # an old grid's bars, dulled (the track photo: 64 84 67 lit, grass between)


def cattle_grid(axis):
    """A cattle grid (barrier=cattle_grid) across a track running along axis, one square deep:
    galvanised round bars across the way of travel every 0.12 m over a dark pit, on a steel
    frame; drawn on the floor (it is walked and driven over)."""
    s = Solid()
    n = 8
    for k in range(n):
        t = 0.06 + k * (0.88 / (n - 1))
        if axis == "x":                                          # the track along x: bars along y
            s.cylinder((t, 0.02, 0.02), (t, 0.98, 0.02), 0.022, GRID, step=0.008, caps=False)
        else:
            s.cylinder((0.02, t, 0.02), (0.98, t, 0.02), 0.022, GRID, step=0.008, caps=False)
    for a, b in ((0.0, 0.04), (0.96, 1.0)):                       # the frame's side members
        if axis == "x":
            s.box(0.0, a, 0.0, 1.0, b, 0.04, GRID * 0.8)
        else:
            s.box(a, 0.0, 0.0, b, 1.0, 0.04, GRID * 0.8)
    out, dep = s.tile()
    pit = F.DIAMOND & (out[..., 3] == 0)                         # the pit between the bars
    out[pit, :3] = np.array([26, 24, 20])
    out[pit, 3] = 255
    return out, dep


def waymarker(colour):
    """A public rights of way waymarker post: an oak post 1.2 m, a coloured arrow disc on its
    south and east faces (yellow footpath, blue bridleway, red byway)."""
    s = Solid()
    x0, y0 = 0.45, 0.45
    s.box(x0, y0, 0, x0 + 0.1, y0 + 0.1, 1.2, OAK_POST, tex=lambda P, N: 0.95 + 0.06 * np.sin((P[:, 0] - P[:, 1]) * 140 + P[:, 2] * 3))
    col = {"yellow": (226, 190, 40), "blue": (40, 96, 190), "red": (180, 40, 36)}[colour]
    for face in ("S", "E"):
        th = np.linspace(0, 2 * math.pi, 60)
        for rr in np.arange(0, 0.045, 0.006):
            if face == "S":
                P = np.stack([x0 + 0.05 + rr * np.cos(th), np.full_like(th, y0 + 0.101), 1.0 + rr * np.sin(th)], 1)
                N = np.tile([0, 1, 0], (len(th), 1))
            else:
                P = np.stack([np.full_like(th, x0 + 0.101), y0 + 0.05 + rr * np.cos(th), 1.0 + rr * np.sin(th)], 1)
                N = np.tile([1, 0, 0], (len(th), 1))
            s.pts(P, N, col if rr > 0.014 else (240, 240, 236), r=0.006)
    out, dep = s.tile()
    ground_shadow(out, lambda wx, wy: np.maximum(np.abs(wx - 0.5), np.abs(wy - 0.5)) - 0.06, alpha=90, soft=0.08)
    return out, dep


def fingerpost(arms):
    """A timber public footpath fingerpost: an oak post 2.1 m, an arm 0.6 m long for each way
    in `arms` (N E S W), routed lettering a pale line along it."""
    s = Solid()
    c = 0.5
    s.box(c - 0.055, c - 0.055, 0, c + 0.055, c + 0.055, 2.1, OAK_POST, tex=lambda P, N: 0.95 + 0.06 * np.sin((P[:, 0] - P[:, 1]) * 140 + P[:, 2] * 3))
    s.box(c - 0.07, c - 0.07, 2.1, c + 0.07, c + 0.07, 2.14, OAK_POST * 0.9)                    # its cap
    for k, a in enumerate(arms):
        z = 1.82 - 0.2 * k
        d = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}[a]
        x0, x1 = sorted((c, c + d[0] * 0.62)) if d[0] else (c - 0.018, c + 0.018)
        y0, y1 = sorted((c, c + d[1] * 0.62)) if d[1] else (c - 0.018, c + 0.018)
        s.box(x0, y0, z - 0.06, x1, y1, z + 0.06, OAK_POST * 1.05)
        # the lettering: a pale routed line on its viewer-side face
        if d[0]:
            s.line((x0 + 0.06, c + 0.019, z), (x1 - 0.08, c + 0.019, z), (196, 186, 160), r=0.006, normal=(0, 1, 0))
        else:
            s.line((c + 0.019, y0 + 0.06, z), (c + 0.019, y1 - 0.08, z), (196, 186, 160), r=0.006, normal=(1, 0, 0))
    out, dep = s.tile()
    ground_shadow(out, lambda wx, wy: np.maximum(np.abs(wx - 0.5), np.abs(wy - 0.5)) - 0.06, alpha=90, soft=0.08)
    return out, dep


FURN_SHEET = "countryside_furniture_uk_01"
FURNITURE = ([("stock_" + k, lambda k=k: stock_fence(k)) for k in
              ("west", "west_np", "north", "north_np", "nw", "post", "strain_w", "strain_n")] +
             [("rail_" + k, lambda k=k: post_rail(k)) for k in ("west", "west_np", "north", "north_np", "nw", "post")] +
             [("empty", None)] * 2 +
             [("bale_straw_x", lambda: bale("x", False)), ("bale_straw_y", lambda: bale("y", False)),
              ("bale_black_x", lambda: bale("x", True)), ("bale_black_y", lambda: bale("y", True)),
              ("cattle_grid_x", lambda: cattle_grid("x")), ("cattle_grid_y", lambda: cattle_grid("y")),
              ("empty", None), ("empty", None),
              ("waymarker_yellow", lambda: waymarker("yellow")), ("waymarker_blue", lambda: waymarker("blue")),
              ("fingerpost_N", lambda: fingerpost("N")), ("fingerpost_E", lambda: fingerpost("E")),
              ("fingerpost_S", lambda: fingerpost("S")), ("fingerpost_W", lambda: fingerpost("W")),
              ("fingerpost_EW", lambda: fingerpost("EW")), ("fingerpost_NS", lambda: fingerpost("NS"))])


def build_furniture():
    tiles, depths, out = [], [], {}
    for name, fn in FURNITURE:
        if fn is None:
            tiles.append(None)
            depths.append(None)
            continue
        t, d = fn()
        tiles.append(t)
        depths.append(W.depth_tile(t, d))
        out[name] = t
    F.write_sheet(sheet_file(FURN_SHEET + ".png"), tiles)
    F.write_sheet(sheet_file("DEPTH_" + FURN_SHEET + ".png"), depths)
    json.dump({"sheet": FURN_SHEET, "names": {str(i): n for i, (n, _f) in enumerate(FURNITURE)}},
              open(sheet_file(FURN_SHEET + ".json"), "w"), indent=1)
    print("furniture", len(out))
    return out


# ---- properties: <sheet>.slots.json, the format pack.py's _add_kits reads ---------------------------
# Per slot: null (empty), or {"like": a vanilla tile whose properties it takes, "props": [[name,
# value]] its own (replacing the like-tile's of the same name), "drop": [names not carried over],
# "name"}; {"props": [...]} with no "like" is a piece with only its own. To wire in, the sheets
# go in pack.py's KIT_SHEETS order (not done here: pack.py is not edited).
SNOWLESS = ["SnowTile", "BurntTile"]                 # vanilla's overlays are its own shapes


def _floor_like(base_sheet, base, has_second=True):
    """The 16 slots of a floor set like vanilla's set at `base` (blends_street sets have no
    second strips: their 12-15 take 8-11's)."""
    return [{"like": f"{base_sheet}_{base + (i if has_second or i < 12 else i - 4)}", "name": f"slot_{i}"}
            for i in range(16)]


def slot_tables() -> dict:
    out = {}
    # hedges, straight: tall vanilla hedge, the flailed one as the low hedge
    tall = {"west": 1, "north": 0, "nw": 2, "post": 3}
    slots = []
    for st in STRAIGHT_STYLES:
        b = 4 if st == "flailed" else 0
        for k in STRAIGHT:
            role = "nw" if k == "nw" else "post" if k == "post" else "west" if k.startswith("west") else "north"
            slots.append({"like": f"vegetation_ornamental_01_{tall[role] + b}", "name": f"{st}_{k}",
                          "drop": SNOWLESS + ["IsMoveAble", "PickUpLevel", "PickUpTool", "PickUpWeight", "PlaceTool",
                                              "MoveType"]})          # (dug up, it would place vanilla's hedge)
        slots += [None] * (STYLE_SLOTS - len(STRAIGHT))
    out[HEDGE_SHEET] = slots
    # hedges, angled: the pictures are seen, not solid; the invisible pieces carry the tall hedge's
    import diag_walls as DW
    slots = []
    for st in DIAG_STYLES:
        for variant in "ab":
            slots += [{"props": [], "name": f"{st}_{variant}_cut{c}"} for c in range(len(DW.CUTS))]
            slots += [None] * (16 - len(DW.CUTS))
            for v, role in ((1, "W"), (0, "N"), (2, "NW")):
                slots.append({"like": f"vegetation_ornamental_01_{v}", "name": f"{st}_{variant}_invisible_{role}",
                              "drop": ["SnowTile", "BurntTile", "IsMoveAble", "PickUpLevel", "PickUpTool", "PickUpWeight",
                                       "PlaceTool", "MoveType", "CustomName", "GroupName", "Facing"]})
            slots += [None] * 5
    out[DIAG_SHEET] = slots
    # hedge foot: vanilla's grass tufts (walkable, sway, removable)
    # (the ditch drops the floor-attachment flags too: IsFloorAttached with no direction makes the
    # game's worldgen AttachmentsHandler throw on load)
    out[FLORA_SHEET] = [({"like": "blends_natural_01_72", "name": f"{k}_{e}",
                          "drop": ["FloorAttachmentN", "IsFloorAttached", "attachedFloor"]} if k == "ditch"
                         else {"like": "blends_grassoverlays_01_0", "name": f"{k}_{e}"})
                        for k in FLORA_KINDS for e in "NWSE"]       # the ditch a floor overlay (dirt's), the rest grass tufts
    # field floors
    like = {"pasture": ("blends_natural_01", 16), "margin": ("blends_natural_01", 32), "stubble_x": ("blends_natural_01", 48),
            "stubble_y": ("blends_natural_01", 48), "plough_x": ("blends_natural_01", 64), "plough_y": ("blends_natural_01", 64),
            "mud": ("blends_natural_01", 64), "rape": ("blends_natural_01", 16), "rape_flowering": ("blends_natural_01", 16)}
    out[GROUND_SHEET] = [s for n, _f in GROUND for s in _floor_like(*like[n])]
    # tracks: the two-rut track as dirt (its FloorMaterial); stone, concrete and lanes as vanilla's
    out[TRACK_SHEET] = [s for _t in TWIN for s in _floor_like("blends_natural_01", 64)]
    like2 = {"hardcore": ("blends_street_01", 48, False), "concrete_x": ("blends_street_01", 96, False),
             "concrete_y": ("blends_street_01", 96, False), "lane_x": ("blends_street_01", 32, False),
             "lane_y": ("blends_street_01", 32, False), "lane_edge": ("blends_street_01", 32, False)}
    out[TRACK2_SHEET] = [s for n, _f in TRACKS for s in _floor_like(*like2[n])]
    # the bends: each square a two-rut piece (dirt, as the straight sets' full tiles)
    out[CORNER_SHEET] = [{"like": "blends_natural_01_64", "name": f"corner{c}_{k}"}
                         for c in range(len(CORNERS)) for k in range(CORNER_N * CORNER_N)]
    # furniture
    fl = {"stock_west": "fencing_01_16", "stock_west_np": "fencing_01_16", "stock_north": "fencing_01_17",
          "stock_north_np": "fencing_01_17", "stock_nw": "fencing_01_18", "stock_post": "fencing_01_19",
          "stock_strain_w": "fencing_01_16", "stock_strain_n": "fencing_01_17",
          "rail_west": "fencing_01_35", "rail_west_np": "fencing_01_35", "rail_north": "fencing_01_32",
          "rail_north_np": "fencing_01_32", "rail_nw": "fencing_01_36", "rail_post": "fencing_01_37"}
    slots = []
    for name, fn in FURNITURE:
        if fn is None:
            slots.append(None)
        elif name in fl:
            slots.append({"like": fl[name], "name": name, "drop": SNOWLESS})
        elif name.startswith("bale"):
            slots.append({"like": "vegetation_farm_01_8", "name": name,
                          "props": [["CustomName", "Round Bale Wrapped" if "black" in name else "Round Bale"]],
                          "drop": ["bed", "BedType", "IsTable", "Surface", "IsStackable", "IsMoveAble", "PickUpWeight"]})
        elif name.startswith("cattle_grid"):
            slots.append({"like": "street_decoration_01_13", "name": name, "props": [["CustomName", "Cattle Grid"]]})
        else:                                           # waymarkers, fingerposts: a thin post, as vanilla's sign posts
            slots.append({"like": "street_roadsigns_01_8", "name": name,
                          "props": [["CustomName", "Fingerpost" if "finger" in name else "Waymarker"],
                                    ["Material", "Wood"], ["MaterialType", "Wood_Light"]],
                          "drop": ["Material2", "Material3"]})
    out[FURN_SHEET] = slots
    return out


def write_slots():
    for sheet, slots in slot_tables().items():
        with open(sheet_file(sheet + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(slots, f, indent=1)
    print("slots.json for", len(slot_tables()), "sheets")


# ---- previews -------------------------------------------------------------------------------------------

def _sheet_tile(sheet, i, w=F.TILE_W, h=F.TILE_H):
    a = np.asarray(Image.open(sheet if os.path.isabs(sheet) else sheet_file(sheet + ".png")).convert("RGBA"))
    cols = a.shape[1] // w
    r, c = divmod(i, cols)
    return a[r * h:(r + 1) * h, c * w:(c + 1) * w]


def _van(sheet, i, w=F.TILE_W, h=F.TILE_H):
    return _sheet_tile(os.path.join(VANILLA, sheet + ".png"), i, w, h)


def draw_scene(cells, nx, ny, big=None, bg=(40, 40, 40)):
    """Squares back to front as the game draws them: cells[(x, y)] = [tiles, bottom first];
    big[(x, y)] = [(sprite, (dx, dy))] for sprites larger than a tile (trees), drawn first in
    their square at the offset from the tile's place."""
    pad = 600
    w, h = (nx + ny) * 64 + 2, (nx + ny) * 32 + 256 + pad
    img = Image.new("RGBA", (w, h), bg + (255,))
    order = [(wx, s - wx) for s in range(nx + ny) for wx in range(nx) if 0 <= s - wx < ny]
    for wx, wy in order:                                       # every floor first, as the game does
        stack = cells.get((wx, wy), [])
        if stack:
            img.alpha_composite(Image.fromarray(stack[0], "RGBA"), ((wx - wy) * 64 + (ny - 1) * 64, (wx + wy) * 32 + pad))
    for wx, wy in order:
        if True:
            px, py = (wx - wy) * 64 + (ny - 1) * 64, (wx + wy) * 32 + pad
            stack = cells.get((wx, wy), [])
            for spr, (dx, dy) in (big or {}).get((wx, wy), []):
                img.alpha_composite(Image.fromarray(spr, "RGBA"), (px + dx, py + dy))
            for t in stack[1:]:
                img.alpha_composite(Image.fromarray(t, "RGBA"), (px, py))
    return img


def vignette():
    """The field corner: a two-rut track along a field hedge (with a hedgerow tree) into a
    gateway (muddy apron, our galvanised gate), a cattle grid with post-and-rail wings where the
    track crosses a stock fence (the user's track photo), the hedge foot and the field margin,
    a pasture field and a stubble field with round bales."""
    H = lambda st, k: _sheet_tile(HEDGE_SHEET, STRAIGHT_STYLES.index(st) * STYLE_SLOTS + STRAIGHT.index(k))
    FL = lambda kind, e: _sheet_tile(FLORA_SHEET, FLORA_KINDS.index(kind) * 4 + "NWSE".index(e))
    G_ = lambda name, i: _sheet_tile(GROUND_SHEET, [n for n, _f in GROUND].index(name) * 16 + i)
    TW = lambda ax, off, i: _sheet_tile(TRACK_SHEET, TWIN.index((ax, off)) * 16 + i)
    FU = lambda name: _sheet_tile(FURN_SHEET, [n for n, _f in FURNITURE].index(name))
    rng = np.random.default_rng(11)
    full = lambda f: f(int(rng.choice([0, 5, 6, 7])))
    nx, ny = 20, 16
    cells = {}
    for x in range(nx):
        for y in range(ny):
            cells[(x, y)] = [full(lambda i: G_("pasture", i))]
    # the track along x at y = 0, 1, 2, a cattle grid across it at x = 13
    for x in range(nx):
        for k, off in enumerate((-1.0, 0.0, 1.0)):
            cells[(x, k)] = [full(lambda i: TW("x", off, i))]
            if x == 13:
                cells[(x, k)].append(FU("cattle_grid_x"))
    # the field hedge along y = 3 from the corner at x = 2, a gateway at x = 9
    for x in range(2, 13):
        if x == 9:
            continue
        k = "nw" if x == 2 else ("north1" if x % 2 == 0 else "north2")
        cells[(x, 3)].append(H("field_tall", k))
    cells[(12, 3)][-1] = H("field_tall", "north_end")
    cells[(8, 3)][-1] = H("field_tall", "north_end")
    cells[(10, 3)][-1] = H("field_tall", "north_start")
    for y in range(4, ny):                                     # the field hedge down x = 2
        cells[(2, y)].append(H("field_tall", "west1" if y % 2 == 0 else "west2"))
    # the gateway: muddy apron through the hedge line, our galvanised gate (countryside_uk_01_5) open
    for (x, y) in ((8, 2), (9, 2), (10, 2), (9, 3), (8, 4), (9, 4), (10, 4), (9, 5)):
        cells[(x, y)] = [full(lambda i: G_("mud", i))]
    gates = sheet_file("countryside_uk_01.png")
    cells[(9, 3)].append(_sheet_tile(gates, 7))
    # the margin: 2 m of long grass inside the hedges, the hedge-foot plants along it
    for x in range(3, 13):
        for y in (4, 5):
            if (x, y) not in ((8, 4), (9, 4), (10, 4), (9, 5)):
                cells[(x, y)] = [full(lambda i: G_("margin", i))]
    for y in range(4, ny):
        for x in (3, 4):
            cells[(x, y)] = [full(lambda i: G_("margin", i))]
    for x in range(5, 13):                                     # the margin's edge blended onto the pasture
        cells[(x, 6)].append(G_("margin", 8))
    for y in range(6, ny):
        cells[(5, y)].append(G_("margin", 9))
    kinds = ["parsley", "grass", "nettles", "bramble", "parsley", "ditch", "ditch", "grass", "nettles", "parsley"]
    for k, x in enumerate(range(3, 13)):
        if x not in (8, 9, 10):
            if kinds[k] == "ditch":
                cells[(x, 4)].insert(1, FL("ditch", "N"))       # the water on the floor, the rushes standing in it
                cells[(x, 4)].append(FL("rushes", "N"))
            else:
                cells[(x, 4)].append(FL(kinds[k], "N"))
    for k, y in enumerate(range(4, ny)):
        kd = kinds[(k + 3) % len(kinds)]
        cells[(3, y)].insert(1, FL(kd, "W"))
        if kd == "ditch":
            cells[(3, y)].insert(2, FL("rushes", "W"))
    apron = {(8, 2), (9, 2), (10, 2), (9, 3), (8, 4), (9, 4), (10, 4), (9, 5)}
    for (x, y) in list(cells):                                 # after the margin is laid (review 2: it wiped them)
        if (x, y) in apron:
            continue
        for (dx, dy), slot in (((0, -1), 8), ((-1, 0), 9), ((1, 0), 10), ((0, 1), 11)):
            if (x + dx, y + dy) in apron and y >= 2:
                cells[(x, y)].insert(1, G_("mud", slot))     # Blends.txt's strip of the mud on this square's edge
    # the fence line down x = 14 (a W edge): post-and-rail wings by the grid, then stock fence
    for y in range(3, ny):
        if y <= 4:
            cells[(14, y)].append(FU("rail_west" if y % 2 else "rail_west_np"))
        else:
            cells[(14, y)].append(FU("stock_west" if y % 2 else "stock_west_np"))
    cells[(14, 5)][-1] = FU("stock_strain_w")
    # east of it, the stubble field with round bales; black-wrapped bales by the gateway
    for x in range(14, nx):
        for y in range(4, ny):
            base = full(lambda i: G_("stubble_x", i))
            cells[(x, y)][0] = base
    for x in range(14, nx):
        cells[(x, 3)] = [full(lambda i: G_("margin", i)), FL("grass", "N")]
    for (x, y, k) in ((16, 7, "bale_straw_x"), (18, 6, "bale_straw_y"), (17, 10, "bale_straw_x"), (19, 12, "bale_straw_y")):
        cells[(x, y)].append(FU(k))
    for (x, y) in ((11, 7), (12, 7), (12, 8)):
        cells[(x, y)].append(FU("bale_black_y"))
    cells[(1, 3)].append(FU("fingerpost_EW"))
    cells[(1, 4)].append(FU("waymarker_yellow"))
    # a hedgerow tree (the tree agent's e_uk* sheets when they pass review; vanilla's red maple
    # stands in): on the square BEHIND the hedge - west of a west run, north of a north run - so the
    # hedge piece, a square nearer the viewer, is drawn after it and hides its trunk's foot whatever
    # the order of objects within a square
    big = {}
    try:
        tree = _sheet_tile(os.path.join(VANILLA, "e_redmapleJUMBOXL_1.png"), 2, 640, 768)
        big[(1, 9)] = [(tree, (63 - 318, 224 - 742))]
    except Exception as e:                                     # noqa: BLE001
        print("no tree:", e)
    img = draw_scene(cells, nx, ny, big)
    return img.crop((0, 380, img.width, img.height - 40))


def compare_sheet():
    """Each piece beside its nearest vanilla tile, at game scale and 2x."""
    rows = [
        ("field hedge tall: W, N, corner, end | vanilla tall hedge",
         [_sheet_tile(HEDGE_SHEET, 0 * STYLE_SLOTS + i) for i in (0, 2, 4, 7)] + [_van("vegetation_ornamental_01", i) for i in (0, 1)]),
        ("field hedge low | flailed | vanilla low hedge",
         [_sheet_tile(HEDGE_SHEET, 1 * STYLE_SLOTS + i) for i in (0, 2)] + [_sheet_tile(HEDGE_SHEET, 2 * STYLE_SLOTS + i) for i in (0, 2)] +
         [_van("vegetation_ornamental_01", i) for i in (4, 5)]),
        ("gappy | holly mix | hedge on a bank",
         [_sheet_tile(HEDGE_SHEET, 3 * STYLE_SLOTS + i) for i in (0, 2)] + [_sheet_tile(HEDGE_SHEET, 4 * STYLE_SLOTS + i) for i in (0, 2)] +
         [_sheet_tile(HEDGE_SHEET, 5 * STYLE_SLOTS + i) for i in (0, 2)]),
        ("angled field hedge: 45 x2, 2:1 x4 | vanilla's tall hedge",
         [_sheet_tile(DIAG_SHEET, i) for i in (0, 1, 2, 3, 6, 7)] + [_van("vegetation_ornamental_01", 0)]),
        ("hedge foot N: grass, nettles, cow parsley, bramble, ditch, rushes | vanilla grass tufts",
         [_sheet_tile(FLORA_SHEET, k * 4) for k in range(6)] + [_van("blends_grassoverlays_01", i) for i in (0, 24)]),
        ("stock fence W, N, strainer | post-and-rail W, N | vanilla wire fence",
         [_sheet_tile(FURN_SHEET, i) for i in (0, 2, 6)] + [_sheet_tile(FURN_SHEET, i) for i in (8, 10)] +
         [_van("fencing_01", i) for i in (16, 17)]),
        ("round bales: straw, black wrap | cattle grid | vanilla square bale, trough",
         [_sheet_tile(FURN_SHEET, i) for i in (16, 18, 20)] + [_van("vegetation_farm_01", 8), _van("location_farm_accesories_01", 24)]),
        ("waymarkers, fingerposts | our gate (countryside_uk_01) | vanilla tubular gate",
         [_sheet_tile(FURN_SHEET, i) for i in (24, 25, 27, 30)] + [_sheet_tile(sheet_file("countryside_uk_01.png"), 5)] +
         [_van("fixtures_doors_fences_01", i) for i in (113,)]),
    ]
    W_ = 8 * 128
    img = Image.new("RGBA", (W_, len(rows) * 230), (88, 104, 66, 255))
    d = ImageDraw.Draw(img)
    for r, (label, tiles) in enumerate(rows):
        d.text((4, r * 230 + 2), label, fill=(255, 255, 0, 255))
        for k, t in enumerate(tiles[:8]):
            img.alpha_composite(Image.fromarray(t).crop((0, 46, 128, 256)), (k * 128, r * 230 + 18))
    return img


def ground_sheet():
    """Every floor set, 4 x 4 squares of its full tiles, with vanilla's nearest beside."""
    sets = [(n, [_sheet_tile(GROUND_SHEET, k * 16 + i) for i in (0, 5, 6, 7)]) for k, (n, _f) in enumerate(GROUND)]
    sets += [(f"twin-rut {ax} {off:+.2f}", [_sheet_tile(TRACK_SHEET, k * 16 + i) for i in (0, 5, 6, 7)])
             for k, (ax, off) in enumerate(TWIN) if ax == "x" and off in (-1.0, 0.0)]
    sets += [(n, [_sheet_tile(TRACK2_SHEET, k * 16 + i) for i in (0, 5, 6, 7)]) for k, (n, _f) in enumerate(TRACKS)]
    sets += [("vanilla tilled (floors_exterior_natural_01_16)", [_van("floors_exterior_natural_01", i) for i in (16, 17)]),
             ("vanilla hay floor (vegetation_farm_01_12)", [_van("vegetation_farm_01", i) for i in (12, 13)]),
             ("vanilla light gravel (blends_street_01_48)", [_van("blends_street_01", i) for i in (48, 53, 54, 55)]),
             ("our medium grass (blends_natural_uk_01_16)", [_sheet_tile("blends_natural_uk_01", 16 + i) for i in (0, 5, 6, 7)])]
    pics = [(n, F.patch(t, 3)) for n, t in sets]
    w, h = pics[0][1].size
    cols = 5
    rows = -(-len(pics) // cols)
    img = Image.new("RGBA", (cols * (w + 8), rows * (h + 22)), (40, 40, 40, 255))
    d = ImageDraw.Draw(img)
    for k, (n, p) in enumerate(pics):
        r, c = divmod(k, cols)
        img.alpha_composite(p, (c * (w + 8), r * (h + 22) + 16))
        d.text((c * (w + 8) + 4, r * (h + 22) + 2), n, fill=(255, 255, 0, 255))
    return img


def previews():
    os.makedirs(PREVIEW, exist_ok=True)
    v = vignette()
    v.save(os.path.join(PREVIEW, "field_corner.png"))
    cx, cy = v.width // 2, v.height // 2
    v.crop((cx - 520, cy - 330, cx + 380, cy + 230)).resize((1800, 1120), Image.NEAREST).save(
        os.path.join(PREVIEW, "field_corner_2x.png"))
    c = compare_sheet()
    c.save(os.path.join(PREVIEW, "pieces_vs_vanilla.png"))
    c.resize((c.width * 2, c.height * 2), Image.NEAREST).save(os.path.join(PREVIEW, "pieces_vs_vanilla_2x.png"))
    ground_sheet().save(os.path.join(PREVIEW, "ground_vs_vanilla.png"))
    print("previews in", PREVIEW)


# ---- angled stock fence (diag_walls.CUTS), its own sheet after the others --------------------------------
# The straight stock fence (stock_fence) along each cut: the netting's wires and verticals and the two
# barbed strands along the line, drawn 2 px past the cut's ends so pieces meet; block a has a round
# post at the cut's middle, block b none; laid a and b square by square along a line the posts stand
# 2.8 m apart at 45 degrees, 2.2 m at 2:1 (the straight fence's: 2 m). Collision as diag_walls:
# invisible W, N, NW pieces with the straight fence's properties, laid by Build on the staircase.
DIAG_FENCE_SHEET = "countryside_fences_uk_02"


def stock_along(p0, p1, post: bool):
    s = Solid()
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = math.hypot(*d)
    u = d / L
    a, b = p0 - u * (2.0 / PX), p1 + u * (2.0 / PX)
    for z in (0.05, 0.13, 0.22, 0.32, 0.43, 0.56, 0.7, 0.82):
        s.line((*a, z), (*b, z), WIRE, r=0.005)
    # verticals evenly along the cut, about 0.3 m apart, none on its ends (no doubled one at a join)
    n = max(1, int(round(L / 0.3)))
    for t in (np.arange(n) + 0.5) / n * L:
        q = p0 + u * t
        s.line((*q, 0.05), (*q, 0.82), WIRE * 0.92, r=0.005)
    for z in (0.95, 1.07):
        s.line((*a, z), (*b, z), WIRE * 0.8, r=0.005)
        for t in np.arange(0.05, L, 0.12):
            q = p0 + u * t
            s.line((q[0] - 0.01, q[1] - 0.01, z - 0.012), (q[0] + 0.01, q[1] + 0.01, z + 0.012), WIRE * 0.7, r=0.005)
    if post:
        m = (p0 + p1) / 2
        _post_round(s, m[0], m[1], 1.12)
    out, dep = s.tile()

    def dist(wx, wy):
        if not post:
            return np.full(wx.shape, 9.0)
        m = (p0 + p1) / 2
        return np.hypot(wx - m[0], wy - m[1]) - 0.06
    ground_shadow(out, dist, alpha=90, soft=0.08)
    return out, dep


def build_diag_fence():
    import diag_walls as DW
    tiles, depths, out = [], [], {}
    for variant in (0, 1):
        for c, (a, b) in enumerate(DW.CUTS):
            t, dp = stock_along(a, b, post=variant == 0)
            tiles.append(t)
            depths.append(W.depth_tile(t, dp))
            out[(c, variant)] = t
        tiles += [None] * (16 - len(DW.CUTS))
        depths += [None] * (16 - len(DW.CUTS))
        for _k in range(3):
            tiles.append(invisible())
            depths.append(W.depth_tile(tiles[-1], np.full((F.TILE_H, F.TILE_W), np.nan)))
        tiles += [None] * 5
        depths += [None] * 5
    F.write_sheet(sheet_file(DIAG_FENCE_SHEET + ".png"), tiles)
    F.write_sheet(sheet_file("DEPTH_" + DIAG_FENCE_SHEET + ".png"), depths)
    slots = []
    for variant in "ab":
        slots += [{"props": [], "name": f"stock_{variant}_cut{c}"} for c in range(len(DW.CUTS))]
        slots += [None] * (16 - len(DW.CUTS))
        for like, role in (("fencing_01_16", "W"), ("fencing_01_17", "N"), ("fencing_01_18", "NW")):
            slots.append({"like": like, "name": f"stock_{variant}_invisible_{role}",
                          "drop": ["SnowTile", "BurntTile", "IsMoveAble", "PickUpLevel", "PickUpTool", "PickUpWeight",
                                   "PlaceTool", "MoveType", "CustomName", "GroupName", "Facing", "CanAttachAnimal"]})
        slots += [None] * 5
    json.dump(slots, open(sheet_file(DIAG_FENCE_SHEET + ".slots.json"), "w", encoding="utf-8"), indent=1)
    print("angled stock fence", len(tiles), "slots")
    return out


def diag_fence_preview():
    """A 45-degree run and a 2:1 run (a and b in turn) beside the straight stock fence, on pasture."""
    import diag_walls as DW
    P = {k: _sheet_tile(DIAG_FENCE_SHEET, k) for k in range(48)}
    FU = lambda name: _sheet_tile(FURN_SHEET, [n for n, _f in FURNITURE].index(name))
    G_ = lambda i: _sheet_tile(GROUND_SHEET, i)
    nx, ny = 16, 9
    cells = {(x, y): [G_((0, 5, 6, 7)[(3 * x + y) % 4])] for x in range(nx) for y in range(ny)}
    for k in range(5):                                       # 45 degrees, cut 0, a b a b a
        cells[(1 + k, 7 - k)].append(P[(k % 2) * 24 + 0])
    for k in range(3):                                       # 2:1 shallow: cuts 2 and 3 in turn, a and b by square
        cells[(6 + 2 * k, 7 - k)].append(P[0 + 2])
        cells[(7 + 2 * k, 7 - k)].append(P[24 + 3])
    for x in range(12, 16):                                  # the straight fence, north edges
        cells[(x, 2)].append(FU("stock_north" if x % 2 else "stock_north_np"))
    img = draw_scene(cells, nx, ny)
    img = img.crop((0, 560, img.width, img.height - 20))
    img.save(os.path.join(PREVIEW, "diag_stock_fence.png"))
    w, h = img.size
    img.crop((w // 4, h // 4, w // 4 + 900, h // 4 + 450)).resize((1800, 900), Image.NEAREST).save(
        os.path.join(PREVIEW, "diag_stock_fence_2x.png"))


def main() -> None:
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else \
        ["hedges", "ground", "flora", "tracks", "corners", "furniture", "slots", "preview"]
    if "hedges" in only:
        build_hedges()
    if "ground" in only:
        build_ground()
    if "flora" in only:
        build_flora()
    if "tracks" in only:
        build_tracks()
    if "corners" in only:
        build_corners()
    if "furniture" in only:
        build_furniture()
    if "slots" in only:
        write_slots()
    if "diagfence" in only:
        build_diag_fence()
        diag_fence_preview()
    if "preview" in only:
        previews()


if __name__ == "__main__":
    main()
