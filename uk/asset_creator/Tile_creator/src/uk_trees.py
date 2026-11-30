"""English trees in vanilla's tree layout: oak, ash, beech, horse chestnut, sycamore, weeping willow.

    python uk_trees.py [--only oak,ash] [--sizes n,j,xl,xxl] [--no-preview] [--lua <file>]
        -> build/sheets/other/e_uk<species>_1.png          normal: 8 x 3 frames of 128 x 256
           build/sheets/other/e_uk<species>JUMBO_1.png     jumbo:  8 x 2 frames of 384 x 512
           build/sheets/other/e_uk<species>JUMBOXL_1.png   XL:     8 x 3 frames of 640 x 768
           build/sheets/other/e_uk<species>JUMBOXXL_1.png  XXL:    8 x 3 frames of 896 x 1024
           (each with <sheet>.slots.json: the tile properties, vanilla's for the same slot)
           build/preview/trees/*.png

How vanilla's trees work (Build 42.21, read from the game's media and a Vineflower decompile):
- A tile is a tree when its tile definition has the property `tree` (1-8); the loader makes it
  IsoObjectType.tree and CellLoader an IsoTree: choppable (ISChopTreeCursor), "ChopTree" and
  "FallingTree" sounds, LOGS_PER_SIZE {1,1,2,3,4,5,6,8}, acorns if the sprite name has "oak",
  pine cones for "pine", holly berries for "holly". MoveWithWind + WindType (1-3) sway it
  (a vertex effect on the whole sprite: no frames). SnowTile names the sprite drawn under snow
  (ErosionIceQueen reads it from any tile).
- Seasons are erosion's (zombie.erosion.categories.NatureTrees): a hard-coded list of the 11
  vanilla species. A map's tree tile from one of their sheets is removed on load and remade as
  a bare base sprite plus one attached foliage sprite for the displayed season (spring, summer,
  late summer, autumn; bare in winter and late autumn), staggered per square. Big trees'
  cut-away trunk/treetop and stump (IsoTreeJumbo) are keyed by the same 11 names. A modded sheet
  is a working tree (chop, logs, sway, snow by SnowTile) but erosion never gives it leaves: the
  LUA below does that job for these sheets.

Layout (vanilla's, so the same code serves both): normal stage s 0-3: s bare, 4+s snow, 8+s spring,
12+s summer, 16+s late summer, 20+s autumn. JUMBO col c (0 small, 1 big): 2*k + c for k in
bare, snow, spring, summer, late summer, autumn. XL/XXL: 0 bare, 1 snow, 2-5 the seasons'
foliage, 6-11 the same as treetops (no trunk), 12-14 trunk (bare, snow, leafy), 15 burnt,
16 burnt under snow. Foliage frames carry the whole tree (branches in front of leaves),
drawn on top of the bare base.

How they are drawn. Built, not painted, as countryside.py's hedges: one connected skeleton, grown by
space colonisation from the trunk towards the crown (every branch out of a parent, pipe-model taper
with a collar at each fork, spurs and a haze of fine tips), drawn per pixel as shaded tubes (lit left,
streaked bark, no outline); leaf clumps (balls) at the twig ends inside a lumpy crown envelope,
each clump a dark core under a few hundred single leaves of the species' shape (oak lobed,
ash leaflet sprays, beech ovals, horse chestnut and sycamore palmate, willow strands), shaded
by the clump's and the crown's normals against light from the top left, drawn back to front at
2x and filtered down. 64 px a metre, up and across, as walls.PX. Colours: Geograph photos
(reference/found/trees: sources.json, measured.json; look only) set LEVEL (2/3) of the way from
vanilla's same-season foliage, at vanilla's brightness.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw

from sheet_paths import sheet_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.dirname(ROOT))
import acpaths  # noqa: E402

VANILLA = acpaths.TOOLS_TILES
PREVIEW = os.path.join(ROOT, "build", "preview", "trees")
LEVEL = 2 / 3
PX = 64.0                    # px a metre (walls.PX)
SS = 2                       # supersampling
LIGHT = np.array([-0.55, -0.50, 0.67])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
COS_E, SIN_E = math.cos(math.radians(30)), math.sin(math.radians(30))

# ---- sizes: frame, height (m), tree property, wind -------------------------------------------------------
FRAMES = {"n": (128, 256), "j": (384, 512), "xl": (640, 768), "xxl": (896, 1024)}
SUFFIX = {"n": "", "j": "JUMBO", "xl": "JUMBOXL", "xxl": "JUMBOXXL"}
HEIGHTS = {"n": [0.9, 1.6, 2.6, 3.5], "j": [5.0, 6.7], "xl": [11.0], "xxl": [15.2]}   # vanilla: 230 / 330 440 / 700 / 980 px
TREE_PROP = {"n": [1, 2, 3, 4], "j": [5, 6], "xl": [7], "xxl": [8]}
FOOT = 26                    # px from a frame's bottom to the trunk's foot (vanilla 20-32)


def mix(van, photo, level=LEVEL):
    """A colour LEVEL of the way from vanilla's to the photo's hue, at vanilla's brightness."""
    van, photo = np.asarray(van, float), np.asarray(photo, float)
    c = van + (photo - van) * level
    return np.clip(c * van.mean() / max(c.mean(), 1), 0, 255)


# vanilla's same-season foliage (dark, mid, light), measured: e_americanlinden / redmaple / riverbirch
VAN = {
    "spring": [(52, 74, 33), (100, 122, 60), (140, 162, 80)],
    "summer": [(40, 54, 33), (80, 106, 66), (130, 160, 108)],      # XL red maple / linden / birch
    "late": [(84, 79, 46), (121, 120, 66), (160, 150, 90)],
    "autumn": [(95, 55, 32), (148, 104, 56), (190, 160, 100)],
}
VAN_BARK = (78, 66, 60)      # vanilla trunks 53 45 44 .. 95 81 78


# vanilla's own tree greens (e_redmaple / americanlinden / riverbirch XL in leaf, measured): hue 87-107,
# saturation 0.32-0.41 in the mid tones (0.24-0.46 all), blue 57-90
GREEN_HUE = (86.0, 110.0)
GREEN_SAT = (0.30, 0.42)


def pal(season, photo, bright=1.0):
    """(dark, mid, light): hue and saturation LEVEL of the way from vanilla's to the photo's, held in
    vanilla's range for the greens; brightness vanilla's."""
    import colorsys
    out = []
    for v, ph in zip(VAN[season], photo):
        if season == "autumn":
            out.append(mix(v, ph) * bright)
            continue
        vh, vs, vv = colorsys.rgb_to_hsv(*(np.asarray(v, float) / 255))
        ph_, ps, _pv = colorsys.rgb_to_hsv(*(np.asarray(ph, float) / 255))
        h = (vh + (ph_ - vh) * LEVEL) * 360
        h = min(max(h, GREEN_HUE[0]), GREEN_HUE[1]) / 360
        sat = min(max(vs + (ps - vs) * LEVEL, GREEN_SAT[0]), GREEN_SAT[1])
        out.append(np.array(colorsys.hsv_to_rgb(h, sat, vv)) * 255 * bright)
    return out


# ---- species ---------------------------------------------------------------------------------------------
# habit: width / height, clear trunk (share of height), envelope (dome: flat-bottomed; egg; round),
# lumps, clump radius (share of crown radius), how full (share of clumps kept), limbs, their rise (deg),
# leaf shape and px, palettes per season (photo quartiles from measured.json and the literature),
# density per season, bark.
SPECIES = {
    "oak": dict(
        name="English oak", trop=-0.04, wh=1.35, hs=0.86, clear=0.17, shape="broad", fork_limbs=3, lumps=0.28, clump=0.30, full=0.78,
        limbs=5, rise=(18, 42), fork=0.36, leader=False, leaf="oak", leafpx=10.5, wind=3,
        pal=dict(spring=pal("spring", [(58, 72, 18), (112, 128, 42), (158, 170, 80)]),
                 summer=pal("summer", [(42, 53, 45), (59, 71, 61), (76, 88, 77)]),          # measured: a blue grey-green
                 late=pal("late", [(36, 46, 16), (70, 80, 32), (112, 118, 56)]),
                 autumn=pal("autumn", [(80, 58, 22), (128, 92, 40), (168, 132, 64)])),
        dens=dict(spring=0.70, summer=1.0, late=0.96, autumn=0.62), autumn_green=0.30,
        bark=np.array([70.0, 58.0, 47.0]), trunk=0.020),
    "oak_parkland": dict(
        name="Parkland oak", sheet="e_ukoak_parkland", sizes=("j", "xl", "xxl"), keep_wh=True,
        trop=0.02, wh=1.37, hs=1.0, clear=0.16, shape="park", lumps=0.08, clump=0.22, full=0.95, cover=1.3,
        fork_limbs=6, fork_el=(22, 55), limbs=6, rise=(25, 55), fork=0.30, leader=False, leaf="oak", leafpx=10.5,
        wind=3, trunk=0.036, twist=0.08,
        pal=dict(spring=pal("spring", [(40, 62, 10), (84, 112, 28), (140, 166, 72)], 1.04),
                 summer=pal("summer", [(21, 38, 4), (54, 76, 18), (107, 132, 55)], 1.06),     # the photo
                 late=pal("late", [(34, 46, 14), (68, 82, 30), (112, 122, 58)]),
                 autumn=pal("autumn", [(80, 58, 22), (128, 92, 40), (168, 132, 64)])),
        dens=dict(spring=0.72, summer=1.0, late=0.97, autumn=0.62), autumn_green=0.30,
        bark=np.array([58.0, 48.0, 40.0])),
    "ash": dict(
        name="Ash", shoots=1.6, lum=1.1, ndens=0.5, card=1.1, trop=0.3, wh=0.86, clear=0.20, shape="egg", lumps=0.26, clump=0.24, full=0.5, cover=0.65,
        limbs=6, rise=(45, 68), fork=0.5, leader=True, leaf="ash", leafpx=12.0, wind=3,
        pal=dict(spring=pal("spring", [(70, 86, 26), (124, 140, 54), (170, 180, 96)]),
                 summer=pal("summer", [(42, 50, 19), (73, 86, 39), (115, 126, 70)]),
                 late=pal("late", [(48, 56, 22), (88, 98, 44), (130, 138, 76)]),
                 autumn=pal("autumn", [(96, 98, 40), (146, 144, 66), (186, 178, 104)])),
        dens=dict(spring=0.38, summer=0.9, late=0.82, autumn=0.45), autumn_green=0.35,
        bark=np.array([84.0, 76.0, 66.0]), trunk=0.0165),
    "beech": dict(
        name="Beech", shoots=1.7, ndens=1.4, card=0.9, trop=0.22, wh=0.95, clear=0.10, shape="dome", lumps=0.14, clump=0.27, full=0.92,
        limbs=6, rise=(38, 60), fork=0.6, leader=True, leaf="oval", leafpx=9.5, wind=3,
        pal=dict(spring=pal("spring", [(70, 104, 20), (126, 164, 48), (176, 204, 96)]),
                 summer=pal("summer", [(28, 48, 16), (62, 88, 32), (112, 134, 62)]),
                 late=pal("late", [(44, 54, 18), (88, 98, 40), (140, 142, 72)]),
                 autumn=pal("autumn", [(112, 73, 33), (167, 118, 57), (206, 159, 86)])),
        dens=dict(spring=0.85, summer=1.0, late=0.98, autumn=0.80), autumn_green=0.06,
        bark=np.array([104.0, 101.0, 94.0]), trunk=0.0165),
    "horse_chestnut": dict(
        name="Horse chestnut", lum=0.82, card=1.8, ndens=1.25, trop=-0.05, wh=1.0, hs=0.96, clear=0.14, shape="bell", lumps=0.30, clump=0.30, full=1.0, cover=2.2,
        limbs=6, rise=(28, 50), fork=0.55, leader=True, leaf="hc", leafpx=16.0, wind=3, droop=0.28,
        pal=dict(spring=pal("spring", [(52, 80, 20), (100, 136, 44), (150, 182, 86)]),
                 summer=pal("summer", [(26, 46, 18), (56, 82, 34), (102, 130, 64)]),
                 late=pal("late", [(58, 56, 22), (104, 98, 46), (152, 142, 82)]),
                 autumn=pal("autumn", [(118, 66, 26), (170, 108, 46), (206, 156, 74)])),
        dens=dict(spring=0.92, summer=1.0, late=0.95, autumn=0.62), autumn_green=0.10, candles=True,
        bark=np.array([62.0, 50.0, 42.0]), trunk=0.018),
    "sycamore": dict(
        name="Sycamore", shoots=1.6, lum=0.8, ndens=1.25, card=1.45, trop=0.15, wh=0.94, clear=0.22, shape="round", lumps=0.20, clump=0.28, full=0.92, cover=1.4,
        limbs=5, rise=(36, 58), fork=0.5, leader=True, leaf="palm", leafpx=14.0, wind=3,
        pal=dict(spring=pal("spring", [(60, 84, 22), (112, 140, 50), (160, 182, 92)]),
                 summer=pal("summer", [(26, 42, 30), (50, 72, 52), (92, 116, 88)]),       # darker, bluer than beech
                 late=pal("late", [(38, 50, 18), (80, 98, 40), (134, 146, 76)]),
                 autumn=pal("autumn", [(104, 88, 36), (150, 128, 58), (186, 168, 96)])),
        dens=dict(spring=0.85, summer=1.0, late=0.97, autumn=0.58), autumn_green=0.25, tarspot=True,
        bark=np.array([78.0, 68.0, 58.0]), trunk=0.0165),
    "willow": dict(
        name="Weeping willow", ndens=1.6, trop=0.25, wh=1.3, hs=0.82, clear=0.30, shape="weep", lumps=0.18, clump=0.20, full=0.85,
        limbs=5, rise=(52, 72), fork=0.4, leader=False, leaf="willow", leafpx=9.0, wind=2,
        pal=dict(spring=pal("spring", [(104, 120, 52), (146, 162, 84), (186, 196, 124)], 1.03),
                 summer=pal("summer", [(48, 62, 30), (90, 108, 62), (140, 156, 104)]),
                 late=pal("late", [(60, 70, 34), (104, 116, 64), (150, 160, 104)]),
                 autumn=pal("autumn", [(128, 116, 46), (170, 160, 70), (206, 196, 112)])),
        dens=dict(spring=0.80, summer=1.0, late=1.0, autumn=0.66), autumn_green=0.30,
        bark=np.array([70.0, 60.0, 48.0]), trunk=0.017, twig=np.array([104.0, 98.0, 62.0])),
}
SEASONS = ["spring", "summer", "late", "autumn"]
SNOW = np.array([232.0, 238.0, 242.0])


def _h(*a) -> int:
    """A seed that is the same every run (str hash() is not)."""
    return zlib.crc32(repr(a).encode())


# ---- leaf shapes (unit, along +x) ------------------------------------------------------------------------
def _ellipse(a, b, n=9, off=0.0):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[np.cos(t) * a + off, np.sin(t) * b]


def _shape(kind):
    """A leaf as a list of polygons (unit size, pointing +x)."""
    if kind == "oval":
        return [_ellipse(1.0, 0.58)]
    if kind == "oak":
        t = np.linspace(0, 2 * math.pi, 14, endpoint=False)
        r = 1 + 0.16 * np.cos(6 * t)
        return [np.c_[np.cos(t) * r, np.sin(t) * r * 0.62]]
    if kind == "palm":
        t = np.linspace(0, 2 * math.pi, 20, endpoint=False)
        r = 0.62 + 0.38 * np.abs(np.cos(2.5 * t)) ** 1.6
        return [np.c_[np.cos(t) * r, np.sin(t) * r * 0.9]]
    if kind == "hc":        # 7 leaflets in a hand
        out = []
        for a, ln in zip(np.radians([-75, -48, -22, 0, 22, 48, 75]), [0.55, 0.78, 0.95, 1.0, 0.95, 0.78, 0.55]):
            e = _ellipse(ln * 0.5, 0.16 * ln + 0.04, 8, off=ln * 0.5)
            c, s = math.cos(a), math.sin(a)
            out.append(e @ np.array([[c, s], [-s, c]]))
        return out
    if kind == "ash":       # a spray of leaflets on a stalk
        out = []
        for k, x in enumerate(np.linspace(-0.8, 0.9, 5)):
            for side in (-1, 1) if k < 4 else (0,):
                e = _ellipse(0.34, 0.12, 7)
                a = side * math.radians(55)
                c, s = math.cos(a), math.sin(a)
                out.append(e @ np.array([[c, s], [-s, c]]) + [x + 0.3 * abs(side) * 0.6, side * 0.22])
        return out
    if kind == "willow":
        return [_ellipse(1.0, 0.16, 8)]
    raise KeyError(kind)


SHAPES = {k: _shape(k) for k in ("oval", "oak", "palm", "hc", "ash", "willow")}


# ---- the tree in metres ----------------------------------------------------------------------------------
class Tree:
    """Skeleton segments and leaf clumps for one species at one height (metres; x, y on the ground, z up)."""

    def __init__(self, sp: str, height: float, max_w: float, seed: int, stage: float = 1.0, widen: float = 1.0):
        self.sp, self.s = sp, SPECIES[sp]
        s = self.s
        r = np.random.default_rng(seed)
        self.r = r
        self.H = height
        self.stage = stage                                  # 0 sapling .. 1 grown (fewer, finer parts)
        self.clear = height * (s["clear"] * (0.6 + 0.4 * stage) if stage >= 0.5 else 0.42)   # a sapling: a stem
        crown_h = height - self.clear
        self.R = min(height * s["wh"] / 2 * widen, max_w / 2) * (1.0 if stage >= 0.5 else 0.75)   # crown radius across
        self.C = crown_h / 2                                # half height
        self.zc = self.clear + self.C
        if s["shape"] == "weep":
            self.zc = self.clear + crown_h * 0.62
            self.C = crown_h * 0.42
        if s["shape"] == "park":                            # the skirt reaches 0.13 H at the sides
            self.zc = height * 0.60
            self.C = height * 0.39
        self.bumps = [(self._unit(r), r.uniform(0.5, 1.0) * s["lumps"]) for _ in range(9)]
        self.segs = []                                      # (p0, p1, r0, r1, part)
        self.clumps = []                                    # (centre, radius)
        self.strands = []                                   # willow: polylines
        self._grow()

    @staticmethod
    def _unit(r):
        v = r.normal(size=3)
        return v / np.linalg.norm(v)

    def env(self, d):
        """The crown's radius along unit direction d from (0, 0, zc), in units of the ellipsoid."""
        k = 1.0
        for b, a in self.bumps:
            k += a * math.exp(-(1 - float(np.dot(d, b))) * 6) - a * 0.25
        sh = self.s["shape"]
        if sh == "dome" and d[2] < 0:
            k *= 1 - 0.35 * (-d[2]) ** 1.5                   # flat-bottomed
        if sh == "egg" and d[2] > 0:
            k *= 1 + 0.10 * d[2]
        if sh in ("broad", "flat") and d[2] > 0.3:
            k *= 1 - (0.12 if sh == "broad" else 0.34) * (d[2] - 0.3)   # a flat, spreading top
        if sh == "bell" and d[2] < 0.1:
            k *= 1 + 0.30 * min(-d[2] + 0.1, 0.7)          # skirts, wider low down
        if sh == "park":
            if d[2] > 0.45:
                k *= 1 - 0.18 * (d[2] - 0.45)               # slightly flattened top
            if d[2] < 0:
                k *= 1 + 0.25 * (-d[2]) * (1 - abs(d[2]))   # the skirt: out and down at the sides
        if sh == "dome" and -0.6 < d[2] < -0.1:
            k *= 1 + 0.12                                   # a low, flat skirt
        return k

    def point(self, d, f):
        """The point f of the way out along d to the envelope."""
        k = self.env(d) * f
        return np.array([d[0] * self.R * k, d[1] * self.R * k, self.zc + d[2] * self.C * k])

    def _seg(self, a, b, r0, r1, part, ta=None, tb=None):
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = b - a
        self.segs.append((a, b, r0, r1, part, t if ta is None else ta, t if tb is None else tb))

    def _poly(self, pts, r0, r1, part):
        """A polyline, its joints' tangents averaged so the strip bends smoothly."""
        pts = [np.asarray(p, float) for p in pts]
        n = len(pts) - 1
        tan = [pts[min(i + 1, n)] - pts[max(i - 1, 0)] for i in range(n + 1)]
        for i in range(n):
            self._seg(pts[i], pts[i + 1], r0 + (r1 - r0) * i / n, r0 + (r1 - r0) * (i + 1) / n, part, tan[i], tan[i + 1])

    def _grow(self):
        """One connected skeleton: the trunk, then space colonisation from it towards the leaf clumps
        (Runions et al. 2007): every branch grows out of a parent, curving towards the crown it fills.
        Radii by the pipe model (a parent's r^2.4 is its children's sum: about 0.75 a fork), scaled so the
        trunk is as wide against the crown as vanilla's, with a collar where a branch leaves its parent."""
        s, r, H = self.s, self.r, self.H
        rt = max(H * s.get("trunk", 0.017) * (0.6 + 0.4 * self.stage), 0.025)
        self.rt = rt
        self._clump_points()
        D = max(0.10, min(self.R, self.C) * 0.07)           # growth step (m)
        self.D = D
        # the trunk: a gently swaying chain of nodes to where the crown takes over
        top = self.clear + (H - self.clear) * (0.75 if s["leader"] else s["fork"] * 0.35)
        n_tr = max(4, int(top / D))
        lean = r.normal(0, 0.02, 2)
        sway = np.cumsum(r.normal(0, 0.15 * D, (n_tr + 1, 2)), 0) * 0.5
        P = [np.array([lean[0] * z + sway[i, 0] * (i > 0), lean[1] * z + sway[i, 1] * (i > 0), z])
             for i, z in enumerate(np.linspace(0, top, n_tr + 1))]
        par = [-1] + list(range(n_tr))
        n_trunk = len(P)
        # attractors: each clump's centre and a few points through it, the twigs' ends
        att = []
        for c, rad in self.clumps:
            att.append(c)
            for _ in range(5 if self.stage > 0.3 else 2):
                att.append(c + self._unit(r) * rad * r.uniform(0.3, 0.9))
        n_att = int(np.clip(650 * s.get("shoots", 1.0) * self.stage ** 0.7 * (self.R * self.C) / (4.9 * 4.5), 25, 1600))
        view = np.array([0.7071, 0.7071, 0.0])
        for _ in range(n_att):                             # and the crown's volume, thickest near its skin;
            q = self.point(self._unit(r), r.uniform(0.2, 1.0) ** 0.4)
            q = q - view * float(q @ view) * 0.3            # a little flattened towards the eye: fewer crossings
            att.append(q)
        if s["shape"] == "weep":
            att = [q for q in att if q[2] > self.zc - self.C * 0.4]
        att = np.array(att)
        trop = np.array([0, 0, s.get("trop", 0.1)])
        if s.get("fork_limbs"):
            nf = s["fork_limbs"] if self.stage > 0.5 else 2
            az0 = r.uniform(0, 2 * math.pi)
            seeds = []
            for kf in range(nf):
                az = az0 + 2 * math.pi * kf / nf + r.normal(0, 0.3)
                el = math.radians(r.uniform(*s.get("fork_el", (28, 48))))
                dvec = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
                tw = r.normal(0, s.get("twist", 0.25), 3)
                prev = n_trunk - 1 - (kf % max(1, min(n_trunk // 3, 4)))      # forks spread along the trunk's top
                for st in range(1, int(self.R * (0.42 if nf > 3 else 0.5) / D) + 1):
                    dvec = dvec + np.cross(dvec, [0, 0, 1]) * tw[0] * 0.15 + [0, 0, tw[1] * 0.05]   # twisting
                    dvec /= np.linalg.norm(dvec)
                    q = P[prev] + dvec * D
                    rel = (q - [0, 0, self.zc]) / np.array([self.R, self.R, self.C])
                    if st > 3 and rel[2] > -0.3 and np.linalg.norm(rel) > 0.8 * self.env(rel / (np.linalg.norm(rel) + 1e-9)):
                        break
                    P.append(q)
                    par.append(prev)
                    prev = len(P) - 1
                    seeds.append(prev)
            self._seeded = set(seeds) | set(range(max(1, n_trunk - 4), n_trunk))
        else:
            self._seeded = set()
        di, dk = max(self.R, self.C) * 0.6 + 0.8, D * 1.5
        from scipy.spatial import cKDTree
        # limbs leave the trunk at a few heights only (and its top): a hierarchy, not a brush
        nl = max(2, int(round(s["limbs"] * 2 * (0.5 + 0.5 * self.stage))))
        in_crown = [i for i in range(n_trunk) if P[i][2] > self.clear * 0.75]
        pick = set(in_crown[:: max(1, len(in_crown) // nl)]) | {n_trunk - 1}
        if self._seeded:
            pick = set(self._seeded) | {n_trunk - 1}                           # the oak grows on from its limbs only
        grow_from = np.array([i in pick for i in range(len(P))])
        ch = {}
        for i_, p_ in enumerate(par):
            if p_ >= 0:
                ch.setdefault(p_, []).append(i_)
        for _it in range(400):
            if len(att) == 0:
                break
            Pa = np.array(P)
            elig = np.nonzero(grow_from)[0]
            kd = cKDTree(Pa[elig])
            dist, ii = kd.query(att, distance_upper_bound=di)
            ok = np.isfinite(dist)
            if not ok.any():
                break
            acc = {}
            for a_i in np.nonzero(ok)[0]:
                n_i = int(elig[ii[a_i]])
                v = att[a_i] - Pa[n_i]
                acc.setdefault(n_i, np.zeros(3))
                acc[n_i] += v / (np.linalg.norm(v) + 1e-9)
            new = 0
            kd_all = cKDTree(Pa)
            for n_i, v in acc.items():
                v = v / (np.linalg.norm(v) + 1e-9) + trop
                if par[n_i] >= 0 and grow_from[par[n_i]] and n_i >= n_trunk:   # momentum: gentle curves, no loops
                    prev = (Pa[n_i] - Pa[par[n_i]]) / D
                    v = 0.5 * prev + 0.5 * v / (np.linalg.norm(v) + 1e-9)
                if n_i < n_trunk:                            # leaving the trunk: 30-60 degrees, not a T
                    v = v / (np.linalg.norm(v) + 1e-9) + np.array([0, 0, 0.9])
                v = v / (np.linalg.norm(v) + 1e-9)
                if s["shape"] != "weep" and not s.get("droop"):
                    v[2] = max(v[2], -0.3)
                nv = np.linalg.norm(v)
                if nv < 0.3:
                    continue
                q = Pa[n_i] + v / nv * D
                if par[n_i] >= 0 and n_i >= n_trunk:          # no sharp turns: curls and loops
                    prev = Pa[n_i] - Pa[par[n_i]]
                    if float(np.dot(prev, q - Pa[n_i])) < 0.15 * D * np.linalg.norm(prev):
                        continue
                near_ = [j for j in kd_all.query_ball_point(q, D * 0.55) if j not in (n_i, par[n_i])]
                if near_:
                    continue                                 # self-avoidance: no limb through another
                rel = (q - [0, 0, self.zc]) / np.array([self.R, self.R, self.C])
                nr_ = np.linalg.norm(rel)
                if rel[2] > -0.2 and nr_ > self.env(rel / nr_) * 1.02:
                    continue                                 # never out past the crown: no arcs over it
                if any(np.linalg.norm(q - P[c_]) < D * 0.5 for c_ in ch.get(n_i, ())):
                    continue                                 # the same child again
                ch.setdefault(n_i, []).append(len(P))
                P.append(q)
                par.append(n_i)
                grow_from = np.append(grow_from, True)
                new += 1
            if new == 0:
                break
            kd2 = cKDTree(np.array(P))
            near, _ = kd2.query(att)
            att = att[near > dk]
        P = np.array(P)
        par = np.array(par)
        n = len(P)
        kids = [[] for _ in range(n)]
        for i in range(1, n):
            kids[par[i]].append(i)
        if s.get("droop"):                                  # outer limbs droop at their tips
            hr = np.hypot(P[:, 0], P[:, 1]) / self.R
            P[n_trunk:, 2] -= s["droop"] * self.R * np.clip(hr[n_trunk:], 0, 1.2) ** 2.5
            P[n_trunk:, 2] = np.maximum(P[n_trunk:, 2], self.clear * 0.85)   # never below the crown's base
            self.clumps = [(np.r_[c[:2], max(c[2] - s["droop"] * self.R * min(math.hypot(c[0], c[1]) / self.R, 1.2) ** 2.5,
                                              self.clear + r_)], r_) for c, r_ in self.clumps]
        # smooth the chains (not the root nor the trunk's foot): curves, not segments
        for _ in range(4):
            Q = P.copy()
            for i in range(2, n):
                if len(kids[i]) == 1 and i >= 2:
                    Q[i] = 0.5 * P[i] + 0.25 * (P[par[i]] + P[kids[i][0]])
            P = Q
        # the pipe model, from the tips in
        tip = 0.28 / PX
        rp = np.full(n, tip)
        for i in range(n - 1, -1, -1):
            if kids[i]:
                rp[i] = sum(rp[k] ** 2.1 for k in kids[i]) ** (1 / 2.1)
        k = rt * 1.05 / max(rp[1], 1e-6)                   # the trunk's foot as wide as set; it thins up through its limbs
        rad = rp * k
        # the finest: thinner than the pipe model gives, so they haze out at the crown edge
        depth_tip = np.zeros(n)
        for i in range(n - 1, 0, -1):
            depth_tip[par[i]] = max(depth_tip[par[i]], depth_tip[i] + 1)
        rad = np.where(depth_tip < 3, np.minimum(rad, tip * (1 + depth_tip * 0.8)), rad)
        # and along each chain: thinning on towards its farthest tip, not a wire of one width
        rad = rad * (0.45 + 0.55 * np.tanh(depth_tip / 9.0))
        for i in range(n_trunk):                           # the trunk's flare at the foot
            z = P[i][2]
            floor = rt * max(0.25, 0.95 - 0.75 * z / max(P[n_trunk - 1][2], 0.1))        # the trunk tapers up
            rad[i] = min(max(rad[i], floor), rt * 1.05) * (1 + 0.7 * max(0, 1 - z / 0.8) ** 2.2)   # a skirt over the bottom 0.8 m
        self.P, self.par, self.kids, self.rad, self.n_trunk = P, par, kids, rad, n_trunk
        self.n_skel = len(self.segs)                        # segs before this are none; the skeleton's come next
        for i in range(1, n):
            p_ = par[i]
            r1 = rad[i]
            r0 = rad[p_] if len(kids[p_]) == 1 else min(rad[p_], r1 * 1.3)    # a collar at a fork
            kind = "trunk" if i < n_trunk else ("limb" if r1 > 1.4 / PX else ("twig" if r1 > 0.55 / PX else "fine"))
            self._seg(P[p_], P[i], r0, r1, kind)
        # spurs along the limbs, as vanilla's: short, pointed, leaving outwards and up
        for i in range(n_trunk, n):
            if len(kids[i]) == 1 and r.random() < 0.5 and rad[i] < rt * 0.5:
                d0 = P[i] - P[par[i]]
                d0 /= np.linalg.norm(d0) + 1e-9
                side = np.cross(d0, self._unit(r))
                side /= np.linalg.norm(side) + 1e-9
                d = d0 * 0.6 + side * 0.7 + [0, 0, 0.25]
                d /= np.linalg.norm(d)
                L = D * r.uniform(0.5, 1.3)
                m = P[i] + d * L * 0.5 + d0 * L * 0.12
                self._poly([P[i], m, P[i] + d * L + d0 * L * 0.25], min(rad[i] * 0.6, 1.0 / PX), 0.0, "fine" if rad[i] < 1.2 / PX else "twig")
        tips = [i for i in range(n_trunk, n) if not kids[i]]
        for i in tips:                                      # each tip forks into two fine shoots, joined, tapering
            d0 = P[i] - P[par[i]]
            d0 /= np.linalg.norm(d0) + 1e-9
            side = np.cross(d0, self._unit(r))
            side /= np.linalg.norm(side) + 1e-9
            for sg in (1, -1):
                d = d0 + side * sg * r.uniform(0.35, 0.7) + [0, 0, 0.12]
                d /= np.linalg.norm(d)
                L = D * r.uniform(0.6, 1.1)
                self._poly([P[i], P[i] + d * L * 0.5 + d0 * L * 0.08, P[i] + d * L], tip, 0.0, "fine")
        if self.stage > 0.5:                                # 5 thin roots splaying out over the ground
            for a in np.linspace(0, 2 * math.pi, 6, endpoint=False) + r.uniform(0, 0.6, 6):
                d = np.array([math.cos(a), math.sin(a), 0])
                sd = np.array([-d[1], d[0], 0]) * r.uniform(-0.25, 0.25)
                L = rt * r.uniform(0.7, 1.2)             # out of the skirt, curving down into the ground
                self._poly([d * rt * 0.55 + [0, 0, 0.75], d * rt * 1.05 + [0, 0, 0.32],
                            d * (rt * 1.35 + L * 0.5) + sd * L * 0.5 + [0, 0, 0.06],
                            d * (rt * 1.35 + L) + sd * L + [0, 0, -0.04]],
                           rt * 0.55, rt * 0.10, "root")
        self.tips = tips
        if s["shape"] == "weep":
            self._weep()

    def _clump_points(self):
        s, r = self.s, self.r
        rc = self.R * s["clump"] * (1.25 - 0.25 * self.stage) * 1.15
        target = int(4.2 * (self.R * self.C * 2.4) / (rc * rc) * s["full"]) + 3
        pts = []
        tries = 0
        while len(pts) < target and tries < target * 60:
            tries += 1
            d = self._unit(r)
            if s["shape"] == "weep" and d[2] < -0.2:
                continue
            if d[2] < -0.86 and s["shape"] != "park":
                continue
            f = r.uniform(0.55, 0.97) ** 0.6
            c = self.point(d, f)
            if s["shape"] == "park":
                side = abs(c[0] - c[1]) / (1.414 * self.R)      # the screen's left and right
                if c[2] < self.H * (0.42 - 0.26 * side ** 2):
                    continue                                 # in front of the trunk the skirt stays high
            rad = rc * r.uniform(0.75, 1.15)
            if any(np.linalg.norm(c - p) < 0.95 * (rad + q) * 0.55 for p, q in pts):
                continue
            pts.append((c, rad))
        self.clumps = pts

    def _weep(self):
        """Willow: strands hanging from the skeleton's upper tips nearly to the ground."""
        r = self.r
        up = [i for i in self.tips if self.P[i][2] > self.zc - self.C * 0.3]
        n = int(380 * (self.R / 5.5) ** 1.2 * (0.4 + 0.6 * self.stage)) + 16
        for k in range(n):
            if not up:
                break
            i = up[k % len(up)] if k < len(up) else up[int(r.integers(len(up)))]
            a = self.P[i]
            out = np.array([a[0], a[1], 0])
            out = out / (np.linalg.norm(out) + 1e-6)
            z_end = max(a[2] - (a[2] - 0.3) * r.uniform(0.35, 1.0) ** 0.6, 0.25)   # ragged lengths
            reach = self.R * r.uniform(0.08, 0.22)
            sw = r.normal(0, 0.04, 2)
            pts = [a]
            for f in np.linspace(0, 1, 10)[1:]:
                q = a + out * reach * math.sin(min(f * 2.2, 1) * math.pi * 0.5) + np.r_[sw * f, 0]
                q = q.copy()
                q[2] = a[2] + 0.12 * math.sin(min(f * 3, 1) * math.pi) + (z_end - a[2]) * f ** 1.6   # arch, then hang
                pts.append(q)
            self.strands.append(pts)
            self._poly(pts, 0.010, 0.0, "strand")


# ---- projection and drawing --------------------------------------------------------------------------------
def proj(p, cx, by):
    """Metres to supersampled px in a frame (cx, by: the foot's px), and depth (larger is nearer)."""
    p = np.asarray(p, float)
    x = cx + (p[..., 0] - p[..., 1]) * PX * 0.7071 * SS
    y = by + ((p[..., 0] + p[..., 1]) * PX * 0.3536 - p[..., 2] * PX) * SS
    depth = (p[..., 0] + p[..., 1]) * 0.7071 * COS_E + p[..., 2] * SIN_E
    return x, y, depth


def to_screen_normal(n):
    """A world normal in screen axes (x right, y down, z out of the screen)."""
    n = np.asarray(n, float)
    xs = (n[..., 0] - n[..., 1]) * 0.7071
    ys = (n[..., 0] + n[..., 1]) * 0.7071 * SIN_E - n[..., 2] * COS_E
    zs = (n[..., 0] + n[..., 1]) * 0.7071 * COS_E + n[..., 2] * SIN_E
    return np.stack([xs, ys, zs], -1)


def ramp(cols, t):
    """Tone t (0 gap .. 1 lit) through dark, mid, light (and a deeper gap below dark)."""
    gap = cols[0] * 0.42
    stops = [gap, cols[0], cols[1], cols[2], cols[2] * 1.08 + 8]
    xs = [0.0, 0.22, 0.52, 0.84, 1.0]
    t = np.clip(t, 0, 1)
    out = np.stack([np.interp(t, xs, [c[i] for c in stops]) for i in range(3)], -1)
    return np.clip(out, 0, 255)


def render(tree: Tree, frame, season=None, snow=False, part="all", burnt=False, seed=0):
    """One frame: the tree bare (season None) or in leaf; part all / treetop / trunk."""
    s = tree.s
    fw, fh = frame
    W, Hh = fw * SS, fh * SS
    cx, by = W / 2, (fh - FOOT) * SS
    rng = np.random.default_rng(seed)
    img = Image.new("RGBA", (W, Hh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    items = []                         # (depth, order, kind, payload)

    bark = np.asarray(s["bark"], float)
    if burnt:
        bark = np.array([36.0, 32.0, 30.0])
    twigc = np.asarray(s.get("twig", bark), float) if not burnt else bark
    CUT = 1.2                          # a felled tree's stump (m)
    tubes = []
    for (a, b, r0, r1, kind, ta, tb) in tree.segs:
        if part == "trunk":            # the stump: the trunk and buttresses below the cut
            if kind != "trunk" or min(a[2], b[2]) >= CUT:
                continue
            if max(a[2], b[2]) > CUT:
                f = (CUT - a[2]) / (b[2] - a[2])
                b = a + (b - a) * f
                r1 = r0 + (r1 - r0) * f
        if part == "treetop" and kind == "trunk" and max(a[2], b[2]) <= CUT:
            continue                   # the treetop carries the trunk down to the cut
        if part == "treetop" and kind == "trunk" and min(a[2], b[2]) < CUT:
            f = (CUT - a[2]) / (b[2] - a[2])
            a = a + (b - a) * f
            r0 = r0 + (r1 - r0) * f
        if season is not None and kind == "strand":
            continue                   # the leaves draw the strand
        if season is not None and kind == "fine" and rng.random() < 0.55:
            continue                   # some fine twigs poke out of the leaves at the edge
        tubes.append((a, b, r0, r1, kind))
    if burnt:                          # a charred, splintered stump: no limbs, nothing floating
        tubes = []
        top = 0.9 + 0.5 * rng.random()
        for (a, b, r0, r1, kind, ta, tb) in tree.segs:
            if kind == "trunk" and min(a[2], b[2]) < top:
                if max(a[2], b[2]) > top:
                    f = (top - a[2]) / (b[2] - a[2])
                    b, r1 = a + (b - a) * f, r0 + (r1 - r0) * f
                tubes.append((a, b, r0, r1, "trunk"))
        rt = tree.rt
        for k in range(5):             # splinters off the broken top
            ang = 2 * math.pi * k / 5 + rng.uniform(0, 1)
            o = np.array([math.cos(ang) * rt * 0.55, math.sin(ang) * rt * 0.55, top - 0.02])
            e = o + np.array([math.cos(ang) * rt * 0.3, math.sin(ang) * rt * 0.3, rng.uniform(0.2, 0.55)])
            tubes.append((o, e, rt * 0.32, 0.0, "trunk"))
    if season == "autumn" and part not in ("treetop", "trunk") and not burnt:
        fl = []
        _fallen(tree, fl, cx, by, rng)
        for _d, _o, _k, pay in fl:
            for poly, col in pay:
                dr.polygon(poly, fill=col)
    layer = raster_tubes(tubes, W, Hh, cx, by, bark, twigc, tree.sp, snow, burnt)
    img.alpha_composite(layer)
    dr = ImageDraw.Draw(img)
    if part == "trunk" and not burnt:  # the sawn face: pale wood, rings, a bark rim
        zs = tree.P[:tree.n_trunk, 2]
        rc = float(np.interp(CUT, zs, tree.rad[:tree.n_trunk])) * PX * SS * 1.05
        ctr = tree.P[int(np.argmin(np.abs(zs - CUT)))]
        x, y, _ = proj([ctr[0], ctr[1], CUT], cx, by)
        for k_, (f, col) in enumerate([(1.0, tuple(int(v) for v in bark * 0.8)), (0.86, (184, 160, 120)),
                                       (0.6, (166, 140, 102)), (0.35, (178, 152, 112)), (0.12, (150, 124, 88))]):
            if snow and k_ == 1:
                col = tuple(int(v) for v in SNOW)
            if snow and k_ > 1:
                continue
            dr.ellipse([x - rc * f, y - rc * f * 0.5, x + rc * f, y + rc * f * 0.5], fill=col + (255,))
    if season is not None and not burnt and part != "trunk":
        _leaves(tree, season, items, cx, by, rng)
    items.sort(key=lambda t: (t[0], t[1]))
    for depth, _o, kind, pay in items:
        if kind == "poly":
            for poly, col in pay:
                dr.polygon(poly, fill=col)
    small = img.resize((fw, fh), Image.BOX)
    a = np.asarray(small).copy()
    al = a[..., 3].astype(float)
    a[..., 3] = np.where(al < 24, 0, np.clip((al - 24) * 255 / 150, 0, 255)).astype(np.uint8)   # crisp edges, as vanilla
    return Image.fromarray(a)


# ---- bark: branches as shaded tubes, per pixel (no outline: the edge is the tube turning away) -------
_TEX: dict = {}
BARK_KIND = {   # (streak length px, streak width px, tone variation, line strength, line width, plates)
    "oak": (16, 2.2, 0.16, 0.55, 0.22, False), "oak_parkland": (16, 2.6, 0.18, 0.6, 0.24, False), "ash": (18, 1.6, 0.10, 0.42, 0.16, False),
    "beech": (6, 8, 0.05, 0.10, 0.10, False), "horse_chestnut": (7, 4.0, 0.14, 0.35, 0.18, True),
    "sycamore": (6, 4.5, 0.12, 0.28, 0.16, True), "willow": (20, 1.8, 0.16, 0.6, 0.24, False)}


def bark_tex(sp):
    """A field (along x across, 512 x 128 px) in standard units: the bark's grain, streaked along the branch."""
    if sp in _TEX:
        return _TEX[sp]
    from scipy import ndimage
    ln, wd = BARK_KIND[sp][:2]
    r = np.random.default_rng(_h("bark", sp))
    t = ndimage.gaussian_filter(r.normal(size=(512, 128)), (ln * SS / 2, wd * SS / 2), mode="wrap")
    t = (t - t.mean()) / (t.std() + 1e-9)
    _TEX[sp] = t
    return t


def raster_tubes(tubes, W, H, cx, by, bark, twigc, sp, snow, burnt):
    """The skeleton as an RGBA layer: each segment a tapered tube, lit from the top left, its bark
    streaked along it, the nearest tube winning where they cross (a depth buffer)."""
    col = np.zeros((H, W, 3))
    cov = np.zeros((H, W))
    zb = np.full((H, W), -1e9)
    tex = bark_tex(sp)
    ln, wd, amp, line, lw, plates = BARK_KIND[sp]
    for (a, b, r0, r1, kind) in tubes:
        xa, ya, da = proj(a, cx, by)
        xb, yb, db = proj(b, cx, by)
        ra, rb = r0 * PX * SS, r1 * PX * SS
        R = max(ra, rb) * 1.2 + 2
        x0, x1 = int(max(min(xa, xb) - R, 0)), int(min(max(xa, xb) + R + 1, W))
        y0, y1 = int(max(min(ya, yb) - R, 0)), int(min(max(ya, yb) + R + 1, H))
        if x1 <= x0 or y1 <= y0:
            continue
        Y, X = np.mgrid[y0:y1, x0:x1].astype(float) + 0.5
        dx, dy = xb - xa, yb - ya
        L2 = dx * dx + dy * dy + 1e-9
        L = math.sqrt(L2)
        t = np.clip(((X - xa) * dx + (Y - ya) * dy) / L2, 0, 1)
        px, py = xa + t * dx, ya + t * dy
        nx, ny = -dy / L, dx / L
        if nx > 0 or (nx == 0 and ny > 0):
            nx, ny = -nx, -ny                                # n: to the screen's left, the lit side
        lat = (X - px) * nx + (Y - py) * ny
        dist = np.hypot(X - px, Y - py)
        along = (X * dx + Y * dy) / L
        rr = ra + (rb - ra) * t
        if kind in ("trunk", "limb"):                         # an irregular taper
            ph = (a[0] * 7 + a[1] * 13) % 6.28
            rr = rr * (1 + 0.07 * np.sin(along / SS * 0.11 + ph) + 0.05 * np.sin(along / SS * 0.37 + 2 * ph))
        thin = 0.32 * SS if kind == "fine" else 0.5 * SS
        cap = None
        if snow and kind != "fine" and abs(dx) > 0.3 * abs(dy) + 1e-6:      # a cap of snow on top
            ph2 = (a[0] * 11 + a[1] * 5) % 6.28
            cap = np.maximum(ra + (rb - ra) * t, thin) * 0.55 + 1.3 * SS
            cap = cap * (np.sin(along / SS * 0.09 + ph2) > -0.55)
        fade = np.clip(rr / thin, 0.5, 1)                    # the finest tips fade, not stop
        rr = np.maximum(rr, thin)
        above = (Y - py) < 0
        if cap is not None:
            rr_c = np.where(above, rr + cap, rr)
            c = np.clip(rr_c - dist + 0.5, 0, 1) * fade
        else:
            c = np.clip(rr - dist + 0.5, 0, 1) * fade        # 1 px of anti-aliasing (at SS)
        m = c > 0
        if not m.any():
            continue
        u = np.clip(lat / np.maximum(rr, 1e-6), -1, 1)
        nz = np.sqrt(np.clip(1 - u * u, 0, 1))
        lam = LIGHT[0] * nx * u + LIGHT[1] * ny * u + LIGHT[2] * nz
        shade = 0.18 + 0.82 * np.clip(lam, 0, 1) ** 1.1
        depth = da + (db - da) * t + nz * rr / (PX * SS) * 0.7
        base = bark if kind in ("trunk", "limb") else twigc * 0.66
        cc = base[None, None, :] * (0.40 + 0.85 * shade)[..., None]
        cc = cc + np.array([6.0, 2.0, -4.0]) * shade[..., None]           # warm light, cool shade
        if kind in ("trunk", "limb") and rr.max() > 1.6 * SS and not burnt:
            ia = (np.floor(along) % 512).astype(int)
            ic = (np.floor(lat + (a[0] * 31 + a[1] * 17) % 64 + 64) % 128).astype(int)
            tv = tex[ia, ic]
            tv2 = tex[(ia + 211) % 512, (ic + 57) % 128]
            g = 1 + amp * np.tanh(tv2)
            g = g - line * np.exp(-(tv / lw) ** 2) * (0.6 + 0.4 * nz)     # thin dark streaks, fading at the edge
            g = g + line * 0.35 * np.exp(-((tv - 0.5) / lw) ** 2) * np.clip(lam, 0, 1)   # their lit ridges
            if plates:
                g = g * np.where(tv2 > 1.0, 1.08, 1.0)       # lighter plates
            cc = cc * g[..., None]
        if burnt:
            cc = cc * (1 + 0.25 * np.sin(along * 0.7 + lat * 1.3))[..., None]   # charred, cracked
        if cap is not None:
            up = -(ny * u)                                    # the tube's normal, screen up
            sm = np.clip((up - 0.25) * 4, 0, 1)
            sm = np.where(above & (dist > rr - 0.5), 1.0, sm * (dist > rr * 0.2))
            snowc = SNOW[None, None, :] * (0.86 + 0.14 * np.clip(-u * nx, 0, 1))[..., None]
            cc = cc * (1 - sm[..., None]) + snowc * sm[..., None]
        sub = (slice(y0, y1), slice(x0, x1))
        nearer = m & (depth > zb[sub])
        cz = np.where(nearer, c, 0)[..., None]
        col[sub] = col[sub] * (1 - cz) + cc * cz
        cov[sub] = np.maximum(cov[sub], np.where(nearer, c, 0))
        zb[sub] = np.where(nearer & (c > 0.5), depth, zb[sub])
    out = np.zeros((H, W, 4), np.uint8)
    cv = np.clip(cov, 0, 1)
    out[..., :3] = np.clip(col / np.maximum(cv, 1e-3)[..., None] * (cv > 0)[..., None], 0, 255).astype(np.uint8)
    out[..., 3] = (cv * 255).astype(np.uint8)
    return Image.fromarray(out)


def _snorm(p, t, cx, by):
    """The screen normal (to the lit left) of a branch at p going along t."""
    x0, y0, _ = proj(p, cx, by)
    x1, y1, _ = proj(np.asarray(p) + np.asarray(t) * 0.01 / (np.linalg.norm(t) + 1e-9), cx, by)
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) + 1e-9
    nx, ny = -dy / L, dx / L
    if nx > 0 or (nx == 0 and ny > 0):
        nx, ny = -nx, -ny
    return nx, ny


def _draw_seg(dr, pay, base, s, snow, rng):
    xa, ya, xb, yb, ra, rb, kind, (nax, nay), (nbx, nby) = pay
    ra, rb = max(ra, 0.5 * SS), max(rb, 0.4 * SS)
    dx, dy = xb - xa, yb - ya
    nx, ny = (nax + nbx) / 2, (nay + nby) / 2

    def quad(o0, o1, w0, w1):
        return [(xa + nax * (o0 + w0), ya + nay * (o0 + w0)), (xb + nbx * (o1 + w1), yb + nby * (o1 + w1)),
                (xb + nbx * (o1 - w1), yb + nby * (o1 - w1)), (xa + nax * (o0 - w0), ya + nay * (o0 - w0))]
    dark = tuple(int(v) for v in base * 0.62) + (255,)
    mid = tuple(int(v) for v in base) + (255,)
    lit = tuple(int(min(255, v * 1.28 + 6)) for v in base) + (255,)
    dr.polygon(quad(0, 0, ra, rb), fill=dark)
    dr.ellipse([xb - rb, yb - rb, xb + rb, yb + rb], fill=dark)
    if ra > 1.2 * SS:
        dr.polygon(quad(ra * 0.2, rb * 0.2, ra * 0.62, rb * 0.62), fill=mid)
        dr.polygon(quad(ra * 0.5, rb * 0.5, ra * 0.3, rb * 0.3), fill=lit)
        if kind == "trunk" and s.get("fissure", 0) > 0 and ra > 3 * SS:
            for _ in range(int(ra / SS * 0.9 * s["fissure"])):
                o = rng.uniform(-0.85, 0.85)
                t0, t1 = sorted(rng.uniform(0, 1, 2))
                p0 = (xa + dx * t0 + nx * ra * o, ya + dy * t0 + ny * ra * o)
                p1 = (xa + dx * t1 + nx * rb * o, ya + dy * t1 + ny * rb * o)
                dr.line([p0, p1], fill=tuple(int(v) for v in base * 0.5) + (255,), width=max(1, int(SS * 0.8)))
        if kind == "trunk" and s.get("fissure", 0) == 0 and ra > 3 * SS:    # beech: smooth, a few rings
            for _ in range(int(ra / SS * 0.3)):
                t = rng.uniform(0, 1)
                p = (xa + dx * t, ya + dy * t)
                dr.line([(p[0] + nx * ra * 0.8, p[1] + ny * ra * 0.8 - 1), (p[0] - nx * ra * 0.3, p[1] - ny * ra * 0.3)],
                        fill=tuple(int(v) for v in base * 0.8) + (255,), width=SS)
    else:
        dr.polygon(quad(ra * 0.35, rb * 0.35, ra * 0.5, rb * 0.5), fill=mid)
    if snow and abs(dx) > abs(dy) * 0.25:
        w = max(SS * 0.8, min(ra, 3 * SS) * 0.7)
        up = -1 if ny < 0 else 1
        oy = -(ra * 0.8) if True else 0
        dr.line([(xa, ya + oy), (xb, yb - rb * 0.8)], fill=tuple(int(v) for v in SNOW) + (255,), width=max(1, int(w)))


def _leaf_polys(shape, x, y, size, ang, col, lit_col, sq=1.0):
    c, s_ = math.cos(ang), math.sin(ang)
    rot = np.array([[c, s_], [-s_, c]])
    out = []
    for poly in SHAPES[shape]:
        p = poly @ rot * size
        p[:, 1] *= sq
        out.append(([(x + u, y + v) for u, v in p], col))
    if lit_col is not None:
        for poly in SHAPES[shape]:
            p = (poly * 0.62) @ rot * size + [-0.22 * size, -0.28 * size]
            p[:, 1] *= sq
            out.append(([(x + u, y + v) for u, v in p], lit_col))
    return out


def _leaves(tree, season, items, cx, by, rng):
    s = tree.s
    cols = s["pal"][season]
    dens = s["dens"][season]
    lp = s["leafpx"] * SS
    shape = s["leaf"]
    centre = np.array([0, 0, tree.zc])
    acols = None
    if season == "autumn":
        g = s["pal"]["late"]
        acols = (cols, g)
    tones = (0.30, 0.58, 0.86)                              # 2-3 hard tones a leaf, as vanilla's
    for ci, (c, rad) in enumerate(tree.clumps):
        crng = np.random.default_rng(_h(tree.sp, ci, round(float(c[0]), 3)))
        if season == "spring" and dens < 0.6 and crng.random() > 0.35 + 0.65 * dens:
            continue                                        # late leafers: some pads not yet out
        x, y, d = proj(c, cx, by)
        rp = rad * PX * SS
        PAD = 0.55                                          # a pad: flat, lit on top, dark beneath
        # its dark core: the near-black inside a crown that shows through its gaps (L about 30)
        core = tuple(int(v) for v in np.clip(cols[0] * 0.52, 16, 60)) + (255,)
        if dens > 0.8:
            cr, crv = rp * 0.46, rp * 0.46 * PAD * 1.25
            items.append((d - rad * 0.2, 1, "poly", [([(x + cr * math.cos(t), y + crv * math.sin(t) + crv * 0.25)
                                                       for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)], core)]))
        n = int((rp / (lp * 0.5)) ** 2 * 3.0 * s.get("cover", 1.0) * dens) + 6
        v = crng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        ns = to_screen_normal(v)
        keep = ns[:, 2] > -0.15
        v, ns = v[keep], ns[keep]
        f = crng.uniform(0.55, 1.0, len(v)) ** 0.5
        off = v * (rad * f)[:, None]
        off[:, 2] *= PAD
        pts = c + off
        px, py, pd = proj(pts, cx, by)
        lam = ns @ LIGHT
        # mostly from the pad's top and underside; a little from the light's side
        tone = 0.50 + 0.42 * v[:, 2] + 0.16 * lam + crng.normal(0, 0.07, len(v)) - 0.25 * (1 - f) / 0.3
        for k in range(len(v)):
            if dens < 1 and crng.random() > dens ** 0.6:
                continue
            t = float(tone[k])
            q = tones[0] if t < 0.42 else (tones[1] if t < 0.70 else tones[2])
            if acols is not None:
                pc = acols[1] if crng.random() < s["autumn_green"] else acols[0]
                col = ramp(pc, q) * crng.uniform(0.9, 1.07, 3) ** 0.5
            else:
                pc = cols
                col = ramp(cols, q)
            if s.get("tarspot") and season in ("late", "autumn") and crng.random() < 0.08:
                col = col * 0.45
            fill = tuple(int(u) for u in np.clip(col, 0, 255)) + (255,)
            lit = None
            if q > 0.5:                                      # a hard lit facet on the upper half
                lit = tuple(int(u) for u in np.clip(ramp(pc, q + 0.2), 0, 255)) + (255,)
            ang = crng.uniform(0, 2 * math.pi)
            size = lp * crng.uniform(0.85, 1.15) * 0.5
            if shape == "willow":
                ang = math.pi / 2 + crng.normal(0, 0.35)
            items.append((float(pd[k]), 2, "poly", _leaf_polys(shape, float(px[k]), float(py[k]), size, ang, fill, lit)))
        if s.get("candles") and season == "spring" and v[:, 2].max() > 0:
            for k in np.nonzero(v[:, 2] > 0.55)[0][: max(1, int(rp / (lp * 1.6)))]:
                xx, yy = float(px[k]), float(py[k])
                h, w = lp * 0.85, lp * 0.24
                items.append((float(pd[k]) + 0.01, 3, "poly",
                              [([(xx - w, yy), (xx, yy - h), (xx + w, yy)], (238, 232, 214, 255)),
                               ([(xx - w * 0.3, yy - h * 0.2), (xx, yy - h * 0.8), (xx + w * 0.5, yy - h * 0.25)],
                                (250, 248, 238, 255))]))
    for si, strand in enumerate(tree.strands):
        crng = np.random.default_rng(1000 + si)
        if crng.random() > 0.3 + 0.7 * dens:
            continue
        pts = np.array(strand)
        L = sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1))
        m = int(L * PX * SS / (lp * 0.3) * dens) + 2
        for k in range(m):
            f = (k + crng.random()) / m
            i = min(int(f * (len(pts) - 1)), len(pts) - 2)
            q = pts[i] + (pts[i + 1] - pts[i]) * (f * (len(pts) - 1) - i)
            q = q + crng.normal(0, 0.06, 3)
            x, y, d = proj(q, cx, by)
            cn = (q - centre) / np.array([tree.R, tree.R, tree.C])
            cn /= (np.linalg.norm(cn) + 1e-6)
            big = float(np.dot(to_screen_normal(cn), LIGHT))
            t = 0.50 + 0.32 * big - 0.10 * f + crng.normal(0, 0.08)
            pc = cols if season != "autumn" or crng.random() > s["autumn_green"] else s["pal"]["late"]
            col = tuple(int(u) for u in ramp(pc, t)) + (255,)
            lit = tuple(int(u) for u in ramp(pc, t + 0.25)) + (255,) if t > 0.55 else None
            ang = math.pi / 2 + crng.normal(0, 0.3)
            items.append((float(d), 2, "poly", _leaf_polys("willow", float(x), float(y), lp * 0.5 * crng.uniform(0.8, 1.1), ang, col, lit)))


def _fallen(tree, items, cx, by, rng):
    s = tree.s
    cols = s["pal"]["autumn"]
    n = int(14 * tree.R) + 4
    lp = s["leafpx"] * SS * 0.42
    for _ in range(n):
        a, rr = rng.uniform(0, 2 * math.pi), tree.R * 0.85 * math.sqrt(rng.uniform(0.05, 1))
        p = [rr * math.cos(a), rr * math.sin(a), 0]
        x, y, d = proj(p, cx, by)
        col = tuple(int(u) for u in ramp(cols, rng.uniform(0.15, 0.6))) + (255,)
        items.append((-99, 0, "poly", _leaf_polys("oval" if s["leaf"] != "willow" else "willow", float(x), float(y),
                                                     lp, rng.uniform(0, math.pi), col, None, sq=0.5)))


# ---- sheets ---------------------------------------------------------------------------------------------------
def sheet_name(sp, size):
    stem = SPECIES[sp].get("sheet", f"e_uk{sp.replace('_', '')}")
    return f"{stem}{SUFFIX[size]}_1"


# ---- the map: vegetation colours and the tiles their rules lay -------------------------------------------
# Building_types' trees.py and hedgerows.py paint a tree's colour on the vegetation bitmap; register.py
# writes the Rules.txt rule that lays one of its tiles there (a leafy frame, so WorldEd shows the tree;
# in game the season Lua sets it back to its bare base and hangs the season's leaves on it). R 250 down
# by size, G 40 up by species, B 0: R >= 64, G < 60, B 0 keeps them trees.py's "a tree colour".
RULE_SIZES = ("n", "j", "xl", "xxl")
RULE_TILES = {"n": (14, 15), "j": (7,), "xl": (3,), "xxl": (3,)}     # summer: stage 2-3, the big jumbo, the tree


def rule_colour(sp: str, size: str) -> tuple:
    return (250 - RULE_SIZES.index(size), 40 + list(SPECIES).index(sp), 0)


def rule_table() -> list:
    """[(species, size, colour, [tile names])] for every sheet this file makes."""
    return [(sp, size, rule_colour(sp, size), [f"{sheet_name(sp, size)}_{i}" for i in RULE_TILES[size]])
            for sp in SPECIES for size in RULE_SIZES if size in SPECIES[sp].get("sizes", FRAMES)]


def sheets() -> list:
    """Every tree sheet, in the order pack.py gives them tileset ids."""
    return [sheet_name(sp, size) for sp in SPECIES for size in RULE_SIZES if size in SPECIES[sp].get("sizes", FRAMES)]


def props(sp, size, slot, sheet):
    s = SPECIES[sp]
    if size == "n":
        st = slot % 4
        p = [["BlocksPlacement", ""], ["MaterialType", "Wood_Solid"], ["MoveWithWind", ""], ["WindType", "1"],
             ["tree", str(TREE_PROP["n"][st])], ["vegitation", ""]]
        if slot < 4:
            p.append(["SnowTile", f"{sheet}_{slot + 4}"])
        return p
    if size == "j":
        col = slot % 2
        p = [["MaterialType", "Wood_Solid"], ["MoveWithWind", ""], ["WindType", "2"], ["tree", str(TREE_PROP["j"][col])]]
        if slot < 2:
            p.append(["SnowTile", f"{sheet}_{slot + 2}"])
        return p
    p = [["BlocksPlacement", ""], ["BurntTile", f"{sheet}_15"], ["HitByCar", ""], ["MaterialType", "Wood_Solid"],
         ["MoveWithWind", ""], ["StopCar", ""], ["WindType", str(s["wind"])], ["solid", ""], ["tree", str(TREE_PROP[size][0])]]
    if slot == 0:
        p.append(["SnowTile", f"{sheet}_1"])
    if slot == 12:
        p.append(["SnowTile", f"{sheet}_13"])
    if slot == 15:
        p.append(["SnowTile", f"{sheet}_16"])
    return p


def make_trees(sp, size):
    fw, fh = FRAMES[size]
    trees = []
    for k, h in enumerate(HEIGHTS[size]):
        stage = 1.0 if size != "n" else [0.1, 0.35, 0.7, 1.0][k]
        max_w = fw * {"n": 0.92, "j": 0.78, "xl": 0.76, "xxl": 0.68}[size] / PX   # vanilla XL 0.79 of its frame, normal 0.96
        h = min(h * SPECIES[sp].get("hs", 1.0), (fh - FOOT - 64) / PX / 1.12)   # room for the crown's lumps
        if SPECIES[sp].get("keep_wh"):
            max_w = fw * 0.78 / PX                          # the broadest crown that still fits the frame
            h = min(h, max_w / SPECIES[sp]["wh"])
        trees.append(Tree(sp, h, max_w, seed=_h(sp, size, k), stage=stage, widen=1.7 if (size == "n" and k == 3) else 1.0))
    return trees


def build_sheet(sp, size):
    fw, fh = FRAMES[size]
    sheet = sheet_name(sp, size)
    trees = make_trees(sp, size)
    frames = {}
    if size == "n":
        for st, t in enumerate(trees):
            frames[st] = render(t, (fw, fh), None, seed=st)
            frames[4 + st] = render(t, (fw, fh), None, snow=True, seed=st)
            for k, se in enumerate(SEASONS):
                frames[8 + 4 * k + st] = render(t, (fw, fh), se, seed=st)
        rows = 3
    elif size == "j":
        for c, t in enumerate(trees):
            frames[c] = render(t, (fw, fh), None, seed=c)
            frames[2 + c] = render(t, (fw, fh), None, snow=True, seed=c)
            for k, se in enumerate(SEASONS):
                frames[4 + 2 * k + c] = render(t, (fw, fh), se, seed=c)
        rows = 2
    else:
        t = trees[0]
        frames[0] = render(t, (fw, fh), None)
        frames[1] = render(t, (fw, fh), None, snow=True)
        frames[6] = render(t, (fw, fh), None, part="treetop")
        frames[7] = render(t, (fw, fh), None, snow=True, part="treetop")
        for k, se in enumerate(SEASONS):
            frames[2 + k] = render(t, (fw, fh), se)
            frames[8 + k] = render(t, (fw, fh), se, part="treetop")
        frames[12] = render(t, (fw, fh), None, part="trunk")
        frames[13] = render(t, (fw, fh), None, snow=True, part="trunk")
        frames[14] = render(t, (fw, fh), "summer", part="trunk")
        frames[15] = render(t, (fw, fh), None, burnt=True, part="trunk")
        frames[16] = render(t, (fw, fh), None, burnt=True, snow=True, part="trunk")
        rows = 3
    img = Image.new("RGBA", (8 * fw, rows * fh), (0, 0, 0, 0))
    for i, fr in frames.items():
        img.paste(fr, ((i % 8) * fw, (i // 8) * fh))
    img.save(sheet_file(sheet + ".png"))
    slots = [{"props": props(sp, size, i, sheet), "frame": [fw, fh]} if i in frames else None for i in range(8 * rows)]
    json.dump(slots, open(sheet_file(sheet + ".slots.json"), "w"))
    print("wrote", sheet, img.size)
    return img


# ---- the season Lua (for the map's mod; not installed by this script) --------------------------------------
LUA = r'''-- KnoxMapUK trees: seasonal foliage for the e_uk* tree sheets (uk_trees.py).
-- Vanilla's erosion (NatureTrees) only dresses its own 11 species; this does the same for ours:
-- the map places any frame of a tree, it is set back to its bare base, and it gets the foliage of the
-- season shown. API used, all in vanilla's own Lua: getErosion():getSeasons() with getSeason,
-- getSeasonDay, getSeasonDays (client/erosion/debug/DebugDemoTime.lua); obj:clearAttachedAnimSprite()
-- (shared/Moveables/ISMoveableSpriteProps.lua); obj:AttachExistingAnim(getSprite(name), 0, 0, false,
-- 0, false, 0) (server/ClientCommands.lua, ISShovelGround.lua).
local KIND = {}   -- sheet -> "n" | "j" | "x"
for _, sp in ipairs({"oak", "oak_parkland", "ash", "beech", "horsechestnut", "sycamore", "willow"}) do
    KIND["e_uk" .. sp .. "_1"] = "n"; KIND["e_uk" .. sp .. "JUMBO_1"] = "j"
    KIND["e_uk" .. sp .. "JUMBOXL_1"] = "x"; KIND["e_uk" .. sp .. "JUMBOXXL_1"] = "x"
end
-- ErosionCategory.currentSeason for trees: shown 0 bare, 1 spring, 2 summer, 3 late summer, 4 autumn.
-- {first half, second half, split}; ErosionSeason 3 (SUMMER2) is not set by NatureTrees (vanilla
-- would show it bare); here it is late summer.
local DISP = { [1] = {1, 1, false}, [2] = {2, 3, true}, [3] = {3, 3, false}, [4] = {4, 0, true}, [5] = {0, 0, false} }
local PREV = { [5] = 4, [1] = 5, [2] = 1, [3] = 2, [4] = 3 }
local function shown(sq)
    local es = getErosion():getSeasons()
    local season, day, days = es:getSeason(), es:getSeasonDay(), es:getSeasonDays()
    local magic = ((sq:getX() * 7919 + sq:getY() * 104729) % 1000) / 1000
    local half = days / 2
    local cur = DISP[season] or DISP[2]
    if cur[3] and day >= half + half * magic then return cur[2] end
    if (cur[3] and day >= half * magic) or (not cur[3] and day >= days * magic) then return cur[1] end
    local p = DISP[PREV[season] or 2]
    if p[3] then return p[2] end
    return p[1]
end
local function child(kind, idx, d)
    if kind == "n" then return (d + 1) * 4 + idx % 4 end
    if kind == "j" then return (d + 1) * 2 + idx % 2 end
    return d + 1
end
local function dress(obj)
    local spr = obj:getSprite(); local name = spr and spr:getName()
    if not name then return false end
    local sheet, idx = name:match("^(.*)_(%d+)$")
    local kind = sheet and KIND[sheet]
    if not kind then return false end
    idx = tonumber(idx)
    if kind == "x" and idx > 5 then return false end    -- stumps, burnt: leave alone
    local base = (kind == "n" and idx % 4) or (kind == "j" and idx % 2) or 0
    if base ~= idx then obj:setSprite(getSprite(sheet .. "_" .. base)); idx = base end
    local d = shown(obj:getSquare())
    obj:clearAttachedAnimSprite()
    if d > 0 then
        obj:AttachExistingAnim(getSprite(sheet .. "_" .. child(kind, idx, d)), 0, 0, false, 0, false, 0)
    end
    return true
end
-- loaded trees by square ("x,y,z"), not a weak-keyed table (Kahlua): a square gone from the cell
-- (its chunk unloaded) is dropped on the next pass, and re-dressed when it loads again
local trees = {}
local function dressSquare(sq)
    local objs = sq:getObjects(); local found = false
    for i = 0, objs:size() - 1 do
        local o = objs:get(i)
        if instanceof(o, "IsoTree") and dress(o) then found = true end
    end
    return found
end
Events.LoadGridsquare.Add(function(sq)
    if dressSquare(sq) then trees[sq:getX() .. "," .. sq:getY() .. "," .. sq:getZ()] = true end
end)
Events.EveryDays.Add(function()
    local cell = getCell()
    for key in pairs(trees) do
        local x, y, z = key:match("^(%-?%d+),(%-?%d+),(%-?%d+)$")
        local sq = cell and cell:getGridSquare(tonumber(x), tonumber(y), tonumber(z))
        if not sq or not dressSquare(sq) then trees[key] = nil end
    end
end)
'''


# ---- previews ----------------------------------------------------------------------------------------------
def frame_of(sheet_png, idx, fw, fh):
    im = Image.open(sheet_png).convert("RGBA")
    return im.crop(((idx % 8) * fw, (idx // 8) * fh, (idx % 8 + 1) * fw, (idx // 8 + 1) * fh))


def vanilla_frame(name, idx, size):
    fw, fh = FRAMES[size]
    return frame_of(os.path.join(VANILLA, name + ".png"), idx, fw, fh)


def bg(w, h, col=(146, 158, 132)):
    return Image.new("RGBA", (w, h), col + (255,))


def label(img, xy, text, col=(20, 20, 20)):
    ImageDraw.Draw(img).text(xy, text, fill=col + (255,))


def preview_compare(species):
    """Each species' XL, JUMBO and normal summer beside vanilla's (red maple, linden)."""
    os.makedirs(PREVIEW, exist_ok=True)
    cols = [("vanilla red maple", lambda s: vanilla_frame(f"e_redmaple{SUFFIX[s]}_1", {"n": 15, "j": 7, "xl": 3, "xxl": 3}[s], s)),
            ("vanilla linden", lambda s: vanilla_frame(f"e_americanlinden{SUFFIX[s]}_1", {"n": 15, "j": 7, "xl": 3, "xxl": 3}[s], s))]
    for sp in species:
        cols.append((SPECIES[sp]["name"], lambda s, sp=sp: frame_of(sheet_file(sheet_name(sp, s) + ".png"),
                                                                    {"n": 15, "j": 7, "xl": 3, "xxl": 3}[s], *FRAMES[s]), sp))
    allcols = cols
    for size in ("xxl", "xl", "j", "n"):
        fw, fh = FRAMES[size]
        cols = [c[:2] for c in allcols if len(c) == 2 or size in SPECIES[c[2]].get("sizes", FRAMES)]
        out = bg(fw * len(cols), fh + 16)
        for k, (name, fn) in enumerate(cols):
            out.alpha_composite(fn(size), (k * fw, 16))
            label(out, (k * fw + 4, 2), name)
        out.convert("RGB").save(os.path.join(PREVIEW, f"compare_{size}.png"))


def preview_slots(species):
    """The small stages (normal sheet: bare 0-3, in leaf 12-15) and the XL's stump, burnt and treetop slots."""
    rows = [("vanilla", "van:redmaple")] + [(SPECIES[sp]["name"], sp) for sp in species if "n" in SPECIES[sp].get("sizes", FRAMES)]
    out = bg(128 * 8 + 120, 256 * len(rows))
    for r_, (name, sp) in enumerate(rows):
        png = os.path.join(VANILLA, "e_redmaple_1.png") if sp.startswith("van:") else sheet_file(sheet_name(sp, "n") + ".png")
        label(out, (4, r_ * 256 + 120), name)
        for k, idx in enumerate([0, 1, 2, 3, 12, 13, 14, 15]):
            out.alpha_composite(frame_of(png, idx, 128, 256), (120 + k * 128, r_ * 256))
    out.convert("RGB").save(os.path.join(PREVIEW, "stages_n.png"))
    fw, fh = FRAMES["xl"]
    rows = [("vanilla", None)] + [(SPECIES[sp]["name"], sp) for sp in species]
    sc = 0.5
    out = bg(int(fw * sc) * 7 + 120, int(fh * sc) * len(rows))
    for r_, (name, sp) in enumerate(rows):
        png = os.path.join(VANILLA, "e_redmapleJUMBOXL_1.png") if sp is None else sheet_file(sheet_name(sp, "xl") + ".png")
        label(out, (4, r_ * int(fh * sc) + 150), name)
        for k, idx in enumerate([9, 12, 13, 14, 15, 16, 6]):
            fr = frame_of(png, idx, fw, fh).resize((int(fw * sc), int(fh * sc)), Image.LANCZOS)
            out.alpha_composite(fr, (120 + k * int(fw * sc), r_ * int(fh * sc)))
    out.convert("RGB").save(os.path.join(PREVIEW, "slots_xl.png"))


def preview_seasons(species):
    names = ["bare", "snow", "spring", "summer", "late summer", "autumn"]
    fw, fh = FRAMES["xl"]
    rows = [("vanilla red maple", f"e_redmapleJUMBOXL_1", VANILLA)] + [(SPECIES[sp]["name"], sheet_name(sp, "xl"), None) for sp in species]
    sc = 0.5
    W, Hc = int(fw * sc), int(fh * sc)
    out = bg(W * 6 + 120, Hc * len(rows) + 16)
    for k, n in enumerate(names):
        label(out, (120 + k * W + 4, 2), n)
    for r, (name, sheet, van) in enumerate(rows):
        png = os.path.join(VANILLA, sheet + ".png") if van else sheet_file(sheet + ".png")
        label(out, (4, 16 + r * Hc + Hc // 2), name)
        for k in range(6):
            fr = frame_of(png, k, fw, fh).resize((W, Hc), Image.LANCZOS)
            out.alpha_composite(fr, (120 + k * W, 16 + r * Hc))
    out.convert("RGB").save(os.path.join(PREVIEW, "seasons_xl.png"))
    # normal and jumbo seasons for each species: stage 3 / big col
    fw, fh = FRAMES["j"]
    out = bg(fw * 6 + 120, fh * len(rows) // 2 + 16)
    for r, (name, sheet, van) in enumerate(rows):
        sheet = sheet.replace("JUMBOXL", "JUMBO")
        png = os.path.join(VANILLA, sheet + ".png") if van else sheet_file(sheet + ".png")
        label(out, (4, 16 + r * fh // 2 + fh // 4), name)
        for k in range(6):
            fr = frame_of(png, 2 * k + 1, fw, fh).resize((fw // 2, fh // 2), Image.LANCZOS)
            out.alpha_composite(fr, (120 + k * fw // 2, 16 + r * fh // 2))
    out.convert("RGB").save(os.path.join(PREVIEW, "seasons_jumbo.png"))


def _tile(name):
    sheet, idx = name.rsplit("_", 1)
    for p in (os.path.join(VANILLA, sheet + ".png"), sheet_file(sheet + ".png")):
        if os.path.exists(p):
            return frame_of(p, int(idx), 128, 256)
    raise FileNotFoundError(name)


def _tree_sprite(sp, size, idx_base, season_k):
    """A whole tree as the game draws it: base + foliage child (season_k: 0 bare, 1-4 SEASONS)."""
    fw, fh = FRAMES[size]
    if sp.startswith("van:"):
        png = os.path.join(VANILLA, f"e_{sp[4:]}{SUFFIX[size]}_1.png")
    else:
        png = sheet_file(sheet_name(sp, size) + ".png")
    base = frame_of(png, idx_base, fw, fh)
    if season_k:
        ch = {"n": (season_k + 1) * 4 + idx_base, "j": (season_k + 1) * 2 + idx_base, "xl": season_k + 1, "xxl": season_k + 1}[size]
        base.alpha_composite(frame_of(png, ch, fw, fh))
    return base


def preview_vignette(season_k=2, tag="summer"):
    """A town street with trees and a field edge with hedgerow oaks, at game scale (1:1 2x tiles)."""
    N = 22
    W, H = N * 128 + 256, N * 64 + 900
    ox, oy = W // 2, 820
    img = bg(W, H, (40, 44, 36))
    grass, dark = _tile("blends_natural_01_32"), _tile("blends_natural_01_16")
    try:
        road, pave = _tile("blends_street_uk_02_0"), _tile("blends_street_uk_01_0")
    except FileNotFoundError:
        road, pave = _tile("blends_street_01_80"), _tile("blends_street_01_96")

    ground = {}
    for i in range(N):
        for j in range(N):
            t = grass
            if 3 <= j <= 5:
                t = road
            elif j in (2, 6):
                t = pave
            elif j >= 12:
                t = dark
            ground[(i, j)] = t

    def at(i, j):
        return ox + (i - j) * 64, oy + (i + j) * 32
    for (i, j), t in sorted(ground.items(), key=lambda k: k[0][0] + k[0][1]):
        x, y = at(i, j)
        img.alpha_composite(t, (x - 64, y - 224))
    objs = []
    # street trees on the verges (j=1, j=7), the field hedge along j=12 with hedgerow oaks in it
    plan = [(2, 1, "lime_van", "j", 1), (8, 1, "sycamore", "xl", 0), (15, 1, "horse_chestnut", "xl", 0),
            (4, 7, "beech", "j", 1), (11, 7, "van:redmaple", "j", 1), (18, 7, "ash", "xl", 0),
            (6, 11, "oak", "xxl", 0), (16, 11, "oak", "xl", 0), (20, 16, "willow", "xl", 0), (1, 17, "ash", "j", 0),
            (11, 19, "oak_parkland", "xxl", 0)]
    for i in range(N):
        objs.append((i + 12, i, 12, _field_hedge(i), 128, 256))     # the field hedge: north edge of row 12
    for i, j, sp, size, b in plan:
        if sp == "lime_van":
            sp = "van:americanlinden"
        fw, fh = FRAMES[size]
        objs.append((i + j + 0.5, i, j, _tree_sprite(sp, size, b, season_k), fw, fh))
    for _d, i, j, spr, fw, fh in sorted(objs, key=lambda o: o[0]):
        x, y = at(i, j)
        img.alpha_composite(spr, (int(x - fw / 2), int(y + 32 - fh)))
    img = img.crop((0, 0, W, oy + N * 64 + 40))
    img.convert("RGB").save(os.path.join(PREVIEW, f"vignette_{tag}.png"))
    w2 = img.crop((W // 2 - 700, 300, W // 2 + 300, 1100)).resize((2000, 1600), Image.NEAREST)
    w2.convert("RGB").save(os.path.join(PREVIEW, f"vignette_{tag}_2x.png"))


def _field_hedge(i):
    """countryside.py's tall field hedge along a square's north edge (north1 / north2 in turn)."""
    return _tile(f"countryside_hedges_uk_01_{2 + i % 2}")


def preview_hedgerow(season_k=2, tag=""):
    """Hedgerow trees: crowns standing out of the tall field hedge (countryside_hedges_uk_01, field_tall),
    each tree on the square behind the hedge, as the game places them."""
    N = 16
    W, H = N * 128 + 512, N * 64 + 1100
    ox, oy = W // 2 - 300, 1000
    img = bg(W, H, (40, 44, 36))
    grass, field = _tile("blends_natural_01_32"), _tile("blends_natural_01_16")

    def at(i, j):
        return ox + (i - j) * 64, oy + (i + j) * 32
    for j in range(-4, 8):
        for i in range(-2, N + 2):
            x, y = at(i, j)
            img.alpha_composite(grass if j < 2 else field, (x - 64, y - 224))
    objs = [(i + 2, i, 2, _field_hedge(i), 128, 256) for i in range(N)]       # the hedge: north edge of row 2
    for i, (sp, size) in zip((2, 6, 9, 13), [("oak", "xl"), ("ash", "xl"), ("sycamore", "j"), ("oak", "xxl")]):
        fw, fh = FRAMES[size]
        objs.append((i + 1.5, i, 1, _tree_sprite(sp, size, 1 if size == "j" else 0, season_k), fw, fh))   # behind it
    for _d, i, j, spr, fw, fh in sorted(objs, key=lambda o: o[0]):
        x, y = at(i, j)
        img.alpha_composite(spr, (int(x - fw / 2), int(y + 32 - fh)))
    img.convert("RGB").save(os.path.join(PREVIEW, f"hedgerow{tag}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(SPECIES))
    ap.add_argument("--sizes", default="n,j,xl,xxl")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--lua")
    a = ap.parse_args()
    species = [s for s in a.only.split(",") if s]
    if a.lua:
        open(a.lua, "w", encoding="utf-8").write(LUA)
        print("wrote", a.lua)
        return
    if not a.preview_only:
        for sp in species:
            for size in a.sizes.split(","):
                if size in SPECIES[sp].get("sizes", FRAMES):
                    build_sheet(sp, size)
    if not a.no_preview:
        os.makedirs(PREVIEW, exist_ok=True)
        preview_compare(species)
        preview_seasons(species)
        preview_slots(species)
        for k, tag in ((2, "summer"), (4, "autumn"), (0, "winter"), (1, "spring")):
            preview_vignette(k, tag)
        preview_hedgerow()
        preview_hedgerow(0, "_winter")


if __name__ == "__main__":
    main()
