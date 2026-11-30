"""Real outside stairs and walkable walkways for deck-access and gallery blocks (stairs3 package,
2026-11-18; the user: "are they usable? ... be creative and add different options").

    python stairs3.py [--out DIR] [--build]   (KnoxMap's Python; run after flats2_parts.py and flatart.py --build)

Two sheets, laid by Build (knoxbuild/tbx._stairs3_deck, regional_uk STAIRS3_*: the same tables):

fixtures_stairs_uk_01 (8 x 14)
   0-23  the walkway: for deck kind k (DECKS) at 8 k + 4 side + piece (PIECES): mid / mid_top are
         copies of the deck pieces (fixtures_balconies_uk_02 24-31, fixtures_balconies_uk_04) cut from
         the built sheets with their depth, no properties (the originals carry the wall edge's
         collision: drawn only); open / open_top the same slab without its parapet, where a landing
         joins the walkway
  24-     front_flight, central_iron, out_flight: each design's sprites (regional_uk.stairs3_keys order),
         side 0 (an east front: on a West wall) then side 1 (a south front)
fixtures_stairs_uk_02 (8 x 17): tower_open, tower_brick, the same way.
fixtures_stairs_uk_03 (8 x 16, towermirror): tower_open_m, tower_brick_m (each tower mirrored, for the
         walkway's other end), the same way.

A design is drawn as one scene in wall terms (out from the wall, along it, up), three storeys of it
stacked (ground, a middle storey, the top), and cut into a sprite for each square and storey: that
storey's own parts over the square up to the next floor line (a slab's underside too) and what the
storeys under it reach over its floor (a column, the flight below's top and handrail; Module.cut). A flight's three squares take vanilla's concrete stair's properties (fixtures_stairs_01 48-50
climbing west, 56-58 north: stairsB/M/T): the game climbs them. Everything else is decoration; the
floors and rails that carry and stop people are vanilla's invisible floor and walkbal's rails.

Look (vanilla resolution, about 2/3 from vanilla's detail to the photos, flats_periods 31-38,
look-only): 1950s-60s council: plain precast concrete flights, dark steel tube rails (31, 33, 37);
the open stair tower: white concrete, red quarry-tile treads and slab edges, black steel balusters,
round white columns (32); the brick tower: the block's own brick, a glass-block slot (34); Victorian
model dwellings: York stone treads and landings on cast-iron brackets, black cast-iron balusters
(35, 36).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "Tile_creator", "src"))
import roof_porch as RP  # noqa: E402

W, F = RP.W, RP.F
TW, TH, COLS = 128, 256, 8
SHEETS = ("fixtures_stairs_uk_01", "fixtures_stairs_uk_02", "fixtures_stairs_uk_03")
ORDER = os.path.join(HERE, "sheets.order.json")
DECKS = ("pw_deck", "vic_gallery", "iw_gallery")
PIECES = ("mid", "mid_top", "open", "open_top")
# (sheet, first slot) of each deck kind's mid / mid_top on side 0 (side 1 four on)
DECK_SRC = {"pw_deck": ("fixtures_balconies_uk_02", 24), "vic_gallery": ("fixtures_balconies_uk_04", 0),
            "iw_gallery": ("fixtures_balconies_uk_04", 8)}
DESIGNS = ("front_flight", "central_iron", "out_flight", "tower_open", "tower_brick")
# each stair tower's mirror image, beyond the walkway's other end, on the third sheet (tower_open_m,
# tower_brick_m, the same way; regional_uk STAIRS3_MIRROR): the tower's scene mirrored along the wall
# (MirrorModule) and cut again, so every face keeps its own light; its squares at -da, the brick
# tower's glass-block slot on its front (0, 1)
MIRRORS = {"tower_open_m": "tower_open", "tower_brick_m": "tower_brick"}
DESIGN_SHEET = {"front_flight": 0, "central_iron": 0, "out_flight": 0, "tower_open": 1, "tower_brick": 1,
                **{m: 2 for m in MIRRORS}}
# knoxbuild/regional_uk STAIRS3_ART / STAIRS3_FLIGHTS (a test checks they agree)
_FF = {"g": [(-4, 1), (-3, 1), (-2, 1), (-1, 1), (0, 1)], "m": [(-4, 1), (-3, 1), (-2, 1), (-1, 1), (0, 1)],
       "t": [(-4, 1), (-3, 1), (-2, 1), (-1, 1)]}
_TOWER = [(da, o) for o in range(-4, 1) for da in (0, 1)]
ART = {"front_flight": _FF, "central_iron": _FF,
       "out_flight": {"g": [(0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (1, 4)],
                      "m": [(0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (1, 2), (1, 3), (1, 4)],
                      "t": [(0, 1), (0, 2), (0, 3)]},
       "tower_open": {r: list(_TOWER) for r in "gmt"},
       "tower_brick": {r: list(_TOWER) + [(2, -2)] for r in "gmt"},
       **{m: {r: [(-da, do) for da, do in _TOWER] + ([(0, 1)] if d == "tower_brick" else []) for r in "gmt"}
          for m, d in MIRRORS.items()}}
FLIGHTS = {"front_flight": {(-3, 1): ("a", "T"), (-2, 1): ("a", "M"), (-1, 1): ("a", "B")},
           "out_flight": {(0, 1): ("o", "T"), (0, 2): ("o", "M"), (0, 3): ("o", "B")},
           "tower_open": {(1, -3): ("o", "T"), (1, -2): ("o", "M"), (1, -1): ("o", "B")}}
FLIGHTS["central_iron"] = FLIGHTS["front_flight"]
FLIGHTS["tower_brick"] = FLIGHTS["tower_open"]
FLIGHTS.update({m: {(-da, do): f for (da, do), f in FLIGHTS[d].items()} for m, d in MIRRORS.items()})
# vanilla's concrete stair (fixtures_stairs_01): its properties (stairsB/M/T, BlocksPlacement) per part
LIKE = {"W": {"B": 48, "M": 49, "T": 50}, "N": {"B": 56, "M": 57, "T": 58}}
STOREY = 3.0
ZHI = STOREY                             # a sprite's ceiling: the next floor line (Module.cut)

CONC = (196, 192, 182)                   # precast concrete, lit
CONC_SIDE = (170, 166, 156)
CONC_WHITE = (226, 224, 216)             # (32) the painted tower's concrete
QUARRY = (150, 62, 50)                   # (32) red quarry tile treads, slab edge bands
STEEL = (38, 42, 42)                     # dark painted steel tube (31, 33, 37)
IRON = (36, 36, 40)                      # cast iron, painted black (35, 36: review flatart, not pure black)
YORK = (176, 170, 156)
GLASS_BLOCK = (178, 198, 196)
STONE_HEAD = (212, 204, 186)


def keys(design):
    return [(r, da, do) for r in "gmt" for da, do in ART[design][r]]


def bases():
    """({design: (sheet, first slot)}, {sheet: slots}); the walkway's end returns (END_BASE) after the
    designs on the first sheet."""
    at = {SHEETS[0]: 8 * len(DECKS), **{s: 0 for s in SHEETS[1:]}}
    out = {}
    for d in DESIGNS + tuple(MIRRORS):
        sh = SHEETS[DESIGN_SHEET[d]]
        out[d] = (sh, at[sh])
        at[sh] += 2 * len(keys(d))
    at[SHEETS[0]] += 4 * len(DECKS)
    return out, at


def end_base():
    """The first slot of the walkway's end returns on SHEETS[0]: 4 k + 2 side + end (0 its low end, 1 high)."""
    return bases()[1][SHEETS[0]] - 4 * len(DECKS)


def _flat(rgb, h=4, w=4, rng=None, sigma=0.0):
    t = np.zeros((h, w, 4))
    t[..., :3] = rgb
    if rng is not None and sigma:
        t[..., :3] += rng.normal(0, sigma, (h, w, 1))
    t[..., 3] = 255
    return t


# ==== the scene: wall terms, one design, three storeys ============================================

class Module(RP.Scene):
    """A Scene whose faces are cut per square and storey (cut). Each face belongs to the storey drawing
    it (`lvl` when it was added): a sprite holds its own storey's faces up to the next floor line (a
    slab's underside under its own floor too) and what an earlier storey's faces reach over its floor
    (a column, the top of the flight below and its handrail), so nothing falls off a sprite's foot and
    nothing is drawn twice (review: columns broke at each landing)."""
    lvl = 0

    def quad(self, *a, **k):
        super().quad(*a, **k)
        self.ops[-1] = self.ops[-1] + (self.lvl,)

    def cut(self, da, do, lvl, zhi=ZHI):
        """The sprite of square (do out, da along) at storey lvl (shifted onto the sprite's own square);
        zhi None: no ceiling (the top storey)."""
        out = np.zeros((F.TILE_H, F.TILE_W, 4), float)
        depth = np.full((F.TILE_H, F.TILE_W), np.inf)
        sh = -self.w(do, da, lvl * STOREY)
        order = sorted(range(len(self.ops)), key=lambda i: {"solid": 0, "glass": 1, "soft": 2}[self.ops[i][5]])
        for i in order:
            o, a, b, tex, light, kind, own = self.ops[i]
            if own > lvl:
                continue
            o = o + sh
            zlo = -9.0 if own == lvl else 0.0
            ztop = 9.0 if zhi is None else STOREY
            corners = np.array([o, o + a, o + b, o + a + b])
            lo, hi = corners.min(0), corners.max(0)
            if hi[0] < -0.01 or lo[0] > 1.01 or hi[1] < -0.01 or lo[1] > 1.01 or hi[2] < zlo or lo[2] >= ztop:
                continue
            so, sa, sb = RP.proj(o), RP.proj(o + a) - RP.proj(o), RP.proj(o + b) - RP.proj(o)
            det = sa[0] * sb[1] - sa[1] * sb[0]
            if abs(det) < 1e-9:
                continue
            m = np.linalg.inv(np.stack([sa, sb], 1))
            s, t = np.einsum("ij,jyx->iyx", m, np.stack([RP.XS - so[0], RP.YS - so[1]]))
            inside = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
            if not inside.any():
                continue
            h, wdt = tex.shape[:2]
            texel = tex[np.clip((t * h).astype(int), 0, h - 1), np.clip((s * wdt).astype(int), 0, wdt - 1)]
            p = o[:, None, None] + s * a[:, None, None] + t * b[:, None, None]
            inside &= (p[0] >= 0) & (p[0] < 1) & (p[1] >= 0) & (p[1] < 1) & (p[2] >= zlo) & (p[2] < ztop)
            d = W.DEPTH_V0 - W.DEPTH_ALONG * (p[0] + p[1]) - W.DEPTH_UP * p[2]
            rgb = np.clip(texel[..., :3] * light, 0, 255)
            m_ = inside & (texel[..., 3] > 127) & (d < depth - 1e-6)
            out[m_, :3] = rgb[m_]
            out[m_, 3] = 255
            depth[m_] = d[m_]
        return np.clip(out, 0, 255).astype(np.uint8), np.where(np.isfinite(depth), depth, np.nan)

    # -- parts (wall terms: o out, a along, z up) --
    def beam(self, p0, p1, size, rgb):
        """A thin bar from p0 to p1 (o, a, z), drawn as short boxes (a handrail on a flight)."""
        p0, p1 = np.array(p0, float), np.array(p1, float)
        n = max(1, int(np.linalg.norm(p1 - p0) / 0.07))
        for k in range(n):
            q0 = p0 + (p1 - p0) * k / n
            q1 = p0 + (p1 - p0) * (k + 1) / n
            lo, hi = np.minimum(q0, q1), np.maximum(q0, q1)
            self.box(lo[0] - size, hi[0] + size, lo[1] - size, hi[1] + size, lo[2] - size, hi[2] + size, rgb)


class MirrorModule(Module):
    """(towermirror) A Module mirrored along the wall about a = 0.5 (a -> 1 - a): a tower drawn for the
    walkway's +a end comes out for its -a end. A box is mirrored and drawn again (its faces the camera
    sees, lit as they face); a quad is mirrored with its texture the right way round; raw_quad / raw_box
    draw unmirrored (a part placed for the mirror on purpose: the columns' lit faces, the slot)."""
    mirror = True
    _raw = 0

    def quad(self, o, a, b, tex, light=None, kind="solid"):
        if not self._raw:
            o, a, b = (o[0] + a[0], 1 - (o[1] + a[1]), o[2] + a[2]), (-a[0], a[1], -a[2]), (b[0], -b[1], b[2])
        super().quad(o, a, b, tex, light, kind)

    def box(self, o0, o1, a0, a1, z0, z1, rgb, top=None):
        self.raw_box(o0, o1, 1 - a1, 1 - a0, z0, z1, rgb, top)

    def raw_quad(self, *a, **k):
        self._raw += 1
        try:
            super().quad(*a, **k)
        finally:
            self._raw -= 1

    def raw_box(self, *a, **k):
        self._raw += 1
        try:
            super().box(*a, **k)
        finally:
            self._raw -= 1


def flight(sc, axis, start, cross, z0, look):
    """A flight climbing one storey over three squares towards -axis: its top square starts at `start`
    on that axis (the flight runs start..start+3), across it cross..cross+1; z0 its foot's level."""
    n = 15
    rng = np.random.default_rng(int(start * 7 + cross * 13 + z0 * 3) & 0xFFFF)
    for k in range(n):                                  # k = 0 the bottom step
        s1 = start + 3 - 0.2 * k
        s0 = s1 - 0.2
        zt = z0 + 0.2 * (k + 1)
        zb = max(z0, zt - 0.66) if look["solid"] else zt - 0.07     # (review) overlapping: a solid waist
        c0, c1 = cross + look["in"], cross + 1 - look["in"]
        tread = np.array(look["tread"]) * rng.uniform(0.97, 1.03)
        if axis == "a":
            sc.box(c0, c1, s0, s1, zb, zt, tuple(look["riser"]), top=tuple(tread))
            if look.get("nosing"):
                sc.box(c0, c1, s1 - 0.03, s1 + 0.005, zt - 0.03, zt + 0.004, look["nosing"])
        else:
            sc.box(s0, s1, c0, c1, zb, zt, tuple(look["riser"]), top=tuple(tread))
            if look.get("nosing"):
                sc.box(s1 - 0.03, s1 + 0.005, c0, c1, zt - 0.03, zt + 0.004, look["nosing"])
    # (review: open sawtooth blocks read as floating steps) the flight's waist: a solid sloping stringer on
    # the side the camera sees, its underside 0.3 m under the nosings (photos 32, 37); a cast-iron flight's
    # two flat iron strings under its stone treads (35)
    side = cross + 1 - look["in"] + 0.004
    sides = [] if look["solid"] else [cross + look["in"] + 0.02, side]
    deep = 0.36 if look["solid"] else 0.16
    tex = _flat(look.get("string", look["riser"]), 8, 48, rng, 2.0)
    tex[:2, :, :3] *= 1.06
    tex[-2:, :, :3] *= 0.80
    for c in sides:
        if axis == "a":
            sc.quad((c, start + 3 - deep, z0), (0, -(3 - deep), 3 - deep), (0, 0, -deep), tex)
        else:
            sc.quad((start + 3 - deep, c, z0), (-(3 - deep), 0, 3 - deep), (0, 0, -deep), tex)


def balustrade(sc, axis, s0, s1, cross_at, z0, z1, look, rise=True):
    """A rail along `axis` from s0 to s1 at cross position cross_at, its foot on the line from z0 (at s1)
    to z1 (at s0) (a flight's pitch line; level when z0 == z1): a handrail 0.95 m over it, posts or
    balusters."""
    h = 0.95
    rail = look["rail"]

    def P(s, z):
        return (cross_at, s, z) if axis == "a" else (s, cross_at, z)

    def zon(s):
        return z0 + (z1 - z0) * (s1 - s) / (s1 - s0) if s1 != s0 else z0
    sc.beam(P(s1, zon(s1) + h), P(s0, zon(s0) + h), 0.03 if look.get("heavy_rail") else 0.022, rail)
    if look.get("mid_rail"):
        sc.beam(P(s1, zon(s1) + 0.45), P(s0, zon(s0) + 0.45), 0.012, rail)
    step = look.get("baluster", 0.5)
    k = 0
    s = s1 - step / 2
    while s > s0:
        sc.beam(P(s, zon(s)), P(s, zon(s) + h), 0.01 if step < 0.3 else 0.016, rail)
        if look.get("collar"):                          # (36) a cast baluster's collar and knop, a spear under the rail
            for zz, r in ((0.32, 0.024), (0.55, 0.03)):
                q = P(s, zon(s) + zz)
                sc.box(q[0] - r, q[0] + r, q[1] - r, q[1] + r, q[2] - 0.025, q[2] + 0.025, rail)
        s -= step
        k += 1
    if look.get("upstand"):                             # a solid concrete upstand under the rail (33)
        for j in range(12):
            a0 = s0 + (s1 - s0) * j / 12
            a1 = s0 + (s1 - s0) * (j + 1) / 12
            zz = zon((a0 + a1) / 2)
            if axis == "a":
                sc.box(cross_at - 0.05, cross_at + 0.05, a0, a1, zz - 0.15, zz + 0.25, look["upstand"])
            else:
                sc.box(a0, a1, cross_at - 0.05, cross_at + 0.05, zz - 0.15, zz + 0.25, look["upstand"])


def slab(sc, o0, o1, a0, a1, z, look, band=(True, True)):
    """A landing slab, its top at z."""
    rng = np.random.default_rng(int((o0 + 3) * 31 + (a0 + 9) * 17 + z * 5))
    edge = _flat(look["slab"], 10, 48, rng, 3.0)
    edge[0, :, :3] *= 1.08
    edge[-1, :, :3] *= 0.78
    if look.get("band") and any(band):                  # (review, 32) a red band on the slab's outer edge, 2-3 px
        edge[2:7, :, :3] = np.array(look["band"]) * rng.uniform(0.95, 1.05, (5, 48, 1))
    sc.box(o0, o1, a0, a1, z - look["thick"], z, edge, top=tuple(np.array(look["slab"]) * 0.98))
    if look.get("speckle", True):                       # a concrete or stone top, not a flat grey box (review)
        top = _flat(look["slab"], 16, 16, rng, 5.0)
        top[::8, :, :3] *= 0.93
        sc.quad((o0, a0, z + 0.002), (o1 - o0, 0, 0), (0, a1 - a0, 0), top, light=RP.TOP)
    if look.get("brackets"):                            # cast-iron brackets under a stone landing
        for a in np.arange(a0 + 0.25, a1, 0.5):
            for k in range(4):
                d = (k + 1) / 4 * 0.4
                sc.box(o0, o0 + d, a - 0.02, a + 0.02, z - 0.42 + 0.07 * k, z - 0.36 + 0.07 * k, IRON)


LOOKS = {
    "council": dict(solid=True, tread=CONC, riser=CONC_SIDE, nosing=(120, 118, 112), **{"in": 0.06},
                    rail=STEEL, mid_rail=True, baluster=0.9, slab=CONC, thick=0.22, post=(218, 218, 212)),
    "iron": dict(solid=False, tread=YORK, riser=tuple(np.array(YORK) * 0.82), **{"in": 0.05}, rail=IRON,
                 baluster=0.14, slab=YORK, thick=0.14, brackets=True, string=IRON, collar=True, heavy_rail=True),
    "tower": dict(solid=True, tread=QUARRY, riser=CONC_WHITE, nosing=(110, 46, 38), **{"in": 0.04},
                  rail=(30, 30, 32), baluster=0.13, slab=CONC_WHITE, thick=0.24, band=QUARRY),
    "inside": dict(solid=True, tread=(176, 172, 164), riser=(204, 200, 192), **{"in": 0.12}, rail=STEEL,
                   mid_rail=False, baluster=0.9, slab=(190, 186, 176), thick=0.03),     # (review: no edge through the walls)
    "out": dict(solid=True, tread=(188, 182, 170), riser=(164, 158, 148), nosing=(118, 114, 106), **{"in": 0.10},
                rail=(46, 44, 40), mid_rail=True, baluster=0.9, slab=(184, 178, 166), thick=0.22),
}


def scene_front(sc, look):
    """front_flight / central_iron: flights at storeys 0, 1 in the lane o 1..2 (squares -3..-1), landings
    T (a -4) at 1, 2 and B (a 0) at 1; levels 0..2."""
    for L in (0, 1):
        z0 = L * STOREY
        sc.lvl = L
        flight(sc, "a", -3, 1, z0, look)
        balustrade(sc, "a", -3, 0, 1.94, z0, z0 + 3, look)            # the outer side
        if L == 0:                                     # beside the walkway: its parapet guards it up there (review)
            balustrade(sc, "a", -3, 0, 1.06, z0, z0 + 3, look)
    for L in (1, 2):
        z = L * STOREY
        sc.lvl = L
        slab(sc, 0.97, 1.97, -4, -3, z, look)
        balustrade(sc, "a", -4, -3, 1.94, z, z, look)
        balustrade(sc, "o", 1.0, 2.0, -3.94, z, z, look)
        ends = (-3.97, -3.03) + ((0.03, 0.97) if L == 1 else ())
        for a in ends:                                  # (review) a post where the walkway's parapet stops
            sc.box(0.98, 1.08, a - 0.05, a + 0.05, z, z + 1.0, look.get("post", look["rail"]))
        if L == 1:
            slab(sc, 0.97, 1.97, 0, 1, z, look)
            balustrade(sc, "a", 0, 1, 1.94, z, z, look)
            balustrade(sc, "o", 1.0, 2.0, 0.94, z, z, look)
    sc.lvl = 0                                         # the newel at the foot on the ground
    sc.box(1.86, 1.98, -0.06, 0.06, 0.0, 1.05, look["rail"])


def scene_out(sc, look):
    """out_flight: flights at 0, 1 in lane a 0..1 (squares o 1..3, climbing towards the walkway), the
    landing (0, 4) and the lane back (a 1..2, o 1..4) at storey 1."""
    for L in (0, 1):
        z0 = L * STOREY
        sc.lvl = L
        flight(sc, "o", 1, 0, z0, look)
        balustrade(sc, "o", 1, 4, 0.06, z0, z0 + 3, look)
        balustrade(sc, "o", 1, 4, 0.94, z0, z0 + 3, look)
    z = STOREY
    sc.lvl = 1
    slab(sc, 4, 5, 0, 1, z, look)
    slab(sc, 1, 5, 1, 2, z, look)
    balustrade(sc, "o", 4, 5, 0.06, z, z, look)
    balustrade(sc, "o", 1, 5, 1.94, z, z, look)
    balustrade(sc, "a", 0, 2, 4.94, z, z, look)
    sc.lvl = 0
    sc.box(4.0, 4.1, -0.06, 0.06, 0.0, 1.0, look["rail"])           # the newel at the foot
    for o, a in ((1.3, 1.86),):                                      # (review) a square concrete pier under the lane
        sc.box(o - 0.12, o + 0.12, a - 0.12, a + 0.12, 0.0, STOREY - 0.22, CONC_SIDE)


def scene_tower(sc, look, brick=False):
    """tower_open / tower_brick: flights at 0, 1 in lane a 1..2 (squares o -3..-1, climbing away from the
    walkway), landings: the way round (a 0..1, o -4..1) and the flight lane's ends at 1, 2."""
    for L in (0, 1):
        z0 = L * STOREY
        sc.lvl = L
        flight(sc, "o", -3, 1, z0, look)
        balustrade(sc, "o", -3, 0, 1.06, z0, z0 + 3, look)          # the way round's side
        if not brick:
            balustrade(sc, "o", -3, 0, 1.94, z0, z0 + 3, look)
    for L in (1, 2):
        z = L * STOREY
        sc.lvl = L
        e, s0, s1, w0 = (1.94, -3.94, 0.94, 0.04) if brick else (2.0, -4.0, 1.0, 0.0)   # (review) inside the walls
        slab(sc, s0, s1, w0, 1, z, look, band=(True, False))
        slab(sc, s0, -3, 1, e, z, look, band=(False, True))
        slab(sc, 0, s1, 1, e, z, look, band=(True, True))
        if L == 2:
            balustrade(sc, "o", -3, 0, 1.06, z, z, look)            # round the top's open well
            balustrade(sc, "a", 1, 2, -0.06, z, z, look)
        if not brick:
            balustrade(sc, "o", -4, 1, 1.94, z, z, look)
            balustrade(sc, "a", 0, 2, -3.94, z, z, look)
            balustrade(sc, "a", 0, 2, 0.94, z, z, look)
    sc.lvl = 0
    if not brick:
        # round white columns at the outer corners (review: shaded round, unbroken through the slabs)
        col = np.zeros((4, 12, 4))
        col[..., 3] = 255
        col[..., :3] = np.array(CONC_WHITE) * (0.78 + 0.3 * np.sin(np.linspace(0.2, np.pi - 0.2, 12)))[None, :, None]
        mirror = getattr(sc, "mirror", False)          # (towermirror) at the mirror's outer corners, lit faces kept
        q = sc.raw_quad if mirror else sc.quad
        for o, a in ((-3.86, 1.86), (0.86, 1.86)):
            a = 1 - a if mirror else a
            r = 0.11
            q((o + r, a - r, 2 * STOREY + 2.86), (0, 2 * r, 0), (0, 0, -(2 * STOREY + 2.86)), col, light=1.0)
            q((o - r, a + r, 2 * STOREY + 2.86), (2 * r, 0, 0), (0, 0, -(2 * STOREY + 2.86)), col, light=RP.EAST)
        sc.lvl = 2
        canopy = _flat(CONC_WHITE, 10, 48)
        canopy[-3:, :, :3] = QUARRY
        sc.box(-4.05, 1.05, 0.0, 2.05, 2 * STOREY + 2.86, 2 * STOREY + 3.0, canopy, top=(120, 118, 114))
    else:
        # a glass-block slot up the tower's side (on the wall's square a 2, o -2): 0.6 m wide, from 0.5 m
        # over the ground to under the top storey's ceiling, a stone head and cill
        gb = _flat(GLASS_BLOCK, 64, 16)
        gb[::4, :, :3] *= 0.80                                       # the blocks' joints, 0.15 m
        gb[:, ::4, :3] *= 0.80
        gb[1::4, 1::4, :3] = np.minimum(255, gb[1::4, 1::4, :3] * 1.18)
        if getattr(sc, "mirror", False):
            # (towermirror) the mirror's outer side faces away from the camera: the slot goes up its front
            # over the way round (the wall on square a 0, o 1), from the same cill to the same head
            face = 1 + RP.WALL + 0.004
            sc.raw_quad((face, 0.2, 2 * STOREY + 2.3), (0, 0.6, 0), (0, 0, -(2 * STOREY + 1.8)), gb, light=None)
            sc.raw_box(face - 0.02, face + 0.04, 0.14, 0.86, 2 * STOREY + 2.3, 2 * STOREY + 2.42, STONE_HEAD)
            sc.raw_box(face - 0.02, face + 0.05, 0.14, 0.86, 0.42, 0.5, STONE_HEAD)
            return
        face = 2 + RP.WALL + 0.004
        sc.quad((-1.8, face, 2 * STOREY + 2.3), (0.6, 0, 0), (0, 0, -(2 * STOREY + 1.8)), gb, light=None)
        sc.box(-1.86, -1.14, face - 0.02, face + 0.04, 2 * STOREY + 2.3, 2 * STOREY + 2.42, STONE_HEAD)
        sc.box(-1.86, -1.14, face - 0.02, face + 0.05, 0.42, 0.5, STONE_HEAD)


def design_scene(design, side):
    if design in MIRRORS:                              # (towermirror) its tower's scene, mirrored
        sc = MirrorModule(bool(side))
        if MIRRORS[design] == "tower_open":
            scene_tower(sc, LOOKS["tower"])
        else:
            scene_tower(sc, LOOKS["inside"], brick=True)
        return sc
    sc = Module(bool(side))
    if design == "front_flight":
        scene_front(sc, LOOKS["council"])
    elif design == "central_iron":
        scene_front(sc, LOOKS["iron"])
    elif design == "out_flight":
        scene_out(sc, LOOKS["out"])
    elif design == "tower_open":
        scene_tower(sc, LOOKS["tower"])
    else:
        scene_tower(sc, LOOKS["inside"], brick=True)
    return sc


def design_tiles(design):
    """[(tile, depth) per key] for side 0 then side 1."""
    out = []
    lvl = {"g": 0, "m": 1, "t": 2}
    for side in (0, 1):
        sc = design_scene(design, side)
        for role, da, do in keys(design):
            out.append(sc.cut(da, do, lvl[role], None if role == "t" else ZHI))
    return out


def flight_props(design, side, role, da, do):
    """A flight square's slot (vanilla's concrete stair as like-tile), else a plain piece."""
    f = FLIGHTS[design].get((da, do)) if role in ("g", "m") else None
    if not f:
        return {"props": []}
    axis, part = f
    world = ("W" if axis == "a" else "N") if side == 1 else ("N" if axis == "a" else "W")
    return {"like": f"fixtures_stairs_01_{LIKE[world][part]}", "props": []}


# ==== the walkway pieces ==========================================================================

def open_piece(kind, side, top):
    """A deck kind's slab without its parapet (a landing joins it there); pw_deck's top one under its canopy."""
    import flats2_parts as F2
    import flatart as FA
    sc = RP.Scene(bool(side))
    if kind == "pw_deck":
        rng = np.random.default_rng(61 + 4 * side)
        edge = F2._flat(F2.CONCRETE, 12, 64, rng, 3.0)
        edge[0, :, :3] *= 1.10
        edge[-1, :, :3] *= 0.78
        sc.box(RP.WALL, 0.97, 0.0, 1.0, -0.20, 0.0, edge, top=tuple(np.array(F2.CONCRETE) * 0.74))
        top_t = _flat(CONC, 16, 16, rng, 6.0)                       # (review: not a flat grey box) the deck's top
        top_t[::8, :, :3] *= 0.92
        sc.quad((RP.WALL, 0.0, 0.003), (0.97 - RP.WALL, 0, 0), (0, 1.0, 0), top_t, light=RP.TOP)
        if top:
            fas = F2._flat((226, 228, 226), 10, 64, rng, 2.0)
            fas[-2:, :, :3] *= 0.8
            sc.box(RP.WALL, 1.0, 0.0, 1.0, 2.82, 2.98, fas, top=(120, 118, 114))
    else:
        vic = kind == "vic_gallery"
        slab_c = FA.YORK if vic else FA.COPING
        rng = np.random.default_rng(131 + 4 * side)
        edge = F2._flat(slab_c, 10, 64, rng, 3.0)
        edge[0, :, :3] *= 1.10
        edge[-1, :, :3] *= 0.76
        FA._run(sc, RP.WALL, 0.95, -0.02, 0.10, edge, tuple(np.array(slab_c) * 0.74))
        top_t = _flat(slab_c, 16, 16, rng, 6.0)
        top_t[::8, :, :3] *= 0.92
        sc.quad((RP.WALL, 0.0, 0.103), (0.95 - RP.WALL, 0, 0), (0, 1.0, 0), top_t, light=RP.TOP)
        if vic:
            for a in (0.25, 0.75):
                for k in range(4):
                    d = (k + 1) / 4 * 0.42
                    sc.box(RP.WALL, RP.WALL + d, a - 0.02, a + 0.02, -0.30 + 0.07 * k, -0.24 + 0.07 * k, FA.BRACKET)
    return sc.render(0, True, True)


def end_piece(kind, side, end):
    """(review: the walkway stopped dead past the end wall) a return across its end, back to the wall: the
    deck kind's parapet (pw_deck's white panel and coping, iw_gallery's brick and cream coping, vic_gallery's
    iron railing), on the end square's low (end 0) or high (1) edge; laid over the walkway piece."""
    import flats2_parts as F2
    import flatart as FA
    sc = RP.Scene(bool(side))
    a = 0.02 if end == 0 else 0.98
    if kind == "pw_deck":
        par = _flat(F2.PARAPET, 64, 64, np.random.default_rng(7 + side), 2.0)
        par[-4:, :, :3] *= 0.8
        sc.quad((RP.WALL, a, 1.0), (0.95 - RP.WALL, 0, 0), (0, 0, -1.0), par)
        sc.box(RP.WALL, 0.97, a - 0.05, a + 0.05, 0.95, 1.0, (210, 212, 212), top=(220, 222, 222))
    elif kind == "iw_gallery":
        br = RP._brick_tex(0.9, 0.8, FA.IWC_BRICK, seed=23 + side)
        sc.quad((RP.WALL, a, 0.9), (0.93 - RP.WALL, 0, 0), (0, 0, -0.8), br)
        sc.box(RP.WALL, 0.97, a - 0.11, a + 0.11, 0.9, 1.0, FA.COPING, top=tuple(np.array(FA.COPING) * 1.04))
    else:
        for o in np.arange(0.12, 0.95, 0.15):
            sc.box(o - 0.008, o + 0.008, a - 0.008, a + 0.008, 0.10, 1.10, FA.RAIL)
        for z, h_ in ((1.10, 0.05), (0.19, 0.03)):
            sc.box(RP.WALL, 0.95, a - 0.02, a + 0.02, z - h_, z, FA.RAIL)
    return sc.render(0, True, True)


def _cut(im, slot):
    x, y = (slot % COLS) * TW, (slot // COLS) * TH
    return im.crop((x, y, x + TW, y + TH))


def build(src_file, out_file):
    """src_file(name): a built sheet's file (the deck pieces copied); out_file(name): where ours go."""
    base, size = bases()
    blank = np.zeros((TH, TW, 4), np.uint8)
    pics = {s: [None] * size[s] for s in SHEETS}
    deps = {s: [None] * size[s] for s in SHEETS}
    slots = {s: [None] * size[s] for s in SHEETS}
    for k, kind in enumerate(DECKS):
        sheet, first = DECK_SRC[kind]
        a = Image.open(src_file(sheet + ".png")).convert("RGBA")
        b = Image.open(src_file(f"DEPTH_{sheet}.png")).convert("RGBA")
        for side in (0, 1):
            for p, piece in enumerate(PIECES):
                to = 8 * k + 4 * side + p
                if piece in ("mid", "mid_top"):
                    pics[SHEETS[0]][to] = np.array(_cut(a, first + 4 * side + p))
                    deps[SHEETS[0]][to] = np.array(_cut(b, first + 4 * side + p))
                else:
                    t, d = open_piece(kind, side, piece == "open_top")
                    pics[SHEETS[0]][to] = t
                    deps[SHEETS[0]][to] = RP._depth_of(t, d)
                slots[SHEETS[0]][to] = {"props": []}
    eb = end_base()
    for k, kind in enumerate(DECKS):
        for side in (0, 1):
            for e in (0, 1):
                t_, d_ = end_piece(kind, side, e)
                pics[SHEETS[0]][eb + 4 * k + 2 * side + e] = t_
                deps[SHEETS[0]][eb + 4 * k + 2 * side + e] = RP._depth_of(t_, d_)
                slots[SHEETS[0]][eb + 4 * k + 2 * side + e] = {"props": []}
    for design in DESIGNS + tuple(MIRRORS):
        sheet, first = base[design]
        made = design_tiles(design)
        ks = keys(design)
        for side in (0, 1):
            for i, (role, da, do) in enumerate(ks):
                to = first + side * len(ks) + i
                t, d = made[side * len(ks) + i]
                pics[sheet][to] = t
                deps[sheet][to] = RP._depth_of(t, d)
                slots[sheet][to] = flight_props(design, side, role, da, do)
        print(design, len(ks), "a side")
    for sheet in SHEETS:
        n = size[sheet]
        rows = -(-n // COLS)
        pic = Image.new("RGBA", (COLS * TW, rows * TH), (0, 0, 0, 0))
        dep = Image.new("RGBA", (COLS * TW, rows * TH), (0, 0, 0, 0))
        for i in range(n):
            at = ((i % COLS) * TW, (i // COLS) * TH)
            t = pics[sheet][i] if pics[sheet][i] is not None else blank
            if t[..., 3].max() == 0:                       # blank: one pixel of alpha 1 (LOG 2026-11-18 #1)
                t = t.copy()
                t[TH - 33, TW // 2] = (0, 0, 0, 1)
            pic.paste(Image.fromarray(t), at)
            if deps[sheet][i] is not None:
                dep.paste(Image.fromarray(np.asarray(deps[sheet][i], np.uint8)), at)
        pic.save(out_file(sheet + ".png"))
        dep.save(out_file(f"DEPTH_{sheet}.png"))
        with open(out_file(sheet + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(slots[sheet], f)
        print("wrote", sheet, n, "slots,", rows, "rows")
    return slots


def main(argv) -> int:
    from sheet_paths import sheet_file
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    src = argv[argv.index("--src") + 1] if "--src" in argv else None      # built sheets elsewhere (a check)
    if out is None and "--build" not in argv:
        print("give --out DIR (a staging folder) or --build (Tile_creator's sheets and the pack order)")
        return 2
    if out:
        os.makedirs(out, exist_ok=True)
    src_file = (lambda n: os.path.join(src, n)) if src else sheet_file
    build(src_file, (lambda n: os.path.join(out, n)) if out else sheet_file)
    if "--build" in argv and not out:
        have = json.load(open(ORDER, encoding="utf-8"))
        add = [s for s in SHEETS if s not in have]
        if add:
            json.dump(have + add, open(ORDER, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
