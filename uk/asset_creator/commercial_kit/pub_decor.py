"""A pub's own decor as it stood in 1993, inside and out, in two kinds (pub_props.py has the
beer garden's timber picnic bench; asset_creator/src/pubs.py the hanging signs; fascias.py
the brewery boards).

    python pub_decor.py [--preview]   (KnoxMap's Python)

- inn: the old coaching inn and the village or town-centre pub - a dark panelled oak
  bar with a brass foot rail, handpulls, a bar back of bottle shelves and optics on a
  mirror, oak settles and red plush banquettes, cast-iron tables, a patterned carpet,
  an inglenook fireplace with its hearth and fender, hunting prints, horse brasses,
  hanging baskets and a chalked A-board outside.
- estate: the 1960s-70s flat-roofed estate pub - a long plain bar in teak-effect
  laminate with a chrome rail, T-bar keg fonts, a bottle cooler, a fruit machine, a
  coin-op pool table (red baize, reds and yellows), a dartboard cabinet with its chalk
  boards, a CRT on a wall bracket, maroon vinyl bench seats, pedestal tables, speckled
  lino; outside a brewery lightbox, steel-framed picnic tables on the patio, window
  grilles and an A-board.

Sheet commercial_pub_uk_02 (its DEPTH_ sheet, .slots.json) and built/pub_decor.json
(each part's tiles by facing, for Build). Drawn as farm_props.py and pub_props.py draw
(faces in metres - a square is a metre, a storey 3 m - through walls.py's camera, each
pixel's depth into DEPTH_), at the game's 2x sheet scale. Each piece is built in its own
frame (its back on the frame's north edge, its front looking south) and turned to its
facing; a facing is the way its front looks, as vanilla's Facing property: a wall piece
"S" hangs on a north wall, "E" on a west wall (also the wall a building's outside face
shows the camera). Two-square pieces (pool table, settle, banquette, bench, picnic
table) are drawn whole and cut a square a piece, `x` along west-east, `y` along
north-south, part 0 the west / north square.

Each slot's properties come from the vanilla tile it stands in for (its "like", see
PARTS: a counter's container, the pool table's, the TV's IsoTelevision, the fruit
machine's), with our CustomName; what the like has that no longer fits is dropped
(the wall TV's surface offsets). Counters carry Surface 35 (their top is 1.1 m, drawn
here), so the handpulls and fonts - tabletop pieces drawn from the floor, as vanilla's
bar taps - stand on them.

Photos (reference/pub_upmarket, reference/pub_estate; Geograph, CC BY-SA: look and
measure only, nothing copied). Lettering DejaVu; no brewery's real sign traced (the
breweries are names.BREWERIES' tweaked ones). Appended only: a part's place fixes its ids.
This module does not touch sheets.order.json (pack.py's order): see the integration
note in the hand-over.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import farm_props as FP  # noqa: E402
import fascias as FA  # noqa: E402
import names as NM  # noqa: E402

WK, W, F = FP.WK, FP.W, FP.F
SM = FP.SM
SHEET = "commercial_pub_uk_02"
PXM = 64                                    # texture px a metre (the sheet's own: walls.PX)

# --- colours (measured off the photos: look only) ------------------------------------------
OAK = (74, 44, 28)                          # the inn's dark polished oak (bar fronts, settles)
OAK_LIGHT = (104, 66, 40)
BRASS = (196, 158, 76)
PLUSH = (122, 30, 38)                       # red plush, buttoned
INN_CARPET = (104, 30, 36)                  # a maroon ground, gold and green figure
BRICK = (142, 70, 52)
TEAK = (128, 82, 48)                        # teak-effect laminate
CHROME = (186, 190, 194)
VINYL = (92, 32, 30)                        # maroon vinyl seating
BAIZE = (150, 28, 34)                       # a pub pool table's red cloth
LINO = (150, 146, 132)
STEEL = (78, 82, 86)
GREEN_SLAT = (54, 84, 58)
BLACK = (26, 26, 28)
CREAM = (234, 226, 204)
DIRS = ("S", "E", "N", "W")


# --- textures -------------------------------------------------------------------------------
def _t(rgb, w, h, rng, grain=4.0):
    """A face's texture w x h metres: a colour and its grain, RGBA float."""
    hh, ww = max(2, int(round(h * PXM))), max(2, int(round(w * PXM)))
    t = np.ones((hh, ww, 4)) * 255.0
    t[..., :3] = np.array(rgb, float) + rng.normal(0, grain, (hh, ww, 1))
    return t


def _grain(t, along="s", k=0.08, rng=None):
    """Wood's grain: streaks along s (columns' way) or t."""
    rng = rng or np.random.default_rng(3)
    if along == "s":
        t[..., :3] *= 1 + k * rng.normal(0, 1, (t.shape[0], 1, 1))
    else:
        t[..., :3] *= 1 + k * rng.normal(0, 1, (1, t.shape[1], 1))
    return t


def _rule(t, rows=(), cols=(), k=0.6):
    for r in rows:
        t[int(r) % t.shape[0], :, :3] *= k
    for c in cols:
        t[:, int(c) % t.shape[1], :3] *= k
    return t


def solid(rgb, grain=3.0, wood=None):
    def make(w, h, rng):
        t = _t(rgb, w, h, rng, grain)
        return _grain(t, wood, 0.07, rng) if wood else t
    return make


def panelled(rgb, panel_w=0.33, rail=0.07, rng_k=0.07):
    """Fielded panels: rails and stiles, each panel's edges lit at the top and left,
    shadowed at the bottom and right (a moulding)."""
    def make(w, h, rng):
        t = _grain(_t(rgb, w, h, rng, 3), "t", rng_k, rng)
        hh, ww = t.shape[:2]
        r = max(2, int(rail * PXM))
        n = max(1, int(round(w / panel_w)))
        xs = np.linspace(0, ww, n + 1).astype(int)
        for a, b in zip(xs[:-1], xs[1:]):
            x0, x1, y0, y1 = a + r, b - r, r, hh - r
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            t[y0:y1, x0:x1, :3] *= 1.08                         # the raised field
            t[y0, x0:x1, :3] *= 1.25
            t[y0:y1, x0, :3] *= 1.18
            t[y1 - 1, x0:x1, :3] *= 0.6
            t[y0:y1, x1 - 1, :3] *= 0.7
        return t
    return make


def boards(rgb, every=0.1, k=0.7):
    """Upright boards (tongue and groove, laminate strips)."""
    def make(w, h, rng):
        t = _grain(_t(rgb, w, h, rng, 3), "t", 0.05, rng)
        step = max(3, int(every * PXM))
        t[:, ::step, :3] *= k
        return t
    return make


def brick(rgb=BRICK):
    def make(w, h, rng):
        t = _t(rgb, w, h, rng, 6)
        hh, ww = t.shape[:2]
        course, length = 5, 14                                   # 7.5 cm courses, 22 cm bricks (in px)
        for y in range(0, hh, course):
            t[y, :, :3] = (170, 160, 146)
            off = (y // course) % 2 * length // 2
            for x in range(off, ww, length):
                t[y:y + course, x, :3] = (170, 160, 146)
            for x in range(off, ww, length):                    # each brick its own tone
                t[y + 1:y + course, x + 1:x + length, :3] *= rng.uniform(0.86, 1.1)
        return t
    return make


def picture(draw_fn, frame=(150, 118, 52), w_m=None, h_m=None, border=3):
    """A face painted by `draw_fn(ImageDraw, w, h)` (PIL, in px) inside a frame."""
    def make(w, h, rng):
        ww, hh = max(4, int(round(w * PXM))), max(4, int(round(h * PXM)))
        img = Image.new("RGBA", (ww, hh), frame + (255,))
        d = ImageDraw.Draw(img)
        if border:
            d.rectangle([border, border, ww - 1 - border, hh - 1 - border], fill=(0, 0, 0, 255))
        draw_fn(d, ww, hh, border)
        t = np.asarray(img).astype(float)
        t[..., :3] += rng.normal(0, 2, t.shape[:2] + (1,))
        return t
    return make


def disc_top(rgb, grain=3.0, edge=0.8):
    """A round top on a square face: its texture cut to a disc, the rim darker."""
    def make(w, h, rng):
        t = _t(rgb, w, h, rng, grain)
        hh, ww = t.shape[:2]
        yy, xx = (np.mgrid[0:hh, 0:ww] + 0.5)
        rr = np.hypot((xx / ww) * 2 - 1, (yy / hh) * 2 - 1)
        t[..., 3] = np.where(rr <= 1, 255, 0)
        t[..., :3] *= np.where(rr > 0.86, edge, 1.0)[..., None]
        return t
    return make


class ZSprite(FP.Sprite):
    """farm_props.Sprite with a depth test: each face drawn on its own, a pixel kept where
    it is nearer than what is there (the painter's order by a face's middle put a long
    counter front over the foot rail in front of it)."""

    def draw(self):
        for _k, o, a, b, tex, light in sorted(self.faces, key=lambda f: f[0]):
            out = np.zeros_like(self.out)
            dep = np.full(self.depth.shape, np.nan)
            try:
                W._draw(out, o, a, b, tex, light, depth=dep)
            except np.linalg.LinAlgError:
                continue
            new = out[..., 3] > 0
            keep = new & (np.isnan(self.depth) | (dep <= self.depth + 1e-6))
            self.out[keep] = out[keep]
            self.depth[keep] = dep[keep]
        return self.out, self.depth


# --- drawing: boxes in the piece's frame, turned to its facing -------------------------------
# a facing turns the frame (front +y, back -y, right +x, left -x) about the square's middle
ROT = {"S": ((1, 0), (0, 1)), "E": ((0, 1), (-1, 0)), "N": ((-1, 0), (0, -1)), "W": ((0, -1), (1, 0)),
       "T": ((0, 1), (1, 0))}                # T: transposed, a two-square piece along y (front +x)
KEY = {(0, 1): "front", (0, -1): "back", (1, 0): "right", (-1, 0): "left"}


def _local_key(rot, world):
    """Which of the frame's faces looks `world` way."""
    m = np.array(rot)
    if rot == ROT["T"]:
        lx, ly = world[1], world[0]
    else:
        lx, ly = m.T @ np.array(world)
    return KEY[(int(round(lx)), int(round(ly)))]


def _tex_of(texs, key, w, h, rng):
    t = texs.get(key, texs.get("side", texs.get("all")))
    if key == "top":
        t = texs.get("top", texs.get("all"))
    if t is None:
        return None
    return t(w, h, rng) if callable(t) else t


def draw(boxes, facing="S", rng=None, part=None, along=2):
    """A sprite and its depth: boxes (x0, x1, y0, y1, z0, z1, textures) in the frame;
    `part` k cuts a two-square piece (frame x 0..2) to its square k."""
    rng = rng or np.random.default_rng(1993)
    s = ZSprite()
    rot = ROT[facing]
    for x0, x1, y0, y1, z0, z1, texs in boxes:
        if part is not None:
            x0, x1 = max(x0, part), min(x1, part + 1)
            if x1 <= x0:
                continue
            x0, x1 = x0 - part, x1 - part
        if facing == "T":
            X0, X1, Y0, Y1 = y0, y1, x0, x1
        else:
            m = np.array(rot, float)
            pts = [np.array([0.5, 0.5]) + m @ (np.array(p) - 0.5) for p in ((x0, y0), (x1, y1))]
            X0, X1 = sorted((pts[0][0], pts[1][0]))
            Y0, Y1 = sorted((pts[0][1], pts[1][1]))
        dx, dy, dz = X1 - X0, Y1 - Y0, z1 - z0
        top = _tex_of(texs, "top", dx, dy, rng)
        if top is not None and dx > 0 and dy > 0:
            s.face((X0, Y0, z1), (dx, 0, 0), (0, dy, 0), top, (0, 0, 1))
        south = _tex_of(texs, _local_key(rot, (0, 1)), dx, dz, rng)
        if south is not None and dx > 0 and dz > 0:
            s.face((X0, Y1, z1), (dx, 0, 0), (0, 0, -dz), south, (0, 1, 0))
        east = _tex_of(texs, _local_key(rot, (1, 0)), dy, dz, rng)
        if east is not None and dy > 0 and dz > 0:
            # columns from the south end: left to right on the screen, as the south face's
            s.face((X1, Y1, z1), (0, -dy, 0), (0, 0, -dz), east, (1, 0, 0))
    return s.draw()


def B(x0, x1, y0, y1, z0, z1, **texs):
    return (x0, x1, y0, y1, z0, z1, texs)


# --- the inn ----------------------------------------------------------------------------------
COUNTER_TOP = 1.10                           # m; Surface 35 (1x px) = 1.1 m


def counter(kind):
    """The bar counter square, the customers' side its front (+y), the staff's its back."""
    if kind == "inn":
        front, top, plinth, rail = panelled(OAK, 0.5), solid(OAK_LIGHT, 2, "s"), solid((40, 26, 18)), solid(BRASS, 2)
    else:
        front, top, plinth, rail = boards(TEAK, 0.12, 0.78), solid((92, 60, 40), 2), solid((150, 152, 154), 2), solid(CHROME, 2)

    def back(w, h, rng):                                         # the staff's side: shelves, glasses
        t = _t((52, 34, 24) if kind == "inn" else (70, 52, 38), w, h, rng, 3)
        hh = t.shape[0]
        for r in (int(hh * 0.12), int(hh * 0.55)):
            t[r:r + 2, :, :3] = (110, 80, 60)
            for x in range(4, t.shape[1] - 4, 9):               # glasses upside down on the shelf
                t[max(0, r - 7):r, x:x + 5, :3] = (180, 196, 200)
        return t
    side = front
    out = [B(0, 1, 0.30, 0.90, 0.12, COUNTER_TOP - 0.05, front=front, back=back, side=side, top=solid((30, 20, 14))),
           B(0, 1, 0.32, 0.88, 0, 0.12, all=plinth),                     # its plinth, set back
           B(0, 1, 0.24, 0.97, COUNTER_TOP - 0.05, COUNTER_TOP, all=top)]  # the top, overhanging
    out.append(B(0, 1, 0.93, 0.97, 0.20, 0.24, all=rail))              # the foot rail
    for x in (0.2, 0.8):                                               # its brackets
        out.append(B(x - 0.02, x + 0.02, 0.90, 0.93, 0.19, 0.25, all=rail))
    if kind == "estate":                                               # an aluminium edge to the top
        out.append(B(0, 1, 0.97, 0.98, COUNTER_TOP - 0.05, COUNTER_TOP, all=solid(CHROME, 2)))
    return out


def _raised(boxes, z=None):
    """Lift a tabletop piece to the counter's top, as vanilla's bar taps are drawn."""
    z = COUNTER_TOP if z is None else z
    return [(x0, x1, y0, y1, z0 + z, z1 + z, t) for x0, x1, y0, y1, z0, z1, t in boxes]


def handpulls():
    """Three handpulls on a brass drip tray, their pump clips to the customers, drawn
    standing on the counter's top (vanilla's bar taps' way)."""
    out = [B(0.1, 0.9, 0.55, 0.78, 0, 0.02, all=solid(BRASS, 2))]
    clips = [(200, 40, 40), (40, 70, 140), (226, 196, 60)]
    for c, clip in zip((0.22, 0.5, 0.78), clips):
        out.append(B(c - 0.05, c + 0.05, 0.58, 0.68, 0.02, 0.06, all=solid((60, 40, 26))))     # the pump's base
        out.append(B(c - 0.015, c + 0.015, 0.61, 0.65, 0.06, 0.40, all=solid((236, 226, 200), 2)))   # ivory handle
        out.append(B(c - 0.04, c + 0.04, 0.65, 0.67, 0.26, 0.38, all=solid(clip, 3), front=_clip(clip)))
        out.append(B(c - 0.02, c + 0.02, 0.66, 0.74, 0.06, 0.10, all=solid(CHROME, 2)))       # its swan neck
    return _raised(out)


def _clip(rgb):
    def make(w, h, rng):
        t = _t(rgb, w, h, rng, 2)
        t[1:-1, 1:-1, :3] = np.array(rgb) * 0.6 + np.array(CREAM) * 0.4
        t[t.shape[0] // 2, 1:-1, :3] = rgb
        return t
    return make


def bottles(x0, x1, y0, y1, z, h, rng, n=None):
    """A row of bottles standing on a shelf at z."""
    out = []
    cols = [(60, 110, 60), (120, 60, 30), (190, 170, 110), (40, 40, 44), (150, 40, 40), (200, 200, 190)]
    n = n or int((x1 - x0) / 0.09)
    xs = np.linspace(x0 + 0.02, x1 - 0.07, n)
    for x in xs:
        c = cols[rng.integers(len(cols))]
        hh = h * rng.uniform(0.8, 1.0)
        out.append(B(x, x + 0.05, y0, y1, z, z + hh, all=solid(c, 3)))
    return out


def _bottle(x, y0, y1, z, rgb, up=True, h=0.22):
    """A bottle with its shoulder and neck: upright on a shelf, or upside down (an optic)."""
    body, neck, w = h * 0.68, h * 0.32, 0.06
    if up:
        return [B(x, x + w, y0, y1, z, z + body, all=solid(rgb, 3)),
                B(x + 0.018, x + w - 0.018, y0 + 0.01, y1 - 0.01, z + body, z + h, all=solid(rgb, 3))]
    return [B(x + 0.018, x + w - 0.018, y0 + 0.01, y1 - 0.01, z, z + neck, all=solid(rgb, 3)),
            B(x, x + w, y0, y1, z + neck, z + h, all=solid(rgb, 3))]


BOTTLE_COLS = [(60, 110, 60), (120, 60, 30), (190, 170, 110), (40, 40, 44), (150, 40, 40), (200, 200, 190)]
OPTIC_COLS = [(60, 110, 60), (190, 160, 90), (200, 200, 190), (120, 60, 30)]


def bar_back(kind, rng):
    """The back bar on a wall. The inn's: a panelled cupboard to 0.9 m, a mirror in an oak
    frame over it, the optics hung upside down in front of the mirror (1.4-1.7 m), one
    shelf of bottles above them and a cornice. The estate's: a lit bottle cooler, a
    mirror, two optics and a glass shelf."""
    out = []
    if kind == "inn":
        out += [B(0, 1, 0, 0.42, 0, 0.88, front=panelled(OAK, 0.5), all=solid(OAK), top=solid(OAK_LIGHT, 2, "s")),
                B(0, 1, 0, 0.03, 0.88, 2.30, front=_mirror((150, 146, 132)), all=solid(OAK)),
                B(0, 0.05, 0, 0.06, 0.88, 2.30, all=solid(OAK_LIGHT, 2, "t")),            # the mirror's oak frame
                B(0.95, 1, 0, 0.06, 0.88, 2.30, all=solid(OAK_LIGHT, 2, "t")),
                B(0, 1, 0, 0.10, 2.30, 2.42, all=solid(OAK_LIGHT, 2, "s"))]                # the cornice
        out.append(B(0, 1, 0.03, 0.20, 1.97, 2.0, all=solid(OAK_LIGHT, 2, "s")))          # the one shelf
        for k, x in enumerate(np.linspace(0.07, 0.86, 7)):
            out += _bottle(x, 0.08, 0.14, 2.0, BOTTLE_COLS[(k * 5) % len(BOTTLE_COLS)], True, 0.24)
        optics = 4
    else:
        def cooler(w, h, rng):
            t = _t((24, 24, 26), w, h, rng, 2)
            hh, ww = t.shape[:2]
            t[4:hh - 6, 3:ww - 3, :3] = (200, 206, 196)          # lit inside, through its glass doors
            for r in (int(hh * 0.30), int(hh * 0.62)):
                for x in range(6, ww - 6, 6):
                    t[r - 9:r, x:x + 4, :3] = ((150, 90, 30) if (x // 6) % 3 else (60, 110, 60))
                t[r:r + 1, 3:ww - 3, :3] = (120, 120, 120)
            t[4:hh - 6, ww // 2, :3] = (40, 40, 40)
            return t
        out += [B(0, 1, 0, 0.48, 0, 0.86, front=cooler, all=solid((30, 30, 32), 2)),
                B(0, 1, 0, 0.03, 0.86, 2.10, front=_mirror((160, 160, 156)), all=solid((90, 90, 90)))]
        out.append(B(0, 1, 0.03, 0.22, 1.98, 2.0, all=solid((170, 190, 190), 2)))            # a glass shelf
        for k, x in enumerate(np.linspace(0.08, 0.86, 6)):
            out += _bottle(x, 0.07, 0.13, 2.0, BOTTLE_COLS[(k * 3) % len(BOTTLE_COLS)], True, 0.22)
        optics = 2
    # the optics: bottles upside down on a chrome bracket, a measure under each
    for k, x in enumerate(np.linspace(0.14, 0.80, optics)):
        out += _bottle(x, 0.06, 0.12, 1.46, OPTIC_COLS[k], False, 0.26)
        out.append(B(x + 0.01, x + 0.05, 0.065, 0.115, 1.38, 1.46, all=solid(CHROME, 2)))
    out.append(B(0.08, 0.92, 0.03, 0.06, 1.72, 1.77, all=solid(CHROME, 2)))
    return out


def _mirror(rgb):
    def make(w, h, rng):
        t = _t(rgb, w, h, rng, 2)
        hh, ww = t.shape[:2]
        for k in range(-hh, ww, 26):                             # soft diagonal reflections
            for y in range(hh):
                x = k + y // 2
                if 0 <= x < ww - 4:
                    t[y, x:x + 3, :3] *= 1.14
        t[:3, :, :3] *= 0.8
        t[-3:, :, :3] *= 0.8
        return t
    return make


def settle():
    """A high-backed oak settle, two squares along its wall (frame x 0..2)."""
    out = [B(0, 2, 0.04, 0.12, 0, 1.45, front=panelled(OAK, 0.4), all=solid(OAK), top=solid(OAK_LIGHT)),
           B(0, 2, 0.12, 0.56, 0.42, 0.47, all=solid(OAK_LIGHT, 2, "s")),
           B(0, 2, 0.50, 0.56, 0.0, 0.42, all=panelled(OAK, 0.5, 0.05))]
    for x0 in (0.0, 1.94):                                       # its ends, shaped arms
        out.append(B(x0, x0 + 0.06, 0.04, 0.58, 0, 0.70, all=solid(OAK, 3, "t")))
    return out


def banquette(kind):
    """Fixed bench seating, two squares along its wall: the inn's red plush, buttoned,
    with a timber capping; the estate's maroon vinyl in tufted bands."""
    if kind == "inn":
        cloth, cap = PLUSH, solid(OAK_LIGHT, 2, "s")

        def back(w, h, rng):
            t = _t(cloth, w, h, rng, 3)
            for y in range(6, t.shape[0], 10):                   # the buttons
                for x in range((y // 10) % 2 * 6 + 3, t.shape[1], 12):
                    t[y:y + 2, x:x + 2, :3] *= 0.55
            return t
    else:
        cloth, cap = VINYL, solid((150, 150, 150), 2)

        def back(w, h, rng):
            t = _t(cloth, w, h, rng, 2)
            t[::7, :, :3] *= 0.65                                # tufted bands
            t[1::7, :, :3] *= 1.2
            return t
    seat = solid(cloth, 2)
    return [B(0, 2, 0.04, 0.22, 0.44, 0.98, front=back, all=solid(cloth, 2), top=seat),
            B(0, 2, 0.04, 0.24, 0.98, 1.02, all=cap),
            B(0, 2, 0.20, 0.62, 0.30, 0.46, all=seat, front=_piped(cloth)),
            B(0, 2, 0.22, 0.58, 0.0, 0.30, all=panelled(OAK, 0.5, 0.05) if kind == "inn" else solid((60, 44, 34), 3))]


def _piped(rgb):
    def make(w, h, rng):
        t = _t(rgb, w, h, rng, 2)
        t[:2, :, :3] *= 1.3
        t[-2:, :, :3] *= 0.6
        return t
    return make


def pub_table(kind, rng):
    """The inn's cast-iron Britannia table with a dark round top; the estate's
    pedestal table, a square teak-laminate top with an aluminium edge."""
    s = ZSprite()
    iron = FP._tex((36, 36, 38), rng, n=16, grain=2)
    if kind == "inn":
        s.box(0.22, 0.78, 0.46, 0.54, 0.0, 0.05, iron)           # the cast feet, a cross
        s.box(0.46, 0.54, 0.22, 0.78, 0.0, 0.05, iron)
        s.cylinder((0.5, 0.5, 0.05), (0, 0, 1), 0.05, 0.64, iron, iron)
        topt = FP._tex(OAK_LIGHT, rng, n=32, grain=3)
        s.cylinder((0.5, 0.5, 0.69), (0, 0, 1), 0.36, 0.05, FP._tex(OAK, rng, n=16, grain=2), topt)
    else:
        alu = FP._tex(CHROME, rng, n=16, grain=2)
        s.cylinder((0.5, 0.5, 0.0), (0, 0, 1), 0.22, 0.03, alu, alu)
        s.cylinder((0.5, 0.5, 0.03), (0, 0, 1), 0.035, 0.66, alu, alu)
        s.box(0.16, 0.84, 0.16, 0.84, 0.69, 0.72, alu, FP._tex(TEAK, rng, n=32, grain=3))
    return s.draw()


def fireplace(rng):
    """An inglenook: a brick chimney breast, the opening under an oak bressummer, a fire
    basket on the hearthstone, a brass fender (on a wall, front out)."""
    def breast(w, h, rng):
        t = brick()(w, h, rng)
        hh, ww = t.shape[:2]
        y0 = hh - int(0.95 * PXM)                                # the opening, 0.95 m high
        x0, x1 = int(0.14 * ww), int(0.86 * ww)
        t[y0:, x0:x1, :3] = 20 + rng.normal(0, 3, (hh - y0, x1 - x0, 1))
        t[y0:y0 + 6, x0:x1, :3] *= 0.5                           # soot up the throat
        return t
    out = [B(0, 1, 0, 0.22, 0, 2.6, front=breast, all=brick(), top=solid((120, 60, 46))),
           B(0.08, 0.92, 0.20, 0.30, 0.95, 1.15, all=solid((58, 38, 24), 4, "s")),       # the bressummer
           B(0.04, 0.96, 0.22, 0.58, 0, 0.03, all=solid((128, 124, 116), 5)),            # the hearth
           B(0.32, 0.68, 0.18, 0.34, 0.03, 0.12, all=solid(BLACK, 2)),                    # the fire basket
           B(0.36, 0.64, 0.20, 0.32, 0.12, 0.20, all=solid((70, 60, 54), 8)),             # logs and ash
           B(0.12, 0.88, 0.52, 0.55, 0.03, 0.12, all=solid(BRASS, 2))]                    # the fender
    for x in (0.12, 0.85):
        out.append(B(x, x + 0.03, 0.30, 0.55, 0.03, 0.12, all=solid(BRASS, 2)))
    # horse brasses along the beam
    for x in (0.2, 0.36, 0.52, 0.68):
        out.append(B(x, x + 0.08, 0.30, 0.31, 1.0, 1.09, all=solid(BRASS, 2)))
    return out


def _hunt(d, w, h, b):
    d.rectangle([b, b, w - 1 - b, h - 1 - b], fill=(196, 196, 168, 255))      # the mount
    d.rectangle([b + 3, b + 3, w - 4 - b, h - 4 - b], fill=(120, 150, 170, 255))
    d.rectangle([b + 3, h // 2, w - 4 - b, h - 4 - b], fill=(90, 120, 60, 255))
    for x in range(b + 6, w - b - 6, 6):                         # riders in red coats
        d.rectangle([x, h // 2 - 4, x + 2, h // 2 + 1], fill=(170, 30, 30, 255))
        d.rectangle([x - 1, h // 2 + 1, x + 4, h // 2 + 3], fill=(80, 50, 30, 255))


def prints():
    """Two framed hunting prints on the wall."""
    f = picture(_hunt, (150, 118, 52), border=2)
    return [B(0.10, 0.46, 0, 0.03, 1.45, 1.80, front=f, all=solid((150, 118, 52), 2)),
            B(0.56, 0.90, 0, 0.03, 1.50, 1.78, front=f, all=solid((150, 118, 52), 2))]


def brasses():
    """Horse brasses on two leather martingales: three big brasses on each, bright against
    the dark leather."""
    out = []
    for x in (0.22, 0.62):
        out.append(B(x, x + 0.12, 0, 0.015, 1.10, 1.98, all=solid((52, 30, 18), 2)))
        for z in (1.20, 1.44, 1.68):
            out.append(B(x - 0.03, x + 0.15, 0.015, 0.03, z, z + 0.18, front=_brass_disc(), all=solid(BRASS, 2)))
    return out


def _brass_disc():
    def make(w, h, rng):
        t = disc_top((222, 184, 92), 2, 0.6)(w, h, rng)
        hh, ww = t.shape[:2]
        yy, xx = np.mgrid[0:hh, 0:ww]
        rr = np.hypot((xx + 0.5) / ww * 2 - 1, (yy + 0.5) / hh * 2 - 1)
        t[(rr > 0.45) & (rr < 0.62), :3] *= 0.55                 # the pierced ring
        t[(rr < 0.25), :3] = (250, 226, 150)                     # the boss, catching the light
        return t
    return make


def hanging_basket(rng):
    """A hanging basket on its iron bracket, outside (a wall piece, front out)."""
    s = ZSprite()
    iron = FP._tex(BLACK, rng, n=8, grain=1)
    s.box(0.48, 0.52, 0.0, 0.5, 2.28, 2.32, iron)                # the bracket's arm
    s.box(0.48, 0.52, 0.0, 0.04, 1.95, 2.32, iron)               # its back plate
    s.box(0.495, 0.505, 0.44, 0.46, 2.06, 2.28, iron)            # the chain
    flowers = _flowers(rng)
    s.cylinder((0.5, 0.45, 1.84), (0, 0, 1), 0.30, 0.24, flowers, _flowers(rng, top=True))
    s.cylinder((0.5, 0.45, 1.68), (0, 0, 1), 0.24, 0.16, _flowers(rng, trail=True), flowers)
    return s.draw()


def _flowers(rng, top=False, trail=False, n=32):
    """A basket's planting: a green mass, a few clumps of flowers (3-4 px, two colours),
    trailing stems below."""
    t = FP._tex((58, 98, 46), rng, n=n, grain=12)
    t[..., :3] *= (0.85 + 0.3 * rng.random((n, n, 1)))
    cols = [(206, 40, 66), (238, 232, 236)]
    for _ in range(8 if top else 6):
        y, x = rng.integers(1, n - 5), rng.integers(1, n - 5)
        c = cols[rng.integers(2)]
        sz = int(rng.integers(3, 5))
        t[y:y + sz, x:x + sz, :3] = c
        t[y, x:x + sz, :3] = np.minimum(255, np.array(c) * 1.15)
    if trail:
        a = np.zeros((n, n))
        for x in range(0, n, 3):                                 # trailing stems, each its own length
            a[:int(n * rng.uniform(0.35, 1.0)), x:x + 2] = 255
        a[: n // 3] = 255
        t[..., 3] = a
    return t


def carpet(kind, rng):
    """A floor: the inn's patterned carpet (a figure every half metre: tiles seamlessly),
    the estate's speckled lino."""
    n = 64
    if kind == "inn":
        t = np.ones((n, n, 4)) * 255.0
        t[..., :3] = np.array(INN_CARPET) + rng.normal(0, 4, (n, n, 1))
        yy, xx = np.mgrid[0:n, 0:n]
        u, v = (xx % 16) - 8, (yy % 16) - 8
        rr = np.hypot(u, v)
        gold, green = np.array((150, 108, 56)), np.array((54, 74, 50))
        ring = (rr > 4.5) & (rr < 6)
        t[ring, :3] = t[ring, :3] * 0.4 + gold * 0.6                # a soft gold figure, a quarter metre
        sprig = (abs(u) < 1.5) & (abs(v) < 3) | (abs(v) < 1.5) & (abs(u) < 3)
        t[sprig, :3] = t[sprig, :3] * 0.4 + green * 0.6
        t[..., :3] *= 1 - 0.06 * (((xx // 16) + (yy // 16)) % 2)[..., None]      # worn into alternate squares
    else:
        t = np.ones((n, n, 4)) * 255.0
        t[..., :3] = np.array(LINO) + rng.normal(0, 3, (n, n, 1))
        spk = rng.random((n, n)) < 0.08
        t[spk, :3] *= rng.uniform(0.7, 1.2, (spk.sum(), 1))
        scuff = rng.random((n, n)) < 0.01
        t[scuff, :3] *= 0.6
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    depth = np.full((F.TILE_H, F.TILE_W), np.nan)
    W._draw(out, (0, 0, 0), (1, 0, 0), (0, 1, 0), t, 1.0, depth=depth)
    return out, depth


# --- the estate pub ---------------------------------------------------------------------------
def keg_font():
    """A T-bar keg font: three lit badges on a chrome bar, the taps under it, drawn
    standing on the counter's top."""
    out = [B(0.18, 0.82, 0.56, 0.78, 0, 0.02, all=solid(CHROME, 2)),
           B(0.46, 0.54, 0.60, 0.68, 0.02, 0.32, all=solid(CHROME, 2)),
           B(0.16, 0.84, 0.60, 0.68, 0.32, 0.37, all=solid(CHROME, 2))]
    badges = [((236, 200, 60), (30, 50, 140)), ((210, 40, 40), CREAM), ((60, 140, 70), CREAM)]
    for c, (ground, ink) in zip((0.26, 0.5, 0.74), badges):
        out.append(B(c - 0.07, c + 0.07, 0.62, 0.68, 0.37, 0.52, front=_badge(ground, ink), all=solid(ground, 2)))
        out.append(B(c - 0.015, c + 0.015, 0.66, 0.72, 0.20, 0.32, all=solid(BLACK, 1)))     # the tap
    return _raised(out)


def _badge(ground, ink):
    def make(w, h, rng):
        t = disc_top(ground, 1, 0.7)(w, h, rng)
        t[..., 3] = 255
        hh, ww = t.shape[:2]
        t[:, :, :3] = np.where(t[..., 3:4] > 0, t[..., :3], ground)
        t[hh // 2 - 1:hh // 2 + 1, 2:-2, :3] = ink
        t[..., :3] = np.minimum(255, t[..., :3] * 1.15)          # lit from inside
        return t
    return make


def fruit_machine():
    """A pub fruit machine of 1993: a lit header, three reels, nudge and hold buttons on its
    ledge, the jackpot on its glass."""
    def front(w, h, rng):
        ww, hh = max(4, int(round(w * PXM))), max(4, int(round(h * PXM)))
        img = Image.new("RGBA", (ww, hh), (30, 26, 40, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([2, 2, ww - 3, 18], fill=(220, 40, 40, 255))
        d.text((ww // 2, 10), "£6 CASH", font=FA._font("sans", 8), fill=(250, 220, 60, 255), anchor="mm")
        d.rectangle([2, 20, ww - 3, 33], fill=(240, 200, 50, 255))
        d.text((ww // 2, 27), "JACKPOT", font=FA._font("sans", 8), fill=(160, 20, 20, 255), anchor="mm")
        rw = (ww - 10) // 3
        for k in range(3):                                       # the reels, a fruit on each
            x = 3 + k * (rw + 2)
            d.rectangle([x, 36, x + rw, 64], fill=(244, 240, 228, 255))
            d.ellipse([x + 2, 42, x + rw - 2, 58],
                      fill=[(200, 30, 30, 255), (240, 190, 30, 255), (70, 150, 60, 255)][k])
        d.rectangle([3, 68, ww - 4, hh - 26], fill=(70, 40, 120, 255))      # the feature board's lights
        for y in range(71, hh - 28, 5):
            for x in range(8, ww - 8, 7):
                d.point((x, y), fill=(250, 230, 120, 255))
        d.rectangle([2, hh - 20, ww - 3, hh - 3], fill=(40, 34, 50, 255))
        return np.asarray(img).astype(float)
    body = solid((40, 34, 52), 2)
    return [B(0.14, 0.86, 0.25, 0.80, 0, 1.75, front=front, all=body, top=solid((60, 54, 70), 2)),
            B(0.14, 0.86, 0.80, 0.92, 0.92, 0.98, all=solid((60, 54, 70), 2), front=_buttons())]


def _buttons():
    def make(w, h, rng):
        t = _t((60, 54, 70), w, h, rng, 1)
        for k, c in enumerate([(240, 40, 40), (240, 200, 40), (60, 180, 80), (240, 240, 240)]):
            x = int((k + 0.5) * t.shape[1] / 4)
            t[1:-1, x - 2:x + 2, :3] = c
        return t
    return make


def pool_table(rng):
    """A coin-op pub pool table (a 7 ft table: drawn 1.9 m by 1.0 m over two squares, frame
    x 0..2): a solid cabinet base, red baize, black pockets, reds and yellows on the
    cloth, the coin mechanism's chrome plate on its end."""
    def cloth(w, h, rng):
        t = _t(BAIZE, w, h, rng, 3)
        hh, ww = t.shape[:2]
        # pockets at the corners and halfway (the frame is cut a square a piece, so the
        # middle pockets fall on the cut: each square's cloth gets half a pocket there)
        for px in (0, ww - 1):
            for py in (0, hh - 1):
                t[max(0, py - 3):py + 4, max(0, px - 3):px + 4, :3] = 12
        balls = [(0.3, 0.4, (200, 20, 20)), (0.55, 0.62, (240, 200, 30)), (0.7, 0.35, (200, 20, 20)),
                 (0.45, 0.25, (240, 200, 30)), (0.2, 0.7, (240, 240, 236)), (0.8, 0.66, (20, 20, 20))]
        for bx, by, c in balls[rng.integers(0, 3):]:
            x, y = int(bx * ww), int(by * hh)
            t[y - 1:y + 2, x - 1:x + 2, :3] = c
            t[y - 1, x - 1, :3] = np.minimum(255, np.array(c) + 60)
        return t
    cab = solid((34, 26, 22), 3, "s")
    rail = solid((60, 40, 28), 3, "s")
    out = [B(0.30, 1.70, 0.22, 0.78, 0, 0.24, all=solid((24, 20, 18), 2)),        # the base
           B(0.05, 1.95, 0.05, 0.95, 0.24, 0.70, all=cab),                         # the cabinet
           B(0.13, 1.87, 0.13, 0.87, 0.70, 0.74, top=cloth, all=solid(BAIZE, 2))]  # the bed
    for (x0, x1, y0, y1) in ((0.05, 1.95, 0.05, 0.13), (0.05, 1.95, 0.87, 0.95),
                             (0.05, 0.13, 0.05, 0.95), (1.87, 1.95, 0.05, 0.95)):
        out.append(B(x0, x1, y0, y1, 0.70, 0.78, all=rail))                         # the cushions' rails
    out.append(B(1.90, 1.96, 0.40, 0.60, 0.36, 0.56, all=solid(CHROME, 2)))       # the coin slide
    for x in (0.98, 1.0):                                                          # its middle pockets
        out.append(B(x, x + 0.02, 0.05, 0.11, 0.74, 0.79, all=solid(BLACK, 1)))
        out.append(B(x, x + 0.02, 0.89, 0.95, 0.74, 0.79, all=solid(BLACK, 1)))
    return out


def dartboard():
    """A dartboard in its cabinet, the doors open: chalk boards inside them."""
    def board(w, h, rng):
        ww, hh = max(4, int(round(w * PXM))), max(4, int(round(h * PXM)))
        img = Image.new("RGBA", (ww, hh), (24, 22, 20, 255))
        d = ImageDraw.Draw(img)
        cx, cy, r = ww // 2, hh // 2, min(ww, hh) // 2 - 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(20, 20, 20, 255))
        import math
        for k in range(20):                                       # the segments, black and cream
            a0, a1 = k * 18 - 9, k * 18 + 9
            col = (230, 214, 170, 255) if k % 2 else (26, 26, 26, 255)
            d.pieslice([cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2], a0, a1, fill=col)
            ring = (200, 30, 30, 255) if k % 2 else (30, 130, 60, 255)
            d.arc([cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2], a0, a1, fill=ring, width=2)
            d.arc([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], a0, a1, fill=ring, width=1)
        d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(200, 30, 30, 255))
        return np.asarray(img).astype(float)

    def chalk(w, h, rng):
        t = _t((30, 34, 32), w, h, rng, 2)
        for y in range(4, t.shape[0] - 3, 5):
            for x in range(2, t.shape[1] - 3, 4):
                if rng.random() < 0.55:
                    t[y, x:x + 2, :3] = (200, 200, 196)
        return t
    wood = solid((50, 32, 22), 2, "t")
    return [B(0.30, 0.70, 0, 0.06, 1.50, 1.96, front=board, all=wood),
            B(0.12, 0.30, 0.0, 0.03, 1.50, 1.96, front=chalk, all=wood),
            B(0.70, 0.88, 0.0, 0.03, 1.50, 1.96, front=chalk, all=wood)]


def wall_tv():
    """A 1993 CRT on a steel wall bracket, high up: a grey case and bezel, a dark glass
    screen with a soft reflection; the bracket's wall plate wider than the set and its arm
    below it, both pale steel so they show against the wall."""
    def screen(w, h, rng):
        t = _t((138, 138, 136), w, h, rng, 2)                    # the bezel
        hh, ww = t.shape[:2]
        t[3:hh - 7, 3:ww - 4, :3] = np.array((30, 38, 42)) + rng.normal(0, 2, (hh - 10, ww - 7, 1))
        for k in range(5, ww - 8):                               # a reflection across its glass
            y = 5 + k // 3
            if y < hh - 9:
                t[y, k, :3] = (70, 84, 90)
        t[hh - 5:hh - 3, ww - 9:ww - 6, :3] = (210, 40, 40)      # its standby light
        t[hh - 5:hh - 3, 4:14, :3] *= 0.7                        # the controls
        return t
    case = solid((96, 96, 100), 2)
    steel = solid((168, 170, 172), 2)
    return [B(0.14, 0.86, 0, 0.03, 1.42, 1.66, all=steel),       # the bracket's wall plate, wider than the set
            B(0.20, 0.26, 0.03, 0.40, 1.60, 1.66, all=steel),    # its two arms out under the set
            B(0.74, 0.80, 0.03, 0.40, 1.60, 1.66, all=steel),
            B(0.22, 0.78, 0.12, 0.54, 1.66, 2.08, front=screen, all=case, top=solid((108, 108, 112), 2))]


# names.BREWERIES' WHITEBREAD read as a typo of the real brand (review 2026-10-29): the lightbox
# says WHITBRIDGE (names.py, a tracked file, is the place to change it for the fascias too)
LIGHTBOX_LABEL: dict = {}               # (names.BREWERIES says WHITBRIDGE itself now)


def lightbox(b):
    """A brewery's lightbox on the wall (3 squares, frame x 0..3: cut by _cut3): white
    acrylic, its name in the brewery's colour, a band of it under."""
    _k, label, ground, _ink, _w, _front = b
    label = LIGHTBOX_LABEL.get(_k, label)

    def face(w, h, rng):
        ww, hh = max(4, int(round(w * PXM))), max(4, int(round(h * PXM)))
        img = Image.new("RGBA", (ww, hh), (244, 244, 236, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([0, hh - 7, ww, hh], fill=ground + (255,))
        d.text((ww // 2, (hh - 7) // 2), label, font=FA._font("sans", 20), fill=ground + (255,), anchor="mm")
        t = np.asarray(img).astype(float)
        t[..., :3] = np.minimum(255, t[..., :3] * 1.05)
        return t
    return [B(0.05, 2.95, 0, 0.16, 2.25, 2.80, front=face, all=solid((200, 200, 196), 2))]


def steel_picnic():
    """A steel-framed picnic table on the patio, two squares along (frame x 0..2): a
    tube frame, green slats on the top and seats."""
    def slats(w, h, rng):
        t = _t(GREEN_SLAT, w, h, rng, 3)
        t[::6, :, :3] *= 0.55
        return t
    tube = solid(STEEL, 2)
    out = [B(0.1, 1.9, 0.27, 0.73, 0.70, 0.74, top=slats, all=solid(GREEN_SLAT, 2)),
           B(0.1, 1.9, 0.06, 0.30, 0.42, 0.45, top=slats, all=solid(GREEN_SLAT, 2)),
           B(0.1, 1.9, 0.70, 0.94, 0.42, 0.45, top=slats, all=solid(GREEN_SLAT, 2))]
    for x in (0.3, 1.66):
        out.append(B(x, x + 0.04, 0.1, 0.9, 0.38, 0.42, all=tube))                 # the cross tube
        for y in (0.12, 0.84):
            out.append(B(x, x + 0.04, y, y + 0.04, 0.0, 0.42, all=tube))           # its legs
        out.append(B(x, x + 0.04, 0.48, 0.52, 0.42, 0.70, all=tube))               # the table's post
    return out


def grille():
    """A galvanised security grille over a window (outside a wall: front out)."""
    def mesh(w, h, rng):
        t = _t((150, 154, 156), w, h, rng, 2)
        hh, ww = t.shape[:2]
        a = np.zeros((hh, ww))
        a[:, ::5] = 255
        a[::8, :] = 255
        a[:2, :], a[-2:, :], a[:, :2], a[:, -2:] = 255, 255, 255, 255
        t[..., 3] = a
        return t
    return [B(0.04, 0.96, 0.0, 0.03, 0.85, 2.15, front=mesh, all=solid((150, 154, 156), 2))]


def a_board(lines):
    """A chalked A-board on the pavement edge (a free-standing piece, front out)."""
    def face(w, h, rng):
        ww, hh = max(4, int(round(w * PXM))), max(4, int(round(h * PXM)))
        img = Image.new("RGBA", (ww, hh), (60, 40, 26, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([2, 2, ww - 3, hh - 3], fill=(32, 36, 34, 255))
        for k, ln in enumerate(lines):
            d.text((ww // 2, 12 + k * 17), ln, font=FA._font("sans", 11),
                   fill=[(240, 240, 230, 255), (240, 210, 90, 255), (220, 120, 120, 255)][k % 3], anchor="mm")
        return np.asarray(img).astype(float)
    wood = solid((80, 54, 34), 3, "t")
    return [B(0.22, 0.78, 0.44, 0.50, 0, 0.92, front=face, all=wood),
            B(0.24, 0.76, 0.30, 0.36, 0, 0.84, all=wood)]                       # its back leaf


# --- the parts: (name, maker, facings or parts, like per facing, CustomName, extra props, drop) --
INN_BOARD = ("REAL", "ALES", "FOOD")
ESTATE_BOARD = ("LIVE", "SPORT", "POOL")
FLOOR_LIKE = "floors_interior_carpet_01_0"
TABLETOP_DROP = ["IsSurfaceOffset", "IsTableTop", "IgnoreSurfaceSnap", "Surface"]
WALL_LIKE = (("S", "walls_decoration_01_35"), ("E", "walls_decoration_01_34"))   # WallOverlay, attachedN / attachedW


def parts(rng):
    """[(part name, key (facing / x0 ...), maker(), like, props, drop)] in slot order."""
    P = []

    def add(name, key, make, like, cname, props=(), drop=()):
        P.append((name, key, make, like, [["CustomName", cname]] + [list(p) for p in props], list(drop)))
    # the inn
    bar_like = {"N": "location_restaurant_bar_01_17", "W": "location_restaurant_bar_01_19",
                "S": "location_restaurant_bar_01_21", "E": "location_restaurant_bar_01_23"}
    for f in DIRS:
        add("inn_counter", f, lambda f=f: draw(counter("inn"), f, rng), bar_like[f], "Bar", [("Surface", "35")])
    tap_like = {"W": "location_restaurant_bar_01_32", "N": "location_restaurant_bar_01_33",
                "E": "location_restaurant_bar_01_34", "S": "location_restaurant_bar_01_35"}
    for f in DIRS:
        add("handpulls", f, lambda f=f: draw(handpulls(), f, rng), tap_like[f], "Beer Pumps", [("Surface", "35")])
    for f, like in (("S", "location_restaurant_bar_01_30"), ("E", "location_restaurant_bar_01_38")):
        add("inn_bar_back", f, lambda f=f: draw(bar_back("inn", rng), f, rng), like, "Bar Shelves")
    for along, likes in (("x", ("location_restaurant_bar_01_14", "location_restaurant_bar_01_15")),
                         ("y", ("location_restaurant_bar_01_13", "location_restaurant_bar_01_12"))):
        for k in range(2):
            add("settle", f"{along}_{k}", lambda along=along, k=k: draw(settle(), "S" if along == "x" else "T", rng, k),
                likes[k], "Settle")
    for along, likes in (("x", ("location_restaurant_bar_01_14", "location_restaurant_bar_01_15")),
                         ("y", ("location_restaurant_bar_01_13", "location_restaurant_bar_01_12"))):
        for k in range(2):
            add("inn_banquette", f"{along}_{k}",
                lambda along=along, k=k: draw(banquette("inn"), "S" if along == "x" else "T", rng, k), likes[k], "Banquette")
    add("inn_table", "all", lambda: pub_table("inn", rng), "furniture_tables_high_01_23", "Pub Table", [("Surface", "24")])
    for f, like in (("S", "fixtures_fireplaces_01_2"), ("E", "fixtures_fireplaces_01_3")):
        add("inglenook", f, lambda f=f: draw(fireplace(rng), f, rng), like, "Inglenook Fireplace")
    for f, like in (("S", "walls_decoration_01_35"), ("E", "walls_decoration_01_34")):
        add("hunting_prints", f, lambda f=f: draw(prints(), f, rng), like, "Hunting Prints")
    for f, like in (("S", "walls_decoration_01_35"), ("E", "walls_decoration_01_34")):
        add("horse_brasses", f, lambda f=f: draw(brasses(), f, rng), like, "Horse Brasses")
    for f, like in WALL_LIKE:
        add("hanging_basket", f, lambda f=f: _turned(hanging_basket(rng), f), like, "Hanging Basket")
    add("inn_carpet", "all", lambda: carpet("inn", rng), FLOOR_LIKE, "Pub Carpet")
    # the estate pub
    est_like = {"N": "location_restaurant_bar_01_1", "W": "location_restaurant_bar_01_3",
                "S": "location_restaurant_bar_01_5", "E": "location_restaurant_bar_01_7"}
    for f in DIRS:
        add("estate_counter", f, lambda f=f: draw(counter("estate"), f, rng), est_like[f], "Bar", [("Surface", "35")])
    for f in DIRS:
        add("keg_font", f, lambda f=f: draw(keg_font(), f, rng), tap_like[f], "Keg Font", [("Surface", "35")])
    for f, like in (("S", "appliances_refrigeration_01_22"), ("E", "appliances_refrigeration_01_23")):
        add("estate_bar_back", f, lambda f=f: draw(bar_back("estate", rng), f, rng), like, "Bottle Cooler",
            [("Surface", "27")])
    fm_like = {"S": "recreational_01_16", "E": "recreational_01_17", "W": "recreational_01_18", "N": "recreational_01_19"}
    for f in DIRS:
        add("fruit_machine", f, lambda f=f: draw(fruit_machine(), f, rng), fm_like[f], "Fruit Machine")
    for along, likes in (("x", ("recreational_01_2", "recreational_01_3")), ("y", ("recreational_01_7", "recreational_01_6"))):
        for k in range(2):
            add("pool_table", f"{along}_{k}",
                lambda along=along, k=k: draw(pool_table(rng), "S" if along == "x" else "T", rng, k), likes[k], "Pool Table",
                [("Surface", "24")])
    for f, like in (("S", "walls_decoration_01_35"), ("E", "walls_decoration_01_34")):
        add("dartboard", f, lambda f=f: draw(dartboard(), f, rng), like, "Dartboard")
    for f, like in (("S", "appliances_television_01_1"), ("E", "appliances_television_01_0")):
        add("wall_tv", f, lambda f=f: draw(wall_tv(), f, rng), like, "Television", drop=TABLETOP_DROP)
    for along, likes in (("x", ("location_restaurant_bar_01_14", "location_restaurant_bar_01_15")),
                         ("y", ("location_restaurant_bar_01_13", "location_restaurant_bar_01_12"))):
        for k in range(2):
            add("vinyl_bench", f"{along}_{k}",
                lambda along=along, k=k: draw(banquette("estate"), "S" if along == "x" else "T", rng, k), likes[k], "Bench Seat")
    add("estate_table", "all", lambda: pub_table("estate", rng), "furniture_tables_high_01_23", "Pub Table",
        [("Surface", "23")])
    add("estate_lino", "all", lambda: carpet("estate", rng), FLOOR_LIKE, "Lino")
    # outside
    for b in NM.BREWERIES:
        for f in ("S", "E"):
            for k in range(3):
                add(f"lightbox_{b[0]}", f"{f}_{k}", lambda b=b, f=f, k=k: _cut3(lightbox(b), f, k, rng),
                    dict(WALL_LIKE)[f], "Pub Sign")
    for along in ("x", "y"):
        for k in range(2):
            add("steel_picnic", f"{along}_{k}", lambda along=along, k=k: draw(steel_picnic(), "S" if along == "x" else "T", rng, k),
                None, "Picnic Bench", [("solidtrans", "")])
    for f, like in WALL_LIKE:
        add("grille", f, lambda f=f: draw(grille(), f, rng), like, "Window Grille")
    for kind, lines in (("inn", INN_BOARD), ("estate", ESTATE_BOARD)):
        for f in ("S", "E"):
            add(f"a_board_{kind}", f, lambda f=f, lines=lines: draw(a_board(lines), f, rng), None, "A-Board",
                [("solidtrans", "")])
    return P


def _turned(sprite_depth, facing):
    """A Sprite drawn facing S (on a north wall), mirrored to face E (on a west wall):
    the square's diamond is symmetric about its upright middle, and the mirror swaps the
    wall it hangs on (lighting: near enough for a basket)."""
    t, d = sprite_depth
    if facing == "S":
        return t, d
    return np.ascontiguousarray(t[:, ::-1]), np.ascontiguousarray(d[:, ::-1])


def _cut3(boxes, facing, k, rng):
    """Square k of a three-square wall piece: along x on a north wall (S: square 0 the west
    one), along y on a west wall (E: square 0 the north one). The camera sees a west wall's
    face with north on its right, so on E the board is cut from its far end: square 0 (north)
    holds the board's last third, and the lettering reads left to right on screen."""
    if facing == "E":
        k = 2 - k
    s = FP.Sprite()
    out = []
    for x0, x1, y0, y1, z0, z1, texs in boxes:
        # cut the face's texture with the box: draw the whole face's texture once
        whole = {key: (t(x1 - x0, z1 - z0, rng) if key != "top" and callable(t) else t) for key, t in texs.items()}
        lo, hi = max(x0, k), min(x1, k + 1)
        if hi <= lo:
            continue
        cut = {}
        for key, t in whole.items():
            if isinstance(t, np.ndarray) and key == "front":
                ww = t.shape[1]
                a, b = int(round((lo - x0) / (x1 - x0) * ww)), int(round((hi - x0) / (x1 - x0) * ww))
                cut[key] = t[:, a:b].copy()
            else:
                cut[key] = t
        if lo > x0:                                              # no end face where the run goes on
            cut["left"] = None
        if hi < x1:
            cut["right"] = None
        out.append((lo - k, hi - k, y0, y1, z0, z1, cut))
    del s
    # E: part 0 is the run's north square - Build lays a wall run's pieces low x / y first
    # (regional_uk.fascia_tiles), so a west wall's run starts at its north end and reads on
    return draw(out, facing, rng)



# --- interior wall finishes: whole wall sets Build picks per room ----------------------------
# Sheet walls_commercial_uk_02_pub, laid out as vanilla's walls_interior_house_04: each block
# of 16 slots holds two sets, at its base +0 and +4. A set's slots are vanilla's: +0 W wall,
# +1 N wall, +2 the NW corner, +3 the SE post, +8 W window, +9 N window, +10 W door, +11 N door
# (catalog._wall_style(sheet, base) reads exactly these). Each slot is cut to the outline of
# walls_interior_house_04's same slot (wall_kit.paint, no vanilla pixel kept) and takes that
# slot's properties (.slots.json: its name; pack.py drops IsPaintable, so painting a panelled
# wall does not swap in vanilla's plaster, and maps CornerNorthWall / CornerWestWall to ours).
WALL_SHEET = "walls_commercial_uk_02_pub"
WALL_LIKE_SHEET = "walls_interior_house_04"
ROW = lambda m: int(round(WK.STOREY - m * PXM))          # a height in m -> the storey texture's row (0 at its top)


def _face_tex(make):
    """A storey-high texture for both faces (192 rows; columns 0-63 the west face, 64-127 the
    north), from make(rng) -> (192, 64, 3): the same finish on both, as wall_kit's."""
    def tex(rng):
        a = make(rng)
        return np.concatenate([a, make(rng)], 1)
    return tex


def _plain(rgb, grain=2.5):
    def make(rng):
        return np.ones((WK.STOREY, 64, 3)) * np.array(rgb, float) + rng.normal(0, grain, (WK.STOREY, 64, 1))
    return make


def _artex(rgb):
    """Artex: a stippled, swirled plaster, painted (soft light-and-shade, no colour noise)."""
    def make(rng):
        yy, xx = np.mgrid[0:WK.STOREY, 0:64]
        swirl = np.sin((xx * 0.55 + np.sin(yy * 0.35) * 3)) * np.cos(yy * 0.42 + np.sin(xx * 0.3) * 2)
        t = np.ones((WK.STOREY, 64, 3)) * np.array(rgb, float)
        t *= (1 + 0.05 * swirl + rng.normal(0, 0.025, (WK.STOREY, 64)))[..., None]
        return t
    return make


def _flock(ground, figure=None):
    """Flock paper: a damask figure every 16 px across, 24 rows down, dropped half a repeat
    (16 divides the face's 64: it runs on across squares), its pile a shade darker."""
    def make(rng):
        yy, xx = np.mgrid[0:WK.STOREY, 0:64]
        u = (xx % 16) - 8
        v = ((yy + 12 * ((xx // 16) % 2)) % 24) - 12
        lobe = ((u / 5.5) ** 2 + (v / 9.5) ** 2 < 1) & ~((u / 2.6) ** 2 + (v / 5.5) ** 2 < 1)
        stem = (abs(u) < 1) & (abs(v) < 11)
        t = np.ones((WK.STOREY, 64, 3)) * np.array(ground, float) + rng.normal(0, 2.5, (WK.STOREY, 64, 1))
        m = lobe | stem
        # the pile only 12% darker than the ground (review: at 25% it read as rows of beans)
        t[m] = np.array(ground, float) * 0.88 + rng.normal(0, 2.5, (m.sum(), 1))
        return t
    return make


def _anaglypta(paint):
    """Anaglypta: embossed paper painted one colour, its raised figure lit at the top and
    shadowed underneath (a lattice of small lozenges every 8 px)."""
    def make(rng):
        yy, xx = np.mgrid[0:WK.STOREY, 0:64]
        d = abs((xx % 8) - 4) + abs((yy % 8) - 4)
        t = np.ones((WK.STOREY, 64, 3)) * np.array(paint, float) + rng.normal(0, 1.5, (WK.STOREY, 64, 1))
        t[d == 3] *= 1.08
        t[d == 4] *= 0.9
        t[(d < 2)] *= 1.04
        return t
    return make


def _oak_panels(rgb=OAK, top_m=0.95, panel=32, rail=4):
    """Oak panelling from the floor to top_m: a skirting, fielded panels a half metre wide
    (32 px: two a square), muntins and rails, every edge's moulding lit or shadowed."""
    def make(rng):
        h0 = ROW(top_m)
        t = np.ones((WK.STOREY, 64, 3)) * np.array(rgb, float)
        t *= (1 + 0.06 * rng.normal(0, 1, (1, 64)))[..., None]                 # its upright grain
        t += rng.normal(0, 2.5, (WK.STOREY, 64, 1))
        t[:h0] = 0
        for x0 in range(0, 64, panel):
            a, b, c, d = x0 + rail, x0 + panel - rail, h0 + rail + 1, WK.STOREY - 10
            if d - c < 6:
                continue
            t[c:d, a:b] *= 1.10                                                 # the raised field
            t[c, a:b] *= 1.3
            t[c:d, a] *= 1.2
            t[d - 1, a:b] *= 0.62
            t[c:d, b - 1] *= 0.7
        t[WK.STOREY - 8:] = np.array(rgb, float) * 0.78                        # the skirting
        t[WK.STOREY - 8] *= 1.3
        return t
    return make


def _dado(lower, upper, rail_rgb, rail_m=0.95, plate_m=None, beam=None):
    """A lower finish to the dado rail, an upper above it; a rail (3 px, lit at the top);
    a plate rail (a shelf's edge with a shadow under) at plate_m; a dark beam at the top."""
    def make(rng):
        t = upper(rng)
        lo = lower(rng)
        r = ROW(rail_m)
        t[r:] = lo[r:]
        t[r - 2:r + 1] = np.array(rail_rgb, float)
        t[r - 2] *= 1.35
        t[r + 1] *= 0.6
        if plate_m:
            q = ROW(plate_m)
            t[q - 3:q] = np.array(rail_rgb, float)
            t[q - 3] *= 1.35
            t[q:q + 3] *= 0.72                                                  # its shadow on the paper
        if beam:
            t[:10] = np.array(beam, float) + rng.normal(0, 3, (10, 64, 1))
            t[9] *= 0.6
        return t
    return make


def _tiles(rgb, size=8, grout=(176, 172, 160)):
    """Glazed wall tiles (8 px, 12.5 cm), each a little off in tone, a gloss streak on some."""
    def make(rng):
        t = np.ones((WK.STOREY, 64, 3)) * np.array(rgb, float)
        for y in range(0, WK.STOREY, size):
            for x in range(0, 64, size):
                t[y:y + size, x:x + size] *= rng.uniform(0.95, 1.04)
                if rng.random() < 0.2:
                    t[y + 1, x + 1:x + size - 2] *= 1.08
        t[::size] = grout
        t[:, ::size] = grout
        return t
    return make


def _laminate(rgb=(132, 92, 58)):
    """Wood-effect laminate boarding: strips 10 cm wide (64 / 10: 6 px and a few 7), its
    printed grain, a dark groove between."""
    def make(rng):
        t = np.ones((WK.STOREY, 64, 3)) * np.array(rgb, float)
        edges = np.linspace(0, 64, 11).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            t[:, a:b] *= rng.uniform(0.9, 1.08)
            t[:, a:b] *= (1 + 0.05 * np.sin(np.arange(WK.STOREY) * rng.uniform(0.2, 0.5) + rng.uniform(0, 6)))[:, None, None]
            t[:, a] *= 0.55
        t[WK.STOREY - 7:] = np.array((60, 44, 34), float)                      # a dark plastic skirting
        return t
    return make


MAGNOLIA, PEACH, SAGE = (230, 220, 196), (214, 184, 156), (170, 172, 146)
FLOCK_RED, FLOCK_RED_FIG = (118, 28, 34), (88, 18, 26)
FLOCK_GREEN, FLOCK_GREEN_FIG = (40, 72, 52), (28, 52, 38)
CREAM_PAINT = (222, 208, 176)
BEAM = (46, 32, 22)

# (key, what it is, texture): appended only - a set's place fixes its base (block 16 * (i // 2), +4 the second)
WALL_SETS = [
    ("inn_dado_flock_red", "oak dado and rail, red flock above, a plate rail and a dark beam",
     _dado(_oak_panels(), _flock(FLOCK_RED, FLOCK_RED_FIG), OAK_LIGHT, plate_m=2.05, beam=BEAM)),
    ("inn_dado_flock_green", "oak dado and rail, green flock above, a plate rail",
     _dado(_oak_panels(), _flock(FLOCK_GREEN, FLOCK_GREEN_FIG), OAK_LIGHT, plate_m=2.05)),
    ("inn_dado_anaglypta", "oak dado and rail, cream-painted Anaglypta above, a dark beam",
     _dado(_oak_panels(), _anaglypta(CREAM_PAINT), OAK_LIGHT, beam=BEAM)),
    ("inn_oak_full", "oak panelling to 2.2 m, a cornice and cream plaster over it",
     _dado(_oak_panels(top_m=2.2), _plain(CREAM_PAINT), OAK_LIGHT, rail_m=2.2)),
    ("estate_artex_magnolia", "magnolia-painted Artex, a plain skirting",
     _dado(_plain((200, 196, 186)), _artex(MAGNOLIA), (214, 210, 200), rail_m=0.10)),
    ("estate_dado_laminate", "wood-effect laminate dado, a plastic rail, sage emulsion above",
     _dado(_laminate(), _artex(SAGE), (96, 66, 44), rail_m=1.0)),
    ("estate_tiled", "white glazed tiles to 1.2 m (by the bar, the toilets), magnolia above",
     _dado(_tiles((236, 236, 230)), _plain(MAGNOLIA), (60, 120, 110), rail_m=1.2)),
    ("estate_artex_peach", "a dull peach Artex, a laminate dado",
     _dado(_laminate((116, 80, 52)), _artex(PEACH), (90, 62, 40), rail_m=0.95)),
]
WALL_SLOTS = (0, 1, 2, 3, 8, 9, 10, 11)


def wall_base(i: int) -> int:
    return 16 * (i // 2) + 4 * (i % 2)


REVEAL_SHADE = 0.68        # a window's or door's reveal, of the face's light (vanilla house_04: 0.61-0.72)
REVEAL_CUT = 0.85          # a vanilla pixel this much darker than its face's median is its reveal
TOP_SHADE = 0.72           # the wall's thin top, darker than TOP_LIGHT gives (vanilla's interior top)


def _wall_post(tile, mask, tex, like):
    """wall_kit.paint's piece, finished for an interior wall (wall_kit unchanged):
    - the rows under the storey's foot (vanilla's outline runs a pixel or two past it) take
      the texture's bottom row, not its top row (paint wraps them on for exterior storeys:
      inside it showed a pale line of paper under the skirting);
    - the reveals of a window or door shaded as vanilla's (read off vanilla's piece: its
      pixels darker than its face's median), where paint's one-pixel rim left them paper-thin;
    - the wall's top cap darkened towards vanilla's."""
    out = tile.astype(float)
    alpha = mask[..., 3] > 0
    xs_all = np.nonzero(alpha.any(0))[0]
    split = 999 if len(xs_all) and xs_all.max() <= 67 else (-1 if len(xs_all) and xs_all.min() >= 58 else 64)
    lum = mask[..., :3].astype(float).mean(-1)
    cols = np.arange(F.TILE_W)[None, :]
    for side, here_cols in (("W", cols < split), ("N", cols >= split)):
        u, v, _panel, _dep = WK.FACES[side]
        here = alpha & here_cols
        if not here.any():
            continue
        light = W.EAST_LIGHT if side == "W" else 1.0
        foot = here & (v >= WK.STOREY)
        if foot.any():
            off = 0 if side == "W" else 64
            out[foot, :3] = tex[WK.STOREY - 1, u[foot] + off] * light
        top = here & (v < 0)
        out[top, :3] *= TOP_SHADE
        if like % 16 >= 8:                                      # a window or door piece
            face = here & ~top & ~foot
            med = np.median(lum[face]) if face.any() else 0
            reveal = face & (lum < med * REVEAL_CUT)
            vi = np.clip(v[reveal], 0, WK.STOREY - 1).astype(int)
            out[reveal, :3] = tex[vi, u[reveal] + (0 if side == "W" else 64)] * light * REVEAL_SHADE
    return np.clip(out, 0, 255).astype(np.uint8)


def build_walls() -> dict:
    """The wall sets' sheet, its .slots.json (each slot named for its vanilla piece) and
    the sets' bases for Build (built/pub_decor.json "walls")."""
    rng = np.random.default_rng(1993)
    n = 16 * ((len(WALL_SETS) + 1) // 2)
    tiles, slots = [None] * n, [None] * n
    out = {}
    for i, (key, _what, make) in enumerate(WALL_SETS):
        tex = _face_tex(make)(rng)
        base = wall_base(i)
        for k in WALL_SLOTS:
            like = (i % 2) * 4 + k                                   # the same slot of vanilla's block
            mask = WK.vanilla_tile(WALL_LIKE_SHEET, like)
            tile, _d = WK.paint(mask, tex)
            tiles[base + k] = _wall_post(tile, mask, tex, like)
            slots[base + k] = f"{WALL_LIKE_SHEET}_{like}"
        n_ = lambda k: f"{WALL_SHEET}_{base + k:03d}"            # padded, as catalog._wall_style writes them
        out[key] = {"sheet": WALL_SHEET, "base": base,
                    "tiles": {"West": n_(0), "North": n_(1), "NorthWest": n_(2), "SouthEast": n_(3),
                              "WestWindow": n_(8), "NorthWindow": n_(9), "WestDoor": n_(10), "NorthDoor": n_(11)}}
    blank = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    WK.F.write_sheet(WK.sheet_file(WALL_SHEET + ".png"), [t if t is not None else blank for t in tiles])
    with open(WK.sheet_file(WALL_SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    print("wrote", WALL_SHEET, len(WALL_SETS), "sets")
    return out


# --- write ------------------------------------------------------------------------------------
def build() -> dict:
    rng = np.random.default_rng(1993)
    tiles, depths, slots = [], [], []
    built = {"sheet": SHEET, "parts": {}}
    for name, key, make, like, props, drop in parts(rng):
        t, d = make()
        built["parts"].setdefault(name, {})[key] = f"{SHEET}_{len(tiles)}"
        tiles.append(t)
        depths.append(d)
        slot = {"props": props}
        if like:
            slot["like"] = like
        if drop:
            slot["drop"] = drop
        slots.append(slot)
    WK.F.write_sheet(WK.sheet_file(SHEET + ".png"), tiles)
    WK.F.write_sheet(WK.sheet_file(f"DEPTH_{SHEET}.png"), [W.depth_tile(t, d) for t, d in zip(tiles, depths)])
    with open(WK.sheet_file(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    os.makedirs(FA.BUILT, exist_ok=True)
    built["walls"] = build_walls()
    with open(os.path.join(FA.BUILT, "pub_decor.json"), "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1)
    print("wrote", SHEET, len(tiles))
    return built


# --- previews: an interior and an exterior of each kind ---------------------------------------
BG = (54, 56, 54)


def _tile(cache, name):
    sheet, k = name.rsplit("_", 1)
    if sheet not in cache:
        path = WK.sheet_file(sheet + ".png")
        cache[sheet] = Image.open(path if os.path.exists(path) else os.path.join(WK.VANILLA, sheet + ".png")).convert("RGBA")
    img, k = cache[sheet], int(k)
    cols = img.width // 128
    r, c = divmod(k, cols)
    return img.crop((c * 128, r * 256, c * 128 + 128, r * 256 + 256))


def _render(lay, cache, size=(1500, 1000), origin=(700, 260)):
    """lay: (x, y, order, tile, lift px) drawn as the game draws, square by square."""
    img = Image.new("RGBA", size, BG + (255,))
    ox, oy = origin
    for x, y, _o, name, lift in sorted(lay, key=lambda q: (0 if q[2] < 0 else 1, q[0] + q[1], q[0], q[2])):
        img.alpha_composite(_tile(cache, name), (ox + 64 * (x - y), oy + 32 * (x + y) - lift))
    a = np.asarray(img).astype(int)
    ys, xs = np.nonzero(np.abs(a[..., :3] - np.array(BG)).sum(-1) > 6)
    return img.crop((max(0, xs.min() - 8), max(0, ys.min() - 8), xs.max() + 8, ys.max() + 8))


def _room(lay, w, h, floor, wall, door=None, window=None):
    """A room w x h squares, its floor, walls on its north and west edges from a wall set's
    tiles (wall: a tile-entry dict, built["walls"][key]["tiles"]); a door on the west wall at
    row `door` (vanilla's door and frame in it), a window on the north wall at column `window`."""
    t = wall
    for x in range(w):
        for y in range(h):
            lay.append((x, y, -1, floor, 0))
    for x in range(1, w):
        lay.append((x, 0, 0, t["NorthWindow"] if x == window else t["North"], 0))
        if x == window:
            lay.append((x, 0, 1, "fixtures_windows_01_1", 0))
    for y in range(1, h):
        lay.append((0, y, 0, t["WestDoor"] if y == door else t["West"], 0))
        if y == door:
            lay.append((0, y, 1, "fixtures_doors_frames_01_0", 0))
            lay.append((0, y, 2, "fixtures_doors_01_0", 0))
    lay.append((0, 0, 0, t["NorthWest"], 0))


def _preview(built):
    os.makedirs(SM.PREVIEW, exist_ok=True)
    cache = {}
    p = built["parts"]
    wl = {k: v["tiles"] for k, v in built["walls"].items()}

    # the inn's bar: a room 8 x 6, the counter across it two squares in, the back bar behind
    lay = []
    _room(lay, 8, 6, p["inn_carpet"]["all"], wl["inn_dado_flock_red"], door=2, window=7)
    for x in range(2, 7):
        lay.append((x, 0, 1, p["inn_bar_back"]["S"], 0))
        lay.append((x, 2, 1, p["inn_counter"]["S"], 0))
        if x in (3, 5):
            lay.append((x, 2, 2, p["handpulls"]["S"], 0))
    lay.append((1, 0, 1, p["hunting_prints"]["S"], 0))
    lay.append((0, 1, 1, p["horse_brasses"]["E"], 0))
    lay.append((0, 3, 1, p["inglenook"]["E"], 0))
    for k in range(2):
        lay.append((0, 4 + k, 1, p["settle"][f"y_{k}"], 0))
    lay.append((1, 4, 1, p["inn_table"]["all"], 0))
    lay.append((4, 4, 1, p["inn_table"]["all"], 0))
    lay.append((3, 4, 1, "furniture_seating_indoor_02_4", 0))
    lay.append((5, 4, 1, "furniture_seating_indoor_02_6", 0))
    lay.append((4, 3, 1, "location_restaurant_bar_01_25", 0))
    _save(_render(lay, cache), "pub_inn_interior")

    # the estate pub's lounge: room 9 x 7 of lino, the long bar, pool table, fruit machine, darts, TV
    lay = []
    _room(lay, 9, 7, p["estate_lino"]["all"], wl["estate_dado_laminate"], door=2, window=8)
    for x in range(1, 8):
        lay.append((x, 0, 1, p["estate_bar_back"]["S"], 0))
        lay.append((x, 2, 1, p["estate_counter"]["S"], 0))
        if x in (2, 5):
            lay.append((x, 2, 2, p["keg_font"]["S"], 0))
    lay.append((0, 4, 1, p["wall_tv"]["E"], 0))
    lay.append((0, 1, 1, p["dartboard"]["E"], 0))
    lay.append((0, 3, 1, p["fruit_machine"]["E"], 0))
    for k in range(2):
        lay.append((0, 5 + k, 1, p["vinyl_bench"][f"y_{k}"], 0))
    lay.append((1, 5, 1, p["estate_table"]["all"], 0))
    for k in range(2):
        lay.append((4 + k, 5, 1, p["pool_table"][f"x_{k}"], 0))
    lay.append((7, 4, 1, p["estate_table"]["all"], 0))
    lay.append((8, 4, 1, "furniture_seating_indoor_02_6", 0))
    _save(_render(lay, cache), "pub_estate_interior")

    # every wall set: a corner of a room 4 x 3 with a door and a window, side by side
    rooms = []
    for key in built["walls"]:
        lay = []
        _room(lay, 4, 3, p["inn_carpet"]["all"] if key.startswith("inn") else p["estate_lino"]["all"], wl[key],
              door=2, window=2)
        img = _render(lay, cache)
        ImageDraw.Draw(img).text((6, 4), key, fill=(255, 255, 210))
        rooms.append(img)
    sheet = Image.new("RGBA", (4 * max(r.width for r in rooms) + 30, 2 * max(r.height for r in rooms) + 20), BG + (255,))
    for i, r in enumerate(rooms):
        sheet.alpha_composite(r, (10 + (i % 4) * (r.width + 6), 10 + (i // 4) * (r.height + 6)))
    _save(sheet, "pub_walls_sets")

    # the inn's front: brick, its windows, a door, hanging baskets, a board, the benches
    lay = []
    wall = "walls_house_uk_01_brick_flemish"
    for x in range(-3, 9):
        for y in range(-1, 6):
            lay.append((x, y, -1, "blends_natural_01_16" if y >= 2 else "floors_exterior_street_01_16", 0))
    for x in range(1, 8):                                         # the front: a north edge of row 0, facing south
        lay.append((x, 0, 0, f"{wall}_{11 if x == 4 else 9 if x % 2 else 1}", 0))
        lay.append((x, 0, 0, f"{wall}_{9 if x % 2 else 1}", 192))
        if x in (2, 6):
            lay.append((x, 0, 1, p["hanging_basket"]["S"], 0))
    lay.append((4, 0, 1, "fixtures_doors_01_1", 0))
    lay.append((5, 1, 1, p["a_board_inn"]["S"], 0))
    for k in range(2):
        lay.append((1 + k, 3, 1, f"commercial_pub_uk_01_{k}", 0))
        lay.append((5 + k, 3, 1, f"commercial_pub_uk_01_{k}", 0))
    _save(_render(lay, cache, origin=(800, 300)), "pub_inn_exterior")

    # the estate pub's front: one storey of brown 70s brick, its lightbox, grilles, patio tables
    lay = []
    wall = "walls_house_uk_02_brick_brown_70s"
    for x in range(-3, 10):
        for y in range(-1, 6):
            lay.append((x, y, -1, "floors_exterior_street_01_16", 0))
    for x in range(1, 9):
        lay.append((x, 0, 0, f"{wall}_{11 if x == 5 else 9 if x % 3 else 1}", 0))
        if x % 3 and x != 5:
            lay.append((x, 0, 1, p["grille"]["S"], 0))
    lay.append((5, 0, 1, "fixtures_doors_01_1", 0))
    for k in range(3):
        lay.append((4 + k, 0, 2, p["lightbox_whitebread"][f"S_{k}"], 0))
    lay.append((6, 1, 1, p["a_board_estate"]["S"], 0))
    for k in range(2):
        lay.append((1 + k, 3, 1, p["steel_picnic"][f"x_{k}"], 0))
        lay.append((6 + k, 3, 1, p["steel_picnic"][f"x_{k}"], 0))
    lay.append((8, 2, 1, "trashcontainers_01_1", 0))
    _save(_render(lay, cache, origin=(800, 300)), "pub_estate_exterior")

    # every tile at 1x on a grey ground, labelled by part: the reviewer's sheet
    names = [(n, k, t) for n, d in p.items() for k, t in d.items()]
    cols = 10
    img = Image.new("RGBA", (cols * 128, ((len(names) + cols - 1) // cols) * 270), (96, 100, 96, 255))
    d = ImageDraw.Draw(img)
    for i, (n, k, t) in enumerate(names):
        r, c = divmod(i, cols)
        img.alpha_composite(_tile(cache, t), (c * 128, r * 270))
        d.text((c * 128 + 2, r * 270 + 256), f"{n[:14]} {k}", fill=(255, 255, 210))
    img.save(os.path.join(SM.PREVIEW, "pub_decor_tiles.png"))


def _save(img, name):
    img.save(os.path.join(SM.PREVIEW, name + ".png"))
    img.resize((img.width // 2, img.height // 2), Image.LANCZOS).save(os.path.join(SM.PREVIEW, name + "_game_scale.png"))


def main(argv) -> int:
    built = build()
    if "--preview" in argv:
        _preview(built)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
