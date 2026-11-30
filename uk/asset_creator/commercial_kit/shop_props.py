"""Shared drawing for the small shops' fittings (chippy.py, corner_shop.py).

A fitting is drawn as farm_props.py and petrol.py draw theirs - flat faces in metres
(a square is a metre, a storey 3 m: wx east, wy south, z up) through walls.py's camera
and light, each pixel's depth into the DEPTH_ sheet - with two additions:

- a depth test: every face is drawn only where it is nearer the camera than what is
  there already (walls._draw paints over whatever was drawn before it, so a sorted list
  of faces broke on a counter's small things standing on its long top);
- facings: a fitting is built once in its own frame, its back on the frame's north edge
  and its front looking south (Build's "N": against a north wall, catalog.FURNITURE's
  key is the wall a piece stands against), and turned to W, S and E. A fitting k squares
  long runs along the frame's x and is cut a square a piece; the parts are keyed as
  catalog.FURNITURE keys them ("dx,dy" from the piece's north-west square).

Wall finishes (wall_set) are painted into vanilla's interior wall outlines with
wall_kit.paint, the way the housing kits paint their outside walls.
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import farm_props as FP  # noqa: E402
import fascias as FA  # noqa: E402

WK, W, F = FP.WK, FP.W, FP.F
PREVIEW = FP.SM.PREVIEW
BUILT = FA.BUILT
VIEW = FP.VIEW
T = WK.T                                   # a wall's thickness as vanilla draws it: a wall piece's face

ORIENTS = ("W", "N", "E", "S")
# vanilla's south / east wall pictures the back pieces take their properties from are mirrors:
# none of ours is one (review 2026-10-29)
MIRRORS = {"walls_decoration_01_38", "walls_decoration_01_39"}
MIRROR_DROP = ("IsMirror", "MaterialType")
UP = np.array([0.0, 0.0, 1.0])


# --- textures -----------------------------------------------------------------------------------

def flat(rgb, rng, n=16, grain=2.0):
    return FP._tex(rgb, rng, n=n, grain=grain)


def steel(rng, w=32, h=32, rgb=(150, 154, 156), grain=3.0, streaks=True):
    """Brushed stainless: mid grey, fine streaks along the rows, a few bright specular streaks
    (review 2026-10-29: it read white at vanilla's light; vanilla's steel is about 120-150)."""
    t = np.ones((h, w, 4)) * 255.0
    t[..., :3] = np.array(rgb, float)
    t[..., :3] *= (1 + rng.normal(0, 0.03, (h, 1, 1)))
    t[..., :3] *= np.linspace(1.04, 0.92, h)[:, None, None]
    t[..., :3] += rng.normal(0, grain * 0.4, (h, w, 1))
    if streaks:
        for _ in range(max(1, w // 24)):
            c = int(rng.integers(0, w))
            band = np.exp(-0.5 * ((np.arange(w) - c) / max(1.0, w / 40)) ** 2)
            t[..., :3] += (38 * band)[None, :, None]
        bright = rng.random((h, 1)) < 0.08
        t[..., :3] += bright[..., None] * 16
    return np.clip(t, 0, 255)


def glazed_tiles(h, w, size, rgb, rng, grout=(176, 174, 166), shade=0.035, x0=0.0, y0=0.0):
    """Glazed square wall tiles `size` px (float: seamless when it divides w), RGB float (h, w, 3);
    each tile its own slight tone, a lit edge along its top and left, a grout line."""
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    tx, ty = np.floor((xx + x0) / size), np.floor((yy + y0) / size)
    fx, fy = ((xx + x0) / size) % 1, ((yy + y0) / size) % 1
    seed = (tx * 7919 + ty * 104729) % 997
    tone = 1 + shade * (np.sin(seed * 12.9898) * 0.5)
    out = np.array(rgb, float)[None, None, :] * tone[..., None]
    out = out + rng.normal(0, 1.0, (h, w, 1))
    gl = 1.0 / size
    lit = (fx < 2 * gl) | (fy < 2 * gl)
    out[lit] = np.minimum(out[lit] * 1.06 + 6, 255)
    g = (fx > 1 - gl) | (fy > 1 - gl)
    out[g] = np.array(grout, float)
    return np.clip(out, 0, 255)


def text_image(w, h, ground, lines, pad=2):
    """A board w x h px (64 px a metre): `lines` = [(text, face, size, ink, (x, y), anchor)]."""
    img = Image.new("RGBA", (w, h), tuple(ground) + (255,))
    d = ImageDraw.Draw(img)
    for text, face, size, ink, xy, anchor in lines:
        d.text(xy, text, font=FA._font(face, size), fill=tuple(ink) + (255,), anchor=anchor)
    return img


def arr(img) -> np.ndarray:
    return np.asarray(img.convert("RGBA")).astype(float)


# --- the depth-tested painter ---------------------------------------------------------------------

def _proj(p):
    return np.array([63 + W.PX * (p[0] - p[1]), 192 + W.PX / 2 * (p[0] + p[1]) - W.PX * p[2]])


_YS, _XS = np.mgrid[0:F.TILE_H, 0:F.TILE_W] + 0.5


def zdraw(out, depth, o, a, b, tex, light):
    """walls._draw with a depth test: o + s a + t b (s, t in 0..1), tex rows along t."""
    o, a, b = (np.asarray(v, float) for v in (o, a, b))
    so, sa, sb = _proj(o), _proj(o + a) - _proj(o), _proj(o + b) - _proj(o)
    try:
        m = np.linalg.inv(np.stack([sa, sb], 1))
    except np.linalg.LinAlgError:
        return                                            # edge-on: a line, nothing to paint
    s, t = np.einsum("ij,jyx->iyx", m, np.stack([_XS - so[0], _YS - so[1]]))
    inside = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
    if not inside.any():
        return
    h, w = tex.shape[:2]
    texel = tex[np.clip((t * h).astype(int), 0, h - 1), np.clip((s * w).astype(int), 0, w - 1)]
    p = o[:, None, None] + s * a[:, None, None] + t * b[:, None, None]
    value = W.DEPTH_V0 - W.DEPTH_ALONG * (p[0] + p[1]) - W.DEPTH_UP * p[2]
    inside &= texel[..., 3] > 127
    inside &= np.isnan(depth) | (value < depth + 1e-6)
    out[inside, :3] = np.clip(texel[..., :3] * light, 0, 255)[inside]
    out[inside, 3] = 255
    depth[inside] = value[inside]


def zglass(out, depth, o, a, b, tex, alpha):
    """A pane blended over what is drawn behind it (not into the depth: what is behind stays
    the sprite's depth); where nothing is behind, the pane itself, see-through."""
    o, a, b = (np.asarray(v, float) for v in (o, a, b))
    so, sa, sb = _proj(o), _proj(o + a) - _proj(o), _proj(o + b) - _proj(o)
    try:
        m = np.linalg.inv(np.stack([sa, sb], 1))
    except np.linalg.LinAlgError:
        return
    s, t = np.einsum("ij,jyx->iyx", m, np.stack([_XS - so[0], _YS - so[1]]))
    inside = (s >= 0) & (s < 1) & (t >= 0) & (t < 1)
    if not inside.any():
        return
    h, w = tex.shape[:2]
    ti, si = np.clip((t * h).astype(int), 0, h - 1), np.clip((s * w).astype(int), 0, w - 1)
    texel, al = tex[ti, si, :3], alpha[ti, si]
    p = o[:, None, None] + s * a[:, None, None] + t * b[:, None, None]
    value = W.DEPTH_V0 - W.DEPTH_ALONG * (p[0] + p[1]) - W.DEPTH_UP * p[2]
    front = inside & (np.isnan(depth) | (value < depth + 1e-6))
    behind = front & (out[..., 3] > 0)
    empty = front & (out[..., 3] == 0)
    o3 = out[..., :3].astype(float)
    o3[behind] = o3[behind] * (1 - al[behind, None]) + texel[behind] * al[behind, None]
    out[..., :3] = np.clip(o3, 0, 255).astype(np.uint8)
    out[empty, :3] = np.clip(texel[empty], 0, 255).astype(np.uint8)
    out[empty, 3] = np.clip(al[empty] * 255, 0, 255).astype(np.uint8)
    depth[empty] = value[empty]


# --- a fitting in its own frame -----------------------------------------------------------------

def _rot(v, orient, point=True):
    """Frame -> world for a facing: N as drawn; W turned so its front looks east; S, E."""
    v = np.asarray(v, float)
    u, w = (v[0] - 0.5, v[1] - 0.5) if point else (v[0], v[1])
    r = {"N": (u, w), "W": (w, -u), "S": (-u, -w), "E": (-w, u)}[orient]
    return np.array([r[0] + 0.5, r[1] + 0.5, v[2]]) if point else np.array([r[0], r[1], v[2]])


def offset(orient, j, k):
    """The world square ("dx,dy") of the frame's square j of k."""
    return {"N": (j, 0), "S": (k - 1 - j, 0), "W": (0, k - 1 - j), "E": (0, j)}[orient]


def _crop_cols(tex, f0, f1, reverse=False):
    n = tex.shape[1]
    if reverse:
        f0, f1 = 1 - f1, 1 - f0
    c0 = int(np.floor(f0 * n + 1e-6))
    c1 = max(c0 + 1, int(np.ceil(f1 * n - 1e-6)))
    return tex[:, c0:c1]


class Prop:
    """Boxes and quads in the frame; k squares along x."""

    def __init__(self, k=1):
        self.k = k
        self.items = []

    def box(self, x0, x1, y0, y1, z0, z1, side=None, top=None, front=None, back=None, left=None, right=None):
        side = side if side is not None else top
        self.items.append(("box", (x0, x1, y0, y1, z0, z1),
                           {"top": top if top is not None else side, "front": front if front is not None else side,
                            "back": back if back is not None else side, "left": left if left is not None else side,
                            "right": right if right is not None else side}))

    def glass(self, o, a, b, rgb, alpha, normal, sheen=True):
        """A pane: blended over what is behind it, after every opaque face (its alpha 0-1)."""
        n = 16
        t = np.ones((n, n, 4)) * 255.0
        t[..., :3] = rgb
        a_ = np.full((n, n), float(alpha))
        if sheen:
            t[:, 3:5, :3] = 255
            a_[:, 3:5] = min(1.0, alpha + 0.3)
        self.items.append(("glass", (np.array(o, float), np.array(a, float), np.array(b, float)), (t, normal, a_)))

    def quad(self, o, a, b, tex, normal):
        """Any flat face: o + s a + t b, its outward normal (for its light and culling)."""
        self.items.append(("quad", (np.array(o, float), np.array(a, float), np.array(b, float)), (tex, normal)))

    def cyl(self, cx, cy, z0, z1, r, side, top, n=12):
        """An upright cylinder (a jar, a bottle, a drum) as an n-sided prism and its lid."""
        for i in range(n):
            a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
            p0 = np.array([cx + r * np.cos(a0), cy + r * np.sin(a0), z1])
            p1 = np.array([cx + r * np.cos(a1), cy + r * np.sin(a1), z1])
            mid = (a0 + a1) / 2
            self.quad(p0, p1 - p0, (0, 0, z0 - z1), side, (np.cos(mid), np.sin(mid), 0))
        m = top.shape[0]
        yy, xx = (np.mgrid[0:m, 0:m] + 0.5) / m * 2 - 1
        disc = top.copy()
        disc[..., 3] = np.where(np.hypot(xx, yy) <= 1, 255, 0)
        self.quad((cx - r, cy - r, z1), (2 * r, 0, 0), (0, 2 * r, 0), disc, (0, 0, 1))

    # -- one square of it, turned -----------------------------------------------------------
    def faces(self, j):
        lo, hi = float(j), float(j + 1)
        for kind, geo, tex in self.items:
            if kind == "box":
                x0, x1, y0, y1, z0, z1 = geo
                a0, a1 = max(x0, lo), min(x1, hi)
                if a1 - a0 <= 1e-6:
                    continue
                f0, f1 = (a0 - x0) / (x1 - x0), (a1 - x0) / (x1 - x0)
                X0, X1 = a0 - j, a1 - j
                dx, dy, dz = X1 - X0, y1 - y0, z1 - z0
                yield (X0, y0, z1), (dx, 0, 0), (0, dy, 0), _crop_cols(tex["top"], f0, f1), (0, 0, 1)
                yield (X0, y1, z1), (dx, 0, 0), (0, 0, -dz), _crop_cols(tex["front"], f0, f1), (0, 1, 0)
                yield (X1, y0, z1), (-dx, 0, 0), (0, 0, -dz), _crop_cols(tex["back"], f0, f1, True), (0, -1, 0)
                if x1 <= hi + 1e-6:
                    yield (X1, y1, z1), (0, -dy, 0), (0, 0, -dz), tex["right"], (1, 0, 0)
                if x0 >= lo - 1e-6:
                    yield (X0, y0, z1), (0, dy, 0), (0, 0, -dz), tex["left"], (-1, 0, 0)
            elif kind == "quad":
                o, a, b = geo
                cx = (o + a / 2 + b / 2)[0]
                if min(int(np.floor(cx)), self.k - 1) != j:
                    continue
                sh = np.array([j, 0, 0], float)
                yield o - sh, a, b, tex[0], tex[1]

    def panes(self, j):
        lo, hi = float(j), float(j + 1)
        for kind, geo, tex in self.items:
            if kind != "glass":
                continue
            o, a, b = geo
            # a pane along x is cut to the square, as a box is
            xs = [o[0], o[0] + a[0]]
            x0, x1 = min(xs), max(xs)
            if abs(a[0]) > 1e-6:
                c0, c1 = max(x0, lo), min(x1, hi)
                if c1 - c0 <= 1e-6:
                    continue
                f0, f1 = (c0 - x0) / (x1 - x0), (c1 - x0) / (x1 - x0)
                if a[0] < 0:
                    f0, f1 = 1 - f1, 1 - f0
                o2 = o + a * f0
                a2 = a * (f1 - f0)
                yield o2 - np.array([j, 0, 0]), a2, b, tex
            elif lo <= o[0] < hi or (o[0] == hi and j == self.k - 1):
                yield o - np.array([j, 0, 0]), a, b, tex

    def draw(self, j=0, orient="N"):
        out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
        depth = np.full((F.TILE_H, F.TILE_W), np.nan)
        for o, a, b, tex, n in self.faces(j):
            nw = _rot(n, orient, point=False)
            if nw @ VIEW <= 1e-9:
                continue
            zdraw(out, depth, _rot(o, orient), _rot(a, orient, False), _rot(b, orient, False), tex,
                  FP._light(nw))
        for o, a, b, (tex, n, al) in self.panes(j):
            nw = _rot(n, orient, point=False)
            if nw @ VIEW <= 1e-9:
                continue
            zglass(out, depth, _rot(o, orient), _rot(a, orient, False), _rot(b, orient, False), tex, al)
        return out, depth


# --- sheets ---------------------------------------------------------------------------------------

class Sheet:
    """Tiles appended in order (a part's place fixes its id), their slots and Build's record."""

    def __init__(self, name):
        self.name = name
        self.tiles, self.depths, self.slots = [], [], []
        self.parts: dict = {}

    def add(self, tile, depth, slot):
        self.tiles.append(tile)
        self.depths.append(depth)
        self.slots.append(slot)
        return f"{self.name}_{len(self.tiles) - 1}"

    def piece(self, role, make, likes=None, name=None, orients=ORIENTS, extra=None, merge=False):
        """A fitting in its facings: make(rng) -> Prop; likes {orient: vanilla tile} (its slot's
        properties); the record catalog.FURNITURE's way: {orient: {"dx,dy": tile}}. merge: more
        facings of a role drawn before (appended at the sheet's end: no earlier id moves)."""
        rec = self.parts.get(role, {}) if merge else {}
        for o in orients:
            prop = make(np.random.default_rng(zlib.crc32(f"{self.name}|{role}".encode())))
            rec[o] = {}
            for j in range(prop.k):
                t, d = prop.draw(j, o)
                props = ([["CustomName", name]] if name else []) + list(extra or [])
                slot = {"props": props} if props else None
                if likes and likes.get(o):
                    slot = {"like": likes[o], "props": props}
                    if likes[o] in MIRRORS:
                        slot["drop"] = list(MIRROR_DROP)
                dx, dy = offset(o, j, prop.k)
                rec[o][f"{dx},{dy}"] = self.add(t, d, slot)
        self.parts[role] = rec
        return rec

    def write(self):
        F.write_sheet(WK.sheet_file(self.name + ".png"), self.tiles)
        F.write_sheet(WK.sheet_file(f"DEPTH_{self.name}.png"),
                      [W.depth_tile(t, d) for t, d in zip(self.tiles, self.depths)])
        with open(WK.sheet_file(self.name + ".slots.json"), "w", encoding="utf-8") as f:
            json.dump(self.slots, f)


# --- interior wall finishes -------------------------------------------------------------------------

# An interior wall set's pieces as catalog's first interior_walls entry has them (Build's TBX
# keys): each painted into its vanilla outline, the slot taking that piece's properties.
WALL_KEYS = ([("West", "walls_interior_house_01", 16), ("North", "walls_interior_house_01", 17),
              ("NorthWest", "walls_interior_house_01", 18), ("SouthEast", "walls_interior_house_01", 19),
              ("WestWindow", "walls_interior_house_01", 24), ("NorthWindow", "walls_interior_house_01", 25),
              ("WestDoor", "walls_interior_house_01", 26), ("NorthDoor", "walls_interior_house_01", 27)]
             + [(f"{s}Window{i}", "walls_interior_house_07", 64 + 2 * (i - 1) + (s == "North"))
                for i in range(1, 17) for s in ("West", "North")]
             + [("WestWindow17", "walls_interior_house_06", 8), ("NorthWindow17", "walls_interior_house_06", 10),
                ("WestWindow18", "walls_interior_house_06", 9), ("NorthWindow18", "walls_interior_house_06", 11)])


REVEAL_SHADE = 0.65       # a window's or door's reveal, of the face's light (vanilla: 0.61-0.73; review 2026-10-29)
REVEAL_CUT = 0.85         # a vanilla pixel this much darker than its face's median is its reveal
TOP_SHADE = 0.72          # the wall's thin top, towards vanilla's interior top
PLAIN_KEYS = {"West", "North", "NorthWest", "SouthEast"}


def surface(m: float) -> str:
    """A top's height in metres as the Surface property (1x px: Surface 35 is 1.1 m)."""
    return str(int(round(m * 35 / 1.1)))


def wall_post(tile, mask, tex, opening: bool):
    """wall_kit.paint's piece finished for an inside wall, wall_kit unchanged (pub_decor.py's
    _wall_post, the same pass): the rows under the storey's foot take the texture's bottom row
    (paint wraps them to its top row: a pale line under the skirting); a window's or door's
    reveals, read off vanilla's piece (its pixels darker than its face's median), shaded as
    vanilla's; the wall's top cap darkened."""
    out = tile.astype(float)
    alpha = mask[..., 3] > 0
    xs = np.nonzero(alpha.any(0))[0]
    split = 999 if len(xs) and xs.max() <= 67 else (-1 if len(xs) and xs.min() >= 58 else 64)
    lum = mask[..., :3].astype(float).mean(-1)
    cols = np.arange(F.TILE_W)[None, :]
    for side, here_cols in (("W", cols < split), ("N", cols >= split)):
        u, v, _panel, _dep = WK.FACES[side]
        here = alpha & here_cols
        if not here.any():
            continue
        light = W.EAST_LIGHT if side == "W" else 1.0
        off = 0 if side == "W" else 64
        foot = here & (v >= WK.STOREY)
        out[foot, :3] = tex[WK.STOREY - 1, u[foot] + off] * light
        top = here & (v < 0)
        out[top, :3] *= TOP_SHADE
        if opening:
            face = here & ~top & ~foot
            med = np.median(lum[face]) if face.any() else 0
            reveal = face & (lum < med * REVEAL_CUT)
            vi = np.clip(v[reveal], 0, WK.STOREY - 1).astype(int)
            out[reveal, :3] = tex[vi, u[reveal] + off] * light * REVEAL_SHADE
    return np.clip(out, 0, 255).astype(np.uint8)


def wall_set(sheet: str, texture) -> dict:
    """Write an interior wall set: `texture` a storey (192 rows) by two faces (128 columns,
    0-63 the west face, 64-127 the north) of RGB. Returns its interior_walls entry."""
    tiles, depths, slots, entry = [], [], [], {}
    for key, vsheet, idx in WALL_KEYS:
        mask = WK.vanilla_tile(vsheet, idx)
        t, d = WK.paint(mask, texture)
        t = wall_post(t, mask, texture, key not in PLAIN_KEYS)
        entry[key] = f"{sheet}_{len(tiles)}"
        tiles.append(t)
        depths.append(d)
        slots.append(f"{vsheet}_{idx}")
    F.write_sheet(WK.sheet_file(sheet + ".png"), tiles)
    with open(WK.sheet_file(sheet + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    return {"category": "interior_walls", "tiles": entry}


# --- previews -----------------------------------------------------------------------------------

_VCACHE: dict = {}


def vanilla(sheet, idx):
    key = (sheet, idx)
    if key not in _VCACHE:
        _VCACHE[key] = Image.fromarray(np.ascontiguousarray(WK.vanilla_tile(sheet, idx)))
    return _VCACHE[key]


class Scene:
    """Squares drawn back to front at the game's 2x scale: per square its floor, its walls, then
    what stands on it (in the order given)."""

    def __init__(self, w, h, ox=None, oy=20, bg=(64, 66, 64)):
        self.w, self.h = w, h
        self.cells: dict = {}
        self.ox = ox if ox is not None else 64 * h + 40
        self.oy = oy
        self.size = (64 * (w + h) + 80 + 128, 32 * (w + h) + oy + 256 + 40)
        self.bg = bg

    def put(self, x, y, tile, layer=2, z=0):
        img = tile if isinstance(tile, Image.Image) else Image.fromarray(tile)
        self.cells.setdefault((x, y), []).append((layer, len(self.cells.get((x, y), [])), z, img))

    def render(self) -> Image.Image:
        img = Image.new("RGBA", self.size, self.bg + (255,))
        for (x, y) in sorted(self.cells, key=lambda c: (c[0] + c[1], c[0])):
            for layer, _n, z, t in sorted(self.cells[(x, y)], key=lambda q: (q[2], q[0], q[1])):
                img.alpha_composite(t, (self.ox + 64 * (x - y) - 63, self.oy + 32 * (x + y) - 192 * z))
        return img


def tile_of(sheet: Sheet, name: str) -> np.ndarray:
    return sheet.tiles[int(name.rsplit("_", 1)[1])]


def put_piece(scene: Scene, sheet: Sheet, rec: dict, orient: str, x: int, y: int, layer=3):
    for key, name in rec[orient].items():
        dx, dy = (int(v) for v in key.split(","))
        scene.put(x + dx, y + dy, tile_of(sheet, name), layer)


def room(scene: Scene, floor, walls: dict | None, x0=0, y0=0, x1=None, y1=None, door=None):
    """A room's floor, and walls along its north and west edges from an interior_walls
    entry's tiles (sheet tiles by name, or vanilla 'sheet_idx'); `door` (x, y, side) a doorway."""
    x1 = scene.w if x1 is None else x1
    y1 = scene.h if y1 is None else y1
    for y in range(y0, y1):
        for x in range(x0, x1):
            scene.put(x, y, floor, 0)
    if not walls:
        return
    for x in range(x0, x1):
        key = "NorthDoor" if door == (x, y0, "N") else ("NorthWest" if x == x0 else "North")
        scene.put(x, y0, walls[key], 1)
    for y in range(y0 + 1, y1):
        scene.put(x0, y, walls["WestDoor" if door == (x0, y, "W") else "West"], 1)


def save(img: Image.Image, name: str) -> str:
    os.makedirs(PREVIEW, exist_ok=True)
    path = os.path.join(PREVIEW, name + ".png")
    half = img.resize((img.width // 2, img.height // 2), Image.NEAREST)   # the game's 1x
    for im, p in ((img, path), (half, os.path.join(PREVIEW, name + "_game_scale.png"))):
        for attempt in range(5):                       # (a viewer holding the old file: try again)
            try:
                im.save(p)
                break
            except OSError:
                import time
                time.sleep(1.0)
    return path
