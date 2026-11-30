"""English garden fences as solid pieces: close-board, waney-lap panels and a low picket.

    python uk_fences.py   -> build/sheets/<group>/fences_uk_01.png (+ DEPTH_), build/preview/fences_uk_*.png

Vanilla's wooden fences are American (dog-eared privacy boards, US pickets) and our first
angled pieces were flat cards (diag_walls.py, user 2026-10-28: "they don't look very
british and the angular ones look much thinner than vanilla fences"). Here a fence is
built of boxes - posts, the infill (boards or a panel) with its thickness, a gravel board
at the foot, a capping rail on top - each face drawn by walls.py's projector (64 px a
metre, lit as the garden walls are), so it has depth from every side and seen end-on
along a 45-degree line it is still posts and a capped top, not a line.

Styles (true scale, as the garden walls: knoxbuild/fences.py names them):
  uk_closeboard  1.8 m: vertical featheredge boards on a timber gravel board, timber
                 posts, a capping rail (the commonest back and side fence)
  uk_lap         1.8 m: waney-lap panels - horizontal overlapping boards with a bark
                 edge, in a battened frame with a capping batten - between treated
                 timber posts, on a concrete gravel board
  uk_picket      0.95 m: white pointed pales with gaps, two rails, posts (front gardens)
  uk_closeboard_low  1.0 m: the close-board, low - between front gardens and along the
                 pavement (user, 2026-10-28: "another smaller uk fence")
Their colours measured on Geograph photos (reference/found/fences/sources.json, CC BY-SA:
looked at and measured only, nothing copied) and anchored to vanilla's wood the way the
bricks are to its brick (flags.LEVEL of the way from vanilla to the photo).

Pieces (fences_uk_01, a style a row of 8, Build's order - knoxbuild/fences.py STYLES):
west, west (no post), north, north (no post), corner, post. Build lays the two of an edge
in turn (even and odd squares), so the posts stand two metres apart, as a panel's do. The angled pieces (diag_walls.py)
draw the same parts along their cuts (piece_along).
"""
from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image

import flags
import floor_tiles as F
import walls as W
from sheet_paths import sheet_file

SHEET = "fences_uk_01"
STYLES = ["uk_closeboard", "uk_lap", "uk_picket", "uk_closeboard_low"]
EDGE = 0.07                  # m: a straight piece's line in from its square's edge (the posts' half width)

# Colours: vanilla's tall wooden fence (fencing_01, measured) and the photos' (median of
# the fence in each), and how far towards the photo (flags.LEVEL).
VANILLA_WOOD = np.array([91.0, 51.0, 30.0])
PHOTO = {"closeboard": np.array([133.0, 98.0, 69.0]),       # geograph 7890510, treated featheredge
         "lap": np.array([126.0, 80.0, 50.0]),               # 1627976, orange lap panels (its shade lifted)
         "picket": np.array([228.0, 228.0, 220.0])}          # 3106864, white paint (its overcast 190 lifted to sun)
CONCRETE = np.array([148.0, 145.0, 137.0])                   # concrete (review: 168 read near white)
GRAVEL = np.array([132.0, 129.0, 122.0])                     # a concrete gravel board, in the panel's shade
CAP = 0.85                                                    # a capping rail, darker than the boards
POST = 0.65                                                   # a timber post, darker still (review: at 0.8 it vanished)


def wood(kind: str) -> np.ndarray:
    if kind == "picket":
        return PHOTO["picket"]
    return VANILLA_WOOD + (PHOTO[kind] - VANILLA_WOOD) * flags.LEVEL


def _noise(shape, rng, s=1.0) -> np.ndarray:
    from scipy import ndimage
    n = ndimage.gaussian_filter(rng.normal(0, 1, shape), s)
    return n / (n.std() or 1)


# ---- textures: (rows from the top, columns along), RGBA -------------------------------

def tex_featheredge(px, hpx, rng, base) -> np.ndarray:
    """Featheredge boards, 0.1 m a board overlapping: each lit at its thick edge, a
    shadow line where the next laps over it, grain along it."""
    rgb = np.zeros((hpx, px, 3)) + base
    bw = 6                                                    # px a board (about 0.1 m)
    for x0 in range(-rng.integers(0, bw), px, bw):
        tone = 1 + rng.normal(0, 0.05)
        sl = slice(max(0, x0), min(px, x0 + bw))
        rgb[:, sl] *= tone
        if 0 <= x0 < px:
            rgb[:, x0] *= 0.70                                # the shadow under the next board's edge
        if 0 <= x0 + 1 < px:
            rgb[:, x0 + 1] *= 1.10                            # the thick edge, lit
    rgb *= (1 + 0.06 * _noise((hpx, px), rng, 0.6))[..., None]
    return np.dstack([np.clip(rgb, 0, 255), np.full((hpx, px), 255.0)])


def _periodic(shape, seed, sigma) -> np.ndarray:
    """Smooth noise that wraps along x every LAP_PERIOD px: the same in every piece, so a
    run's pieces meet without a seam."""
    from scipy import ndimage
    r = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(r.normal(0, 1, (shape[0], LAP_PERIOD)), sigma, mode="wrap")
    n /= n.std() or 1
    return np.tile(n, (1, -(-shape[1] // LAP_PERIOD)))[:, :shape[1]]


def tex_lap(px, hpx, rng, base) -> np.ndarray:
    """A waney-lap panel as photo 1627976: long horizontal boards about 0.15 m deep, each
    lapping the one below; its lower (bark) edge mostly straight with a dip here and there,
    a pale band of bark face just above it and its shadow on the board below; horizontal
    grain; each board its own tone. The pattern repeats every metre (LAP_PERIOD, the same
    in every piece) so a run's pieces meet without a step. (User, 2026-10-28: the first,
    a regular wave, read as fish scales.)"""
    bh = 10                                                   # px a board (0.15 m)
    rows = -(-hpx // bh) + 1
    grain = _periodic((hpx, px), 3, (0.4, 6.0))               # streaks along the boards
    rgb = np.zeros((hpx, px, 3)) + base
    rgb *= (1 + 0.07 * grain)[..., None]
    xs = np.arange(px)
    r = np.random.default_rng(17)
    for k in range(rows):
        y_edge = (k + 1) * bh                                 # the board's lower edge, straight
        dips = np.zeros(px)
        for _d in range(r.integers(1, 4)):                    # a few bark dips, wrapping round the metre
            c, w, depth = r.uniform(0, LAP_PERIOD), r.uniform(4, 14), r.uniform(1.2, 3.4)
            dx = (xs - c + LAP_PERIOD / 2) % LAP_PERIOD - LAP_PERIOD / 2
            dips = np.maximum(dips, depth * np.exp(-(dx / w) ** 2))
        dips += 0.5 * _periodic((1, px), 100 + k, (0, 2.5))[0]
        edge = np.round(y_edge + dips).astype(int)
        tone = 1 + 0.08 * (r.random() - 0.5) * 2
        for x in xs:
            y0, e = max(0, k * bh), min(hpx, edge[x])
            rgb[y0:e, x] *= tone
            for dy, f in ((1, 1.14), (2, 1.08)):              # the pale bark face along the edge
                if 0 <= e - dy < hpx:
                    rgb[e - dy, x] *= f
            for dy, f in ((0, 0.58), (1, 0.80)):              # its shadow on the board below
                if 0 <= e + dy < hpx:
                    rgb[e + dy, x] *= f
    return np.dstack([np.clip(rgb, 0, 255), np.full((hpx, px), 255.0)])


LAP_PERIOD = 64             # px: the lap panel's pattern repeats every metre (a piece's length)


def tex_gravel_concrete(px, hpx, rng, base) -> np.ndarray:
    """A concrete gravel board: grey, faintly mottled, a lighter arris along its top and
    the soil's stain along its foot."""
    rgb = np.zeros((hpx, px, 3)) + base
    rgb *= (1 + 0.05 * _periodic((hpx, px), 5, (0.8, 1.5)))[..., None]
    rgb[:1] *= 1.12
    for k in range(min(3, hpx)):
        rgb[hpx - 1 - k] *= 0.78 + 0.07 * k
    return np.dstack([np.clip(rgb, 0, 255), np.full((hpx, px), 255.0)])


def tex_pales(px, hpx, rng, base) -> np.ndarray:
    """Pointed pales 5 px wide (0.075 m) with 3 px gaps, two rails behind them (seen
    through the gaps), paint a little weathered."""
    rgb = np.zeros((hpx, px, 3)) + base
    a = np.zeros((hpx, px))
    for x0 in range(1, px, 8):
        for dx in range(5):
            x = x0 + dx
            if x >= px:
                break
            top = abs(dx - 2) + 1                             # the point
            a[top:, x] = 255
            rgb[:, x] *= 1.0 if dx else 0.82                  # the pale's shaded edge
    for yr in (int(hpx * 0.22), int(hpx * 0.78)):             # rails behind
        rail = (a[yr:yr + 4] == 0)
        a[yr:yr + 4][rail] = 255
        rgb[yr:yr + 4][rail] = np.array(base) * 0.68
    rgb *= (1 + 0.03 * _noise((hpx, px), rng, 0.8))[..., None]
    return np.dstack([np.clip(rgb, 0, 255), a])


tex_pales.see_through = True        # pales, bars: no solid top or end (review: a white line along the points)


def tex_plain(px, hpx, rng, base, grain=0.05) -> np.ndarray:
    rgb = np.zeros((hpx, px, 3)) + base
    rgb *= (1 + grain * _noise((hpx, px), rng, 0.7))[..., None]
    return np.dstack([np.clip(rgb, 0, 255), np.full((hpx, px), 255.0)])


def tex_concrete_post(px, hpx, rng, base) -> np.ndarray:
    """A slotted concrete post: grey, the slot a darker line down its middle, chips."""
    t = tex_plain(px, hpx, rng, base, 0.07)
    if px >= 5:
        t[:, px // 2, :3] *= 0.72
    return t


# ---- parts: boxes along the fence's line -----------------------------------------------
# A part: (from, to) along the line in metres (None: the whole piece), its thickness
# across, z from and to, offset across from the line, texture maker and colour.

def parts(style: str) -> dict:
    """{"infill": [...], "post": [...]} - the infill parts span the piece; the post parts
    stand at a post (a piece's start, and the post piece)."""
    if style == "uk_closeboard":
        b = wood("closeboard")
        return {"infill": [(0.04, 0.00, 0.15, 0.0, tex_plain, b * 0.78),            # timber gravel board
                           (0.035, 0.15, 1.78, 0.0, tex_featheredge, b),             # the boards
                           (0.09, 1.78, 1.82, 0.0, tex_plain, b * CAP)],             # capping rail
                "post": [(0.125, 0.00, 1.86, 0.0, tex_plain, b * POST),
                         (0.15, 1.86, 1.89, 0.0, tex_plain, b * POST * 0.92)],      # post cap
                "post_w": 0.125}
    if style == "uk_closeboard_low":
        b = wood("closeboard")
        return {"infill": [(0.035, 0.00, 0.10, 0.0, tex_plain, b * 0.78),            # timber gravel board
                           (0.03, 0.10, 0.97, 0.0, tex_featheredge, b),
                           (0.08, 0.97, 1.00, 0.0, tex_plain, b * CAP)],             # capping rail
                "post": [(0.10, 0.00, 1.03, 0.0, tex_plain, b * POST),
                         (0.12, 1.03, 1.06, 0.0, tex_plain, b * POST * 0.92)],
                "post_w": 0.10}
    if style == "uk_lap":
        # as photo 1627976: panels between treated timber posts, on a concrete gravel board
        # (user, 2026-10-28: the concrete posts and gravel board drawn first looked poor)
        b = wood("lap")
        return {"infill": [(0.05, 0.00, 0.16, 0.0, tex_gravel_concrete, GRAVEL),         # concrete gravel board
                           (0.04, 0.16, 1.78, 0.0, tex_lap, b),
                           (0.06, 1.78, 1.82, 0.0, tex_plain, b * 0.78)],              # the panel's capping batten
                # the panels' framing battens either side of the post, then the post and its cap
                "post": [(0.055, 0.16, 1.82, 0.0, tex_plain, b * 0.74, 0.19),
                         (0.10, 0.00, 1.86, 0.0, tex_plain, b * POST),
                         (0.12, 1.86, 1.89, 0.0, tex_plain, b * POST * 0.9)],
                "post_w": 0.10}
    if style == "uk_picket":
        b = wood("picket")
        return {"infill": [(0.03, 0.04, 0.92, 0.0, tex_pales, b)],
                "post": [(0.075, 0.00, 0.96, 0.0, tex_plain, b * 0.93),
                         (0.09, 0.96, 0.99, 0.0, tex_plain, b * 0.86)],             # post cap
                "post_w": 0.075}
    # The angled pieces that meet vanilla's own straight fences (diag_walls.py): solid as
    # these are, at vanilla's heights and colours (fencing_01, measured; diag_walls' heights).
    if style in ("tall_wooden", "short_wooden"):
        tall = style == "tall_wooden"
        b = np.array([91.0, 51.0, 30.0]) if tall else np.array([98.0, 74.0, 48.0])
        h = 146 / W.PX if tall else 66 / W.PX
        # vanilla's: boards with two heavy horizontal rails across them, no cap (review)
        return {"infill": [(0.05, 0.0, h, 0.0, tex_featheredge, b),
                           (0.08, h * 0.20, h * 0.27, 0.0, tex_plain, b * 0.72),
                           (0.08, h * 0.70, h * 0.77, 0.0, tex_plain, b * 0.72)],
                "post": [(0.125, 0.0, h + 0.04, 0.0, tex_plain, b * POST)], "post_w": 0.125}
    if style == "black_metal":
        b = np.array([30.0, 30.0, 31.0])
        h = 70 / W.PX
        return {"infill": [(0.02, 0.06, h - 0.06, 0.0, tex_bars, b),
                           (0.04, h - 0.09, h - 0.05, 0.0, tex_plain, b * 1.2),          # top rail
                           (0.04, 0.06, 0.10, 0.0, tex_plain, b * 1.2)],                 # bottom rail
                "post": [(0.05, 0.0, h + 0.03, 0.0, tex_plain, b * 1.1)], "post_w": 0.05}
    raise KeyError(style)


def tex_bars(px, hpx, rng, base) -> np.ndarray:
    """Railings' bars: one 2 px wide every 8 px with a spear tip, lit on one side."""
    a = np.zeros((hpx, px))
    rgb = np.zeros((hpx, px, 3)) + base
    for x0 in range(2, px, 8):
        a[2:, x0:x0 + 2] = 255
        a[0:2, x0] = 255
        rgb[:, x0] *= 1.35
    return np.dstack([rgb, a])


tex_bars.see_through = True


def _box(out, dep, p, d, n, w, t, z0, z1, tex_fn, base, rng):
    """One box: from point p along unit d for w metres, t thick across n (centred), z0-z1;
    the faces the camera sees (from +x +y +z), lit by their normals as diag_walls.py."""
    p, d, n = (np.array(v, float) for v in (p, d, n))
    H = z1 - z0
    solid = not getattr(tex_fn, "see_through", False)
    if n @ np.array([1.0, 1.0]) < 0:
        n = -n                                                # the side facing the viewer
    hpx, wpx, tpx = max(1, round(H * W.PX)), max(1, round(w * W.PX)), max(1, round(t * W.PX))
    front = p + n * t / 2
    light = lambda nn: W.EAST_LIGHT + (1 - W.EAST_LIGHT) * max(0.0, nn[1]) / (abs(nn[0]) + abs(nn[1]) or 1)
    # the end facing the viewer
    e = d if d @ np.array([1.0, 1.0]) > 1e-9 else -d
    end_at = p + d * w if e is d else p
    if solid and abs(e @ np.array([1.0, 1.0])) > 1e-9:
        W._draw(out, (*(end_at + n * t / 2), z1), (*(-n * t), 0), (0, 0, -H),
                tex_fn(tpx, hpx, rng, base), light(e), depth=dep)
    if abs(n @ np.array([1.0, 1.0])) > 1e-9:                  # the long face (edge-on along the view: none)
        W._draw(out, (*front, z1), (*(d * w), 0), (0, 0, -H), tex_fn(wpx, hpx, rng, base), light(n), depth=dep)
    if solid:
        W._draw(out, (*(front - n * t), z1), (*(d * w), 0), (*(n * t), 0),
                tex_plain(wpx, tpx, rng, np.array(base) * 1.0, 0.03), W.TOP_LIGHT, depth=dep)


def piece_along(p0, p1, style, rng, dep=None, post_at_start=True, infill=True) -> np.ndarray:
    """A fence of `style` along p0-p1 (square coordinates, 0-1), its post at p0 if asked:
    the parts drawn far to near (the camera at +x +y)."""
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    spec = parts(style)
    p0, p1 = np.array(p0, float), np.array(p1, float)
    seg = p1 - p0
    L = math.hypot(*seg)
    d = seg / L if L else np.array([1.0, 0.0])
    n = np.array([d[1], -d[0]])
    pw = spec["post_w"]
    todo = []
    if infill and L:
        grow = 1.5 / W.PX                                     # a pixel and a half past each end: no seam
        for t, z0, z1, off, fn, base in spec["infill"]:
            todo.append(((p0 + seg / 2) @ np.array([1, 1]), (p0 - d * grow + n * off, d, n, L + 2 * grow, t, z0, z1, fn, base)))
    if post_at_start:
        for part in spec["post"]:
            t, z0, z1, off, fn, base = part[:6]
            w = part[6] if len(part) > 6 else t               # along the line (a batten pair is wider than deep)
            todo.append((p0 @ np.array([1, 1]) + 0.001 * z1, (p0 - d * w / 2, d, n, w, t, z0, z1, fn, base)))
    for _k, (pp, dd, nn, w, t, z0, z1, fn, base) in sorted(todo, key=lambda kv: kv[0]):
        _box(out, dep, pp, dd, nn, w, t, z0, z1, fn, base, rng)
    _shadow(out, p0, p1, dep)
    return out


def _shadow(out, p0, p1, dep) -> None:
    """The soft contact shadow along the foot, both sides (diag_walls.py's)."""
    seg = np.array(p1, float) - np.array(p0, float)
    L = math.hypot(*seg)
    if not L:
        return
    n = np.array([seg[1], -seg[0]]) / L
    px = max(1, round(L * W.PX))
    shade = np.zeros((6, px, 4))
    shade[..., 3] = (np.linspace(1, 0, 6) ** 1.5 * 100)[:, None]
    for side in (1, -1):
        W._draw(out, (p0[0], p0[1], 0.001), (seg[0], seg[1], 0), (side * n[0] * 0.12, side * n[1] * 0.12, 0),
                shade, 1.0, soft=True, depth=dep)


def straight(kind: str, style: str, rng, dep=None, post: bool = True) -> np.ndarray:
    """A straight piece in Build's order: west (along wy at wx EDGE), north (along wx at
    wy EDGE), each with or without its post at the start; corner (both, one post at the
    corner), post."""
    e = EDGE
    if kind == "west":
        return piece_along((e, 0), (e, 1), style, rng, dep, post_at_start=post)
    if kind == "north":
        return piece_along((0, e), (1, e), style, rng, dep, post_at_start=post)
    if kind == "post":
        return piece_along((e, e), (e, e), style, rng, dep, infill=False)
    out = piece_along((e, e), (e, 1), style, rng, dep, post_at_start=False)       # corner: west arm, then north
    north = piece_along((e, e), (1, e), style, rng, dep)
    m = north[..., 3] > 0
    out[m] = north[m]
    return out


def build() -> tuple[list, list]:
    rng = np.random.default_rng(11)
    tiles, depths = [], []
    for style in STYLES:
        for slot, kind in enumerate(("west", "west", "north", "north", "corner", "post", None, None)):
            if kind is None:
                tiles.append(None)
                depths.append(None)
                continue
            dep = np.full((F.TILE_H, F.TILE_W), np.nan)
            tiles.append(straight(kind, style, rng, dep, post=slot not in (1, 3)))
            depths.append(W.depth_tile(tiles[-1], dep))
    return tiles, depths


def scene(tiles, path) -> None:
    """Back gardens and a front: each style as a garden's sides and back on grass, with
    vanilla's tall wooden fence and white picket beside them for comparison."""
    grass_file = sheet_file("blends_natural_uk_01.png")
    grass = F.sheet_tile(grass_file, 0) if os.path.exists(grass_file) else \
        F.sheet_tile(os.path.join(flags.VANILLA, "blends_natural_01.png"), 16)
    van = lambda i: F.sheet_tile(os.path.join(flags.VANILLA, "fencing_01.png"), i)
    n = 18
    things = {}
    for s, style in enumerate(STYLES):
        b = s * 8
        x0 = 1 + s * 4
        things[(x0, 1)] = [tiles[b + 4]]                      # corner
        for x in (x0 + 1, x0 + 2):
            things[(x, 1)] = [tiles[b + 2 + (x % 2)]]           # Build's parity: odd squares no post
        for y in (2, 3, 4):
            things[(x0, y)] = [tiles[b + (y % 2)]]
        things[(x0, 5)] = [tiles[b + 5]]                      # post: the west arm's loose end
        things[(x0 + 3, 1)] = [tiles[b + 5]]                  # ...and the north arm's (Build lays one there)
    for x in range(1, 4):                                     # vanilla, nearer
        things[(x, 9)] = [van(9 if x % 2 else 8)]
        things[(x + 5, 9)] = [van(5)]
    things[(1, 10)], things[(1, 11)] = [van(11)], [van(10)]
    w, h = n * 128, n * 64 + 192
    img = Image.new("RGBA", (w, h), (40, 40, 40, 255))
    cells = sorted({(x, y) for x in range(n) for y in range(n)}, key=lambda p: (p[0] + p[1], p[0]))
    for x, y in cells:
        img.alpha_composite(Image.fromarray(grass), ((x - y) * 64 + (n - 1) * 64, (x + y) * 32))
    for x, y in cells:
        for t in things.get((x, y), []):
            img.alpha_composite(Image.fromarray(t), ((x - y) * 64 + (n - 1) * 64, (x + y) * 32))
    img.save(path)


def main() -> None:
    tiles, depths = build()
    F.write_sheet(sheet_file(SHEET + ".png"), tiles)
    F.write_sheet(sheet_file("DEPTH_" + SHEET + ".png"), depths)
    os.makedirs(os.path.join(flags.BUILD, "preview"), exist_ok=True)
    sheet = Image.new("RGBA", (128 * 8, 256 * len(STYLES)), (60, 70, 55, 255))
    for i, t in enumerate(tiles):
        if t is not None:
            sheet.alpha_composite(Image.fromarray(t), ((i % 8) * 128, (i // 8) * 256))
    sheet.save(os.path.join(flags.BUILD, "preview", "fences_uk_sheet.png"))
    scene(tiles, os.path.join(flags.BUILD, "preview", "fences_uk_scene.png"))
    print("wrote", SHEET, sum(t is not None for t in tiles), "pieces")


if __name__ == "__main__":
    main()
