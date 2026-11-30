"""English back-garden ground floors: floors_garden_uk_01.

    python garden_floors.py [--level L]
        -> build/sheets/<group>/floors_garden_uk_01.png, floors_garden_uk_01.slots.json
           (group: sheet_paths.py; "floors_" is in no group yet, so other/)
           ../build/preview/garden/garden_<surface>.png   each on a 6 x 6 patch in a lawn
           ../build/preview/garden/garden_all.png, garden_zoom.png, garden_sheet.png

Slots (8 columns, 2 rows; every slot a full floor square, no halves or blend strips -
these are laid whole in gardens, the lawn's own blend strips go on them):

    0-3    crazy paving: broken buff, grey and pinkish sandstone / concrete pieces in grey
           mortar, moss in some joints. Any of the four beside any other, any way round.
    4, 5   grey 600 mm council slabs (drawn 0.5 m, 2 x 2 a square), weathered; 5 the
           more weathered (lichen, algae in the joints, a faint crack)
    6, 7   buff riven patio slabs (450 mm, drawn 0.5 m, 2 x 2), 1980s riven face
    8, 9   in-situ concrete path, brushed along x (across a path running north-south), stained
    10, 11 red clay paviors, 90-degree herringbone
    12     slot 8 with a bay joint (sealed fibreboard, one texel, flush) across the square's
           middle, along x: lay a row of them across a path running north-south every 2-3 m
    13     the same with the joint along y and the brushing along y (slot 14): a row across a
           path running east-west
    14, 15 as 8 and 9, brushed along y (across a path running east-west)

How (APPROACH.md section 6, at flags.LEVEL, the user's 2/3; as pavements.py):
- 64 x 64 texels a square (64 px a metre), projected by floor_tiles.project onto the
  126 x 64 diamond; colours from palettes set against our own flags, the colour cast
  and unit-to-unit tone kept at pavements.palette's level; the grain in the faces is
  the user's own flag photos' (pavements.grain_faces); joints drawn, not taken from a
  photo; each surface quantised over its variants (pavements.build's colour count). For crazy
  paving, riven slabs and paviors the brightness all the variants share is divided out
  (flatten_common): it is what repeats every square.
- Seams. Slabs, riven slabs and paviors are whole units on the 0.5 m / herringbone
  grid, the units crossing an edge the same in every variant (pavements.unit_tile).
  Crazy paving is a Voronoi cut of the square as a torus: the pieces that come within
  BAND texels of the square's edges are one fixed ring, the same shape, colour and grain
  in all four variants (so every edge meets every other); only the pieces inside the
  ring are cut afresh per variant. Continuous surfaces (concrete, the moss and stains)
  are periodic fields fixed near the edges; a variant's own stains fade out within
  EDGE_FADE texels of them. check() measures every surface's seams.
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

import flags
import floor_tiles as F
import pavements as P
from sheet_paths import sheet_file

T = F.TEX
SHEET = "floors_garden_uk_01"
AC = os.path.normpath(os.path.join(flags.ROOT, ".."))           # asset_creator
PREVIEW = os.path.join(AC, "build", "preview", "garden")
LIKE = "floors_exterior_tilesandstone_01_0"                     # diamondFloor, exterior, solidfloor
BAND = 4                       # texels next to an edge that are the same in every variant
EDGE_FADE = (5, 12)            # a variant's own marks: none within 5 texels of an edge, whole from 12

# Crazy paving: stone colours (measured looks of buff York, grey concrete and red
# sandstone pieces; set against our flags' 125), mortar, moss.
CRAZY = dict(palette=[((172, 160, 130), 0.20), ((148, 146, 140), 0.24), ((156, 138, 126), 0.10),
                      ((180, 175, 162), 0.06), ((128, 126, 120), 0.14), ((166, 148, 116), 0.10)],
             lum=134.0, grain=0.5)
MORTAR_CRAZY = np.array([118.0, 116.0, 110.0])
MOSS = np.array([78.0, 92.0, 46.0])
PIECE_GAP = 18                 # texels: least distance between inside pieces' seeds (0.3-0.5 m pieces)
PIECE_WEIGHT = (-60, 200)      # power-diagram weights: big pieces and smaller ones
P_SPLIT = 0.8                  # share of the big inside pieces cut in two by a straight line
RING_GAP = (16, 30)            # texels between the edge pieces' seeds along an edge, at random
RING_OFF = (5, 8)              # texels each seed sits off the edge line, either side
RING_WEIGHT = (-40, 30)
RING_EXT = (7, 13)             # texels from the edge to where a ring piece's carried-on part is cut
CORNER_WEIGHT = 30.0           # the corner's seed: one piece over every square's corner (60 made a big blob there)
RING_DEPTH = (4.0, 5.0)        # texels: how deep the fixed ring reaches each side of an edge
RING_HUE_KEEP = 0.3            # share of a ring piece's own colour kept against the ring's greige
RING_COLS = (0, 1)             # the ring's colours: mid buff and mid grey only (the striking ones inside)
TONE_CUT = 0.45                # piece-to-piece tone spread kept

SLABS_GREY = dict(name="grey council slab", layout="flags",
                  palette=[((132, 131, 127), 0.35), ((126, 126, 122), 0.30), ((139, 138, 133), 0.20),
                           ((120, 121, 117), 0.15)],
                  lum=121.0, grain=1.0, tone=1.3, joint=("bevel", 1.05, 0.62))
RIVEN = dict(palette=[((198, 178, 134), 0.35), ((206, 188, 144), 0.25), ((186, 164, 120), 0.25),
                      ((184, 164, 122), 0.15)],          # review 2026-11-11: narrower
             lum=146.0)
RIVEN_SHADE = 0.14             # review 2026-11-11: stronger picked creases out as dark streaks
CONCRETE = dict(lum=133.0, cast=(1.01, 1.0, 0.975))
PAVIORS = dict(name="clay paviors", layout="herringbone",
               palette=[((140, 87, 72), 0.40), ((130, 80, 67), 0.35), ((146, 93, 76), 0.25)],
               # review 2026-11-11: darker, less orange; no dark units (a dotted lattice)
               lum=100.0, grain=0.6, chroma=1.0, joint=("bevel", 1.05, 0.66))


# ---- helpers --------------------------------------------------------------------------------

_yy, _xx = np.mgrid[0:T, 0:T]
EDGE_DIST = np.minimum(np.minimum(_yy + 0.5, _xx + 0.5), np.minimum(T - _yy - 0.5, T - _xx - 0.5))
INNER = np.clip((EDGE_DIST - EDGE_FADE[0]) / (EDGE_FADE[1] - EDGE_FADE[0]), 0, 1)     # 0 at the edges


def rng_for(*key) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(repr(key).encode()))


def periodic_noise(rng, sigma: float, aniso: tuple[float, float] = (1.0, 1.0)) -> np.ndarray:
    """A smooth T x T field that tiles with itself (filtered on the torus), std 1.
    aniso: the blur's length along (y, x) against sigma."""
    w = rng.normal(size=(T, T))
    f = ndimage.gaussian_filter(w, (sigma * aniso[0], sigma * aniso[1]), mode="wrap")
    return (f - f.mean()) / (f.std() or 1)


def fixed_then_own(fixed: np.ndarray, own: np.ndarray) -> np.ndarray:
    """A field the same as `fixed` near the square's edges and `own` inside."""
    return fixed * (1 - INNER) + own * INNER


def quantise(texs: list[np.ndarray], level: float) -> list[np.ndarray]:
    both = np.clip(np.concatenate(texs, 1), 0, 255).astype(np.uint8)
    if level < 1:
        n = min(int(round(flags.at("COLOURS", level))) * 2, 256)
        both = np.asarray(Image.fromarray(both).quantize(n, method=Image.Quantize.MEDIANCUT).convert("RGB"))
    return [a.astype(float) for a in np.split(both, len(texs), 1)]


# ---- crazy paving ------------------------------------------------------------------------------

def poisson(rng, gap: float, inside: np.ndarray | None = None, tries: int = 4000) -> np.ndarray:
    """Seeds at least `gap` apart on the torus (inside a mask, if given)."""
    pts = []
    for _ in range(tries):
        p = rng.uniform(0, T, 2)
        if inside is not None and not inside[int(p[1]), int(p[0])]:
            continue
        if pts:
            d = np.abs(np.array(pts) - p)
            d = np.minimum(d, T - d)
            if (np.hypot(d[:, 0], d[:, 1]) < gap).any():
                continue
        pts.append(p)
    return np.array(pts)


def voronoi(pts: np.ndarray, weights: np.ndarray, torus: bool = True) -> np.ndarray:
    """Each texel's nearest seed (a power diagram: weights make some pieces bigger)."""
    cx, cy = _xx + 0.5, _yy + 0.5
    best = np.full((T, T), np.inf)
    uid = np.zeros((T, T), int)
    for k, ((px, py), wt) in enumerate(zip(pts, weights)):
        dx, dy = np.abs(cx - px), np.abs(cy - py)
        if torus:
            dx, dy = np.minimum(dx, T - dx), np.minimum(dy, T - dy)
        d = dx * dx + dy * dy - wt
        closer = d < best
        best[closer] = d[closer]
        uid[closer] = k
    return uid


def split_fragments(uid: np.ndarray, region: np.ndarray, start: int, min_size: int = 14) -> np.ndarray:
    """Cells cut by the ring into pieces become pieces of their own; a scrap under
    min_size texels, or a sliver under 5 texels across, joins the piece beside it that it
    shares most edge with (a ring piece too: it grows inwards, its edge band unchanged)."""
    out = uid.copy()
    nxt = start
    for k in np.unique(uid[region]):
        lab, n = ndimage.label((uid == k) & region)
        for j in range(1, n + 1):
            out[lab == j] = nxt
            nxt += 1
    for _ in range(5):
        for k in np.unique(out[region]):
            m = (out == k) & region
            if m.sum() >= min_size and ndimage.binary_erosion(m, iterations=2).any():
                continue                                  # (a sliver along the ring goes too)
            ring = ndimage.binary_dilation(m) & ~m
            near = out[ring]
            near = near[near != k]
            if len(near):
                out[m] = np.bincount(near).argmax()
    return out


def seam_seeds(rng) -> tuple[np.ndarray, np.ndarray]:
    """The ring's seeds and weights: one heavy seed on the corner (no joint meets a square's
    corner), the rest along the edge lines (x = 0 and y = 0 on the torus: every edge) RING_GAP
    apart at random, each RING_OFF texels to one side or the other, so the joints between them
    cross an edge at 30-60 degrees at irregular places, not square to it at the same places
    (review 2026-11-11: a straight joint through each square's corners, a lattice)."""
    pts, wts = [(0.0, 0.0)], [CORNER_WEIGHT]
    for axis in (0, 1):
        t = rng.uniform(RING_GAP[0] * 0.8, RING_GAP[1] * 0.8)
        while t < T - RING_GAP[0] * 0.7:
            off = rng.choice([-1, 1]) * rng.uniform(*RING_OFF) % T
            pts.append((off, t) if axis == 0 else (t, off))
            wts.append(rng.uniform(*RING_WEIGHT))
            t += rng.uniform(*RING_GAP)
    return np.array(pts), np.array(wts)


def split_by_line(uid: np.ndarray, part: np.ndarray, r, new_id: int, min_part: int = 50,
                  away: np.ndarray | None = None) -> bool:
    """Cut `part` (a piece's texels) in two along one straight line (a broken slab's crack): a
    random angle, or square to the grid now and then (a sawn slab's right-angled corner); one
    side becomes piece new_id. away: texels the new piece must not touch (the ring: a new
    piece against it would put a joint on the ring's inner line)."""
    ys, xs = np.nonzero(part)
    if len(xs) < 2 * min_part:
        return False
    cx, cy = xs.mean(), ys.mean()
    ang = r.choice([0.0, np.pi / 2]) if r.random() < 0.35 else r.uniform(0, np.pi)
    side = (_xx - cx) * np.cos(ang) + (_yy - cy) * np.sin(ang) > r.uniform(-3, 3)
    a = part & side
    if away is not None and (a & away).any():
        a = part & ~side
        if (a & away).any():
            return False
    if a.sum() < min_part or (part & ~a).sum() < min_part:
        return False
    if not (ndimage.binary_erosion(a, iterations=3).any() and ndimage.binary_erosion(part & ~a, iterations=3).any()):
        return False                     # no long thin slivers (they read as streaks)
    uid[a] = new_id
    return True


def crazy_layouts(level: float):
    """Four piece maps (T x T piece ids) and the ring's ids. The ring: pieces across the
    edges (seam_seeds: a heavy one on the corner, the rest off the edge lines), clipped RING_DEPTH (4-5 texels, wobbling) deep each side -
    the only part fixed in every variant, in mid buff and grey only. Inside, each variant's
    own pieces: Voronoi cells (0.3-0.5 m); each ring piece carried on inwards on each side by
    the cell meeting most of it (no bare strips along the edges); big pieces, and ring pieces'
    inner ends, cut off by a straight line (triangles, quads, right-angled corners)."""
    fixed = rng_for("crazy", "ring")
    ring_pts, ring_wts = seam_seeds(fixed)
    nr = len(ring_pts)
    ring_vor = voronoi(ring_pts, ring_wts)
    depth = RING_DEPTH[0] + (RING_DEPTH[1] - RING_DEPTH[0]) * (0.5 + 0.5 * np.clip(
        periodic_noise(rng_for("crazy", "depth"), 3.0), -1, 1))
    zone = EDGE_DIST < depth
    out = []
    for v in range(4):
        r = rng_for("crazy", "inside", v)
        ip = poisson(r, PIECE_GAP, EDGE_DIST > 3)
        cells = 1000 + voronoi(ip, r.uniform(*PIECE_WEIGHT, len(ip)), torus=False)
        uid = np.where(zone, ring_vor, cells)
        # each ring piece carried on inwards, on each side of the edge it crosses, into the cell
        # that meets most of that side (a bare ring piece is a strip along the edge with a straight
        # inner joint: rows of them made a lattice) - but only so far: the cell is cut by a straight
        # line RING_EXT texels in from the edge, at up to 35 degrees to it, the far part staying a
        # stone of its own (taking whole cells made most of the square ring pieces, in ring colours)
        taken = np.zeros((T, T), bool)
        for k in range(nr):
            lab, n = ndimage.label((ring_vor == k) & zone)          # its parts, one a side
            for j in range(1, n + 1):
                part = lab == j
                rim = ndimage.binary_dilation(part) & ~zone & ~taken
                meet = np.unique(cells[rim])
                if not len(meet):
                    continue
                c = int(max(meet, key=lambda c: (rim & (cells == c)).sum()))
                ys, xs = np.nonzero(part)
                px, py = xs.mean(), ys.mean()
                d = {(1, 0): px, (-1, 0): T - px, (0, 1): py, (0, -1): T - py}
                nx, ny = min(d, key=d.get)                          # inwards from its edge
                depth = r.uniform(*RING_EXT)
                lx = (0 if nx == 1 else T if nx == -1 else px) + nx * depth
                ly = (0 if ny == 1 else T if ny == -1 else py) + ny * depth
                a = r.uniform(-0.6, 0.6)
                ux, uy = nx * np.cos(a) - ny * np.sin(a), nx * np.sin(a) + ny * np.cos(a)
                near = ((_xx + 0.5 - lx) * ux + (_yy + 0.5 - ly) * uy) < 0
                cell = (cells == c) & ~zone & ~taken
                ext = cell & near
                lab2, n2 = ndimage.label(ext)                       # only the run touching the ring piece
                keep = np.isin(lab2, np.unique(lab2[rim & ext]))
                ext = ext & keep & (lab2 > 0)
                if (cell & ~ext).sum() < 40:                        # too little left: all of it
                    ext = cell
                uid[ext] = k
                taken |= ext
        nxt = 5000
        near_ring = ndimage.binary_dilation(zone, iterations=2)
        for c in np.unique(uid):            # big pieces cut by a line
            if c < nr:                      # a ring piece: each inward run of it, the cut-off end new
                lab, n = ndimage.label((uid == c) & ~zone)
                for j in range(1, n + 1):
                    if (lab == j).sum() > 150 and r.random() < P_SPLIT and split_by_line(
                            uid, lab == j, r, nxt, min_part=40, away=near_ring):
                        nxt += 1
            elif (uid == c).sum() > 260 and r.random() < P_SPLIT and split_by_line(uid, uid == c, r, nxt):
                nxt += 1
        out.append(split_fragments(uid, ~zone & (uid >= 1000), 2000, min_size=30))
    return out, np.arange(nr)


def crazy(level: float) -> list[np.ndarray]:
    faces = P.grain_faces(level)
    layouts, ring_ids = crazy_layouts(level)
    cols, share = P.palette(CRAZY, level)
    mean = (cols * share[:, None]).sum(0)
    cols = mean + TONE_CUT * (cols - mean)                          # piece-to-piece spread cut
    ring_share = np.array([share[i] if i in RING_COLS else 0 for i in range(len(cols))])
    ring_share /= ring_share.sum()
    ring_col = (cols * ring_share[:, None]).sum(0)
    ring_lum = float(ring_col.mean())
    tone_jitter = TONE_CUT * 4.0 * P.at(level, flags.TONE_KEEP, 1.0)
    moss_fixed = periodic_noise(rng_for("crazy", "moss"), 3.0)
    width_fixed = periodic_noise(rng_for("crazy", "width"), 2.0)
    texs = []
    for v, uid in enumerate(layouts):
        tex = np.zeros((T, T, 3))
        for k in np.unique(uid):
            m = uid == k
            ring = k in ring_ids
            r = rng_for("crazy", "ring", int(k)) if ring else rng_for("crazy", v, int(k))
            c = cols[r.choice(len(cols), p=ring_share if ring else share)] + r.normal(0, tone_jitter * (0.6 if ring else 1))
            if ring:                        # ring pieces near one greige, the same brightness: what repeats
                c = ring_col + RING_HUE_KEEP * (c - ring_col)        # every square is then barely seen
                c = c * ring_lum / c.mean()
            g = np.clip(P.grain_patch(faces, r) * CRAZY["grain"], -6, 6)     # (a smudged face read as a streak)
            # a broken piece's own slope: one side a shade lighter (light from the north-west)
            ang = r.uniform(0, 2 * np.pi)
            tilt = (np.cos(ang) * (_xx - 32) + np.sin(ang) * (_yy - 32)) / 32 * r.uniform(0, 0.01)
            tex[m] = (c + g[m][:, None]) * (1 + tilt[m])[:, None]
        # joints 1-3 texels (15-45 mm): the texel each side of a change of piece, the north-west
        # one where the width field says so, a third texel where it is wide (inside only)
        se = (uid != np.roll(uid, -1, 0)) | (uid != np.roll(uid, -1, 1))
        nw = (uid != np.roll(uid, 1, 0)) | (uid != np.roll(uid, 1, 1))
        width = fixed_then_own(width_fixed, periodic_noise(rng_for("crazy", "width", v), 2.0))
        joint = se | (nw & (width > -0.8))          # mostly 2 texels: 1-texel joints break up into dashes in iso
        joint |= ndimage.binary_dilation(joint) & (width > 1.1) & (EDGE_DIST > 7)
        mortar_n = periodic_noise(rng_for("crazy", "mortar"), 1.0)
        mortar = MORTAR_CRAZY * (1 + 0.05 * mortar_n)[..., None]
        shade = np.where(nw & ~se, 1.0, 0.88)                       # the north-west texel of a joint in shadow
        tex[joint] = (mortar * shade[..., None])[joint]
        arris = ~joint & (np.roll(joint, 1, 0) | np.roll(joint, 1, 1))
        tex[arris] *= 1.05
        # moss in some joints (and creeping a texel onto the stones beside them)
        moss = fixed_then_own(moss_fixed, periodic_noise(rng_for("crazy", "moss", v), 3.0))
        mossy = joint & (moss > 0.9)
        creep = ~joint & ndimage.binary_dilation(mossy, iterations=1) & (moss > 1.3)
        a = 0.55 + 0.25 * level
        tex[mossy] = tex[mossy] * (1 - a) + MOSS * a
        tex[creep] = tex[creep] * 0.7 + MOSS * 0.3
        texs.append(tex)
    return texs


# ---- slabs ---------------------------------------------------------------------------------------

def lichen(tex: np.ndarray, rng, n: int, level: float, alpha: float = 0.32, dark: float = 0.1) -> None:
    """Pale grey-white lichen discs (opacity alpha) and a few dark spots (share dark) on a slab
    face, inside the square only (review 2026-11-10: more and stronger repeated as a pattern)."""
    for _ in range(n):
        x, y = rng.integers(0, T), rng.integers(0, T)
        if EDGE_DIST[y, x] < EDGE_FADE[0] + 1:
            continue
        rad = rng.uniform(0.6, 1.6)
        d = np.hypot(_xx - x, _yy - y) <= rad
        if rng.random() >= dark:
            tex[d] = tex[d] * (1 - alpha) + np.array([196.0, 196.0, 188.0]) * alpha * (0.8 + 0.2 * level)
        else:
            tex[d] *= 0.85


def crack_mask(rng, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """A hairline crack between two points, 4-connected, wandering a texel or two."""
    n = abs(x1 - x0) + abs(y1 - y0)
    wob = np.clip(np.cumsum(rng.integers(-1, 2, n + 1)) * 0.5, -2, 2)
    m = np.zeros((T, T), bool)
    prev = None
    for i in range(n + 1):
        f = i / max(n, 1)
        along_y = abs(y1 - y0) > abs(x1 - x0)
        x = int(round(x0 + (x1 - x0) * f + (wob[i] if along_y else 0)))
        y = int(round(y0 + (y1 - y0) * f + (0 if along_y else wob[i])))
        pts = [(x, y)] if prev is None or prev[0] == x or prev[1] == y else [(x, prev[1]), (x, y)]
        for px, py in pts:                       # a diagonal step gets the texel between: 4-connected
            if 0 <= px < T and 0 <= py < T:
                m[py, px] = True
        prev = (x, y)
    return m


def crack(tex: np.ndarray, rng, x0: int, y0: int, x1: int, y1: int, depth: float = 0.64) -> None:
    m = crack_mask(rng, x0, y0, x1, y1)
    lip = np.roll(np.roll(m, 1, 0), 1, 1) & ~m
    tex[m] *= depth
    tex[lip] *= 1.04


def slabs_grey(level: float) -> list[np.ndarray]:
    faces = P.grain_faces(level)
    lay = P.layout_flags(None)
    out = []
    for v in range(2):
        r = rng_for("grey", v)
        tex = P.unit_tile(SLABS_GREY, lay, r, level, faces)
        uid = lay[0]
        se = (uid != np.roll(uid, -1, 0)) | (uid != np.roll(uid, -1, 1))
        # weathering: soft darker patches inside the square (a slab's middle, never its edge)
        stain = periodic_noise(rng_for("grey", "stain", v), 6.0) * INNER
        tex *= (1 - (0.02 + 0.02 * v) * np.clip(stain, 0, None))[..., None]
        lichen(tex, r, 14 + 11 * v, level)
        if v == 1:
            # algae green-black in the joints, and one cracked slab (the south-east one)
            alg = periodic_noise(rng_for("grey", "algae"), 2.0)
            g = se & (alg > 0.3)
            tex[g] = tex[g] * 0.75 + np.array([60.0, 70.0, 48.0]) * 0.25
            crack(tex, r, 42, 46, 52, 54, depth=0.88)
        out.append(tex)
    return out


def riven_face(r, level: float) -> np.ndarray:
    """A 32 x 32 riven slab face as relief: terraces like split stone, lit from the north-west."""
    S = 32
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    h = np.zeros((S, S))
    for _ in range(5):                                      # a few long split steps across the slab
        ang = r.uniform(0, np.pi)
        u = np.cos(ang) * xx + np.sin(ang) * yy
        pos = r.uniform(u.min(), u.max())
        h += r.uniform(0.6, 1.4) / (1 + np.exp(-(u - pos) / r.uniform(0.6, 1.6)))
    rough = ndimage.gaussian_filter(r.normal(size=(S, S)), 1.5)      # isotropic: no shared streak direction
    h += rough * 0.9
    h = ndimage.gaussian_filter(h, 0.7)
    h = np.rot90(h, r.integers(4))                          # each slab its own way round, lit after
    h = h[:, ::-1] if r.random() < 0.5 else h
    gx = np.gradient(h, axis=1)
    gy = np.gradient(h, axis=0)
    shade = 1 + RIVEN_SHADE * (gx + gy)                       # faces turned to the north-west lit
    return np.clip(shade, 0.86, 1.10)


def riven(level: float) -> list[np.ndarray]:
    faces = P.grain_faces(level)
    cols, share = P.palette(RIVEN, level)
    tone_jitter = 3.0 * P.at(level, flags.TONE_KEEP, 1.0)
    out = []
    for v in range(2):
        tex = np.zeros((T, T, 3))
        for k in range(4):
            r = rng_for("riven", v, k)
            vy, ux = divmod(k, 2)
            c = cols[r.choice(len(cols), p=share)] + r.normal(0, tone_jitter)
            g = P.grain_patch(faces, r)[:32, :32] * 0.4         # (0.6: a speckled face stood out pale)
            face = (c + np.rot90(g, r.integers(4))[..., None]) * riven_face(r, level)[..., None]
            # the moulded slab's rounded arris: lit north and west edge, shaded south and east
            face[0, :] *= 1.08
            face[:, 0] *= 1.08
            face[-1, :] *= 0.80
            face[:, -1] *= 0.80
            tex[vy * 32:(vy + 1) * 32, ux * 32:(ux + 1) * 32] = face
        # pointing: a pale sand-and-cement texel on each slab's north and west edge
        for k in range(4):
            vy, ux = divmod(k, 2)
            y0, x0 = vy * 32, ux * 32
            pt = np.array([150.0, 142.0, 124.0])
            tex[y0, x0:x0 + 32] = pt
            tex[y0:y0 + 32, x0] = pt
        if v == 1:                                          # weathered: soft dark patches, a little green
            stain = periodic_noise(rng_for("riven", "stain"), 5.0)       # (not held off the edges: whole slabs)
            tex *= (1 - 0.05 * np.clip(stain, 0, None))[..., None]
            lichen(tex, rng_for("riven", "lichen"), 8, level, alpha=0.22)
        out.append(tex)
    return out


# ---- in-situ concrete ------------------------------------------------------------------------------

def concrete_base(level: float, v: int = 0, along_y: bool = False) -> np.ndarray:
    """Brushed concrete: the brush lines shared by every variant (periodic: any square beside
    any, lines running on across the edges), along x or along y; the aggregate and the pores
    shared near the edges and each variant's own inside (one shared set made a 1 m grid of the
    same dark specks)."""
    base = CONCRETE["lum"] * np.array(CONCRETE["cast"])
    brush = periodic_noise(rng_for("conc", "brush"), 0.5, (1.0, 40.0))     # lines along x
    if along_y:
        brush = brush.T.copy()
    agg = fixed_then_own(periodic_noise(rng_for("conc", "agg"), 0.5),
                         periodic_noise(rng_for("conc", "agg", v), 0.5))
    pits = fixed_then_own(periodic_noise(rng_for("conc", "pits"), 0.4),
                          periodic_noise(rng_for("conc", "pits", v), 0.4)) < -2.0     # small pores
    amp = 2.0 + 1.5 * level
    tex = base + (brush * amp + agg * (2.0 + 1.5 * level))[..., None]
    tex[pits] *= 0.93
    return tex


def concrete(level: float, along_y: bool = False) -> list[np.ndarray]:
    out = []
    for v in range(2):
        tex = concrete_base(level, v, along_y)
        # small, faint stains: a shared field over the edges, the variant's own inside (big
        # blotches inside each square read as a grid of spots, a 1 m repeat)
        stain = fixed_then_own(periodic_noise(rng_for("conc", "stain"), 2.5),
                               periodic_noise(rng_for("conc", "stain", v), 2.5))
        tex *= (1 - (0.006 + (0.015 + 0.012 * v) * INNER) * np.clip(stain - 0.3, 0, None))[..., None]
        out.append(tex)
    return out


SEALANT = np.array([95.0, 93.0, 89.0])     # a bay joint's sealed fibreboard, weathered grey


def concrete_joint(level: float, along_x: bool) -> np.ndarray:
    """A UK bay joint across the square's middle: one texel (15 mm) of sealed fibreboard,
    flush - no tooled groove or trowelled margins (a US sidewalk's). Along x (slot 12: on a
    path running north-south) it is slot 8, brushed along x; along y (slot 13: a path running
    east-west) slot 14, brushed along y - across the path, as the joint."""
    tex = concrete(level, along_y=not along_x)[0]
    noise = 1 + 0.05 * periodic_noise(rng_for("conc", "sealant"), 1.0)
    strip = SEALANT * noise[..., None]
    if along_x:
        tex[31] = strip[31]
        tex[30] *= 0.97                                        # a little dirt along its edges
        tex[32] *= 0.97
    else:
        tex[:, 31] = strip[:, 31]
        tex[:, 30] *= 0.97
        tex[:, 32] *= 0.97
    return tex


# ---- herringbone paviors --------------------------------------------------------------------------

def paviors(level: float) -> list[np.ndarray]:
    faces = P.grain_faces(level)
    lay = P.layout_herringbone(None)
    out = []
    for v in range(2):
        tex = P.unit_tile(PAVIORS, lay, rng_for("paviors", v), level, faces)
        if v == 1:                                           # moss in the sanded joints, inside the square
            uid = lay[0]
            se = (uid != np.roll(uid, -1, 0)) | (uid != np.roll(uid, -1, 1))
            moss = periodic_noise(rng_for("paviors", "moss"), 3.0) * INNER
            m = se & (moss > 0.6)
            tex[m] = tex[m] * 0.5 + MOSS * 0.5
        out.append(tex)
    return out


# ---- the sheet ----------------------------------------------------------------------------------------

SURFACES = {   # name: (first slot, maker)
    "crazy": (0, crazy), "slabs_grey": (4, slabs_grey), "riven_buff": (6, riven),
    "concrete": (8, concrete), "paviors": (10, paviors),
}


def build(level: float = flags.LEVEL) -> dict[str, list[np.ndarray]]:
    """Each surface's textures (T x T x 3, quantised over the surface); 'concrete' carries
    its two plain squares brushed along x, the joint squares along x and along y, then its two
    plain squares brushed along y."""
    out = {}
    for name, (_slot, make) in SURFACES.items():
        texs = make(level)
        if name == "concrete":
            texs = texs + [concrete_joint(level, True), concrete_joint(level, False)] + concrete(level, True)
        if name in FLATTEN:
            texs = flatten_common(texs)
        out[name] = quantise(texs, level)
    return out


FLATTEN = ("crazy", "riven_buff", "paviors")


def flatten_common(texs: list[np.ndarray], sigma: float = 4.0) -> list[np.ndarray]:
    """The brightness every variant shares, low-passed (sigma texels, on the torus), divided
    out of all of them alike: what is left of it is the 1 m repeat a patch shows whatever the
    variants (review 2026-11-11: crazy paving darker in each square's middle, where its pieces
    and joints are smaller; riven slabs' tones). The same factor on every variant: the edges
    stay the same texels in all of them."""
    lp = np.mean([ndimage.gaussian_filter(t.mean(-1), sigma, mode="wrap") for t in texs], 0)
    f = lp.mean() / lp
    return [t * f[..., None] for t in texs]


def slots(texs: dict) -> list:
    tiles: list = [None] * 16
    for name, (slot, _m) in SURFACES.items():
        t = texs[name]
        for i in range(2 if name != "crazy" else 4):
            tiles[slot + i] = F.project(np.clip(t[i], 0, 255).astype(np.uint8))
    tiles[12] = F.project(np.clip(texs["concrete"][2], 0, 255).astype(np.uint8))
    tiles[13] = F.project(np.clip(texs["concrete"][3], 0, 255).astype(np.uint8))
    tiles[14] = F.project(np.clip(texs["concrete"][4], 0, 255).astype(np.uint8))
    tiles[15] = F.project(np.clip(texs["concrete"][5], 0, 255).astype(np.uint8))
    return tiles


SLOT_NAMES = ["crazy_paving_0", "crazy_paving_1", "crazy_paving_2", "crazy_paving_3",
              "slab_grey_0", "slab_grey_1", "riven_buff_0", "riven_buff_1",
              "concrete_0", "concrete_1", "paviors_herringbone_0", "paviors_herringbone_1",
              "concrete_joint_x", "concrete_joint_y", "concrete_y_0", "concrete_y_1"]


def write_slots() -> str:
    """<sheet>.slots.json in the format pack.py's _add_slots reads: each slot like vanilla's
    plain exterior paving (diamondFloor, exterior, solidfloor)."""
    path = sheet_file(SHEET + ".slots.json")
    data = [({"like": LIKE, "name": n} if n else None) for n in SLOT_NAMES]
    json.dump(data, open(path, "w", encoding="utf-8"), indent=1)
    return path


# ---- seams --------------------------------------------------------------------------------------------

def check(texs: dict) -> None:
    """Across every pair of variants side by side (east and south), the step across the seam
    against the step between neighbouring texels inside a square: about 1 or under for the
    continuous surfaces (no seam to see); above 1 where a joint runs on the edge (units).
    And whether the edge band is the same texels in every variant (crazy, concrete)."""
    for name, ts in texs.items():
        ts = ts[:4] if name == "crazy" else ts[:2]
        inner = np.mean([np.abs(np.diff(t.mean(-1), axis=a)).mean() for t in ts for a in (0, 1)])
        seam = np.mean([np.abs(a.mean(-1)[:, -1] - b.mean(-1)[:, 0]).mean() for a in ts for b in ts]
                       + [np.abs(a.mean(-1)[-1] - b.mean(-1)[0]).mean() for a in ts for b in ts])
        same = all(np.array_equal(ts[0][EDGE_DIST < 2], t[EDGE_DIST < 2]) for t in ts)   # the two texels each side
        same = same if name in ("crazy", "concrete") else "n/a (whole units, joints on the edges)"
        print(f"{name:12s} seam/inside step {seam / inner:.2f}  edges identical across variants: {same}  "
              f"mean {np.round(np.mean([t.reshape(-1, 3).mean(0) for t in ts], 0)).astype(int).tolist()}")


# ---- previews ----------------------------------------------------------------------------------------

def grass_tiles() -> tuple[list, dict]:
    g = sheet_file("blends_natural_uk_01.png")
    full = [F.sheet_tile(g, 16 + i) for i in (0, 5, 6, 7)]
    strips = {d: F.sheet_tile(g, 16 + i) for d, i in (("n", 8), ("w", 9), ("e", 10), ("s", 11))}
    return full, strips


def lawn(paved: dict, N: int, seed: int = 1) -> Image.Image:
    """An N x N lawn with floor squares paved[(x, y)] = tile, the lawn's blend strips laid on
    each floor square beside grass as Blends.txt would."""
    rng = np.random.default_rng(seed)
    full, strips = grass_tiles()
    cells = {}
    for x in range(N):
        for y in range(N):
            if (x, y) not in paved:
                cells[(x, y)] = [full[rng.integers(4)]]
                continue
            cells[(x, y)] = [paved[(x, y)]]
            for d, (dx, dy) in (("n", (0, -1)), ("w", (-1, 0)), ("e", (1, 0)), ("s", (0, 1))):
                if (x + dx, y + dy) not in paved:
                    cells[(x, y)].append(strips[d])
    return P.scene(cells, N, N)


def lawn_scene(floor: list, n: int = 6, margin: int = 1, seed: int = 1) -> Image.Image:
    """An n x n patch of floor (a random pick of `floor` per square) in a lawn."""
    rng = np.random.default_rng(seed + 100)
    paved = {(x + margin, y + margin): floor[rng.integers(len(floor))] for x in range(n) for y in range(n)}
    return lawn(paved, n + 2 * margin, seed)


def path_scene(plain: list, joint_x, joint_y, plain_y: list, N: int = 12, seed: int = 4) -> Image.Image:
    """Concrete paths in a lawn: one 2 squares wide running north-south (x 3-4: `plain`, brushed
    along x, across it) with a bay joint row (joint_x) every 3 squares, one running east-west
    (y 8-9: `plain_y`, brushed along y) with joint_y every 3."""
    rng = np.random.default_rng(seed)
    paved = {}
    for k in range(N):
        for a in (3, 4):
            paved[(a, k)] = joint_x if k % 3 == 2 and k not in (8, 9) else plain[rng.integers(len(plain))]
        for b in (8, 9):
            if k not in (3, 4):
                paved[(k, b)] = joint_y if k % 3 == 1 else plain_y[rng.integers(len(plain_y))]
    return lawn(paved, N, seed)


def previews(tiles: list) -> None:
    os.makedirs(PREVIEW, exist_ok=True)
    groups = {"crazy": tiles[0:4], "slabs_grey": tiles[4:6], "riven_buff": tiles[6:8],
              "concrete": tiles[8:10], "paviors": tiles[10:12]}
    pics = {}
    for name, ts in groups.items():
        pics[name] = lawn_scene(ts)
        pics[name].save(os.path.join(PREVIEW, f"garden_{name}.png"))
    pics["concrete_joints"] = path_scene(tiles[8:10], tiles[12], tiles[13], tiles[14:16])
    pics["concrete_joints"].save(os.path.join(PREVIEW, "garden_concrete_joints.png"))
    w, h = pics["crazy"].size
    names = list(pics)
    out = Image.new("RGBA", (3 * w, 2 * h), (40, 40, 40, 255))
    for k, nm in enumerate(names):
        r, c = divmod(k, 3)
        p = pics[nm] if pics[nm].size == (w, h) else pics[nm].resize((w, h), Image.LANCZOS)
        out.alpha_composite(p, (c * w, r * h))
    out.resize((out.width // 2, out.height // 2), Image.LANCZOS).save(os.path.join(PREVIEW, "garden_all.png"))
    zooms = [F.patch(ts, 3, seed=2).resize((3 * 128 * 3, 3 * 64 * 3), Image.NEAREST) for ts in groups.values()]
    zw, zh = zooms[0].size
    z = Image.new("RGBA", (3 * zw, 2 * zh), (40, 40, 40, 255))
    for k, p in enumerate(zooms):
        r, c = divmod(k, 3)
        z.alpha_composite(p, (c * zw, r * zh))
    z.save(os.path.join(PREVIEW, "garden_zoom.png"))
    P.contact(tiles).save(os.path.join(PREVIEW, "garden_sheet.png"))


def main() -> None:
    level = float(sys.argv[sys.argv.index("--level") + 1]) if "--level" in sys.argv else flags.LEVEL
    texs = build(level)
    check(texs)
    tiles = slots(texs)
    path = sheet_file(SHEET + ".png")
    F.write_sheet(path, tiles)
    print("wrote", path, "and", write_slots())
    for i, t in enumerate(tiles):
        if t is not None:
            print(flags.stats(f"  {i:2d} {SLOT_NAMES[i]}", t))
    previews(tiles)
    print("previews in", PREVIEW)


if __name__ == "__main__":
    main()
