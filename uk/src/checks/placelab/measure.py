"""(a) Where placed buildings fall on the street or merge with neighbours, and how true their shapes are.

    python measure.py [x0 y0 x1 y1] [--out name]

A placement is {building key: (base id, global tile mask as a set of (x, y))}; `baseline()` reads blocks' output.
Other tests hand their own placement to `measure()` and `picture()`.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import shapely
from PIL import Image, ImageDraw

import lab

BOX = (650, 1600, 850, 1800)
MERGE_GAP = 1.0          # metres: real outlines this far apart or more should not touch when placed
LAYER_NAMES = {1: "carriageway", 2: "bays", 3: "verge", 4: "pavement"}


def baseline(m: lab.Map, box=BOX):
    """{key: (base id, (x0, y0, mask))} for blocks' placed pieces meeting the box."""
    out = {}
    for key, bid, _p, polys in m.buildings(box):
        x0, y0, x1, y1 = shapely.unary_union(polys).bounds
        x0, y0 = int(np.floor(x0)), int(np.floor(y0))
        w, h = int(np.ceil(x1)) - x0, int(np.ceil(y1)) - y0
        mk = lab.mask_of(polys, x0, y0, w, h)
        if mk.any():
            out[key] = (bid, (x0, y0, mk), _p.get("lidar_frame"))
    return out


def label(place, box=BOX):
    """Box-sized array of building index + 1 (0 none), and the keys in index order."""
    bx0, by0, bx1, by1 = box
    L = np.zeros((by1 - by0, bx1 - bx0), np.int32)
    keys = list(place)
    for i, k in enumerate(keys):
        x0, y0, mk = place[k][1]
        ys, xs = np.nonzero(mk)
        xs, ys = xs + x0 - bx0, ys + y0 - by0
        ok = (xs >= 0) & (ys >= 0) & (xs < L.shape[1]) & (ys < L.shape[0])
        L[ys[ok], xs[ok]] = i + 1
    return L, keys


def real_mask(m, bid, x0, y0, w, h):
    rp = m.real_px(bid)
    if rp is None:
        return None
    return lab.mask_of(getattr(rp, "geoms", [rp]), x0, y0, w, h)


def corners(mk):
    """Corners of a tile mask's outline (2x2 windows with 1 or 3 tiles; a diagonal pair counts 2)."""
    p = np.pad(mk, 1).astype(np.int8)
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    n = a + b + c + d
    diag = (n == 2) & (a == d)
    return int(((n == 1) | (n == 3)).sum() + 2 * diag.sum())


def outline_of(mk):
    """The tile mask's outline polygons (tile edges)."""
    ys, xs = np.nonzero(mk)
    g = shapely.union_all([shapely.box(x, y, x + 1, y + 1) for x, y in zip(xs, ys)]).simplify(0)
    return list(getattr(g, "geoms", [g]))


def staircase(mk, run=4, short=2.0) -> int:
    """The longest run of short wall pieces (<= short tiles) turning left, right, left... round the outline:
    a wall at an angle squared on the tiles. 0 when there is no run of `run` or more."""
    best = 0
    for p in outline_of(mk):
        cs = list(p.exterior.coords)[:-1]
        n = len(cs)
        if n < 6:
            continue
        edges = [(cs[(i + 1) % n][0] - cs[i][0], cs[(i + 1) % n][1] - cs[i][1]) for i in range(n)]
        lens = [math.hypot(*e) for e in edges]
        turns = [np.sign(edges[i][0] * edges[(i + 1) % n][1] - edges[i][1] * edges[(i + 1) % n][0]) for i in range(n)]
        k = 0
        for i in range(2 * n):                    # round twice: a run across the start
            j = i % n
            if lens[j] <= short and turns[j] != turns[(j - 1) % n]:
                k += 1
                best = max(best, min(k, n))
            else:
                k = 0
    return best if best >= run else 0


DWELLING = {"house", "terrace", "semidetached_house", "detached", "residential", "bungalow", "retail",
            "commercial", "shop", "yes"}


def shape_scores(m, place, box=BOX):
    """{base id: (real tiles, placed tiles, IoU as placed, best IoU within 3 tiles' shift)}."""
    by, frames = defaultdict(list), {}
    for k, v in place.items():
        by[v[0]].append(v[1])
        frames.setdefault(v[0], v[2] if len(v) > 2 else None)
    out = {}
    for bid, parts in by.items():
        rp = m.intended(bid, frames[bid])
        if rp is None or rp.is_empty:
            continue
        x0 = min(min(p[0] for p in parts), int(rp.bounds[0])) - 4
        y0 = min(min(p[1] for p in parts), int(rp.bounds[1])) - 4
        x1 = max(max(p[0] + p[2].shape[1] for p in parts), int(rp.bounds[2]) + 1) + 4
        y1 = max(max(p[1] + p[2].shape[0] for p in parts), int(rp.bounds[3]) + 1) + 4
        P = np.zeros((y1 - y0, x1 - x0), bool)
        for px0, py0, mk in parts:
            P[py0 - y0:py0 - y0 + mk.shape[0], px0 - x0:px0 - x0 + mk.shape[1]] |= mk
        R = lab.mask_of(getattr(rp, "geoms", [rp]), x0, y0, x1 - x0, y1 - y0)
        if R is None or not R.any():
            continue
        iou = lambda a, b: (a & b).sum() / max(1, (a | b).sum())
        best = max(iou(np.roll(np.roll(P, dy, 0), dx, 1), R) for dx in range(-3, 4) for dy in range(-3, 4))
        # the same, the outline turned square to the grid (a shape kept, its angle given up)
        turned = best
        t_ = lab.B.wall_angle(rp) if rp.area >= 150 else 0.0
        if abs(t_) >= 3:
            from shapely import affinity
            rt = affinity.rotate(rp, -t_, origin=rp.centroid)
            Rt = lab.mask_of(getattr(rt, "geoms", [rt]), x0, y0, x1 - x0, y1 - y0)
            turned = max(best, max(iou(np.roll(np.roll(P, dy, 0), dx, 1), Rt)
                                   for dx in range(-3, 4) for dy in range(-3, 4)))
        out[bid] = (int(R.sum()), int(P.sum()), iou(P, R), best, turned, corners(P), lab.off_grid(rp))
    return out


def measure(m: lab.Map, place, box=BOX, quiet=False):
    bx0, by0, bx1, by1 = box
    L, keys = label(place, box)
    lay = m.layer[by0:by1, bx0:bx1]
    on = {n: int(((L > 0) & (lay == k)).sum()) for k, n in LAYER_NAMES.items()}
    on_b = len({keys[i - 1] for i in np.unique(L[(L > 0) & (lay > 0)])})
    # merges: 4-neighbour contacts between buildings of different base ids whose real outlines stand apart
    pairs = set()
    for a, b in ((L[:, :-1], L[:, 1:]), (L[:-1, :], L[1:, :])):
        sel = (a > 0) & (b > 0) & (a != b)
        for i, j in set(zip(a[sel].tolist(), b[sel].tolist())):
            pairs.add((min(i, j), max(i, j)))
    merges = []
    for i, j in pairs:
        ka, kb = keys[i - 1], keys[j - 1]
        ba, bb = place[ka][0], place[kb][0]
        if ba == bb:
            continue
        ra, rb = m.real_px(ba), m.real_px(bb)
        if ra is None or rb is None:
            continue
        d = ra.distance(rb)
        if d >= MERGE_GAP:
            merges.append((ka, kb, round(d, 1)))
    sc = shape_scores(m, place, box)
    stairs = 0
    for k, v in place.items():
        if m.kind.get(v[0]) in DWELLING and v[1][2].any():
            x0, y0, mk = v[1]
            ys, xs = np.nonzero(mk)
            if bx0 <= xs.mean() + x0 < bx1 and by0 <= ys.mean() + y0 < by1 and staircase(mk[ys.min():ys.max() + 1, xs.min():xs.max() + 1]):
                stairs += 1
    real_t = sum(v[0] for v in sc.values())
    placed_t = sum(v[1] for v in sc.values())
    big = {b: v for b, v in sc.items() if v[0] >= 150}
    res = {
        "buildings": len(place), "stair_dwellings": stairs, "on_street_tiles": on, "on_street_buildings": on_b,
        "merges": len(merges), "kept_area": round(placed_t / max(1, real_t), 3),
        "iou_placed": round(float(np.mean([v[2] for v in sc.values()])), 3),
        "iou_shape": round(float(np.mean([v[3] for v in sc.values()])), 3),
        "iou_shape_turn": round(float(np.mean([v[4] for v in sc.values()])), 3),
        "big": len(big), "big_iou_shape": round(float(np.mean([v[3] for v in big.values()])), 3) if big else None,
        "big_iou_turn": round(float(np.mean([v[4] for v in big.values()])), 3) if big else None,
        "big_corners": int(sum(v[5] for v in big.values())),
        "angled_big": sum(1 for v in big.values() if v[6] >= 0.3),
        "angled_big_corners": int(sum(v[5] for v in big.values() if v[6] >= 0.3)),
        "big_kept_area": round(sum(v[1] for v in big.values()) / max(1, sum(v[0] for v in big.values())), 3),
    }
    if not quiet:
        print(json.dumps(res))
    return res, merges, sc


def picture(m: lab.Map, place, path, box=BOX, merges=(), s=5, title=None):
    """The street as drawn, the placed buildings, real outlines in red; on-street squares magenta, merges yellow."""
    bx0, by0, bx1, by1 = box
    L, keys = label(place, box)
    lay = m.layer[by0:by1, bx0:bx1]
    col = np.array([(214, 222, 200), (90, 90, 95), (130, 130, 140), (160, 190, 140), (200, 200, 205)], np.uint8)
    img = col[lay]
    rng = np.random.default_rng(1)
    pal = rng.integers(60, 200, (len(keys) + 1, 3)).astype(np.uint8)
    pal[:, 2] = np.maximum(pal[:, 2], 150)
    b = L > 0
    img[b] = pal[L[b]]
    img[b & (lay > 0)] = (230, 0, 200)
    mk = {k for pr in merges for k in pr[:2]}
    for i, k in enumerate(keys):
        if k in mk:
            img[(L == i + 1)] = (250, 210, 0)
    im = Image.fromarray(img).resize(((bx1 - bx0) * s, (by1 - by0) * s), Image.NEAREST)
    d = ImageDraw.Draw(im)
    seen = set()
    for k in keys:
        bid = place[k][0]
        if bid in seen:
            continue
        seen.add(bid)
        rp = m.intended(bid, place[k][2] if len(place[k]) > 2 else None)
        for g in getattr(rp, "geoms", [rp]) if rp is not None else []:
            d.line([((x - bx0) * s, (y - by0) * s) for x, y in g.exterior.coords], fill=(220, 30, 30), width=1)
    if title:
        d.rectangle([0, 0, len(title) * 7 + 8, 16], fill=(255, 255, 255))
        d.text((4, 2), title, fill=(0, 0, 0))
    im.save(path)
    return path


if __name__ == "__main__":
    box = tuple(int(v) for v in sys.argv[1:5]) if len(sys.argv) >= 5 else BOX
    m = lab.Map()
    pl = baseline(m, box)
    res, merges, sc = measure(m, pl, box)
    print(picture(m, pl, os.path.join(lab.HERE, "baseline.png"), box, merges, title="baseline (blocks.py as built)"))
    worst = sorted(((v[3], b, v) for b, v in sc.items() if v[0] >= 150))[:8]
    print("worst big shapes:", [(b, v[0], v[1], round(v[3], 2)) for _s, b, v in worst])
    print("merges:", merges[:10])
