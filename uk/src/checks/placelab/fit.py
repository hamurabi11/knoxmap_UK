"""(b) and (c): placing each building's intended outline so it keeps off the street and its neighbours.

    python fit.py B|C        (the test boxes) -> fit_<box>.json, fit_<box>_<method>.png

Every method starts from S0, the intended outline (real shape, turned and moved as blocks placed it) squared
on the tiles as blocks squares (tile middles, then rectangles at least 2 wide). Buildings go biggest first; a
building may not stand on the street (carriageway, bays, verge, pavement as the hand-over drew them) nor on
another's tiles, nor touch one whose outline stands MERGE_GAP or more from it (a tile kept between them).
Squares no method can clear are trimmed.

  s0       S0 as it is: the pressure (a)
  trim     S0 less the squares it may not have (blocks' trims, roughly)
  shift    (b1) the whole of S0 moved up to SHIFT tiles to where it clashes least, then trimmed
  garden   (b2) the clashing squares taken off and put back on the far side of their row or column
           (into the garden or field behind), on free land; rectangles again
  reshape  (c) the outline scaled per axis (to SCALES) about the side away from the clash, or turned square
           to the grid, and shifted a little; the candidate truest to the outline with no clash wins
  best     (b)+(c): of shift, garden and reshape, per building, the one truest to its outline with no clash
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import shapely
from shapely import affinity
from scipy import ndimage
from shapely.geometry import shape

import lab
import measure
from lab import B

BOXES = {"B": (650, 1150, 850, 1350), "C": (787, 712, 937, 862), "A": (650, 1600, 850, 1800),
         "W": (900, 1460, 1050, 1610)}
WHOLE_GRADES = ("I", "II*")     # listed buildings only moved and turned, their shape never changed
WHOLE_SHIFT = 5
WHOLE_TURNS = (0, -10, -7.5, -5, -2.5, 2.5, 5, 7.5, 10)


def whole_listed(m) -> dict:
    """{base id: grade} of the map's grade I and II* listed buildings."""
    import re
    path = os.path.join(m.dir, "listed_buildings.json")
    if not os.path.exists(path):
        return {}
    out = {}
    for b in json.load(open(path, encoding="utf-8"))["buildings"]:
        if b.get("grade") in WHOLE_GRADES and b.get("osm_id"):
            out[re.sub(r"(u\d+|p\d+)+$", "", str(b["osm_id"]))] = b["grade"]
    return out
MARGIN = 25
MERGE_GAP = measure.MERGE_GAP
SHIFT = 3
SCALES = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)
CROSS = ndimage.generate_binary_structure(2, 1)


def outlines(m, box):
    """{base id: (intended polygon, frame, lidar_only)} for buildings meeting the box and its margin."""
    x0, y0, x1, y1 = box
    wide = (x0 - MARGIN, y0 - MARGIN, x1 + MARGIN, y1 + MARGIN)
    pieces = {}
    for key, bid, p, polys in m.buildings(wide):
        pieces.setdefault(bid, [p, []])[1].extend(polys)
    out = {}
    for bid, (p, polys) in pieces.items():
        fr = p.get("lidar_frame")
        g = m.intended(bid, fr) if fr else None
        lo = g is None
        if lo:
            g = shapely.union_all(polys)
        if g is None or g.is_empty:
            continue
        base = g
        if g.area >= B.BIG_TILES:              # blocks' rectilinear step (square_big; its LiDAR check left out)
            sq = lab.squared(g, B.SQUARE_DEG)
            if sq.symmetric_difference(g).area <= 0.15 * g.area:     # stand-in for its LiDAR check
                base = sq
        out[bid] = (base, fr, lo, g)
    return out


class Canvas:
    """The test window: street, and building tiles as one label image."""

    def __init__(self, m, box, outs=None):
        x0, y0, x1, y1 = box[0] - MARGIN, box[1] - MARGIN, box[2] + MARGIN, box[3] + MARGIN
        if outs:                                   # wide enough for every building's whole outline
            u = shapely.union_all([v[3] for v in outs.values()] + [v[0] for v in outs.values()]).bounds
            x0, y0 = min(x0, int(u[0]) - 6), min(y0, int(u[1]) - 6)
            x1, y1 = max(x1, int(u[2]) + 7), max(y1, int(u[3]) + 7)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(m.W, x1), min(m.H, y1)
        self.x0, self.y0, self.w, self.h = x0, y0, x1 - x0, y1 - y0
        self.street = m.layer[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w] > 0

    def raster(self, g):
        return lab.mask_of(getattr(g, "geoms", [g]), self.x0, self.y0, self.w, self.h)


def squared(mask):
    return B.rect_cover(mask) if mask.sum() >= 4 else mask


def shift(mask, dx, dy):
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    ys, xs = ys + dy, xs + dx
    ok = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
    out[ys[ok], xs[ok]] = True
    return out


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def away(forbid_hit, mask):
    """The unit step away from the clash: from the clashing squares' middle towards the building's."""
    ys, xs = np.nonzero(forbid_hit)
    by, bx = np.nonzero(mask)
    vx, vy = bx.mean() - xs.mean(), by.mean() - ys.mean()
    return (int(np.sign(vx)) if abs(vx) >= 0.4 * abs(vy) else 0,
            int(np.sign(vy)) if abs(vy) >= 0.4 * abs(vx) else 0)


def garden(mask, forbid):
    """The clashing squares off, each put back at the far end of its row or column (away from the clash), on
    free land; rectangles again."""
    hit = mask & forbid
    if not hit.any():
        return mask
    dx, dy = away(hit, mask)
    out = mask & ~forbid
    lost = 0
    if dy:
        for x in np.unique(np.nonzero(hit)[1]):
            n = int(hit[:, x].sum())
            col = np.nonzero(out[:, x])[0]
            if not len(col):
                continue
            y = col.max() if dy > 0 else col.min()
            while n:
                y += dy
                if not (0 <= y < mask.shape[0]) or forbid[y, x]:
                    lost += n
                    break
                out[y, x] = True
                n -= 1
    if dx:
        for y in np.unique(np.nonzero(hit)[0]):
            n = int(hit[y].sum()) if not dy else 0     # a corner hit (both ways) moves along y only
            row = np.nonzero(out[y])[0]
            if not len(row) or not n:
                continue
            x = row.max() if dx > 0 else row.min()
            while n:
                x += dx
                if not (0 <= x < mask.shape[1]) or forbid[y, x]:
                    break
                out[y, x] = True
                n -= 1
    sq = squared(out)
    return sq & ~forbid


def destair(c):
    """A dwelling's tiles without a staircase: rectangles at least 3 wide, or its one biggest rectangle."""
    if not c.any() or not measure.staircase(c):
        return c
    c3 = B.rect_cover(c, side=3) if c.sum() >= 9 else c
    if c3.sum() >= 0.6 * c.sum() and not measure.staircase(c3):
        return c3
    return B.rect_cover(c, side=2, most=1)


def reshape_candidates(g, cv, forbid, base):
    """(mask, turned) for the outline scaled about the side away from the clash and/or turned square, shifted."""
    hit = base & forbid
    dx, dy = away(hit, base) if hit.any() else (0, 0)
    x0, y0, x1, y1 = g.bounds
    # the anchor: the outline's side away from the clash stays where it is
    ax = x1 if dx < 0 else x0 if dx > 0 else (x0 + x1) / 2
    ay = y1 if dy < 0 else y0 if dy > 0 else (y0 + y1) / 2
    bases = [(g, 0.0)]
    if g.area >= 150:
        t = B.wall_angle(g)
        if abs(t) >= 3:
            bases.append((affinity.rotate(g, -t, origin=g.centroid), -t))    # the whole turned square
        for tol in (20, 30):                                               # each wing squared to the grid
            gq = B.squared_walls(g, tol)
            if gq is not g and gq.is_valid and not gq.is_empty:
                bases.append((gq, 0.0))
    for gt, turn in bases:
        for sx in SCALES:
            for sy in SCALES:
                if sx * sy < 0.6:
                    continue
                gs = affinity.scale(gt, sx, sy, origin=(ax, ay))
                mk = squared(cv.raster(gs))
                for ddx in (-1, 0, 1, 2 * dx):
                    for ddy in (-1, 0, 1, 2 * dy):
                        yield shift(mk, ddx, ddy), turn


def place(m, box, method):
    outs = outlines(m, box)
    cv = Canvas(m, box, outs)
    listed = {b: g for b, g in whole_listed(m).items() if b in outs}
    order = sorted(outs, key=lambda b: (b not in listed, -outs[b][0].area))
    s0 = {b: squared(cv.raster(outs[b][3] if b in listed else outs[b][0])) for b in order}
    ref = {b: cv.raster(outs[b][3]) for b in order}          # the outline itself on the tiles: the truth
    tree = shapely.STRtree([outs[b][0] for b in order])
    apart = {}                     # neighbours that must keep a tile between: apart in reality (not as moved)
    real = {b: m.real_px(b) for b in order}
    for i, b in enumerate(order):
        g = outs[b][0]
        apart[b] = []
        for j in tree.query(g.buffer(4)):
            o = order[j]
            if o == b:
                continue
            ra, rb = real[b], real[o]
            d = ra.distance(rb) if ra is not None and rb is not None else g.distance(outs[o][0])
            if d >= MERGE_GAP:
                apart[b].append(o)
    final = dict(s0)
    how = {}
    turned_ref = {}
    for b in order:
        g = outs[b][3]
        t = B.wall_angle(g) if g.area >= 150 else 0.0
        turned_ref[b] = (cv.raster(affinity.rotate(g, -t, origin=g.centroid)), abs(t)) if abs(t) >= 3 else (None, 0.0)

    def score(c, b, corner_cost=0.0):
        refs = [ref[b]] + ([turned_ref[b][0]] if turned_ref[b][0] is not None else [])
        sc = max(iou(c, shift(r, ex, ey)) for r in refs for ex in (-2, -1, 0, 1, 2) for ey in (-2, -1, 0, 1, 2))
        return sc - corner_cost * measure.corners(c)

    for b in order:
        if method == "s0":
            continue
        others = np.zeros_like(cv.street)
        near = np.zeros_like(cv.street)
        for o in order:
            if o != b:
                others |= final[o]
        for o in apart[b]:
            near |= ndimage.binary_dilation(final[o], CROSS)
        forbid = cv.street | others | near
        mk = s0[b]
        if b in listed:
            if not (mk & forbid).any():
                how[b] = "listed: as placed"
                continue
            g = outs[b][3]
            t_sq = -B.wall_angle(g)
            best_w = None
            for turn in sorted(set(WHOLE_TURNS + ((t_sq,) if abs(t_sq) >= 1 else ())), key=abs):
                gm = squared(cv.raster(affinity.rotate(g, turn, origin=g.centroid) if turn else g))
                for dx in range(-WHOLE_SHIFT, WHOLE_SHIFT + 1):
                    for dy in range(-WHOLE_SHIFT, WHOLE_SHIFT + 1):
                        k = (int((shift(gm, dx, dy) & forbid).sum()), abs(dx) + abs(dy) + abs(turn) / 2.5)
                        if best_w is None or k < best_w[0]:
                            best_w = (k, gm, dx, dy, turn)
            (clash, _cost), gm, dx, dy, turn = best_w
            final[b] = shift(gm, dx, dy)               # whole, even where it still clashes
            how[b] = f"listed: moved ({dx},{dy}) turned {turn:+.1f}" + (f", {clash} squares still clash" if clash else "")
            continue
        angled_big = method == "square" and outs[b][3].area >= 150 and lab.off_grid(outs[b][3]) >= 0.3
        cc = 0.002 if method == "square" else 0.0
        if not (mk & forbid).any() and not angled_big:
            how[b] = "clear"
            continue
        cands = []
        if not (mk & forbid).any():
            cands.append(("clear", mk, score(mk, b, cc)))
        if method in ("shift", "best", "square", "rowsafe"):
            best_s = min(((int((shift(mk, dx, dy) & forbid).sum()), abs(dx) + abs(dy), dx, dy)
                          for dx in range(-SHIFT, SHIFT + 1) for dy in range(-SHIFT, SHIFT + 1)))
            c = shift(mk, best_s[2], best_s[3]) & ~forbid
            cands.append(("shift", c, score(c, b, cc)))
        if method in ("garden", "best", "square", "rowsafe"):
            c = garden(mk, forbid)
            cands.append(("garden", c, score(c, b, cc)))
        if method in ("reshape", "best", "square", "rowsafe"):
            bestc = None
            for c, _turn in reshape_candidates(outs[b][3], cv, forbid, mk):
                if (c & forbid).any() or c.sum() < 4:
                    continue
                sc = score(c, b, cc)
                if bestc is None or sc > bestc[2]:
                    bestc = ("reshape", c, sc)
            if bestc is not None:
                cands.append(bestc)
        if method == "trim" or not cands:
            c = mk & ~forbid
            cands.append(("trim", c, score(c, b, cc)))
        if method == "rowsafe" and m.kind.get(b) in measure.DWELLING and not measure.staircase(mk):
            cands = [(n_, destair(c_), 0.0) for n_, c_, _s in cands]
            cands = [(n_, c_, score(c_, b, cc)) for n_, c_, _s in cands]
        name, c, _sc = max(cands, key=lambda t: t[2])
        final[b] = c
        how[b] = name
    return cv, outs, final, how


def to_place(cv, outs, final, box):
    """measure's placement format, only buildings with tiles in the box."""
    out = {}
    for b, mk in final.items():
        if not mk.any():
            out[b] = (b, (cv.x0, cv.y0, mk), outs[b][1])
            continue
        out[b] = (b, (cv.x0, cv.y0, mk), outs[b][1])
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "B"
    box = BOXES[which]
    m = lab.Map()
    path = os.path.join(lab.HERE, f"fit_{which}.json")
    rows = json.load(open(path)) if os.path.exists(path) and len(sys.argv) > 2 else {}
    pl = measure.baseline(m, box)
    res, merges, _sc = measure.measure(m, pl, box, quiet=True)
    measure.picture(m, pl, os.path.join(lab.HERE, f"fit_{which}_blocks.png"), box, merges,
                    title=f"{which}: blocks.py as built")
    rows["blocks"] = res
    print("blocks ", json.dumps(res))
    for method in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("s0", "trim", "shift", "garden", "reshape", "best", "square", "rowsafe")):
        cv, outs, final, how = place(m, box, method)
        pl = to_place(cv, outs, final, box)
        res, merges, _sc = measure.measure(m, pl, box, quiet=True)
        from collections import Counter
        res["how"] = dict(Counter(v if not v.startswith("listed") else "listed" for v in how.values()))
        res["listed"] = {b: v for b, v in how.items() if v.startswith("listed")}
        rows[method] = res
        print(f"{method:8s}", json.dumps(res))
        measure.picture(m, pl, os.path.join(lab.HERE, f"fit_{which}_{method}.png"), box, merges,
                        title=f"{which}: {method}")
    json.dump(rows, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
