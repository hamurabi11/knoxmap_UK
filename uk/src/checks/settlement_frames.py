"""Each settlement turned square to the tiles on its own, the land between warped to join them.

    python settlement_frames.py <knoxmap map dir> [--budget 10] [--free-edge] [--turn "Odiham=69.14" ...]
                                [--box S,W,N,E] [--min-buildings 50] [--spacing 50] [--out <dir>]

--box: the map dir holds only an OSM download (new_map.py <name> S W N E --download-only).

Offline (PLAN, open decision "One frame for the region, or a frame per town?"): reads the
map's OSM download, changes nothing in the map. A grid repeats every 90 degrees, so a
settlement's turn is taken as the one nearest the land's (north-up, 0): Odiham's 69.1 is
-20.9 here. By default the map's edges stay where they are (a north-up map's rectangle, and
a neighbouring north-up map still joins it) and only the land inside bends; --free-edge lets
the edge go where the land takes it (the rectangle holding it grows).

1. Settlements: buildings inside the map within LINK_M of each other, chained; MIN_BUILDINGS
   or more get a frame, those within MERGE_M of each other one frame together. Named after
   the nearest place in out/frames/settlements.json or NAMED.
2. Each one's turn: the angle (0.5-degree steps, -45..45) with the best score, the mean of
   the share of its buildings square to the tiles and the share of its road length on the
   8 directions, both within TOL degrees - within the budget: biggest first, at most
   --budget degrees a km of open ground from each settlement already framed and from the
   map's edge (north-up; not with --free-edge). A settlement whose turn beats north-up by
   less than MIN_GAIN rides the land. --turn sets one (a settlement whose name starts so,
   framed at that turn, as on another map: its landmarks' plans then fit by quarter turns).
3. The warp: a triangle mesh every --spacing metres. Mesh points inside a framed
   settlement (its buildings + REGION_M) move as one rigid body at its turn, sliding to
   wherever bends the land least (pinning each one's middle crushed the land between: a
   3 km town turned 16 degrees moves its ends 400 m); the map's edge is pinned, or with
   --free-edge the biggest settlement anchored; the rest is as-rigid-as-possible
   (local/global, from turns spread smoothly between the bodies', until nothing moves).
4. Measured: in the countryside (outside every settlement), the turn, right-angle change,
   scale and stretch of each triangle; how far a straight 2 km road bows; and, over the
   whole map, buildings square and roads on the 8 directions north-up, at the old single
   turn and warped.

Writes <out>/frames.json, report.json, warp.json (the warp for new_map.py --warp: the mesh's
warped points, its origin in UTM), warp.npz (mesh points before/after, metres from the
map's bottom-left, y north) and pictures: warp_map.png (north-up | warped), warp_field.png
(turn and right-angle change), warp_<settlement>.png (close-ups).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely
from PIL import Image, ImageDraw
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # src: our packages
import ukpaths  # noqa: E402

sys.path.insert(0, ukpaths.KNOX)
from generator import osm  # noqa: E402
from generator.rendering.projection import Projector, cover_bbox  # noqa: E402

LINK_M = 60.0            # buildings this close are one settlement (as settlements.json, 2026-10-10)
MERGE_M = 300.0          # settlements this close share one frame
BUDGET = 10.0            # degrees of turn a km of open ground, at most (--budget)
MIN_BUILDINGS = 50       # a frame of its own from this many buildings
REGION_M = 30.0          # a settlement's rigid ground: its buildings grown by this
TOL = 3.0                # degrees: square to the tiles / on one of the 8 directions
MIN_GAIN = 0.03          # best score over north-up's below this: rides the land
ARAP_ITERS = 300         # local/global rounds at most; stops once no point moves ARAP_STILL_M
ARAP_STILL_M = 0.01
OLD_TURN = 69.14         # the town maps' turn (Odiham_town_graph), for comparison
# Vehicle roads (gridangle.GRID_ROADS's classes; paths wander, motorways cut across)
ROADS = {"residential", "service", "unclassified", "tertiary", "secondary", "primary", "living_street",
         "pedestrian", "primary_link", "secondary_link", "tertiary_link"}
NAMED = {"Odiham": (51.2538, -0.9395), "North Warnborough": (51.2607, -0.9610),   # no place nodes in the download
         "Alton": (51.1497, -0.9737)}
MAJOR = {"primary", "secondary", "tertiary", "trunk"}   # roads whose bow is reported by name (A339, B3349)
MAJOR_MIN_M = 300.0      # a way at least this long, wholly out of every settlement
SETTLEMENTS = os.path.join(HERE, "..", "..", "out", "frames", "settlements.json")


def arg(k, default=None):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else default


def mod_signed(a, period):
    """a folded into (-period/2, period/2]."""
    return (np.asarray(a) + period / 2) % period - period / 2


def rot(t):
    c, s = math.cos(math.radians(t)), math.sin(math.radians(t))
    return np.array([[c, -s], [s, c]])


# ---- the map's OSM in metres (x east, y north, from the map's bottom-left) ----------------------

def load(map_dir, box_ll=None):
    """The map's OSM; with box_ll (S, W, N, E) a download alone (new_map.py --download-only),
    no map rendered."""
    name = os.path.basename(os.path.normpath(map_dir))
    if box_ll:
        cache = f"{name}_turned_osm.json.gz"
        with gzip.open(os.path.join(map_dir, cache), "rt", encoding="utf-8") as fh:
            got = json.load(fh).get("bbox")             # whatever the download covers
        info = {"bbox": dict(zip(("south", "west", "north", "east"), box_ll)), "meters_per_tile": 1.0,
                "osm_cache": cache, "osm_bbox": got or cover_bbox(*box_ll, 1.0)}
    else:
        info = json.load(open(os.path.join(map_dir, f"{name}_info.json"), encoding="utf-8"))
    b = info["bbox"]
    proj = Projector.build(b["south"], b["west"], b["north"], b["east"], info["meters_per_tile"], 0.0)
    feats = osm.load_cache(os.path.join(map_dir, info["osm_cache"]), tuple(info["osm_bbox"]), filters=None)
    mpt, H = proj.meters_per_tile, proj.height

    def xy(lat, lon):
        px, py = proj.to_px(lat, lon)
        return px * mpt, (H - py) * mpt

    box = shapely.box(0, 0, proj.width * mpt, proj.height * mpt)
    buildings, roads, major = [], [], []
    for f in feats:
        if f.kind != "way" or len(f.geometry) < 2:
            continue
        pts = [xy(la, lo) for la, lo in f.geometry]
        if "building" in f.tags and len(pts) >= 4:
            p = shapely.Polygon(pts)
            if p.is_valid and p.area > 4 and box.contains(p.centroid):    # the margin's (Hook) left out
                buildings.append(p)
        elif f.tags.get("highway") in ROADS:
            part = shapely.LineString(pts).intersection(box)
            roads += [np.array(g.coords) for g in getattr(part, "geoms", [part])
                      if g.geom_type == "LineString" and len(g.coords) >= 2]
            if f.tags.get("highway") in MAJOR:
                major += [(f.tags.get("ref") or f.tags.get("name") or f.tags["highway"], np.array(g.coords))
                          for g in getattr(part, "geoms", [part]) if g.geom_type == "LineString" and g.length >= MAJOR_MIN_M]
    return info, proj, buildings, roads, major, (proj.width * mpt, proj.height * mpt)


def road_bows(major, warp, regions):
    """Each named main road's bow, out of every settlement: per way, how far its warped line
    strays from the way itself moved rigidly onto it (best turn and shift). {ref: (km, max m)}."""
    out = {}
    for ref, pts in major:
        if any(shapely.LineString(pts).intersects(r) for r in regions):
            continue
        w = warp(pts)
        a, b = pts - pts.mean(0), w - w.mean(0)
        u, _s, vt = np.linalg.svd(a.T @ b)
        R = (u @ vt).T
        if np.linalg.det(R) < 0:
            continue
        dev = float(np.abs(b - a @ R.T).max())
        km = float(np.hypot(*np.diff(pts, axis=0).T).sum()) / 1000
        k0, m0 = out.get(ref, (0.0, 0.0))
        out[ref] = (round(k0 + km, 2), round(max(m0, dev), 1))
    return dict(sorted(out.items(), key=lambda kv: -kv[1][1]))


def building_angles(buildings):
    """Each building's long side, degrees from east (mod 90)."""
    out = []
    for p in buildings:
        r = np.array(p.minimum_rotated_rectangle.exterior.coords)
        e = np.diff(r[:3], axis=0)
        k = int(np.argmax(np.hypot(e[:, 0], e[:, 1])))
        out.append(math.degrees(math.atan2(e[k, 1], e[k, 0])))
    return mod_signed(out, 90.0)


def segments(roads):
    """(midpoints, angles mod 45, lengths) of every road segment."""
    s = np.concatenate([np.stack([r[:-1], r[1:]], axis=1) for r in roads])
    d = s[:, 1] - s[:, 0]
    return s.mean(axis=1), np.degrees(np.arctan2(d[:, 1], d[:, 0])), np.hypot(d[:, 0], d[:, 1])


def score(b_ang, s_ang, s_len, turn):
    """(buildings square, roads on the 8 directions) after turning by `turn`."""
    sq = np.abs(mod_signed(b_ang + turn, 90.0)) <= TOL
    on = np.abs(mod_signed(s_ang + turn, 45.0)) <= TOL
    return (float(sq.mean()) if len(sq) else 0.0,
            float((s_len * on).sum() / s_len.sum()) if s_len.sum() else 0.0)


# ---- settlements --------------------------------------------------------------------------------

def settlements(buildings, b_ang, mids, s_ang, s_len, proj, size, budget, free_edge=False, fixed=None):
    """The settlements and their turns; `fixed` {name start: turn} sets a turn (--turn)."""
    tree = shapely.STRtree(buildings)
    i, j = tree.query(buildings, predicate="dwithin", distance=LINK_M)
    n = len(buildings)
    _, lab = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
    # settlements closer than MERGE_M are one frame (Odiham and North Warnborough)
    groups = [np.flatnonzero(lab == c) for c in np.unique(lab)]
    groups = [g for g in groups if len(g) >= MIN_BUILDINGS]
    regions = [shapely.union_all([buildings[k].buffer(REGION_M, 4) for k in g]).buffer(0) for g in groups]
    m = len(groups)
    near = [(a, b) for a in range(m) for b in range(a + 1, m) if regions[a].distance(regions[b]) < MERGE_M]
    _, glab = connected_components(sp.coo_matrix((np.ones(len(near)), ([a for a, _ in near], [b for _, b in near])),
                                                 shape=(m, m)), directed=False)
    names = []
    for s in json.load(open(SETTLEMENTS, encoding="utf-8")):
        x, y = s["x"] - proj.min_x_m, s["y"] - proj.min_y_m        # same UTM zone as the projector
        names.append((s["name"], x, y))
    for nm, (la, lo) in NAMED.items():
        px, py = proj.to_px(la, lo)
        names.append((nm, px * proj.meters_per_tile, size[1] - py * proj.meters_per_tile))
    turns = np.arange(-45.0, 45.0, 0.5)
    k0 = int(np.flatnonzero(turns == 0.0)[0])
    edge = shapely.box(0, 0, *size).exterior
    out = []
    for c in np.unique(glab):
        members = np.flatnonzero(glab == c)
        idx = np.concatenate([groups[g] for g in members])
        region = shapely.union_all([regions[g] for g in members])
        inside = shapely.contains_xy(region, mids[:, 0], mids[:, 1])
        curve = [score(b_ang[idx], s_ang[inside], s_len[inside], t) for t in turns]
        tot = np.array([(a + b) / 2 for a, b in curve])
        parts = []
        for g in members:
            cx, cy = regions[g].centroid.x, regions[g].centroid.y
            nm = min(names, key=lambda t: math.hypot(t[1] - cx, t[2] - cy))
            parts.append(nm[0] if math.hypot(nm[1] - cx, nm[2] - cy) < 1500 else f"cluster@{cx:.0f},{cy:.0f}")
        parts = sorted(set(parts), key=parts.index)
        out.append({"name": " + ".join(parts), "buildings": len(idx), "road_m": round(float(s_len[inside].sum())),
                    "centre": [round(region.centroid.x, 1), round(region.centroid.y, 1)],
                    "best_turn": float(turns[int(np.argmax(tot))]), "best_score": round(float(tot.max()), 3),
                    "at_north_up": round(float(tot[k0]), 3), "region": region, "_curve": curve, "_tot": tot,
                    "_score": lambda t, idx=idx, inside=inside: score(b_ang[idx], s_ang[inside], s_len[inside], t),
                    "edge_m": round(region.distance(edge))})
    # turns within the budget, biggest settlement first: from each framed one and from the edge
    # (north-up, pinned) at most `budget` degrees a km of the open ground between
    # A grid repeats every 90 degrees: a turn is compared modulo 90, and given as the one (t + 90k)
    # nearest the nearest settlement framed before it, so the land between turns the short way
    # (Alton 41.3 and Odiham -20.9 are 28 degrees apart as 41.3 and 69.1, not 62).
    out.sort(key=lambda s: -s["buildings"])
    framed = []

    def nearest_turn(t, s):
        if not framed:
            return t
        f = min(framed, key=lambda f: s["region"].distance(f["region"]))
        return f["turn"] + float(mod_signed(t - f["turn"], 90.0))

    for s in out:
        parts = s["name"].split(" + ")
        pin = next((t for nm, t in (fixed or {}).items() if any(p.startswith(nm) for p in parts)), None)
        if pin is not None:                          # set by hand: framed at it, whatever the budget
            s["framed"], s["turn"] = True, nearest_turn(float(pin), s)
            sq, on = s["_score"](s["turn"])
            s["score"], s["buildings_square"], s["roads_8dir"] = round((sq + on) / 2, 3), round(sq, 3), round(on, 3)
            framed.append(s)
            continue
        ok = np.ones(len(turns), bool) if free_edge else np.abs(turns) <= budget * s["edge_m"] / 1000
        for f in framed:
            ok &= np.abs(mod_signed(turns - f["turn"], 90.0)) <= budget * s["region"].distance(f["region"]) / 1000
        tot = np.where(ok, s["_tot"], -1.0)
        k = int(np.argmax(tot))
        # riding the land: north-up, or with a free edge about the nearest framed settlement's turn
        land = (min(framed, key=lambda f: s["region"].distance(f["region"]))["turn"]
                if free_edge and framed else 0.0)
        kl = int(np.argmin(np.abs(mod_signed(turns - land, 90.0))))
        s["at_land"] = round(float(s["_tot"][kl]), 3)
        s["framed"] = bool(tot[k] - s["_tot"][kl] >= MIN_GAIN)
        if not s["framed"]:
            k = kl
        s["turn"] = nearest_turn(float(turns[k]), s) if s["framed"] else land
        s["score"] = round(float(s["_tot"][k]), 3)
        s["buildings_square"], s["roads_8dir"] = (round(v, 3) for v in s["_curve"][k])
        if s["framed"]:
            framed.append(s)
    for s in out:
        del s["_curve"], s["_tot"], s["_score"]
    return out


# ---- the warp -----------------------------------------------------------------------------------

class Mesh:
    def __init__(self, size, spacing, margin):
        """A regular grid over the map and `margin` metres round it (the OSM download's reach:
        the projector maps every feature through it, and extrapolating past a mesh can fold)."""
        self.h = spacing
        self.o = -math.ceil(margin / spacing) * spacing
        self.nx = int(math.ceil((size[0] - 2 * self.o) / spacing)) + 1
        self.ny = int(math.ceil((size[1] - 2 * self.o) / spacing)) + 1
        gx, gy = np.meshgrid(self.o + np.arange(self.nx) * spacing, self.o + np.arange(self.ny) * spacing)
        self.p = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.outside = ~((self.p[:, 0] > 0) & (self.p[:, 0] < size[0]) & (self.p[:, 1] > 0) & (self.p[:, 1] < size[1]))
        idx = np.arange(self.nx * self.ny).reshape(self.ny, self.nx)
        a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
        self.tri = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
        # 8 neighbours: sides weight 1, diagonals 0.5
        e = [(idx[:, :-1], idx[:, 1:], 1.0), (idx[:-1, :], idx[1:, :], 1.0),
             (idx[:-1, :-1], idx[1:, 1:], 0.5), (idx[:-1, 1:], idx[1:, :-1], 0.5)]
        self.ei = np.concatenate([x.ravel() for x, _, _ in e])
        self.ej = np.concatenate([y.ravel() for _, y, _ in e])
        self.ew = np.concatenate([np.full(x.size, w) for x, _, w in e])

    def solve(self, pinned, bodies, rounds=None):
        """ARAP: the points `pinned` stay put; each body (points, turn, centre) is turned rigidly
        by its turn and slides wherever bends the land least (the first body is anchored at its
        centre when nothing is pinned); the rest as rigid as they can be."""
        n = len(self.p)
        i, j, w = self.ei, self.ej, self.ew
        L = sp.coo_matrix((np.concatenate([w, w, -w, -w]),
                           (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))), shape=(n, n)).tocsr()
        # q = M z + d: z the free points and each sliding body's shift
        d = np.zeros((n, 2))
        var = np.full(n, -1)
        taken = np.zeros(n, bool)
        taken[pinned] = True
        d[pinned] = self.p[pinned]
        nv = 0
        theta = np.full(n, np.nan)                       # each point's turn, to start from (below)
        theta[pinned] = 0.0
        for k, (pts, turn, c) in enumerate(bodies):
            pts = pts[~taken[pts]]
            taken[pts] = True
            theta[pts] = math.radians(turn)
            d[pts] = (self.p[pts] - c) @ rot(turn).T
            if k == 0 and not len(pinned):
                d[pts] += c                              # anchored
            else:
                var[pts] = nv
                nv += 1
        free = np.flatnonzero(~taken)
        var[free] = nv + np.arange(len(free))
        nv += len(free)
        rows = np.flatnonzero(var >= 0)
        M = sp.coo_matrix((np.ones(len(rows)), (rows, var[rows])), shape=(n, nv)).tocsr()
        lu = spla.splu((M.T @ L @ M).tocsc())
        # Start each point at a turn spread smoothly between the bodies' (and the pinned edge's 0):
        # from no turn at all, the rounds carry a body's turn outwards a few points at a time, and
        # 40 of them left a 15 km region half-turned (land at 24 between towns at 41 and 69: folds).
        known = np.flatnonzero(~np.isnan(theta))
        if len(known):
            unk = np.flatnonzero(np.isnan(theta))
            theta[unk] = spla.spsolve(L[unk][:, unk].tocsc(), -(L[unk][:, known] @ theta[known]))
        else:
            theta[:] = 0.0
        R = np.stack([np.stack([np.cos(theta), -np.sin(theta)], -1),
                      np.stack([np.sin(theta), np.cos(theta)], -1)], -2)
        q = self.p.copy()
        e0 = self.p[i] - self.p[j]
        rounds = rounds or ARAP_ITERS
        self.rounds, self.last_move = rounds, 0.0
        for it in range(rounds):
            q_before = q
            # global: L q = sum_j w (R_i + R_j)/2 (p_i - p_j), over q = M z + d
            r = np.einsum("kab,kb->ka", (R[i] + R[j]) / 2, e0) * w[:, None]
            b = np.zeros((n, 2))
            np.add.at(b, i, r)
            np.add.at(b, j, -r)
            z = np.stack([lu.solve(M.T @ (b[:, k] - L @ d[:, k])) for k in range(2)], 1)
            q = M @ z + d
            # local: each point's best rotation of its edges
            e1 = q[i] - q[j]
            cr = w * (e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0])
            dt = w * (e0 * e1).sum(1)
            C, D = np.zeros(n), np.zeros(n)
            np.add.at(C, i, cr); np.add.at(C, j, cr)
            np.add.at(D, i, dt); np.add.at(D, j, dt)
            a = np.arctan2(C, D)
            R = np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)
            self.last_move = float(np.abs(q - q_before).max())
            if it and self.last_move < ARAP_STILL_M:
                self.rounds = it + 1
                break
        return q

    def apply(self, q, pts):
        """Points (metres, rest) to the warped place: barycentric in their triangle."""
        pts = np.asarray(pts, float)
        cx = np.clip(((pts[:, 0] - self.o) // self.h).astype(int), 0, self.nx - 2)
        cy = np.clip(((pts[:, 1] - self.o) // self.h).astype(int), 0, self.ny - 2)
        a = cy * self.nx + cx
        b, c, d = a + 1, a + self.nx, a + self.nx + 1
        u = (pts[:, 0] - self.p[a, 0]) / self.h
        v = (pts[:, 1] - self.p[a, 1]) / self.h
        upper = u >= v                                   # triangle a b d, else a d c
        out = np.where(upper[:, None],
                       q[a] + u[:, None] * (q[b] - q[a]) + v[:, None] * (q[d] - q[b]),
                       q[a] + v[:, None] * (q[c] - q[a]) + u[:, None] * (q[d] - q[c]))
        return out


def jacobians(mesh, q):
    t = mesh.tri
    P = np.stack([mesh.p[t[:, 1]] - mesh.p[t[:, 0]], mesh.p[t[:, 2]] - mesh.p[t[:, 0]]], -1)
    Q = np.stack([q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]], -1)
    return Q @ np.linalg.inv(P)


def triangle_measures(J):
    turn = np.degrees(np.arctan2(J[:, 1, 0] - J[:, 0, 1], J[:, 0, 0] + J[:, 1, 1]))
    ex, ey = J[:, :, 0], J[:, :, 1]
    cosang = (ex * ey).sum(1) / (np.linalg.norm(ex, axis=1) * np.linalg.norm(ey, axis=1))
    shear = np.abs(90.0 - np.degrees(np.arccos(np.clip(cosang, -1, 1))))
    s = np.linalg.svd(J, compute_uv=False)
    return turn, shear, (np.sqrt(s[:, 0] * s[:, 1]) - 1) * 100, (s[:, 0] / s[:, 1] - 1) * 100


# ---- pictures -----------------------------------------------------------------------------------

def draw(size, buildings, roads, regions, warp=None, scale=0.5, grid=250.0, box=None):
    """A plan: roads, buildings, settlement ground, a grid every `grid` metres (warped too)."""
    x0, y0, x1, y1 = box or (0, 0, *size)
    W, H = int((x1 - x0) * scale), int((y1 - y0) * scale)
    im = Image.new("RGB", (W, H), (236, 233, 222))
    dr = ImageDraw.Draw(im)
    f = warp or (lambda pts: np.asarray(pts, float))

    def px(pts):
        p = f(pts)
        return [((x - x0) * scale, (y1 - y) * scale) for x, y in p]

    for reg in regions:
        for g in getattr(reg, "geoms", [reg]):
            dr.polygon(px(np.array(g.exterior.coords)), fill=(222, 214, 196))
    for gx in np.arange(0, size[0] + 1, grid):
        dr.line(px(np.stack([np.full(200, gx), np.linspace(0, size[1], 200)], 1)), fill=(160, 190, 220), width=1)
    for gy in np.arange(0, size[1] + 1, grid):
        dr.line(px(np.stack([np.linspace(0, size[0], 200), np.full(200, gy)], 1)), fill=(160, 190, 220), width=1)
    for r in roads:
        dr.line(px(r), fill=(90, 90, 90), width=max(1, int(6 * scale)))
    for b in buildings:
        dr.polygon(px(np.array(b.exterior.coords)), fill=(178, 70, 60))
    return im


def main() -> int:
    global MIN_BUILDINGS
    map_dir = sys.argv[1]
    MIN_BUILDINGS = int(arg("--min-buildings", MIN_BUILDINGS))
    budget = float(arg("--budget", BUDGET))
    free_edge = "--free-edge" in sys.argv
    fixed = {}
    for k, v in enumerate(sys.argv):
        if v == "--turn":                            # --turn "Odiham=-20.856" (a name's start = degrees)
            nm, t = sys.argv[k + 1].rsplit("=", 1)
            fixed[nm] = float(mod_signed(float(t), 90.0))
    spacing = float(arg("--spacing", 50.0))
    out = arg("--out") or os.path.join(HERE, "..", "..", "out", "frames",
                                        os.path.basename(os.path.normpath(map_dir)),
                                        f"budget_{budget:g}" + ("_free_edge" if free_edge else "") +
                                        "".join(f"_{nm.split()[0]}{t:g}" for nm, t in fixed.items()))
    os.makedirs(out, exist_ok=True)

    box_ll = [float(v) for v in arg("--box").split(",")] if arg("--box") else None
    info, proj, buildings, roads, major, size = load(map_dir, box_ll)
    b_ang = building_angles(buildings)
    mids, s_ang, s_len = segments(roads)
    print(f"{len(buildings)} buildings, {len(roads)} roads, {size[0]:.0f} x {size[1]:.0f} m")

    sets = settlements(buildings, b_ang, mids, s_ang, s_len, proj, size, budget, free_edge, fixed)
    for s in sets:
        print(f"  {s['name'][:34]:34s} {s['buildings']:5d} bld  turn {s['turn']:6.1f} (best {s['best_turn']:6.1f})"
              f"  score {s['score']:.3f} (best {s['best_score']:.3f}, land {s.get('at_land', s['at_north_up']):.3f})"
              f"  {'framed' if s['framed'] else 'rides the land'}")
    framed = [s for s in sets if s["framed"]]

    # the margin: as far as the download reaches past the map (renderer.cover_bbox's circle)
    mesh = Mesh(size, spacing, math.hypot(*size) / 2 - min(size) / 2 + 200)
    pinned = np.array([], int) if free_edge else np.flatnonzero(mesh.outside)
    bodies = [(np.flatnonzero(shapely.contains_xy(s["region"], mesh.p[:, 0], mesh.p[:, 1])), s["turn"],
               np.array(s["centre"])) for s in framed]
    print(f"mesh {mesh.nx} x {mesh.ny}, {len(pinned)} points pinned, {len(bodies)} turned bodies; solving")
    # --rounds 1: the land turned as the smoothly spread turns say, the bending spread out with
    # them (more rounds gather it at the towns' edges, leaving more land unbent)
    q = mesh.solve(pinned, bodies, int(arg("--rounds", 0)) or None)
    print(f"solved in {mesh.rounds} rounds (last round moved a point at most {mesh.last_move:.3f} m)")
    warp = lambda pts: mesh.apply(q, pts)  # noqa: E731

    # ---- measures
    J = jacobians(mesh, q)
    folded = np.linalg.det(J) <= 0                   # a triangle turned over: the land would overlap itself
    turn, shear, scl, stretch = triangle_measures(J)
    tc = mesh.p[mesh.tri].mean(1)
    country = (tc[:, 0] > 0) & (tc[:, 0] < size[0]) & (tc[:, 1] > 0) & (tc[:, 1] < size[1])
    for s in sets:                                   # every settlement's ground, framed or not
        country &= ~shapely.contains_xy(s["region"], tc[:, 0], tc[:, 1])
    pct = lambda a, ps: [round(float(np.percentile(a, p)), 2) for p in ps]  # noqa: E731

    rng = np.random.default_rng(1)
    bows = []
    while len(bows) < 2000:                          # straight 2 km lines, wholly in the map
        a = rng.uniform([0, 0], size)
        t = rng.uniform(0, math.pi)
        b = a + 2000 * np.array([math.cos(t), math.sin(t)])
        if not (0 <= b[0] <= size[0] and 0 <= b[1] <= size[1]):
            continue
        w = warp(np.linspace(a, b, 81))
        d = w[-1] - w[0]
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        bows.append(float(np.abs((w - w[0]) @ n).max()))

    def whole(turn_of):
        """Buildings square and roads on 8 directions over the whole map, each turned by
        turn_of(points) (degrees, at the building's middle or the segment's)."""
        bc = np.array([[p.centroid.x, p.centroid.y] for p in buildings])
        sq = np.abs(mod_signed(b_ang + turn_of(bc), 90.0)) <= TOL
        on = np.abs(mod_signed(s_ang + turn_of(mids), 45.0)) <= TOL
        return round(float(sq.mean()), 3), round(float((s_len * on).sum() / s_len.sum()), 3)

    def local_turn(pts):
        e = 1.0
        a = warp(pts)
        b = warp(pts + [e, 0])
        return np.degrees(np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0]))

    old = mod_signed(OLD_TURN, 90.0)
    report = {
        "map": os.path.basename(os.path.normpath(map_dir)), "size_m": [round(size[0]), round(size[1])],
        "spacing_m": spacing, "tol_deg": TOL, "min_buildings": MIN_BUILDINGS, "budget_deg_per_km": budget, "free_edge": free_edge, "turns set": fixed,
        "framed": {s["name"]: s["turn"] for s in framed},
        "country (outside every settlement)": {
            "turn deg (1st, 10th, 50th, 90th, 99th)": pct(turn[country], (1, 10, 50, 90, 99)),
            "right-angle change deg (median, 90th, 99th, max)": pct(shear[country], (50, 90, 99, 100)),
            "scale % (1st, 10th, 90th, 99th)": pct(scl[country], (1, 10, 90, 99)),
            "stretch % (median, 90th, max)": pct(stretch[country], (50, 90, 100)),
        },
        "2 km straight line, bow m (median, 90th, 99th, max)": pct(bows, (50, 90, 99, 100)),
        "folded triangles": int(folded.sum()),
        "main roads out of the settlements {ref: (km, bow m)}": road_bows(major, warp, [s["region"] for s in sets]),
        "whole map (buildings square, roads on 8 directions)": {
            "north-up": whole(lambda p: np.zeros(len(p))),
            f"one turn {OLD_TURN} (= {old:.1f})": whole(lambda p: np.full(len(p), old)),
            **{f"one turn {t:.2f} ({nm})": whole(lambda p, t=t: np.full(len(p), t)) for nm, t in fixed.items()},
            "warped": whole(local_turn),
        },
        "settlements": [{k: v for k, v in s.items() if k != "region"} for s in sets],
    }
    json.dump(report, open(os.path.join(out, "report.json"), "w", encoding="utf-8"), indent=1)
    json.dump(report["settlements"], open(os.path.join(out, "frames.json"), "w", encoding="utf-8"), indent=1)
    np.savez_compressed(os.path.join(out, "warp.npz"), rest=mesh.p, warped=q, spacing=spacing,
                        shape=(mesh.ny, mesh.nx))
    # the projector's form (Knoxmap generator/rendering/warp.py): new_map.py --warp <this>; never a
    # folded one (roads and land drawn over themselves)
    if folded.any():
        c = tc[folded]
        print(f"FOLDED: {int(folded.sum())} triangles, around {np.round(c.mean(0)).tolist()} m "
              f"(x {c[:, 0].min():.0f}-{c[:, 0].max():.0f}, y {c[:, 1].min():.0f}-{c[:, 1].max():.0f}); no warp.json")
        if os.path.exists(os.path.join(out, "warp.json")):
            os.remove(os.path.join(out, "warp.json"))      # not an older run's left behind
    else:
        json.dump({"epsg": proj._transformer.target_crs.to_epsg(),
                   "origin": [proj.min_x_m + mesh.o, proj.min_y_m + mesh.o],
                   "spacing": spacing, "nx": mesh.nx, "ny": mesh.ny, "warped": np.round(q, 3).tolist()},
                  open(os.path.join(out, "warp.json"), "w", encoding="utf-8"))
    print(json.dumps({k: v for k, v in report.items() if k != "settlements"}, indent=1))

    # ---- pictures
    regions = [s["region"] for s in framed]
    a = draw(size, buildings, roads, regions, scale=0.25)
    b = draw(size, buildings, roads, regions, warp=warp, scale=0.25,
             box=(*q[~mesh.outside].min(0), *q[~mesh.outside].max(0)))   # a free edge goes past the box
    both = Image.new("RGB", (a.width + b.width + 20, max(a.height, b.height)), (255, 255, 255))
    both.paste(a, (0, 0)); both.paste(b, (a.width + 20, 0))
    both.save(os.path.join(out, "warp_map.png"))
    # the field: turn (blue anticlockwise, red clockwise, 25 degrees full) | right-angle change (10 full)
    sc = 0.25
    fld = Image.new("RGB", (int(size[0] * sc) * 2 + 20, int(size[1] * sc)), (255, 255, 255))
    # the turn against the countryside's usual one (a region turned 50 degrees saturated the scale)
    for k, (val, full, signed) in enumerate(((turn - np.median(turn[country]), 25.0, True), (shear, 10.0, False))):
        im = Image.new("RGB", (int(size[0] * sc), int(size[1] * sc)), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        for t, v in zip(mesh.tri, val):
            x = min(abs(v) / full, 1.0)
            col = ((255, int(255 * (1 - x)), int(255 * (1 - x))) if (v < 0 or not signed)
                   else (int(255 * (1 - x)), int(255 * (1 - x)), 255))
            dr.polygon([(px_ * sc, (size[1] - py_) * sc) for px_, py_ in mesh.p[t]], fill=col)
        for reg in regions:
            for g in getattr(reg, "geoms", [reg]):
                dr.line([(x * sc, (size[1] - y) * sc) for x, y in g.exterior.coords], fill=(0, 0, 0), width=1)
        fld.paste(im, (k * (im.width + 20), 0))
    fld.save(os.path.join(out, "warp_field.png"))
    for s in framed[:4]:
        x0, y0, x1, y1 = s["region"].buffer(600).bounds
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size[0]), min(y1, size[1])
        a = draw(size, buildings, roads, regions, scale=0.5, box=(x0, y0, x1, y1), grid=100)
        # the warped close-up shows where the same ground lands
        wb = warp(np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]))
        bx = (wb[:, 0].min(), wb[:, 1].min(), wb[:, 0].max(), wb[:, 1].max())
        b = draw(size, buildings, roads, regions, warp=warp, scale=0.5, box=bx, grid=100)
        both = Image.new("RGB", (a.width + b.width + 20, max(a.height, b.height)), (255, 255, 255))
        both.paste(a, (0, 0)); both.paste(b, (a.width + 20, 0))
        both.save(os.path.join(out, f"warp_{s['name'].split(' + ')[0].replace(' ', '_')}.png"))
    print("wrote", os.path.normpath(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
