"""Prototype (harness only, LOG 2026-10-27 #R1): a built-up street at 45 or 2:1 drawn as
grid runs that step across at the party walls of the buildings along it, so each house
front faces one straight run and the terrace staggers with the road.

    paths = stagger.paths(sq, paths)        (lanes.py --stagger: scored beside the plain routing)

Each routed path's stretches off the grid (raster.vertices' runs at 45 or 2:1) where
the frontage is dense (density >= snap.JOG_DENSITY at its middle) and at least
MIN_STRETCH tiles long are drawn again between the same two corners (redraw): grid
runs along the stretch's main axis, stepping across (45 steps, a tile each) only where a
party wall of a building beside the real street falls (within WALL_SLACK of it, brought
onto the routed stretch at the same share of the way along), in a gap between the
buildings, or within END_FREE of the stretch's ends - each step going across to where
the stretch's line runs in the middle of the next house - unless the road has fallen
LAG_MAX tiles behind its line, or must step from here on to reach the far corner. Party walls: the ends of the real outlines within SIDE_REACH of the street's
real line, on either side, where one building's end is within WALL_GAP of the next's
start. The junctions, the other stretches and every link's ends stay as routed.
"""
from __future__ import annotations

import math

import numpy as np
import shapely

from roadgraph import snap

MIN_STRETCH = 8        # tiles: a shorter stretch off the grid is left
SIDE_REACH = 14.0      # tiles from the real centre line a building is "along the street"
WALL_GAP = 1.0         # tiles between two outlines: one party wall
WALL_SLACK = 0.75      # tiles either side of a wall a step may start
END_FREE = 2           # tiles at each end of a stretch where it may step anywhere
LAG_MAX = 2.0          # tiles behind its line the road may fall before it steps anyway


def walls_along(line: shapely.LineString, buildings: list) -> tuple[list, list]:
    """(party walls, gaps) along a real line: distances along it of the walls between
    buildings that touch end to end, and the stretches with no building either side."""
    spans = {1: [], -1: []}
    buf = line.buffer(SIDE_REACH)
    for p in buildings:
        if not p.intersects(buf):
            continue
        ts = [line.project(shapely.Point(c)) for c in p.exterior.coords]
        mid = line.interpolate(line.project(p.centroid))
        a = line.interpolate(max(0.0, line.project(p.centroid) - 1.0))
        b = line.interpolate(min(line.length, line.project(p.centroid) + 1.0))
        side = 1 if (b.x - a.x) * (p.centroid.y - mid.y) - (b.y - a.y) * (p.centroid.x - mid.x) > 0 else -1
        spans[side].append((min(ts), max(ts)))
    walls, covered = [], []
    for side in spans.values():
        side.sort()
        covered += side
        for (a0, a1), (b0, b1) in zip(side, side[1:]):
            if b0 - a1 <= WALL_GAP and a1 > a0 and b1 > b0:
                walls.append((a1 + b0) / 2)
    covered.sort()
    gaps, end = [], 0.0
    for a0, a1 in covered:
        if a0 > end + 2 * WALL_GAP:
            gaps.append((end, a0))
        end = max(end, a1)
    if end < line.length:
        gaps.append((end, line.length))
    return sorted(walls), gaps


def stretches(path) -> list:
    """(i0, i1): the path's runs of corners off the grid (indices into path)."""
    out = []
    i0 = None
    for k, (a, b) in enumerate(zip(path, path[1:])):
        off = a[0] != b[0] and a[1] != b[1]
        if off and i0 is None:
            i0 = k
        if not off and i0 is not None:
            out.append((i0, k))
            i0 = None
    if i0 is not None:
        out.append((i0, len(path) - 1))
    return out


def redraw(a, b, free) -> list:
    """Corners from a to b: grid runs along the main axis; at a place free(u) allows (u:
    tiles along from a) the road steps across - 45 steps, one a tile - to where the
    stretch's line runs in the middle of the run to the next such place, so that run
    (a house front) lies on it. It steps anyway where it has fallen LAG_MAX behind the
    line, or must to reach b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    along_x = abs(dx) >= abs(dy)
    U, V = (abs(dx), dy) if along_x else (abs(dy), dx)
    su = 1 if (dx if along_x else dy) >= 0 else -1
    ok = [bool(free(u)) for u in range(U + 1)]

    def first(u, want):
        while u < U and ok[u] != want:
            u += 1
        return u
    u = v = 0
    goal = None                                       # across: where a step at a free place goes
    pts = [tuple(a)]
    while u < U:
        if goal is None and ok[u]:
            far = first(u, False)                     # the free stretch's end, then the run after it
            goal = int(round(V * (far + first(far, True)) / 2 / U))
            goal = max(min(goal, max(0, V)), min(0, V))
        want = V * (u + 1) / U                        # the stretch's own line across
        d = 0
        if abs(V - v) >= U - u:
            d = (V > v) - (V < v)                     # only steps across left to reach b
        elif goal is not None and v != goal:
            d = (goal > v) - (goal < v)
        elif abs(want - v) > LAG_MAX:
            d = (want > v) - (want < v)
        v += d
        u += 1
        if goal is not None and (v == goal or not ok[u - 1] and d == 0):
            goal = None
        x, y = (a[0] + su * u, a[1] + v) if along_x else (a[0] + v, a[1] + su * u)
        pts.append((x, y))
    return pts


def paths(sq, routed: dict) -> dict:
    """The routing with its dense stretches off the grid drawn as staggered grid runs."""
    dens = sq.fields["density"]
    H, W = dens.shape
    out = {}
    tally = {"stretches": 0, "steps at walls or gaps": 0, "steps forced": 0}
    for i, path in routed.items():
        path = [tuple(p) for p in path]
        real = shapely.LineString(sq.links[i].pts)
        walls, gaps = (None, None)
        new = list(path)
        for i0, i1 in reversed(stretches(path)):
            a, b = path[i0], path[i1]
            span = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            if span < MIN_STRETCH or dens[min(H - 1, int(my)), min(W - 1, int(mx))] < snap.JOG_DENSITY:
                continue
            if walls is None:
                walls, gaps = walls_along(real, sq.buildings)
            # the stretch's ends at their share of the way along the path, on the real line
            plen = shapely.LineString(path).length
            cum = np.concatenate([[0.0], np.cumsum([math.dist(p, q) for p, q in zip(path, path[1:])])])
            t0, t1 = cum[i0] / plen * real.length, cum[i1] / plen * real.length

            def free(u, t0=t0, t1=t1, span=span):
                if u < END_FREE or u > span - END_FREE:
                    return True
                t = t0 + (t1 - t0) * u / span
                return any(abs(t - w) <= WALL_SLACK for w in walls) or any(g0 <= t <= g1 for g0, g1 in gaps)
            red = redraw(a, b, free)
            diag = [p[0] != q[0] and p[1] != q[1] for p, q in zip(red, red[1:])]
            starts = [k for k, dg in enumerate(diag) if dg and (k == 0 or not diag[k - 1])]   # each step across
            at = sum(1 for k in starts if free(k))
            tally["stretches"] += 1
            tally["steps at walls or gaps"] += at
            tally["steps forced"] += len(starts) - at
            new[i0:i1 + 1] = red
        out[i] = new
    paths.tally = tally
    return out
