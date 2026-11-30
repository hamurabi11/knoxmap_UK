"""The road graph snapped to sixteen directions on the tile-corner lattice
(new_road_approach.md, "Snap the network to eight directions", widened to
vanilla B42's: along the grid, 2:1, 45 degrees and 1:2 - Muldraugh's curves
are runs on these, turning a notch at a time, LOG 2026-10-10).

1. Junctions to the nearest tile corner; two junctions joined by a link
   shorter than the half-widths of their side roads plus JUNCTION_GAP are
   one (the side roads could not be drawn apart).
2. Every arm of a junction a heading of the sixteen, at least 90 degrees from
   its neighbours (45 where a junction has more arms than that allows), the
   least total deviation from the arms' true bearings (brute force).
2b. A main road (minor or above) routed whole: its links chained through
   the junctions where it goes straight on (a stroke), routed in one go
   against its line with small wiggles smoothed away (SMOOTH_TILES), turns
   dearer (BETA_MAIN) and room to stray in town (STROKE_BAND); its side
   roads' junctions slide onto it (STROKE_MOVE at most). Elsewhere a through
   road's two arms at a junction are kept opposite (THROUGH_WEIGHT).
2c. Streets straight in OSM squared: each a few degrees off one of the
   eight directions gets it, and the junctions all move together, as little
   as they can (least squares; the main roads' and pins' held; STRAIGHT_MOVE
   at most, STRAIGHT_MOVE_END for a dead end), until every such street runs
   exactly on its direction - then it is one straight run, not a jog.
3. A link leaving and arriving on one heading whose corners are a little
   apart sideways (less than its minimum run) has its lesser junction moved
   onto the line, by ALIGN_MAX at most: otherwise it needs a jog.
4. Each link routed between its two corners by A*: state (corner, heading,
   run since the last turn, in tiles); a move is a step along the heading,
   or, once the run reaches the minimum (min_run, twice it out of town,
   half for the first and last runs), one of vanilla's turns taken whole
   (SHARP corners of one, two or four notches; CURVES: a right angle as
   three pieces 2:1-45-1:2 at the road width's radius, or a corner cut by
   one 45 piece; a 45 as one 2:1 piece - twice the size out of town). Step cost length x (1 + ALPHA
   d^2), d the corner's distance in tiles from the real centreline (its ends
   moved to the snapped corners), plus BETA a turn and REVERSE more for an
   S-bend (a turn back within twice the minimum run). Out of town (the town
   mask, corner by corner) a road may stray far further for far less
   (BAND_OPEN, ALPHA_OPEN): a gentle angle there is a long straight, not a
   staircase. Hard limits: within the band, leaving and arriving on the
   arms' headings, and not through a road already routed. A dead end has no
   heading and may stop within DEAD_END_REACH of its real end; a pin (a road
   leaving the map) is fixed in place and heading. Routed by
   class, highest first; a link with no path tries a wider band, then a
   shorter minimum run, and is logged. In open country (out of town, no
   building near; mode "cost") a link or main road is drawn as a few long
   runs instead of searched (OPEN_FAST, PLAN V2).

Headings 0-15 step (1,0), (2,1), (1,1), (1,2), (0,1), ... anticlockwise on
screen being clockwise in tiles (x right, y down); 8 notches is the opposite
way. A 2:1 step goes two tiles along and one across.
"""
from __future__ import annotations

import heapq
import itertools
import math
import os
import time

import numpy as np
import shapely

from .network import RANK

STEP = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1),
        (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)]
N = len(STEP)
ANGLE = [math.degrees(math.atan2(dy, dx)) % 360 for dx, dy in STEP]
SPAN = [max(abs(dx), abs(dy)) for dx, dy in STEP]        # tiles a step goes along the grid
LENGTH = [math.hypot(dx, dy) for dx, dy in STEP]
SLOPE = ["grid" if dx == 0 or dy == 0 else "45" if abs(dx) == abs(dy) else "2:1" for dx, dy in STEP]
# The road's turns, as vanilla's streets.xml draws them (style.py, LOG
# 2026-10-10): sharp corners of one notch, two (45 degrees) or four (a
# right angle); a right angle curved as three pieces - 2:1, 45, 1:2, near
# equal, each RIGHT_PIECE of the radius - or cut by one 45 piece on a tight
# corner; a 45 curved as one 2:1 piece. Costs are shares of a turn's (beta).
SHARP = {1: 0.5, 2: 0.7, 4: 1.0}
CURVE_COST = {"right": 0.9, "cut": 1.1, "half": 0.8}
RIGHT_PIECE = math.pi / 6    # each of a curved right angle's three pieces: radius x this
CUT_RADIUS = 5.0             # a corner cut by one 45 piece: radius (its piece is radius x pi/2 long)


def curve_radius(width: int) -> float:
    """A curved right angle's radius on a road this wide (vanilla's medians:
    about 12 up to 6 wide, 20 from 8)."""
    return 12.0 if width <= 6 else 20.0 if width >= 8 else 16.0


def _piece_steps(h: int, length: float) -> int:
    """Steps on heading h making a piece about `length` tiles long."""
    return max(1, int(round(length / LENGTH[h])))


def curves(hd: int, width: int, scale: float = 1.0) -> list:
    """The curved turns leaving heading hd (a grid or 45 heading): [(kind,
    turn in notches, [(heading, steps), ...])] - the pieces, then the road
    goes on at hd + turn."""
    out = []
    if hd % 2:
        return out                                   # from a 2:1 run, only sharp turns
    r = curve_radius(width) * scale
    for sign in (1, -1):
        out.append(("right", 4 * sign, [((hd + k * sign) % N, _piece_steps((hd + k * sign) % N, r * RIGHT_PIECE))
                                         for k in (1, 2, 3)]))
        cut = (hd + 2 * sign) % N
        out.append(("cut", 4 * sign, [(cut, _piece_steps(cut, CUT_RADIUS * scale * math.pi / 2))]))
        half = (hd + sign) % N
        out.append(("half", 2 * sign, [(half, _piece_steps(half, r * math.pi / 4))]))
    return out
# Cost a tile on each slope, beside along the grid: vanilla runs 65-72% of its
# kerb along the grid, 10-12% at 2:1 and 4% at 45 (style.py, LOG 2026-10-10),
# 2:1 mostly round curves - so a long 2:1 road pays its way. 45 is let be
# (the user: fine for the UK).
SLOPE_COST = {"grid": 1.0, "2:1": 1.15, "45": 1.0}
TURN_SHARE = min(min(c / k for k, c in SHARP.items()), CURVE_COST["right"] / 4, CURVE_COST["half"] / 2)
                             # the least a notch of turn can cost (for the search's estimate)
ALPHA, BETA = 0.05, 10.0
REVERSE = 10.0               # more for a turn back the other way soon after one (an S-bend)
BAND, BAND_OPEN = 6, 40      # tiles a road may stray from its line, in town and out of it
ALPHA_OPEN = 0.005           # out of town straying costs little: nobody sees it
FREE_OPEN = 20.0             # ...and nothing within this many tiles of the line: a gentle
                             # angle is then a few long straights, not a staircase
FREE_MAIN = 0.0              # tiles a main road may stray in town for nothing (4 made more bends)
TIE = 0.001                  # within the free distance, a whisper of cost toward the line: the
                             # fewest bends first, then the closest of the routes with that many
MIN_RUN_TILES = 4
JUNCTION_GAP = 2             # tiles of verge at least between two side roads
ARM_LOOK = 8.0               # tiles along a link its arm's bearing is read over
THROUGH_LOOK = 25.0          # ...and a through road's, over a longer stretch (past its wiggles)
THROUGH_DEFLECT = 30.0       # degrees: two arms this near straight on are one road
THROUGH_WEIGHT = 6.0         # cost of a through road turning by 45 degrees at a junction
# Main roads are routed against their line with wiggles under this many tiles
# smoothed away, and pay more for a turn: a long straight, not every wobble.
SMOOTH_TILES = {"motorway": 6.0, "a_road": 6.0, "b_road": 5.0, "minor": 5.0, "local": 2.0}
BETA_MAIN = 20.0
MAIN = ("motorway", "a_road", "b_road", "minor")
STROKE_BAND, STROKE_ALPHA = 15, 0.01   # a main road routed whole may stray this far in town, for this
STROKE_MOVE = 20             # tiles a junction may slide to sit on its main road
STRAIGHT_TOL = 2.0           # tiles (or 2% of its length if more): a street no further than this
                             # from its chord is straight
STRAIGHT_MIN = 15.0          # ...and at least this long
STRAIGHT_MAX_DEG = 15.0      # ...and this near one of the sixteen directions, to be squared to it
STRAIGHT_MOVE = 15.0         # tiles a junction may move to square its streets
STRAIGHT_MOVE_END = 30.0     # ...a dead end (nothing else hangs on it)
CLEAR_PAD = 4                # tiles beyond a routed road's edge another road pays to come within
CLEAR_COST = 3.0             # ...a tile (a cost, not a wall: a tight spot can still be routed)
TEMPLATE_MIN_END = 40.0      # tiles: a dead end shorter than this is routed, not fitted to a vanilla shape
                             # (it would hook to land exactly on its end; routed it may stop short)
MAX_STATES = 1_500_000        # a search this big gives up (and the link tries again looser)
EXACT_STATES = 1_500_000      # ...but first: an exact search this big, then one leaning on its
GREEDY = 2.0                 # estimate this much harder (cost at most this times the best;
                             # a long road out of town with room to stray is too big to search exactly)
RETRY_STATES = 200_000       # the looser tries after the first (wider band, shorter runs, headings
                             # let go) give up at this: a failing search runs to its limit, and at
                             # 1.5 million a try Alton's 9 unroutable links took 40+ minutes
                             # (2026-10-14); a road needing more than this in a widened band would
                             # not look right anyway
SLOW_LINK_S = 5.0            # a link taking longer than this to route is logged, with its states
_PIECE_TILES = 400.0         # last try for a long link every search gave up on: pieces this long at most
                             # (underscored: no one search reads it, so the route cache keys leave it out)
ALIGN_MAX = 6                # tiles a junction may move to line up a straight road
DEAD_END_REACH = 3           # tiles from its real end a dead end may stop
END_SHORT = 2.0              # cost a tile a dead end stops short
BACK_LIMIT = 101.25          # degrees a step may turn from the way the real line runs
DONE = -1                    # heading of the search's finished state


# Roads where there are buildings on the grid (user, 2026-10-20: the buildings are laid
# on the grid, so a street of them at 2:1 or 45, or curving, ran across their fronts):
# a mask of the squares near buildings (run.grid_mask), None for the old routing. On
# it a step goes along the grid only and a turn is a right angle (no 2:1, 45 or curve
# pieces, no one- or two-notch sharp turns: their steps are off the grid); a junction
# there has its arms on the grid; a straight street there is squared to the grid. Off
# it - between the built-up stretches - the roads join as before, with vanilla's bends.
GRID: np.ndarray | None = None
GRID_HEADINGS = (0, 4, 8, 12)
# On the mask a street off the grid's directions is a stair of grid runs: long runs, so
# it reads as a street turning a corner now and then, not a sawtooth (first test,
# 2026-10-20: 4-tile steps) - the run between turns at least GRID_RUN x the minimum, the
# band GRID_BAND x as wide, straying from the real line GRID_ALPHA x as dear.
GRID_RUN = 4
GRID_BAND = 2.0
GRID_ALPHA = 0.25

# Roads by frontage density (mode "cost", modes.py; LOG 2026-10-25 #2): COST, a 0-1 field
# of building outline near each square (None: off). A step costs, on top, its length x
# COST_SCALE x the density there x DIR_PENALTY of its slope - nothing along the grid, a
# little at 45, much at 2:1 - so a built-up street keeps to the grid with no hard edge
# where the grid mask's 12 tiles ended.
COST: np.ndarray | None = None
DIR_PENALTY = {"grid": 0.0, "45": 0.5, "2:1": 1.5}
COST_SCALE = 1.0
ARM_COST = 1.0               # a junction's arm off the grid where it is dense: density x
                             # DIR_PENALTY x this, beside its deviation (squared, in 45s)
# ...and where the density is JOG_DENSITY or more (JOG: {"dist": each square's distance to
# a building, "plots": its INSPIRE title or None}; None: off) a road turns only at a
# junction (within JOG_END tiles, or its width, of its ends), a gap in the frontage (no
# building within JOG_GAP tiles of the road's edge, both sides) or a plot boundary (the
# squares JOG_SIDE tiles out from the road's edge a tile and a half before and after the
# turn in two titles, either side), and runs JOG_RUN x the minimum between turns there.
JOG: dict | None = None
JOG_DENSITY = 0.5
JOG_GAP = 4.0
JOG_SIDE = 3.0
JOG_END = 6
JOG_RUN = 2
JOG_LET_GO_BAND = 1.5        # a link routed with the jog rule let go (its last try): its band x this
# Occupancy (mode "cost"; LOG 2026-10-25 #3): OCC, the buildings' footprints (None: off). A
# step costs, on top, OCC_WEIGHT x the building squares under the carriageway there (a disc
# the road's width across, per tile of road): a road drawn over buildings pays for each.
OCC: np.ndarray | None = None
OCC_WEIGHT = 0.0
_OCC_FIELDS: dict = {}       # (id(src), width) -> (src, its field) (worked out once a width)


# Hard obstacles for some links (lanes.py, LOG 2026-10-25 #7): {link index: obstacle squares}.
# Such a link may not have an obstacle square within half its width of its centre line,
# except within its ends' reach (where it meets its street); no vanilla shape is fitted to it.
HARD: dict = {}

# Searches done before (handover.py's <map>_route_cache.pkl; None: off): {key: path or None}.
# A key is everything one A* search reads (_search_key) - its arguments, this module's
# constants, and the squares of every field, of the roads routed before it (taken, near)
# and of the obstacles inside its search box - so a hit is the search's own answer: the
# same map routes from the cache, and a change re-searches only where it reaches.
ROUTE_CACHE: dict | None = None
ROUTE_CACHE_STATS = {"hit": 0, "miss": 0}
_TAKEN_INDEX: dict = {"of": None, "n": 0, "cells": {}}     # taken's corners by 32-tile cell
_TAKEN_CELL = 5                                             # (a shift: 32 tiles)


def occ_field(width: int, src: np.ndarray | None = None) -> np.ndarray:
    """Building squares (OCC, or `src`) within width/2 of each corner, per tile of road
    (over the width)."""
    src = OCC if src is None else src
    key = (id(src), int(width))
    # the array kept with its field: an id is reused once its array is gone, and a new
    # array with an old one's id was handed the old field (a test's, 2026-10-25)
    if key not in _OCC_FIELDS or _OCC_FIELDS[key][0] is not src:
        from scipy.signal import fftconvolve
        r = max(0.5, width / 2)
        k = int(math.ceil(r))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        disc = (xx ** 2 + yy ** 2 <= r * r).astype(float)
        if len(_OCC_FIELDS) > 32:
            _OCC_FIELDS.clear()
        # whole counts (rounded off the FFT's noise, which a change anywhere moves everywhere
        # and so changed every route cache key: PLAN V)
        _OCC_FIELDS[key] = (src, np.abs(np.rint(fftconvolve(src.astype(float), disc, mode="same"))) / max(1.0, width))
    return _OCC_FIELDS[key][1]


def _at(field: np.ndarray, x, y):
    H, W = field.shape
    return field[min(max(int(y), 0), H - 1), min(max(int(x), 0), W - 1)]


def _density(x, y) -> float:
    """The frontage density at a corner (0 with no COST field)."""
    return 0.0 if COST is None else float(_at(COST, x, y))


def _prefers_grid(pts) -> bool:
    """A line to square to the grid's directions: on the grid mask, or dense."""
    if _share_gridded(pts) >= 0.5:
        return True
    return COST is not None and bool(pts) and \
        sum(_density(x, y) for x, y in pts) / len(pts) >= JOG_DENSITY


def turn_ok(x, y, hd: int, width: float, s, g, stops=()) -> bool:
    """May a road `width` wide turn at corner (x, y), heading hd before the turn,
    on its way from s to g (and past the junctions `stops`: a main road routed whole)?
    (JOG: always where it is not dense.)"""
    if JOG is None or COST is None or _density(x, y) < JOG_DENSITY:
        return True
    if min(math.dist((x, y), q) for q in (s, g, *stops)) <= max(JOG_END, width):
        return True                                  # at a junction (or a dead end)
    if float(_at(JOG["dist"], x, y)) > width / 2 + JOG_GAP:
        return True                                  # a gap in the frontage
    lab = JOG.get("plots")
    if lab is not None:
        dx, dy = STEP[hd]
        n = math.hypot(dx, dy)
        tx, ty = dx / n, dy / n
        off = width / 2 + JOG_SIDE
        for sgn in (1, -1):
            px, py = x - ty * sgn * off, y + tx * sgn * off
            a, b = int(_at(lab, px - 1.5 * tx, py - 1.5 * ty)), int(_at(lab, px + 1.5 * tx, py + 1.5 * ty))
            if a and b and a != b:
                return True                          # a plot boundary meets the road here
    return False


JOG_LET_GO: list = []        # links the last snap() routed only with the jog rule let go
# Progress of a long routing (handover.py sets its log here; None: quiet): a line every
# PROGRESS_EVERY links or PROGRESS_S seconds, with the links done, the total and the time.
PROGRESS = None
PROGRESS_EVERY = 50
PROGRESS_S = 60.0


class _Progress:
    def __init__(self, what: str, total: int):
        self.what, self.total, self.done = what, total, 0
        self.t0 = self.last = time.perf_counter()

    def step(self) -> None:
        self.done += 1
        now = time.perf_counter()
        if PROGRESS is not None and (self.done % PROGRESS_EVERY == 0 or now - self.last >= PROGRESS_S
                                     or self.done == self.total):
            self.last = now
            PROGRESS(f"  routing {self.what}: {self.done} of {self.total}, {now - self.t0:.0f} s, "
                     f"{STATES['searched']:,} states searched so far")


def _route_no_jog(*args, **kw):
    """_route with the jog rule off for this one search."""
    global JOG
    jog, JOG = JOG, None
    try:
        return _route(*args, **kw)
    finally:
        JOG = jog


def jog_breaks(path, width: float) -> bool:
    """A fitted vanilla shape the cost mode refuses: a step off the grid where it is
    dense (stricter than the search, which only charges for one there), or a turn
    where turn_ok says no."""
    if COST is None or len(path) < 3:
        return False
    hs = [_step_heading(a, b) for a, b in zip(path, path[1:])]
    for k, (a, b) in enumerate(zip(path, path[1:])):
        if SLOPE[hs[k]] != "grid" and max(_density(*a), _density(*b)) >= JOG_DENSITY:
            return True
        if k and hs[k] != hs[k - 1] and not turn_ok(a[0], a[1], hs[k - 1], width, path[0], path[-1]):
            return True
    return False


def _gridded(x, y) -> bool:
    """On the grid mask (always False with no mask)."""
    if GRID is None:
        return False
    H, W = GRID.shape
    return bool(GRID[min(max(int(y), 0), H - 1), min(max(int(x), 0), W - 1)])


def _share_gridded(pts) -> float:
    if GRID is None or not pts:
        return 0.0
    return sum(_gridded(x, y) for x, y in pts) / len(pts)


def _nearest_grid(bearing: float, k: int = 2) -> list:
    return sorted(GRID_HEADINGS, key=lambda h: _adiff(ANGLE[h], bearing))[:k]


def _off_grid(path) -> bool:
    """A path with a step off the grid where the grid mask is."""
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        if ax != bx and ay != by and (_gridded(ax, ay) or _gridded(bx, by)):
            return True
    return False


def min_run(width: int) -> int:
    """Shortest run between two bends: a road's width (so a bend's two bands
    meet cleanly). Out of town _search asks twice this, read where the bend
    would be: a gentle curve there is a few long straights, not a saw."""
    return max(MIN_RUN_TILES, width)


def _bearing(dx: float, dy: float) -> float:
    """Bearing in degrees, 0-360, as ANGLE measures a heading."""
    return math.degrees(math.atan2(dy, dx)) % 360


def _adiff(a: float, b: float) -> float:
    """Degrees between two bearings."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _notches(a: int, b: int) -> int:
    return min((a - b) % N, (b - a) % N)


def _nearest(bearing: float, k: int = 1) -> list:
    """The k headings nearest a bearing."""
    return sorted(range(N), key=lambda h: _adiff(ANGLE[h], bearing))[:k]


def _opposite(h: int) -> int:
    return (h + N // 2) % N


def _step_heading(a, b) -> int:
    """The heading of a step from corner a to corner b."""
    return STEP.index((b[0] - a[0], b[1] - a[1]))


def _point_along(pts, dist):
    line = shapely.LineString(pts)
    p = line.interpolate(min(dist, line.length))
    return p.x, p.y


# Open country (PLAN V2): a road out of town (the town mask along under half of it) with no
# building near it (COST, the frontage density, at most OPEN_DENSITY anywhere along its line;
# mode "cost" only) is not searched: its line is drawn as a few long runs, as the farm tracks
# are (streets/country_ground.fit_runs: the line simplified, each leg two runs on the
# directions either side of it, in as many pairs as keep within the tolerance, none shorter
# than a minimum, a short part left out) - on the sixteen directions here, so a road at 2:1
# is one long 2:1 run, not a staircase of straight and 45-degree runs - with a run on its
# arm's heading at each junction. It is searched after all (leaning on the estimate at once:
# an exact search there runs to its limit) if that leaves the band, runs along a road routed
# before, turns back more than a right angle or runs over a building.
OPEN_FAST = True
OPEN_DENSITY = 0.1
OPEN_TOL = FREE_OPEN         # tiles the drawn line may stray from the real one: what the search let a road
                             # stray for nothing (the farm tracks' 2 bends a road every few tiles)
OPEN_RUN = 11                # tiles: the shortest run between bends (fit_runs' MIN_RUN), or twice the minimum run
OPEN_SHORT = 5               # tiles: a part of a leg shorter than this left out, the next leg making it up
OPEN_CROSS = 2               # corners of a road routed before an open road may pass in a row (a crossing)
OPEN_STATS: dict = {"fast": 0}     # drawn, and why the others were searched after all


def _open_country(pts, town) -> bool:
    """A line to draw by open_path: out of town and no building near it."""
    if not OPEN_FAST or COST is None or (town is not None and _share_in(town, pts) >= 0.5):
        return False
    line = shapely.LineString(pts)
    p = shapely.line_interpolate_point(line, np.arange(0, line.length + 0.5, 1.0))
    H, W = COST.shape
    xs = np.clip(shapely.get_x(p).astype(int), 0, W - 1)
    ys = np.clip(shapely.get_y(p).astype(int), 0, H - 1)
    return float(COST[ys, xs].max()) <= OPEN_DENSITY


def _pair(dx: int, dy: int) -> tuple:
    """A leg (dx, dy) as a steps on heading u and b on its neighbour v, the two of the
    sixteen either side of it: (u, a, v, b), a and b whole (two neighbours' steps make a
    lattice basis)."""
    for u in range(N):
        v = (u + 1) % N
        (ux, uy), (vx, vy) = STEP[u], STEP[v]
        det = ux * vy - uy * vx                  # 1 for every pair of neighbours
        a, b = (dx * vy - dy * vx) // det, (ux * dy - uy * dx) // det
        if a >= 0 and b >= 0:
            return u, a, v, b
    raise ValueError((dx, dy))


def fit16(pts, tol: float, min_run: float) -> list:
    """Lattice corners of a line drawn as a few long runs on the sixteen directions
    (country_ground.fit_runs' method on them: see OPEN_FAST); its ends are pts' ends."""
    if len(pts) > 2:
        pts = list(shapely.LineString(pts).simplify(tol).coords)
    out = [(int(round(pts[0][0])), int(round(pts[0][1])))]
    for m, q in enumerate(pts[1:], 2):
        last = m == len(pts)
        x, y = out[-1]
        dx, dy = int(round(q[0])) - x, int(round(q[1])) - y
        if not dx and not dy:
            continue
        u, a, v, b = _pair(dx, dy)
        if a * LENGTH[u] < OPEN_SHORT and not last:
            a = 0
        if b * LENGTH[v] < OPEN_SHORT and not last:
            b = 0
        n = 1
        if a and b:
            la, lb = a * LENGTH[u], b * LENGTH[v]
            dev = la * lb * math.sin(math.radians(_adiff(ANGLE[u], ANGLE[v]))) / math.hypot(dx, dy)
            n = max(1, min(math.ceil(dev / tol), int(min(la, lb) // min_run)))
        for k in range(n):
            for h, c in ((u, round(a * (k + 1) / n) - round(a * k / n)), (v, round(b * (k + 1) / n) - round(b * k / n))):
                if c:
                    x, y = x + STEP[h][0] * c, y + STEP[h][1] * c
                    out.append((x, y))
    merged = out[:2]
    for p_ in out[2:]:                           # runs on one heading joined
        if _run_heading(merged[-2], merged[-1]) == _run_heading(merged[-1], p_):
            merged[-1] = p_
        else:
            merged.append(p_)
    return merged


def _run_heading(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    g = math.gcd(dx, dy) or 1
    return (dx // g, dy // g)


def _unit_steps(a, b):
    """The corners after a up to b along one heading of STEP, or None if b is not on one
    from a."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    g = math.gcd(dx, dy)
    if g == 0:
        return []
    ux, uy = dx // g, dy // g
    if (ux, uy) not in STEP:
        return None
    return [(a[0] + ux * k, a[1] + uy * k) for k in range(1, g + 1)]


def _no(why: str):
    """open_path gives up (counted by why)."""
    OPEN_STATS[why] = OPEN_STATS.get(why, 0) + 1
    return None


def open_path(pts, s, g, h_start, h_arrive, run_min, taken, me, road_width):
    """Open country's path from corner s to corner g (see OPEN_FAST), or None."""
    run = 2 * run_min                           # out of town: twice the minimum run
    a, b = s, g
    head, tail = [s], [g]
    if h_start is not None:                     # leave on the arm's heading, a minimum run...
        dx, dy = STEP[h_start]
        k = -(-run_min // SPAN[h_start])
        a = (s[0] + dx * k, s[1] + dy * k)
        head = [(s[0] + dx * j, s[1] + dy * j) for j in range(k + 1)]
    if h_arrive is not None:                    # ...and arrive on it
        dx, dy = STEP[h_arrive]
        k = -(-run_min // SPAN[h_arrive])
        b = (g[0] - dx * k, g[1] - dy * k)
        tail = [(g[0] - dx * j, g[1] - dy * j) for j in range(k, -1, -1)]
    line = shapely.LineString([s] + list(pts[1:-1]) + [g])
    la, lb = line.project(shapely.Point(a)), line.project(shapely.Point(b))
    if lb <= la:
        return _no("short")
    mid = [a] + [q for q in pts[1:-1] if la < line.project(shapely.Point(q)) < lb] + [b]
    runs = fit16(mid, OPEN_TOL, max(OPEN_RUN, run))
    if runs[0] != a or runs[-1] != b:
        return _no("fit")
    path = list(head)
    for p, q in zip(runs, runs[1:]):
        st = _unit_steps(p, q)
        if st is None:
            return _no("fit")
        path += st
    path += tail[1:]
    # The checks: steps of STEP, no corner twice, no turn of more than a right angle, in the
    # band, no road routed before run along, no building under the carriageway.
    if len(path) < 2 or len(set(path)) != len(path):
        return _no("loops")
    hs = []
    for p, q in zip(path, path[1:]):
        d = (q[0] - p[0], q[1] - p[1])
        if d not in STEP:
            return _no("fit")
        hs.append(STEP.index(d))
    if any(_notches(u, v) > 4 for u, v in zip(hs, hs[1:])):
        return _no("turns back")
    if float(shapely.distance(shapely.points(np.array(path, float)), line).max()) > BAND_OPEN:
        return _no("band")
    # A road routed before may be crossed (a bridge: the search slips between its corners on
    # a diagonal), not run along: no more than OPEN_CROSS of its corners in a row.
    end_r = run_min + 4
    along = 0
    for p in path[1:-1]:
        o = taken.get(p)
        if o is not None and o != me and \
                min(abs(p[0] - s[0]) + abs(p[1] - s[1]), abs(p[0] - g[0]) + abs(p[1] - g[1])) > end_r:
            along += 1
            if along > OPEN_CROSS:
                return _no("along a road")
        else:
            along = 0
    if OCC is not None:
        w = road_width or run_min
        f = occ_field(w)
        H, W = f.shape
        xs = np.clip([p[0] for p in path], 0, W - 1)
        ys = np.clip([p[1] for p in path], 0, H - 1)
        if float(f[ys, xs].max()) > 0.5 / max(1.0, w):
            return _no("building")
    OPEN_STATS["fast"] += 1
    return path


def snap(nodes: dict, links: list, town: np.ndarray | None = None, log=print, pins=None):
    """Routed paths {link index: [corners]}, the snapped nodes {id: (x, y)},
    the node merge map {id: id} and what failed. Pins (where roads leave the
    map; {node: the way into the map}) are never merged, moved or let
    wander, and leave on a heading into the map (one along the edge would be
    half off it)."""
    pins = pins or {}
    JOG_LET_GO.clear()
    OPEN_STATS.clear()
    OPEN_STATS["fast"] = 0
    # --- 1. junctions to corners, close ones merged -------------------------------------------
    arm_widths: dict = {}                   # node -> [(link index, width)]
    for i, l in enumerate(links):
        for n in (l.u, l.v):
            arm_widths.setdefault(n, []).append((i, l.width))
    parent = {n: n for n in nodes}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def side(n, i):                         # the widest other road at a junction
        return max((w for j, w in arm_widths[n] if j != i), default=0)
    # Shortest first, and a merged junction no wider than the distance that
    # merges two: merged one pair at a time, a High Street's side roads
    # chain into one junction a hundred tiles across.
    group_of = {n: [n] for n in nodes}
    for i, l in sorted(enumerate(links), key=lambda il: shapely.LineString(il[1].pts).length):
        limit = (side(l.u, i) + side(l.v, i)) / 2 + JUNCTION_GAP
        ru, rv = find(l.u), find(l.v)
        if ru == rv or l.u in pins or l.v in pins or len(arm_widths[l.u]) < 3 or len(arm_widths[l.v]) < 3 or \
                shapely.LineString(l.pts).length >= limit:
            continue
        group = group_of[ru] + group_of[rv]
        if max(math.dist(nodes[a], nodes[b]) for a in group for b in group) >= limit:
            continue
        parent[ru] = rv
        group_of[rv] = group
    groups: dict = {}
    for n in nodes:
        groups.setdefault(find(n), []).append(n)
    corner = {}
    for root, members in groups.items():
        x = sum(nodes[m][0] for m in members) / len(members)
        y = sum(nodes[m][1] for m in members) / len(members)
        for m in members:
            corner[m] = (int(round(x)), int(round(y)))
    merged = {n: find(n) for n in nodes}
    live = [i for i, l in enumerate(links) if merged[l.u] != merged[l.v]]

    # --- 2. a heading for every arm -------------------------------------------------------------
    arms: dict = {}                         # root node -> [(link index, end 'u'|'v', true heading)]
    far_bearing: dict = {}                  # (link index, end) -> bearing over THROUGH_LOOK
    for i in live:
        l = links[i]
        for end, nid, pts in (("u", l.u, l.pts), ("v", l.v, l.pts[::-1])):
            cx, cy = corner[nid]
            px, py = _point_along(pts, ARM_LOOK)
            if math.hypot(px - cx, py - cy) < 1e-6:
                px, py = pts[-1]
            arms.setdefault(merged[nid], []).append((i, end, _bearing(px - cx, py - cy)))
            qx, qy = _point_along(pts, THROUGH_LOOK)
            far_bearing[(i, end)] = _bearing(qx - cx, qy - cy) if math.hypot(qx - cx, qy - cy) > 1e-6 \
                else arms[merged[nid]][-1][2]
    # Through roads: two arms of one road going straight on (one name, or one
    # class with no name), nearest straight first. They should leave on
    # opposite headings - a main road does not kink at every side road.
    through: dict = {}                      # root -> [(arm index, arm index)]
    for root, arm in arms.items():
        pairs, used, cands = [], set(), []
        for a, b in itertools.combinations(range(len(arm)), 2):
            la, lb = links[arm[a][0]], links[arm[b][0]]
            na, nb = la.tags.get("name"), lb.tags.get("name")
            if not ((na and na == nb) or (not na and not nb and la.cls == lb.cls)):
                continue
            ta, tb = far_bearing[arm[a][:2]], far_bearing[arm[b][:2]]
            bend = 180 - _adiff(ta, tb)
            if bend <= THROUGH_DEFLECT:
                cands.append((bend, a, b))
        for _bend, a, b in sorted(cands):
            if a not in used and b not in used:
                pairs.append((a, b))
                used |= {a, b}
        through[root] = pairs

    # --- 2b. main roads routed whole ----------------------------------------------------------
    # A main road's links chained through its through junctions (a stroke) and
    # routed in one go, junction to junction only where a junction is already
    # fixed (a pin, a stroke routed before); its other junctions slide onto the
    # route (STROKE_MOVE at most). Routed one link at a time, a road at an
    # angle between two of the eight zigzags from side road to side road.
    heading: dict = {}                      # (link index, end) -> heading leaving that end
    taken: dict = {}                        # corner -> link index whose centreline runs there
    paths: dict = {}
    fixed: set = {merged[n] for n in pins}
    near = np.zeros(town.shape, bool) if town is not None else None   # ground near a routed road
    stroke_report = _strokes(links, live, arms, through, merged, groups, corner, pins, fixed,
                             heading, taken, paths, town, log, near)

    # --- 2c. straight streets squared ----------------------------------------------------------
    # A street straight in OSM but a few degrees off one of the eight
    # directions, held near its real line, would jog. Instead its junctions
    # all move together, as little as they can (least squares, the main
    # roads' and the pins' held), until every such street runs exactly on its
    # direction; it is then routed as one straight run.
    ends = {merged[n] for n, a in arm_widths.items() if len(a) == 1}
    straight, square_report = _square_straights(links, live, merged, groups, corner, fixed, paths, heading, ends)
    through_pairs = kinked = 0
    for root, arm in arms.items():
        k = len(arm)
        pairs = through[root]
        through_pairs += len(pairs)
        sep = 89.0 if k <= 4 else 44.0      # degrees between two arms at least
        if k > 7:                           # too many to try: nearest each
            for i, end, t in arm:
                heading.setdefault((i, end), _nearest(t)[0])
            continue
        best, best_cost = None, math.inf
        # Each arm's three nearest headings (or the one it has), every mix tried.
        on_grid = _gridded(*corner[groups[root][0]])
        choices = [[heading[(i, e)]] if (i, e) in heading else (_nearest_grid(t) if on_grid else _nearest(t, 3))
                   for i, e, t in arm]
        dens = _density(*corner[groups[root][0]])
        for combo in itertools.product(*choices):
            ok = all(_adiff(ANGLE[a], ANGLE[b]) >= sep for a, b in itertools.combinations(combo, 2)) and \
                all(_inward(h, pins.get(links[i].u if e == "u" else links[i].v)) for h, (i, e, _t) in zip(combo, arm))
            if not ok:
                continue
            cost = sum((_adiff(ANGLE[h], t) / 45) ** 2 for h, (_i, _e, t) in zip(combo, arm))
            if dens:                                 # off the grid where it is dense costs (mode "cost")
                cost += ARM_COST * dens * sum(DIR_PENALTY[SLOPE[h]] for h in combo)
            cost += THROUGH_WEIGHT * sum((_adiff(ANGLE[combo[a]], ANGLE[_opposite(combo[b])]) / 45) ** 2
                                         for a, b in pairs)
            if cost < best_cost:
                best, best_cost = combo, cost
        if best is None:
            best = tuple((_nearest_grid(t) if on_grid else _nearest(t))[0] for _i, _e, t in arm)
        for h, (i, end, _t) in zip(best, arm):
            heading[(i, end)] = h
        kinked += sum(1 for a, b in pairs if best[a] != _opposite(best[b]))
    log(f"  through roads at junctions: {through_pairs}, of them kinked: {kinked}; {stroke_report}; {square_report}")

    order = sorted(live, key=lambda i: (RANK[links[i].cls], -shapely.LineString(links[i].pts).length))
    dead = {n for n, a in arm_widths.items() if len(a) == 1 and n not in pins}

    # --- 3. straight links lined up ---------------------------------------------------------------
    # A link leaving and arriving on one heading, its corners a little apart
    # sideways, cannot be drawn without a jog at least the minimum run across:
    # the lesser junction moves onto the line. Highest class first; a junction
    # lined up once stays put, and none moves more than ALIGN_MAX.
    home = dict(corner)
    pinned: set = set(fixed)
    strength = {}
    for root, members in groups.items():
        strength[root] = max((w for m in members for _j, w in arm_widths.get(m, [])), default=0)
    for i in order:
        l = links[i]
        if i in paths or i in straight or l.u in dead or l.v in dead:
            continue                        # routed whole or squared; a dead end lands where it likes (below)
        h = heading[(i, "u")]
        if _opposite(heading[(i, "v")]) != h:
            continue
        s, g = corner[l.u], corner[l.v]
        lat = _lateral(s, g, h)
        if lat == 0 or abs(lat) > min_run(l.width):
            continue
        ru, rv = merged[l.u], merged[l.v]
        movable = [r for r in sorted((rv, ru), key=lambda r: strength[r]) if r not in pinned]
        for r in movable:
            new = _shift(corner[l.u if r == ru else l.v], h, lat if r == ru else -lat)
            if max(abs(new[0] - home[r][0]), abs(new[1] - home[r][1])) <= ALIGN_MAX:
                for m in groups[r]:
                    corner[m] = new
                break
        pinned |= {ru, rv}

    # --- 4. route every link, highest class first -------------------------------------------------
    from . import templates
    failed = []
    shapes_used: dict = {}
    prog = _Progress("links", sum(1 for i in order if i not in paths))
    for i in order:
        l = links[i]
        if i in paths:
            continue
        prog.step()
        # Routed toward a dead end, which has no heading and stops within
        # DEAD_END_REACH of where it really does.
        a, ea, b, eb, pts = l.u, "u", l.v, "v", l.pts
        flip = a in dead and b not in dead
        if flip:
            a, ea, b, eb, pts = b, eb, a, ea, pts[::-1]
        hs = None if a in dead else heading[(i, ea)]
        ha = None if b in dead else _opposite(heading[(i, eb)])
        reach = DEAD_END_REACH if b in dead else 0
        want = min_run(l.width)
        smooth = SMOOTH_TILES.get(l.cls, 0.0)
        target = list(shapely.LineString(pts).simplify(smooth).coords) if smooth else pts
        if i in straight:
            target = [corner[a], corner[b]]   # squared: one straight run between its junctions
        path = None
        # One of vanilla's own street shapes, if one fits (templates.py).
        short_end = b in dead and shapely.LineString(l.pts).length < TEMPLATE_MIN_END
        hard = HARD.get(i)
        if i not in straight and hs is not None and not short_end and hard is None:
            in_town = town is None or _share_in(town, l.pts) >= 0.5
            fitted = templates.fit(pts, corner[a], corner[b], hs, ha, l.width, want,
                                   BAND if in_town else FREE_OPEN, 1.0 if in_town else 2.0, taken, i, want + 4,
                                   near=near, clear_cost=CLEAR_COST)
            if fitted is not None and (_off_grid(fitted[0]) or jog_breaks(fitted[0], l.width)):
                fitted = None
            if fitted is not None:
                path = fitted[0]
                shapes_used[fitted[1]] = shapes_used.get(fitted[1], 0) + 1
        open_ = path is None and i not in straight and hard is None and \
            l.tags.get("junction") not in ("roundabout", "circular") and _open_country(l.pts, town)   # (a ring: searched)
        if open_:
            path = open_path(target, corner[a], corner[b], hs, ha, want, taken, i, l.width)
        t0, s0 = time.perf_counter(), STATES["searched"]
        for wide, run in ((1, want), (1.5, want), (2, 2), (3, 1)):
            if path is not None:
                break
            path = _route(target, corner[a], corner[b], hs, ha, wide, run, taken, i, reach, town,
                          BETA_MAIN if l.cls in MAIN else BETA, free_town=FREE_MAIN if l.cls in MAIN else 0.0,
                          near=near, limit=None if (wide, run) == (1, want) else RETRY_STATES, road_width=l.width,
                          hard=hard, exact=not open_)
            if path is not None:
                if (wide, run) != (1, want):
                    log(f"  link {i} ({l.cls}, ways {l.ways[:2]}): routed with band x{wide:g}, min run {run}")
                break
        if path is None and (hs is not None or ha is not None):
            # Last: its ends' headings let go (it may meet a junction at an
            # odd angle) rather than leave a real street off the map (Alton's
            # Albert Road, 2026-10-13).
            path = _route(target, corner[a], corner[b], None, None, 3, 1, taken, i, reach, town,
                          BETA_MAIN if l.cls in MAIN else BETA, free_town=FREE_MAIN if l.cls in MAIN else 0.0,
                          near=near, limit=RETRY_STATES, road_width=l.width, hard=hard, exact=not open_)
            if path is not None:
                log(f"  link {i} ({l.cls}, ways {l.ways[:2]}): routed with its headings let go")
        if path is None and JOG is not None:
            # The jog rule let go last (mode "cost"): a street turning mid-frontage
            # rather than none.
            path = _route_no_jog(target, corner[a], corner[b], hs, ha, JOG_LET_GO_BAND, want, taken, i, reach, town,
                                 BETA_MAIN if l.cls in MAIN else BETA, free_town=FREE_MAIN if l.cls in MAIN else 0.0,
                                 near=near, limit=RETRY_STATES, road_width=l.width, hard=hard, exact=not open_)
            if path is not None:
                JOG_LET_GO.append(i)
                log(f"  link {i} ({l.cls}, ways {l.ways[:2]}): routed with the jog rule let go")
        if path is None and shapely.LineString(target).length > _PIECE_TILES:
            # Last: a long link routed piece by piece along its line, each search a fresh
            # budget (Country_cut's Wood Hill Lane, 1,165 tiles of open country past
            # buildings: every search of it whole ran out of states; 2026-11-15).
            path = _route_in_pieces(target, corner[a], corner[b], hs, ha, want, taken, i, reach, town,
                                    BETA_MAIN if l.cls in MAIN else BETA,
                                    FREE_MAIN if l.cls in MAIN else 0.0, near, l.width, hard, not open_)
            if path is not None:
                log(f"  link {i} ({l.cls}, ways {l.ways[:2]}): routed in pieces")
        took = time.perf_counter() - t0
        if took > SLOW_LINK_S:
            log(f"  link {i} ({l.cls}, ways {l.ways[:2]}): {took:.0f} s, "
                f"{STATES['searched'] - s0:,} states{'' if path is not None else ' (not routed)'}")
        if path is None:
            failed.append(i)
            log(f"  link {i} ({l.cls}, ways {l.ways[:2]}): no path")
            continue
        corner[b] = path[-1]
        paths[i] = path[::-1] if flip else path
        for p in path[1:-1]:
            taken[p] = i
        _mark(near, path, l.width)
    log(f"  open country drawn without a search: {OPEN_STATS['fast']}; searched after all: "
        f"{ {k: v for k, v in OPEN_STATS.items() if k != 'fast'} }")
    log(f"  vanilla street shapes fitted: {sum(shapes_used.values())} "
        f"({', '.join(f'{k or chr(39) + chr(39)} {v}' for k, v in sorted(shapes_used.items(), key=lambda kv: -kv[1])[:8])})")
    return paths, corner, merged, failed


def _mark(near, path, width: int) -> None:
    """The ground within CLEAR_PAD of a routed road's edges, into `near`."""
    if near is None or len(path) < 2:
        return
    from .raster import outline
    shape = outline(path, width + 2 * CLEAR_PAD)
    if shape.is_empty:
        return
    H, W = near.shape
    bx0, by0, bx1, by1 = shape.bounds
    x0, y0 = max(0, int(bx0)), max(0, int(by0))
    x1, y1 = min(W, int(math.ceil(bx1))), min(H, int(math.ceil(by1)))
    if x1 <= x0 or y1 <= y0:
        return
    ty, tx = np.mgrid[y0:y1, x0:x1]
    near[y0:y1, x0:x1] |= shapely.contains_xy(shape, tx + 0.5, ty + 0.5)


def _share_in(town: np.ndarray, pts) -> float:
    """The share of a line's points inside the town mask."""
    H, W = town.shape
    xs = [min(W - 1, max(0, int(x))) for x, _y in pts]
    ys = [min(H - 1, max(0, int(y))) for _x, y in pts]
    return float(town[ys, xs].mean())


def _inward(h: int, way) -> bool:
    """Heading h goes into the map from a pin (any heading for other nodes)."""
    return way is None or STEP[h][0] * way[0] + STEP[h][1] * way[1] > 0


def _strokes(links, live, arms, through, merged, groups, corner, pins, fixed, heading, taken, paths,
             town, log, near=None) -> str:
    """Route each main road whole (see snap, 2b); fills heading, taken, paths
    and moves its junctions in corner. Returns a line for the log."""
    live_set = set(live)
    nxt: dict = {}                          # (link, end) -> (link, end) through the junction
    for root, pairs in through.items():
        arm = arms[root]
        for a, b in pairs:
            (i, ea, _), (j, eb, _) = arm[a], arm[b]
            if links[i].cls in MAIN and links[j].cls in MAIN:
                nxt[(i, ea)] = (j, eb)
                nxt[(j, eb)] = (i, ea)
    seen: set = set()
    strokes = []
    for i in live:
        if i in seen or links[i].cls not in MAIN:
            continue
        # Back to one end of the chain, then forward along it.
        cur, end_in = i, "u"
        guard = 0
        while (cur, end_in) in nxt and guard < len(links):
            cur, end_in = nxt[(cur, end_in)]
            end_in = "v" if end_in == "u" else "u"
            guard += 1
            if cur == i:
                break
        chain, link, start = [], cur, end_in          # start: the end the chain enters by
        while link not in seen and link in live_set:
            seen.add(link)
            chain.append((link, start == "u"))        # forward if it runs u -> v along the chain
            out = "v" if start == "u" else "u"
            if (link, out) not in nxt:
                break
            link, start = nxt[(link, out)]
        if len(chain) >= 2:
            strokes.append(chain)
    strokes.sort(key=lambda c: (min(RANK[links[i].cls] for i, _f in c),
                                -sum(shapely.LineString(links[i].pts).length for i, _f in c)))
    routed = moved = split = 0
    prog = _Progress("main roads whole", len(strokes))
    for chain in strokes:
        prog.step()
        nodes_on = []                                 # the chain's nodes in order
        for i, fwd in chain:
            l = links[i]
            a, b = (l.u, l.v) if fwd else (l.v, l.u)
            if not nodes_on:
                nodes_on.append(a)
            nodes_on.append(b)
        # Cut where a junction is already fixed: route fixed to fixed.
        cuts = [0] + [k for k in range(1, len(nodes_on) - 1) if merged[nodes_on[k]] in fixed] + [len(nodes_on) - 1]
        split += len(cuts) - 2
        for c0, c1 in zip(cuts, cuts[1:]):
            part = chain[c0:c1]
            pts = []
            for i, fwd in part:
                p_ = links[i].pts if fwd else links[i].pts[::-1]
                pts += p_ if not pts else p_[1:]
            l0 = links[part[0][0]]
            width = max(links[i].width for i, _f in part)
            s_node, g_node = nodes_on[c0], nodes_on[c1]
            run = min_run(width)
            smooth = SMOOTH_TILES.get(l0.cls, 0.0)
            target = list(shapely.LineString(pts).simplify(smooth).coords) if smooth else pts
            hs = _pin_heading(pins, s_node, pts) if s_node in pins else None
            hg = _pin_heading(pins, g_node, pts[::-1]) if g_node in pins else None
            path = None
            open_ = _open_country(pts, town)
            if open_:                               # open country: drawn, not searched (PLAN V2)
                path = open_path(target, corner[s_node], corner[g_node], hs, None if hg is None else _opposite(hg),
                                 run, taken, part[0][0], width)
            if path is None:
                path = _route(target, corner[s_node], corner[g_node], hs, None if hg is None else _opposite(hg),
                              1, run, taken, part[0][0], 0, town, BETA_MAIN, STROKE_BAND, STROKE_ALPHA, FREE_MAIN,
                              near=near, road_width=width, stops=[corner[n] for n in nodes_on[c0 + 1:c1]],
                              exact=not open_)
            if path is None:
                continue                              # its links are routed one by one later
            # Each inner junction onto the route: the route's corner nearest it,
            # near where it lies along the road (in proportion).
            line_r = shapely.LineString(pts)
            cum = np.concatenate([[0.0], np.cumsum([math.dist(a, b) for a, b in zip(path, path[1:])])])
            k_scale = cum[-1] / max(line_r.length, 1e-9)
            at = [0]
            ok = True
            for k in range(c0 + 1, c1):
                n = nodes_on[k]
                along = line_r.project(shapely.Point(corner[n])) * k_scale
                lo = at[-1] + 1
                window = [j for j in range(lo, len(path) - 1) if abs(cum[j] - along) <= STROKE_MOVE * 2]
                if not window:
                    ok = False
                    break
                j = min(window, key=lambda j: math.dist(path[j], corner[n]))
                if math.dist(path[j], corner[n]) > STROKE_MOVE:
                    ok = False
                    break
                at.append(j)
            if not ok:
                continue
            at.append(len(path) - 1)
            for k, j in zip(range(c0, c1 + 1), at):
                root = merged[nodes_on[k]]
                if corner[nodes_on[k]] != path[j]:
                    moved += 1
                for m in groups[root]:
                    corner[m] = path[j]
                fixed.add(root)
            for (i, fwd), j0, j1 in zip(part, at, at[1:]):
                sub = path[j0:j1 + 1]
                paths[i] = sub if fwd else sub[::-1]
                p_ = paths[i]
                heading[(i, "u")] = _step_heading(p_[0], p_[1])
                heading[(i, "v")] = _step_heading(p_[-1], p_[-2])
            for p_ in path[1:-1]:
                taken[p_] = part[0][0]
            _mark(near, path, width)
            routed += 1
    return (f"main roads routed whole: {len(strokes)} strokes in {routed} pieces ({split} cuts at fixed junctions), "
            f"{moved} junctions moved onto them")


def _square_straights(links, live, merged, groups, corner, fixed, paths, heading, ends=frozenset()):
    """Junctions moved (corner) so the streets straight in OSM run exactly on
    their nearest direction; returns ({link: heading}, a line for the log).
    Held: the junctions in `fixed`. A street whose squaring would move a
    junction more than STRAIGHT_MOVE is let go, the worst first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    cand = []
    for i in live:
        if i in paths:
            continue
        l = links[i]
        chord = shapely.LineString([l.pts[0], l.pts[-1]])
        tol = max(STRAIGHT_TOL, 0.02 * chord.length)
        if chord.length < STRAIGHT_MIN or max(chord.distance(shapely.Point(p)) for p in l.pts) > tol:
            continue
        t = _bearing(l.pts[-1][0] - l.pts[0][0], l.pts[-1][1] - l.pts[0][1])
        h = (_nearest_grid(t) if _prefers_grid(l.pts) else _nearest(t))[0]
        if _adiff(ANGLE[h], t) > STRAIGHT_MAX_DEG:
            continue
        if (i, "u") in heading and heading[(i, "u")] != h:
            continue
        cand.append((i, h))
    if not cand:
        return {}, "streets squared: 0"
    roots = sorted({merged[links[i].u] for i, _h in cand} | {merged[links[i].v] for i, _h in cand})
    at = {r: k for k, r in enumerate(roots)}
    p0 = np.array([corner[groups[r][0]] for r in roots], float)
    active = list(cand)
    dropped = 0
    for _ in range(60):
        rows, cols, vals, rhs = [], [], [], []
        eq = 0
        for r, k in at.items():                      # stay put, the held ones hard
            w = 1000.0 if r in fixed else 1.0
            for c in (0, 1):
                rows.append(eq); cols.append(2 * k + c); vals.append(w); rhs.append(w * p0[k, c]); eq += 1
        for i, h in active:                          # each squared street on its direction
            dx, dy = STEP[h]
            n = np.array([-dy, dx], float) / math.hypot(dx, dy)
            ku, kv = at[merged[links[i].u]], at[merged[links[i].v]]
            for c in (0, 1):
                rows += [eq, eq]; cols += [2 * kv + c, 2 * ku + c]; vals += [30.0 * n[c], -30.0 * n[c]]
            rhs.append(0.0); eq += 1
        A = coo_matrix((vals, (rows, cols)), shape=(eq, 2 * len(roots))).tocsr()
        sol = lsqr(A, np.array(rhs), atol=1e-10, btol=1e-10)[0].reshape(-1, 2)
        cap = np.array([STRAIGHT_MOVE_END if r in ends else STRAIGHT_MOVE for r in roots])
        move = np.abs(sol - p0).max(axis=1) / cap
        worst = int(np.argmax(move))
        if move[worst] <= 1.0:
            break
        # Let go the street at the worst junction that is furthest off its direction.
        r = roots[worst]
        touching = [(i, h) for i, h in active if r in (merged[links[i].u], merged[links[i].v])]
        if not touching:
            break
        def off(ih):
            i, h = ih
            dx, dy = STEP[h]
            n = np.array([-dy, dx], float) / math.hypot(dx, dy)
            return abs(n @ (p0[at[merged[links[i].v]]] - p0[at[merged[links[i].u]]]))
        active.remove(max(touching, key=off))
        dropped += 1
    # Rounded to tiles a group at a time: the junctions a squared street along
    # the grid joins share one row (or column), a held one's if it has one,
    # so rounding leaves no street a tile out of line.
    new_xy = {r: [sol[at[r], 0], sol[at[r], 1]] for r in roots}
    for axis, hs in ((1, (0, 8)), (0, (4, 12))):          # rows for east-west streets, columns for north-south
        parent = {r: r for r in roots}

        def find(r):
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            return r
        for i, h in active:
            if h in hs:
                parent[find(merged[links[i].u])] = find(merged[links[i].v])
        members: dict = {}
        for r in roots:
            members.setdefault(find(r), []).append(r)
        for group in members.values():
            held = [r for r in group if r in fixed]
            value = p0[at[held[0]], axis] if held else round(float(np.mean([new_xy[r][axis] for r in group])))
            for r in group:
                new_xy[r][axis] = value
    new = {r: (int(round(new_xy[r][0])), int(round(new_xy[r][1]))) for r in roots if r not in fixed}
    for r, c in new.items():
        for m in groups[r]:
            corner[m] = c
    straight = {}
    for i, h in active:
        l = links[i]
        if _lateral(corner[l.u], corner[l.v], h) == 0 and corner[l.u] != corner[l.v]:
            straight[i] = h
            heading[(i, "u")] = h
            heading[(i, "v")] = _opposite(h)
    moved = sum(1 for r, c in new.items() if c != tuple(int(v) for v in p0[at[r]]))
    return straight, f"streets squared: {len(straight)} of {len(cand)} ({dropped} let go), {moved} junctions moved"


def _pin_heading(pins, node, pts) -> int:
    """The heading into the map nearest the road's way from a pin."""
    q = _point_along(pts, ARM_LOOK)
    t = _bearing(q[0] - pts[0][0], q[1] - pts[0][1])
    return min((h for h in range(N) if _inward(h, pins[node])), key=lambda h: _adiff(ANGLE[h], t))


def _lateral(s, g, h: int) -> int:
    """How far g is off the line from s on heading h: the cross product with
    the step, so 0 exactly when g is on that line of corners."""
    dx, dy = STEP[h]
    return dx * (g[1] - s[1]) - dy * (g[0] - s[0])


def _shift(p, h: int, amount: int):
    """p moved straight along the grid so its _lateral (as the far end g)
    changes by `amount` - across x or y, whichever the step crosses by one."""
    dx, dy = STEP[h]
    if abs(dx) == 1:
        return (p[0], p[1] + amount * dx)
    return (p[0] - amount * dy, p[1])


STATES = {"searched": 0}     # states searched, for the slow-link log


def _heading_of(p, q):
    """The one of the sixteen headings nearest the leg p -> q."""
    deg = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 360
    return min(range(N), key=lambda h: _adiff(ANGLE[h], deg))


def _join_straight(path):
    """Corners with a corner dropped where the road runs straight on through it."""
    out = list(path[:2])
    for q in path[2:]:
        p0, p1 = out[-2], out[-1]
        a = (p1[0] - p0[0], p1[1] - p0[1])
        b = (q[0] - p1[0], q[1] - p1[1])
        if a[0] * b[1] == a[1] * b[0] and a[0] * b[0] + a[1] * b[1] > 0:
            out[-1] = q
        else:
            out.append(q)
    return out


def _route_in_pieces(pts, s, g, h_start, h_arrive, run_min, taken, me, reach, town, beta, free_town, near,
                     road_width, hard, exact):
    """Corners from s to g along the line pts, routed in pieces of _PIECE_TILES at most
    (each its own search: _route's budget is per search), or None. A piece leaves on the
    heading the one before arrived on, so no joint bends; the last arrives on h_arrive."""
    from shapely.ops import substring
    line = shapely.LineString([s] + list(pts[1:-1]) + [g])
    n = max(2, math.ceil(line.length / _PIECE_TILES))
    cuts = [s] + [tuple(int(round(c)) for c in line.interpolate(k / n, normalized=True).coords[0])
                  for k in range(1, n)] + [g]
    path, h = [s], h_start
    for k in range(n):
        piece = substring(line, k / n, (k + 1) / n, normalized=True)
        sub = [cuts[k]] + [tuple(c) for c in piece.coords[1:-1]] + [cuts[k + 1]]
        last = k == n - 1
        got = None
        for wide, run in ((1, run_min), (2, 2), (3, 1)):
            got = _route(sub, cuts[k], cuts[k + 1], h, h_arrive if last else None, wide, run, taken, me,
                         reach if last else 0, town, beta, free_town=free_town, near=near,
                         limit=None if wide == 1 else RETRY_STATES, road_width=road_width, hard=hard, exact=exact)
            if got is not None:
                break
        if got is None:
            return None
        path += got[1:]
        h = _heading_of(got[-2], got[-1])
    return _join_straight(path)


def _route(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach=0, town=None, beta=BETA,
           band_town=BAND, alpha_town=ALPHA, free_town=0.0, near=None, limit=None, road_width=None, hard=None,
           stops=(), exact=True):
    """Corners from s to g, or None. A heading of None is free. Distance is
    from the real line with its ends moved to the snapped corners (a merged
    junction can sit some way off the line); how far a corner may stray and
    what straying costs are BAND and ALPHA in town, BAND_OPEN and ALPHA_OPEN
    out of it (the town mask at that corner), the bands times wide. With
    reach, the road may stop anywhere within reach of g, each tile short of
    it costing END_SHORT.

    State (x, y, heading, run, last turn): the run counts to twice the
    minimum, and while it is short of that a turn back the other way from
    the last costs REVERSE more. Searched exactly (EXACT_STATES at most),
    then leaning on the estimate GREEDY times (MAX_STATES); `limit` for
    both instead, if given. exact=False: only the second (open country drawn by
    open_path and searched after all - an exact search there runs to its limit:
    a band 40 tiles wide, 20 of them free)."""
    tries = ((1.0, EXACT_STATES), (GREEDY, MAX_STATES)) if limit is None else ((1.0, limit), (GREEDY, limit))
    if not exact:
        tries = tries[1:]
    for lean, cap in tries:
        path = _search(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach, town, beta,
                       band_town, alpha_town, free_town, lean, cap, near, road_width, hard, stops)
        if path is not None:
            return path
    return None


def _search(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach, town, beta,
             band_town, alpha_town, free_town, lean, limit, near=None, road_width=None, hard=None, stops=()):
    """_searched, from ROUTE_CACHE when the same search was done before."""
    if ROUTE_CACHE is None or s == g:
        return _searched(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach, town, beta,
                         band_town, alpha_town, free_town, lean, limit, near, road_width, hard, stops)
    key = _search_key(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach, town, beta,
                      band_town, alpha_town, free_town, lean, limit, near, road_width, hard, stops)
    if key in ROUTE_CACHE:
        ROUTE_CACHE_STATS["hit"] += 1
        got = ROUTE_CACHE[key]
        return None if got is None else list(got)
    ROUTE_CACHE_STATS["miss"] += 1
    path = _searched(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach, town, beta,
                     band_town, alpha_town, free_town, lean, limit, near, road_width, hard, stops)
    ROUTE_CACHE[key] = None if path is None else tuple(path)
    return path


_CONST_SKIP = {"ROUTE_CACHE", "ROUTE_CACHE_STATS", "STATES", "JOG_LET_GO", "HARD", "COST", "OCC", "GRID", "JOG",
               "PROGRESS", "PROGRESS_EVERY", "PROGRESS_S", "CORRIDOR_BLOCK",
               "OPEN_STATS", "OPEN_FAST", "OPEN_DENSITY", "OPEN_CROSS", "OPEN_TOL", "OPEN_RUN",
               "OPEN_SHORT"}   # (none changes a search)


def _constants() -> bytes:
    """This module's settings (the upper-case names modes.prepare and the tests change),
    the fields and caches left out."""
    g = globals()
    return repr(sorted((k, repr(v)) for k, v in g.items() if k.isupper() and not k.startswith("_")
                       and k not in _CONST_SKIP
                       and isinstance(v, (int, float, str, bool, tuple, list, dict, type(None))))).encode()


def _taken_in(taken: dict, x0, y0, x1, y1, me) -> list:
    """taken's corners inside the box, each with whether another link holds it (all the
    search reads of it). taken only grows while snap() routes, so its corners are indexed
    by cell as they come."""
    ix = _TAKEN_INDEX
    if ix["of"] is not taken or len(taken) < ix["n"]:
        ix.update({"of": taken, "n": 0, "cells": {}})
    if len(taken) > ix["n"]:
        cells = ix["cells"]
        for k in itertools.islice(taken, ix["n"], None):
            cells.setdefault((k[0] >> _TAKEN_CELL, k[1] >> _TAKEN_CELL), []).append(k)
        ix["n"] = len(taken)
    out = []
    for cx in range(x0 >> _TAKEN_CELL, (x1 >> _TAKEN_CELL) + 1):
        for cy in range(y0 >> _TAKEN_CELL, (y1 >> _TAKEN_CELL) + 1):
            for k in ix["cells"].get((cx, cy), ()):
                if x0 <= k[0] <= x1 and y0 <= k[1] <= y1:
                    out.append((k[0], k[1], taken[k] != me))
    return sorted(out)


def _search_key(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach, town, beta,
                band_town, alpha_town, free_town, lean, limit, near, road_width, hard, stops) -> bytes:
    """What _searched reads, hashed: the box it searches (as it works it out), every
    field's squares in it (the jog rule's a turn's reach wider) - the fields read only where
    a step may land (near, the obstacles, occupancy, the corners taken) only in its band
    (_corridor), so a change elsewhere in the box (a passage cleared for the final routing)
    leaves the search's key as it was -, its arguments and the module's settings."""
    import hashlib
    hsh = hashlib.blake2b(digest_size=20)
    road_w = road_width or run_min
    p = [s] + list(pts[1:-1]) + [g]
    far = (BAND_OPEN if town is not None else band_town) * wide
    x0 = int(math.floor(min(q[0] for q in p) - far - 2))
    y0 = int(math.floor(min(q[1] for q in p) - far - 2))
    x1 = int(math.ceil(max(q[0] for q in p) + far + 2))
    y1 = int(math.ceil(max(q[1] for q in p) + far + 2))
    pad = int(math.ceil(road_w / 2 + JOG_SIDE + 3))        # turn_ok reads this far beside a corner

    def win(a, k=0):
        if a is None:
            hsh.update(b"-")
            return
        H, W = a.shape[:2]
        if y0 - k >= 0 and x0 - k >= 0 and y1 + k < H and x1 + k < W:
            w = np.ascontiguousarray(a[y0 - k:y1 + k + 1, x0 - k:x1 + k + 1])
        else:                                            # off the map's edge: as _searched clips it
            ys = np.clip(np.arange(y0 - k, y1 + k + 1), 0, H - 1)
            xs = np.clip(np.arange(x0 - k, x1 + k + 1), 0, W - 1)
            w = np.ascontiguousarray(a[np.ix_(ys, xs)])
        hsh.update(f"{w.dtype}{w.shape}".encode())
        hsh.update(w.tobytes())
    gx, gy, _d = _corridor(shapely.LineString(p), x0, y0, x1, y1,
                           max(far, band_town * wide) * (GRID_BAND if GRID is not None else 1.0))

    def band(a):
        if a is None:
            hsh.update(b"-")
            return
        H, W = a.shape[:2]
        w = np.ascontiguousarray(a[np.clip(gy, 0, H - 1), np.clip(gx, 0, W - 1)])
        hsh.update(f"{w.dtype}{w.shape}".encode())
        hsh.update(w.tobytes())
    hsh.update(np.asarray(p, float).tobytes())
    hsh.update(repr((h_start, h_arrive, float(wide), run_min, reach, float(beta), band_town, alpha_town,
                     free_town, float(lean), limit, road_width, (x0, y0, x1, y1))).encode())
    hsh.update(np.asarray(list(stops), float).tobytes())
    hsh.update(_constants())
    win(town)
    band(near)
    win(GRID)
    win(COST)
    if JOG is not None and COST is not None:
        win(JOG.get("dist"), pad)
        win(JOG.get("plots"), pad)
    else:
        hsh.update(b"nojog")
    band(None if hard is None else occ_field(road_w, hard))
    band(occ_field(road_w) if OCC is not None and OCC_WEIGHT > 0 else None)
    tk = _taken_in(taken, x0, y0, x1, y1, me)
    if tk:                                               # (the band's: a step lands only there)
        inb = set(zip(gx.tolist(), gy.tolist())) if len(tk) > 64 else None
        tk = [t for t in tk if (inb is not None and (t[0], t[1]) in inb) or
              (inb is None and bool(((gx == t[0]) & (gy == t[1])).any()))]
    hsh.update(repr(tk).encode())
    return hsh.digest()


def load_cache(path: str) -> int:
    """ROUTE_CACHE from `path` (a new one if it is missing or unreadable); its size."""
    import pickle
    global ROUTE_CACHE
    try:
        with open(path, "rb") as f:
            ROUTE_CACHE = pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError):
        ROUTE_CACHE = {}
    ROUTE_CACHE_STATS.update(hit=0, miss=0)
    return len(ROUTE_CACHE)


def save_cache(path: str) -> None:
    import pickle
    if ROUTE_CACHE is not None:
        with open(path + ".tmp", "wb") as f:
            pickle.dump(ROUTE_CACHE, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)


CORRIDOR_BLOCK = 16          # tiles: the search box is looked at in blocks this size, and a block
                             # wholly further from the line than any band reaches is left out
                             # (its corners could never be stepped on: PLAN V1)
_CURVES: dict = {}           # (heading, width, scale) -> curves(), worked out once
_SWING: dict = {}            # (dx, dy) -> notches each heading must still swing to head < 90 off the goal


def _curves(hd: int, width: int, scale: float) -> list:
    key = (hd, width, scale)
    got = _CURVES.get(key)
    if got is None:
        got = _CURVES[key] = curves(hd, width, scale)
    return got


def _swing(dx: int, dy: int) -> tuple:
    """For each heading, the least notches it must turn to head less than 90 degrees
    off the bearing (dx, dy) (the search's estimate)."""
    got = _SWING.get((dx, dy))
    if got is None:
        a = _bearing(dx, dy)
        ok = [b for b in range(N) if _adiff(ANGLE[b], a) < 90]
        got = _SWING[(dx, dy)] = tuple(min(_notches(hd, b) for b in ok) for hd in range(N))
    return got


def _corridor(line, x0, y0, x1, y1, reach: float):
    """The corners (xs, ys) of the box x0..x1, y0..y1 within `reach` of the line, and
    their distances: the box in CORRIDOR_BLOCK blocks, those nearer than reach plus half
    a block's diagonal measured corner by corner."""
    B = CORRIDOR_BLOCK
    bx = np.arange(x0, x1 + 1, B)
    by = np.arange(y0, y1 + 1, B)
    cx, cy = np.meshgrid(bx + (B - 1) / 2, by + (B - 1) / 2)
    dblk = shapely.distance(shapely.points(cx.ravel(), cy.ravel()), line)
    keep = np.flatnonzero(dblk <= reach + (B - 1) * math.sqrt(2) / 2 + 1)
    if not len(keep):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    ox, oy = np.meshgrid(np.arange(B), np.arange(B))
    ox, oy = ox.ravel(), oy.ravel()
    kx = bx[keep % len(bx)]
    ky = by[keep // len(bx)]
    xs = (kx[:, None] + ox[None, :]).ravel()
    ys = (ky[:, None] + oy[None, :]).ravel()
    inbox = (xs <= x1) & (ys <= y1)
    xs, ys = xs[inbox], ys[inbox]
    d = shapely.distance(shapely.points(xs, ys), line)
    near = d <= reach
    return xs[near], ys[near], d[near]


def _searched(pts, s, g, h_start, h_arrive, wide, run_min, taken, me, reach, town, beta,
              band_town, alpha_town, free_town, lean, limit, near=None, road_width=None, hard=None, stops=()):
    """One A* search for _route: the estimate times `lean`, `limit` states."""
    width = run_min                                 # min_run is the road's width (4 at least)
    road_w = road_width or run_min                   # the jog rule's width (its gap is from the edge)
    if s == g:
        return None
    pts = [s] + list(pts[1:-1]) + [g]
    line = shapely.LineString(pts)
    far = (BAND_OPEN if town is not None else band_town) * wide
    x0 = int(math.floor(min(p[0] for p in pts) - far - 2))
    y0 = int(math.floor(min(p[1] for p in pts) - far - 2))
    x1 = int(math.ceil(max(p[0] for p in pts) + far + 2))
    y1 = int(math.ceil(max(p[1] for p in pts) + far + 2))
    # Only the corners a band can reach are worked out (beyond it a corner is never stepped
    # on): the band is at most `far`, twice it on the grid mask.
    gx, gy, dist = _corridor(line, x0, y0, x1, y1, max(far, band_town * wide) * (GRID_BAND if GRID is not None else 1.0))
    if town is None:
        band, alpha, free = band_town * wide, alpha_town, free_town
        inside = None
    else:
        H, W = town.shape
        inside = town[np.clip(gy, 0, H - 1), np.clip(gx, 0, W - 1)]
        band = np.where(inside, band_town * wide, BAND_OPEN * wide)
        alpha = np.where(inside, alpha_town, ALPHA_OPEN)
        free = np.where(inside, free_town, FREE_OPEN)
    gmask = None
    if GRID is not None:
        GH, GW = GRID.shape
        gmask = GRID[np.clip(gy, 0, GH - 1), np.clip(gx, 0, GW - 1)]
        band = np.where(gmask, band * GRID_BAND, band)
        alpha = np.where(gmask, alpha * GRID_ALPHA, alpha)
    # What a corner costs to step on (times the step's length): nothing for
    # straying within `free` of the line, then the square of the rest; inf
    # beyond the band.
    over = np.maximum(dist - free, 0.0)
    weight = np.where(dist <= band, 1 + alpha * over * over + TIE * dist * dist, np.inf)
    if near is not None:
        # Near another road (CLEAR_PAD of its edge) costs more - but not by
        # this road's own ends, where it joins the others.
        H, W = near.shape
        close = near[np.clip(gy, 0, H - 1), np.clip(gx, 0, W - 1)].copy()
        close &= (np.hypot(gx - s[0], gy - s[1]) > run_min + 6) & (np.hypot(gx - g[0], gy - g[1]) > run_min + 6)
        weight = weight + CLEAR_COST * close
    # Out of town a run between bends must be longer (min_run's open-country
    # rule), read at the corner where the bend would be.
    if town is None:
        run_here = np.full(dist.shape, run_min)
    else:
        run_here = np.where(inside, run_min, 2 * run_min)
    if gmask is not None:
        run_here = np.where(gmask, GRID_RUN * run_min, run_here)
    # Frontage density (mode "cost"): its cost a step, and long runs where it is dense.
    cdens = None
    if COST is not None:
        CH, CW = COST.shape
        cdens = COST[np.clip(gy, 0, CH - 1), np.clip(gx, 0, CW - 1)]
        if JOG is not None:
            run_here = np.where(cdens >= JOG_DENSITY, JOG_RUN * run_here, run_here)
    jog_on = JOG is not None and COST is not None
    # Near its own ends a road may cross what is taken (it joins it there) - or an obstacle.
    end_r = run_min + 4
    # Hard obstacles (HARD): no corner whose carriageway would cover one, but by its own ends.
    if hard is not None:
        f = occ_field(road_w, hard)
        FH, FW = f.shape
        # half a square under the carriageway at least
        blocked = f[np.clip(gy, 0, FH - 1), np.clip(gx, 0, FW - 1)] > 0.5 / max(1.0, road_w)
        blocked &= (np.hypot(gx - s[0], gy - s[1]) > end_r) & (np.hypot(gx - g[0], gy - g[1]) > end_r)
        weight = np.where(blocked, np.inf, weight)
    # Occupancy: building squares under the carriageway, per tile of road.
    occw = None
    if OCC is not None and OCC_WEIGHT > 0:
        f = occ_field(road_w)
        FH, FW = f.shape
        occw = OCC_WEIGHT * f[np.clip(gy, 0, FH - 1), np.clip(gx, 0, FW - 1)]
    # The corners that may be stepped on: in the band and not blocked.
    live = np.isfinite(weight)
    # The way the real line runs (degrees) at the point of it nearest each
    # corner: a step may not go more than 90 degrees from it, so a road never
    # doubles back on itself (with room to wander it would rather loop round
    # than arrive on its heading with a jog). Kept as a mask of the headings
    # allowed at each corner.
    lx, ly = gx[live], gy[live]
    along = shapely.line_locate_point(line, shapely.points(lx, ly))
    p0 = shapely.line_interpolate_point(line, np.maximum(along - 2.0, 0.0))
    p1 = shapely.line_interpolate_point(line, np.minimum(along + 2.0, line.length))
    way = np.degrees(np.arctan2(shapely.get_y(p1) - shapely.get_y(p0),
                                shapely.get_x(p1) - shapely.get_x(p0))) % 360
    okdir = np.zeros(len(lx), np.int64)
    for hd_ in range(N):
        dd = np.abs(ANGLE[hd_] - way) % 360
        okdir |= (np.minimum(dd, 360 - dd) <= BACK_LIMIT).astype(np.int64) << hd_
    # Every corner that may be stepped on, by its place in the box: (weight, headings
    # allowed, density, occupancy, run before a bend there).
    Wb = x1 - x0 + 1
    zeros = [0.0] * len(lx)
    cell = dict(zip(((ly - y0) * Wb + (lx - x0)).tolist(),
                    zip(weight[live].tolist(), okdir.tolist(),
                        cdens[live].tolist() if cdens is not None else zeros,
                        occw[live].tolist() if occw is not None else zeros,
                        run_here[live].tolist())))
    has_c, has_o = cdens is not None, occw is not None
    # The longest run counted (twice the longest minimum anywhere in the box, as before
    # the corridor: read over the box's squares on the map).
    cap = 2 * _run_cap(x0, y0, x1, y1, town, run_min)

    notch = beta * TURN_SHARE                # a turn of one notch
    grid_on = GRID is not None
    arrive = [0] * N if h_arrive is None else [_notches(hd_, h_arrive) for hd_ in range(N)]
    gxx, gyy = g
    rr = reach * math.sqrt(2)

    def h(x, y, hd=None):
        """A lower bound on the cost to the goal: the straight distance, and a
        notch's cost for each notch the heading must still swing - to head
        less than 90 degrees off the goal, and to arrive on the heading
        wanted."""
        dx, dy = gxx - x, gyy - y
        dist = max(0.0, math.hypot(dx, dy) - rr)
        if hd is None or hd == DONE:
            return dist
        turns = 0
        if max(abs(dx), abs(dy)) > reach + 2:
            turns = _swing(dx, dy)[hd]
        if h_arrive is not None:
            turns = max(turns, arrive[hd])
        return lean * (dist + notch * turns)
    # The first and last runs need half the minimum: the junction's own
    # width stands in for the rest.
    end_run = (run_min + 1) // 2

    # A test at the ends before searching: a road leaves s on h_start and
    # reaches g on h_arrive with a straight run of end_run, so those corners
    # must be ones a step may land on (in the band, not doubling back on the
    # line). If not, no path exists at these headings, and the search would
    # only run to its limit to find out (a few squares here, not a band).
    def steppable(cx, cy, hd):
        c = cell.get((cy - y0) * Wb + (cx - x0)) if x0 <= cx <= x1 and y0 <= cy <= y1 else None
        return c is not None and (c[1] >> hd) & 1
    if h_start is not None:
        dx, dy = STEP[h_start]
        if not all(steppable(s[0] + dx * j, s[1] + dy * j, h_start)
                   for j in range(1, -(-end_run // SPAN[h_start]) + 1)):
            return None
    if h_arrive is not None and reach == 0:
        dx, dy = STEP[h_arrive]
        if not all(steppable(g[0] - dx * j, g[1] - dy * j, h_arrive)
                   for j in range(-(-end_run // SPAN[h_arrive]))):
            return None
    starts = [(s[0], s[1], hd, run_min - end_run, 0) for hd in (range(N) if h_start is None else [h_start])]
    best = {st: 0.0 for st in starts}
    came = {}
    via: dict = {}                                   # a state reached by a curve: the corners on the way
    tick = itertools.count()
    heap = [(h(s[0], s[1], st[2]), -0.0, next(tick), st) for st in starts]   # equal f: the deeper first
    seen = 0
    # Per heading: its step, its cost a tile (length x slope), length x density's penalty.
    step_cost = [LENGTH[k] * SLOPE_COST[SLOPE[k]] for k in range(N)]
    dens_cost = [LENGTH[k] * COST_SCALE for k in range(N)]
    dir_pen = [DIR_PENALTY[SLOPE[k]] for k in range(N)]
    off_grid = [SLOPE[k] != "grid" for k in range(N)]
    turned: dict = {}                                # turn_ok, once a corner and heading
    s_need = None
    while heap:
        _f, neg, _t, st = heapq.heappop(heap)
        cost = -neg
        if cost > best.get(st, math.inf):
            continue
        x, y, hd, run, last = st
        if hd == DONE:
            STATES["searched"] += seen
            out = [(x, y)]
            st = came[st]                   # the same corner, arrived at
            while st in came:
                out += via.get(st, [])[::-1]
                st = came[st]
                out.append((st[0], st[1]))
            return out[::-1]
        if max(abs(x - g[0]), abs(y - g[1])) <= reach and h_arrive in (None, hd) and run >= end_run \
                and (x, y) != s:                     # at least one step
            done = (x, y, DONE, 0, 0)
            dc = cost + END_SHORT * math.dist((x, y), g)
            if dc < best.get(done, math.inf):
                best[done] = dc
                came[done] = st
                heapq.heappush(heap, (dc, -dc, next(tick), done))
        seen += 1
        if seen > limit:
            STATES["searched"] += seen
            return None
        here = cell.get((y - y0) * Wb + (x - x0))
        if here is not None:
            need = here[4]
        else:                                        # the start, off its own band (a merged junction)
            if s_need is None:
                s_need = _need_at(x, y, town, run_min)
            need = s_need
        # Moves: (steps [(heading, count)], new heading, run after, last turn, turn cost).
        nrun = min(run + SPAN[hd], cap)
        moves = [([(hd, 1)], hd, nrun, 0 if nrun >= cap else last, 0.0)]
        if run >= need:
            if jog_on:
                tk = (x, y, hd)
                t_ok = turned.get(tk)
                if t_ok is None:
                    t_ok = turned[tk] = turn_ok(x, y, hd, road_w, s, g, stops)
            else:
                t_ok = True
            if t_ok:
                for k, share in SHARP.items():
                    for sign in (1, -1):
                        turn = k * sign
                        back = REVERSE if last * turn < 0 and run < 2 * need else 0.0
                        nh = (hd + turn) % N
                        moves.append(([(nh, 1)], nh, SPAN[nh], sign, beta * share + back))
                scale = 1.0 if need <= run_min else 2.0      # out of town, gentler
                for kind, turn, pieces in _curves(hd, width, scale):
                    sign = 1 if turn > 0 else -1
                    back = REVERSE if last * turn < 0 and run < 2 * need else 0.0
                    moves.append((pieces, (hd + turn) % N, 0, sign, beta * CURVE_COST[kind] + back))
        for steps, nh, nr, nl, extra in moves:
            cx, cy = x, y
            nc = cost + extra
            corners = []
            ok = True
            for sh, count in steps:
                dx, dy = STEP[sh]
                sc, dcs, dp = step_cost[sh], dens_cost[sh], dir_pen[sh]
                ln = LENGTH[sh]
                for _ in range(count):
                    cx, cy = cx + dx, cy + dy
                    if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                        ok = False
                        break
                    c = cell.get((cy - y0) * Wb + (cx - x0))
                    if c is None or not (c[1] >> sh) & 1:
                        ok = False
                        break
                    if grid_on and off_grid[sh] and (_gridded(cx, cy) or _gridded(cx - dx, cy - dy)):
                        ok = False                   # off the grid where buildings are
                        break
                    owner = taken.get((cx, cy))
                    if owner is not None and owner != me and \
                            min(abs(cx - s[0]) + abs(cy - s[1]), abs(cx - g[0]) + abs(cy - g[1])) > end_r:
                        ok = False
                        break
                    nc += sc * c[0]
                    if has_c:
                        nc += dcs * c[2] * dp
                    if has_o:
                        nc += ln * c[3]
                    corners.append((cx, cy))
                if not ok:
                    break
            if not ok:
                continue
            ns = (cx, cy, nh, nr, nl)
            if nc < best.get(ns, math.inf):
                best[ns] = nc
                came[ns] = st
                if len(corners) > 1:
                    via[ns] = corners[:-1]
                else:
                    via.pop(ns, None)
                heapq.heappush(heap, (nc + h(cx, cy, nh), -nc, next(tick), ns))
    STATES["searched"] += seen
    return None


def _need_at(x, y, town, run_min) -> int:
    """The run before a bend at one corner (as _searched's run_here)."""
    r = run_min if town is None or _at(town, x, y) else 2 * run_min
    if GRID is not None and _gridded(x, y):
        r = GRID_RUN * run_min
    if COST is not None and JOG is not None and _at(COST, x, y) >= JOG_DENSITY:
        r = JOG_RUN * r
    return r


def _run_cap(x0, y0, x1, y1, town, run_min) -> int:
    """The longest run before a bend anywhere in the box (its squares clipped to the map,
    as _searched reads them)."""
    def sl(a):
        H, W = a.shape[:2]
        return a[min(max(y0, 0), H - 1):min(max(y1, 0), H - 1) + 1, min(max(x0, 0), W - 1):min(max(x1, 0), W - 1) + 1]
    if town is None:
        kinds = {run_min}
        t = None
    else:
        t = sl(town).astype(bool)
        kinds = set()
        if t.any():
            kinds.add(run_min)
        if not t.all():
            kinds.add(2 * run_min)
    if GRID is not None and sl(GRID).any():
        kinds.add(GRID_RUN * run_min)
    m = max(kinds)
    if COST is not None and JOG is not None:
        dense = sl(COST) >= JOG_DENSITY
        if dense.any():
            g_ = sl(GRID).astype(bool) if GRID is not None else None
            if g_ is not None and (dense & g_).any():
                m = max(m, JOG_RUN * GRID_RUN * run_min)
            rest = dense & ~g_ if g_ is not None else dense
            if t is None:
                if rest.any():
                    m = max(m, JOG_RUN * run_min)
            else:
                if (rest & t).any():
                    m = max(m, JOG_RUN * run_min)
                if (rest & ~t).any():
                    m = max(m, JOG_RUN * 2 * run_min)
    return int(m)
