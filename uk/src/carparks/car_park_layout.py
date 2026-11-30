"""A car park laid out by constraint solver (OR-Tools CP-SAT): PLAN K "Car parks laid out
from their polygon" (design agreed with the user, 2026-11-10).

Pure layout, no map files: `layout(lot)` takes the squares a car park may use (a mask on the
map's grid), where its way in meets it, and for a supermarket's car park the shop's door, and
returns a Plan - what each square is (tarmac, footway, grass, island), the bays, the markings
and the objects. carparks/car_parks.py reads the map and writes the plan into it.

1. Rectangles. The car park is cut to up to three rectangles on the grid (the biggest that fits,
   then the biggest that touches it by an aisle's width or more, while they cover less than
   "cover" of the mask); the squares left over are grass, or footway where they touch a door
   or a path (car_parks.py decides that, it knows the map).
2. Strips (CP-SAT, one model for the whole car park). Each rectangle's aisles run along its long
   side; across it, its depth is tiled with bay rows (5 deep), aisles (6) and other squares
   (islands, verge, the supermarket's footway), every bay row against an aisle. Circulation
   aisles at one or both ends join the aisles up; kerbed islands with a tree end the bay rows.
   The way in (and the joins between rectangles) must open onto an aisle. Most bays first.
3. Bays (CP-SAT, a supermarket's only). Each bay slot is ordinary, accessible, parent and child,
   a hatched transfer space between two of those, a trolley shelter or recycling: accessible
   and parent bays as near the door as they will go, trolley shelters spread out, the
   recycling point as far from the door as it can be.

All sizes and shares are lookups (car_parks.json); the solver only places them.

    python car_park_layout.py --demo [out_dir]

draws a few made-up car parks as pictures.
"""
from __future__ import annotations

import hashlib
import json

import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "car_parks.json"), encoding="utf-8"))
BAY_W, BAY_D = T["bay"]
AISLE = T["aisle"]
ISLAND = T["island"]
MIN_SIDE = T["min_side"]
SM = T["supermarket"]

# what a square of the plan is
NONE, TARMAC, FOOTWAY, ISLAND_SQ, LEFT = 0, 1, 2, 3, 4


@dataclass
class Lot:
    """One car park. mask[y, x]: squares it may use. entrances: (x, y) squares of the mask where
    its way in meets it. door: (x, y) of the shop's door outside the mask (a supermarket), or None."""
    mask: np.ndarray
    entrances: list = field(default_factory=list)
    door: tuple | None = None
    supermarket: bool = False
    pay: bool = False                    # a public car park: a pay machine by the way in
    road: np.ndarray | None = None       # [y, x] road squares round it: a side along one is an aisle


@dataclass
class Bay:
    x: int
    y: int
    w: int
    h: int
    aisle: str                           # side the car comes in from: N S E W
    kind: str = "bay"                    # bay accessible parent hatch trolley recycling


@dataclass
class Plan:
    rects: list                          # (x0, y0, x1, y1), x1/y1 exclusive
    squares: np.ndarray                  # NONE / TARMAC / FOOTWAY / ISLAND_SQ / LEFT per mask square
    bays: list
    zebra: list = field(default_factory=list)       # (x, y, "EW" | "NS") aisle squares striped, the aisle's run
    objects: list = field(default_factory=list)     # (kind, x, y, facing)
    note: str = ""


# ---------------------------------------------------------------- 1. rectangles

def _largest(mask: np.ndarray):
    """The biggest axis-aligned rectangle of True squares: (area, x0, y0, x1, y1)."""
    H, W = mask.shape
    heights = np.zeros(W, int)
    best = (0, 0, 0, 0, 0)
    for y in range(H):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []                       # indices of rising heights
        for x in range(W + 1):
            h = heights[x] if x < W else 0
            while stack and heights[stack[-1]] >= h:
                i = stack.pop()
                hi = heights[i]
                left = stack[-1] + 1 if stack else 0
                area = hi * (x - left)
                if area > best[0]:
                    best = (area, left, y - hi + 1, x, y + 1)
            if x < W:
                stack.append(x)
    return best


def _touching(a, b) -> int:
    """How many squares rectangles a and b share along an edge (0 if they do not touch)."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    if ax1 == bx0 or bx1 == ax0:
        return max(0, min(ay1, by1) - max(ay0, by0))
    if ay1 == by0 or by1 == ay0:
        return max(0, min(ax1, bx1) - max(ax0, bx0))
    return 0


def rectangles(mask: np.ndarray) -> list:
    """Up to T.rects.max rectangles, the first the biggest in the mask (one bay row deep at
    least), each next the biggest left (an aisle and a bay row deep) in the same connected piece
    of the mask - joined to the others by an approach road through it where it does not touch
    them (layout) - while they cover less than T.rects.cover of the mask and the next is at least
    min_share of the first."""
    from scipy import ndimage
    R = T["rects"]
    total = int(mask.sum())
    left = mask.copy()
    out = []
    piece = None                         # the connected piece of the mask the first rectangle is in
    while len(out) < R["max"] and left.any():
        cand = left.copy()
        found = None
        floor = R["min_share"] * (out[0][2] - out[0][0]) * (out[0][3] - out[0][1]) if out else 1
        while True:                      # the biggest one that also touches the rest
            area, x0, y0, x1, y1 = _largest(cand)
            if area < floor:
                break
            r = (x0, y0, x1, y1)
            if min(x1 - x0, y1 - y0) < (MIN_SIDE if out else BAY_D):
                cand[y0:y1, x0:x1] = False
                continue
            if piece is not None and not piece[y0, x0]:
                cand[y0:y1, x0:x1] = False   # another piece of the car park: not reachable inside it
                continue
            found = (area, r)
            break
        if found is None:
            break
        area, r = found
        if out and area < R["min_share"] * (out[0][2] - out[0][0]) * (out[0][3] - out[0][1]):
            break
        out.append(r)
        if piece is None:
            lab, _n = ndimage.label(mask)
            piece = lab == lab[r[1], r[0]]
        left[r[1]:r[3], r[0]:r[2]] = False
        if sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in out) >= R["cover"] * total:
            break
    return out


# ---------------------------------------------------------------- 2. strips

@dataclass
class _Frame:
    """A rectangle in its own frame: l along its aisles (0..L), d across them (0..D)."""
    rect: tuple
    along_x: bool

    @property
    def L(self):
        x0, y0, x1, y1 = self.rect
        return (x1 - x0) if self.along_x else (y1 - y0)

    @property
    def D(self):
        x0, y0, x1, y1 = self.rect
        return (y1 - y0) if self.along_x else (x1 - x0)

    def local(self, x, y):
        x0, y0 = self.rect[:2]
        return (x - x0, y - y0) if self.along_x else (y - y0, x - x0)

    def xy(self, l, d):
        x0, y0 = self.rect[:2]
        return (x0 + l, y0 + d) if self.along_x else (x0 + d, y0 + l)


def _side_of(fr: _Frame, x, y):
    """Where map square (x, y) - on or just outside the rectangle - lies in its frame:
    ("l0" | "l1" | "d0" | "d1", position along that side), or None if not on its edge."""
    l, d = fr.local(x, y)
    L, D = fr.L, fr.D
    if 0 <= d < D and l in (-1, 0):
        return ("l0", d)
    if 0 <= d < D and l in (L - 1, L):
        return ("l1", d)
    if 0 <= l < L and d in (-1, 0):
        return ("d0", l)
    if 0 <= l < L and d in (D - 1, D):
        return ("d1", l)
    return None


def _road_sides(fr: "_Frame", road) -> tuple:
    """(d0, d1): whether a road runs along most of each of the rectangle's long sides, just
    outside it - a row of bays there is reached straight off the road, as an aisle."""
    if road is None:
        return (False, False)
    H, W = road.shape
    out = []
    for d in (-1, fr.D):
        sq = [fr.xy(l, d) for l in range(fr.L)]
        hits = [road[y, x] for x, y in sq if 0 <= x < W and 0 <= y < H]
        out.append(bool(hits) and sum(hits) >= 0.6 * fr.L)
    return tuple(out)


def _solve_strips(frames: list, entrances: list, joins: list, door, supermarket: bool, road=None):
    """One CP-SAT model over all the rectangles; returns per frame a dict of its strips, or None."""
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    W = T["weights"]
    per = []
    objective = []
    for fi, fr in enumerate(frames):
        L, D = fr.L, fr.D
        sa = [m.NewBoolVar(f"a{fi}_{d}") for d in range(max(0, D - AISLE + 1))]
        sb = [m.NewBoolVar(f"b{fi}_{d}") for d in range(max(0, D - BAY_D + 1))]
        g = [m.NewBoolVar(f"g{fi}_{d}") for d in range(D)]
        aisle_at = []
        for d in range(D):
            cover_a = [sa[j] for j in range(max(0, d - AISLE + 1), min(d, len(sa) - 1) + 1)]
            cover_b = [sb[j] for j in range(max(0, d - BAY_D + 1), min(d, len(sb) - 1) + 1)]
            m.Add(sum(cover_a) + sum(cover_b) + g[d] == 1)
            ad = m.NewBoolVar(f"ad{fi}_{d}")
            m.Add(sum(cover_a) == ad)
            aisle_at.append(ad)
        open0, open1 = _road_sides(fr, road)
        for j, b in enumerate(sb):       # a bay row against an aisle on one side, or against a road
            if (j == 0 and open0) or (j == D - BAY_D and open1):
                continue
            nxt = [sa[j + BAY_D]] if j + BAY_D < len(sa) else []
            prv = [sa[j - AISLE]] if j - AISLE >= 0 else []
            if not nxt and not prv:
                m.Add(b == 0)
            else:
                m.AddBoolOr(nxt + prv).OnlyEnforceIf(b)
        n_a = m.NewIntVar(0, D, f"na{fi}")
        n_b = m.NewIntVar(0, D, f"nb{fi}")
        m.Add(n_a == sum(sa))
        m.Add(n_b == sum(sb))
        e0, e1 = m.NewBoolVar(f"e0{fi}"), m.NewBoolVar(f"e1{fi}")
        i0, i1 = m.NewBoolVar(f"i0{fi}"), m.NewBoolVar(f"i1{fi}")
        two = m.NewBoolVar(f"two{fi}")
        m.Add(n_a >= 2).OnlyEnforceIf(two)
        m.Add(n_a <= 1).OnlyEnforceIf(two.Not())
        m.AddBoolOr([e0, e1]).OnlyEnforceIf(two)          # aisles joined up at an end
        # the supermarket's footway along the side nearest the door, and the walkway to it
        walk = 0
        if supermarket and door is not None:
            s = _side_of(fr, *_nearest_edge(fr, door))
            if s and s[0] in ("d0", "d1"):
                for k in range(min(SM["footway"], D)):
                    m.Add(g[k if s[0] == "d0" else D - 1 - k] == 1)
                walk = SM["walkway"]
            elif s:
                m.Add((i0 if s[0] == "l0" else i1) == 1)  # the end towards the door a footway
        usable = m.NewIntVar(0, L, f"u{fi}")
        m.Add(usable == L - AISLE * (e0 + e1) - ISLAND * (i0 + i1) - walk)
        slots = m.NewIntVar(0, L, f"s{fi}")
        m.AddDivisionEquality(slots, usable, BAY_W)
        bays = m.NewIntVar(0, L * D, f"bays{fi}")
        m.AddMultiplicationEquality(bays, [slots, n_b])
        # an island ends every bay row at that end: worth more than the slot it takes
        ends = m.NewIntVar(0, 2 * D, f"ends{fi}")
        n_i = m.NewIntVar(0, 2, f"ni{fi}")
        m.Add(n_i == i0 + i1)
        m.AddMultiplicationEquality(ends, [n_i, n_b])
        objective += [W["bay"] * bays, -W["other_square"] * sum(g), W["island"] * ends]
        # the islands only where there are bays to end
        m.Add(n_b >= 1).OnlyEnforceIf(i0)
        m.Add(n_b >= 1).OnlyEnforceIf(i1)
        per.append(dict(sa=sa, sb=sb, g=g, aisle_at=aisle_at, e=(e0, e1), i=(i0, i1), walk=walk,
                        open=(open0, open1)))

    def opens(fi, x, y):
        """A literal true when map square (x, y) on frame fi's edge opens onto an aisle."""
        fr, v = frames[fi], per[fi]
        s = _side_of(fr, x, y)
        if s is None:
            return None
        side, pos = s
        lit = m.NewBoolVar(f"open{fi}_{x}_{y}")
        if side in ("l0", "l1"):         # an end: an aisle strip in line, or the end aisle
            e = v["e"][0 if side == "l0" else 1]
            m.AddBoolOr([v["aisle_at"][pos], e]).OnlyEnforceIf(lit)
        elif v["open"][0 if side == "d0" else 1]:
            m.Add(lit == 1)              # a side along a road: reached from it all along
        else:                            # a long side: the outer strip an aisle, or into an end aisle
            outer = v["aisle_at"][0 if side == "d0" else fr.D - 1]
            ends = []
            if pos < AISLE:
                ends.append(v["e"][0])
            if pos >= fr.L - AISLE:
                ends.append(v["e"][1])
            m.AddBoolOr([outer] + ends).OnlyEnforceIf(lit)
        return lit

    ins = [lit for x, y in entrances for fi in range(len(frames)) for lit in [opens(fi, x, y)] if lit is not None]
    if ins:
        m.AddBoolOr(ins)
    for fis, (x, y) in joins:            # rectangles joined through their shared edge or an approach road
        for fi in fis:
            lit = opens(fi, x, y)
            if lit is not None:
                m.Add(lit == 1)
    m.Maximize(sum(objective))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = T["seconds"]
    solver.parameters.num_workers = 4
    solver.parameters.random_seed = 0
    status = solver.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    out = []
    for fr, v in zip(frames, per):
        strips = []                      # (kind, d0, depth)
        d = 0
        while d < fr.D:
            if d < len(v["sa"]) and solver.Value(v["sa"][d]):
                strips.append(("aisle", d, AISLE))
                d += AISLE
            elif d < len(v["sb"]) and solver.Value(v["sb"][d]):
                strips.append(("bays", d, BAY_D))
                d += BAY_D
            else:
                strips.append(("other", d, 1))
                d += 1
        out.append(dict(strips=strips, e=tuple(solver.Value(e) for e in v["e"]),
                        i=tuple(solver.Value(i) for i in v["i"]), walk=v["walk"]))
    return out, solver.ObjectiveValue()


def _nearest_edge(fr: _Frame, p):
    """The square on rectangle fr's edge nearest point p (x, y)."""
    x0, y0, x1, y1 = fr.rect
    x = min(max(p[0], x0), x1 - 1)
    y = min(max(p[1], y0), y1 - 1)
    return x, y


# ---------------------------------------------------------------- 3. bays

def _assign(bays: list, door, total_bays: int):
    """A supermarket's bay kinds (CP-SAT): accessible and parent pairs round a hatched space
    nearest the door, trolley shelters spread out, recycling far from the door."""
    from ortools.sat.python import cp_model
    n = len(bays)
    if n == 0 or door is None:
        return
    n_acc = max(SM["accessible_min"], round(SM["accessible_share"] * total_bays))
    n_par = max(SM["parent_min"], round(SM["parent_share"] * total_bays))
    n_acc += n_acc % 2
    n_par += n_par % 2
    n_tro = max(1, total_bays // SM["trolley_every"])
    n_rec = SM["recycling_slots"] if total_bays >= SM["recycling_from"] else 0
    if n_acc * 3 // 2 + n_par * 3 // 2 + n_tro + n_rec > n * 0.6:
        return                           # too small for them: ordinary bays only
    kinds = ["bay", "accessible", "parent", "hatch", "trolley", "recycling"]
    m = cp_model.CpModel()
    x = {(s, k): m.NewBoolVar(f"x{s}{k}") for s in range(n) for k in kinds}
    for s in range(n):
        m.AddExactlyOne(x[s, k] for k in kinds)
    m.Add(sum(x[s, "accessible"] for s in range(n)) == n_acc)
    m.Add(sum(x[s, "parent"] for s in range(n)) == n_par)
    m.Add(sum(x[s, "hatch"] for s in range(n)) == n_acc // 2 + n_par // 2)
    m.Add(sum(x[s, "trolley"] for s in range(n)) == n_tro)
    m.Add(sum(x[s, "recycling"] for s in range(n)) == n_rec)
    # neighbours along a row: same row strip, next slot
    nb = {s: [] for s in range(n)}
    key = {s: (bays[s].aisle, bays[s].y if bays[s].aisle in "NS" else bays[s].x) for s in range(n)}
    for s in range(n):
        for t in range(n):
            if s != t and key[s] == key[t]:
                a, b = bays[s], bays[t]
                if (a.aisle in "NS" and abs(a.x - b.x) == BAY_W) or (a.aisle in "EW" and abs(a.y - b.y) == BAY_W):
                    nb[s].append(t)
    # a hatch belongs to the pair either side of it: both accessible or both parent and child
    hk = {(s, p): m.NewBoolVar(f"h{s}{p}") for s in range(n) for p in ("accessible", "parent")}
    for s in range(n):
        m.Add(hk[s, "accessible"] + hk[s, "parent"] == x[s, "hatch"])
        for pair in ("accessible", "parent"):
            if len(nb[s]) == 2:
                m.Add(x[nb[s][0], pair] + x[nb[s][1], pair] == 2).OnlyEnforceIf(hk[s, pair])
            else:
                m.Add(hk[s, pair] == 0)
            # every such bay beside a hatch of its own kind
            if nb[s]:
                m.AddBoolOr([hk[t, pair] for t in nb[s]]).OnlyEnforceIf(x[s, pair])
            else:
                m.Add(x[s, pair] == 0)
    for s in range(n):
        for t in nb[s]:                  # trolley shelters not beside another, nor beside a door bay
            m.Add(x[s, "trolley"] + x[t, "trolley"] <= 1)
            m.Add(x[s, "trolley"] + x[t, "accessible"] + x[t, "parent"] <= 1)
    # recycling slots side by side in one row
    if n_rec:
        for s in range(n):
            m.Add(sum(x[t, "recycling"] for t in nb[s]) >= 1).OnlyEnforceIf(x[s, "recycling"])
    dist = [abs(b.x + b.w / 2 - door[0]) + abs(b.y + b.h / 2 - door[1]) for b in bays]
    far = max(dist) + 1
    # spread: trolley shelters far from each other ~ far from the door rows and from each other's rows
    rows = sorted({key[s] for s in range(n)})
    for r in rows:
        mine = [s for s in range(n) if key[s] == r]
        m.Add(sum(x[s, "trolley"] for s in mine) <= max(1, len(mine) // 10))
    m.Minimize(sum(int(10 * dist[s]) * x[s, "accessible"] + int(5 * dist[s]) * x[s, "parent"]
                   + int(4 * dist[s]) * x[s, "hatch"] + int(3 * (far - dist[s])) * x[s, "recycling"]
                   + int(abs(dist[s] - far / 2)) * x[s, "trolley"] for s in range(n)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = T["seconds"]
    solver.parameters.num_workers = 4
    solver.parameters.random_seed = 0
    if solver.Solve(m) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return
    for s in range(n):
        for k in kinds:
            if solver.Value(x[s, k]):
                bays[s].kind = k


# ---------------------------------------------------------------- the plan

def layout(lot: Lot) -> Plan | None:
    """The car park's plan, or None when no rectangle of it can take a bay row and its aisle.

    Tried in order (LOG 2026-11-13): as drawn; a supermarket's without its footway forced along
    the side towards the door (an entrance on that side left no layout: Sainsbury's east car
    park); a lot too narrow for a two-way aisle with a one-way one (T.narrow_aisles)."""
    global AISLE
    plan = _layout(lot)
    if plan is None and lot.supermarket:
        plan = _layout(lot, footway=False)
    if plan is None:
        for narrow in T["narrow_aisles"]:
            AISLE = narrow
            try:
                plan = _layout(lot, footway=False)
            finally:
                AISLE = T["aisle"]
            if plan is not None:
                plan.note += f", one-way aisle {narrow}"
                break
    return plan


def _join_entrances(plan: Plan, lot: Lot, mask) -> None:
    """Every way in reaches an aisle (LOG 2026-11-13). The strips' model needs only one entrance
    served; at another the left-over squares became footway or grass, and an OSM lane in from
    the street ended at them (Turk Street: 24 of Alton's 47 car parks had no tarmac way to a
    street). From each entrance off the aisles: the shortest way over the car park's own squares
    that are not bays to an aisle, AISLE wide (clipped), made tarmac; what stood on it goes."""
    from collections import deque
    H, W = mask.shape
    bay = np.zeros((H, W), bool)
    for b in plan.bays:
        bay[b.y:b.y + b.h, b.x:b.x + b.w] = True
    aisle = (plan.squares == TARMAC) & ~bay
    if not aisle.any():
        return
    passable = mask & ~bay & (plan.squares != NONE)
    made = set()
    for ex, ey in lot.entrances:
        if not (0 <= ex < W and 0 <= ey < H) or aisle[ey, ex] or not passable[ey, ex]:
            continue
        prev = {(ex, ey): None}
        q = deque([(ex, ey)])
        end = None
        while q:
            x, y = q.popleft()
            if aisle[y, x]:
                end = (x, y)
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (x + dx, y + dy)
                if 0 <= n[0] < W and 0 <= n[1] < H and n not in prev and passable[n[1], n[0]]:
                    prev[n] = (x, y)
                    q.append(n)
        if end is None:
            continue
        p = prev[end]
        half = AISLE // 2
        while p is not None:
            x, y = p
            for dx in range(-half, AISLE - half):
                for dy in range(-half, AISLE - half):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < W and 0 <= ny < H and passable[ny, nx] and plan.squares[ny, nx] != TARMAC:
                        plan.squares[ny, nx] = TARMAC
                        made.add((nx, ny))
            p = prev[p]
    if made:
        plan.objects = [o for o in plan.objects if (o[1], o[2]) not in made]


def _layout(lot: Lot, footway: bool = True) -> Plan | None:
    """layout() once, at the module's AISLE; `footway` False: a supermarket's footway not forced."""
    mask = lot.mask.astype(bool)
    rects = rectangles(mask)
    if not rects:
        return None
    joins, links = [], set()
    for b in range(1, len(rects)):
        touch = [a for a in range(b) if _touching(rects[a], rects[b]) >= T["rects"]["join"]]
        if touch:
            joins.append(((touch[0], b), _join_square(rects[touch[0]], rects[b])))
            continue
        got = _link(mask, rects, b)
        if got is None:
            continue
        squares, (a, sa), sb = got
        links |= squares
        joins.append(((a,), sa))
        joins.append(((b,), sb))
    # a way in that lands on the scrapped ground drives across it to the nearest rectangle
    entrances, approach = [], set()
    for e in lot.entrances:
        got = _approach(mask, rects, e)
        if got:
            squares, arrival = got
            approach |= squares
            entrances.append(arrival)
    best = None
    for variant in _orientations(rects):
        frames = [_Frame(r, ax) for r, ax in zip(rects, variant)]
        got = _solve_strips(frames, entrances, joins, lot.door, lot.supermarket and footway, lot.road)
        if got is None:
            continue
        strips, score = got
        score += sum(T["weights"]["long_axis"] for fr in frames if fr.L >= fr.D)
        if best is None or score > best[0]:
            best = (score, frames, strips)
    if best is None:
        return None
    _score, frames, strips = best
    plan = _draw(lot, mask, frames, strips)
    if not plan.bays:
        return None
    for x, y in approach | links:
        if plan.squares[y, x] == LEFT:
            plan.squares[y, x] = TARMAC
    _join_entrances(plan, lot, mask)
    return plan


def _link(mask, rects, b):
    """An approach road from rectangle b to the nearest rectangle before it, through the mask:
    (its squares, (that rectangle, the square it arrives at), the square it leaves b from); None
    when there is no way."""
    x0, y0, x1, y1 = rects[b]
    edge = [(x, y) for x in range(x0, x1) for y in (y0, y1 - 1)] + \
        [(x, y) for y in range(y0, y1) for x in (x0, x1 - 1)]
    best = None
    for a in range(b):
        ax0, ay0, ax1, ay1 = rects[a]
        cx, cy = (ax0 + ax1) / 2, (ay0 + ay1) / 2
        start = min(edge, key=lambda p: abs(p[0] - cx) + abs(p[1] - cy))
        # leave b from its edge square nearest a: step out of b first so the search crosses the mask
        got = _approach(mask & ~_box(mask.shape, rects[b]), [rects[a]], _step_out(mask, rects[b], start))
        if got is None:
            continue
        squares, arrival = got
        if best is None or len(squares) < len(best[0]):
            best = (squares, (a, arrival), start)
    return best


def _box(shape, r):
    out = np.zeros(shape, bool)
    out[r[1]:r[3], r[0]:r[2]] = True
    return out


def _step_out(mask, r, p):
    """The mask square just outside rectangle r next to its edge square p (or p itself)."""
    x0, y0, x1, y1 = r
    x, y = p
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nx, ny = x + dx, y + dy
        if not (x0 <= nx < x1 and y0 <= ny < y1) and 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] \
                and mask[ny, nx]:
            return nx, ny
    return p


def _approach(mask, rects, e):
    """(squares, arrival): the way from entrance square e across the mask to the nearest square
    of a rectangle, AISLE wide (clipped to the mask), and the rectangle square it arrives at; the
    entrance itself when it is on a rectangle already; None when no rectangle can be reached."""
    from collections import deque
    H, W = mask.shape
    inside = np.zeros_like(mask)
    for x0, y0, x1, y1 in rects:
        inside[y0:y1, x0:x1] = True
    ex, ey = e
    if not (0 <= ex < W and 0 <= ey < H):
        return None
    if inside[ey, ex]:
        return set(), (ex, ey)
    prev = {(ex, ey): None}
    q = deque([(ex, ey)])
    end = None
    while q:
        x, y = q.popleft()
        if inside[y, x]:
            end = (x, y)
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (x + dx, y + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and n not in prev and mask[n[1], n[0]]:
                prev[n] = (x, y)
                q.append(n)
    if end is None:
        return None
    path, p = [], prev[end]
    while p is not None:
        path.append(p)
        p = prev[p]
    half = AISLE // 2
    squares = {(x + dx, y + dy) for x, y in path for dx in range(-half, AISLE - half)
               for dy in range(-half, AISLE - half)
               if 0 <= x + dx < W and 0 <= y + dy < H and mask[y + dy, x + dx] and not inside[y + dy, x + dx]}
    return squares, end


def _orientations(rects):
    """Each rectangle's aisles along its long side; a near-square one tried both ways."""
    opts = []
    for x0, y0, x1, y1 in rects:
        w, h = x1 - x0, y1 - y0
        long_x = w >= h
        opts.append([long_x, not long_x] if max(w, h) < 1.25 * min(w, h) else [long_x])
    out = [[]]
    for o in opts:
        out = [v + [c] for v in out for c in o]
    return out


def _join_square(a, b):
    """A square of rectangle a in the middle of its shared edge with b."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    if ax1 == bx0:
        return ax1 - 1, (max(ay0, by0) + min(ay1, by1)) // 2
    if bx1 == ax0:
        return ax0, (max(ay0, by0) + min(ay1, by1)) // 2
    if ay1 == by0:
        return (max(ax0, bx0) + min(ax1, bx1)) // 2, ay1 - 1
    return (max(ax0, bx0) + min(ax1, bx1)) // 2, ay0


def _draw(lot: Lot, mask, frames, strips) -> Plan:
    H, W = mask.shape
    sq = np.where(mask, LEFT, NONE).astype(np.int8)
    bays, zebra, objects = [], [], []
    for fr, st in zip(frames, strips):
        L, D = fr.L, fr.D
        e0, e1 = st["e"]
        i0, i1 = st["i"]
        l_lo = AISLE * e0 + ISLAND * i0
        l_hi = L - AISLE * e1 - ISLAND * i1
        walk_l = None
        if st["walk"] and lot.door is not None:
            wl, _wd = fr.local(*_nearest_edge(fr, lot.door))
            walk_l = min(max(wl - st["walk"] // 2, l_lo), max(l_lo, l_hi - st["walk"]))
        for l in range(L):
            for d in range(D):
                x, y = fr.xy(l, d)
                sq[y, x] = TARMAC
        for kind, d0, depth in st["strips"]:
            if kind == "other":
                near_door = lot.supermarket and lot.door is not None and _towards(fr, d0, lot.door)
                # a planted strip stops at the end aisles, which drive across it; the footway runs on
                span = range(L) if near_door else range(AISLE * e0, L - AISLE * e1)
                for l in span:
                    x, y = fr.xy(l, d0)
                    sq[y, x] = FOOTWAY if near_door else ISLAND_SQ
                continue
            if kind == "bays":
                aisle_side = _bay_aisle(fr, st["strips"], d0)
                segs = [(l_lo, l_hi)] if walk_l is None else [(l_lo, walk_l), (walk_l + st["walk"], l_hi)]
                for a, b in segs:
                    for l in range(a, b - BAY_W + 1, BAY_W):
                        x, y = fr.xy(l, d0)
                        if fr.along_x:
                            bays.append(Bay(x, y, BAY_W, BAY_D, aisle_side))
                        else:
                            bays.append(Bay(x, y, BAY_D, BAY_W, aisle_side))
                # islands at the row's ends, a tree on each
                for on, lo in ((i0, l_lo - ISLAND), (i1, l_hi)):
                    if on:
                        for l in range(lo, lo + ISLAND):
                            for d in range(d0, d0 + BAY_D):
                                x, y = fr.xy(l, d)
                                sq[y, x] = ISLAND_SQ
                        objects.append(("tree", *fr.xy(lo + ISLAND // 2, d0 + BAY_D // 2), None))
                        objects.append(("lamp", *fr.xy(lo, d0 + (0 if aisle_side in "NW" else BAY_D - 1)), aisle_side))
            if walk_l is not None:
                for l in range(walk_l, walk_l + st["walk"]):
                    for d in range(d0, d0 + depth):
                        x, y = fr.xy(l, d)
                        if kind == "aisle":
                            zebra.append((x, y, "EW" if fr.along_x else "NS"))
                        else:
                            sq[y, x] = FOOTWAY
    total = len(bays)
    if lot.supermarket:
        _assign(bays, lot.door, total)
        if lot.door is not None:
            # the trolley park on the footway beside the door, along it
            foot = {(int(x), int(y)) for y, x in zip(*np.nonzero(sq == FOOTWAY))}
            spots = sorted(foot, key=lambda p: (abs(p[0] - lot.door[0]) + abs(p[1] - lot.door[1]), p))
            spots = [p for p in spots if abs(p[0] - lot.door[0]) + abs(p[1] - lot.door[1]) >= 2]
            for x, y in spots[:SM["trolley_park"]]:
                objects.append(("trolley_park", x, y, None))
    elif lot.pay and total >= T["pay_machine_from"] and lot.entrances:
        objects.append(("pay_machine", *_spot_near(sq, lot.entrances[0], (ISLAND_SQ, LEFT, FOOTWAY)), None))
    return Plan(rects=[fr.rect for fr in frames], squares=sq, bays=bays, zebra=zebra, objects=objects,
                note=f"{len(frames)} rect(s), {total} bays")


def _towards(fr: _Frame, d, door) -> bool:
    """Whether depth row d of frame fr is on the side towards the door."""
    _l, dd = fr.local(*door)
    return (dd < 0 and d < fr.D // 2) or (dd >= fr.D and d >= fr.D // 2)


def _bay_aisle(fr: _Frame, strips, d0) -> str:
    """The side of a bay row its aisle (or the road it is reached from) is on (N S E W on the map)."""
    after = any(k == "aisle" and s == d0 + BAY_D for k, s, _ in strips) or \
        (d0 + BAY_D == fr.D and not any(k == "aisle" and s + AISLE == d0 for k, s, _ in strips))
    if fr.along_x:
        return "S" if after else "N"
    return "E" if after else "W"


def _spot_near(sq, p, kinds):
    ys, xs = np.nonzero(np.isin(sq, kinds))
    if len(xs) == 0:
        return p
    i = int(np.argmin(np.abs(xs - p[0]) + np.abs(ys - p[1])))
    return int(xs[i]), int(ys[i])


def shape_key(lot: Lot) -> str:
    """A cache key for a lot (its mask, entrances, door and kind), and this module's code and
    tables: a change to either lays every car park out again."""
    h = hashlib.sha1()
    h.update(open(__file__, "rb").read())
    h.update(np.packbits(lot.mask.astype(bool)).tobytes())
    if lot.road is not None:
        h.update(np.packbits(lot.road.astype(bool)).tobytes())
    h.update(json.dumps([lot.mask.shape, sorted(lot.entrances), lot.door, lot.supermarket, lot.pay,
                         T]).encode())
    return h.hexdigest()


# ---------------------------------------------------------------- demo pictures

COLOURS = {NONE: (40, 40, 40), TARMAC: (90, 90, 95), FOOTWAY: (175, 170, 160), ISLAND_SQ: (70, 120, 50),
           LEFT: (95, 150, 70)}
BAY_COLOURS = {"bay": (235, 235, 235), "accessible": (60, 110, 220), "parent": (230, 120, 200),
               "hatch": (250, 210, 60), "trolley": (230, 60, 40), "recycling": (60, 170, 90)}


def picture(plan: Plan, lot: Lot, path: str, scale: int = 8):
    from PIL import Image, ImageDraw
    H, W = plan.squares.shape
    img = Image.new("RGB", (W * scale, H * scale))
    d = ImageDraw.Draw(img)
    for y in range(H):
        for x in range(W):
            d.rectangle([x * scale, y * scale, (x + 1) * scale - 1, (y + 1) * scale - 1],
                        fill=COLOURS[int(plan.squares[y, x])])
    for x, y, _ax in plan.zebra:
        if (x + y) % 2 == 0:
            d.rectangle([x * scale, y * scale, (x + 1) * scale - 1, (y + 1) * scale - 1], fill=(245, 245, 245))
    for b in plan.bays:
        d.rectangle([b.x * scale, b.y * scale, (b.x + b.w) * scale - 1, (b.y + b.h) * scale - 1],
                    outline=BAY_COLOURS[b.kind], width=2 if b.kind == "bay" else 4)
    marks = {"tree": (20, 90, 20), "lamp": (255, 200, 0), "pay_machine": (0, 200, 255),
             "trolley_park": (255, 90, 0)}
    for kind, x, y, _f in plan.objects:
        d.ellipse([x * scale + 1, y * scale + 1, (x + 1) * scale - 2, (y + 1) * scale - 2], fill=marks[kind])
    for x, y in lot.entrances:
        d.rectangle([x * scale, y * scale, (x + 1) * scale - 1, (y + 1) * scale - 1], outline=(255, 0, 0), width=3)
    if lot.door:
        x, y = lot.door
        d.rectangle([x * scale, y * scale, (x + 1) * scale - 1, (y + 1) * scale - 1], fill=(255, 0, 255))
    img.save(path)


def _demo(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    cases = {}
    m = np.zeros((40, 60), bool)
    m[2:38, 2:58] = True
    cases["rectangle_public"] = Lot(m, entrances=[(2, 20)], pay=True)
    m = np.zeros((60, 70), bool)
    m[2:30, 2:68] = True
    m[30:58, 2:34] = True
    cases["l_shape"] = Lot(m, entrances=[(67, 15)])
    yy, xx = np.mgrid[0:60, 0:80]
    m = ((xx - 40) / 38) ** 2 + ((yy - 30) / 28) ** 2 <= 1
    cases["oval"] = Lot(m, entrances=[(2, 30)])
    m = np.zeros((70, 90), bool)
    m[4:66, 2:88] = True
    cases["supermarket"] = Lot(m, entrances=[(2, 40)], door=(45, 2), supermarket=True)
    for name, lot in cases.items():
        plan = layout(lot)
        if plan is None:
            print(name, "no layout")
            continue
        p = os.path.join(out_dir, f"{name}.png")
        picture(plan, lot, p)
        kinds = {}
        for b in plan.bays:
            kinds[b.kind] = kinds.get(b.kind, 0) + 1
        print(name, plan.note, kinds, "->", p)


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        _demo(args[0] if args else os.path.join(HERE, "..", "..", "out", "car_parks_demo"))
