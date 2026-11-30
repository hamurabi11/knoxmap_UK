"""KnoxMap UK H1 (BACKLOG H "Human touches", first batch, 2026-11-17): the small things at a
house's front, laid in Build after the front paths and the doorsteps (doorsteps_uk.py).

The user's rule for H: the small, deliberate clutter vanilla's map-makers place by hand - in
clusters with room between, not a little of everything everywhere. So each street stretch has its
own keenness (most streets quiet, a few house-proud: STREET_KEEN), a house takes at most MAX_KINDS
of the kinds below, every draw is a hash of the house's file (a rebuild gives the same), and rates
are low (SHARES, by the style's period: PERIODS).

At each home's front door the camera sees (an east or south front: doorsteps_uk's door and front
path), as loose tiles into Build's `lights` list (x, y, level, layer, tile):

- a doormat on the doorstep: a coir mat on the top step (doorsteps_uk_02 0-7), vanilla's door mat
  (floors_rugs_01_56-59) where there are no steps;
- one or two pots by the door: on the top step's near corner where no boot scraper stands
  (doorsteps_uk_02 8-23), else on the ground either side of the door against the wall (24-31);
- the bin, as the back gardens' of 1990-91 (Building_types gardens/dress.py BINS, its green
  recycling bin left out: the map is 1993) - a galvanised dustbin or a charcoal wheelie bin
  (garden_uk_01 4, 8-11; FRONT_BINS), against the front wall away from the door; on one
  street stretch a map ("bin day", BIN_DAY_*) out at the front edge of the garden instead, inside
  the plot by the gate - never on the pavement or the road (user rule: `put` refuses a street square);
- a bicycle leaning on the front wall, rarely (doorsteps_uk_02 36-39).

Nothing goes on a street square (the pavement, a road, a drive's tarmac: the ground bitmap's
street colours, and plots2's street mask where there is one), on a fence's square, on the front
path (a bin or a bicycle on no path's paving at all) or outside the house's own plot (plots2's labels). The gate piers' ornaments (a stone ball or
lion on some old houses' railing gates: doorsteps_uk_02 40-42) are laid by fences.py (pier_tile).
"""
from __future__ import annotations

import json
import os
import zlib
from collections import deque

from generator import pz_colors as C

from .bitmaps import read_rgb, same_colour

SHEET = "doorsteps_uk_02"
HOME_KINDS = ("house",)                      # (flats: a bin store, no doorstep of one's own)
VANILLA_MATS = tuple(f"floors_rugs_01_{k}" for k in (56, 57, 58, 59))
BINS = {"dustbin": {d: "garden_uk_01_4" for d in "SENW"},             # galvanised: one sprite, round
        "black": {d: f"garden_uk_01_{8 + i}" for i, d in enumerate("SENW")}}
# A home's one bin at the front, 1990-93: gardens/dress.py BINS' shares (dustbin 55, grey 35) without
# its green (no recycling bins yet), the same on bin day.
FRONT_BINS = {"dustbin": 55 / 90, "black": 35 / 90}
MAT_STEP, POT_STEP, POT_SIDE, BIKE = 0, 8, 24, 36
RISERS = {"stone1": 1, "stone2": 2, "stone3": 3, "quarry1": 1, "quarry2": 2, "concrete1": 1}

# The style's period, by its name's start (first match); None: no front clutter (flats, shops,
# barns). A listed kit style ("uk_<wall>__...") is old.
PERIODS = (("uk_flats", None), ("uk_superstore", None), ("uk_unit", None), ("uk_barn", None),
           ("uk_shed", None), ("uk_garage", None), ("uk_exchange", None), ("granary", None),
           ("uk_georgian", "old"), ("uk_vern", "old"), ("uk_town_cottage", "old"),
           ("uk_victorian", "old"), ("uk_edwardian", "old"),
           ("uk_interwar", "interwar"), ("uk_council_iw", "interwar"), ("uk_bungalow_iw", "interwar"),
           ("uk_postwar", "postwar"), ("uk_council_pw", "postwar"), ("uk_bungalow_pw", "postwar"),
           ("uk_estate", "modern"), ("uk_terrace_", "modern"), ("uk_council_70s", "modern"),
           ("uk_social", "modern"), ("uk_bungalow_70s", "modern"))
# Each kind's share of homes on an ordinary stretch (keenness 1), by period. Bins in front: the
# terraces with no side way (`terrace`), else the homes that keep them at the side.
SHARES = {
    "mat": {"old": 0.22, "interwar": 0.20, "postwar": 0.16, "modern": 0.20},
    "pots": {"old": 0.18, "interwar": 0.16, "postwar": 0.10, "modern": 0.12},
    "bins": {"old": 0.15, "interwar": 0.12, "postwar": 0.12, "modern": 0.18},
    "bins_terrace": {"old": 0.55, "interwar": 0.45, "postwar": 0.40, "modern": 0.40},
    "bike": {"old": 0.02, "interwar": 0.03, "postwar": 0.04, "modern": 0.05},
}
KEENED = ("mat", "pots", "bins")             # the kinds a stretch's keenness scales (a bike: anyone)
STREET_KEEN = ((0.50, 0.3), (0.35, 1.0), (0.15, 2.4))     # (share of stretches, keenness)
STRETCH = 40                 # squares along a street: one stretch (its homes facing one way)
MAX_KINDS = 2                # kinds of thing at one front, at most
POT_PAIR = 0.45              # a pot either side of the door, where both fit
POT_STEP_TOO = 0.35          # a pot on the step and one beside the door
BIN_DAY_MIN_HOMES = 4        # a stretch with this many homes or more can be bin day's
BIN_DAY_OUT = 0.85           # its homes with their bins out
PATH_MAX = 40
ORNAMENT_SHARE = 0.30        # railing gates whose piers carry an ornament (fences.pier_tile)
ORNAMENTS = (("ball", 0.65), ("lion", 0.35))
RAILING_PIER = "walls_garden_uk_02_5"


def u(*key) -> float:
    """A draw in [0, 1) from a hash of `key`: the same on every rebuild."""
    return (zlib.crc32(":".join(map(str, key)).encode()) % 100000) / 100000


def period_of(style: str | None) -> str | None:
    s = style or ""
    if "__" in s and s.startswith("uk_"):
        return "old"
    for pre, per in PERIODS:
        if s.startswith(pre):
            return per
    return None


def keenness(key) -> float:
    v, acc = u("keen", *key), 0.0
    for share, k in STREET_KEEN:
        acc += share
        if v < acc:
            return k
    return STREET_KEEN[-1][1]


def pier_tile(x: int, y: int, west: bool) -> str:
    """The pier for a railing gate whose gate square is (x, y) (`west`: the gate on a west edge,
    its street east or west): the plain pier, or one with a stone ball or a lion on its cap
    (doorsteps_uk_02 40-42) at ORNAMENT_SHARE of the gates. Both piers of a gate alike."""
    if u("pier", x, y) >= ORNAMENT_SHARE:
        return RAILING_PIER
    lion = u("pier_kind", x, y) >= ORNAMENTS[0][1]
    return f"{SHEET}_{(41 + bool(west)) if lion else 40:03d}"


def _fence_squares(out_dir: str, map_name: str) -> set:
    """The squares a boundary piece stands on (a line along tile edges: its piece on the square
    whose north or west edge it is), from fences.geojson's tile lines; both squares where a line
    leaves the edges."""
    path = os.path.join(out_dir, f"{map_name}_fences.geojson")
    out: set = set()
    if not os.path.exists(path):
        return out
    try:
        with open(path, encoding="utf-8") as f:
            feats = json.load(f).get("features", [])
    except (OSError, ValueError):
        return out
    for ft in feats:
        pts = (ft.get("properties") or {}).get("tiles")
        if not pts:
            continue
        pts = json.loads(pts) if isinstance(pts, str) else pts
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if y0 == y1 and float(y0).is_integer():
                out.update((int(x), int(y0)) for x in range(int(min(x0, x1)), int(-(-max(x0, x1) // 1))))
            elif x0 == x1 and float(x0).is_integer():
                out.update((int(x0), int(y)) for y in range(int(min(y0, y1)), int(-(-max(y0, y1) // 1))))
            else:
                n = max(1, int(2 * max(abs(x1 - x0), abs(y1 - y0))))
                for k in range(n + 1):
                    fx, fy = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
                    out.update({(int(fx), int(fy)), (int(fx) - 1, int(fy)), (int(fx), int(fy) - 1)})
    return out


def street_mask(out_dir: str, map_name: str, ground):
    """Every square that is street: the pavement, a road, tarmac, a pothole (the ground bitmap),
    and plots2's street mask where the map has one."""
    import numpy as np
    street = same_colour(ground, C.PALE_CONCRETE)
    for c in (C.DARK_ASPHALT, C.MEDIUM_ASPHALT, C.LIGHT_ASPHALT, C.DARKEST_ASPHALT,
              C.DARK_POTHOLE, C.LIGHT_POTHOLE):
        street |= same_colour(ground, c)
    plot = None
    p = os.path.join(out_dir, f"{map_name}_plots.npz")
    if os.path.exists(p):
        with np.load(p) as z:
            if "street" in z and z["street"].shape == street.shape:
                street |= z["street"].astype(bool)
            if "plot" in z and z["plot"].shape == street.shape:
                plot = np.array(z["plot"])
    return street, plot


def place(out_dir: str, map_name: str, bdir: str, occupied, rows: list, lights: list) -> dict:
    """The front things for the homes in `rows`, into `lights`; what was laid, counted."""
    from .doorsteps_uk import _busy, spec_of
    from .yards_uk import _outside_doors
    counts = {"homes": 0, "mats": 0, "pots": 0, "bins": 0, "bin_day": 0, "bikes": 0, "refused_street": 0}
    want = [r for r in rows if r.get("kind") in HOME_KINDS and not int(r.get("landmark") or 0)
            and period_of(r.get("style"))]
    bmp = os.path.join(out_dir, f"{map_name}.bmp")
    if not want or not os.path.exists(bmp):
        return counts
    ground = read_rgb(bmp)
    H, W = ground.shape[:2]
    slabs = same_colour(ground, C.PAVING_STONE)
    street, plot = street_mask(out_dir, map_name, ground)
    fenced = _fence_squares(out_dir, map_name)
    occ = occupied
    used = {(t[0], t[1]) for t in lights if t[3] != "WallFurniture"}     # (a lamp on the wall: room under it)

    def ok(x, y):
        return 0 <= x < W and 0 <= y < H

    def walk(sx, sy):
        """doorsteps_uk's walk: the front path from the door's square to the street."""
        prev = {(sx, sy): None}
        q = deque([((sx, sy), 0)])
        while q:
            (x, y), n = q.popleft()
            for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                nx, ny = x + dx, y + dy
                if not ok(nx, ny) or (nx, ny) in prev or occ[ny, nx]:
                    continue
                if street[ny, nx]:
                    run, at = [], (x, y)
                    while at is not None:
                        run.append(at)
                        at = prev[at]
                    return run[::-1], (nx, ny)
                if slabs[ny, nx] and n < PATH_MAX:
                    prev[(nx, ny)] = (x, y)
                    q.append(((nx, ny), n + 1))
        return None, None

    def put(x, y, layer, tile):
        """The one way in: never on a street square (user rule), counted if it was asked."""
        if not ok(x, y) or street[y, x] or occ[y, x]:
            counts["refused_street"] += 1
            return False
        lights.append((x, y, 0, layer, tile))
        used.add((x, y))
        return True

    # ---- each home's door, path and stretch
    homes = []
    for row in want:
        bx, by = int(row["tile_x"]), int(row["tile_y"])
        bw, bh = int(row["width"]), int(row["height"])
        tbx = os.path.join(bdir, row["file"])
        best = None
        for ox, oy, ix, iy in _outside_doors(tbx):
            dx, dy = ox - ix, oy - iy
            if (dx, dy) not in ((1, 0), (0, 1)):
                continue
            sx, sy = bx + ox, by + oy
            if not ok(sx, sy) or occ[sy, sx] or street[sy, sx] or not slabs[sy, sx]:
                continue
            run, end = walk(sx, sy)
            if run is not None and (best is None or len(run) < len(best[0])):
                best = (run, end, (sx, sy), (dx, dy), (ox, oy))
        if best is None:
            continue
        run, end, door, d, o = best
        key = ("E", end[0] // 6, end[1] // STRETCH) if d[0] else ("S", end[1] // 6, end[0] // STRETCH)
        homes.append(dict(row=row, run=run, end=end, door=door, d=d, o=o, key=key, box=(bx, by, bw, bh),
                          tbx=tbx, period=period_of(row.get("style")), spec=spec_of(row.get("doorstep") or "")))
    stretches: dict = {}
    for h in homes:
        stretches.setdefault(h["key"], []).append(h)
    big = [k for k, hs in stretches.items() if len(hs) >= BIN_DAY_MIN_HOMES]
    bin_day = min(big, key=lambda k: u("binday", map_name, *k)) if big else None

    for h in homes:
        row, (sx, sy), (dx, dy) = h["row"], h["door"], h["d"]
        name, per, spec = row["file"], h["period"], h["spec"]
        bx, by, bw, bh = h["box"]
        px, py = (0, 1) if dx else (1, 0)                  # along the wall
        side = 0 if dx else 1
        facing = "E" if dx else "S"
        own = plot[sy, sx] if plot is not None else 0
        run = set(h["run"])
        busy = _busy(h["tbx"])
        lo, hi = (by, by + bh) if dx else (bx, bx + bw)     # the house's span along its front

        def free(x, y):
            return (ok(x, y) and not occ[y, x] and not street[y, x] and (x, y) not in fenced
                    and (x, y) not in used and (x, y) not in run
                    and (not own or plot[y, x] == own)
                    and lo <= (y if dx else x) < hi)

        def against_wall(x, y):
            if not (ok(x - dx, y - dy) and occ[y - dy, x - dx]):
                return False
            lx, ly = x - bx, y - by
            return (lx, ly) not in busy and (lx - dx, ly - dy) not in busy

        # a terrace's middle house (no side way round to the back): its neighbours either side
        sides = (((bx - 1, by + bh // 2), (bx + bw, by + bh // 2)) if dy
                 else ((bx + bw // 2, by - 1), (bx + bw // 2, by + bh)))
        terrace = all(ok(x, y) and occ[y, x] for x, y in sides)
        keen = keenness(h["key"])
        out_today = h["key"] == bin_day and u("out", name) < BIN_DAY_OUT
        kinds = []
        for kind in ("bins", "mat", "pots", "bike"):
            share = SHARES["bins_terrace" if kind == "bins" and terrace else kind][per]
            if kind in KEENED:
                share *= keen
            if (kind == "bins" and out_today) or u(kind, name) < share:
                kinds.append(kind)
        kinds.sort(key=lambda k: (k != "bins" or not out_today, u("order", k, name)))
        kinds = kinds[:MAX_KINDS]
        laid = False
        step_h = RISERS.get(spec.get("steps"), 0) if isinstance(spec.get("steps"), str) else 0
        for kind in kinds:
            if kind == "mat":
                tile = (f"{SHEET}_{MAT_STEP + 2 * step_h + side:03d}" if step_h
                        else VANILLA_MATS[int(u("matv", name) * len(VANILLA_MATS))])
                if (sx, sy) not in {(t[0], t[1]) for t in lights if t[3] == "Furniture4"}:
                    lights.append((sx, sy, 0, "Furniture4", tile))      # (the door's own square: on the path)
                    counts["mats"] += 1
                    laid = True
            elif kind == "pots":
                k = int(u("potk", name) * 2)
                n = 0
                if step_h and not spec.get("scraper"):
                    lights.append((sx, sy, 0, "WallFurniture2", f"{SHEET}_{POT_STEP + 8 * k + 2 * step_h + side:03d}"))
                    n += 1
                if n == 0 or u("pot_too", name) < POT_STEP_TOO:
                    spots = [(sx + s * px, sy + s * py, hand) for s, hand in ((-1, 0), (1, 1))]
                    spots = [p for p in spots if free(p[0], p[1]) and against_wall(p[0], p[1])]
                    if n == 0 and len(spots) == 2 and u("pair", name) >= POT_PAIR:
                        spots = spots[:1] if u("pot_hand", name) < 0.5 else spots[1:]
                    elif n:
                        spots = [p for p in spots if p[2] == 1]   # the other side of the door from the step's

                    for x, y, hand in spots:
                        n += put(x, y, "Furniture4", f"{SHEET}_{POT_SIDE + 4 * k + 2 * hand + side:03d}")
                counts["pots"] += n
                laid |= n > 0
            elif kind == "bins":
                which, v, acc = "black", u("bin", name), 0.0
                for b, share in FRONT_BINS.items():
                    acc += share
                    if v < acc:
                        which = b
                        break
                if out_today:
                    # at the front edge of the garden: the squares next to the street, nearest the gate
                    ex, ey = h["run"][-1]
                    edge = [(x, y) for x, y in
                            ((ex + s * px, ey + s * py) for s in (1, -1, 2, -2, 3, -3))
                            if free(x, y) and not slabs[y, x] and ok(x + dx, y + dy) and street[y + dy, x + dx]]
                else:
                    # against the front wall, away from the door (the door's squares kept for pots)
                    edge = [(x, y) for x, y in ((sx + s * px, sy + s * py) for s in range(-8, 9) if abs(s) >= 2)
                            if free(x, y) and not slabs[y, x] and against_wall(x, y)]
                    edge.sort(key=lambda p: -abs((p[0] - sx) + (p[1] - sy)))
                if not edge:
                    continue
                x, y = edge[0]
                n = put(x, y, "Furniture4", BINS[which][facing])
                counts["bins"] += n
                counts["bin_day"] += n if out_today else 0
                laid |= n > 0
            elif kind == "bike":
                spots = [(x, y) for x, y in ((sx + s * px, sy + s * py) for s in (-2, 2, -3, 3, -1, 1))
                         if free(x, y) and not slabs[y, x] and against_wall(x, y)]
                if spots and put(spots[0][0], spots[0][1], "Furniture4",
                                 f"{SHEET}_{BIKE + 2 * int(u('bikev', name) < 0.4) + side:03d}"):
                    counts["bikes"] += 1
                    laid = True
        counts["homes"] += laid
    counts["bin_day_stretch"] = len(stretches.get(bin_day, ())) if bin_day else 0
    print("fronts (H1)          : " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    return counts
