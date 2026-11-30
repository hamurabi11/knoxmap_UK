"""KnoxMap UK ED34 (2026-11-16): the front door's doorstep, laid in Build after the front paths.

For each home whose regional entry has a `doorstep` (export_regional.house_parts from its palette
style; regional_uk.ed34_style puts it in Build's row as "steps:stone2;path:rb;scraper;milk;lamps"),
at its front door - a door in a wall the camera sees (an east or south front) that opens onto the
front path yards.paint_paths painted (paving stone, never the street's pavement: nothing goes on
the pavement) - as loose tiles (asset_creator/housing_kit/ed34_details.py):

- steps up to the door (doorsteps_uk_01 0-11), on the door's square, from the wall out;
- a boot scraper and milk bottles on the top step (12-27);
- carriage lamps (28-31) in place of Build's porch light, a pair either side of the door where
  both squares beside it are the house's plain wall (symmetric fronts), else one;
- a Victorian tiled path (floors_path_uk_01) on the front path's squares from the door to the
  pavement, a border where the path has no neighbour.

They go into Build's `lights` list (x, y, level, layer, tile), packed with the porch lights; the
sheets' own channels in buildtiles keep them apart from the house's tiles (steps after the door,
the path under the walls).
"""
from __future__ import annotations

import os
import re
from collections import deque

from generator import pz_colors as C

from .bitmaps import read_rgb, same_colour

STEP_SHEET, PATH_SHEET = "doorsteps_uk_01", "floors_path_uk_01"
STEPS = ("stone1", "stone2", "stone3", "quarry1", "quarry2", "concrete1")
RISERS = {"stone1": 1, "stone2": 2, "stone3": 3, "quarry1": 1, "quarry2": 2, "concrete1": 1}
PATHS = ("rb", "rbc")
PATH_MAX = 40                    # squares of front path at most
LIGHT_SHEET = "lighting_outdoor_01_"
HOME_KINDS = ("house", "apartment")       # a home's front door (not a shop's, a school's)


def spec_of(text: str) -> dict:
    out = {}
    for part in (text or "").split(";"):
        if part:
            k, _, v = part.partition(":")
            out[k] = v or True
    return out


BUSY_LAYERS = ("Curtains2", "WallOverlay3")      # a bay, the pent roof (tbx.py): no lamp in front of them


def _busy(path: str) -> set:
    """The ground floor's windows (x, y, dir) of a .tbx, and the squares (x, y) holding a bay or
    a pent roof."""
    from .buildtiles import parse_tbx
    try:
        text = open(path, encoding="utf-8").read()
    except OSError:
        return set()
    floor = text.split("<floor>", 2)
    if len(floor) < 2:
        return set()
    out = {(int(m.group(1)), int(m.group(2)), m.group(3))
           for m in re.finditer(r'type="window"[^>]*? x="(\d+)" y="(\d+)" dir="([NW])"', floor[1])}
    b = parse_tbx(text)
    for layer, grid in (b.floors[0].tile_layers if b.floors else ()):
        if layer in BUSY_LAYERS:
            out |= {(x, y) for y, row in enumerate(grid) for x, t in enumerate(row) if t}
    return out


def place(out_dir: str, map_name: str, bdir: str, occupied, rows: list, lights: list) -> dict:
    """Doorsteps for the rows with a `doorstep`, into `lights`; what was laid, counted."""
    from .yards_uk import _outside_doors
    want = [r for r in rows if r.get("doorstep") and r.get("kind") in HOME_KINDS and not int(r.get("landmark") or 0)]
    counts = {"homes": 0, "steps": 0, "paths": 0, "scrapers": 0, "milk": 0, "lamps": 0}
    bmp = os.path.join(out_dir, f"{map_name}.bmp")
    if not want or not os.path.exists(bmp):
        return counts
    ground = read_rgb(bmp)
    H, W = ground.shape[:2]
    slabs = same_colour(ground, C.PAVING_STONE)
    street = same_colour(ground, C.PALE_CONCRETE)
    for c in (C.DARK_ASPHALT, C.MEDIUM_ASPHALT, C.LIGHT_ASPHALT, C.DARKEST_ASPHALT):
        street |= same_colour(ground, c)
    occ = occupied

    def ok(x, y):
        return 0 <= x < W and 0 <= y < H

    def walk(sx, sy):
        """The front path from the door's square to the street: [squares], the street square."""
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

    taken = {(t[0], t[1], t[3]) for t in lights}
    for row in want:
        spec = spec_of(row["doorstep"])
        bx, by = int(row["tile_x"]), int(row["tile_y"])
        tbx = os.path.join(bdir, row["file"])
        best = None
        for ox, oy, ix, iy in _outside_doors(tbx):
            dx, dy = ox - ix, oy - iy
            if (dx, dy) not in ((1, 0), (0, 1)):          # a west or north front: its face is hidden
                continue
            sx, sy = bx + ox, by + oy
            if not ok(sx, sy) or occ[sy, sx] or not slabs[sy, sx]:
                continue                                  # (on the pavement or off the front path)
            run, end = walk(sx, sy)
            if run is not None and (best is None or len(run) < len(best[0])):
                best = (run, end, (sx, sy), (dx, dy), (ox, oy))
        if best is None:
            continue
        run, end, (sx, sy), (dx, dy), (ox, oy) = best
        side = 0 if dx else 1                             # a West wall's square (seen from the east), a North one's
        px, py = (0, 1) if dx else (1, 0)                 # along the wall
        counts["homes"] += 1
        h = 0
        if spec.get("steps") in STEPS:
            lights.append((sx, sy, 0, "Furniture", f"{STEP_SHEET}_{2 * STEPS.index(spec['steps']) + side:03d}"))
            h = RISERS[spec["steps"]]
            counts["steps"] += 1
        if spec.get("scraper"):
            lights.append((sx, sy, 0, "Furniture2", f"{STEP_SHEET}_{12 + 2 * h + side:03d}"))
            counts["scrapers"] += 1
        if spec.get("milk"):
            lights.append((sx, sy, 0, "Furniture3", f"{STEP_SHEET}_{20 + 2 * h + side:03d}"))
            counts["milk"] += 1
        if spec.get("lamps"):
            wins = _busy(tbx)
            spots = []
            for k, hand in ((-1, 0), (1, 1)):
                lx, ly = sx + k * px, sy + k * py
                lox, loy = ox + k * px, oy + k * py
                if (ok(lx, ly) and not occ[ly, lx] and ok(lx - dx, ly - dy) and occ[ly - dy, lx - dx]
                        and not street[ly, lx] and (lox, loy, "W" if dx else "N") not in wins
                        and (lox, loy) not in wins):
                    spots.append((lx, ly, hand))
            if spots:
                near = {(sx + k * px, sy + k * py) for k in (-1, 1)}
                lights[:] = [t for t in lights if not ((t[0], t[1]) in near and t[2] == 0
                                                       and str(t[4]).startswith(LIGHT_SHEET))]
                for lx, ly, hand in spots:
                    lights.append((lx, ly, 0, "WallFurniture", f"{STEP_SHEET}_{28 + 2 * hand + side:03d}"))
                    counts["lamps"] += 1
        straight = all((y == sy) if dx else (x == sx) for x, y in run)
        if spec.get("path") in PATHS and len(run) > 1 and straight:
            # (a Victorian path runs straight from the step to the gate, the door's square under the
            # step tiled too; a walk that turns keeps its paving: review 2026-11-16)
            c = PATHS.index(spec["path"])
            on = set(run) | {end}
            for x, y in run:
                if street[y, x] or (x, y, "Floor") in taken:
                    continue
                m = sum(bit for bit, (nx, ny) in ((1, (x, y - 1)), (2, (x + 1, y)), (4, (x, y + 1)), (8, (x - 1, y)))
                        if (nx, ny) not in on)
                lights.append((x, y, 0, "Floor", f"{PATH_SHEET}_{16 * c + m:03d}"))
                taken.add((x, y, "Floor"))
            counts["paths"] += 1
    print("doorsteps (ED34)     : " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    return counts
