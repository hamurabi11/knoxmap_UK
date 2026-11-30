"""KnoxMap UK (fixes 2026-11-16): a house's ED2 ridge crest and finials and its ED3 quoins trimmed
against the buildings next door, once every building is laid and the chimney pass has put the
stacks up (build.py, beside it). A .tbx only knows its own footprint and party walls; here the
map's owner grid and the stacks say where the house beside it stands:

- crest and finials go from a ridge square holding a stack, or beside another building's stack
  (a party-wall stack stands astride the line: the crest ran on under it);
- a finial goes where the square beyond it is another building as tall as the roof's floor (it
  stood against the next house's wall);
- a quoin goes where the corner it marks is not one: the square beyond the wall's end is
  another building's, at that storey (the house meets its neighbour there - an inside corner).

Only tiles are taken out of the .tbx files (their painted layers), so running it again is
harmless."""
from __future__ import annotations

import os
import re

from . import regional_uk as R

CREST = R.ED2_CREST_SHEET + "_"
QUOIN = R.ED34_WALL_SHEET + "_"
N_QUOINS = 4 * len(R.ED34_QUOINS)
# a quoin's index in its kit -> the squares beyond the end of its wall (as tbx._ed34_quoins)
QUOIN_BEYOND = {0: ((-1, -1), (0, -1)), 1: ((-1, 1), (0, 1)),       # a West wall's north, south end
                2: ((-1, -1), (-1, 0)), 3: ((1, -1), (1, 0))}       # a North wall's west, east end
NEAR = ((1, 0), (-1, 0), (0, 1), (0, -1))
TILES = re.compile(r'(<tiles layer="([^"]+)">)(.*?)(</tiles>)', re.S)


def _quoin(name: str):
    if not name.startswith(QUOIN):
        return None
    try:
        i = int(name[len(QUOIN):])
    except ValueError:
        return None
    return i % 4 if i < N_QUOINS else None


def trim_one(text: str, x0: int, y0: int, me: int, owner_at, stack_owner: dict, storeys_at):
    """(new text, crest tiles taken, quoins taken) for one building's .tbx at (x0, y0).
    `owner_at(wx, wy)` the building on a map square (-1 none), `stack_owner` {(wx, wy): building}
    of every stack, `storeys_at(b, wx, wy)` a building's storeys there (None: unknown)."""
    ut = re.search(r"<user_tiles>(.*?)</user_tiles>", text, re.S)
    if not ut or (CREST not in ut.group(1) and QUOIN not in ut.group(1)):
        return text, 0, 0
    names = re.findall(r'tile="([^"]*)"', ut.group(1))

    def other(wx, wy, level=None):
        o = owner_at(wx, wy)
        if o in (-1, me):
            return False
        if level is None:
            return True
        n = storeys_at(o, wx, wy)
        return n is None or n > level

    taken = [0, 0]

    def floor(fm, z):
        def grid(m):
            layer, body = m.group(2), m.group(3)
            lines = body.split("\n")
            changed = False
            y = -1
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                y += 1
                vals = line.rstrip("\r").split(",")
                for x, v in enumerate(vals):
                    v = v.strip()
                    if not v or v == "0" or not v.isdigit() or int(v) - 1 >= len(names):
                        continue
                    name = names[int(v) - 1]
                    wx, wy = x0 + x, y0 + y
                    gone = False
                    if name.startswith(CREST):
                        near = [(wx + dx, wy + dy) for dx, dy in NEAR]
                        gone = (stack_owner.get((wx, wy)) is not None
                                or any(stack_owner.get(q, me) != me for q in near)
                                or (layer == "RoofTop" and any(other(*q, z - 1) for q in near)))
                        taken[0] += gone
                    else:
                        k = _quoin(name)
                        if k is not None and layer == "WallOverlay":
                            gone = any(other(wx + dx, wy + dy, z) for dx, dy in QUOIN_BEYOND[k])
                            taken[1] += gone
                    if gone:
                        vals[x] = vals[x].replace(v, "0")
                        changed = True
                if changed:
                    lines[i] = ",".join(vals) + ("\r" if line.endswith("\r") else "")
            return m.group(1) + "\n".join(lines) + m.group(4) if changed else m.group(0)
        return TILES.sub(grid, fm)

    parts = re.split(r"(<floor>.*?</floor>)", text, flags=re.S)
    z = 0
    for i, p in enumerate(parts):
        if p.startswith("<floor>"):
            parts[i] = floor(p, z)
            z += 1
    return "".join(parts), taken[0], taken[1]


def trim(bdir: str, decided, owner, stacks, storeys_at, only=None) -> dict:
    """Every building's .tbx in `bdir` trimmed (above); `decided` Build's rows (file, _, x, y...),
    `owner` the map's owner grid, `stacks` the chimney pass's (x, y, z, layer, tile)."""
    h, w = owner.shape

    def owner_at(wx, wy):
        return int(owner[wy, wx]) if 0 <= wy < h and 0 <= wx < w else -1
    stack_owner = {}
    for x, y, _z, _layer, _tile in stacks:
        stack_owner.setdefault((x, y), owner_at(x, y))
    counts = {"buildings": 0, "crest": 0, "quoins": 0}
    for j, d in enumerate(decided):
        if only is not None and j not in only:
            continue
        path = os.path.join(bdir, d[0])
        try:
            with open(path, encoding="utf-8", newline="") as f:
                text = f.read()
        except OSError:
            continue
        new, c, q = trim_one(text, d[2], d[3], j, owner_at, stack_owner, storeys_at)
        if new != text:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(new)
            counts["buildings"] += 1
            counts["crest"] += c
            counts["quoins"] += q
    return counts
