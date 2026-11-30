"""How plots2's boundary lines sit against the footpaths and the street as painted, by direction.

    python align.py [map]
"""
import collections
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

import lab
from generator import pz_colors as C
from knoxbuild.fences_uk import _grid_path


def sdir(x, y, m):
    sub = m[max(0, y - 5):y + 6, max(0, x - 5):x + 6]
    ys, xs = np.nonzero(sub & ~ndimage.binary_erosion(sub))
    if len(xs) < 4:
        return "?"
    _ev, evec = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
    vx, vy = evec[:, 1]
    a = abs(np.degrees(np.arctan2(vy, vx))) % 90
    a = min(a, 90 - a)
    return "grid" if a < 8 else "45" if a > 37 else "2:1" if 20 <= a <= 32 else "other"


def main(name="Alton_cut_cost_front"):
    d = os.path.join(lab.MAPPING, "Knoxmap", "output", name)
    g = np.asarray(Image.open(os.path.join(d, f"{name}.bmp")).convert("RGB"))
    col = lambda *cs: np.any([np.all(g == c, axis=2) for c in cs], axis=0)  # noqa: E731
    hard = col(C.PALE_CONCRETE, C.FOOTWAY_TARMAC, C.BLOCK_RED, C.BLOCK_BUFF, C.SETTS, C.YORK_STONE,
               C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.DARK_POTHOLE, C.LIGHT_POTHOLE)
    z = np.load(os.path.join(d, f"{name}_plots.npz"))
    plot, path = z["plot"], z["path"]
    street = hard & ~path & (plot == 0)
    H, W = plot.shape
    res = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for ft in json.load(open(os.path.join(d, f"{name}_fences.geojson"), encoding="utf-8"))["features"]:
        p = ft.get("properties") or {}
        if p.get("source") != "plots" or not p.get("tiles"):
            continue
        pts = json.loads(p["tiles"]) if isinstance(p["tiles"], str) else p["tiles"]
        walk = _grid_path([tuple(q) for q in pts])
        for (x1, y1), (x2, y2) in zip(walk, walk[1:]):
            if y1 == y2:
                x = min(x1, x2); a, b = (x, y1 - 1), (x, y1)
            else:
                y = min(y1, y2); a, b = (x1 - 1, y), (x1, y)
            if not all(0 <= v[0] < W and 0 <= v[1] < H for v in (a, b)):
                continue
            win = lambda v: plot[max(0, v[1] - 1):v[1] + 2, max(0, v[0] - 1):v[0] + 2]  # noqa: E731
            ga, gb = (win(a) > 0).mean(), (win(b) > 0).mean()
            if abs(ga - gb) < 0.3:
                continue
            gs, o = (a, b) if ga > gb else (b, a)
            for what, m in (("footpath", path), ("street (as painted)", street)):
                if not m[max(0, o[1] - 2):o[1] + 3, max(0, o[0] - 2):o[0] + 3].any():
                    continue
                k = "on the edge" if m[o[1], o[0]] and not m[gs[1], gs[0]] else "over it" if m[gs[1], gs[0]] else "a square off"
                res[what][sdir(*o, m)][k] += 1
    for what, byd in res.items():
        print(what)
        for dr in ("grid", "45", "2:1", "other"):
            t = sum(byd[dr].values()) or 1
            print("   %-6s %6d edges: " % (dr, t) + ", ".join(f"{k} {100 * v / t:.0f}%" for k, v in byd[dr].most_common()))


if __name__ == "__main__":
    main(*sys.argv[1:])
