"""Rows of houses and shops along angled roads: houses step one behind the next, a dwelling's own walls do not.

    python rows.py detect          -> where blocks' dwellings have stepped walls (map-wide), rows_detect.json
    python rows.py <box>           -> rows drawn as one rectangle a house, stepped along the road; rows_<box>.png

A dwelling is a placed piece (a unit split_units cut, or a house) of a home or shop. Stepped: its tiles have
8 or more corners and fill under STEP_FILL of their bounding rectangle, while its real outline is near a
rectangle (STEP_RECT of its rotated bounding box) - the steps are the squaring's, not the building's.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import shape

import lab
import measure

KINDS = {"house", "terrace", "semidetached_house", "detached", "residential", "bungalow", "retail",
         "commercial", "shop", "yes"}
STEP_FILL = 0.9
STEP_RECT = 0.85


def is_rectish(g) -> bool:
    r = g.minimum_rotated_rectangle
    return r.area > 0 and g.area / r.area >= STEP_RECT


def stepped(mk) -> bool:
    ys, xs = np.nonzero(mk)
    if len(ys) < 6:
        return False
    fill = len(ys) / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    return measure.corners(mk) >= 8 and fill < STEP_FILL


outline_of, staircase = measure.outline_of, measure.staircase


def detect():
    m = lab.Map()
    out = []
    for key, bid, p, polys in m.buildings():
        if p.get("building") not in KINDS:
            continue
        g = shapely.union_all(polys)
        x0, y0, x1, y1 = g.bounds
        x0, y0 = int(np.floor(x0)), int(np.floor(y0))
        mk = lab.mask_of(polys, x0, y0, int(np.ceil(x1)) - x0, int(np.ceil(y1)) - y0)
        st = staircase(mk)
        if not st:
            continue
        # angled: the walls it should have run off the grid (its outline as blocks turned it); else the steps
        # are the building's own
        fr = p.get("lidar_frame")
        intended = m.intended(bid, fr) if fr else None
        angled = lab.off_grid(intended if intended is not None else g) >= 0.5
        out.append({"id": key, "row": bid in m.rows or "u" in key, "kind": p.get("building"),
                    "tiles": int(mk.sum()), "corners": measure.corners(mk), "stair": st, "rect_real": angled,
                    "x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "turn": (p.get("lidar_frame") or [0])[0]})
    allp = [p for _k, _b, p, _g in m.buildings() if p.get("building") in KINDS]
    s = {"dwellings": len(allp), "stepped": len(out),
         "stepped_angled": sum(1 for r in out if r["rect_real"]),
         "stepped_angled_rows_or_units": sum(1 for r in out if r["rect_real"] and r["row"]),
         "stepped_in_rows": sum(1 for r in out if r["row"]),
         "by_kind": dict(Counter(r["kind"] for r in out))}
    heat = Counter((int(r["x"]) // 100, int(r["y"]) // 100) for r in out if r["rect_real"])
    s["spots"] = [{"x": k[0] * 100, "y": k[1] * 100, "stepped": n} for k, n in heat.most_common(8)]
    json.dump({"summary": s, "rows": out}, open(os.path.join(lab.HERE, "rows_detect.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "detect":
        detect()
