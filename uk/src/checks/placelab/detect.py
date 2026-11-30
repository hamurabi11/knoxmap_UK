"""(a) Detection, map-wide: where each building's intended outline (its real shape, turned and moved as blocks
placed it - before squaring, nudges and trims) falls on the street or into another building, and where blocks'
final tiles still do. Hot spots per 50-tile square, homes apart.

    python detect.py            -> detect.json, detect_heat.png
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import shape

import lab

HOME = {"house", "terrace", "semidetached_house", "detached", "residential", "bungalow"}


def main():
    m = lab.Map()
    H, W = m.H, m.W
    cover = np.zeros((H, W), np.int16)          # intended outlines over each square
    owner = np.zeros((H, W), np.int32)
    street = m.layer > 0
    rows = []
    pieces = {}
    for ft in m.placed:
        p = ft["properties"]
        pieces.setdefault(lab.base_id(p), []).append(ft)
    for bid, fts in pieces.items():
        p = fts[0]["properties"]
        fr = p.get("lidar_frame")
        if not fr:
            continue
        g = m.intended(bid, fr)
        lidar_only = g is None
        if lidar_only:                     # no outline but the LiDAR's: the placed one stands in
            g = shapely.union_all([q for ft in fts for q in m.px(shape(ft["geometry"]))])
        if g is None or g.is_empty:
            continue
        x0, y0, x1, y1 = g.bounds
        x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        x1, y1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
        if x1 <= x0 or y1 <= y0:
            continue
        mk = lab.mask_of(getattr(g, "geoms", [g]), x0, y0, x1 - x0, y1 - y0)
        cover[y0:y1, x0:x1] += mk
        owner[y0:y1, x0:x1][mk] = len(rows) + 1
        on = int((mk & street[y0:y1, x0:x1]).sum())
        rows.append({"id": bid, "lidar_only": lidar_only, "home": p.get("building") in HOME, "tiles": int(mk.sum()), "on_street": on,
                     "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "box": [x0, y0, x1, y1]})
    over = cover > 1
    # who overlaps whom (intended), real gap from the real outlines
    clash = Counter()
    for i, r in enumerate(rows):
        x0, y0, x1, y1 = r["box"]
        sub = over[y0:y1, x0:x1] & (owner[y0:y1, x0:x1] != i + 1)
        r["overlap"] = 0
    ys, xs = np.nonzero(over)
    for y, x in zip(ys, xs):
        clash[owner[y, x]] += 1
    for k, n in clash.items():
        rows[k - 1]["overlap"] = n
    # hot spots
    heat = defaultdict(lambda: [0, 0, 0, 0])     # (gx, gy) -> [homes, home tiles on street, overlap tiles, homes hit]
    for r in rows:
        if not r["home"]:
            continue
        k = (int(r["cx"]) // 50, int(r["cy"]) // 50)
        heat[k][0] += 1
        heat[k][1] += r["on_street"]
        heat[k][2] += r["overlap"]
        heat[k][3] += 1 if (r["on_street"] or r["overlap"]) else 0
    spots = sorted(((v[1] + v[2], k, v) for k, v in heat.items() if v[0] >= 6), reverse=True)[:12]
    homes = [r for r in rows if r["home"]]
    summary = {
        "outlines": len(rows), "homes": len(homes),
        "homes_on_street": sum(1 for r in homes if r["on_street"]),
        "home_street_tiles": sum(r["on_street"] for r in homes),
        "homes_overlapping": sum(1 for r in homes if r["overlap"]),
        "overlap_tiles": int(over.sum()),
        "spots": [{"x": k[0] * 50, "y": k[1] * 50, "homes": v[0], "street_tiles": v[1], "overlap_tiles": v[2],
                   "homes_hit": v[3]} for _s, k, v in spots],
    }
    json.dump({"summary": summary, "rows": rows}, open(os.path.join(lab.HERE, "detect.json"), "w"))
    print(json.dumps(summary, indent=1))
    img = np.full((H, W, 3), 235, np.uint8)
    img[street] = (180, 180, 185)
    img[cover > 0] = (120, 150, 210)
    img[(cover > 0) & street] = (230, 0, 200)
    img[over] = (250, 200, 0)
    Image.fromarray(img).resize((1200, 1200), Image.BOX).save(os.path.join(lab.HERE, "detect_heat.png"))


if __name__ == "__main__":
    main()
