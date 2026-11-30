"""PLAN P1: the back gardens of a built map, home by home - what the CP-SAT garden types are sized from.

    python measure.py <map> [<map> ...] [--pictures N]   -> Building_types/out/gardens/<map>_gardens.csv, summary

For each home (Build's placements: a house or flats with a home's style) its plot (plots.npz), the back
garden (the plot's squares further from the street than the house), and:
  area, the largest clear rectangle (w x h), paved squares (paving, tarmac), LiDAR trees (vegetation bitmap),
  a back door (an outside door opening into the back garden), its facing (S when the garden lies south of
  the house: sun all day), the house's style (era) and form (detached / semi / terrace: the footprints
  it touches).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from generator import pz_colors as C  # noqa: E402
from knoxbuild import population  # noqa: E402
from knoxbuild.yards_uk import _outside_doors  # noqa: E402

OUT = os.path.join(ukpaths.UK, "out", "gardens")
HOME_KINDS = ("house", "apartment")
ERA = [  # style name -> era, first match (a lookup, as the styles are named)
    ("victorian", "victorian"), ("edwardian", "edwardian"), ("georgian", "georgian"), ("listed", "old"),
    ("cottage", "old"), ("old_", "old"), ("interwar", "interwar"), ("postwar", "postwar"),
    ("council", "postwar"), ("_50s", "postwar"), ("_60s", "1960s"), ("_70s", "1970s"), ("_80s", "1980s"),
    ("_90s", "1990s"), ("flats", "flats"), ("red_brick", "old"), ("old_brick", "old"),
]


def era_of(style: str) -> str:
    s = (style or "").lower()
    for key, era in ERA:
        if key in s:
            return era
    return "other"


def largest_rect(m: np.ndarray) -> tuple[int, int]:
    """(w, h) of the largest all-True rectangle of a mask (histogram method)."""
    best, bw, bh = 0, 0, 0
    heights = np.zeros(m.shape[1], int)
    for row in m:
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x, hgt in enumerate(list(heights) + [0]):
            start = x
            while stack and stack[-1][1] >= hgt:
                start, hh = stack.pop()
                if hh * (x - start) > best:
                    best, bw, bh = hh * (x - start), x - start, hh
            stack.append((start, hgt))
    return bw, bh


def measure(name: str, pictures: int = 0, masks: bool = False) -> list[dict]:
    """The homes' back gardens; masks=True adds each garden's local arrays (garden, paved, trees, house)
    and its back doors' squares, for the layout (garden_layout.py)."""
    d = os.path.join(ukpaths.KNOX, "output", name)
    z = np.load(os.path.join(d, f"{name}_plots.npz"))
    plot, street = z["plot"], z["street"]
    H, W = plot.shape
    g = np.asarray(Image.open(os.path.join(d, f"{name}.bmp")).convert("RGB"))
    veg = np.asarray(Image.open(os.path.join(d, f"{name}_veg.bmp")).convert("RGB"))
    col = lambda *cs: np.any([np.all(g == c, axis=2) for c in cs], axis=0)  # noqa: E731
    paved = col(C.PAVING_STONE, C.DARK_ASPHALT, C.MEDIUM_ASPHALT, C.LIGHT_ASPHALT, C.PALE_CONCRETE)
    tree = (veg[..., 0] >= 64) & (veg[..., 2] == 0) & (veg[..., 0] != 12)
    to_street = ndimage.distance_transform_edt(~street)
    built = np.zeros((H, W), np.int32)          # footprint index + 1
    fps = population.load_footprints(os.path.join(d, f"{name}_footprints.npz"))
    for i, (x0, y0, mk, _lv, _k) in enumerate(fps):
        built[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]][mk] = i + 1
    rows = []
    for r in csv.DictReader(open(os.path.join(d, f"{name}_placements.csv"), encoding="utf-8")):
        if r["kind"] not in HOME_KINDS:
            continue
        x0, y0, w, h = int(r["tile_x"]), int(r["tile_y"]), int(r["width"]), int(r["height"])
        if not (0 <= x0 and 0 <= y0 and x0 + w <= W and y0 + h <= H):
            continue
        ids = np.unique(built[y0:y0 + h, x0:x0 + w])
        ids = ids[ids > 0]
        if not len(ids):
            continue
        me = Counter(built[y0:y0 + h, x0:x0 + w].ravel().tolist())
        me.pop(0, None)
        own = me.most_common(1)[0][0]
        house = built == own
        sl = (slice(max(0, y0 - 40), min(H, y0 + h + 40)), slice(max(0, x0 - 40), min(W, x0 + w + 40)))
        hs = house[sl]
        ring = ndimage.binary_dilation(hs, iterations=1) & ~hs
        labels = Counter(plot[sl][ring].ravel().tolist())
        labels.pop(0, None)
        if not labels:
            continue
        k = labels.most_common(1)[0][0]
        mine = plot[sl] == k
        touching = set(np.unique(built[sl][ring]).tolist()) - {0, own}
        form = "detached" if not touching else "semi" if len(touching) == 1 else "terrace"
        dist = to_street[sl]
        house_d = float(np.median(dist[hs]))
        back = mine & (dist > house_d + 0.5)
        if back.sum() < 4:
            continue
        free = back & ~paved[sl] & ~tree[sl]
        rw, rh = largest_rect(free)
        doors = _outside_doors(os.path.join(d, "buildings", r["file"]))
        oy0, ox0 = sl[0].start, sl[1].start
        back_door = any(0 <= (y0 + oy) - oy0 < back.shape[0] and 0 <= (x0 + ox) - ox0 < back.shape[1]
                        and back[(y0 + oy) - oy0, (x0 + ox) - ox0] for ox, oy, _i, _j in doors)
        ys, xs = np.nonzero(back)
        hy, hx = np.nonzero(hs)
        vy, vx = ys.mean() - hy.mean(), xs.mean() - hx.mean()      # map y down: +vy is south
        facing = ("S" if vy > 0 else "N") if abs(vy) >= abs(vx) else ("E" if vx > 0 else "W")
        rows.append({"file": r["file"], "x": x0, "y": y0, "style": r["style"], "era": era_of(r["style"]),
                     "form": form, "area": int(back.sum()), "rect_w": rw, "rect_h": rh,
                     "paved": int((back & paved[sl]).sum()), "trees": int((back & tree[sl]).sum()),
                     "back_door": back_door, "facing": facing})
        if masks:
            ys_, xs_ = np.nonzero(back | hs)
            a0, a1, b0, b1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
            rows[-1].update({
                "origin": (ox0 + int(b0), oy0 + int(a0)),
                "garden": back[a0:a1, b0:b1], "paved": paved[sl][a0:a1, b0:b1] & back[a0:a1, b0:b1],
                "trees": tree[sl][a0:a1, b0:b1] & back[a0:a1, b0:b1], "house": hs[a0:a1, b0:b1],
                "doors": [((x0 + ox) - ox0 - int(b0), (y0 + oy) - oy0 - int(a0)) for ox, oy, _i, _j in doors
                          if 0 <= (y0 + oy) - oy0 - int(a0) < a1 - a0 and 0 <= (x0 + ox) - ox0 - int(b0) < b1 - b0
                          and back[(y0 + oy) - oy0, (x0 + ox) - ox0]]})
    if masks:
        return rows
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}_gardens.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)
    return rows


def summary(name: str, rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["era"], r["form"])].append(r)
    q = lambda v, p: int(np.percentile(v, p)) if v else 0  # noqa: E731
    out = {"map": name, "homes": len(rows),
           "area_p10_p50_p90": [q([r["area"] for r in rows], p) for p in (10, 50, 90)],
           "rect_p50": [q([r["rect_w"] for r in rows], 50), q([r["rect_h"] for r in rows], 50)],
           "back_door": round(sum(r["back_door"] for r in rows) / max(1, len(rows)), 2),
           "with_trees": round(sum(r["trees"] > 0 for r in rows) / max(1, len(rows)), 2),
           "facing": dict(Counter(r["facing"] for r in rows)),
           "groups": {}}
    for (era, form), rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        a = [r["area"] for r in rs]
        out["groups"][f"{era}/{form}"] = {"homes": len(rs), "area_p10_p50_p90": [q(a, p) for p in (10, 50, 90)],
                                          "rect_p50": [q([r["rect_w"] for r in rs], 50), q([r["rect_h"] for r in rs], 50)]}
    return out


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["Alton_cut_cost_front"]
    allsum = []
    for n in names:
        rows = measure(n)
        s = summary(n, rows)
        allsum.append(s)
        print(json.dumps({k: v for k, v in s.items() if k != "groups"}))
        for gname, gv in list(s["groups"].items())[:14]:
            print(f"   {gname:24s} {gv}")
    json.dump(allsum, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
