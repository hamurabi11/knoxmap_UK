"""PLAN P3: every home's back garden on a map, for Build (knoxbuild/gardens_uk.py).

plan_gardens(out_dir, map_name, rows, occupied, ground, veg) -> (ground {(x, y): colour}, veg {(x, y): colour},
pieces, houses, records): each home in Build's rows (a house or flats), its back garden found as measure.py finds it
(its plot, the squares further from the street than the house, less the paths, drives and trees on the
ground and vegetation as Build has painted them), its type and layout (garden_layout; cached by the
garden's shape, its type and the code, as the car parks and the rooms are; the misses solved in worker
processes), dressed (dress.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)
from generator import pz_colors as C  # noqa: E402

import dress as D  # noqa: E402
import garden_layout as L  # noqa: E402
from measure import era_of  # noqa: E402

CACHE = os.path.join(ukpaths.KNOX, "cache", "gardens", "plans.json")
HOME_KINDS = ("house", "apartment")
WORKERS = 8


def _code_key() -> str:
    h = hashlib.sha1()
    for f in ("garden_layout.py", "gardens.json"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:12]


def _key(g: dict, kind: str, code: str) -> str:
    h = hashlib.sha1(code.encode())
    for a in ("garden", "paved", "trees", "house"):
        h.update(np.packbits(g[a]).tobytes())
        h.update(str(g[a].shape).encode())
    h.update(json.dumps([sorted(g["doors"]), kind, g["file"]]).encode())
    return h.hexdigest()


def gardens_of(out_dir, map_name, rows, occupied, ground, veg) -> list[dict]:
    """Each home's back garden, as measure.measure(masks=True) gives it, from Build's own data."""
    z = np.load(os.path.join(out_dir, f"{map_name}_plots.npz"))
    plot, street = z["plot"], z["street"]
    H, W = plot.shape
    same = lambda *cs: np.any([np.all(ground[:H, :W] == c, axis=2) for c in cs], axis=0)  # noqa: E731
    paved = same(C.PAVING_STONE, C.DARK_ASPHALT, C.MEDIUM_ASPHALT, C.LIGHT_ASPHALT, C.PALE_CONCRETE)
    v = veg[:H, :W]
    tree = (v[..., 0] >= 64) & (v[..., 2] == 0) & (v[..., 0] != 12)
    to_street = ndimage.distance_transform_edt(~street)
    from knoxbuild.yards_uk import _outside_doors
    occ = occupied[:H, :W]
    out = []
    for r in rows:
        if r.get("kind") not in HOME_KINDS or int(r.get("landmark") or 0):
            continue
        x0, y0, w, h = int(r["tile_x"]), int(r["tile_y"]), int(r["width"]), int(r["height"])
        if not (0 <= x0 and 0 <= y0 and x0 + w <= W and y0 + h <= H):
            continue
        sl = (slice(max(0, y0 - 40), min(H, y0 + h + 40)), slice(max(0, x0 - 40), min(W, x0 + w + 40)))
        oy0, ox0 = sl[0].start, sl[1].start
        hs = np.zeros(occ[sl].shape, bool)
        hs[y0 - oy0:y0 - oy0 + h, x0 - ox0:x0 - ox0 + w] = occ[y0:y0 + h, x0:x0 + w]
        if not hs.any():
            continue
        ring = ndimage.binary_dilation(hs, iterations=1) & ~hs
        labels = Counter(plot[sl][ring].ravel().tolist())
        labels.pop(0, None)
        if not labels:
            continue
        k = labels.most_common(1)[0][0]
        mine = plot[sl] == k
        touching = int((occ[sl] & ring).sum())
        dist = to_street[sl]
        back = mine & (dist > float(np.median(dist[hs])) + 0.5) & ~occ[sl]
        if back.sum() < 6:
            continue
        lab, n = ndimage.label(back)
        if n > 1:                                  # the piece of it by the house
            near = ndimage.binary_dilation(hs, iterations=2)
            keep = Counter(lab[near & back].ravel().tolist()).most_common(1)
            back = lab == keep[0][0] if keep else back
        doors = _outside_doors(os.path.join(out_dir, "buildings", r["file"]))
        ys_, xs_ = np.nonzero(back | hs)
        a0, a1, b0, b1 = int(ys_.min()), int(ys_.max()) + 1, int(xs_.min()), int(xs_.max()) + 1
        g = {"file": r["file"], "style": r.get("style", ""), "era": era_of(r.get("style", "")),
             "green": r.get("green") or "",                  # (flats2) a block of flats' garden type
             "form": "detached" if touching == 0 else "terrace" if touching > 12 else "semi",
             "area": int(back.sum()), "origin": (ox0 + b0, oy0 + a0),
             "garden": back[a0:a1, b0:b1], "paved": (paved[sl] & back)[a0:a1, b0:b1],
             "trees": (tree[sl] & back)[a0:a1, b0:b1], "house": hs[a0:a1, b0:b1]}
        g["doors"] = [(x0 + ox - ox0 - b0, y0 + oy - oy0 - a0) for ox, oy, _i, _j in doors
                      if 0 <= y0 + oy - oy0 - a0 < a1 - a0 and 0 <= x0 + ox - ox0 - b0 < b1 - b0
                      and g["garden"][y0 + oy - oy0 - a0, x0 + ox - ox0 - b0]]
        out.append(g)
    return out


def _solve(args):
    g, kind = args
    try:
        L.T["solver"]["workers"] = 1
        plan = L.layout(g, kind)
        return {"kind": plan.kind, "zones": plan.zones,
                "ground": {str(v): [list(map(int, p)) for p in zip(*np.nonzero(plan.ground == v))] for v in (2, 3, 4)}}
    except Exception as e:      # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _plan_from(d: dict, g: dict):
    plan = L.Plan(d["kind"], [tuple(z) for z in d["zones"]])
    gr = np.where(g["garden"], 1, 0).astype(np.int8)
    for v, cells in d.get("ground", {}).items():
        for y, x in cells:
            gr[y, x] = int(v)
    plan.ground = gr
    return plan


def plan_gardens(out_dir, map_name, rows, occupied, ground, veg, log=print):
    gs = gardens_of(out_dir, map_name, rows, occupied, ground, veg)
    code = _code_key()
    try:
        cache = json.load(open(CACHE, encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    jobs, keys = [], []
    for g in gs:
        kind = L.choose_type(g)
        k = _key(g, kind, code)
        keys.append((k, kind))
        if k not in cache:
            jobs.append((k, g, kind))
    if jobs:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            for (k, _g, _kind), res in zip(jobs, pool.map(_solve, [(g, kind) for _k, g, kind in jobs], chunksize=8)):
                cache[k] = res
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        tmp = f"{CACHE}.{os.getpid()}.tmp"
        json.dump(cache, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, CACHE)
    ground_out, veg_out, tiles, houses, records = {}, {}, [], [], []
    kinds, failed = Counter(), 0
    for g, (k, kind) in zip(gs, keys):
        d = cache.get(k) or {}
        if "error" in d or "zones" not in d:
            failed += 1
            continue
        plan = _plan_from(d, g)
        gr, vg, tl, hs = D.dress(plan, g, g["origin"], L.seed_of(g["file"]))
        ground_out.update(gr)
        veg_out.update(vg)
        tiles += tl
        houses += hs
        kinds[kind] += 1
        records.append({"file": g["file"], "type": kind, "origin": list(g["origin"]), "area": g["area"],
                        "zones": [list(z) for z in plan.zones]})
    log(f"gardens              : {len(records)} laid out ({len(jobs)} solved, {len(records) - len(jobs) if len(records) > len(jobs) else 0} from the cache"
        f"{', ' + str(failed) + ' failed' if failed else ''}): " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
    return ground_out, veg_out, tiles, houses, records
