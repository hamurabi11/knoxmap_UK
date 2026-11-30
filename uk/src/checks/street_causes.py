"""Why the building squares left on the painted street after blocks.py are there.

    python street_causes.py <map dir> <area data dir> [--out DIR] [--no-fixes] [--no-lanes]
                            [--corners chamfer|setback]

Runs blocks.py's placement on the map again (blocks.place: nothing written; with
--no-fixes as before its trim and push, blocks.STREET_FIXES off) and its lots
(cut_into_lots), so the squares are the ones the map's last blocks.py run reported.
Each patch of them - one building's squares on the street, joined - gets one cause,
the first that fits:

  junction or bend   within the widest arm's half width + WEDGE_PAD of a junction where
                     three or more roads meet, or of a turn in its road's path (its width's
                     half + WEDGE_PAD)
  stepped edge       its road runs at 45 or 2:1 there (the path's segment nearest it): a
                     square building against a staircase edge
  front line         its road runs along the grid there and the patch is as deep all along
                     (within a tile, PARALLEL_MIN tiles long or more): the building's front
                     runs with the painted edge, a tile or two past it
  other              along the grid, uneven (a corner, a wing, a building at an angle)

and what kept it there, as street_pass (blocks.py) sees it: a building with tiles in
another piece of its block (street_pass leaves it whole); a neighbour (a clear spot
within STREET_REACH with the other buildings taken away); further than STREET_REACH (a
clear spot within REACH_FAR, the others taken away); no clear ground near (street or
more road at every shift). Listed buildings with a landmark description
(listed_building_maker/landmarks: placed by its own plan later) are counted apart.
plots2.py runs after blocks.py: no building is held by a plot here.

Writes <out>/causes.md, causes.json and one picture a cause (<cause>.png: the patch
magenta, buildings brown, carriageway grey, pavement pale, verge green, the routed
centre line red).
"""
from __future__ import annotations

import collections
import contextlib
import glob
import io
import json
import math
import os
import pickle
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import ukpaths  # noqa: E402
sys.path.insert(0, ukpaths.KNOX)

from buildings import blocks as B  # noqa: E402
from roadgraph import raster  # noqa: E402

WEDGE_PAD = 4.0        # tiles past a junction's (or a turn's) half width (mode_test.py's)
PARALLEL_MIN = 3       # tiles along: a patch this long or more, as deep all along, is a front line
REACH_FAR = 8          # tiles: a clear spot this near with the others taken away is "further"
CAUSES = ("junction or bend", "stepped edge", "front line", "other")
HELD = ("torn", "neighbour", "further", "no clear ground")
CROP = 24              # tiles each side of a patch in its picture
SCALE = 8


def junctions(links, paths) -> list:
    """(corner, widest arm) where three or more routed paths end."""
    ends = collections.Counter(tuple(p[e]) for p in paths.values() for e in (0, -1))
    width: dict = {}
    for i, p in paths.items():
        for e in (0, -1):
            width[tuple(p[e])] = max(width.get(tuple(p[e]), 0), links[i].width)
    return [(c, width[c]) for c, n in ends.items() if n >= 3]


def turns(links, paths) -> list:
    """(corner, the road's width) at every turn inside a routed path."""
    out = []
    for i, p in paths.items():
        vs = raster.vertices(p)
        out += [(tuple(v), links[i].width) for v in vs[1:-1]]
    return out


def segment_at(path, pt):
    """The path's straight run nearest pt: (a, b)."""
    vs = raster.vertices(path)
    best, seg = math.inf, None
    for a, b in zip(vs, vs[1:]):
        ax, ay = a
        dx, dy = b[0] - ax, b[1] - ay
        L2 = dx * dx + dy * dy or 1e-9
        t = max(0.0, min(1.0, ((pt[0] - ax) * dx + (pt[1] - ay) * dy) / L2))
        d = math.hypot(ax + t * dx - pt[0], ay + t * dy - pt[1])
        if d < best:
            best, seg = d, (a, b)
    return seg


def slope(a, b) -> str:
    dx, dy = b[0] - a[0], b[1] - a[1]
    return "grid" if dx == 0 or dy == 0 else "45" if abs(dx) == abs(dy) else "2:1"


def parallel(ys, xs, a, b) -> bool:
    """A patch as deep all along its run (a, b along the grid)."""
    along = xs if a[1] == b[1] else ys
    depth = np.bincount(along - along.min())
    depth = depth[depth > 0]
    return len(depth) >= PARALLEL_MIN and int(depth.max() - depth.min()) <= 1


def held_by(at, street, carr, mk, x0, y0, torn: bool) -> str:
    """What street_pass found in the way of this piece (see the module)."""
    if torn:
        return "torn"
    alone = B.Placement(*at.owner.shape)              # the others taken away
    alone.owner[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]][mk] = 1
    for R, label in ((B.STREET_REACH, "neighbour"), (REACH_FAR, "further")):
        tries = sorted(((dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1) if dx or dy),
                       key=lambda t: (abs(t[0]) + abs(t[1]), abs(t[0]), t))
        if B.clear_shift(alone, street, carr, mk, x0, y0, R, tries) is not None:
            return label
    return "no clear ground"


def picture(path, P, street_parts, on, centre_lines, box) -> None:
    x0, y0, x1, y1 = box
    carriage, bays, verge, pave = street_parts
    a = np.full((y1 - y0, x1 - x0, 3), (46, 58, 40), np.uint8)
    win = (slice(y0, y1), slice(x0, x1))
    a[verge[win]] = (84, 120, 64)
    a[pave[win]] = (190, 186, 172)
    a[bays[win]] = (100, 100, 100)
    a[carriage[win]] = (120, 120, 120)
    a[P[win] > 0] = (150, 96, 64)
    a[on[win]] = (230, 60, 200)
    img = Image.fromarray(a).resize(((x1 - x0) * SCALE, (y1 - y0) * SCALE), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for pts in centre_lines:
        d.line([((x - x0) * SCALE, (y - y0) * SCALE) for x, y in pts], fill=(230, 40, 40), width=2)
    img.save(path)


def main() -> int:
    map_dir, area = sys.argv[1], sys.argv[2]
    name = os.path.basename(os.path.normpath(map_dir))
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else \
        os.path.join(HERE, "..", "..", "out", "roadgraph", "street_causes", name)
    os.makedirs(out, exist_ok=True)
    if "--no-fixes" in sys.argv:
        B.STREET_FIXES = B.LANE_FIXES = False
    if "--no-lanes" in sys.argv:
        B.LANE_FIXES = False
    if "--corners" in sys.argv:
        B.CORNER_FIXES = sys.argv[sys.argv.index("--corners") + 1]       # chamfer | setback (prototype)
    with contextlib.redirect_stdout(io.StringIO()):
        P = B.place(map_dir, area)
        _pieces, final, _lost, _count = B.cut_into_lots(P.at.owner.copy(), len(P.mine))
    painted = P.painted if P.trim is None else P.painted & ~(P.trim & (final > 0))   # as main writes it
    if P.lane_off is not None:
        painted = painted & ~P.lane_off                             # lanes ended or arched (lane_pass)
    links, paths, _proj, owner, half, _town, _chosen = pickle.load(
        open(os.path.join(map_dir, f"{name}_roadgraph_state.pkl"), "rb"))
    H, W = final.shape
    carriage = owner[:H, :W] != 0
    for x, y in half:
        if 0 <= y < H and 0 <= x < W:
            carriage[y, x] = True
    rs = np.load(B.roadside_file(map_dir, name))                 # the hand-over's
    bays, verge, pave = rs["parking"], rs["verge"], rs["pavement"]
    on = painted & (final > 0)
    print(f"{name}: {int(on.sum()):,} building squares on the painted street "
          f"(carriageway {int((on & carriage).sum()):,}, bays {int((on & bays).sum()):,}, "
          f"verge {int((on & verge).sum()):,}, pavement {int((on & pave).sum()):,})")
    # each square's road: its nearest carriageway square's link
    lab_ = np.where(owner[:H, :W] > 0, owner[:H, :W] - 1, -1)
    _d, (iy, ix) = ndimage.distance_transform_edt(lab_ < 0, return_indices=True)
    link_at = lab_[iy, ix]
    juncs, bends = junctions(links, paths), turns(links, paths)
    listed = json.load(open(os.path.join(map_dir, "listed_buildings.json"), encoding="utf-8"))["buildings"] \
        if os.path.exists(os.path.join(map_dir, "listed_buildings.json")) else []
    maker = ukpaths.assets("listed_building_maker") or ""
    described = {os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(maker, "landmarks", "*.json"))}
    landmark_ids = {str(b["osm_id"]) for b in listed if str(b.get("entry")) in described}
    carr = B.carriageways(P.road_list, W, H)
    tiles_of = np.bincount(P.at.owner.ravel(), minlength=len(P.mine) + 1)
    rows = collections.defaultdict(lambda: {"squares": 0, "patches": 0, "carriageway": 0, "pavement or verge": 0,
                                            **{h: 0 for h in HELD}, "landmark": 0, "service lane": 0,
                                            "named street": 0})
    example: dict = {}
    lab, n = ndimage.label(on)
    for k in range(1, n + 1):
        comp = lab == k
        for b in np.unique(final[comp]):
            ys, xs = np.nonzero(comp & (final == b))
            if not len(ys):
                continue
            cx, cy = xs.mean() + 0.5, ys.mean() + 0.5
            li = int(np.bincount(link_at[ys, xs][link_at[ys, xs] >= 0]).argmax()) if (link_at[ys, xs] >= 0).any() else -1
            cause = "other"
            near_j = any(math.hypot(c[0] - cx, c[1] - cy) <= w / 2 + WEDGE_PAD for c, w in juncs) or \
                any(math.hypot(c[0] - cx, c[1] - cy) <= w / 2 + WEDGE_PAD for c, w in bends)
            seg = segment_at(paths[li], (cx, cy)) if li in paths else None
            if near_j:
                cause = "junction or bend"
            elif seg is not None and slope(*seg) != "grid":
                cause = "stepped edge"
            elif seg is not None and parallel(ys, xs, *seg):
                cause = "front line"
            # what kept it there: the building's piece on the tiles (street_pass's unit)
            i = int(b) - 1
            bo = P.at.block_owner
            blk = bo[ys[0], xs[0]]
            mine_b = bo == blk
            bl, _nb = ndimage.label(mine_b)
            part = bl == bl[ys[0], xs[0]]
            py, px = np.nonzero(part)
            y0, x0 = py.min(), px.min()
            mk = part[y0:py.max() + 1, x0:px.max() + 1]
            ids = P.at.owner[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]][mk]
            torn = bool((np.bincount(ids, minlength=len(tiles_of))[ids] != tiles_of[ids]).any())
            held = held_by(P.at, painted, carr, mk, x0, y0, torn)
            r = rows[cause]
            r["squares"] += len(ys)
            r["patches"] += 1
            r["carriageway"] += int(carriage[ys, xs].sum())
            r["pavement or verge"] += int((pave[ys, xs] | verge[ys, xs]).sum())
            r[held] += len(ys)
            r["landmark"] += len(ys) if str(P.mine[i]["id"]) in landmark_ids else 0
            if li >= 0:
                r["service lane"] += len(ys) if links[li].cls == "service" else 0
                r["named street"] += len(ys) if links[li].tags.get("name") else 0
            if cause not in example or len(ys) > example[cause][0]:
                example[cause] = (len(ys), int(cx), int(cy), P.mine[i]["ft"]["properties"].get("name") or P.mine[i]["id"],
                                  links[li].tags.get("name") if li >= 0 else None)
    total = sum(r["squares"] for r in rows.values())
    md = [f"{name}: {total:,} building squares on the painted street after blocks.py "
          f"({'without' if not B.STREET_FIXES else 'with'} its trim and push).", "",
          "| cause | squares | share | patches | on carriageway | on pavement / verge | by a service lane | "
          "by a named street | kept by: piece torn / neighbour / further than 3 / no clear ground | landmark |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CAUSES:
        r = rows.get(c)
        if not r:
            continue
        md.append(f"| {c} | {r['squares']:,} | {r['squares'] / max(total, 1):.0%} | {r['patches']} | "
                  f"{r['carriageway']:,} | {r['pavement or verge']:,} | {r['service lane']:,} | {r['named street']:,} | "
                  f"{' / '.join(f'{r[h]:,}' for h in HELD)} | {r['landmark']} |")
    md += ["", "Examples (the biggest patch of each; <cause>.png):", ""]
    for c in CAUSES:
        if c in example:
            sz, x, y, bname, street = example[c]
            md.append(f"- {c}: {sz} squares at ({x}, {y}), {bname} on {street or '(unnamed road)'}")
            box = (max(0, x - CROP), max(0, y - CROP), min(W, x + CROP), min(H, y + CROP))
            lines = [p for p in paths.values() if any(box[0] <= u < box[2] and box[1] <= v < box[3] for u, v in p)]
            picture(os.path.join(out, f"{c.replace(' ', '_')}.png"), final, (carriage, bays, verge, pave),
                    on, lines, box)
    open(os.path.join(out, "causes.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump({"total": total, "rows": rows, "examples": example}, open(os.path.join(out, "causes.json"), "w"),
              indent=1, default=str)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
