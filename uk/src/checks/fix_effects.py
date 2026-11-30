"""What blocks.py's trim and push (STREET_FIXES, LOG 2026-10-27 #R1) do besides taking
buildings off the street.

    python fix_effects.py <map dir> <area data dir> [--out DIR] [--again]
        (--again: the pictures and counts again from the placements the last run kept)

blocks.place run twice on the map (nothing written), without and with the fixes, the
same buildings in the same order, then compared:

  party walls lost   two buildings touching (side by side on the tiles) without the fixes
                     and apart with them: a terrace or row broken where one was pushed
  pushed into        a pushed building now touching one it did not touch (the one behind
                     it, or a neighbour), and how far each was pushed into its plot
  pavement broken    a run of pavement or verge (one joined piece) that the trimmed squares
                     cut into two or more, or left a piece of under PAVE_PIECE squares

Writes <out>/effects.md, effects.json and one picture of the worst case of each
(<kind>.png: without | with; buildings brown, the moved one orange, pavement pale,
trimmed squares red, carriageway grey).
"""
from __future__ import annotations

import contextlib
import io
import json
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

PAVE_PIECE = 3         # squares: a piece of pavement this small left by the trim is a broken run
CROP = 14
SCALE = 8


def placed(map_dir, area, fixes: bool):
    B.STREET_FIXES = fixes
    with contextlib.redirect_stdout(io.StringIO()):
        P = B.place(map_dir, area)
        _p, final, _l, _c = B.cut_into_lots(P.at.owner.copy(), len(P.mine))
    trim = None if P.trim is None else P.trim & (final > 0)
    return P, final, trim


def touching(owner) -> set:
    """Pairs of buildings (1-based ids) side by side on the tiles."""
    out = set()
    for a, b in ((owner[:, :-1], owner[:, 1:]), (owner[:-1, :], owner[1:, :])):
        m = (a > 0) & (b > 0) & (a != b)
        for x, y in zip(a[m].tolist(), b[m].tolist()):
            out.add((min(x, y), max(x, y)))
    return out


def picture(path, box, layers) -> None:
    """Side by side pictures of the box, one per (owner, moved ids, trim)."""
    x0, y0, x1, y1 = box
    pics = []
    for owner, moved, trim, carriage, pave in layers:
        win = (slice(y0, y1), slice(x0, x1))
        a = np.full((y1 - y0, x1 - x0, 3), (46, 58, 40), np.uint8)
        a[pave[win]] = (190, 186, 172)
        a[carriage[win]] = (120, 120, 120)
        a[owner[win] > 0] = (150, 96, 64)
        if moved:
            a[np.isin(owner[win], list(moved))] = (235, 150, 40)
        if trim is not None:
            a[trim[win]] = (220, 40, 40)
        o = owner[win]
        edge = np.zeros(o.shape, bool)                  # a dark line between two buildings
        edge[:, 1:] |= (o[:, 1:] != o[:, :-1]) & (o[:, 1:] > 0) & (o[:, :-1] > 0)
        edge[1:, :] |= (o[1:, :] != o[:-1, :]) & (o[1:, :] > 0) & (o[:-1, :] > 0)
        a[edge] = (60, 30, 20)
        pics.append(Image.fromarray(a).resize(((x1 - x0) * SCALE, (y1 - y0) * SCALE), Image.NEAREST))
    w, h = pics[0].size
    out = Image.new("RGB", (w * len(pics) + 8 * (len(pics) - 1), h), (20, 20, 20))
    for k, p in enumerate(pics):
        out.paste(p, (k * (w + 8), 0))
    d = ImageDraw.Draw(out)
    for k, label in enumerate(("without the fixes", "with")[:len(pics)]):
        d.rectangle([k * (w + 8), 0, k * (w + 8) + 120, 14], fill=(20, 20, 20))
        d.text((k * (w + 8) + 4, 2), label, fill=(255, 255, 255))
    out.save(path)


def main() -> int:
    map_dir, area = sys.argv[1], sys.argv[2]
    name = os.path.basename(os.path.normpath(map_dir))
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else \
        os.path.join(HERE, "..", "..", "out", "roadgraph", "fix_effects", name)
    os.makedirs(out, exist_ok=True)
    keep = os.path.join(out, "placed.pkl")              # the two placements, for drawing again (--again)
    if "--again" in sys.argv and os.path.exists(keep):
        f0, f1, trim, pushed, block_of = pickle.load(open(keep, "rb"))
    else:
        B.LANE_FIXES = False                            # trim and push alone
        _P0, f0, _t0 = placed(map_dir, area, False)
        P1, f1, trim = placed(map_dir, area, True)
        B.STREET_FIXES = B.LANE_FIXES = True
        pushed = {i + 1: tuple(m["how"]["pushed"]) for i, m in enumerate(P1.mine)
                  if (m.get("how") or {}).get("pushed")}
        block_of = dict(P1.at.block_of)
        pickle.dump((f0, f1, trim, pushed, block_of), open(keep, "wb"))
    H, W = f1.shape
    _links, _paths, _proj, owner_r, half, _town, _chosen = pickle.load(
        open(os.path.join(map_dir, f"{name}_roadgraph_state.pkl"), "rb"))
    carriage = owner_r[:H, :W] != 0
    for x, y in half:
        if 0 <= y < H and 0 <= x < W:
            carriage[y, x] = True
    rs = np.load(B.roadside_file(map_dir, name))
    pave = rs["verge"] | rs["pavement"]
    t0, t1 = touching(f0), touching(f1)
    lost = sorted(t0 - t1)
    lost_pushed = [p for p in lost if p[0] in pushed or p[1] in pushed]
    same_block = [p for p in lost_pushed if block_of.get(p[0] - 1) == block_of.get(p[1] - 1)]
    new = sorted(p for p in t1 - t0 if p[0] in pushed or p[1] in pushed)
    by_dist = {}
    for d in pushed.values():
        k = abs(d[0]) + abs(d[1])
        by_dist[k] = by_dist.get(k, 0) + 1
    # pavement runs cut by the trim
    lab0, n0 = ndimage.label(pave, np.ones((3, 3), bool))
    after = pave & ~(trim if trim is not None else False)
    broken = []
    for k in np.unique(lab0[trim]) if trim is not None and trim.any() else []:
        if k == 0:
            continue
        piece = (lab0 == k) & after
        lab1, n1 = ndimage.label(piece, np.ones((3, 3), bool))
        sizes = np.bincount(lab1.ravel())[1:]
        small = int((sizes < PAVE_PIECE).sum())
        if n1 >= 2 or small:
            ys, xs = np.nonzero((lab0 == k) & trim)
            broken.append({"run": int(k), "pieces": int(n1), "small pieces": small,
                           "trimmed": int(len(ys)), "at": (int(xs.mean()), int(ys.mean()))})
    rep = {"buildings pushed": len(pushed), "pushed by (tiles)": by_dist,
           "party walls lost": len(lost), "...where one was pushed": len(lost_pushed),
           "...of them in one block (a terrace or row)": len(same_block),
           "pushed and newly touching another building": len(new),
           "pavement runs cut by the trim": len(broken), "trimmed squares": int(trim.sum()) if trim is not None else 0,
           "pavement runs before": int(n0)}
    md = [f"{name}: what trim and push do besides (blocks.place without and with STREET_FIXES).", ""]
    md += [f"- {k}: {v}" for k, v in rep.items()]
    md += ["", "Pictures: party_wall.png, pushed_into.png, pavement.png (without | with; the moved building orange, "
           "trimmed squares red)."]

    def centre_of(pair, owner):
        """Where the two buildings meet (or come nearest)."""
        a, b = (owner == pair[0]), (owner == pair[1])
        ring = np.ones((3, 3), bool)
        meet = ndimage.binary_dilation(a, ring, iterations=2) & ndimage.binary_dilation(b, ring, iterations=2)
        ys, xs = np.nonzero(meet if meet.any() else a | b)
        return int(xs.mean()), int(ys.mean())
    area = np.bincount(f0.ravel())

    def smallest(pairs):
        return min(pairs, key=lambda p: int(area[p[0]] + area[p[1]]))

    def box(cx, cy):
        return max(0, cx - CROP), max(0, cy - CROP), min(W, cx + CROP), min(H, cy + CROP)
    ex = {}
    if same_block or lost_pushed:
        p = smallest(same_block or lost_pushed)
        ex["party_wall"] = p
        cx, cy = centre_of(p, f0)
        picture(os.path.join(out, "party_wall.png"), box(cx, cy),
                [(f0, set(p), None, carriage, pave), (f1, set(p), trim, carriage, pave & ~trim)])
    if new:
        p = smallest(new)
        ex["pushed_into"] = p
        cx, cy = centre_of(p, f1)
        picture(os.path.join(out, "pushed_into.png"), box(cx, cy),
                [(f0, set(p), None, carriage, pave), (f1, set(p), trim, carriage, pave & ~trim)])
    if broken:
        b = max(broken, key=lambda r: (r["pieces"] + r["small pieces"], r["trimmed"]))
        ex["pavement"] = b
        picture(os.path.join(out, "pavement.png"), box(*b["at"]),
                [(f0, set(), None, carriage, pave), (f1, set(), trim, carriage, pave & ~trim)])
    for k, v in ex.items():
        md.append(f"- {k}: {v}")
    open(os.path.join(out, "effects.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump({"report": rep, "lost": lost_pushed, "new": new, "broken": broken, "examples": ex},
              open(os.path.join(out, "effects.json"), "w"), indent=1, default=str)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
