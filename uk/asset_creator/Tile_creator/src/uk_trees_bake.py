"""English trees baked in Blender: every species, size, season and slot of uk_trees.py's sheets.

    python uk_trees_bake.py [--only oak,ash] [--sizes n,j,xl,xxl] [--samples 28] [--keep]
        -> build/sheets/other/<sheet>.png + .slots.json (uk_trees.sheet_name, the same layout)

The skeleton, clumps and palettes are uk_trees.py's (uk_trees.Tree); the drawing is Blender's
(uk_trees_blender.py): tapered tube wood and alpha leaf cards, orthographic at the game's view, lit
from the top left. Every frame is rendered (bare and snow too), so the trunk is the same in every
season. Each render is box-filtered down to the frame, its alpha cut hard as vanilla's.

Leaf colour: uk_trees' palettes (2/3 of the way to the photos, held in vanilla's range) pulled
further to vanilla red maple's hue (about 104 degrees) and its saturation, as the review asked: the
render's sky greys a colour, so the cards carry a little more saturation than the target.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

import uk_trees as U
from sheet_paths import sheet_file

BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(U.ROOT, "build", "blender_trees")
SS = {"n": 3, "j": 2, "xl": 2, "xxl": 2}
THREADS = 4
MAPLE_HUE, HUE_KEEP = 104.0, 0.35          # vanilla red maple's leaves; the share of our hue's offset kept
SAT = (0.30, 0.40)              # vanilla summer crowns: 0.32-0.41


def leaf_colour(c, autumn=False):
    if autumn:
        return [float(v) for v in c]
    h, s, v = colorsys.rgb_to_hsv(*(np.asarray(c, float) / 255))
    h = (MAPLE_HUE + (h * 360 - MAPLE_HUE) * HUE_KEEP) / 360
    s = min(max(s, SAT[0]), SAT[1])
    v = min(1.0, v * 1.35)                       # vanilla summer medians 62-108: ours were 33-59
    return [float(x) * 255 for x in colorsys.hsv_to_rgb(h, s, v)]


def leaf_cards(out_dir):
    """A card per leaf shape: a few leaves of the shape, white, on alpha (tinted in Blender)."""
    S = 128
    for name, polys in U.SHAPES.items():
        im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        rng = np.random.default_rng(3)
        n = 1 if name == "willow" else (3 if name in ("hc", "palm", "ash") else 5)
        for _k in range(n):
            ang = rng.uniform(0, 2 * math.pi) if name != "willow" else math.pi / 2
            x, y = S / 2 + rng.normal(0, S * 0.1 * (n > 1)), S / 2 + rng.normal(0, S * 0.1 * (n > 1))
            sc_ = S * (0.42 if n == 1 else 0.24)
            for poly in polys:
                c, s_ = math.cos(ang), math.sin(ang)
                p = poly @ np.array([[c, s_], [-s_, c]]) * sc_
                g = int(rng.uniform(215, 255))
                dr.polygon([(x + u, y + v) for u, v in p], fill=(g, g, g, 255))
        im.save(os.path.join(out_dir, f"leaf_{name}.png"))


def chains(t):
    """The skeleton as continuous chains (one swept tube each in Blender): from the root the thickest child
    carries a chain on; every other child starts one at its parent's node (a collar there, 1.3 times its
    own radius at most). Then the extra pieces (spurs, buttresses, willow strands) joined end to end."""
    P, kids, rad, nt = t.P, t.kids, t.rad, t.n_trunk
    out = []
    low = max(0.4, t.clear * 0.55) if t.s["shape"] != "weep" else -1
    dropped = set()
    stack = [(0, None)]
    while stack:
        i, start = stack.pop()
        if start is not None and start in dropped:       # a child of a dropped limb: drop it too
            j = i
            todo = [i]
            while todo:
                j = todo.pop(); dropped.add(j); todo += kids[j]
            continue
        pts, rs, nodes = [], [], []
        if start is not None:
            pts.append(P[start]); rs.append(min(rad[start], rad[i] * 1.3))
        while True:
            pts.append(P[i]); rs.append(rad[i]); nodes.append(i)
            if not kids[i]:
                break
            ks = sorted(kids[i], key=lambda k: -rad[k])
            for k in ks[1:]:
                stack.append((k, i))
            i = ks[0]
        trunk = start is None
        if not trunk and min(p[2] for p in pts) < low and t.P[nodes[0]][2] > 0:
            dropped.update(nodes)                         # a limb hooking down under the crown (the parkland oak's)
            continue
        out.append(dict(pts=[list(map(float, p)) for p in pts], rad=[float(r) for r in rs],
                        kind="trunk" if trunk else ("limb" if max(rs) > 1.4 / U.PX else "twig"), tip=True))
    t._kept = np.array([P[j] for j in range(len(P)) if j not in dropped])
    extra = t.segs[len(P) - 1:]
    cur = None
    for a, b, r0, r1, k, _ta, _tb in extra:
        if cur is not None and np.allclose(cur["pts"][-1], b * 0 + a) and cur["kind"] == ("strand" if k == "strand" else cur["kind"]):
            cur["pts"].append(list(map(float, b))); cur["rad"].append(float(r1))
            continue
        cur = dict(pts=[list(map(float, a)), list(map(float, b))], rad=[float(r0), float(r1)],
                   kind={"strand": "strand", "trunk": "trunk", "root": "trunk"}.get(k, "twig"), tip=k != "trunk")
        out.append(cur)
    return out


def tree_data(t):
    segs = [[list(map(float, a)), list(map(float, b)), float(r0), float(r1), k] for a, b, r0, r1, k, _ta, _tb in t.segs]
    chs = chains(t)
    from scipy.spatial import cKDTree
    kd = cKDTree(t._kept)                                  # no clump floating off the skeleton (the sycamore's)
    clumps = [[list(map(float, c)), float(r)] for c, r in t.clumps if kd.query(c)[0] < r * 1.3 + t.D]
    zs = t.P[:t.n_trunk, 2]
    rc = float(np.interp(1.2, zs, t.rad[:t.n_trunk]))
    ctr = t.P[int(np.argmin(np.abs(zs - 1.2)))]
    return dict(H=float(t.H), R=float(t.R), C=float(t.C), zc=float(t.zc), segs=segs,
                clumps=clumps,
                strands=[[list(map(float, p)) for p in st] for st in t.strands], chains=chs,
                cut=[[float(ctr[0]), float(ctr[1])], rc])


def frames_for(size, out):
    """(slot, tree, wood, snow, season) for a sheet: uk_trees' layout."""
    F = []
    if size == "n":
        for st in range(4):
            F += [(st, st, "full", False, None), (4 + st, st, "full", True, None)]
            F += [(8 + 4 * k + st, st, "full", False, se) for k, se in enumerate(U.SEASONS)]
    elif size == "j":
        for c in range(2):
            F += [(c, c, "full", False, None), (2 + c, c, "full", True, None)]
            F += [(4 + 2 * k + c, c, "full", False, se) for k, se in enumerate(U.SEASONS)]
    else:
        F += [(0, 0, "full", False, None), (1, 0, "full", True, None),
              (6, 0, "treetop", False, None), (7, 0, "treetop", True, None)]
        F += [(2 + k, 0, "full", False, se) for k, se in enumerate(U.SEASONS)]
        F += [(8 + k, 0, "treetop", False, se) for k, se in enumerate(U.SEASONS)]
        F += [(12, 0, "stump", False, None), (13, 0, "stump", True, None), (14, 0, "stump", False, None),
              (15, 0, "burnt", False, None), (16, 0, "burnt", True, None)]
    return [dict(slot=s, tree=t, wood=w, snow=sn, season=se, out=os.path.join(out, f"{s:02d}.png").replace("\\", "/"))
            for s, t, w, sn, se in F]


def bake(sp, size, samples=28):
    fw, fh = U.FRAMES[size]
    sheet = U.sheet_name(sp, size)
    out = os.path.join(WORK, sheet)
    os.makedirs(out, exist_ok=True)
    s = U.SPECIES[sp]
    trees = U.make_trees(sp, size)
    pal = {k: [[x * s.get("lum", 1.0) for x in leaf_colour(c, k == "autumn")] for c in v] for k, v in s["pal"].items()}
    job = dict(frame=[fw, fh], ss=SS[size], px=U.PX, foot=U.FOOT, samples=samples, dir=WORK.replace("\\", "/"),
               species=dict(pal=pal, dens=s["dens"], leaf=s["leaf"], shape=s["shape"], bark=[float(v) for v in s["bark"]],
                            twig=[float(v) for v in s.get("twig", s["bark"])], autumn_green=s.get("autumn_green", 0.2),
                            card=s.get("card", 1.0), ndens=s.get("ndens", 1.0), lum=s.get("lum", 1.0)),
               trees=[tree_data(t) for t in trees], frames=frames_for(size, out))
    jp = os.path.join(out, "job.json")
    json.dump(job, open(jp, "w"))
    t0 = time.time()
    # 4 CPU threads at below-normal priority (the GPU, OptiX, does the rendering): other work goes on beside it
    r = subprocess.run([BLENDER, "-b", "-t", str(THREADS), "-P", os.path.join(HERE, "uk_trees_blender.py"), "--", jp],
                       capture_output=True, text=True, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    if r.returncode != 0 or "Traceback" in r.stdout + r.stderr:
        print((r.stdout + r.stderr)[-3000:])
        raise SystemExit(f"blender failed on {sheet}")
    rows = 3 if size != "j" else 2
    img = Image.new("RGBA", (8 * fw, rows * fh), (0, 0, 0, 0))
    for fr in job["frames"]:
        im = Image.open(fr["out"]).convert("RGBA").resize((fw, fh), Image.BOX)
        a = np.asarray(im).copy()
        al = a[..., 3].astype(float)
        a[..., 3] = np.clip((al - 24) * 255 / 120, 0, 255).astype(np.uint8)   # firm, but a twig's tip fades
        img.paste(Image.fromarray(a), ((fr["slot"] % 8) * fw, (fr["slot"] // 8) * fh))
    img.save(sheet_file(sheet + ".png"))
    slots = [{"props": U.props(sp, size, i, sheet), "frame": [fw, fh]} if any(f["slot"] == i for f in job["frames"]) else None
             for i in range(8 * rows)]
    json.dump(slots, open(sheet_file(sheet + ".slots.json"), "w"))
    print(f"baked {sheet}: {len(job['frames'])} frames, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(U.SPECIES))
    ap.add_argument("--sizes", default="n,j,xl,xxl")
    ap.add_argument("--samples", type=int, default=28)
    ap.add_argument("--keep", action="store_true", help="keep the full-size renders")
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    leaf_cards(WORK)
    for sp in a.only.split(","):
        for size in a.sizes.split(","):
            if size in U.SPECIES[sp].get("sizes", U.FRAMES):
                bake(sp, size, a.samples)
                if not a.keep:
                    shutil.rmtree(os.path.join(WORK, U.sheet_name(sp, size)), ignore_errors=True)


if __name__ == "__main__":
    main()
