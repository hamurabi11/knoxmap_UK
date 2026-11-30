"""PLAN P2: a back garden laid out by CP-SAT from its type (gardens.json).

    python garden_layout.py --demo <map> [N]   -> Building_types/out/gardens/demo_<map>.png (N real gardens)

A garden (measure.py's masks: its squares, paving, trees, the house, the back doors) gets a type from the
'choose' rules (era, form, size; seeded by the house, so a rebuild is the same), then each of the type's
zones is a rectangle placed among its candidates: every position and size inside the garden, clear of its
trees, its paving (but the patio and yard) and the doorway, and where the zone's 'at' says (at the door,
against the far fence, in the sun, in the open...). The model takes the candidates with the best score -
the type's weight, plus how far, sunny or open each is, a little seeded jitter - none overlapping, each
zone within its count. What is left is lawn (or the type's ground).

Laid out as a garden is, not scattered (user 2026-11-12: "single tiles everywhere"): beds a band one or two
squares deep round the inside of the fences (the type's 'beds' and, of its homes, 'beds_share'), the small
pieces in them (zones 'at' "bed": conifers, gnomes, pampas, bird bath, fruit tree - placed here, not by the
model), the lawn's own zones clear of them; the paths straight, with few turns, from the patio to every
zone a path leads to, one network ('spine': a path down the garden too).
"""
from __future__ import annotations

import json
import os
import random
import sys
import zlib
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "gardens.json"), encoding="utf-8"))
TOP_K = 250          # candidates kept a zone (best scored)
BED2_MIN = 120       # a garden smaller than this has beds one square deep at most
PATH_TO = ("shed", "greenhouse", "veg", "compost", "bench", "play", "cold_frame", "pond", "sandpit")
STEP = {1: 1.0, 2: 5.0, 4: 4.0, 3: 0.3}      # a path's cost a square: lawn, bed (back, front), path already
TURN = 3.0                                   # ...and a turn: straight runs, L-bends
CROSS = ndimage.generate_binary_structure(2, 1)


@dataclass
class Plan:
    kind: str
    zones: list = field(default_factory=list)      # (zone, x, y, w, h)
    ground: np.ndarray | None = None               # per square: 0 outside, 1 lawn/ground, 2 bed (its back row,
                                                   # by the fence), 3 path, 4 bed (front row)


def seed_of(key: str) -> int:
    return zlib.crc32(key.encode())


def choose_type(g: dict) -> str:
    rng = random.Random(seed_of(g["file"]) ^ 0x6A5D)
    # (flats2 package) a block of flats' own garden type (its style's flats `green`, Build's rows)
    own = T["types"].get(g.get("green") or "")
    if own and own.get("area", [0, 10 ** 9])[0] <= g["area"] <= own.get("area", [0, 10 ** 9])[1]:
        return g["green"]
    for rule in T["choose"]:
        if "area_min" in rule and g["area"] < rule["area_min"]:
            continue
        if "area_max" in rule and g["area"] > rule["area_max"]:
            continue
        if "era" in rule and g["era"] not in rule["era"]:
            continue
        if "form" in rule and g["form"] not in rule["form"]:
            continue
        fit = {k: w for k, w in rule["weights"].items()
               if T["types"][k].get("area", [0, 10 ** 9])[0] <= g["area"] <= T["types"][k].get("area", [0, 10 ** 9])[1]}
        if not fit:
            continue
        kinds, weights = zip(*fit.items())
        return rng.choices(kinds, weights=weights)[0]
    return "family"


def _frame(g: dict):
    """The garden's arrays, cropped to max_side round the house side (a big garden's far end stays lawn)."""
    garden, house = g["garden"], g["house"]
    side = T["solver"]["max_side"]
    H, W = garden.shape
    if H <= side and W <= side:
        return garden, g["paved"], g["trees"], house, g["doors"], (0, 0)
    hy, hx = np.nonzero(house)
    cy, cx = int(hy.mean()), int(hx.mean())
    y0 = int(np.clip(cy - side // 2, 0, max(0, H - side)))
    x0 = int(np.clip(cx - side // 2, 0, max(0, W - side)))
    sl = (slice(y0, y0 + side), slice(x0, x0 + side))
    doors = [(x - x0, y - y0) for x, y in g["doors"] if x0 <= x < x0 + side and y0 <= y < y0 + side]
    return garden[sl], g["paved"][sl], g["trees"][sl], house[sl], doors, (x0, y0)


def layout(g: dict, kind: str | None = None) -> Plan:
    from ortools.sat.python import cp_model
    kind = kind or choose_type(g)
    spec = T["types"][kind]
    garden, paved, trees, house, doors, off = _frame(g)
    H, W = garden.shape
    rng = random.Random(seed_of(g["file"]))
    inside = garden & ~trees
    outside = ~garden
    # beyond the arrays is outside too where they end at the garden's own box (its fences mostly run
    # there: unpadded, a greenhouse stood on a plot line in 230 of 413 cases on Alton, 2026-11-11), not
    # where _frame cut a big garden short (that line is lawn)
    H0, W0 = g["garden"].shape
    ends = ((off[1] == 0, off[1] + H == H0), (off[0] == 0, off[0] + W == W0))
    edge = garden & ndimage.binary_dilation(np.pad(outside | house, 1, constant_values=ends), CROSS)[1:-1, 1:-1] & ~house
    wall = garden & ndimage.binary_dilation(house, CROSS)
    fence = edge & ~wall
    far = ndimage.distance_transform_edt(~house) if house.any() else np.ones((H, W))
    far = far / max(1.0, float(far[garden].max()) if garden.any() else 1.0)
    shade = ndimage.binary_dilation(trees, iterations=2)
    sun = far - 0.5 * shade                       # the house's and the trees' shade: further and clear is sunnier
    openness = ndimage.distance_transform_edt(garden)
    keep = np.zeros((H, W), bool)                 # the doorway: its square and those round it
    for x, y in doors:
        keep[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
    door_sq = np.zeros((H, W), bool)
    for x, y in doors:
        door_sq[y, x] = True
    near_door = ndimage.binary_dilation(door_sq, CROSS) if door_sq.any() else wall
    wts = T["weights"]
    cands = []                                    # (zone, x, y, w, h, score, cells)
    integral = lambda m: np.pad(m.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)  # noqa: E731
    I_in, I_pv, I_keep = integral(inside), integral(paved), integral(keep)
    I_fence, I_wall, I_near = integral(ndimage.binary_dilation(fence, CROSS) & garden), integral(wall), integral(near_door)
    I_edge = integral(edge)
    # the beds: a band round the inside of the fences (and along the house, but its doorway), for the
    # type's share of its homes
    bed_w = int(spec.get("beds", 0))
    if bed_w and random.Random(f"{g['file']}|beds").random() >= spec.get("beds_share", 1.0):
        bed_w = 0
    if bed_w > 1 and int(garden.sum()) < BED2_MIN:
        bed_w = 1
    band = np.zeros((H, W), bool)
    fdist = np.zeros((H, W), np.int32)
    if bed_w:
        fdist = ndimage.distance_transform_cdt(~np.pad(outside, 1, constant_values=ends),
                                               metric="taxicab")[1:-1, 1:-1]
        band = inside & ~paved & ~keep & ~near_door & (fdist <= bed_w)
    I_band = integral(band)
    in_bed = {z for z in spec["zones"] if T["zones"][z]["at"] == "bed"} if bed_w else set()

    def box_sum(I, x, y, w, h):
        return int(I[y + h, x + w] - I[y, x + w] - I[y + h, x] + I[y, x])
    for zone, (lo, hi, weight) in spec["zones"].items():
        z = T["zones"][zone]
        if zone in in_bed:
            continue                              # placed in the beds, below
        if not lo and random.Random(f"{g['file']}|{zone}").random() >= z.get("share", 1.0):
            continue                              # a zone only some homes have (its share of them)
        if "eras" in z and g.get("era") not in z["eras"]:
            continue                              # ...or only some houses (an outside WC: an old terrace's)
        sizes = {tuple(s) for s in z["sizes"]} | {(s[1], s[0]) for s in z["sizes"]}
        zc = []
        for w, h in sizes:
            if w > W or h > H:
                continue
            for y in range(H - h + 1):
                for x in range(W - w + 1):
                    if box_sum(I_in, x, y, w, h) != w * h:
                        continue
                    at = "fence" if z["at"] == "bed" else z["at"]     # no beds: against the fence
                    if at in ("door",):
                        if not (box_sum(I_near, x, y, w, h) or (not doors and box_sum(I_wall, x, y, w, h))):
                            continue
                    else:
                        if box_sum(I_pv, x, y, w, h) or box_sum(I_keep, x, y, w, h):
                            continue
                    if at in ("far_fence", "sunny_fence", "fence", "far_corner") and not box_sum(I_fence, x, y, w, h):
                        continue
                    if at == "house_wall" and not box_sum(I_wall, x, y, w, h):
                        continue
                    if at in ("open", "middle", "sunny_open") and (box_sum(I_edge, x, y, w, h)
                                                                    or box_sum(I_band, x, y, w, h)):
                        continue                  # the lawn's own: clear of the fences and the beds
                    sl = (slice(y, y + h), slice(x, x + w))
                    score = weight * 10 + wts["per_square"] * w * h * (3 if zone in ("patio", "yard", "veg") else 1)
                    if at in ("far_fence", "far_corner"):
                        score += wts["far"] * 10 * float(far[sl].mean())
                    if at in ("sunny", "sunny_fence", "sunny_open"):
                        score += wts["sun"] * 10 * float(sun[sl].mean())
                    if at == "middle":
                        score += wts["open"] * float(openness[sl].mean())
                    score += rng.random() * 2
                    zc.append((zone, x, y, w, h, score))
        zc.sort(key=lambda c: -c[5])
        cands += zc[:TOP_K]
    m = cp_model.CpModel()
    xs = [m.NewBoolVar(f"c{i}") for i in range(len(cands))]
    cover = {}
    for i, (_z, x, y, w, h, _s) in enumerate(cands):
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                cover.setdefault((xx, yy), []).append(xs[i])
    for vs in cover.values():
        if len(vs) > 1:
            m.Add(sum(vs) <= 1)
    for zone, (lo, hi, _w) in spec["zones"].items():
        vs = [xs[i] for i, c in enumerate(cands) if c[0] == zone]
        if vs:
            m.Add(sum(vs) <= hi)
            if lo:
                m.Add(sum(vs) >= min(lo, 1) if len(vs) < lo else sum(vs) >= lo)
    m.Maximize(sum(int(c[5] * 10) * xs[i] for i, c in enumerate(cands)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = T["solver"]["seconds"]
    solver.parameters.num_workers = T["solver"]["workers"]
    st = solver.Solve(m)
    plan = Plan(kind)
    taken = np.zeros((H, W), bool)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for i, c in enumerate(cands):
            if solver.Value(xs[i]):
                zone, x, y, w, h, _s = c
                plan.zones.append((zone, x + off[0], y + off[1], w, h))
                taken[y:y + h, x:x + w] = True
    # The ground: the type's (lawn, flags, gravel, long grass), the beds (back row by the fence, front row),
    # the small pieces in them, the paths
    gr = np.where(garden, 1, 0).astype(np.int8)
    bed = band & ~taken
    gr[bed & (fdist <= 1)] = 2
    gr[bed & (fdist > 1)] = 4
    if in_bed and bed.any():
        _bed_items(plan, spec, in_bed, gr, taken, off, house, g, rng)
    if spec.get("path"):
        starts = [(x, y) for z_, zx, zy, w, h in plan.zones if z_ in ("patio", "yard")
                  for y in range(zy - off[1], zy - off[1] + h)
                  for x in range(zx - off[0], zx - off[0] + w)] or list(doors)
        goals = []
        for z_, zx, zy, w, h in plan.zones:
            if z_ in PATH_TO:
                x0, y0 = zx - off[0], zy - off[1]
                goals.append({(x, y) for x in range(x0 - 1, x0 + w + 1) for y in range(y0 - 1, y0 + h + 1)
                              if (x0 <= x < x0 + w) != (y0 <= y < y0 + h)})     # the squares beside it
        if spec.get("spine"):
            lawn = garden & ~taken & ~trees
            if lawn.any():
                top = float(far[lawn].max())
                goals.append({(int(x), int(y)) for y, x in zip(*np.nonzero(lawn & (far >= top - 0.05)))})
        if starts:
            gr = _paths(gr, taken | trees, starts, goals, far)
    full = np.zeros(g["garden"].shape, np.int8)
    full[g["garden"]] = 1
    full[off[1]:off[1] + H, off[0]:off[0] + W] = np.where(garden, gr, full[off[1]:off[1] + H, off[0]:off[0] + W])
    if bed_w and (H, W) != g["garden"].shape:
        # a big garden's beds go all round it, past the part the model laid out (its far end is lawn)
        G = g["garden"]
        fd = ndimage.distance_transform_cdt(~np.pad(~G, 1, constant_values=True), metric="taxicab")[1:-1, 1:-1]
        framed = np.zeros(G.shape, bool)
        framed[off[1]:off[1] + H, off[0]:off[0] + W] = True
        more = G & ~g["trees"] & ~g["paved"] & ~framed & (full == 1) & (fd <= bed_w)
        full[more & (fd <= 1)] = 2
        full[more & (fd > 1)] = 4
    plan.ground = full
    return plan


def _bed_items(plan, spec, in_bed, gr, taken, off, house, g, rng) -> None:
    """The small pieces into the beds, as many as the type's range (seeded), each a square of its own and
    none beside another: conifers and fruit trees at the back (conifers on the beds' corners first), gnomes,
    pampas and the bird bath at the front, nearest the house first."""
    H, W = gr.shape
    back = [(int(x), int(y)) for y, x in zip(*np.nonzero(gr == 2))]
    front = [(int(x), int(y)) for y, x in zip(*np.nonzero(gr == 4))] or back
    near = ndimage.distance_transform_edt(~house) if house.any() else np.zeros((H, W))
    outside = gr == 0

    def corner(c):
        x, y = c
        return sum(1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                   if not (0 <= x + dx < W and 0 <= y + dy < H) or outside[y + dy, x + dx])
    order = {"conifers": sorted(back, key=lambda c: (-corner(c), rng.random())),
             "fruit_tree": sorted(back, key=lambda c: rng.random()),
             "gnomes": sorted(front, key=lambda c: (near[c[1], c[0]], rng.random())),
             "bird_table": sorted(front, key=lambda c: near[c[1], c[0]] + 6 * rng.random()),
             "pampas": sorted(front, key=lambda c: rng.random())}
    for zone in sorted(in_bed):
        lo, hi, _w = spec["zones"][zone]
        want = random.Random(f"{g['file']}|{zone}|n").randint(lo, hi)
        for x, y in order.get(zone, back):
            if want <= 0:
                break
            if taken[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any():
                continue
            taken[y, x] = True
            plan.zones.append((zone, x + off[0], y + off[1], 1, 1))
            want -= 1


def _paths(gr, block, starts, goals, far):
    """Paths from the patio (or the door) to each goal (the squares beside a zone; the garden's far end),
    nearest first, each joining the network laid so far: the cheapest way with a cost on every turn, so
    they run straight and bend square (STEP, TURN)."""
    import heapq
    H, W = gr.shape
    net = set(starts)
    D = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def route(goal):
        best, prev, pq = {}, {}, []
        for x, y in net:
            best[(x, y, 4)] = 0.0
            heapq.heappush(pq, (0.0, x, y, 4))
        while pq:
            c, x, y, d = heapq.heappop(pq)
            if c > best.get((x, y, d), 1e18):
                continue
            if (x, y) in goal:
                out, st = [], (x, y, d)
                while st in prev:
                    out.append(st[:2])
                    st = prev[st]
                return out
            for k, (dx, dy) in enumerate(D):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H) or gr[ny, nx] == 0 or block[ny, nx]:
                    continue
                nc = c + STEP.get(int(gr[ny, nx]), 1.0) + (TURN if d not in (4, k) else 0.0)
                if nc < best.get((nx, ny, k), 1e18):
                    best[(nx, ny, k)] = nc
                    prev[(nx, ny, k)] = (x, y, d)
                    heapq.heappush(pq, (nc, nx, ny, k))
        return []
    for goal in sorted(goals, key=lambda gl: min((far[y, x] for x, y in gl if 0 <= x < W and 0 <= y < H),
                                                 default=9.0)):
        goal = {(x, y) for x, y in goal if 0 <= x < W and 0 <= y < H and gr[y, x] and not block[y, x]}
        if not goal or goal & net:
            continue
        for x, y in route(goal):
            gr[y, x] = 3
            net.add((x, y))
    return gr


ZONE_COLOURS = {"patio": (200, 190, 180), "yard": (170, 170, 165), "shed": (120, 80, 40), "greenhouse": (190, 230, 230),
                "veg": (120, 90, 50), "cold_frame": (160, 210, 200), "compost": (70, 50, 30), "water_butt": (40, 60, 120),
                "pond": (60, 110, 200), "rockery": (150, 140, 130), "play": (230, 70, 70), "sandpit": (230, 210, 140),
                "airer": (250, 250, 250), "bins": (40, 40, 40), "coal_bunker": (60, 60, 70), "outside_wc": (180, 60, 60),
                "bench": (150, 100, 60), "bird_table": (110, 70, 40), "gnomes": (240, 40, 40), "conifers": (20, 80, 40),
                "pampas": (230, 220, 170), "fruit_tree": (40, 140, 40), "junk": (200, 120, 200), "trampoline": (40, 40, 160),
                "prop_line": (230, 230, 230), "hutch": (170, 110, 60)}
GROUND_COLOURS = {"lawn": (110, 170, 80), "flags": (175, 175, 170), "gravel": (200, 190, 160), "long_grass": (140, 160, 70)}


def picture(g: dict, plan: Plan, s: int = 8):
    from PIL import Image, ImageDraw
    H, W = g["garden"].shape
    img = np.full((H, W, 3), 235, np.uint8)
    base = GROUND_COLOURS[T["types"][plan.kind]["ground"]]
    img[plan.ground == 1] = base
    img[plan.ground == 2] = (150, 70, 130)
    img[plan.ground == 4] = (200, 120, 180)
    img[plan.ground == 3] = (215, 205, 190)
    img[g["paved"]] = (190, 180, 180)
    img[g["house"]] = (80, 90, 130)
    img[g["trees"]] = (20, 100, 30)
    for zone, x, y, w, h in plan.zones:
        img[y:y + h, x:x + w] = ZONE_COLOURS.get(zone, (255, 0, 255))
    for x, y in g["doors"]:
        img[y, x] = (255, 0, 0)
    im = Image.fromarray(img).resize((W * s, H * s), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for zone, x, y, w, h in plan.zones:
        d.rectangle([x * s, y * s, (x + w) * s - 1, (y + h) * s - 1], outline=(0, 0, 0))
        d.text((x * s + 1, y * s), zone[:6], fill=(0, 0, 0))
    d.rectangle([0, 0, W * s, 11], fill=(255, 255, 255))
    d.text((2, 0), f"{plan.kind} {g['era']}/{g['form']} {g['area']}", fill=(0, 0, 0))
    return im


def demo(name: str, n: int = 20) -> str:
    import time
    from PIL import Image
    sys.path.insert(0, HERE)
    import measure
    rows = measure.measure(name, masks=True)
    rng = random.Random(7)
    by_type = {}
    for r in rows:
        by_type.setdefault(choose_type(r), []).append(r)
    pick = []
    while len(pick) < n and any(by_type.values()):
        for k in sorted(by_type):
            if by_type[k] and len(pick) < n:
                pick.append(by_type[k].pop(rng.randrange(len(by_type[k]))))
    ims, times = [], []
    for g in pick:
        t0 = time.time()
        plan = layout(g)
        times.append(time.time() - t0)
        im = picture(g, plan)
        im.thumbnail((360, 360))
        ims.append(im)
    cols = 5
    sheet = Image.new("RGB", (cols * 370, ((len(ims) + cols - 1) // cols) * 370), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * 370, (i // cols) * 370))
    out = os.path.join(measure.OUT, f"demo_{name}.png")
    sheet.save(out)
    print(f"{len(pick)} gardens, solve {np.mean(times):.2f}s mean, {max(times):.2f}s max -> {out}")
    return out


if __name__ == "__main__":
    if "--demo" in sys.argv:
        i = sys.argv.index("--demo")
        demo(sys.argv[i + 1], int(sys.argv[i + 2]) if len(sys.argv) > i + 2 else 20)
