"""KnoxMap UK (stairs3real package, 2026-11-19): check a built map's outside stairs (stairs3) against the
buildings and boundaries round them. For every building whose .tbx has a stairs3 stair or walkway:

- no stair, landing, tower or walkway square lies in another building's footprint (<map>_footprints.npz)
  or on another outside stair's squares;
- no fence, wall, hedge or gate piece (the fence lots, <map>_fences_*.tbx) stands on a square the stair
  stands on (its flights, landings and tower: tbx.stairs3_squares "squares");
- its foot (the square before the bottom flight) reaches the street (road, pavement, lane or path
  outside every plot) on foot, round the buildings and the stairs, not across a fence piece's edge (each
  piece by its kind: a straight piece its west or north edge, a corner both, an angled line's hidden
  piece its own edges, a gate, stile or angled picture none; a piece of no known kind both).

    python tools/check_stairs3.py output/<map> [--counts]

--counts also tells the deck and gallery blocks the map's regional data asks for (a stairs3 style whose
flats drew a deck, at least `deck_levels` storeys) by what they got: a design, "inner", or none and why
(their .tbx read back and tbx._stairs3_deck run again without the neighbours: a design then means the
neighbours or the plot kept it off; none means no walkway front fits - too short, broken by the paving,
or too few storeys). Exit 1 when a clash is found."""
from __future__ import annotations

import collections
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [PKG]
FOOT_REACH = 3000       # squares a foot's walk to the street is looked for over (fences.WAY_OUT_FLOOD)


def fence_edges(tiles) -> str:
    """The edges ("N", "W", both or none) a square's fence pieces close (fences.py's pieces)."""
    from knoxbuild import buildtiles as BT
    from knoxbuild import fences_uk as F
    if not hasattr(fence_edges, "table"):
        tbl = {}
        for s in F.STYLES.values():
            for k, v in s.items():
                tbl[BT.tile_name(F._tile(v))] = ("W" if k.startswith("west") else "N" if k.startswith("north")
                                                 else "NW" if k == "nw" else "")
        for pair in list(F.GATES.values()) + list(F.UK_WAYS.values()):
            for v in pair:
                tbl[BT.tile_name(v)] = ""
        fence_edges.table = tbl
    out = ""
    for t in tiles:
        t = BT.tile_name(t)
        sheet, _, n = t.rpartition("_")
        if t in fence_edges.table:
            e = fence_edges.table[t]
        elif sheet in (F.DIAG_SHEET, F.HEDGE_DIAG_SHEET, F.STOCK_DIAG_SHEET) and n.isdigit():
            e = {F.DIAG_INVISIBLE: "W", F.DIAG_INVISIBLE + 1: "N", F.DIAG_INVISIBLE + 2: "NW"}.get(int(n) % F.DIAG_SLOTS, "")
        else:
            e = "NW"
        out += e
    return "".join(sorted(set(out)))


def clashes(stairs: dict, owner, fence_squares: set, gates: set = frozenset()) -> dict:
    """stairs {name: {"own": footprint id, "squares": {(x, y)}, "walkway": {(x, y)}}} (map squares);
    owner a 2-D array of footprint ids (-1 none). {name: {"in_other": [...], "on_stair": [...],
    "under_fence": [...]}} for every stair with a problem."""
    out = {}
    taken = collections.defaultdict(set)
    for name, s in stairs.items():
        for sq in s["squares"] | s["walkway"]:
            taken[sq].add(name)
    H, W = owner.shape
    for name, s in stairs.items():
        bad = {"in_other": [], "on_stair": [], "under_fence": []}
        for x, y in sorted(s["squares"] | s["walkway"]):
            if 0 <= y < H and 0 <= x < W and owner[y, x] not in (-1, s["own"]):
                bad["in_other"].append((x, y))
            if len(taken[(x, y)]) > 1:
                bad["on_stair"].append((x, y))
        bad["under_fence"] = sorted((sq for sq in s["squares"] if sq in fence_squares and sq not in gates))
        if any(bad.values()):
            out[name] = bad
    return out


def reaches(foot, owner, stairs_sq: set, edges: dict, way, limit=FOOT_REACH) -> bool:
    """Whether a walk from `foot` gets to a `way` square (way[y, x] True) round the buildings (owner
    >= 0) and the stair squares, never through a closed edge (`edges` {square: "N" / "W" / "NW"})."""
    from collections import deque
    H, W = owner.shape

    def shut(x, y, nx, ny):                    # the edge between two neighbouring squares
        sq, side = ((max(x, nx), y), "W") if nx != x else ((x, max(y, ny)), "N")
        return side in edges.get(sq, "")
    seen, q = {foot}, deque([foot])
    while q and len(seen) < limit:
        x, y = q.popleft()
        if 0 <= y < H and 0 <= x < W and way[y, x] and (x, y) != foot:
            return True
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (nx, ny) in seen or not (0 <= nx < W and 0 <= ny < H):
                continue
            if owner[ny, nx] >= 0 or (nx, ny) in stairs_sq or shut(x, y, nx, ny):
                continue
            seen.add((nx, ny))
            q.append((nx, ny))
    return False


def _lots(map_dir: str, name: str) -> list:
    sys.path.insert(0, os.path.join(PKG, "tools"))
    from map_source import read_lots
    return read_lots(map_dir)


def load(map_dir: str) -> dict:
    """What the check reads from a built map folder."""
    import numpy as np
    from knoxbuild import buildtiles as BT
    from knoxbuild import fences_uk as F
    from knoxbuild.population import load_footprints
    from knoxbuild.tbx import stairs3_squares
    name = os.path.basename(os.path.normpath(map_dir))
    rows = list(csv.DictReader(open(os.path.join(map_dir, f"{name}_placements.csv"), encoding="utf-8")))
    fps = load_footprints(os.path.join(map_dir, f"{name}_footprints.npz"))
    from PIL import Image
    g = np.asarray(Image.open(os.path.join(map_dir, f"{name}.bmp")).convert("RGB"))
    H, W = g.shape[:2]
    owner = np.full((H, W), -1, dtype=np.int32)
    by_corner = {}
    for k, (x0, y0, m, _lv, _kind) in enumerate(fps):
        h, w = m.shape
        view = owner[y0:y0 + h, x0:x0 + w]
        view[m[:view.shape[0], :view.shape[1]]] = k
        by_corner[(x0, y0, w, h)] = k
    stairs = {}
    for r in rows:
        path = os.path.join(map_dir, "buildings", r["file"])
        if r.get("kind") != "apartment" or not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8").read()
        if "fixtures_stairs_uk_0" not in text:
            continue
        s3 = stairs3_squares(text)
        if not s3:
            continue
        x0, y0 = int(r["tile_x"]), int(r["tile_y"])
        stairs[r["file"]] = {"own": by_corner.get((x0, y0, int(r["width"]), int(r["height"])), -2),
                             "squares": {(x0 + x, y0 + y) for x, y in s3["squares"]},
                             "walkway": {(x0 + x, y0 + y) for x, y in s3["walkway"]},
                             "feet": [(x0 + x, y0 + y) for x, y in s3["feet"]],
                             "design": s3["design"] or "inner", "row": r}
    fence_sq, gates, edges = set(), set(), {}
    gate_tiles = {BT.tile_name(t) for pair in F.GATES.values() for t in pair}
    for t, tx, ty, base, _w, _h in _lots(map_dir, name):
        if f"{name}_fences_" not in t or base != 0:
            continue
        b = BT.parse_tbx(open(os.path.join(map_dir, "buildings", f"{t}.tbx"), encoding="utf-8").read())
        for (x, y, z), tiles in BT.compose_lots([(b, tx, ty, 0)]).items():
            if z == 0 and tiles:
                fence_sq.add((x, y))
                if any(BT.tile_name(tt) in gate_tiles for tt in tiles):
                    gates.add((x, y))
                edges[(x, y)] = "".join(sorted(set(edges.get((x, y), "") + fence_edges(tiles))))
    way = np.zeros((H, W), bool)
    from generator import pz_colors as C
    for c in (C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.PALE_CONCRETE, C.DARK_ASPHALT, C.LIGHT_ASPHALT,
              C.DIRT, C.PAVING, getattr(C, "PAVING_STONE", C.PAVING)):
        way |= np.all(g == c, axis=2)
    plots = os.path.join(map_dir, f"{name}_plots.npz")
    if os.path.exists(plots):
        with np.load(plots) as z:
            if "plot" in z and z["plot"].shape == way.shape:
                way &= z["plot"] == 0
    return {"name": name, "rows": rows, "owner": owner, "stairs": stairs, "fences": fence_sq, "gates": gates,
            "edges": edges, "way": way}


def counts(map_dir: str, data: dict) -> tuple[dict, list]:
    """The deck / gallery blocks the regional data asks for, by what they got (see the module's text)."""
    import numpy as np
    from types import SimpleNamespace as NS
    from PIL import Image
    sys.path[:0] = [os.path.join(os.path.dirname(PKG), "Building_types", "src", "regional")]
    import export_regional as X  # noqa: F401  (flats_parts)
    from knoxbuild import buildtiles as BT
    from knoxbuild import regional_uk as R
    from knoxbuild import tbx as T
    name = data["name"]
    reg = json.load(open(os.path.join(map_dir, "regional.json"), encoding="utf-8"))
    styles = {s["name"]: s for s in reg["palette"]["add"] if (s.get("flats") or {}).get("stairs3")}
    feats = json.load(open(os.path.join(map_dir, f"{name}_buildings.geojson"), encoding="utf-8"))["features"]
    idx = {str(f["properties"].get("osm_id")): i for i, f in enumerate(feats)}
    place = {r["file"]: r for r in data["rows"]}
    g = np.asarray(Image.open(os.path.join(map_dir, f"{name}_ground_base.bmp")).convert("RGB"))
    from generator import pz_colors as C
    paved_px = np.zeros(g.shape[:2], bool)
    for c in (C.PALE_CONCRETE, C.MEDIUM_ASPHALT, C.DARKEST_ASPHALT, C.DARK_ASPHALT):
        paved_px |= np.all(g == c, axis=2)
    tally, lines = collections.Counter(), []
    for oid, e in reg["buildings"].items():
        f = e.get("flats")
        if not (e.get("style") in styles and isinstance(f, dict) and f.get("stairs3") and f.get("deck")):
            continue
        if int(e.get("levels") or 1) < int(f.get("deck_levels") or 3):
            tally["too few storeys for a walkway"] += 1
            continue
        i = idx.get(oid)
        files = [fn for fn in place if i is not None and re.match(rf"{re.escape(name)}_{i:04d}(_\d\d)?\.tbx$", fn)
                 and e.get("style") in place[fn]["style"]]
        if not files:
            tally["not matched to a built .tbx"] += 1
            continue
        got = [data["stairs"][fn]["design"] for fn in files if fn in data["stairs"]]
        if got:
            design = next((d for d in got if d != "inner"), "inner")
            tally[design] += 1
            lines.append((oid, e["style"], e.get("levels"), f.get("stairs"), design, files[0]))
            continue
        # none: the block's .tbx read back and its walkway tried again without the neighbours
        why = "no walkway front fits (too short, paving, storeys)"
        for fn in files:
            text = open(os.path.join(map_dir, "buildings", fn), encoding="utf-8").read()
            b = BT.parse_tbx(text)
            x0, y0 = int(place[fn]["tile_x"]), int(place[fn]["tile_y"])
            ya, xa = max(0, y0 - 7), max(0, x0 - 7)
            ys, xs = np.nonzero(paved_px[ya:y0 + b.height + 8, xa:x0 + b.width + 8])
            paved = {(int(px) + xa - x0, int(py) + ya - y0) for py, px in zip(ys, xs)}
            sts = []
            for fl in b.floors:
                if not any(any(r) for r in fl.rooms):
                    continue
                rooms = [NS(kind=r.get("Name", ""), unit=0 if r.get("Name") in ("hall", "corridor", "landing") else 1)
                         for r in b.rooms]
                sts.append(NS(grid=fl.rooms, rooms=rooms, party=(), furniture=None,
                              doors=[(int(o["x"]), int(o["y"]), o.get("dir", "N")) for o in fl.objects if o.get("type") == "door"],
                              windows=[(int(o["x"]), int(o["y"]), o.get("dir", "N")) for o in fl.objects if o.get("type") == "window"]))
            kit = R.flatart_kit(f, R.flats2_kit(f, R.flats_kit(f)))
            if not kit or not kit.get("stairs3"):
                why = "no deck kit"
                break
            ctx = {"stairs": [(int(o["x"]), int(o["y"]), o.get("dir")) for fl in b.floors for o in fl.objects
                              if o.get("type") == "stairs"]}             # no squares round it: Build's left out
            if T._stairs3_deck(sts, kit, paved, None, {}, {}, {}, ctx):
                why = f"kept off by the neighbours or the plot (would have been {ctx['plan']['design']})"
                break
        tally["none: " + why] += 1
        lines.append((oid, e["style"], e.get("levels"), f.get("stairs"), "none: " + why, files[0]))
    return dict(tally), lines


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    want_counts = "--counts" in args
    args = [a for a in args if a != "--counts"]
    map_dir = args[0]
    data = load(map_dir)
    stairs = data["stairs"]
    bad = clashes(stairs, data["owner"], data["fences"], data["gates"])
    all_sq = set().union(*(s["squares"] for s in stairs.values())) if stairs else set()
    designs = collections.Counter(s["design"] for s in stairs.values())
    print(f"{data['name']}: {len(stairs)} buildings with a stairs3 walkway ({dict(designs)})")
    unreached = []
    for fn, s in sorted(stairs.items()):
        for foot in s["feet"]:
            if not reaches(foot, data["owner"], all_sq, data["edges"], data["way"]):
                unreached.append((fn, foot))
    for fn, b in sorted(bad.items()):
        print(f"  CLASH {fn} ({stairs[fn]['design']}): " + ", ".join(f"{k} {len(v)} {v[:4]}" for k, v in b.items() if v))
    for fn, foot in unreached:
        print(f"  foot not reached from the street: {fn} ({stairs[fn]['design']}) at {foot}")
    print(f"  clashes: {len(bad)} buildings; feet not reached: {len(unreached)}")
    if want_counts:
        tally, lines = counts(map_dir, data)
        print(f"  blocks asked for: {sum(tally.values())}: {tally}")
        for ln in lines:
            print("   ", *ln)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
