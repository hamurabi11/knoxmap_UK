"""KnoxMap UK guard (WORKPLAN GUARD-1, 2026-11-20): has a build or an upstream merge quietly undone UK work?

Read off a compiled map (its lots and its ground picture), after every compile and after every upstream merge:

- **American street furniture: none.** Upstream's Generate and Build lay Erika's mph signs, mailboxes, pillar
  hydrants, US street lamps and storm drains, Knox Kiosks and blue collection boxes; on a UK map each is taken
  off or swapped (knoxbuild/yards.py, worlded/patch_rules_roads.py). The 1.8.5.8 merge brought four of them
  back unnoticed for a week (LOG 2026-11-19 #3).
- **No plots cut into farmland:** upstream's field colours (DIRT_ROWS) nowhere in the ground picture
  (generator/renderer.py, KNOXMAP_UK_FIELDS).
- **UK sheets not fallen:** every `*_uk_NN` sheet's tile count against the map's baseline
  (`<map>/uk_guard.json`): a sheet gone, or down by more than FALL, fails. A sheet is a kind of thing (road
  signs, lamps, lock-up garage doors, outside stairs), so this covers work nobody thought to list.
- **What the buildings are** (2026-11-29, after the 1.8.7 merge passed every check above with them wrong): off the
  .tbx files and the placements, against the baseline. No gun, hunting or army surplus room that was not there; no
  more homes without a living room, kitchen or bathroom (10%, and 5); each kind's rooms (a shop's trades, a school's
  classrooms, a works' warehouses) within ROOM_FALL of the baseline.
- **Raised bridges** still there: 1.8.7 switched them off (ENABLE_FLYOVERS).
- **Road squares** per class (the road hierarchy picture) within ROAD_SHIFT: a width floor widened every lane.
- **Outside stairs** stand clear and are reached (tools/check_stairs3.py).

    python uk_guard.py output/<map> [output/<map> ...] [--accept]

--accept writes the baseline from this build (after a change that is meant to move the counts: say why in the
LOG). A map with no baseline gets one and passes. Exit 1 when anything fails."""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KNOX = os.path.normpath(os.path.join(HERE, "..", "..", "..", "Knoxmap"))
sys.path[:0] = [os.path.join(KNOX, "tools"), KNOX]

FALL = 0.2      # a UK sheet may lose this share of its tiles between builds (streets and plots shift a little)
ROOM_FALL = 0.15    # ...a kind of building this share of one kind of its rooms, either way (counts of ROOM_MIN up)
ROOM_MIN = 10
ROAD_SHIFT = 0.04   # ...and a road class this share of its squares, either way
GUNS = ("gunstore", "hunting", "armysurplus")
HOME = ("livingroom", "kitchen", "bathroom")
SMALL = 20      # ...and one with fewer tiles than this in the baseline only fails by vanishing

# what a UK map must not carry: tile name pattern -> what it is (worlded/patch_rules_roads.py's rules)
AMERICAN = {
    r"street_roadsigns_erika_01_\d+": "Erika's mph speed signs",
    r"street_decoration_01_0*(18|19)": "US mailboxes",
    r"street_decoration_01_0*12": "pillar fire hydrants",
    r"street_decoration_01_0*(13|14)": "US storm drains",
    r"lighting_outdoor_01_0*(8|9|10|11)": "US street lamps",
    r"street_decoration_01_0*(80|81|82|83)": "Knox Kiosks",
    r"street_decoration_01_0*(8|9|10|11)": "blue collection boxes",
}
FIELD_PLOTS = ((120, 110, 95), (120, 100, 75))      # generator/pz_colors.py DIRT_ROWS: a ploughed plot's two tones
UK_SHEET = re.compile(r"^(.+_uk_?\d+[a-z]?)_\d+$")


def tile_counts(map_dir):
    """Every tile name in the map's lots -> how many squares carry it."""
    from render_lots import read_header, _iter_squares
    cnt = collections.Counter()
    lots = os.path.join(map_dir, "lots")
    for h in sorted(glob.glob(os.path.join(lots, "*.lotheader"))):
        cx, cy = os.path.basename(h)[:-10].split("_")
        names, lo, hi = read_header(h)
        for _x, _y, _z, ids in _iter_squares(os.path.join(lots, f"world_{cx}_{cy}.lotpack"), names, lo, hi,
                                             (0, 0, 256, 256)):
            for i in ids:
                cnt[names[i]] += 1
    return cnt


def field_plots(map_dir):
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    name = os.path.basename(os.path.normpath(map_dir))
    a = np.array(Image.open(os.path.join(map_dir, name + ".bmp")).convert("RGB"))
    return int(sum((a == c).all(-1).sum() for c in FIELD_PLOTS))


def rooms_of(map_dir):
    """{kind: {room: count}} over the map's buildings, and {.tbx: its HOME rooms} of its homes."""
    import csv
    name = os.path.basename(os.path.normpath(map_dir))
    kinds, homes = collections.defaultdict(collections.Counter), {}
    path = os.path.join(map_dir, f"{name}_placements.csv")
    if not os.path.exists(path):
        return {}, {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        try:
            text = open(os.path.join(map_dir, "buildings", r["file"]), encoding="utf-8").read()
        except OSError:
            continue
        rooms = re.findall(r'<room Name="([^"]+)"', text)
        kinds[r["kind"]].update(rooms)
        if r["kind"] == "house":
            homes[r["file"]] = [k for k in HOME if k in rooms]
    return {k: dict(v) for k, v in kinds.items()}, homes


def road_squares(map_dir):
    """{class: squares} of the road hierarchy picture."""
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    name = os.path.basename(os.path.normpath(map_dir))
    path = os.path.join(map_dir, f"{name}_road_hierarchy.bmp")
    if not os.path.exists(path):
        return {}
    v, n = np.unique(np.asarray(Image.open(path)), return_counts=True)
    return {str(a): int(b) for a, b in zip(v.tolist(), n.tolist()) if a}


def deck_squares(map_dir):
    """Floor squares of raised road bridges (Generate's structures)."""
    name = os.path.basename(os.path.normpath(map_dir))
    path = os.path.join(map_dir, f"{name}_structures.json")
    if not os.path.exists(path):
        return 0
    tiles = json.load(open(path, encoding="utf-8")).get("tiles") or []
    return sum(1 for t in tiles if t[2] >= 1 and t[3] == "Floor")


def changed_use(base, kinds, homes, roads):
    """What differs from the baseline in rooms, homes and roads, in words."""
    bad = []
    for g in GUNS:
        was, now = (sum(k.get(g, 0) for k in x.values()) for x in (base.get("rooms", {}), kinds))
        if now > was and "rooms" in base:
            bad.append(f"{g} rooms: {was} -> {now}")
    for kind, rooms in sorted(base.get("rooms", {}).items()):
        for room in sorted(set(rooms) | set(kinds.get(kind, {}))):
            was, now = rooms.get(room, 0), kinds.get(kind, {}).get(room, 0)
            if max(was, now) >= ROOM_MIN and abs(now - was) > ROOM_FALL * max(was, ROOM_MIN):
                bad.append(f"{kind}'s {room}: {was} -> {now}")
    for room in HOME:
        # how many homes have none, not which: a home's file number and its rolls follow the buildings before it
        was, now = (sum(room not in had for had in h.values()) for h in (base.get("homes", {}), homes))
        if "homes" in base and now > was + max(5, 0.1 * was):
            bad.append(f"homes without a {room}: {was} -> {now}")
    for c, was in sorted(base.get("roads", {}).items()):
        now = roads.get(c, 0)
        if abs(now - was) > ROAD_SHIFT * max(was, 500):
            bad.append(f"road class {c}, squares: {was} -> {now}")
    return bad


def check(map_dir, accept=False):
    name = os.path.basename(os.path.normpath(map_dir))
    cnt = tile_counts(map_dir)
    if not cnt:
        print(f"{name}: no compiled lots")
        return False
    bad = []
    for pat, what in AMERICAN.items():
        n = sum(c for t, c in cnt.items() if re.fullmatch(pat, t))
        if n:
            bad.append(f"{n} {what}")
    n = field_plots(map_dir)
    if n:
        bad.append(f"{n} squares of cut-up field plots")
    sheets = collections.Counter()
    for t, c in cnt.items():
        m = UK_SHEET.match(t)
        if m:
            sheets[m.group(1)] += c
    base_path = os.path.join(map_dir, "uk_guard.json")
    base = json.load(open(base_path)) if os.path.exists(base_path) else None
    if base is not None and not accept:
        for s, was in sorted(base["sheets"].items()):
            now = sheets.get(s, 0)
            if now == 0 or (was >= SMALL and now < was * (1 - FALL)):
                bad.append(f"{s}: {was} -> {now}")
    kinds, homes = rooms_of(map_dir)
    roads = road_squares(map_dir)
    if base is not None and not accept:
        bad += changed_use(base, kinds, homes, roads)
        decks = deck_squares(map_dir)
        if decks < base.get("decks", 0) * (1 - FALL):
            bad.append(f"raised bridge squares: {base['decks']} -> {decks}")
        if "rooms" not in base:
            print(f"{name}: baseline has no rooms or roads yet (--accept a good build)")
    r = subprocess.run([sys.executable, os.path.join(KNOX, "tools", "check_stairs3.py"), map_dir],
                       capture_output=True, text=True, cwd=KNOX)
    if r.returncode:
        bad.append("outside stairs: " + (r.stdout.strip().splitlines() or ["check failed"])[-1].strip())
    if accept or base is None:
        if not [b for b in bad if "->" not in b]:
            json.dump({"sheets": dict(sorted(sheets.items())), "rooms": kinds, "homes": homes,
                       "roads": roads, "decks": deck_squares(map_dir)}, open(base_path, "w"), indent=1)
            print(f"{name}: baseline written ({len(sheets)} UK sheets, {sum(sheets.values())} tiles)")
    for b in bad:
        print(f"{name}: FAIL {b}")
    if not bad:
        print(f"{name}: guard OK ({len(sheets)} UK sheets, {sum(sheets.values())} tiles, no American street "
              f"furniture, no field plots)")
    return not bad


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    oks = [check(a, "--accept" in sys.argv) for a in args]      # every map told, not the first failure only
    sys.exit(0 if all(oks) else 1)
