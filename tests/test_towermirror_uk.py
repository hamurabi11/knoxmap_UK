"""KnoxMap UK towermirror package (2026-11-19): the stair towers (tower_open, tower_brick) of the deck-access
and gallery blocks at either end of the walkway - each tower's mirror image (regional_uk.STAIRS3_MIRROR,
sheet fixtures_stairs_uk_03) beyond the walkway's -a end, tried right after the tower's own places; its
squares west or north of the lot laid as loose lots (tbx.stairs3_outside). Run from Knoxmap:

    python -m unittest tests.test_towermirror_uk

(Uses tests.test_stairs3_uk's helpers; KNOX_ASSET_CREATOR and KNOX_STAIRS3_SHEETS as there.)
"""
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [PKG, os.path.join(PKG, "tools")]
import ukdirs  # noqa: E402

from tests import test_stairs3_uk as S3  # noqa: E402
from knoxbuild import build as B  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import structures as ST  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild.layout import build_building  # noqa: E402

DECK = {"tower_brick_m": "iw_gallery", "tower_open_m": "pw_deck", "tower_brick": "iw_gallery",
        "tower_open": "pw_deck"}
# the existing designs' first slots (tile ids stay where they were)
BASES_BEFORE = {"front_flight": ("fixtures_stairs_uk_01", 24), "central_iron": ("fixtures_stairs_uk_01", 52),
                "out_flight": ("fixtures_stairs_uk_01", 80), "tower_open": ("fixtures_stairs_uk_02", 0),
                "tower_brick": ("fixtures_stairs_uk_02", 60)}


def flats(design, levels=3, ok=None):
    return {"deck": DECK[design], "panel": True, "stairs3": True, "stairs": design,
            "stairs_ok": ok or [design], "deck_levels": levels}


def render(f, levels=3, w=16, h=8, taken=(), blocked=()):
    kit = R.flatart_kit(f, R.flats2_kit(f, R.flats_kit(f)))
    style = dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick"), flats_parts=kit, paved_near=[])
    if taken or blocked:
        style.update(stairs3_taken=[list(s) for s in taken], stairs3_blocked=[list(s) for s in blocked])
    return T.render_tbx(build_building(w, h, levels=levels, seed=1, kind="apartment"), "t", style=style)


def world(text, at=(4, 4)):
    """The building and its loose stair lot (as Build lays them) composed: (building, {(x, y, z): tiles}),
    world squares = building squares + `at`."""
    b = BT.parse_tbx(text)
    lots = [(b, at[0], at[1], 0)]
    out = T.stairs3_outside(text)
    if out:
        x0, y0 = min(t[0] for t in out), min(t[1] for t in out)
        w = max(t[0] for t in out) - x0 + 1
        h = max(t[1] for t in out) - y0 + 1
        loose = BT.parse_tbx(ST.render_tiles_tbx(w, h, [(x - x0, y - y0, z, ly, t) for x, y, z, ly, t in out]))
        lots.append((loose, at[0] + x0, at[1] + y0, 0))
    return b, BT.compose_lots(lots)


def stair_props():
    """{tile: 'stairsTW' ...} for every stairs3 flight slot, the mirrors' too (the maker's tables)."""
    M = S3.maker()
    base, _size = M.bases()
    out = {}
    for d in M.DESIGNS + tuple(M.MIRRORS):
        sheet, first = base[d]
        ks = M.keys(d)
        for side in (0, 1):
            for i, (role, da, do) in enumerate(ks):
                s = M.flight_props(d, side, role, da, do)
                if s.get("like"):
                    n = int(s["like"].rsplit("_", 1)[1])
                    part = {48: "BW", 49: "MW", 50: "TW", 56: "BN", 57: "MN", 58: "TN"}[n]
                    out[f"{sheet}_{first + side * len(ks) + i}"] = "stairs" + part
    return out


def blockers(text):
    """{tile: edges it closes} for the rails and the building's own exterior walls (a doorway: none)."""
    out = {BT.tile_name(R.walk_rail(e)): set(e) for e in ("N", "W", "NW")}
    head = text[text.find("<building"):text.find(">", text.find("<building"))]
    n = int(re.search(r'ExteriorWall="(\d+)"', head).group(1))
    entry = re.findall(r"<tile_entry[^>]*>(.*?)</tile_entry>", text, flags=re.S)[n - 1]
    for enum, tile in re.findall(r'<tile enum="([^"]*)" tile="([^"]*)"', entry):
        out[BT.tile_name(tile)] = {"North": {"N"}, "West": {"W"}, "NorthWest": {"N", "W"}}.get(enum, set())
    return out


class Tables(unittest.TestCase):
    def test_mirrors_beside_the_designs(self):
        self.assertEqual(set(R.STAIRS3_MIRROR), {"tower_open", "tower_brick"})
        self.assertFalse(set(R.STAIRS3_MIRRORED) & set(R.STAIRS3_DESIGNS))   # shares and order untouched
        self.assertEqual(R.STAIRS3_SHEETS[:2], ("fixtures_stairs_uk_01", "fixtures_stairs_uk_02"))
        for d, at in BASES_BEFORE.items():
            self.assertEqual(R.STAIRS3_BASE[d], at, d)                         # existing ids unmoved

    def test_mirror_tiles(self):
        seen = set()
        for m in R.STAIRS3_MIRRORED:
            for side in (0, 1):
                for k in R.stairs3_keys(m):
                    t = R.stairs3_tile(m, side, *k)
                    self.assertTrue(t.startswith(R.STAIRS3_SHEETS[2] + "_"), t)
                    self.assertNotIn(t, seen)
                    seen.add(t)
        self.assertLessEqual(len(seen), 8 * 32)
        for m, d in R.STAIRS3_MIRRORED.items():                               # the flights at -da
            self.assertEqual(R.STAIRS3_FLIGHTS[m], {(-a, o): f for (a, o), f in R.STAIRS3_FLIGHTS[d].items()})

    def test_maker_matches_build(self):
        M = S3.maker()
        self.assertEqual(M.SHEETS, R.STAIRS3_SHEETS)
        self.assertEqual(M.MIRRORS, R.STAIRS3_MIRRORED)
        self.assertEqual(M.ART, R.STAIRS3_ART)
        self.assertEqual(M.FLIGHTS, R.STAIRS3_FLIGHTS)
        self.assertEqual(M.bases()[0], R.STAIRS3_BASE)
        for sheet, n in M.bases()[1].items():
            self.assertLessEqual(n, 256, sheet)

    def test_draw_channel_and_pack_order(self):
        self.assertIn("fixtures_stairs_uk_03_", BT.ED5_SHEETS)
        order = json.load(open(os.path.join(S3.AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn("fixtures_stairs_uk_03", order)
        self.assertGreater(order.index("fixtures_stairs_uk_03"), order.index("fixtures_stairs_uk_02"))


class Order(unittest.TestCase):
    def test_kit_names_a_mirror(self):
        kit = R.flatart_kit(flats("tower_brick_m"), R.flats2_kit(flats("tower_brick_m"), R.flats_kit(flats("tower_brick_m"))))
        self.assertEqual(kit["stairs3"]["order"], ["tower_brick_m", "inner"])
        kit = R.flatart_kit(flats("tower_brick"), R.flats2_kit(flats("tower_brick"), R.flats_kit(flats("tower_brick"))))
        self.assertEqual(kit["stairs3"]["order"], ["tower_brick", "inner"])      # the kit as before

    def test_kept_stairs_unchanged(self):
        """A block that keeps its stair: the same text with the mirrors left out of the order."""
        from unittest import mock
        ok = list(R.STAIRS3_DESIGNS)
        for d in R.STAIRS3_DESIGNS:
            f = dict(S3.flats(d), stairs_ok=ok)
            for levels in (2, 3):
                a = render(f, levels=levels)
                with mock.patch.dict(R.STAIRS3_MIRROR, clear=True):       # no mirror tried after a tower
                    b = render(f, levels=levels)
                self.assertEqual(a, b, (d, levels))
                self.assertNotIn(T.S3_OUTSIDE, a)

    def test_mirror_after_its_tower(self):
        """The +a end taken: the tower goes to the -a end (its mirror), before any other design."""
        for d in ("tower_brick", "tower_open"):
            f = flats(d, ok=list(R.STAIRS3_DESIGNS))
            free = T.stairs3_squares(render(f))
            self.assertEqual(free["design"], d)
            blocked = {s for s in free["squares"] if s[0] >= 16}
            got = T.stairs3_squares(render(f, taken=blocked, blocked=blocked))
            self.assertEqual(got["design"], R.STAIRS3_MIRROR[d])
            self.assertFalse(got["squares"] & blocked)
            self.assertTrue(all(x < 0 for x, _y in got["feet"]))
            both = blocked | {(x, y) for x in range(-8, 0) for y in range(-8, 16)}
            got = T.stairs3_squares(render(f, taken=both, blocked=both))
            self.assertNotIn(got and got["design"], R.STAIRS3_MIRRORED)        # then the next design

    def test_placements(self):
        for m in R.STAIRS3_MIRRORED:
            self.assertEqual(T._stairs3_placements(m, 3, 15, 2), [2])
        before = {"front_flight": [15, 4, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5],       # without the mirrors
                  "central_iron": [9, 8, 10, 15, 14, 13, 12, 11, 7, 6, 5, 4],
                  "out_flight": [14, 0, 7, 13, 12, 11, 10, 9, 8, 6, 5, 4, 3, 2, 1],
                  "tower_open": [16], "tower_brick": [16]}
        for d in R.STAIRS3_DESIGNS:
            self.assertEqual(T._stairs3_placements(d, 0, 15, 2), before[d])


class Walk(unittest.TestCase):
    """The offline walk check: a mirrored tower on a south front (16 x 8) and an east front (8 x 16), two
    and three storeys."""

    def check(self, design, w, h, levels):
        text = render(flats(design, levels=levels), levels=levels, w=w, h=h)
        got = T.stairs3_squares(text)
        self.assertEqual(got["design"], design)
        b, sq = world(text, at=(4, 4))
        props = stair_props()
        block = blockers(text)
        fl = {p: props[t] for p, ts in sq.items() for t in ts if t in props}
        floors = {p for p, ts in sq.items() if "invisible_01_0" in ts}
        walkway = {(4 + x, 4 + y) for x, y in got["walkway"] if 0 <= x <= w and 0 <= y <= h}   # the walkway's own squares
        self.assertTrue(fl, design)
        self.assertFalse([p for p in fl if p[2] == levels - 1])               # nothing climbs from the top

        def closed(x, y, z, dx, dy):
            """The edge from (x, y) towards (x + dx, y + dy) at level z is closed (rail or wall)."""
            if dx < 0 or dy < 0:
                sqr, e = (x, y), "W" if dx else "N"
            else:
                sqr, e = (x + dx, y + dy), "W" if dx else "N"
            return any(e in block.get(t, ()) for t in sq.get((*sqr, z), ()))
        for z in range(levels - 1):
            tops = [p for p, k in fl.items() if p[2] == z and k[-2] == "T"]
            self.assertEqual(len(tops), 1, (design, z))
            x, y, _ = tops[0]
            d = fl[tops[0]][-1]
            step = (1, 0) if d == "W" else (0, 1)
            run = [(x + step[0] * i, y + step[1] * i, z) for i in range(3)]
            self.assertEqual([fl.get(p) for p in run], [f"stairsT{d}", f"stairsM{d}", f"stairsB{d}"])
            self.assertTrue(all(p[0] < 4 or p[1] < 4 for p in run), "west / north of the lot")
            arrive = (x - step[0], y - step[1], z + 1)
            self.assertIn(arrive, floors, (design, z))
            for p in run:
                self.assertNotIn((p[0], p[1], z + 1), floors, (design, p))   # no floor over a flight
                for sx, sy in ((step[1], step[0]), (-step[1], -step[0])):     # the flight's sides closed
                    self.assertTrue(closed(p[0], p[1], z, sx, sy), (design, p, sx, sy))
            # the arrival joined to the walkway: floored squares through open edges
            seen, todo = {arrive[:2]}, [arrive[:2]]
            while todo:
                cx, cy = todo.pop()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    n = (cx + dx, cy + dy)
                    if n not in seen and (*n, z + 1) in floors and not closed(cx, cy, z + 1, dx, dy):
                        seen.add(n)
                        todo.append(n)
            self.assertTrue(seen & walkway, (design, levels, z))
        # every outside square stood on above the ground: each open edge closed, but where it goes on
        # to a floor, a flight's foot or the top of the flight below
        for (x, y, z) in floors:
            if z == 0 or (0 <= x - 4 < w and 0 <= y - 4 < h and b.floors[z].rooms[y - 4][x - 4]):
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (x + dx, y + dy)
                inside = 0 <= n[0] - 4 < w and 0 <= n[1] - 4 < h and b.floors[z].rooms[n[1] - 4][n[0] - 4]
                if (*n, z) in floors or inside:
                    continue
                if fl.get((*n, z), "")[-2:-1] == "B" or fl.get((*n, z - 1), "")[-2:-1] == "T":
                    continue
                self.assertTrue(closed(x, y, z, dx, dy), (design, levels, (x, y, z), (dx, dy)))

    def test_brick(self):
        for w, h in ((16, 8), (8, 16)):
            for levels in (2, 3):
                self.check("tower_brick_m", w, h, levels)

    def test_open(self):
        for w, h in ((16, 8), (8, 16)):
            for levels in (2, 3):
                self.check("tower_open_m", w, h, levels)

    def test_valid_for_buildinged(self):
        import validate_tbx as V
        for design in R.STAIRS3_MIRRORED:
            text = render(flats(design))
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "t.tbx")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(V.check(path, flaws=False), [], design)
                out = T.stairs3_outside(text)
                x0, y0 = min(t[0] for t in out), min(t[1] for t in out)
                w, h = max(t[0] for t in out) - x0 + 1, max(t[1] for t in out) - y0 + 1
                with open(path, "w", encoding="utf-8") as f:
                    f.write(ST.render_tiles_tbx(w, h, [(x - x0, y - y0, z, ly, t) for x, y, z, ly, t in out]))
                self.assertEqual(V.check(path, flaws=False), [], design)


class Readback(unittest.TestCase):
    def test_outside_read_back(self):
        for design in R.STAIRS3_MIRRORED:
            text = render(flats(design))
            got = T.stairs3_squares(text)
            out = T.stairs3_outside(text)
            self.assertTrue(out)
            self.assertEqual(got["outside"], out)
            self.assertTrue({(x, y) for x, y, z, ly, t in out if z == 0} <= got["squares"])
            self.assertEqual(got["feet"], [(-2, 9)])        # outside the doorway of the flight lane, x -2
            self.assertTrue(all(min(x, y) < 0 for x, y, *_ in out))
            b = BT.parse_tbx(text)                              # the lot itself: not grown west or north
            self.assertEqual(b.floors[0].rooms[0][0] != 0, True)

    def test_build_lays_the_loose_lot(self):
        with open(B.__file__, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn('pack_loose(bdir, map_name, "stairs3", stairs3_loose, on_top=True)', src)
        self.assertIn('for x, y, z, layer, tile in s3.get("outside", ())', src)
        text = render(flats("tower_brick_m"))
        s3 = T.stairs3_squares(text)
        loose = [(100 + x, 50 + y, z, ly, t) for x, y, z, ly, t in s3["outside"]]
        with tempfile.TemporaryDirectory() as d:
            got = ST.pack_loose(d, "m", "stairs3", loose, on_top=True)
            self.assertEqual(len(got), 1)
            self.assertEqual((got[0].tile_x, got[0].tile_y), (min(t[0] for t in loose), min(t[1] for t in loose)))


class Showcase(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_exhibit(self):
        sys.path.insert(0, os.path.join(S3.AC, "showcase_map"))
        import standard_houses as SH
        ex = SH.plan()
        mine = [e for e in ex if e.get("s3_mirror")]
        self.assertEqual(len(mine), 1)
        e = mine[0]
        self.assertEqual((e["style"], e["kind"]), SH.S3M_FROM)
        rest = [x for x in ex if x is not e]
        # the last id (Build numbers in id order: nothing else renumbered), a plot of its own past the
        # others', before recessbal's and the slabs in the list (their tests: they stay last)
        self.assertEqual(int(e["houses"][0]["id"]), 1 + max(int(h["id"]) for x in rest for h in x["houses"]))
        px, py, pw, ph = e["plot"]
        for x in rest:
            ox, oy, ow, oh = x["plot"]
            self.assertFalse(px < ox + ow and ox < px + pw and py < oy + oh and oy < py + ph, x["kind"])
        self.assertTrue(all(x["kind"] in SH.RB_KINDS or x["kind"] in SH.SLAB_KINDS for x in ex[ex.index(e) + 1:]))
        self.assertEqual(SH.S3M_SHOW["stairs"], "tower_brick_m")


class Sheet(unittest.TestCase):
    def test_sheet(self):
        p = os.path.join(S3.SHEETS, R.STAIRS3_SHEETS[2] + ".png")
        if not os.path.exists(p):
            self.skipTest("fixtures_stairs_uk_03 not built here (stairs3.py --build)")
        from PIL import Image
        M = S3.maker()
        slots = json.load(open(p[:-4] + ".slots.json", encoding="utf-8"))
        self.assertEqual(len(slots), M.bases()[1][R.STAIRS3_SHEETS[2]])
        pic = Image.open(p).convert("RGBA")
        self.assertLessEqual(pic.size, (8 * 128, 32 * 256))
        self.assertTrue(os.path.exists(os.path.join(S3.SHEETS, f"DEPTH_{R.STAIRS3_SHEETS[2]}.png")))
        props = {t: k for t, k in stair_props().items() if t.startswith(R.STAIRS3_SHEETS[2])}
        self.assertEqual(len(props), 2 * 2 * 3 * 2)        # two towers, two sides, three squares, two roles
        for i, s in enumerate(slots):
            t = f"{R.STAIRS3_SHEETS[2]}_{i}"
            self.assertEqual(bool(s.get("like")), t in props, t)
            a = pic.crop(((i % 8) * 128, (i // 8) * 256, (i % 8 + 1) * 128, (i // 8 + 1) * 256))
            self.assertGreater(a.getchannel("A").getextrema()[1], 0, t)


if __name__ == "__main__":
    unittest.main()
