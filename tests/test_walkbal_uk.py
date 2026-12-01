"""KnoxMap UK walkbal package (2026-11-17): walkable balconies (a style's flats "walkable"; the block's
tbx padded one square S / E for the outer rail, as vanilla's balconied buildings are) and the 1980s
blocks' communal green with a brick bin store and Eurobins. Run from Knoxmap:

    python -m unittest tests.test_walkbal_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
AC = os.environ.get("KNOX_ASSET_CREATOR") or ukdirs.ASSETS or ""
BT_SRC = os.path.join(ukdirs.UK, "src")
sys.path[:0] = [PKG, BT_SRC, os.path.join(BT_SRC, "regional"), os.path.join(BT_SRC, "gardens"),
                os.path.join(PKG, "tools")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
from knoxbuild.layout import build_building  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
GARDENS = os.path.join(BT_SRC, "gardens", "gardens.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")
WALKABLE = ("uk_flats_pw", "uk_flats_80s", "uk_flats_80s_red", "uk_flats_edwardian", "uk_flats_vic_mansion",
            "uk_flats_iw_council", "uk_flats_iw_moderne", "uk_flats_50s", "uk_flats_60s_system", "uk_council_tower")


def styles():
    return {s["name"]: s for s in json.load(open(PALETTE, encoding="utf-8"))["palette"]["add"]}


def block(seed, walkable, balcony="e80_white"):
    """A Build apartment block, 12 x 8, three storeys, with the 1980s balcony (seed 0: a south-front
    balcony at the block's south edge; seed 9: an east-front one at its east edge)."""
    f = {"balcony": balcony, "juliet": None, "panel": True, "door": "french_upvc"}
    if walkable is not None:
        f["walkable"] = walkable
    kit = R.flats2_kit(f, R.flats_kit(f))
    style = dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick"), flats_parts=kit)
    return T.render_tbx(build_building(12, 8, levels=3, seed=seed, kind="apartment"), "t", style=style)


def size(text):
    m = re.search(r'<building version="[^"]*" width="(\d+)" height="(\d+)"', text)
    return int(m.group(1)), int(m.group(2))


class Palette(unittest.TestCase):
    def test_switch_on_balconied_styles(self):
        s = styles()
        for name in WALKABLE:
            self.assertIs(s[name]["flats"].get("walkable"), True, name)
        self.assertNotIn("walkable", s["uk_flats_vic_model"]["flats"])       # no balconies

    def test_80s_green(self):
        s = styles()
        for name in ("uk_flats_80s", "uk_flats_80s_red"):
            self.assertEqual(s[name]["flats"]["green"], "communal_green_80s")
        g = json.load(open(GARDENS, encoding="utf-8"))
        z = g["types"]["communal_green_80s"]["zones"]
        self.assertGreaterEqual(z["bin_store"][0], 1)       # the brick store, as the council blocks'...
        self.assertGreaterEqual(z["eurobins"][0], 1)        # ...and Eurobins too
        import garden_layout as GL
        self.assertEqual(GL.choose_type({"green": "communal_green_80s", "area": 200, "file": "t", "era": "e80"}),
                         "communal_green_80s")

    def test_export_copies_switch(self):
        f = {"balcony": {"e80_white": 1.0}, "panel": True, "walkable": True}
        self.assertIs(X.flats_parts("1", f)["walkable"], True)
        self.assertNotIn("walkable", X.flats_parts("1", {"balcony": {"e80_white": 1.0}}))


class Kit(unittest.TestCase):
    def test_walk_tiles(self):
        for k, (sheet, base) in enumerate(R.WALK_KINDS):
            for i in range(8):
                self.assertEqual(R.walk_tile(f"{sheet}_{base + i:03d}"), f"{R.WALK_SHEET}_{8 * k + i:03d}")
        self.assertIsNone(R.walk_tile(f"{R.FLATS_SHEET}_024"))           # a Juliet guard
        self.assertIsNone(R.walk_tile(f"{R.FLATS2_SHEET}_024"))          # a deck
        self.assertIsNone(R.walk_tile("walls_exterior_house_01_032"))
        self.assertEqual(R.walk_rail({"N"}), f"{R.WALK_SHEET}_{R.WALK_RAILS:03d}")
        self.assertEqual(R.walk_rail({"W"}), f"{R.WALK_SHEET}_{R.WALK_RAILS + 1:03d}")
        self.assertEqual(R.walk_rail({"N", "W"}), f"{R.WALK_SHEET}_{R.WALK_RAILS + 2:03d}")

    def test_every_balcony_kind_has_a_copy(self):
        for f in ({"balcony": b} for b in R.FLAT_BALCONIES + R.FLATSTYLE_BALCONIES):
            for side in R.flats_kit(f)["balcony"].values():
                self.assertTrue(all(R.walk_tile(t) for t in side.values()), f)
        for s in R.FLAT_SOLIDS:
            kit = R.flats2_kit({"solid": s}, None)
            self.assertTrue(all(R.walk_tile(t) for side in kit["balcony"].values() for t in side.values()))

    def test_kit_switch(self):
        on = R.flats2_kit({"balcony": "e80_white", "walkable": True}, R.flats_kit({"balcony": "e80_white"}))
        self.assertTrue(on["walkable"])
        off = R.flats2_kit({"balcony": "e80_white"}, R.flats_kit({"balcony": "e80_white"}))
        self.assertNotIn("walkable", off)
        juliet = R.flats2_kit({"juliet": "black", "walkable": True}, R.flats_kit({"juliet": "black"}))
        self.assertNotIn("walkable", juliet)                 # nothing to walk on


class Tbx(unittest.TestCase):
    def test_off_is_unchanged(self):
        self.assertEqual(block(0, False), block(0, None))
        self.assertNotIn("walk", block(0, False))
        self.assertEqual(T._walkbal_pad("x", None), "x")

    def test_padding_south_and_east(self):
        self.assertEqual(size(block(0, False)), (12, 8))
        self.assertEqual(size(block(0, True)), (12, 9))          # a rail on the row past the layers
        self.assertEqual(size(block(9, True)), (13, 8))          # ...the column past them

    def compare(self, seed):
        """Off and on parsed: same rooms (the pad empty), and every square the same but the balcony's
        own (its piece swapped for the copy, the floor added) and its rails."""
        a, b = BT.parse_tbx(block(seed, False)), BT.parse_tbx(block(seed, True))
        self.assertEqual(len(a.floors), len(b.floors))
        changed = {}
        for z in range(len(a.floors)):
            self.assertEqual(a.floors[z].rooms, [r[:a.width] for r in b.floors[z].rooms[:a.height]])
            self.assertTrue(all(v == 0 for r in b.floors[z].rooms for v in r[a.width:]))
            self.assertTrue(all(v == 0 for r in b.floors[z].rooms[a.height:] for v in r))
            self.assertEqual(a.floors[z].objects, b.floors[z].objects)          # walls, doors, roofs
            la, lb = BT.level_layers(a, z), BT.level_layers(b, z)
            for pos in set(la) | set(lb):
                ta = [t for _, t in la.get(pos, [])]
                tb = [R.walk_tile(t) or t for t in ta]
                got = [t for _, t in lb.get(pos, [])]
                if got != tb:
                    self.assertEqual([t for t in got if not t.startswith((R.WALK_SHEET, "invisible_01"))],
                                     [t for t in tb if not t.startswith(R.WALK_SHEET)], (z, pos))
                    changed.setdefault(z, {})[pos] = lb[pos]
        return a, changed

    def test_south_balcony(self):
        a, changed = self.compare(0)
        rail = lambda n: f"{R.WALK_SHEET}_{R.WALK_RAILS + n}"         # noqa: E731 (as the lots name it)
        for z in (1, 2):                    # a balcony on each upper storey at (2, 8): the row past the rooms
            here = changed[z]
            self.assertEqual(here[(2, 8)][0], ("floor", "invisible_01_0"))       # its floor, first
            self.assertIn(("painted_ed5", rail(1)), here[(2, 8)])                # its west end
            self.assertIn(("painted_ed5", rail(0)), here[(2, 9)])                # its outer edge: the pad
            self.assertIn(("painted_ed5", rail(1)), here[(3, 8)])                # its east end
            self.assertTrue(any(t.startswith("doors_balcony_uk_01") for _c, t in here[(2, 8)]))   # its door
            self.assertFalse(any(t.startswith(R.FLATS_SHEET) for _c, t in here[(2, 8)]))
        self.assertNotIn(0, changed)        # nothing on the ground floor

    def test_east_balcony(self):
        _a, changed = self.compare(9)
        rail = lambda n: f"{R.WALK_SHEET}_{R.WALK_RAILS + n}"         # noqa: E731 (as the lots name it)
        for z in (1, 2):
            here = changed[z]
            self.assertEqual(here[(12, 2)][0], ("floor", "invisible_01_0"))
            self.assertIn(("painted_ed5", rail(0)), here[(12, 2)])               # its north end
            self.assertIn(("painted_ed5", rail(1)), here[(13, 2)])               # its outer edge: the pad
            self.assertIn(("painted_ed5", rail(0)), here[(12, 3)])               # its south end

    def test_valid_for_buildinged(self):
        import validate_tbx as V
        for seed in (0, 9):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "t.tbx")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(block(seed, True))
                self.assertEqual(V.check(path, flaws=False), [])

    def test_same_place_on_the_map(self):
        """Composed at a lot's corner beside a neighbour: off and on give the same world squares but
        the balcony's own and its rails, and the pad leaves the neighbour's squares alone."""
        a, b = BT.parse_tbx(block(0, False)), BT.parse_tbx(block(0, True))
        n = BT.parse_tbx(T.render_tbx(build_building(6, 6, levels=1, seed=1), "n"))
        wa = BT.compose_lots([(n, 100, 109, 0), (a, 100, 100, 0)])     # the neighbour's north edge on the pad row
        wb = BT.compose_lots([(n, 100, 109, 0), (b, 100, 100, 0)])
        for pos in set(wa) | set(wb):
            ta, tb = wa.get(pos, []), wb.get(pos, [])
            if ta != tb:
                self.assertGreaterEqual(pos[2], 1, pos)
                self.assertTrue(set(tb) - set(ta) <= {"invisible_01_0"} | {t for t in tb if t.startswith(R.WALK_SHEET)},
                                pos)
        self.assertEqual({p: t for p, t in wa.items() if p[2] == 0}, {p: t for p, t in wb.items() if p[2] == 0})

    def test_floor_goes_in_the_floor_channel(self):
        self.assertTrue(BT.ED5_SHEETS.count(R.WALK_SHEET + "_"))
        self.assertEqual(BT.WALK_FLOOR_TILE, BT.tile_name(R.WALK_FLOOR))


class Sheet(unittest.TestCase):
    def path(self, name):
        return os.path.join(SHEETS, "other", name)

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheet(self):
        from PIL import Image
        slots = json.load(open(self.path(R.WALK_SHEET + ".slots.json"), encoding="utf-8"))
        self.assertEqual(len(slots), R.WALK_RAILS + 3)
        self.assertLessEqual(len(slots), 256)                    # the game's limit: 8 x 32
        self.assertTrue(all(s == {"props": []} for s in slots[:R.WALK_RAILS]))     # no collision
        props = [dict(map(tuple, s["props"])) for s in slots[R.WALK_RAILS:]]
        self.assertEqual([sorted(p) for p in props], [["HoppableN", "collideN", "transparentN"], ["HoppableW", "collideW", "transparentW"],
                          ["HoppableN", "HoppableW", "collideN", "collideW", "transparentN", "transparentW"]])      # (sight passes, 2026-11-19)
        self.assertFalse(any(k.startswith("TallHoppable") for p in props for k in p))      # hoppable since 2026-11-19 (user)
        pic = Image.open(self.path(R.WALK_SHEET + ".png")).convert("RGBA")
        self.assertLessEqual(pic.size[1], 32 * 256)
        for k, (sheet, base) in enumerate(R.WALK_KINDS):        # the same pictures as their originals
            src = Image.open(self.path(sheet + ".png")).convert("RGBA")
            for i in (0, 3, 4, 7):
                s, d = base + i, 8 * k + i
                a = src.crop(((s % 8) * 128, (s // 8) * 256, (s % 8 + 1) * 128, (s // 8 + 1) * 256))
                b = pic.crop(((d % 8) * 128, (d // 8) * 256, (d % 8 + 1) * 128, (d // 8 + 1) * 256))
                self.assertEqual(a.tobytes(), b.tobytes(), (sheet, s))
        for r in range(3):                                        # the rails: one pixel of alpha 1, nothing to see
            d = R.WALK_RAILS + r
            a = pic.crop(((d % 8) * 128, (d // 8) * 256, (d % 8 + 1) * 128, (d // 8 + 1) * 256)).getchannel("A")
            self.assertEqual(a.getextrema(), (0, 1), d)           # the one pixel that keeps the tile in the pack
            self.assertEqual(sum(a.tobytes()), 1, d)
        self.assertTrue(os.path.exists(self.path(f"DEPTH_{R.WALK_SHEET}.png")))

    def test_maker_matches_build(self):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        import walk_balconies as WB
        self.assertEqual(WB.KINDS, R.WALK_KINDS)
        self.assertEqual(WB.SHEET, R.WALK_SHEET)
        self.assertEqual(WB.RAILS, R.WALK_RAILS)

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn(R.WALK_SHEET, order)


if __name__ == "__main__":
    unittest.main()
