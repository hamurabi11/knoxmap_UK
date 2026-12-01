"""KnoxMap UK flats package (2026-11-17): blocks of flats' balconies, Juliet guards and door-entry
panels - the palette's `flats` shares (export_regional.flats_parts, house_parts), Build's kit
(regional_uk.flats_kit, flats_style) and placement (tbx._lay_flats_parts), the drawing order
(buildtiles ED5_SHEETS), the new sheet fixtures_balconies_uk_01, the showcase's Flats section and
new semi pairs, and the style review's references. Run from Knoxmap:

    python -m unittest tests.test_flats_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
AC = os.environ.get("KNOX_ASSET_CREATOR") or ukdirs.ASSETS or ""
sys.path[:0] = [PKG, os.path.join(ukdirs.UK, "src"),
                os.path.join(ukdirs.UK, "src", "regional")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")
SHEET = R.FLATS_SHEET
FLAT_STYLES = ("uk_flats_pw", "uk_flats_80s", "uk_flats_80s_red", "uk_flats_edwardian")


def palette():
    return json.load(open(PALETTE, encoding="utf-8"))


def styles():
    return {s["name"]: s for s in palette()["palette"]["add"]}


class Room:
    def __init__(self, kind, unit=0):
        self.kind, self.unit = kind, unit


class Storey:
    def __init__(self, grid, rooms, windows=(), doors=(), party=()):
        self.grid, self.rooms, self.windows, self.doors, self.party = grid, rooms, list(windows), list(doors), set(party)


def block(w=8, h=4, levels=2, kinds=("livingroom", "bedroom")):
    """A w x h block, each storey two flats side by side (rooms 1, 2), windows on the south front
    (y = h: the square beyond the wall) at x 1 and 5, and on the north at x 2."""
    grid = [[1 if x < w // 2 else 2 for x in range(w)] for _ in range(h)]
    out = []
    for lvl in range(levels):
        rooms = [Room(kinds[0], 2 * lvl + 1), Room(kinds[1], 2 * lvl + 2)]
        out.append(Storey(grid, rooms, windows=[(1, h, "N"), (5, h, "N"), (2, 0, "N")],
                          doors=[(3, h, "N")] if lvl == 0 else []))
    return out


KIT = R.flats_kit({"balcony": "pw_steel", "juliet": None, "panel": True})


class Lookup(unittest.TestCase):
    def test_palette_flats_kinds(self):
        st = styles()
        for name in FLAT_STYLES:
            f = st[name].get("flats")
            self.assertTrue(f, name)
            self.assertLessEqual(sum((f.get("balcony") or {}).values()) + sum((f.get("juliet") or {}).values()), 1.0)
            self.assertTrue(set(f.get("balcony") or {}) <= set(R.FLAT_BALCONIES), name)
            self.assertTrue(set(f.get("juliet") or {}) <= set(R.FLAT_JULIETS), name)
            self.assertTrue(f.get("panel"), name)
        for name in ("uk_victorian_terrace", "uk_georgian_town", "uk_edwardian"):     # conversions: the panel only
            self.assertEqual(st[name].get("flats"), {"panel": True}, name)
        self.assertIn("uk_flats_edwardian", palette()["palette"]["uk_stand_ins"])

    def test_flats_parts_shares(self):
        f = {"balcony": {"e80_white": 0.4}, "juliet": {"black": 0.3}, "panel": True}
        got = [X.flats_parts(str(i), f) for i in range(2000)]
        bal = sum(g["balcony"] == "e80_white" for g in got) / len(got)
        jul = sum(g["juliet"] == "black" for g in got) / len(got)
        self.assertAlmostEqual(bal, 0.4, delta=0.05)
        self.assertAlmostEqual(jul, 0.3, delta=0.05)
        self.assertFalse(any(g["balcony"] and g["juliet"] for g in got))           # one or the other
        self.assertTrue(all(g["panel"] for g in got))
        self.assertEqual(X.flats_parts("7", f), X.flats_parts("7", f))            # stable
        self.assertEqual(X.flats_parts("7", {"balcony": {"pw_steel": 1.0}})["balcony"], "pw_steel")

    def test_house_parts_only_on_flats(self):
        area = tempfile.mkdtemp()
        out = {"1": {"style": "uk_flats_pw", "levels": 3}, "2": {"style": "uk_flats_pw", "levels": 3},
               "3": {"style": "uk_flats_pw", "levels": 1}, "4": {"style": "uk_victorian_terrace", "levels": 3},
               "5": {"style": "uk_victorian_terrace", "levels": 2}}
        feats = [{"properties": {"osm_id": "1", "knox_dwelling": "flats"}, "geometry": None},
                 {"properties": {"osm_id": "2", "knox_dwelling": "house"}, "geometry": None},
                 {"properties": {"osm_id": "3", "knox_dwelling": "flats"}, "geometry": None},
                 {"properties": {"osm_id": "4", "knox_dwelling": "flats"}, "geometry": None},
                 {"properties": {"osm_id": "5", "parent_osm_id": "4"}, "geometry": None}]
        X.house_parts(out, palette(), area, feats)
        self.assertIn("flats", out["1"])
        self.assertNotIn("flats", out["2"])                  # a house in a flats style: none
        self.assertNotIn("flats", out["3"])                  # one storey: none
        self.assertEqual(out["4"]["flats"], {"balcony": None, "juliet": None, "panel": True})
        self.assertIn("flats", out["5"])                     # a unit takes its parent's verdict


class Kit(unittest.TestCase):
    def test_flats_kit_tiles(self):
        for b, kind in enumerate(R.FLAT_BALCONIES):
            kit = R.flats_kit({"balcony": kind})
            self.assertEqual(kit["balcony"]["W"]["mid"], f"{SHEET}_{8 * b:03d}")
            self.assertEqual(kit["balcony"]["N"]["single"], f"{SHEET}_{8 * b + 7:03d}")
            self.assertIsNone(kit["juliet"])
        kit = R.flats_kit({"juliet": "iron", "panel": True})
        self.assertEqual(kit["juliet"], {"W": f"{SHEET}_026", "N": f"{SHEET}_027"})
        self.assertEqual(kit["panel"]["N"], (f"{SHEET}_029", f"{SHEET}_031"))
        self.assertIsNone(R.flats_kit({"balcony": None, "juliet": None, "panel": False}))
        self.assertIsNone(R.flats_kit(None))

    def test_flats_style_only_for_flats(self):
        e = {"flats": {"balcony": "pw_steel", "panel": True}}
        self.assertIn("flats_parts", R.flats_style(e, {}, "apartment"))
        self.assertNotIn("flats_parts", R.flats_style(e, {}, None))         # a house
        self.assertNotIn("flats_parts", R.flats_style(e, {}, "shop"))
        self.assertEqual(R.flats_style({}, {"a": 1}, "apartment"), {"a": 1})

    def test_drawn_after_the_windows(self):
        self.assertTrue(f"{SHEET}_000".startswith(BT.ED5_SHEETS))


class Lay(unittest.TestCase):
    def test_balcony_at_the_living_room(self):
        st = block()
        out = {}
        T._lay_flats_parts(st, KIT, [], (3, 4, "N"), {}, {}, out)
        bal = KIT["balcony"]["N"]
        # storey 1: the living room's window at x 1; then the bedroom's flat (its other rooms: none
        # living on the front) at x 5 - each centred on its window (flats2: never spread onto the
        # plain wall beside it, which set it a square off its opening)
        self.assertEqual(out[1][(1, 4)], bal["single"])
        self.assertEqual(out[1][(5, 4)], bal["single"])
        self.assertNotIn((2, 4), out[1])
        self.assertNotIn((6, 4), out[1])
        self.assertNotIn((2, 0), out[1])                     # the north front: not seen
        self.assertEqual(out[0], {(2, 4): KIT["panel"]["N"][0]})                 # ground floor: the panel, before the door

    def test_not_over_paving_or_a_roof(self):
        st = block()
        out = {}
        T._lay_flats_parts(st, KIT, [[1, 4], [2, 4]], None, {}, {}, out)
        self.assertNotIn((1, 4), out.get(1, {}))
        self.assertNotIn((2, 4), out.get(1, {}))
        self.assertIn((5, 4), out[1])
        # the storey below reaching past the upper one's front: the balcony would stand on its roof
        low = block()
        low[0].grid = [row[:] for row in low[0].grid] + [[1] * 8]
        out = {}
        T._lay_flats_parts(low, KIT, [], None, {}, {}, out)
        self.assertEqual(out.get(1, {}), {})

    def test_single_and_juliet(self):
        st = block()
        for s in st:
            s.windows += [(2, 4, "N"), (0, 4, "N")]             # no plain wall beside x 1
        out = {}
        T._lay_flats_parts(st, KIT, [], None, {}, {}, out)
        # (flats2) windows side by side (x 0 and 1, one flat): one balcony over the pair
        self.assertEqual(out[1][(0, 4)], KIT["balcony"]["N"]["start"])
        self.assertEqual(out[1][(1, 4)], KIT["balcony"]["N"]["end"])
        kit = R.flats_kit({"juliet": "black"})
        out = {}
        T._lay_flats_parts(block(levels=3), kit, [], None, {}, {}, out)
        self.assertEqual(out[1][(1, 4)], kit["juliet"]["N"])
        self.assertEqual(out[2][(1, 4)], kit["juliet"]["N"])            # stacked
        self.assertNotIn(0, out)

    def test_east_front_and_downpipe(self):
        grid = [[1, 1, 1, 1] for _ in range(6)]
        st = [Storey(grid, [Room("livingroom", 1)]), Storey(grid, [Room("livingroom", 2)], windows=[(4, 2, "W")])]
        out = {}
        T._lay_flats_parts(st, KIT, [], None, {}, {1: {(4, 3): "pipe"}}, out)
        self.assertEqual(out[1], {(4, 2): KIT["balcony"]["W"]["single"]})          # (flats2) on its window


class Art(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheet(self):
        import numpy as np
        from PIL import Image
        path = os.path.join(SHEETS, "other", SHEET + ".png")
        self.assertTrue(os.path.exists(path), path)
        a = np.asarray(Image.open(path).convert("RGBA"))
        tw, th = a.shape[1] // 8, a.shape[0] // 4
        for i in range(32):
            r, c = divmod(i, 8)
            self.assertGreater((a[r * th:(r + 1) * th, c * tw:(c + 1) * tw, 3] > 0).sum(), 20, i)
        self.assertEqual(len(json.load(open(path[:-4] + ".slots.json"))), 32)
        self.assertTrue(os.path.exists(os.path.join(SHEETS, "other", f"DEPTH_{SHEET}.png")))

    def test_sheet_in_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn(SHEET, order)
        self.assertGreater(order.index(SHEET), order.index("walls_house_uk_02_concrete_panel_garage"))


class Showcase(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        import standard_houses as SH
        self.SH = SH

    def tearDown(self):
        sys.path.remove(os.path.join(AC, "showcase_map"))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_flats_section(self):
        SH = self.SH
        plan = SH.plan()
        flats = [(e["style"], e["kind"]) for e in plan if e["kind"] in SH.FLAT_KINDS
                 and not e.get("s3_mirror")]      # (the mirrored stair tower: a second exhibit of one kind)
        self.assertEqual(sorted(flats), sorted((s, k) for s, ks in SH.FLATS.items() for k in ks))
        self.assertTrue(all(e["era"] == SH.FLATS_ERA for e in plan if e["kind"] in SH.FLAT_KINDS))
        self.assertFalse([e for e in plan if e["era"] == SH.FLATS_ERA and e["kind"] not in SH.FLAT_KINDS])
        self.assertTrue(any(lv == 4 for ks in SH.FLATS.values() for lv, _h in ks.values()))
        for (style, kind), show in SH.FLAT_SHOW.items():
            self.assertIn(kind, SH.FLATS[style])

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_new_semis(self):
        SH = self.SH
        semis = {e["style"] for e in SH.plan() if e["kind"] == "semi"}
        for s in ("uk_postwar_airey", "uk_bungalow_iw", "uk_bungalow_pw", "uk_bungalow_70s", "uk_council_70s"):
            self.assertIn(s, semis)


class References(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_catalogue_periods(self):
        ref = os.path.join(AC, "reference", "housing_periods")
        cat = json.load(open(os.path.join(ref, "catalogue.json"), encoding="utf-8"))["photos"]
        flats = [p for p in cat if p.get("period") == "Flats"]
        locks = [p for p in cat if p.get("period") == "Garages and lock-ups"]
        self.assertGreaterEqual(len(flats), 10)
        self.assertGreaterEqual(len(locks), 9)
        for p in flats + locks:
            self.assertTrue(os.path.exists(os.path.join(ref, p["folder"], p["local"])), p["local"])
            self.assertEqual(p["use"], "look")
            # (flatstyles package) CC0 and public-domain photos are open too
            self.assertTrue(p["licence"].startswith(("CC BY", "CC0", "Public domain")), p["local"])


if __name__ == "__main__":
    unittest.main()
