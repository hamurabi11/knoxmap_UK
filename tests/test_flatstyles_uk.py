"""KnoxMap UK flatstyles package (2026-11-17): purpose-built flats styles by period - the eight
styles in the palette, the lookup that gives them to real blocks (palette `flats_by_period`,
export_regional.flats_period_style), a flat-roofed block (`flat_roof`), the solid-fronted
balconies (regional_uk.flats_kit, sheet fixtures_balconies_uk_03) and the three new wall kits,
the pack order, the showcase's Flats section in period order, the deck's order and the
references. Run from Knoxmap:

    python -m unittest tests.test_flatstyles_uk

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
sys.path[:0] = [PKG, os.path.join(ukdirs.UK, "src"),
                os.path.join(ukdirs.UK, "src", "regional")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")
NEW = ("uk_flats_vic_mansion", "uk_flats_vic_model", "uk_flats_edw_cottage", "uk_flats_iw_council",
       "uk_flats_iw_moderne", "uk_flats_50s", "uk_flats_60s_system", "uk_flats_70s_vernacular")
WALL_SHEETS = ("walls_house_uk_02_brick_stock_vic", "walls_house_uk_02_concrete_panel_system",
               "walls_house_uk_02_tilehung_dark_70s")


def palette():
    return json.load(open(PALETTE, encoding="utf-8"))


def styles():
    return {s["name"]: s for s in palette()["palette"]["add"]}


def row(subtype, era="", year="", social="", homes=6, epc_type="Flat"):
    return {"subtype": subtype, "look": subtype, "era": era, "epc_year": year, "epc_social": social,
            "uprn_count": str(homes), "epc_type": epc_type}


class Palette(unittest.TestCase):
    def test_styles(self):
        st, pal = styles(), palette()
        sheets = set(json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8")))
        for name in NEW:
            s = st[name]
            self.assertTrue(s.get("by_id_only"), name)
            self.assertIn(name, pal["palette"]["uk_stand_ins"])
            for k in ("wall", "shaped", "caps", "upper_wall", "roof_sheet"):
                if s.get(k):
                    base = re.sub(r"_\d{3}$", "", s[k])
                    self.assertTrue(base in sheets or base.startswith(("walls_house_uk_01", "roofs_uk_01")), (name, k, base))
            f = s["flats"]
            self.assertTrue(f.get("panel"), name)
            self.assertLessEqual(sum((f.get("balcony") or {}).values()) + sum((f.get("juliet") or {}).values()), 1.0)
            kinds = set(R.FLAT_BALCONIES) | set(R.FLATSTYLE_BALCONIES)
            self.assertTrue(set(f.get("balcony") or {}) <= kinds, name)
            for k in ("garage", "conservatory", "bay", "porch_alt"):          # a house's, not a block's
                self.assertNotIn(k, s, (name, k))

    def test_upper_floor_another_material(self):
        # the user's rule: an upper floor reads as a different material, never a band of the brick below
        st = styles()
        for name in NEW:
            up = st[name].get("upper_wall")
            if up:
                wall = st[name]["wall"]
                self.assertNotIn("brick", up, name)
                self.assertTrue("brick" in wall, name)

    def test_flat_roofs(self):
        st = styles()
        flat = {n for n in NEW if st[n].get("flat_roof")}
        self.assertEqual(flat, {"uk_flats_iw_moderne", "uk_flats_60s_system"})
        for n in flat:
            self.assertFalse(st[n].get("chimney"))
            self.assertTrue(st[n].get("flat_tops"))


class Lookup(unittest.TestCase):
    T = palette()["flats_by_period"]

    def style(self, r, roof=None):
        return X.flats_period_style(r, roof, r["look"], self.T)

    def test_rules_name_styles(self):
        st = styles()
        for x in self.T["rules"]:
            self.assertIn(x["style"], st)
        self.assertEqual({x["style"] for x in self.T["rules"]}, set(NEW))

    def test_period(self):
        gable = {"roof_shape": "gable", "storeys_lidar": "3"}
        self.assertEqual(self.style(row("flats_period", "pre1900", homes=12), gable), "uk_flats_vic_mansion")
        self.assertEqual(self.style(row("flats_period", "pre1900", social="0.8"), gable), "uk_flats_vic_model")
        self.assertIsNone(self.style(row("flats_period", "pre1900", homes=12, epc_type=""), gable))   # no certificate
        self.assertIsNone(self.style(row("flats_period", "pre1900", homes=3), gable))
        # 1900-29 with 5+ homes is the flats2 package's (uk_flats_edwardian); a small two-storey one cottage flats
        self.assertIsNone(self.style(row("flats_period", "1900_1929", "1930", homes=10), gable))
        self.assertEqual(self.style(row("flats_period", "1900_1929", homes=4), {"storeys_lidar": "2"}), "uk_flats_edw_cottage")
        self.assertEqual(self.style(row("flats_period", "1930_1949", homes=4), gable), "uk_flats_iw_council")
        self.assertEqual(self.style(row("flats_period", "1930_1949"), {"roof_shape": "flat"}), "uk_flats_iw_moderne")

    def test_postwar(self):
        gable = {"roof_shape": "gable"}
        self.assertEqual(self.style(row("flats_postwar", "1950_1966"), gable), "uk_flats_50s")
        self.assertEqual(self.style(row("flats_postwar", "1950_1966", "1950"), gable), "uk_flats_50s")
        self.assertIsNone(self.style(row("flats_postwar", "1967_1982"), gable))             # stays uk_flats_pw
        self.assertIsNone(self.style(row("flats_postwar", "1967_1982", "1967"), gable))
        self.assertEqual(self.style(row("flats_postwar", "1967_1982", "1976"), gable), "uk_flats_70s_vernacular")
        self.assertEqual(self.style(row("flats_postwar", "1967_1982"), {"roof_shape": "flat"}), "uk_flats_60s_system")
        self.assertIsNone(self.style(row("flats_modern", "1983_1995"), gable))
        self.assertIsNone(X.flats_period_style(row("flats_postwar", "1950_1966"), gable, "flats_postwar", None))

    def test_house_parts_flat_roof(self):
        area = tempfile.mkdtemp()
        out = {"1": {"style": "uk_flats_iw_moderne", "levels": 3}, "2": {"style": "uk_flats_iw_moderne", "levels": 3},
               "3": {"style": "uk_flats_50s", "levels": 3}}
        feats = [{"properties": {"osm_id": "1", "knox_dwelling": "flats"}, "geometry": None},
                 {"properties": {"osm_id": "2", "knox_dwelling": "house"}, "geometry": None},
                 {"properties": {"osm_id": "3", "knox_dwelling": "flats"}, "geometry": None}]
        X.house_parts(out, palette(), area, feats)
        self.assertTrue(out["1"].get("flat_roof"))
        self.assertNotIn("flat_roof", out["2"])
        self.assertNotIn("flat_roof", out["3"])
        self.assertTrue(out["3"].get("hip"))


class Kit(unittest.TestCase):
    def test_flatstyle_balconies(self):
        sheet = R.FLATSTYLE_SHEET
        for b, kind in enumerate(R.FLATSTYLE_BALCONIES):
            kit = R.flats_kit({"balcony": kind, "juliet": None, "panel": True})
            self.assertEqual(kit["balcony"]["W"]["mid"], f"{sheet}_{8 * b:03d}")
            self.assertEqual(kit["balcony"]["N"]["single"], f"{sheet}_{8 * b + 7:03d}")
            self.assertIsNotNone(kit["panel"])
        self.assertIn("flats_parts", R.flats_style({"flats": {"balcony": "moderne"}}, {}, "apartment"))
        self.assertEqual(R.flats_kit({"balcony": "pw_steel"})["balcony"]["W"]["mid"], f"{R.FLATS_SHEET}_000")
        self.assertIsNone(R.flats_kit({"balcony": None, "juliet": None, "panel": False}))
        self.assertIn(sheet + "_", BT.ED5_SHEETS)

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheets(self):
        import numpy as np
        from PIL import Image
        path = os.path.join(SHEETS, "other", R.FLATSTYLE_SHEET + ".png")
        self.assertTrue(os.path.exists(path), path)
        a = np.asarray(Image.open(path).convert("RGBA"))
        tw, th = a.shape[1] // 8, a.shape[0] // 4
        for i in range(32):
            r, c = divmod(i, 8)
            self.assertGreater((a[r * th:(r + 1) * th, c * tw:(c + 1) * tw, 3] > 0).sum(), 20, i)
        self.assertTrue(os.path.exists(os.path.join(SHEETS, "other", f"DEPTH_{R.FLATSTYLE_SHEET}.png")))
        for w in WALL_SHEETS:
            p = os.path.join(SHEETS, "walls_house", w + ".png")
            self.assertTrue(os.path.exists(p), p)
            self.assertTrue(os.path.exists(p[:-4] + ".slots.json"))

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        for s in WALL_SHEETS + (R.FLATSTYLE_SHEET,):
            self.assertIn(s, order)
            self.assertGreater(order.index(s), order.index("fixtures_balconies_uk_01"))


class Showcase(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        import standard_houses as SH
        self.SH = SH

    def tearDown(self):
        sys.path.remove(os.path.join(AC, "showcase_map"))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_flats_section_by_period(self):
        SH = self.SH
        blocks = [e["style"] for e in SH.plan() if e["kind"] == "period"]
        for n in NEW:
            self.assertIn(n, blocks)
        self.assertEqual(blocks, sorted(blocks, key=SH.FLAT_PERIOD.get))      # grouped by era
        kinds = [e["kind"] for e in SH.plan() if e["era"] == SH.FLATS_ERA]
        self.assertEqual(kinds[:len(NEW)], ["period"] * len(NEW))           # first in the section
        self.assertEqual(SH.FLAT_SIZES["period"], (15, 8))                  # a hipped style can hip (7 across, odd)
        for n in NEW:
            self.assertLessEqual(max(lv for lv, _h in SH.FLATS[n].values()), 4)   # the room solver's four

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_deck_order(self):
        src = open(os.path.join(ukdirs.UK, "out", "session_2026-11-17b", "tools", "build_deck.py"),
                   encoding="utf-8").read()
        self.assertIn("FLAT_PERIOD.get(s[\"style\"], 50)", src)
        self.assertIn("FLAT_PERIOD = " + repr(self.SH.FLAT_PERIOD).replace("'", '"')[:30], src.replace("\n", "").replace("               ", " "))


class References(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_refs(self):
        ref = os.path.join(AC, "reference", "housing_periods")
        cat = json.load(open(os.path.join(ref, "catalogue.json"), encoding="utf-8"))["photos"]
        mine = [p for p in cat if p.get("folder") == "flats_periods"]
        self.assertGreaterEqual(len(mine), 16)
        for p in mine:
            self.assertEqual(p["period"], "Flats")
            self.assertEqual(p["use"], "look")
            self.assertTrue(os.path.exists(os.path.join(ref, p["folder"], p["local"])), p["local"])
        cfg = os.path.join(ukdirs.UK, "out", "session_2026-11-17b", "tools", "hp", "cfg.json")
        if os.path.exists(cfg):
            got = {c["style"]: c for c in json.load(open(cfg, encoding="utf-8"))}
            for n in NEW:
                self.assertGreaterEqual(len(got[n]["refs"]), 2, n)
                for r in got[n]["refs"]:
                    self.assertTrue(os.path.exists(os.path.normpath(os.path.join(os.path.dirname(cfg), r["path"]))), r)


if __name__ == "__main__":
    unittest.main()
