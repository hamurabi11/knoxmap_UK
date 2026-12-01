"""KnoxMap UK style review SR2/SR4/SR6 (the user's showcase review, 2026-11-16): colour clashes
(palette), listed looks (listed_building_maker design.listed_parts, apply.listed_parts) and the
smaller points. Run from Knoxmap:

    python -m unittest tests.test_sr2_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
AC = os.environ.get("KNOX_ASSET_CREATOR") or ukdirs.ASSETS or ""
LISTED = os.path.join(AC, "listed_building_maker")
sys.path[:0] = [PKG, os.path.join(ukdirs.UK, "src"),
                os.path.join(ukdirs.UK, "src", "regional"), LISTED,
                os.path.join(AC, "Tile_creator", "src"), AC]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
import design as D  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")


def palette():
    with open(PALETTE, encoding="utf-8") as f:
        return json.load(f)


def styles():
    return {s["name"]: s for s in palette()["palette"]["add"]}


def sheet(tile):
    return tile.rsplit("_", 1)[0] if tile and tile.rsplit("_", 1)[-1].isdigit() else tile


class Palette(unittest.TestCase):
    def setUp(self):
        self.s = styles()

    def test_tilehung_edwardian_on_a_white_ground_floor(self):
        s = self.s["uk_edwardian_tilehung"]
        self.assertIn(sheet(s["wall"]), ("walls_house_uk_02_roughcast_white", "walls_house_uk_02_render_white_bright"))
        self.assertIn("tilehung", s["upper_wall"])

    def test_bedford_park_brick_variant(self):
        s = self.s["uk_edwardian_tilehung_brick"]
        self.assertEqual(sheet(s["wall"]), "walls_house_uk_02_brick_orange_80s")
        self.assertEqual(s["plinth"], "dpc_orange80")
        self.assertEqual(s.get("bay"), "edw")  # SR7: its bay in its own brick (bays_uk_02_brick_orange_80s)
        subs = palette()["subtype_styles"]
        self.assertIn("uk_edwardian_tilehung_brick", subs["edw_semi"])
        self.assertIn("uk_edwardian_tilehung_brick", subs["edw_villa"])

    def test_tile_hung_upper_floor_and_gables_alike(self):
        for name, s in self.s.items():
            up = s.get("upper_wall") or ""
            if "tilehung" in up or "tile_hung" in up:
                self.assertEqual(sheet(s["caps"]), up, name)

    def test_rustic_and_town_cottage_redder_tiles(self):
        for name in ("uk_interwar_rustic", "uk_town_cottage_white_bright_tilehung"):
            self.assertEqual(self.s[name]["upper_wall"], "walls_house_uk_01_tile_hung", name)
        self.assertNotIn("plinth", self.s["uk_interwar_rustic"])
        self.assertEqual(sheet(self.s["uk_interwar_rustic"]["wall"]), "walls_house_uk_02_brick_red_50s")

    def test_bungalow_dark_roof_and_bay_brick_plinth(self):
        s = self.s["uk_bungalow_iw"]
        self.assertEqual(s["roof_sheet"], "roofs_uk_02_concrete_plain")
        self.assertEqual(s["roof_sheet_30"], "roofs_30_uk_02_concrete_plain")
        self.assertEqual(s["plinth"], "dpc_rededw")

    def test_seventies_white_tops(self):
        self.assertEqual(self.s["uk_estate_70s"]["upper_wall"], "walls_house_uk_02_weatherboard_white_70s")
        self.assertEqual(self.s["uk_terrace_70s"]["upper_wall"], "walls_house_uk_02_panel_white_70s")

    def test_panel_house_windows_one_kind(self):
        s = self.s["uk_estate_70s_panel"]
        self.assertEqual(s["window"], R.WIDE_WINDOWS[s["wide_windows"]])
        self.assertEqual(BT._window_variant(s["window"]), 14)

    def test_mock_tudor_upper_floor(self):
        self.assertEqual(self.s["uk_edwardian_tudor"]["upper_wall"], "walls_house_uk_02_mocktudor")

    def test_stucco_lines_and_porch(self):
        s = self.s["uk_georgian_stucco"]
        self.assertEqual(s["wall_trim"].get("band"), "band_white")
        self.assertEqual(s["wall_trim"].get("cornice"), "cornice_white")
        self.assertIn("porch", s["porch_alt"])

    def test_porch_alt_names_known_porches(self):
        for name, s in self.s.items():
            for p in (s.get("porch_alt") or {}):
                self.assertTrue(p in R.PORCHES3 or p in R.SURROUNDS, (name, p))
            self.assertLessEqual(sum((s.get("porch_alt") or {}).values()), 1.0, name)

    def test_trims_known(self):
        for name, s in self.s.items():
            for k, v in (s.get("wall_trim") or {}).items():
                self.assertTrue(v in R.TRIMS or v in R.HOUSE_TRIMS, (name, k, v))
            if s.get("plinth"):
                self.assertTrue(s["plinth"] in R.HOUSE_TRIMS or s["plinth"] in R.TRIMS, name)

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_every_uk_sheet_is_drawn(self):
        if not os.path.isdir(SHEETS):
            self.skipTest("no Tile_creator sheets")
        have = {f[:-4] for _d, _s, fs in os.walk(SHEETS) for f in fs if f.endswith(".png")}
        for name, s in self.s.items():
            for k in ("wall", "shaped", "caps", "caps_shallow", "caps_30", "upper_wall", "roof_sheet", "roof_sheet_30",
                      "window"):
                t = s.get(k)
                if t and ("_uk_" in t):
                    self.assertIn(sheet(t), have, (name, k, t))

    def test_house_parts_porch_alt_columned_porch_only_set_back(self):
        s = self.s["uk_georgian_stucco"]
        near = {"1": {"style": s["name"], "levels": 2}}
        far = {str(i): {"style": s["name"], "levels": 2} for i in range(2, 40)}
        import tempfile
        with tempfile.TemporaryDirectory() as area:
            with open(os.path.join(area, "buildings.geojson"), "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": {"osm_id": k, "setback_m": 1.0 if k == "1" else 9.0},
                     "geometry": None} for k in list(near) + list(far)]}, f)
            X.house_parts(near, palette(), area, [])
            X.house_parts(far, palette(), area, [])
        self.assertEqual(near["1"]["door_surround"], "doorcase")
        got = Counter(e["door_surround"] for e in far.values())
        self.assertTrue(got["porch"] and got["doorcase"], got)


class ListedDesign(unittest.TestCase):
    def spec(self, name):
        own = [s for s in palette()["palette"]["add"] if not (s.get("by_id_only") and "__" in s["name"])]
        return D.style_spec(name, {"add": own})

    def test_gutters_on_listed_brick_and_render(self):
        for name in ("uk_brick_flemish__tile__mullion", "uk_render_white__tile__casement_leaded",
                     "uk_flint__tile__", "uk_tile_hung__tile__casement"):
            self.assertEqual(self.spec(name)["gutter"], "cast_iron", name)
            self.assertIsNotNone(R.gutter_kit(self.spec(name)["gutter"]))

    def test_gutter_on_a_palette_or_vanilla_wall(self):
        self.assertEqual(self.spec("uk_stone__tile__mullion")["gutter"], "cast_iron")
        self.assertEqual(self.spec("uk_stone__thatch__mullion")["gutter"], "none")
        self.assertNotIn("eaves_course", self.spec("uk_brick_flemish__slate__sash_georgian"))   # dentils read as dots

    def test_no_gutter_on_thatch(self):
        for name in ("uk_timber_white__thatch__casement_leaded", "uk_brick_painted__thatch__casement_leaded"):
            self.assertEqual(self.spec(name)["gutter"], "none", name)
            self.assertIsNone(R.gutter_kit("none"))

    def test_white_casements_in_timber_and_white_boards(self):
        white = f"fixtures_windows_uk_01_{2 * D.WINDOW_KIT.index('casement'):03d}"
        for name in ("uk_timber_brick__tile__casement_leaded", "uk_timber_white__thatch__casement_leaded",
                     "uk_timber_white__tile__casement_leaded", "uk_weatherboard_white__tile__casement_leaded"):
            self.assertEqual(self.spec(name)["window"], white, name)
        leaded = f"fixtures_windows_uk_01_{2 * D.WINDOW_KIT.index('casement_leaded'):03d}"
        self.assertEqual(self.spec("uk_render_white__tile__casement_leaded")["window"], leaded)

    def test_georgian_brick_dressed(self):
        for name in ("uk_brick_flemish__slate__sash_georgian", "uk_brick_flemish__tile__sash_georgian",
                     "uk_brick_flemish__slate__sash_arched", "uk_brick_chequer__tile__sash_georgian"):
            s = self.spec(name)
            self.assertEqual(s["window_heads"], "keystone_stone", name)
            self.assertEqual(s["cills"], "stone", name)
            self.assertEqual(s["wall_trim"]["cornice"], "cornice_white", name)
            self.assertEqual(s["porch"], "doorcase", name)
            self.assertIn(s["window_heads"], R.HEAD_KINDS)
            self.assertIn(s["plinth"], R.HOUSE_TRIMS)
        self.assertNotIn("window_heads", self.spec("uk_brick_flemish__tile__mullion"))

    def test_tarred_weatherboard_contrast(self):
        s = self.spec("uk_weatherboard_black__tile__sash_georgian")
        self.assertEqual(s["cills"], "painted")
        self.assertEqual(s["wall_trim"], {"plinth": "plinth_brick"})
        self.assertIn(s["bargeboards"], R.BARGES)

    def test_parts_not_shared_between_specs(self):
        a = self.spec("uk_brick_flemish__slate__sash_georgian")
        a["wall_trim"]["band"] = "band_stone"
        self.assertNotIn("band", self.spec("uk_brick_flemish__tile__sash_georgian")["wall_trim"])

    def test_house_parts_gives_listed_gutter_and_dressings(self):
        pal = palette()
        spec = self.spec("uk_brick_flemish__slate__sash_georgian")
        pal["palette"]["add"].append(spec)
        out = {"5": {"style": spec["name"], "levels": 2}}
        X.house_parts(out, pal, os.path.join(HERE, "no_area"), [])
        e = out["5"]
        self.assertEqual(e["gutter"], "cast_iron")
        self.assertEqual(e["window_heads"], "keystone_stone")
        self.assertEqual(e["wall_trim"]["cornice"], "cornice_white")
        self.assertEqual(e["wall_trim"]["plinth"], "plinth_flemish")
        self.assertEqual(e["door_surround"], "doorcase")


class ListedApply(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import apply as A
        except Exception as ex:          # noqa: BLE001  (its map-side packages missing)
            raise unittest.SkipTest(f"listed apply.py not importable: {ex}")
        cls.A = A

    def test_owned_keys(self):
        for k in ("gutter", "window_heads", "window_heads_upper", "cills", "eaves_course", "bargeboards"):
            self.assertIn(k, self.A.OWNED)

    def test_listed_parts_replace_the_old_styles(self):
        e = {"style": "uk_brick_flemish__slate__sash_georgian", "gutter": "black_fascia", "window_heads": "soldier_brown",
             "wall_trim": {"plinth": "dpc_iwc"}}
        s = self.A.style_fields(e["style"], palette()["palette"])
        self.A.listed_parts(e, s, 1234, True, True, None, {"band": "band_stone"})
        self.assertEqual(e["gutter"], "cast_iron")
        self.assertEqual(e["window_heads"], "keystone_stone")
        self.assertEqual(e["wall_trim"], {"cornice": "cornice_white", "plinth": "plinth_flemish", "band": "band_stone"})
        self.assertEqual(e["door_surround"], "doorcase")

    def test_listings_own_trims_and_surround_win(self):
        e = {"style": "uk_brick_flemish__slate__sash_georgian", "door_surround": "porch"}
        s = self.A.style_fields(e["style"], palette()["palette"])
        self.A.listed_parts(e, s, 1, True, True, "porch", {"cornice": "cornice_stone"})
        self.assertEqual(e["wall_trim"]["cornice"], "cornice_stone")
        self.assertEqual(e["door_surround"], "porch")

    def test_doorcase_only_on_a_homes_main_building(self):
        for main, home in ((False, True), (True, False)):
            e = {"style": "uk_brick_flemish__slate__sash_georgian"}
            self.A.listed_parts(e, self.A.style_fields(e["style"], palette()["palette"]), 1, main, home)
            self.assertNotIn("door_surround", e)

    def test_thatch_takes_its_gutter_away(self):
        e = {"style": "uk_timber_white__thatch__casement_leaded", "gutter": "cast_iron"}
        self.A.listed_parts(e, self.A.style_fields(e["style"], palette()["palette"]), 1, True, True)
        self.assertEqual(e["gutter"], "none")

    def test_heads_not_over_an_upper_wall(self):
        e = {"style": "uk_brick_flemish__slate__sash_georgian", "upper_wall": ["x_000", "x_016"]}
        self.A.listed_parts(e, self.A.style_fields(e["style"], palette()["palette"]), 1, True, True)
        self.assertEqual(e["window_heads_upper"], "none")

    def test_dentils_only_under_a_white_cornice(self):
        got = Counter()
        for entry in range(400):
            e = {"style": "uk_georgian_town"}
            self.A.listed_parts(e, self.A.style_fields(e["style"], palette()["palette"]), entry, True, True, None,
                                {"cornice": "cornice_stone"})
            got[e.get("eaves_course")] += 1
        self.assertEqual(set(got), {None})
        got = Counter()
        for entry in range(400):
            e = {"style": "uk_georgian_town"}
            self.A.listed_parts(e, self.A.style_fields(e["style"], palette()["palette"]), entry, True, True)
            got[e.get("eaves_course")] += 1
        self.assertTrue(150 < got["dentil_white"] < 250, got)

    def test_palette_style_fields(self):
        s = self.A.style_fields("uk_georgian_town", palette()["palette"])
        self.assertEqual(s["window_heads"], "gauged_red")
        self.assertEqual(self.A.style_fields("no_such_style", palette()["palette"]), {})


class TarredBoards(unittest.TestCase):
    def test_lighter_than_near_black(self):
        sys.path.insert(0, os.path.join(LISTED, "makers"))
        try:
            import wall_kit as WK
        except Exception as ex:          # noqa: BLE001
            self.skipTest(f"wall_kit not importable: {ex}")
        import numpy as np
        tex = WK.MATERIALS["weatherboard_black"][0](np.random.default_rng(1))
        self.assertGreater(tex.mean(), 50)            # was about 40: the laps lost at 1x
        self.assertLess(tex.mean(), 75)               # still tarred, darker than any brick


if __name__ == "__main__":
    unittest.main()
