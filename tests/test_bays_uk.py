"""KnoxMap UK style review SR7 (2026-11-17): bays drawn in the house's ground wall (housing_kit
parts.py bays_uk_02_<wall>, export_regional house_parts `bay_wall`, regional_uk.bay_tiles) and the
Edwardian red brick toned towards the photos. Run from Knoxmap:

    python -m unittest tests.test_bays_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import colorsys
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
sys.path[:0] = [PKG, os.path.join(MAPPING, "Building_types", "src"),
                os.path.join(MAPPING, "Building_types", "src", "regional")]
from knoxbuild import regional_uk as R  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(MAPPING, "Building_types", "palettes", "english.json")
KIT = os.path.join(AC, "housing_kit")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def palette():
    return json.loads(read(PALETTE))


def parts_for(style, setback=3.0):
    """house_parts on one two-storey house of `style`, `setback` metres from its road."""
    with tempfile.TemporaryDirectory() as area:
        with open(os.path.join(area, "buildings.geojson"), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"osm_id": "1", "setback_m": setback, "form": "detached"},
                 "geometry": None}]}, f)
        out = {"1": {"style": style, "levels": 2, "front": "S"}}
        X.house_parts(out, palette(), area, [])
    return out["1"]


class BayWall(unittest.TestCase):
    def test_bay_tiles_default_sheet(self):
        t = R.bay_tiles("edw")
        self.assertEqual(t["lower"], ("bays_uk_01_002", "bays_uk_01_003"))
        self.assertEqual(R.bay_tiles("edw", "walls_house_uk_02_brick_red_edw"), t)
        self.assertEqual(R.bay_tiles("vic", "walls_house_uk_01_brick_flemish")["single"],
                         ("bays_uk_01_000", "bays_uk_01_001"))

    def test_bay_tiles_wall_sheet(self):
        t = R.bay_tiles("edw", "walls_house_uk_02_roughcast_white")
        self.assertEqual(t["lower"], ("bays_uk_02_roughcast_white_002", "bays_uk_02_roughcast_white_003"))
        self.assertEqual(t["wide_single"][1], ("bays_uk_02_roughcast_white_030", "bays_uk_02_roughcast_white_031"))
        self.assertEqual(R.bay_tiles("iw", "walls_house_uk_02_pebbledash_cream")["single"][0],
                         "bays_uk_02_pebbledash_cream_012")
        self.assertIsNone(R.bay_tiles(None, "walls_house_uk_02_roughcast_white"))

    def test_house_parts_bay_wall(self):
        cases = {"uk_edwardian": "walls_house_uk_02_brick_red_edw",
                 "uk_edwardian_tilehung": "walls_house_uk_02_roughcast_white",
                 "uk_edwardian_tilehung_brick": "walls_house_uk_02_brick_orange_80s",
                 "uk_interwar_dash": "walls_house_uk_02_pebbledash_cream",
                 "uk_bungalow_iw": "walls_house_uk_02_pebbledash_cream",
                 "uk_victorian_poly": "walls_house_uk_02_brick_red_poly",
                 "uk_estate_80s_render": "walls_house_uk_02_brick_buff_80s"}
        for style, wall in cases.items():
            e = parts_for(style)
            self.assertTrue(e.get("bay"), style)
            self.assertEqual(e.get("bay_wall"), wall, style)
        self.assertNotIn("bay_wall", parts_for("uk_edwardian", setback=0.5))      # no bay, no bay wall

    def test_every_bay_wall_sheet_in_pack_order(self):
        order = json.loads(read(os.path.join(KIT, "sheets.order.json")))
        for sheet in R.BAY_WALL_SHEETS.values():
            self.assertIn(sheet, order)
        self.assertEqual(len(order), len(set(order)))

    def test_bay_walls_match_the_kit(self):
        """regional_uk's sheets are exactly the ones parts.py draws (BAY_WALLS)."""
        src = read(os.path.join(KIT, "parts.py"))
        for wall_set, sheet in R.BAY_WALL_SHEETS.items():
            w = wall_set[len("walls_house_uk_02_"):]
            self.assertEqual(sheet, f"bays_uk_02_{w}")
            self.assertIn(f'"{w}"', src.split("BAY_WALLS = [", 1)[1].split("]", 1)[0])

    def test_styles_with_a_bay_in_a_wall_of_their_own(self):
        """Every style with a bay on a white, pebbledash or orange ground floor gets a sheet of
        its ground wall (the review's clash: an Edwardian red bay on a white wall)."""
        for s in palette()["palette"]["add"]:
            wall = (s.get("wall") or "").rsplit("_", 1)[0]
            if s.get("bay") and any(k in wall for k in ("roughcast", "pebbledash", "orange", "buff")):
                self.assertIn(wall, R.BAY_WALL_SHEETS, s["name"])


class EdwardianBrick(unittest.TestCase):
    def test_less_red(self):
        """The brick's main tone towards the photos' orange-brown: hue 12-18 degrees, saturation
        under 0.6 (it was 10 degrees, 0.62), still apart from the 1980s orange."""
        src = read(os.path.join(KIT, "housing_kit.py"))
        line = src.split('"brick_red_edw": (multi_brick([', 1)[1]
        rgb = tuple(int(v) for v in line.split(")", 1)[0].strip("( ").split(","))
        h, _l, s = colorsys.rgb_to_hls(*(v / 255 for v in rgb))
        self.assertTrue(12 <= h * 360 <= 18, (rgb, h * 360))
        self.assertLess(s, 0.6)
        self.assertNotEqual(rgb, (152, 74, 58))


if __name__ == "__main__":
    unittest.main()
