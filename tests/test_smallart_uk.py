"""KnoxMap UK smallart (2026-11-17; BACKLOG SR7, SR8): the white string course under a cornice and
its art, the 1930s porch after its door, the listed white weatherboard's wall set. Run from Knoxmap:

    python -m unittest tests.test_smallart_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import sys
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
LISTED = os.path.join(AC, "listed_building_maker")
sys.path[:0] = [PKG, os.path.join(MAPPING, "Building_types", "src"),
                os.path.join(MAPPING, "Building_types", "src", "regional"), LISTED,
                os.path.join(AC, "Tile_creator", "src"), AC]
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
import design as D  # noqa: E402

PALETTE = os.path.join(MAPPING, "Building_types", "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")


def load_palette():
    with open(PALETTE, encoding="utf-8") as f:
        return json.load(f)


def storey(w, h):
    return SimpleNamespace(grid=[[1] * w for _ in range(h)], windows=[], doors=[], party=set(),
                           shop_front=[], open_edge=set(), railing=set())


class BandUnderCornice(unittest.TestCase):
    """SR7: on a two-storey house the band and the cornice share the eaves front's squares."""
    TRIMS = {"band": ("bw", "bn"), "cornice": ("cw", "cn")}

    def lay(self):
        sts = [storey(8, 6), storey(8, 6)]
        tiles, bands = {}, {}
        pieces = {2: [("PeakWE", "Three", {}, (0, 0, 8, 6))]}
        T._lay_trims(sts, 8, 6, self.TRIMS, tiles, None, None, T._verge_edges(sts, pieces), bands)
        return tiles.get(1, {}), bands.get(1, {})

    def test_the_eaves_front_has_both(self):
        tiles, bands = self.lay()
        front = {(x, 6) for x in range(8)}
        self.assertEqual({sq for sq, t in tiles.items() if t == "cn"}, front)
        self.assertEqual({sq for sq, t in bands.items() if t == "bn"}, front)

    def test_the_gable_keeps_its_band_in_the_one_layer(self):
        tiles, bands = self.lay()
        self.assertEqual({sq for sq, t in tiles.items() if t == "bw"}, {(8, y) for y in range(6)})
        self.assertFalse([sq for sq in bands if sq[0] == 8])

    def test_without_bands_it_is_as_before(self):
        sts = [storey(8, 6), storey(8, 6)]
        tiles: dict = {}
        T._lay_trims(sts, 8, 6, self.TRIMS, tiles, None, None, set())
        self.assertEqual(tiles[1][(3, 6)], "cn")

    def test_the_band_layer_is_its_own(self):
        self.assertNotIn(T.BAND_LAYER, set(T.DRESS_LAYERS) | {"WallFurniture", "WallFurniture2", T.CLIMBER_LAYER,
                                                             "Curtains2", T.GUTTER_LAYER, T.PENT_LAYER})


class BandArt(unittest.TestCase):
    """SR7: the white band (wall_trim_uk_01 4/5) lighter than the white renders, with a shadow."""

    def setUp(self):
        from PIL import Image
        import numpy as np
        p = os.path.join(SHEETS, "building_parts", "wall_trim_uk_01.png")
        if not os.path.exists(p):
            self.skipTest("no wall_trim_uk_01 sheet")
        self.sheet = np.asarray(Image.open(p).convert("RGBA"))

    def tile(self, k):
        r, c = divmod(k, 8)
        return self.sheet[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128]

    def test_lit_face_is_lighter_than_render(self):
        t = self.tile(5)                       # the north piece: a south (lit) front
        x = 64
        ys = [y for y in range(256) if t[y, x, 3] == 255]
        self.assertGreaterEqual(min(int(t[y, x, :3].min()) for y in ys), 234)

    def test_a_shadow_under_each_piece(self):
        for k, rows in ((4, 2), (5, 1)):
            t = self.tile(k)
            x = 40 if k == 4 else 88
            soft = [y for y in range(256) if 0 < t[y, x, 3] < 255]
            self.assertEqual(len(soft), rows, k)
            self.assertTrue(all(t[y, x, :3].max() == 0 for y in soft))


class PorchAfterDoor(unittest.TestCase):
    """SR7: a house porch is drawn after its square's door frame and door."""

    def test_porch_after_the_door(self):
        sys.path.insert(0, HERE)
        try:
            from test_buildtiles import grid, tbx
        finally:
            sys.path.remove(HERE)
        t = tbx(4, 3, [(grid(4, 3), [dict(type="door", x=1, y=3, dir="N")])])
        porch = R.HOUSE_PORCH_SHEET + "_003"
        rows = ["0,0,0,0,0"] * 3 + ["0,1,0,0,0"]
        layer = '<tiles layer="WallFurniture">\n' + ",\n".join(rows) + "\n</tiles>"
        t = t.replace("<building ", "<building ", 1).replace(
            "<room Name=", f'<user_tiles><tile tile="{porch}"/></user_tiles><room Name=', 1).replace(
            "</rooms></floor>", "</rooms>" + layer + "</floor>", 1)
        sq = BT.level_tiles(BT.parse_tbx(t), 0)[(1, 3)]
        self.assertEqual(sq[-3:], ["frame_1", "door_1", BT.tile_name(porch)])

    def test_the_sheet_is_the_house_porches(self):
        self.assertEqual(BT.PORCH_SHEETS, (R.HOUSE_PORCH_SHEET + "_",))


class WeatherboardWallSet(unittest.TestCase):
    """SR8: the listed white weatherboard's wall set, the drawn sheet or the game's clapboard."""
    NAME = "uk_weatherboard_white__tile__casement_leaded"

    def palette(self, wall_set):
        pal = load_palette()
        own = [dict(s) for s in pal["palette"]["add"] if not (s.get("by_id_only") and "__" in s["name"])]
        for s in own:
            if s["name"] == "listed_wall_weatherboard_white":
                s["wall_set"] = wall_set
        return {"add": own}

    def test_the_palette_has_the_option(self):
        pal = load_palette()
        s = {x["name"]: x for x in pal["palette"]["add"]}["listed_wall_weatherboard_white"]
        self.assertIn(s["wall_set"], ("kit", "vanilla"))
        self.assertTrue(s["by_id_only"])
        self.assertEqual(s["wall"], "walls_exterior_house_01_032")

    def test_vanilla_takes_the_game_walls(self):
        spec = D.style_spec(self.NAME, self.palette("vanilla"))
        self.assertEqual(spec["wall"], "walls_exterior_house_01_032")
        self.assertEqual(spec["shaped"], "walls_exterior_house_06_000")
        self.assertEqual(spec["caps"], "walls_exterior_roofs_03_024")
        self.assertEqual(spec["roof_sheet"], "roofs_uk_01_tile")       # the rest of the listed look stays
        self.assertEqual(spec["window"], f"fixtures_windows_uk_01_{2 * D.WINDOW_KIT.index('casement'):03d}")

    def test_kit_keeps_the_drawn_sheet(self):
        spec = D.style_spec(self.NAME, self.palette("kit"))
        self.assertEqual(spec["wall"], "walls_house_uk_01_weatherboard_white_000")
        self.assertEqual(spec["caps"], "walls_house_uk_01_weatherboard_white_048")

    def test_other_kit_walls_untouched(self):
        a = D.style_spec("uk_weatherboard_black__tile__sash_georgian", self.palette("vanilla"))
        self.assertEqual(a["wall"], "walls_house_uk_01_weatherboard_black_000")


if __name__ == "__main__":
    unittest.main()
