"""KnoxMap UK SR5 roof overhang (2026-11-17): eaves and verges carried a little past the walls on the
timber-frame and thatched styles (housing_kit/overhangs.py, trims_overhang_uk_01; regional_uk
overhang_kit / overhang_style; tbx._lay_overhangs, _lay_far_verges; export_regional.house_parts;
design.style_spec; apply.listed_parts). Run from Knoxmap:

    python -m unittest tests.test_sr5_overhang_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
LISTED = os.path.join(AC, "listed_building_maker")
sys.path[:0] = [PKG, os.path.join(MAPPING, "Building_types", "src"),
                os.path.join(MAPPING, "Building_types", "src", "regional"), LISTED,
                os.path.join(AC, "Tile_creator", "src"), AC]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import assets_uk as A  # noqa: E402
import design as D  # noqa: E402

PALETTE = os.path.join(MAPPING, "Building_types", "palettes", "english.json")
CAP = {"cappedW": True, "cappedN": True, "cappedE": True, "cappedS": True}
SHEET = "trims_overhang_uk_01"


class St:
    def __init__(self, grid, party=()):
        self.grid, self.party = grid, set(party)


def box(w, h):
    return [[1] * w for _ in range(h)]


def styles():
    with open(PALETTE, encoding="utf-8") as f:
        return {s["name"]: s for s in json.load(f)["palette"]["add"]}


def n(tile):
    return int(tile.rsplit("_", 1)[1])


class Palette(unittest.TestCase):
    def test_timber_and_thatch_only(self):
        st = styles()
        self.assertEqual(st["uk_vernacular_timber"].get("eaves_overhang"), "tile")
        self.assertEqual(st["uk_vern_thatch"].get("eaves_overhang"), "thatch")
        have = {k for k, s in st.items() if s.get("eaves_overhang")}
        self.assertEqual(have, {"uk_vernacular_timber", "uk_vern_thatch"})

    def test_listed_styles(self):
        pal = {"add": [s for s in styles().values() if "__" not in s["name"]]}
        spec = lambda name: D.style_spec(name, pal)     # noqa: E731
        self.assertEqual(spec("uk_timber_white__tile__casement_leaded").get("eaves_overhang"), "tile")
        self.assertEqual(spec("uk_timber_brick__tile__casement_leaded").get("eaves_overhang"), "tile")
        self.assertEqual(spec("uk_timber_white__thatch__casement_leaded").get("eaves_overhang"), "thatch")
        self.assertEqual(spec("uk_brick_painted__thatch__casement_leaded").get("eaves_overhang"), "thatch")
        self.assertNotIn("eaves_overhang", spec("uk_brick_flemish__tile__sash_georgian"))
        self.assertNotIn("eaves_overhang", spec("uk_timber_white__slate__casement"))

    def test_vanilla_mode_drops_it(self):
        self.assertIn("eaves_overhang", A.UK_KEYS)


class Kit(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(R.overhang_kit("tile")["eaves45"], 0)
        k = R.overhang_kit("tile", "cast_iron")
        self.assertEqual((k["sheet"], k["kind"], k["eaves45"], k["verge"], k["far"]), ("trims_overhang_uk_02", "tile_gutter", 0, 16, 88))
        self.assertEqual(R.overhang_kit("tile", "none")["kind"], "tile")
        self.assertEqual(R.overhang_kit("thatch", "none")["eaves30"], 8)                 # its own sheet, _03
        self.assertIsNone(R.overhang_kit(None))
        self.assertIsNone(R.overhang_kit("slate"))

    def test_style_thatch_slopes_swapped(self):
        style = {"name": "x", "roof": {"slopes": {"tiles": {"SlopeS1": "roofs_uk_01_thatch_000",
                                                              "SlopeS2": "roofs_uk_01_thatch_001",
                                                              "Slope30E1": "roofs_30_uk_01_thatch_013"}}}}
        s = R.overhang_style({"eaves_overhang": "thatch"}, style)
        tiles = s["roof"]["slopes"]["tiles"]
        self.assertEqual(tiles["SlopeS1"], f"trims_overhang_uk_03_{82:03d}")
        self.assertEqual(tiles["Slope30E1"], f"trims_overhang_uk_03_{85:03d}")
        self.assertEqual(tiles["SlopeS2"], "roofs_uk_01_thatch_001")
        self.assertEqual(style["roof"]["slopes"]["tiles"]["SlopeS1"], "roofs_uk_01_thatch_000")   # not changed in place
        self.assertIs(R.overhang_style({}, style), style)
        # a tile roof keeps its slopes
        t = R.overhang_style({"eaves_overhang": "tile", "gutter": "cast_iron"}, style)
        self.assertEqual(t["roof"], style["roof"])
        self.assertEqual(t["eaves_overhang"]["kind"], "tile_gutter")

    def test_matches_the_art(self):
        """The far verge table and its pieces a level up as the art module draws them."""
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import overhangs as O
        except Exception as e:                       # (its makers' imports: the asset_creator tree)
            self.skipTest(f"overhangs.py not importable here: {e}")
        self.assertEqual(tuple(O.FAR_KINDS), R.OVERHANG_FAR_KINDS)
        self.assertEqual((O.BLOCK, O.FAR0, O.COVERINGS), (R.OVERHANG_BLOCK, R.OVERHANG_FAR, list(R.OVERHANG_KINDS)))
        self.assertEqual(set(O.far_high()), set(R.OVERHANG_FAR_HIGH))


class Lay(unittest.TestCase):
    def lay(self, st, w, h, pieces, kind="thatch", gutter=None):
        return T._lay_overhangs(st, w, h, pieces, R.overhang_kit(kind, gutter), None)

    def test_gabled_house(self):
        st = [St(box(9, 7)), St(box(9, 7))]
        out = self.lay(st, 9, 7, {2: [("PeakWE", "Three", CAP, (0, 0, 9, 7))]})
        eaves = out[1][T.OVERHANG_EAVES_LAYER]
        b = 0                                                         # thatch (its own sheet, _03)
        self.assertEqual(n(eaves[(0, 7)]), b + 2)                      # carried past the west gable
        self.assertTrue(all(n(eaves[(x, 7)]) == b for x in range(1, 9)))
        self.assertEqual(n(eaves[(9, 7)]), b + 5)                      # ...and past the east one
        verge = out[2][T.OVERHANG_VERGE_LAYER]
        # the east gable's caps: rows 0-6 at x = 9 (the flat top's row too)
        self.assertEqual({p for p in verge if p[0] == 9}, {(9, y) for y in range(7)})
        self.assertEqual(n(verge[(9, 3)]), b + 16 + 64)                # CapGapE3
        # the west gable: the south half's rows, the flat top, the eave's corner on the roof floor
        far = {p: n(t) for p, t in verge.items() if p[0] == 0}
        kinds = R.OVERHANG_FAR_KINDS
        k = lambda key: b + 88 + 4 * kinds.index(key)                  # noqa: E731
        self.assertEqual(far[(0, 6)], k(("rise", 1, "t", 45)))
        self.assertEqual(far[(0, 4)], k(("rise", 3, "f", 45)))
        self.assertEqual(far[(0, 3)], k(("gap", 3, "n", 45)))
        self.assertEqual(far[(0, 7)], k(("corner", 0, "", 45)))
        self.assertNotIn((0, 1), far)                                  # the north half: nothing
        self.assertEqual(n(out[3][T.OVERHANG_VERGE_LAYER][(0, 3)]), k(("gap", 3, "n", 45)) + 1)   # a level up

    def test_party_walls(self):
        # the west house of a pair: no verge on the party wall's side, the eave runs on across it
        st = [St(box(5, 7), party={(5, y, "W") for y in range(7)})] * 2
        out = self.lay(st, 5, 7, {2: [("PeakWE", "Three", CAP, (0, 0, 5, 7))]}, "tile", "cast_iron")
        self.assertNotIn((5, 7), out[1][T.OVERHANG_EAVES_LAYER])
        self.assertFalse([p for p in out[2][T.OVERHANG_VERGE_LAYER] if p[0] == 5])

    def test_hip_is_flush_at_its_far_corners(self):
        st = [St(box(7, 7)), St(box(7, 7))]
        out = self.lay(st, 7, 7, {2: [("Peak30Quad", "Zero", CAP, (0, 0, 7, 7))]}, "tile", "cast_iron")
        eaves = out[1][T.OVERHANG_EAVES_LAYER]
        b = 0 + 8                                                      # tile_gutter (its own sheet, _02), 30 degrees
        self.assertEqual(n(eaves[(7, 7)]), b + 4)                      # the mitred corner
        self.assertEqual(n(eaves[(0, 7)]), b + 0)                      # a plain run: no far verge at a hip
        self.assertEqual(n(eaves[(7, 0)]), b + 1)
        self.assertNotIn(2, out)


if __name__ == "__main__":
    unittest.main()
