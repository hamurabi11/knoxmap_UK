"""KnoxMap UK round 2, package `consart` (2026-11-17): BACKLOG SR9's art - the conservatory's
lean-to falling north and west (walls_conservatory_uk_02), so a house whose back faces north or
west gets its conservatory. Run from Knoxmap:

    python -m unittest tests.test_consart_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
sys.path[:0] = [PKG, os.path.join(MAPPING, "Building_types", "src"),
                os.path.join(MAPPING, "Building_types", "src", "regional")]
from knoxbuild import gardens_uk as G  # noqa: E402


class ConsRoofTable(unittest.TestCase):
    def test_every_fall_and_depth(self):
        for fall in "SENW":
            self.assertIn(fall, G.CONS_CHEEK)
            for deep in (2, 3):
                self.assertEqual(len(G.CONS_ROOF[(fall, deep)]), deep)

    def test_north_and_west_on_the_second_sheet(self):
        for fall in "NW":
            for deep in (2, 3):
                self.assertTrue(all(0 <= i < 8 for i in G.CONS_ROOF[(fall, deep)]))
            self.assertTrue(8 <= G.CONS_CHEEK[fall] and G.CONS_CHEEK[fall] + 2 < 14)
        self.assertEqual(G.CONS2, "walls_conservatory_uk_02_")
        self.assertEqual(G.CONS2_BASE, {"upvc": 0, "victorian": 16})


class ConsTbx(unittest.TestCase):
    def names(self, fall, kind, w=3, h=3):
        return set(re.findall(r'walls_conservatory_uk_0[12]_\d{3}', G.conservatory_tbx(w, h, fall, kind)))

    def test_north_roof_and_triangles(self):
        n = self.names("N", "upvc")
        for i in (0, 1, 3, 8, 9, 10):                      # 3-deep roof rows 1-3, triangle rows 1-3
            self.assertIn(f"walls_conservatory_uk_02_{i:03d}", n)
        self.assertNotIn("walls_conservatory_uk_01_016", n)  # no south-falling piece
        v = self.names("N", "victorian", 3, 2)
        for i in (16, 18, 24, 25):                         # 2-deep: eaves, top of two; triangle rows 1-2
            self.assertIn(f"walls_conservatory_uk_02_{i:03d}", v)

    def test_west_roof_and_triangles(self):
        n = self.names("W", "victorian")
        for i in (20, 21, 23, 27, 28, 29):
            self.assertIn(f"walls_conservatory_uk_02_{i:03d}", n)
        walls = [t for t in n if t.startswith("walls_conservatory_uk_01_")]
        self.assertTrue(walls and all(32 <= int(t[-3:]) < 48 for t in walls))   # walls: the first sheet

    def test_south_and_east_keep_the_first_sheet(self):
        for fall in "SE":
            self.assertFalse(any(t.startswith("walls_conservatory_uk_02") for t in self.names(fall, "upvc")))


class ConsArt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import roof_porch as R
        finally:
            sys.path.pop(0)
        cls.R = R

    def test_in_the_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn("walls_conservatory_uk_02", order)
        self.assertIn("walls_conservatory_uk_01", order)

    def test_the_far_slopes_are_shaded(self):
        R = self.R
        s = R.light_of((0, 0.22, 1))                       # what the S-falling slope gets
        self.assertAlmostEqual(R.light_away((0, 0.22, 1)), s)
        self.assertAlmostEqual(R.light_away((0.22, 0, 1)), R.light_of((0.22, 0, 1)))
        self.assertLess(R.light_away((0, -0.22, 1)), R.light_away((0.22, 0, 1)))   # N darker than E
        self.assertAlmostEqual(R.light_away((0, -0.22, 1)), R.light_away((-0.22, 0, 1)))

    def test_pieces_mirror_the_south_and_east_ones(self):
        R = self.R
        for name in R.CONS_NAMES:
            for k in (1, 2, 3):
                for a, b in (("S", "N"), ("E", "W")):
                    sa, sb = R.cons_cheek(name, a, k)[0], R.cons_cheek(name, b, k)[0]
                    # the same glazing, the triangle the other way round along its wall
                    self.assertAlmostEqual((sa[..., 3] > 0).sum(), (sb[..., 3] > 0).sum(), delta=40)
                    self.assertFalse(((sa[..., 3] > 0) == (sb[..., 3] > 0)).all())
        t = R.cons2_tiles()
        self.assertEqual(len(t), R.CONS2_BLOCK * len(R.CONS_NAMES))
        for k in range(len(R.CONS_NAMES)):
            block = t[k * R.CONS2_BLOCK:(k + 1) * R.CONS2_BLOCK]
            self.assertTrue(all(p is not None and p[0][..., 3].any() for p in block[:14]))
            self.assertEqual(block[14:], [None, None])


if __name__ == "__main__":
    unittest.main()
