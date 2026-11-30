"""KnoxMap UK (ROOMS-2.1 to 2.3): the small-cottage programmes and the programmes a house tries after its own."""
import unittest

from knoxbuild import rooms_uk as R


def house(w, h, storeys):
    return R.House(w, h, [[[True] * w for _ in range(h)] for _ in range(storeys)], "S", R._party(w, h, "EW"))


class Fallbacks(unittest.TestCase):
    def test_own_first(self):
        self.assertEqual(R.fallbacks(house(5, 8, 2), "council")[0], "council")
        self.assertIn("cottage", R.fallbacks(house(5, 8, 2), "council"))

    def test_none_for_a_business_or_flats(self):
        for p in ("shop_house", "shop_only@pub", "flats_block"):
            self.assertEqual(R.fallbacks(house(8, 8, 2), p), [p])

    def test_every_one_is_a_programme(self):
        for names in R.RULES["fallbacks"].values():
            for n in names:
                self.assertTrue(R.programme_tables(n)[0])


class Cottage(unittest.TestCase):
    def test_small_terrace_has_kitchen_and_bathroom(self):
        try:
            import ortools  # noqa: F401
        except ImportError:
            self.skipTest("OR-Tools not installed")
        lay = R.solve(house(5, 6, 2), "cottage", seconds=10)
        self.assertIsNotNone(lay)
        kinds = {r["kind"] for st in lay.storeys for r in st["rooms"]}
        self.assertLessEqual({"living", "kitchen", "bathroom", "bed_double"}, kinds)
        self.assertEqual(R.check(lay), [])


if __name__ == "__main__":
    unittest.main()
