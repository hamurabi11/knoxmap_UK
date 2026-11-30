"""KnoxMap UK: on a UK map only big buildings get a basement (build._uk_basement_kind)."""
import unittest

from knoxbuild import basements
from knoxbuild.build import _uk_basement_kind

UK = {"uk_map": True}


class UkBasements(unittest.TestCase):
    def test_no_cellar_under_an_english_home(self):
        for kind in ("house", "apartment"):
            self.assertIsNone(basements.tier(_uk_basement_kind(UK, kind), 100.0, 0.0))

    def test_none_under_a_landmark_or_a_superstore(self):
        for extra in ({"landmark": {"entry": 1}}, {"superstore": True}):
            self.assertIsNone(basements.tier(_uk_basement_kind({**UK, **extra}, "school"), 900.0, 0.0))

    def test_big_buildings_keep_theirs(self):
        self.assertEqual(basements.tier(_uk_basement_kind(UK, "school"), 900.0, 0.0), "large")

    def test_other_maps_as_upstream(self):
        self.assertEqual(_uk_basement_kind({}, "house"), "house")
        self.assertEqual(_uk_basement_kind(None, "apartment"), "apartment")


if __name__ == "__main__":
    unittest.main()
