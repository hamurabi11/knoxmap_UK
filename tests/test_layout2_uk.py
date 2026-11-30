"""KnoxMap UK round 2 follow-up, package `layout2` (2026-11-17, the user's answers to BACKLOG
SR10): a semi's pair mirror their doors and windows about the party wall (by it for Victorian and
Edwardian, at the outer ends later); a middle door on every even front; a row of two found from
the map (build._row_sizes). Run from Knoxmap:

    python -m unittest tests.test_layout2_uk
"""
import os
import sys
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild.build import _row_sizes  # noqa: E402
from knoxbuild.layout import Plan  # noqa: E402


def storey(w, h, rooms, doors=(), windows=(), party=()):
    p = Plan(width=w, height=h, grid=[list(r) for r in rooms], doors=list(doors), windows=list(windows),
             furniture=[])
    p.party = set(party)
    return p


def front_ts(st, y):
    return sorted(x for x, yy, d in st.windows if d == "N" and yy == y)


def pair(name, w=7, h=7, row_units=2, door=3):
    """A semi's two houses (west: its party wall east; east: its party wall west), each laid out
    and composed: [(door, ground windows, upper windows)] west first, each counted from the
    party wall (0 the square against it)."""
    out = []
    for party_x in (w, 0):                  # the west house's party wall on its east side
        style = {"street_side": "S", "name": name, "row_units": row_units}
        party = {(party_x, y, "W") for y in range(h)}
        rooms = [[1] * w for _ in range(h)]
        g0 = storey(w, h, rooms, doors=[(door, h, "N")], party=party)
        g1 = storey(w, h, rooms, party=party)
        T._centre_front_door(types.SimpleNamespace(storeys=[g0, g1], stairs=[]), style)
        T._compose_front([g0, g1], style, lambda lvl: set(), {})
        far = (lambda t: w - 1 - t) if party_x == w else (lambda t: t)
        out.append((far(g0.doors[0][0]), sorted(far(t) for t in front_ts(g0, h)),
                    sorted(far(t) for t in front_ts(g1, h))))
    return out


class Semis(unittest.TestCase):
    def test_victorian_doors_by_the_party_wall(self):
        west, east = pair("uk_victorian_terrace")
        self.assertEqual(west, east)                      # mirror images
        self.assertEqual(west[0], 1)                      # one square from the party wall
        self.assertNotIn(6, west[1] + west[2])            # its outer corner plain wall

    def test_interwar_doors_at_the_outer_ends(self):
        west, east = pair("uk_interwar_30s")
        self.assertEqual(west, east)
        self.assertEqual(west[0], 5)                      # one square from its outer corner
        self.assertNotIn(0, west[1] + west[2])            # nothing against the party wall

    def test_listed_kit_style_pairs_by_the_party_wall(self):
        self.assertTrue(T._semi({"row_units": 2, "name": "uk_brick_flemish__tile__sash_georgian"}))
        self.assertFalse(T._semi({"row_units": 2, "name": "uk_council_pw"}))
        self.assertIsNone(T._semi({"name": "uk_council_pw"}))

    def test_even_semi_mirrors_too(self):
        west, east = pair("uk_edwardian", w=6)
        self.assertEqual(west, east)
        west, east = pair("uk_estate_80s_timber", w=6)
        self.assertEqual(west, east)

    def test_a_terrace_unit_keeps_the_row_rhythm(self):
        west, east = pair("uk_victorian_terrace", w=5, row_units=3)
        # every unit's door one square in from its west end: not mirrored
        self.assertEqual((west[0], east[0]), (3, 1))


class EveryEvenFront(unittest.TestCase):
    def test_door_on_a_middle_square_windows_mirrored(self):
        for name in ("uk_victorian_terrace", "uk_estate_80s_timber", "uk_interwar_30s"):
            rooms = [[1] * 10 for _ in range(11)]
            g0 = storey(10, 11, rooms, doors=[(3, 11, "N")])
            g1 = storey(10, 11, rooms)
            style = {"street_side": "S", "name": name}
            T._centre_front_door(types.SimpleNamespace(storeys=[g0, g1], stairs=[]), style)
            T._compose_front([g0, g1], style, lambda lvl: set(), {})
            dt = g0.doors[0][0]
            g = front_ts(g0, 11)
            self.assertIn(dt, (4, 5), name)
            self.assertTrue(g and all(2 * dt - t in g for t in g), (name, g))

    def test_blocked_middle_falls_back_to_fills_places(self):
        rooms = [[1] * 6 + [2] * 4 for _ in range(11)]     # the door's room x 6-9: not the middle
        g0 = storey(10, 11, rooms, doors=[(8, 11, "N")])
        T._centre_front_door(types.SimpleNamespace(storeys=[g0], stairs=[]), {"street_side": "S", "name": "uk_x"})
        self.assertEqual(g0.doors[0][0], 6)                 # the nearest of _fill's places it may take


class PorchLightOffBays(unittest.TestCase):
    def test_bay_squares_read_from_the_tbx(self):
        import tempfile
        from knoxbuild.yards_uk import _uk_bay_squares
        text = chr(10).join([
            "<building>", " <user_tiles>", '  <tile tile="doorways_uk_02_001"/>', '  <tile tile="bays_uk_01_018"/>',
            '  <tile tile="bays_uk_01_019"/>', " </user_tiles>", " <floor>", '  <tiles layer="WallFurniture">',
            "0,0,0,", "0,0,1,", "</tiles>", '  <tiles layer="Curtains2">', "0,0,0,", "2,3,0,", "</tiles>",
            " </floor>", " <floor>", " </floor>", "</building>", ""])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.tbx")
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            self.assertEqual(_uk_bay_squares(p), {(0, 1), (1, 1)})


class RowSizes(unittest.TestCase):
    def test_pairs_and_rows(self):
        owner = np.full((6, 20), -1, np.int32)
        owner[1:4, 0:3], owner[1:4, 3:6] = 0, 1           # a semi
        owner[1:4, 8:10], owner[1:4, 10:12], owner[1:4, 12:14] = 2, 3, 4    # a row of three
        owner[1:4, 16:18] = 5                              # detached
        owner[1:4, 18:20] = 6                              # 5's garage (not a home)
        got = _row_sizes(owner, [0, 1, 2, 3, 4, 5])
        self.assertEqual(got, {0: 2, 1: 2, 2: 3, 3: 3, 4: 3})


if __name__ == "__main__":
    unittest.main()
