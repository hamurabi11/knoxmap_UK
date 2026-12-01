"""KnoxMap UK round 2 follow-up 2, package `layout3` (2026-11-17): the showcase's semi-detached pairs
(standard_houses `semi`) and a semi's bay at the window farthest from its door. Run from Knoxmap:

    python -m unittest tests.test_layout3_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
AC = os.environ.get("KNOX_ASSET_CREATOR") or ukdirs.ASSETS or ""
sys.path.insert(0, PKG)
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild.layout import Plan  # noqa: E402


def storey(w, h, rooms, doors=(), party=()):
    p = Plan(width=w, height=h, grid=[list(r) for r in rooms], doors=list(doors), windows=[], furniture=[])
    p.party = set(party)
    return p


def front_ts(st, y):
    return sorted(x for x, yy, d in st.windows if d == "N" and yy == y)


def semi_house(name, party_x, bay, w=8, h=7):
    """One house of a semi (its party wall at x = party_x), laid out and composed with a bay:
    (door, ground windows) counted from the party wall."""
    style = {"street_side": "S", "name": name, "row_units": 2}
    party = {(party_x, y, "W") for y in range(h)}
    rooms = [[1] * w for _ in range(h)]
    g0 = storey(w, h, rooms, doors=[(3, h, "N")], party=party)
    g1 = storey(w, h, rooms, party=party)
    T._centre_front_door(types.SimpleNamespace(storeys=[g0, g1], stairs=[]), style)
    T._compose_front([g0, g1], style, lambda lvl: set(), {}, R.bay_tiles(bay))
    far = (lambda t: w - 1 - t) if party_x == w else (lambda t: t)
    return far(g0.doors[0][0]), sorted(far(t) for t in front_ts(g0, h))


class SemiBays(unittest.TestCase):
    def test_victorian_bays_at_the_outer_ends(self):
        west = semi_house("uk_victorian_terrace", 8, "vic")
        east = semi_house("uk_victorian_terrace", 0, "vic")
        self.assertEqual(west, east)                       # the pair mirror
        door, wins = west
        self.assertEqual(door, 1)                          # doors paired by the party wall
        self.assertEqual(wins, [3, 5, 6])                  # the bay's pair at the outer end
        self.assertNotIn(7, wins)                          # its corner plain wall

    def test_edwardian_too(self):
        west = semi_house("uk_edwardian", 8, "edw")
        self.assertEqual(west, semi_house("uk_edwardian", 0, "edw"))
        self.assertEqual(west[1][-2:], [5, 6])

    def test_doors_at_the_ends_bays_in_the_middle(self):
        """A semi with its doors at the outer ends (inter-war on): the bay towards the party wall."""
        west = semi_house("uk_council_pw", 8, "vic")
        self.assertEqual(west, semi_house("uk_council_pw", 0, "vic"))
        door, wins = west
        self.assertEqual(door, 6)
        self.assertEqual(wins[:2], [1, 2])

    def test_detached_unchanged(self):
        style = {"street_side": "S", "name": "uk_victorian_terrace"}
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(4, 6, "N")])
        g1 = storey(9, 6, rooms)
        T._compose_front([g0, g1], style, lambda lvl: set(), {}, R.bay_tiles("vic"))
        self.assertEqual(front_ts(g0, 6), [1, 2, 6, 7])


class Showcase(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_semi_exhibits(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        try:
            import standard_houses as SH
        finally:
            sys.path.pop(0)
        semis = [e for e in SH.plan() if e["kind"] == "semi"]
        self.assertEqual({e["style"] for e in semis}, SH.SEMIS)
        for e in semis:
            self.assertEqual([h["box"][2] for h in e["houses"]], [SH.SEMI_W, SH.SEMI_W])
            a, b = (h["box"] for h in e["houses"])
            self.assertEqual(a[0] + a[2], b[0])            # wall to wall
        self.assertIn("semi", SH.KIND_LABEL)


if __name__ == "__main__":
    unittest.main()
