"""KnoxMap UK round 2, package `layout` (2026-11-17): BACKLOG SR7 (a terrace's end unit's window
at the gable; the Georgian dormer house's door off the middle; the 1980s dormer house), SR9
(conservatories on any back). Run from Knoxmap:

    python -m unittest tests.test_layout_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
sys.path[:0] = [PKG, os.path.join(MAPPING, "Building_types", "src"),
                os.path.join(MAPPING, "Building_types", "src", "regional")]
from knoxbuild import gardens_uk as G  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild.layout import Plan  # noqa: E402


def storey(w, h, rooms, doors=(), windows=(), party=()):
    p = Plan(width=w, height=h, grid=[list(r) for r in rooms], doors=list(doors), windows=list(windows),
             furniture=[])
    p.party = set(party)
    return p


def building(storeys, stairs=()):
    return types.SimpleNamespace(storeys=storeys, stairs=list(stairs))


def front_ts(st, y):
    return sorted(x for x, yy, d in st.windows if d == "N" and yy == y)


S = {"street_side": "S", "name": "uk_x"}
WEST = {(0, y, "W") for y in range(7)}
EAST = {(5, y, "W") for y in range(7)}


class RowDoor(unittest.TestCase):
    """SR7: every unit of a row has its door one square in from its west end (two on an even
    unit), its windows every second square from it, both its ends plain wall."""

    def test_rhythm_square(self):
        self.assertEqual(T._row_door_at(0, 4), 1)          # 5 wide: .D.w.
        self.assertEqual(T._row_door_at(0, 5), 2)          # 6 wide: ..D.w.
        self.assertEqual(T._row_door_at(0, 6), 1)          # 7 wide: .D.w.w.
        self.assertIsNone(T._row_door_at(0, 3))            # 4 wide: no room for both ends

    def test_every_unit_of_a_row_alike(self):
        for party in (EAST, WEST | EAST, WEST):            # west end, middle, east end
            for door in (0, 2, 4):
                rooms = [[1] * 5 for _ in range(7)]
                g0 = storey(5, 7, rooms, doors=[(door, 7, "N")], party=party)
                g1 = storey(5, 7, rooms, party=party)
                T._centre_front_door(building([g0, g1]), S)
                self.assertEqual(g0.doors, [(1, 7, "N")])
                T._compose_front([g0, g1], S, lambda lvl: set(), {})
                self.assertEqual((front_ts(g0, 7), front_ts(g1, 7)), ([3], [1, 3]), (party, door))

    def test_no_window_at_the_gable(self):
        """The east end unit (a party wall west, the gable east): its last square plain wall."""
        rooms = [[1] * 5 for _ in range(7)]
        g0 = storey(5, 7, rooms, doors=[(2, 7, "N")], party=WEST)
        g1 = storey(5, 7, rooms, party=WEST)
        T._centre_front_door(building([g0, g1]), S)
        T._compose_front([g0, g1], S, lambda lvl: set(), {})
        for st in (g0, g1):
            self.assertNotIn(4, front_ts(st, 7))

    def test_door_stays_in_its_room(self):
        """The door only slides along its own room's wall: else it stays, and the row unit keeps
        the old rule (its last square may take a window)."""
        rooms = [[1, 1, 2, 2, 2] for _ in range(7)]      # the hall x 2-4, the front room x 0-1
        g0 = storey(5, 7, rooms, doors=[(3, 7, "N")], party=WEST)
        T._centre_front_door(building([g0]), S)
        self.assertEqual(g0.doors, [(3, 7, "N")])

    def test_a_narrow_unit_keeps_its_door(self):
        rooms = [[1] * 4 for _ in range(7)]
        g0 = storey(4, 7, rooms, doors=[(3, 7, "N")], party={(0, y, "W") for y in range(7)})
        T._centre_front_door(building([g0]), S)
        self.assertEqual(g0.doors, [(3, 7, "N")])


class EvenFrontDoor(unittest.TestCase):
    """SR7: a Georgian or wide-window front an even number of squares long: its door onto a middle
    square, the windows mirrored about it; any other style's keeps _fill's places."""

    def run_front(self, style, door=3, w=10):
        rooms = [[1] * w for _ in range(11)]
        g0 = storey(w, 11, rooms, doors=[(door, 11, "N")])
        g1 = storey(w, 11, rooms)
        T._centre_front_door(building([g0, g1]), style)
        T._compose_front([g0, g1], style, lambda lvl: set(), {})
        return g0.doors[0][0], front_ts(g0, 11), front_ts(g1, 11)

    def test_georgian_door_in_the_middle(self):
        dt, g, up = self.run_front({"street_side": "S", "name": "uk_georgian_town"})
        self.assertIn(dt, (4, 5))
        self.assertTrue(g and all(2 * dt - t in g for t in g), g)
        self.assertEqual(up, sorted(g + [dt]))

    def test_wide_windows_door_in_the_middle(self):
        dt, g, _up = self.run_front({"street_side": "S", "name": "uk_estate_80s", "wide_windows": "x"})
        self.assertIn(dt, (4, 5))
        self.assertTrue(g and all(2 * dt - t in g for t in g), g)

    def test_other_styles_door_in_the_middle_too(self):
        # (SR10, package layout2) every even front: its door on a middle square, mirrored windows
        dt, g, _up = self.run_front({"street_side": "S", "name": "uk_victorian_terrace"})
        self.assertIn(dt, (4, 5))
        self.assertTrue(g and all(2 * dt - t in g for t in g), g)


class ConservatoryAnyBack(unittest.TestCase):
    """SR9: a conservatory on a north or west back too, where the sheet has that fall's roof."""
    ART = {}                                   # (consart) the N and W art is in CONS_ROOF now

    def place(self, back, art):
        import numpy as np
        H = W = 40
        x0, y0, w, h = 15, 15, 7, 7
        plot = np.zeros((H, W), np.int32)
        plot[5:35, 5:35] = 1
        street = np.zeros((H, W), bool)
        front = {"N": "S", "W": "E", "S": "N", "E": "W"}[back]
        if front == "S":
            street[35, 5:35] = True
        elif front == "E":
            street[5:35, 35] = True
        elif front == "N":
            street[4, 5:35] = True
        else:
            street[5:35, 4] = True
        occupied = np.zeros((H, W), bool)
        occupied[y0:y0 + h, x0:x0 + w] = True
        doors = {"N": [(3, 7, 3, 6), (3, -1, 3, 0)], "W": [(7, 3, 6, 3), (-1, 3, 0, 3)],
                 "S": [(3, -1, 3, 0), (3, 7, 3, 6)], "E": [(-1, 3, 0, 3), (7, 3, 6, 3)]}[back]
        with tempfile.TemporaryDirectory() as d:
            np.savez(os.path.join(d, "M_plots.npz"), plot=plot, street=street)
            rows = [{"file": "h.tbx", "tile_x": x0, "tile_y": y0, "width": w, "height": h,
                     "conservatory": "upvc", "kind": "house"}]
            roof = {**G.CONS_ROOF, **(self.ART if art else {})}
            cheek = dict(G.CONS_CHEEK)
            if not art:                         # as before the N and W art
                roof = {k: v for k, v in roof.items() if k[0] in "SE"}
                cheek = {k: v for k, v in cheek.items() if k in "SE"}
            with mock.patch("knoxbuild.yards_uk._outside_doors", return_value=doors), \
                    mock.patch.object(G, "CONS_ROOF", roof), mock.patch.object(G, "CONS_CHEEK", cheek):
                got = G.conservatories(d, "M", d, occupied, rows)
                texts = []
                for p in got:
                    with open(os.path.join(d, os.path.basename(p.tbx_path)), encoding="utf-8") as f:
                        texts.append(f.read())
        return [(p.tile_x, p.tile_y, p.width, p.height) for p in got], texts

    def test_south_and_east_as_before(self):
        self.assertEqual(self.place("S", False)[0], [(17, 22, 3, 3)])
        self.assertEqual(self.place("E", False)[0], [(22, 17, 3, 3)])

    def test_north_and_west_wait_for_their_art(self):
        self.assertTrue(("N", 3) in G.CONS_ROOF and ("W", 3) in G.CONS_ROOF)   # (consart) drawn now
        self.assertEqual(self.place("N", False)[0], [])
        self.assertEqual(self.place("W", False)[0], [])

    def test_north_and_west_with_art(self):
        got, texts = self.place("N", True)
        self.assertEqual(got, [(17, 12, 3, 3)])            # against the house's north wall
        self.assertIn('x="1" y="0" dir="N"', texts[0])     # its door in its far (north) side
        self.assertIn('x="0" y="3" dir="W" Tile="0"', texts[0])    # no wall of its own on the house's
        got, texts = self.place("W", True)
        self.assertEqual(got, [(12, 17, 3, 3)])
        self.assertIn('x="0" y="1" dir="W"', texts[0])
        self.assertIn('x="3" y="0" dir="N" Tile="0"', texts[0])

    def test_south_tbx_unchanged(self):
        t = G.conservatory_tbx(3, 3, "S", "upvc")
        self.assertIn('x="1" y="3" dir="N"', t)            # door in its south side
        self.assertIn('x="0" y="0" dir="W" Tile="0"', t)   # open on the house's (north) side


class Showcase(unittest.TestCase):
    def test_1980s_dormer_houses(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        try:
            import standard_houses as SH
        finally:
            sys.path.pop(0)
        for s in ("uk_estate_80s", "uk_estate_80s_timber"):
            self.assertEqual(SH.DORMERS.get(s), "hipped")


if __name__ == "__main__":
    unittest.main()
