"""KnoxMap UK SR1 + SR3 (the user's style review, 2026-11-16): window and dormer spacing and
symmetry, windows on the side walls, bays only in front of a pair of windows (no half bays) and
clear of a porch that stands out. Run from Knoxmap (PYTHONPATH at the patched package's hook)."""
import types
import unittest

from knoxbuild import regional_uk as R
from knoxbuild import tbx as T
from knoxbuild.layout import Plan


def storey(w, h, rooms, doors=(), windows=(), party=(), furniture=()):
    p = Plan(width=w, height=h, grid=[list(r) for r in rooms], doors=list(doors), windows=list(windows),
             furniture=list(furniture))
    p.party = set(party)
    return p


def front_ts(st, y):
    return sorted(x for x, yy, d in st.windows if d == "N" and yy == y)


def side_ts(st, x):
    return sorted(y for xx, y, d in st.windows if d == "W" and xx == x)


def building(storeys, stairs=()):
    return types.SimpleNamespace(storeys=storeys, stairs=list(stairs))


S = {"street_side": "S", "name": "uk_x"}


class CentreDoor(unittest.TestCase):
    def test_a_corner_door_slides_to_the_middle(self):
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(8, 6, "N")], windows=[(4, 6, "N")])
        T._centre_front_door(building([g0]), S)
        self.assertEqual(g0.doors, [(4, 6, "N")])
        self.assertNotIn((4, 6, "N"), g0.windows)          # the window there gave way

    def test_only_along_its_own_room(self):
        rooms = [[1] * 3 + [2] * 6 for _ in range(6)]       # the door's room is x 3-8
        g0 = storey(9, 6, rooms, doors=[(8, 6, "N")])
        T._centre_front_door(building([g0]), S)
        self.assertEqual(g0.doors, [(4, 6, "N")])

    def test_clear_of_stairs_and_standing_furniture(self):
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(8, 6, "N")], furniture=[("sofa", 3, 5, "N")])
        T._centre_front_door(building([g0], stairs=[(4, 3, "N")]), S)   # stairs up x = 4, y 3-5
        self.assertEqual(g0.doors, [(5, 6, "N")])

    def test_a_row_unit_door_on_its_rhythm_square(self):
        # (SR7, package layout 2026-11-17) a row unit's door goes onto the row's rhythm square, one
        # in from its west end (it kept the room solver's: an end unit's window met the gable)
        rooms = [[1] * 5 for _ in range(6)]
        g0 = storey(5, 6, rooms, doors=[(4, 6, "N")], party={(0, y, "W") for y in range(6)})
        T._centre_front_door(building([g0]), S)
        self.assertEqual(g0.doors, [(1, 6, "N")])


class OneRhythm(unittest.TestCase):
    def test_single_windows_from_the_door_symmetric(self):
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(4, 6, "N")])
        g1 = storey(9, 6, rooms)
        T._compose_front([g0, g1], S, lambda lvl: set(), {})
        self.assertEqual(front_ts(g0, 6), [2, 6])
        self.assertEqual(front_ts(g1, 6), [2, 4, 6])

    def test_a_terrace_row_repeats_one_rhythm(self):
        """End units and the middle one alike: no two windows side by side across a party wall."""
        west = {(0, y, "W") for y in range(7)}
        east = {(5, y, "W") for y in range(7)}
        got = []
        for party in (east, west | east, west):
            rooms = [[1] * 5 for _ in range(7)]
            g0 = storey(5, 7, rooms, doors=[(2, 7, "N")], party=party)
            g1 = storey(5, 7, rooms, party=party)
            T._compose_front([g0, g1], S, lambda lvl: set(), {})
            got.append((front_ts(g0, 7), front_ts(g1, 7)))
        self.assertEqual(got, [([4], [2, 4])] * 3)


class Bays(unittest.TestCase):
    def test_a_one_storey_bay_gets_a_pair_the_floor_above_keeps_singles(self):
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(4, 6, "N")])
        g1 = storey(9, 6, rooms)
        T._compose_front([g0, g1], S, lambda lvl: set(), {}, R.bay_tiles("vic"))
        self.assertEqual(front_ts(g0, 6), [1, 2, 6, 7])        # outwards from the door, mirrored
        self.assertEqual(front_ts(g1, 6), [2, 4, 6])

    def test_a_two_storey_bay_pair_goes_up(self):
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(4, 6, "N")])
        g1 = storey(9, 6, rooms)
        T._compose_front([g0, g1], S, lambda lvl: set(), {}, R.bay_tiles("edw"))
        self.assertEqual(front_ts(g0, 6), [1, 2, 6, 7])
        self.assertEqual(front_ts(g1, 6), [1, 2, 4, 6, 7])

    def test_a_terrace_house_bay_beside_its_door(self):
        """A 5-wide unit, door in the middle: the bay's pair beside the door (a narrow canopy
        stands no way out from the wall); a two-storey bay keeps the window over the door."""
        party = {(0, y, "W") for y in range(7)} | {(5, y, "W") for y in range(7)}
        for kind, upper in (("vic", [2, 4]), ("edw", [2, 3, 4])):
            rooms = [[1] * 5 for _ in range(7)]
            g0 = storey(5, 7, rooms, doors=[(2, 7, "N")], party=party)
            g1 = storey(5, 7, rooms, party=party)
            T._compose_front([g0, g1], S, lambda lvl: set(), {}, R.bay_tiles(kind))
            self.assertEqual((front_ts(g0, 7), front_ts(g1, 7)), ([3, 4], upper), kind)

    def test_a_detached_front_one_bay_only_mirrored(self):
        """An off-middle door with no window to mirror the bay's: no bay at all (lopsided)."""
        rooms = [[1] * 10 for _ in range(6)]
        g0 = storey(10, 6, rooms, doors=[(6, 6, "N")], windows=[])
        g1 = storey(10, 6, rooms)
        T._compose_front([g0, g1], S, lambda lvl: set(), {}, R.bay_tiles("vic"))
        ground = front_ts(g0, 6)
        self.assertFalse(any(b - a == 1 for a, b in zip(ground, ground[1:])), ground)

    def test_wide_windows_keep_a_pier_from_a_canopy(self):
        rooms = [[1] * 9 for _ in range(6)]
        style = dict(S, wide_windows="upvc_wide_70s")
        g0 = storey(9, 6, rooms, doors=[(4, 6, "N")])
        T._compose_front([g0], style, lambda lvl: set(), {}, None, True)
        self.assertEqual(front_ts(g0, 6), [1, 2, 6, 7])
        self.assertTrue(T._bay_clear("doorways_uk_02_004"))   # the flat canopy

    def lay(self, windows, door, user=None, clear=False, above=()):
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[door], windows=windows)
        g1 = storey(9, 6, rooms, windows=list(above))
        bays = {}
        T._lay_bays([g0, g1], R.bay_tiles("edw"), "S", door, user or {}, bays, clear)
        return bays

    def test_only_in_front_of_a_pair(self):
        bays = self.lay([(2, 6, "N"), (6, 6, "N"), (7, 6, "N")], (4, 6, "N"))
        self.assertEqual(sorted(bays[0]), [(6, 6), (7, 6)])     # the single at 2 has none

    def test_at_most_two_mirrored(self):
        wins = [(0, 6, "N"), (1, 6, "N"), (2, 6, "N"), (3, 6, "N"), (6, 6, "N"), (7, 6, "N")]
        bays = self.lay(wins, (5, 6, "N"))
        self.assertEqual(sorted(bays[0]), [(6, 6), (7, 6)])     # (2, 3) is no mirror of (6, 7) about 5
        bays = self.lay([(1, 6, "N"), (2, 6, "N"), (6, 6, "N"), (7, 6, "N")], (4, 6, "N"))
        self.assertEqual(sorted(bays[0]), [(1, 6), (2, 6), (6, 6), (7, 6)])

    def test_clear_of_a_porch_that_stands_out(self):
        wins = [(2, 6, "N"), (3, 6, "N"), (6, 6, "N"), (7, 6, "N")]
        porch = {0: {(4, 6): "doorways_uk_02_003"}}
        self.assertTrue(T._bay_clear("doorways_uk_02_003"))
        self.assertFalse(T._bay_clear("doorways_uk_02_000"))
        bays = self.lay(wins, (4, 6, "N"), porch, clear=True)
        self.assertEqual(sorted(bays[0]), [(6, 6), (7, 6)])

    def test_two_storey_where_the_pair_goes_up(self):
        bays = self.lay([(6, 6, "N"), (7, 6, "N")], (4, 6, "N"), above=[(6, 6, "N"), (7, 6, "N")])
        self.assertEqual(sorted(bays[1]), [(6, 6), (7, 6)])
        bays = self.lay([(6, 6, "N"), (7, 6, "N")], (4, 6, "N"), above=[(6, 6, "N")])
        self.assertNotIn(1, bays)


class Dormers(unittest.TestCase):
    def spots(self, ts, length=10, dkind="hipped"):
        class St:
            def __init__(self, w):
                self.windows = w
        bx, by = 2, 10
        ev = {"level": 2, "strip": (bx, by, length, 3), "side": "S", "along_ns": False, "dkind": dkind,
              "spots": []}
        return T._dormer_spots_over([St([]), St([(bx + t, by + 3, "N") for t in ts]), St([])], ev)

    def test_two_squares_apart_from_the_outside_in(self):
        self.assertEqual(self.spots([1, 3, 5, 7, 9]), [(3, 1), (7, 1)])
        self.assertEqual(self.spots([2, 4, 6]), [(2, 1), (6, 1)])
        self.assertEqual(self.spots([2, 5, 8], length=11), [(2, 1), (5, 1), (8, 1)])


class SideWindows(unittest.TestCase):
    def test_a_blank_side_gets_one_on_every_floor(self):
        rooms = [[1] * 7 for _ in range(7)]
        g0, g1 = storey(7, 7, rooms), storey(7, 7, rooms)
        T._side_windows([g0, g1], S, lambda lvl: set(), {})
        self.assertEqual((side_ts(g0, 7), side_ts(g1, 7)), ([3], [3]))

    def test_over_the_windows_another_floor_has(self):
        rooms = [[1] * 7 for _ in range(7)]
        g0, g1 = storey(7, 7, rooms, windows=[(7, 2, "W"), (7, 5, "W")]), storey(7, 7, rooms)
        T._side_windows([g0, g1], S, lambda lvl: set(), {})
        self.assertEqual(side_ts(g1, 7), [2, 5])

    def test_none_on_a_party_wall(self):
        rooms = [[1] * 7 for _ in range(7)]
        party = {(7, y, "W") for y in range(7)}
        g0 = storey(7, 7, rooms, party=party)
        T._side_windows([g0], S, lambda lvl: set(), {})
        self.assertEqual(side_ts(g0, 7), [])


if __name__ == "__main__":
    unittest.main()
