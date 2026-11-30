"""KnoxMap UK, LOG 2026-10-27 #R1: the route cache (Building_types/src/roadgraph/snap.py
ROUTE_CACHE) gives a search's own answer and searches again only where something it
reads changed; blocks.py's trim and push (STREET_FIXES) take a building off the street;
a railway's diagonal leg gets crossing signals (streets/rails.py)."""
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import ukdirs  # noqa: E402 - KnoxMap UK: where Building_types is, in either layout
sys.path.insert(0, ukdirs.UK_SRC)
sys.path.insert(0, os.path.join(HERE, ".."))

from buildings import blocks as B  # noqa: E402
from roadgraph import modes, snap  # noqa: E402

H = W = 200


def route(s, g, pts, taken=None, me=0, width=4):
    return snap._route(pts, s, g, None, None, 2, snap.min_run(width), taken or {}, me, road_width=width)


class RouteCache(unittest.TestCase):
    def setUp(self):
        snap.ROUTE_CACHE = {}

    def tearDown(self):
        snap.ROUTE_CACHE = None
        modes.reset()

    def test_a_second_search_is_the_firsts_from_the_cache(self):
        s, g = (20, 50), (140, 110)
        snap.COST = np.zeros((H, W))
        first = route(s, g, [s, (80, 60), g])
        hits = snap.ROUTE_CACHE_STATS["hit"]
        again = route(s, g, [s, (80, 60), g])
        self.assertEqual(first, again)
        self.assertEqual(snap.ROUTE_CACHE_STATS["hit"], hits + 1)
        snap.ROUTE_CACHE = None
        self.assertEqual(route(s, g, [s, (80, 60), g]), first)        # and what it searches itself

    def test_a_change_inside_its_box_searches_again_and_one_outside_does_not(self):
        s, g = (20, 50), (140, 110)
        snap.COST = np.zeros((H, W))
        route(s, g, [s, g])
        misses = snap.ROUTE_CACHE_STATS["miss"]
        far = snap.COST.copy()
        far[195:, 195:] = 1.0                        # outside the search's box
        snap.COST = far
        route(s, g, [s, g])
        self.assertEqual(snap.ROUTE_CACHE_STATS["miss"], misses)
        near = far.copy()
        near[60:100, 60:100] = 1.0                   # on its way
        snap.COST = near
        route(s, g, [s, g])
        self.assertEqual(snap.ROUTE_CACHE_STATS["miss"], misses + 1)

    def test_another_roads_corners_are_part_of_the_key(self):
        s, g = (20, 50), (140, 110)
        snap.COST = np.zeros((H, W))
        free = route(s, g, [s, g])
        mid = free[len(free) // 2]
        held = route(s, g, [s, g], taken={tuple(mid): 7})
        self.assertNotIn(tuple(mid), [tuple(p) for p in held[1:-1]])

    def test_kept_on_disk(self):
        s, g = (20, 50), (140, 110)
        route(s, g, [s, g])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.pkl")
            snap.save_cache(p)
            n = len(snap.ROUTE_CACHE)
            snap.ROUTE_CACHE = None
            self.assertEqual(snap.load_cache(p), n)
            self.assertEqual(snap.load_cache(os.path.join(d, "none.pkl")), 0)


class StreetFixes(unittest.TestCase):
    def test_trim_lets_go_the_pavements_outer_tile_under_a_building(self):
        street = np.zeros((20, 20), bool)
        street[:, 5:10] = True                       # carriageway 5-7, pavement 8-9
        side = np.zeros_like(street)
        side[:, 8:10] = True
        built = np.zeros_like(street)
        built[4:8, 9:14] = True                      # a front a tile onto the pavement
        st, cut = B.trim_street(street, side, built)
        self.assertEqual(int(cut.sum()), 4)
        self.assertTrue(cut[4:8, 9].all())
        self.assertFalse((st & built).any())

    def test_push_moves_a_building_back_off_the_street_not_onto_a_neighbour(self):
        at = B.Placement(20, 20)
        at.owner[4:8, 8:13] = 1                      # two tiles on the pavement (8-9)
        at.block_owner[4:8, 8:13] = 1
        at.owner[10:14, 8:13] = 2                    # its neighbour, a tile on
        at.owner[10:14, 13:15] = 3                   # ...with one right behind it
        at.block_owner[10:14, 8:15] = 2
        street = np.zeros((20, 20), bool)
        street[:, 5:10] = True
        mine = [{"frame": [0, 0, 0, 0, 0], "ft": {"properties": {}}, "id": str(k)} for k in range(3)]
        moved = B.push_pass(at, mine, street)
        self.assertEqual(moved, 1)
        self.assertFalse((street & (at.owner == 1)).any())
        self.assertEqual(mine[0]["how"]["pushed"], [2, 0])
        self.assertEqual(mine[0]["frame"][1], 2)
        self.assertTrue((at.owner[10:14, 8:13] == 2).all())          # held by the one behind


class LanePass(unittest.TestCase):
    """A service lane under a building: ended, an archway or a gap (blocks.lane_pass)."""

    def setUp(self):
        self.at = B.Placement(40, 40)
        self.street = np.zeros((40, 40), bool)
        self.street[0:4, :] = True                       # a street along the top...
        self.street[36:40, :] = True                     # ...and one along the bottom
        self.lane = np.zeros((40, 40), bool)
        self.mine = [{"frame": [0, 0, 0, 0, 0], "ft": {"properties": {}}, "id": str(k)} for k in range(3)]

    def run_(self, ends=()):
        st = self.street | self.lane
        return B.lane_pass(self.at, self.mine, st, self.lane, ends)

    def test_a_lane_into_a_house_ends_at_its_face(self):
        self.lane[4:20, 10:13] = True                    # from the top street into the house
        self.at.owner[14:24, 6:18] = 1
        off, arches, t = self.run_(ends=[(11, 19)])     # the lane's dead end inside it
        self.assertEqual(t["ended"], 1)
        self.assertTrue(off[14:20, 10:13].all())
        self.assertFalse(off[4:14, 10:13].any())         # the lane up to its face stays
        self.assertEqual(arches, {})

    def test_a_lane_through_a_terrace_is_an_archway(self):
        self.lane[4:36, 10:13] = True                    # street to street, under the row
        self.at.owner[16:24, 2:22] = 1
        off, arches, t = self.run_()
        self.assertEqual(t["archway"], 1)
        self.assertIn(0, arches)
        self.assertTrue((self.at.owner[16:24, 10:13] == 1).all())     # the building kept over it

    def test_a_through_lane_clipping_an_edge_takes_a_gap(self):
        self.lane[4:36, 10:13] = True
        self.at.owner[16:24, 12:22] = 1                  # one column of it on the lane
        _off, arches, t = self.run_()
        self.assertEqual(t["gap"], 1)
        self.assertFalse((self.at.owner[16:24, 12] == 1).any())
        self.assertEqual(arches, {})


class Corners(unittest.TestCase):
    """A corner building over a junction's corner: chamfered or set back (prototype)."""

    def setUp(self):
        self.at = B.Placement(40, 40)
        self.street = np.zeros((40, 40), bool)
        self.street[:, 14:20] = True                     # two streets crossing at (17, 17)
        self.street[14:20, :] = True
        self.at.owner[19:30, 19:30] = 1                  # a corner shop a tile onto both
        self.mine = [{"frame": [0, 0, 0, 0, 0], "ft": {"properties": {}}, "id": "0"}]

    def test_chamfer_cuts_only_its_corner(self):
        t = B.corner_pass(self.at, self.mine, self.street, [((17, 17), 7.0)], "chamfer")
        self.assertEqual(t["buildings"], 1)
        self.assertFalse((self.street & (self.at.owner == 1))[14:24, 14:24].any())
        self.assertGreater(int((self.at.owner == 1).sum()), 0.85 * 121)

    def test_setback_moves_it_off_the_corner(self):
        t = B.corner_pass(self.at, self.mine, self.street, [((17, 17), 7.0)], "setback")
        self.assertEqual(t["buildings"], 1)
        self.assertEqual(self.mine[0]["how"]["setback"], [1, 1])
        self.assertFalse((self.street & (self.at.owner == 1)).any())


class Stagger(unittest.TestCase):
    def test_a_2to1_stretch_steps_only_at_its_walls_and_reaches_its_end(self):
        from roadgraph import stagger
        walls = {6, 12, 18, 24, 30}                  # a terrace of 6-tile houses
        pts = stagger.redraw((0, 0), (36, 18), lambda u: u in walls or u < 2 or u > 34)
        self.assertEqual(pts[-1], (36, 18))
        diag = [p[1] != q[1] for p, q in zip(pts, pts[1:])]
        starts = [k for k, dg in enumerate(diag) if dg and (k == 0 or not diag[k - 1])]
        self.assertTrue(all(abs(q[0] - p[0]) == 1 and abs(q[1] - p[1]) <= 1 for p, q in zip(pts, pts[1:])))
        self.assertTrue(set(walls) <= set(starts))             # every wall a step across...
        self.assertTrue(all(k in walls or k < 2 or k >= 33 for k in starts))  # ...none between (the end: must)
        for w in (6, 12, 18):                                    # each house's run straight
            self.assertFalse(any(diag[w + 3:w + 6]))

    def test_stretches_off_the_grid(self):
        from roadgraph import stagger
        path = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2), (5, 3), (6, 3), (7, 3)]
        self.assertEqual(stagger.stretches(path), [(2, 5)])


class RailSignals(unittest.TestCase):
    def test_a_road_running_along_y_takes_a_line_across_it(self):
        sys.path.insert(0, os.path.join(ukdirs.UK_SRC, "streets"))
        import rails
        road = np.zeros((40, 40), bool)
        road[:, 18:24] = True
        self.assertEqual(rails.road_family(road, (20, 20)), "EW")
        self.assertEqual(rails.road_family(road.T.copy(), (20, 20)), "NS")


if __name__ == "__main__":
    unittest.main()
