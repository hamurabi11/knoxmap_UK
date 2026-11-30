import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np

from knoxbuild import build
from knoxbuild import layout
from knoxbuild.footprint import Footprint, place
from knoxbuild.profile import BuildingProfile



def _enter(case, cm):
    """TestCase.enterContext for Python 3.10 (it is 3.11+): enter, exit at cleanup."""
    value = cm.__enter__()
    case.addCleanup(cm.__exit__, None, None, None)
    return value

class EntrancePointMapping(unittest.TestCase):
    def test_entrance_nodes_are_not_consumed_as_points_of_use(self):
        grid = {(0, 0): [(10.5, 10.0, {"entrance": "main"}),
                         (10.5, 10.0, {"shop": "bakery"})]}
        outline = [(10, 10), (20, 10), (20, 20), (10, 20)]
        taken = set()
        self.assertEqual(build._points_inside(grid, outline, taken), [{"shop": "bakery"}])
        self.assertEqual(build._entrances_inside(grid, outline),
                         [(10.5, 10.0, {"entrance": "main"})])

    def test_split_footprint_receives_nearby_entrance_locally(self):
        units = [Footprint(10, 20, np.ones((4, 4), dtype=bool), 0, 4, 4),
                 Footprint(14, 20, np.ones((4, 4), dtype=bool), 0, 4, 4)]
        entrances = build._entrances_by_unit(
            [(17.5, 21.5, {"entrance": "main"})], units)
        self.assertEqual(entrances[0], [])
        self.assertEqual(entrances[1], [(3.5, 1.5, {"entrance": "main"})])

    def test_worker_forwards_entrances_after_party_walls(self):
        entrances = [(2.0, 0.0, {"entrance": "main"})]
        profile = BuildingProfile.infer({}, "house", 0.15, 90, 1, 4)
        party = {(0, 0, "N"): 1}
        plan = SimpleNamespace(storeys=[], rooms=[], furniture=[], escalators=[])
        with TemporaryDirectory() as directory:
            path = f"{directory}/building.tbx"
            job = (4, 4, 1, False, 1, "hospital", None, None, None, "hospital",
                     path, None, False, [], False, entrances, profile, [],
                     False, None, party)
            with mock.patch.object(build, "build_building", return_value=plan) as make, \
                    mock.patch.object(build, "render_tbx", return_value="tbx"):
                result = build._make_one(job)
            self.assertIsNone(result[3])
            make.assert_called_once()
            self.assertEqual(make.call_args.kwargs["entrances"], entrances)
            self.assertIs(make.call_args.kwargs["profile"], profile)
            self.assertEqual(make.call_args.kwargs["party"], party)

    def test_overlapping_footprints_become_adjoining_party_walls(self):
        occupied = np.zeros((40, 40), dtype=bool)
        lots = np.zeros_like(occupied)
        first, reason = place([(10, 10), (20, 10), (20, 20), (10, 20)],
                              occupied, lots=lots)
        self.assertEqual(reason, "ok")
        second, reason = place([(18, 10), (28, 10), (28, 20), (18, 20)],
                               occupied, lots=lots)
        self.assertEqual(reason, "ok")
        self.assertTrue(first.x0 + first.width <= second.x0
                        or second.x0 + second.width <= first.x0
                        or first.y0 + first.height <= second.y0
                        or second.y0 + second.height <= first.y0)

        owner = np.full(occupied.shape, -1, dtype=np.int32)
        owner[first.y0:first.y0 + first.height,
              first.x0:first.x0 + first.width][first.mask] = 0
        owner[second.y0:second.y0 + second.height,
              second.x0:second.x0 + second.width][second.mask] = 1
        party = build._party_walls(owner, 1, second.x0, second.y0,
                                   second.mask, [1, 1])

        self.assertTrue(party)
        plan = layout.build_building(second.width, second.height, kind="shed",
                                     party=party, seed=4).storeys[0]
        self.assertTrue(plan.doors)
        self.assertTrue(set(party).isdisjoint(plan.doors))


class TheSideAFrontDoorFaces(unittest.TestCase):
    """A building with no street near it put its door on the south wall, which
    for a hut on a pier is the lake. The way in is the side that is not
    water."""

    def ground(self, paint):
        import os

        from PIL import Image

        from generator import pz_colors as C

        directory = _enter(self, TemporaryDirectory())
        tiles = np.zeros((40, 40, 3), dtype=np.uint8)
        tiles[:, :] = C.MEDIUM_GRASS
        paint(tiles, C)
        Image.fromarray(tiles).save(os.path.join(directory, "m.bmp"), format="BMP")
        return build._street_finder(directory, "m")

    def test_a_hut_at_the_water_has_its_door_on_the_landward_side(self):
        side = self.ground(lambda tiles, C: tiles.__setitem__(
            (slice(20, None), slice(None)), C.WATER))
        self.assertEqual(side(10, 16, 6, 4), "N")

    def test_a_hut_out_on_a_pier_faces_the_shore(self):
        def paint(tiles, C):
            tiles[:, :] = C.WATER
            tiles[:, :8] = C.MEDIUM_GRASS
        self.assertEqual(self.ground(paint)(12, 18, 4, 4), "W")

    def test_inland_with_no_street_is_still_no_answer(self):
        side = self.ground(lambda tiles, C: None)
        self.assertIsNone(side(10, 2, 6, 4))

    def test_a_street_is_still_what_decides_where_there_is_one(self):
        def paint(tiles, C):
            tiles[20:, :] = C.WATER
            tiles[10:12, :] = C.MEDIUM_ASPHALT      # the road along the shore
        self.assertEqual(self.ground(paint)(10, 16, 6, 4), "N")

    def test_a_skipped_side_is_not_looked_from(self):
        # KnoxMap UK: a terrace house's party wall (LOG 2026-11-13): the paving past the house
        # next door is not its street.
        def paint(tiles, C):
            tiles[:, 0:2] = C.MEDIUM_ASPHALT        # a road to the west, far
            tiles[30:32, :] = C.PALE_CONCRETE       # a yard path to the south, nearer
        side = self.ground(paint)
        self.assertEqual(side(8, 20, 6, 6), "S")
        self.assertEqual(side(8, 20, 6, 6, skip={"S"}), "W")


class NoFrontOnAPartyWall(unittest.TestCase):
    """KnoxMap UK (LOG 2026-11-13): the sides of a building that stand against another's tiles.
    A row's front handed to every unit, or paving seen past the next house, put the door on a
    party wall; the layout then took the back (Alton's courtyard flats, walled in)."""

    def test_a_terrace_along_y_has_party_walls_north_and_south(self):
        owner = np.full((40, 40), -1, dtype=np.int32)
        for i in range(4):
            owner[6 * i:6 * i + 6, 5:13] = i
        mask = np.ones((6, 8), dtype=bool)
        sides = [build._party_sides(owner, i, 5, 6 * i, mask) for i in range(4)]
        self.assertEqual(sides, [{"S"}, {"N", "S"}, {"N", "S"}, {"N"}])

    def test_a_small_neighbour_is_not_a_party_wall(self):
        owner = np.full((40, 40), -1, dtype=np.int32)
        owner[10:20, 10:20] = 0
        owner[12:14, 20:22] = 1                      # a shed against two squares of the east wall
        mask = np.ones((10, 10), dtype=bool)
        self.assertEqual(build._party_sides(owner, 0, 10, 10, mask), set())


class TheDoorIsOnTheStreet(unittest.TestCase):
    """Which room the door is in matters less than which way it faces.

    The best room to arrive in was chosen first and the street only decided
    which of that room's walls got the door. A house's hall rarely reaches
    the street side, so the door went round the back: counted over generated
    houses, 5 in 100 had a door on the street. Reported in #bug-reports by
    Zombaxx - "entrance door placement not always facing the closest street".
    """

    def doors_facing(self, kind, street, seeds=range(12)):
        """How many of these buildings have an outside door on the street."""
        from knoxbuild.layout import _outside_runs, build_building

        facing = built = 0
        for seed in seeds:
            plan = build_building(20, 16, levels=2, seed=seed, street=street,
                                  kind=None if kind == "house" else kind,
                                  commercial=kind not in ("house", "apartment"))
            ground = plan.storeys[0]
            doors = set(ground.doors)
            sides = {side for idx in range(1, len(ground.rooms) + 1)
                     for side, wall in _outside_runs(ground, idx)
                     for edge in wall if edge in doors
                     for side in (side,)}
            if not sides:
                continue
            built += 1
            facing += street in sides
        return facing, built

    def test_every_kind_opens_onto_the_street_it_stands_on(self):
        for kind in ("house", "apartment", "shop", "civic", "school"):
            for street in ("N", "S", "W", "E"):
                with self.subTest(kind=kind, street=street):
                    facing, built = self.doors_facing(kind, street)
                    self.assertTrue(built, "nothing was built")
                    self.assertEqual(facing, built,
                                     f"{kind}: {facing} of {built} face {street}")

    def test_with_no_street_it_still_puts_a_door_somewhere(self):
        from knoxbuild.layout import build_building

        for seed in range(6):
            plan = build_building(20, 16, levels=2, seed=seed, kind=None)
            self.assertTrue(plan.storeys[0].doors)


if __name__ == "__main__":
    unittest.main()