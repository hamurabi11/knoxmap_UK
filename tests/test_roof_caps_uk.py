"""KnoxMap UK roofs (2026-11-15): gable caps from the roofs' heights (regional_uk.settle_caps),
30-degree gables no wider than the game draws, gable gap pieces in the caps' own kit, a
neighbour's wall kept under a flat roof (buildtiles.compose_lots) and party walls only as high
as the neighbour is on that square (build._party_walls)."""
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from knoxbuild import build, buildtiles
from knoxbuild import regional_uk as R


def caps(**on):
    c = {"cappedW": False, "cappedN": False, "cappedE": False, "cappedS": False}
    c.update({f"capped{k}": v for k, v in on.items()})
    return c


def plan(w, h, pieces, levels=2, mask=None):
    m = mask or [[True] * w for _ in range(h)]
    return {"levels": levels, "level_masks": [m] * levels, "pieces": pieces}


class SettleCaps(unittest.TestCase):
    def test_a_lone_range_is_capped_at_both_ends(self):
        p = plan(8, 6, {2: [("PeakWE", "Three", caps(), (0, 0, 8, 6))]})
        R.settle_caps([(0, 0, p)])
        c = p["pieces"][2][0][2]
        self.assertTrue(c["cappedW"] and c["cappedE"])

    def test_a_terrace_range_goes_on_over_the_house_next_door(self):
        a = plan(6, 6, {2: [("PeakWE", "Three", caps(W=True, E=True), (0, 0, 6, 6))]})
        b = plan(6, 6, {2: [("PeakWE", "Three", caps(W=True, E=True), (0, 0, 6, 6))]})
        R.settle_caps([(0, 0, a), (6, 0, b)])
        self.assertFalse(a["pieces"][2][0][2]["cappedE"])     # the party line: no loose gable
        self.assertFalse(b["pieces"][2][0][2]["cappedW"])
        self.assertTrue(a["pieces"][2][0][2]["cappedW"])      # the terrace's own ends
        self.assertTrue(b["pieces"][2][0][2]["cappedE"])

    def test_a_wing_running_into_a_higher_range_is_left_open(self):
        # the main range along the top (ridge WE, 7 across), a 4-wide rear wing below it
        mask = [[True] * 8 for _ in range(7)] + [[False, False, True, True, True, True, False, False]
                                                 for _ in range(4)]
        p = plan(8, 11, {2: [("PeakWE", "Three", caps(), (0, 0, 8, 7)),
                             ("PeakNS", "Two", caps(N=True, S=True), (2, 7, 4, 4))]}, mask=mask)
        R.settle_caps([(0, 0, p)])
        wing = p["pieces"][2][1][2]
        self.assertFalse(wing["cappedN"])
        self.assertTrue(wing["cappedS"])

    def test_a_range_meeting_a_lower_cross_wing_is_capped(self):
        # a 30-degree range 9 across meets a 4-wide cross wing: its end stands above the wing's ridge
        mask = [[True] * 13 for _ in range(9)]
        p = plan(13, 9, {2: [("Peak30WE", "Zero", caps(W=True), (0, 0, 9, 9)),
                             ("PeakNS", "Two", caps(N=True, S=True), (9, 0, 4, 9))]}, mask=mask)
        R.settle_caps([(0, 0, p)])
        self.assertTrue(p["pieces"][2][0][2]["cappedE"])

    def test_a_range_half_past_the_edge_is_capped(self):
        # the old rule capped only when most of the squares beyond were open
        mask = [[x >= 3 or y >= 3 for x in range(15)] for y in range(7)]
        p = plan(15, 7, {2: [("PeakWE", "Three", caps(), (3, 0, 12, 7)),
                             ("PeakWE", "Two", caps(W=True), (0, 3, 3, 4))]}, mask=mask)
        R.settle_caps([(0, 0, p)])
        self.assertTrue(p["pieces"][2][0][2]["cappedW"])


class Peak30Width(unittest.TestCase):
    def test_a_13_wide_gable_is_drawn_11_wide_with_a_strip(self):
        pieces = {}
        R._gable(pieces, "NS", (0, 0, 13, 9), 2, lambda cells: True, True)
        kinds = {p[0]: p[3] for ps in pieces.values() for p in ps}
        self.assertEqual(kinds["Peak30NS"], (2, 0, 11, 9))
        self.assertEqual(kinds["FlatTop"], (0, 0, 2, 9))

    def test_the_generic_roof_too(self):
        from knoxbuild import tbx
        out = tbx._roof_pieces([(0, 0, 9, 13, caps(N=True, S=True))], True, True)
        peak = [p for p in out if p[0].startswith("Peak30")]
        self.assertTrue(peak)
        self.assertLessEqual(peak[0][3][2], tbx.PEAK30_MAX_ACROSS)


class GapPieces(unittest.TestCase):
    def test_gap_pieces_from_the_caps_kit(self):
        caps_tiles = {"CapRiseE1": "x_048", "CapGapE3": "w_000", "CapGapS3": "w_001"}
        spec = {"caps": "walls_house_uk_02_roughcast_white_048"}
        R._recap(caps_tiles, spec, {"West": "brick_000", "North": "brick_001"})
        self.assertEqual(caps_tiles["CapGapE3"], "walls_house_uk_02_roughcast_white_000")
        self.assertEqual(caps_tiles["CapGapS3"], "walls_house_uk_02_roughcast_white_001")

    def test_vanilla_caps_keep_the_wall(self):
        caps_tiles = {"CapRiseE1": "x_096", "CapGapE3": "w_000", "CapGapS3": "w_001"}
        R._recap(caps_tiles, {"caps": "walls_exterior_roofs_03_096"}, {"West": "brick_000", "North": "brick_001"})
        self.assertEqual(caps_tiles["CapGapE3"], "brick_000")


class NeighboursWall(unittest.TestCase):
    def test_a_flat_roof_next_door_keeps_the_wall(self):
        floor = SimpleNamespace(rooms=[[0]])
        house = SimpleNamespace(floors=[floor], name="house")
        back = SimpleNamespace(floors=[floor], name="back")
        layers = {"house": {(0, 0): [("walls_north", "brick_north")]},
                  "back": {(0, 0): [("floor", "flat_roof")]}}
        with mock.patch.object(buildtiles, "level_layers", lambda b, z: layers[b.name]):
            tiles = buildtiles.compose_lots([(house, 3, 3, 1), (back, 3, 3, 1)])[(3, 3, 1)]
        self.assertEqual(set(tiles), {"brick_north", "flat_roof"})

    def test_party_wall_as_high_as_the_neighbour_there(self):
        owner = np.full((6, 4), -1, dtype=np.int32)
        owner[0:3, :] = 0
        owner[3:6, :] = 1
        mask = np.ones((3, 4), dtype=bool)
        whole = build._party_walls(owner, 0, 0, 0, mask, [2, 2])
        here = build._party_walls(owner, 0, 0, 0, mask, [2, 2],
                                  lambda other, wx, wy: 1 if wx >= 2 else 2)
        self.assertEqual(whole[(3, 3, "N")], 2)
        self.assertEqual(here[(3, 3, "N")], 1)       # its one-storey back part
        self.assertEqual(here[(0, 3, "N")], 2)


class RunIntoCross(unittest.TestCase):
    """A range's camera-side end meeting a cross range's back half is run on to its ridge
    (regional_uk.run_into_cross): building 1791's pale triangle at the junction."""

    def edwardian_end(self):
        # building 1791: main range 9 x 7 (30 degrees), a 4 x 4 cross wing at its east end's
        # front, a lean-to behind the wing, a yard in the corner
        mask = [[x < 9 or (y >= 2 and x < 11) or y >= 4 for x in range(13)] for y in range(8)]
        return plan(13, 8, {2: [("Peak30WE", "Zero", caps(), (0, 1, 9, 7)),
                                ("PeakNS", "Two", caps(), (9, 4, 4, 4)),
                                ("SlopeE", "Two", caps(), (9, 2, 2, 2))]}, mask=mask)

    def test_the_main_range_runs_on_to_the_wings_ridge(self):
        p = self.edwardian_end()
        self.assertEqual(R.run_into_cross(p["pieces"]), 1)
        R.settle_caps([(0, 0, p)])
        main, wing = p["pieces"][2][0], p["pieces"][2][1]
        self.assertEqual(main[3], (0, 1, 11, 7))
        self.assertEqual(wing[3], (9, 4, 4, 4))
        # its new end is judged on its front half, against the wing's ridge: no wedge of
        # gable two tiles out over the yard behind (round 3, 2026-11-16)
        self.assertFalse(main[2]["cappedE"])
        self.assertTrue(wing[2]["cappedS"])

    def test_the_run_on_end_is_judged_on_its_front_half_next_door_too(self):
        # build.py settles again with the neighbours: the mark rides on the plan
        p = self.edwardian_end()
        R.run_into_cross(p["pieces"])
        R.settle_caps([(0, 0, p), (0, 8, plan(13, 3, {}))])
        self.assertFalse(p["pieces"][2][0][2]["cappedE"])

    def test_a_rear_wing_runs_on_over_the_main_ranges_back_half(self):
        # a 4-wide back wing north of the main range: its south end meets the main range's
        # north half, which draws nothing
        mask = [[2 <= x < 6 or y >= 4 for x in range(8)] for y in range(10)]
        p = plan(8, 10, {2: [("PeakNS", "Two", caps(), (2, 0, 4, 4)),
                             ("PeakWE", "Three", caps(), (0, 4, 8, 6))]}, mask=mask)
        R.run_into_cross(p["pieces"])
        self.assertEqual(p["pieces"][2][0][3], (2, 0, 4, 7))
        self.assertEqual(p["pieces"][2][1][3], (0, 4, 8, 6))

    def test_not_into_a_lower_cross_range(self):
        p = plan(13, 9, {2: [("Peak30WE", "Zero", caps(), (0, 0, 9, 9)),
                             ("PeakNS", "Two", caps(), (9, 0, 4, 9))]})
        self.assertEqual(R.run_into_cross(p["pieces"]), 0)
        self.assertEqual(p["pieces"][2][0][3], (0, 0, 9, 9))

    def test_not_from_the_back_end(self):
        # the cross range west of the range: its west end faces away from the camera
        p = plan(12, 7, {2: [("PeakNS", "Two", caps(), (0, 0, 4, 7)),
                             ("PeakWE", "Three", caps(), (4, 0, 8, 7))]})
        self.assertEqual(R.run_into_cross(p["pieces"]), 0)

    def test_roof_plan_runs_it_on(self):
        overlay = {"buildings": {"b": {"roof": [[0, 0, 9, 8, "WE", 2], [9, 4, 4, 4, "NS", 2],
                                                [9, 2, 2, 2, "NS", 2]]}}}
        mask = self.edwardian_end()["level_masks"][0]
        roof = R.roof_plan(overlay, "b", 0, 0, mask)
        boxes = {p[0]: p[3] for p in roof["pieces"][2]}
        self.assertEqual(boxes["Peak30WE"], (0, 1, 11, 7))


class CapsUnderSlopes(unittest.TestCase):
    """A gable cap never draws over a slope on its square (building 1856's tile-hung cap
    over 1857's roof): within a building and across the lots of two."""

    def test_a_later_lots_cap_goes_under_the_slope_there(self):
        floor = SimpleNamespace(rooms=[[0]])
        low = SimpleNamespace(floors=[floor], name="low")
        high = SimpleNamespace(floors=[floor], name="high")
        layers = {"low": {(0, 0): [("roof_cap", "low_cap"), ("roof", "low_slope")]},
                  "high": {(0, 0): [("roof_cap", "high_cap")]}}
        with mock.patch.object(buildtiles, "level_layers", lambda b, z: layers[b.name]):
            for lots in ([(low, 3, 3, 2), (high, 3, 3, 2)], [(high, 3, 3, 2), (low, 3, 3, 2)]):
                tiles = buildtiles.compose_lots(lots)[(3, 3, 2)]
                self.assertEqual(tiles[-1], "low_slope", lots)
                self.assertEqual(set(tiles), {"low_cap", "high_cap", "low_slope"})

    def test_a_neighbours_cap_stays_under_a_later_ceiling_and_slope(self):
        floor = SimpleNamespace(rooms=[[0]])
        low = SimpleNamespace(floors=[floor], name="low")
        high = SimpleNamespace(floors=[floor], name="high")
        layers = {"low": {(0, 0): [("floor", "ceiling"), ("roof", "low_slope")]},
                  "high": {(0, 0): [("roof_cap", "high_cap")]}}
        with mock.patch.object(buildtiles, "level_layers", lambda b, z: layers[b.name]):
            tiles = buildtiles.compose_lots([(high, 3, 3, 2), (low, 3, 3, 2)])[(3, 3, 2)]
        self.assertEqual(tiles, ["high_cap", "ceiling", "low_slope"])

    def test_within_one_building_caps_first(self):
        from knoxbuild.buildroofs import upper_layers
        table = {1: {"Slope30S1": "slope", "Slope30N1": "slopeN", "Peak30NS2": "peak"},
                 2: {"CapSlope30RiseE1": "cap_r", "CapSlope30FallE1": "cap_f", "CapPeak30E2": "cap_p"}}

        def roof(x, caps_e):
            return dict(type="roof", RoofType="Peak30WE", Depth="Zero", x=x, y=0, width=3, height=3,
                        SlopeTiles=1, CapTiles=2, cappedW="false", cappedN="false",
                        cappedE=str(caps_e).lower(), cappedS="false")

        # the first roof's slopes on x = 3; the second roof, west of it, capped at x = 3
        fl = SimpleNamespace(rooms=[[0] * 6 for _ in range(3)], objects=[roof(3, False), roof(0, True)])
        _out, pitched = upper_layers(lambda n: table.get(int(n), {}), {}, 6, 3, [], [fl], 0)
        self.assertEqual(pitched[(3, 2)], ["cap_r", "slope"])


if __name__ == "__main__":
    unittest.main()
