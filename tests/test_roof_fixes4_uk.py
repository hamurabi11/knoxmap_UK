"""KnoxMap UK roofs, round 4 (2026-11-16): lean-to ends capped and drawn, far-facing lean-tos
that nothing backs laid flat, elongated hips drawn whole, roof tile under pitched roofs instead
of the attic planks, parts meeting end to end roofed as one range with outshots, camera-side
gable ends over a cross range's far half capped, terrace neighbours evened to one depth.
Run from Knoxmap with PYTHONPATH pointing at scratchpad/pre4 (imports roofpkg4)."""
import unittest

from knoxbuild import buildroofs as BR
from knoxbuild import regional_uk as R


def caps(**on):
    c = {"cappedW": False, "cappedN": False, "cappedE": False, "cappedS": False}
    c.update({f"capped{k}": v for k, v in on.items()})
    return c


def plan(w, h, pieces, levels=2, mask=None):
    m = mask or [[True] * w for _ in range(h)]
    return {"levels": levels, "level_masks": [m] * levels, "pieces": pieces}


def obj(kind, depth, rect, **capped):
    x, y, w, h = rect
    o = {"type": "roof", "RoofType": kind, "Depth": depth, "x": x, "y": y, "width": w, "height": h,
         "CapTiles": 1, "SlopeTiles": 2, "TopTiles": 3}
    o.update({f"capped{k}": "true" if v else "false" for k, v in capped.items()})
    return o


def entry(n):
    """Every enum is its own tile name, so the drawn enums can be read off the result."""
    class Any(dict):
        def get(self, k, d=None):
            return f"{n}:{k}"

        def values(self):
            return [f"{n}:West1"]
    return Any()


class LeanToCaps(unittest.TestCase):
    def test_a_lean_to_wing_at_the_outside_is_capped(self):
        # Alton 4075: a 2-storey block over rows 0-5, a 1-storey wing in front (x 8-14, rows 6-8)
        masks = [[[True] * 15 for _ in range(9)],
                 [[True] * 15 for _ in range(6)] + [[False] * 15 for _ in range(3)]]
        p = {"levels": 2, "level_masks": masks,
             "pieces": {1: [("SlopeS", "Three", caps(), (8, 6, 7, 3))],
                        2: [("PeakWE", "Three", caps(), (0, 0, 15, 6))]}}
        R.settle_caps([(0, 0, p)])
        c = p["pieces"][1][0][2]
        self.assertTrue(c["cappedE"] and c["cappedW"])

    def test_a_slope_s_draws_rise_caps_at_its_ends(self):
        sq = BR.roof_squares(entry, {}, obj("SlopeS", "Three", (8, 6, 7, 3), E=True))
        self.assertIn("1:CapRiseE3", sq[(15, 6)])
        self.assertIn("1:CapRiseE1", sq[(15, 8)])

    def test_a_far_facing_lean_to_draws_only_its_near_end(self):
        sq = BR.roof_squares(entry, {}, obj("SlopeW", "Two", (0, 0, 2, 9), N=True, S=True))
        self.assertIn((1, 9), sq)                   # the south (camera) end
        self.assertNotIn((1, 0), sq)                # not the north one: it stood up behind


class FlattenUnbacked(unittest.TestCase):
    def test_a_slope_w_along_a_ranges_back_eave_is_laid_flat(self):
        # Alton 4682: a 2-wide SlopeW against a 5-wide range's west eave, both two storeys
        pieces = {2: [("PeakNS", "TwoPoint5", caps(), (2, 0, 5, 15))]}
        lean = ("SlopeW", "Two", caps(), (0, 0, 2, 9))
        pieces[2].append(lean)
        level = [[2] * 7 for _ in range(15)]
        mask = [[True] * 7 for _ in range(15)]
        self.assertEqual(R.flatten_unbacked(pieces, [(2, lean)], level, mask), 1)
        self.assertIn(("FlatTop", "Three", caps(), (0, 0, 2, 9)), pieces[1])

    def test_a_lean_to_against_a_taller_wall_stays(self):
        pieces = {1: []}
        lean = ("SlopeN", "One", caps(), (0, 0, 6, 1))
        pieces[1].append(lean)
        level = [[1] * 6] + [[2] * 6 for _ in range(5)]
        mask = [[True] * 6 for _ in range(6)]
        self.assertEqual(R.flatten_unbacked(pieces, [(1, lean)], level, mask), 0)

    def test_one_facing_the_camera_is_left_be(self):
        pieces = {2: [("PeakWE", "Three", caps(), (0, 0, 6, 6))]}
        lean = ("SlopeS", "Two", caps(), (0, 6, 6, 2))
        pieces[2].append(lean)
        level = [[2] * 6 for _ in range(8)]
        mask = [[True] * 6 for _ in range(8)]
        self.assertEqual(R.flatten_unbacked(pieces, [(2, lean)], level, mask), 0)


class LongHips(unittest.TestCase):
    def test_a_long_hip_has_its_camera_side_slope(self):
        # Odiham 1248: a 7 x 21 thatched hip lost its whole east slope to WorldEd's square cut
        sq = BR.roof_squares(entry, {}, obj("Peak30Quad", "Zero", (0, 0, 7, 21)))
        self.assertEqual(len(sq), 7 * 21)
        east = [t for (x, y), ts in sq.items() if x == 6 for t in ts]
        self.assertTrue(all("Slope30E" in t or "OuterSlope30" in t for t in east))
        self.assertEqual(sq[(3, 10)], ["2:Peak30WE4"])            # the ridge
        self.assertEqual(sq[(3, 3)], ["2:Peak30Quad4"])           # its ends
        self.assertEqual(sq[(3, 17)], ["2:Peak30Quad4"])

    def test_a_square_hip_is_as_before(self):
        sq = BR.roof_squares(entry, {}, obj("Peak30Quad", "Zero", (0, 0, 5, 5)))
        self.assertEqual(sq[(2, 2)], ["2:Peak30Quad3"])
        self.assertEqual(sq[(4, 2)], ["2:Slope30E1"])


class RoofTileUnderRoofs(unittest.TestCase):
    def test_the_ceiling_under_a_pitched_roof_is_roof_tile(self):
        class F:
            def __init__(self, rooms, objects):
                self.rooms, self.objects = rooms, objects
        below = F([[1] * 4 for _ in range(4)], [])
        roof = F([[0] * 4 for _ in range(4)], [obj("PeakWE", "Two", (0, 0, 4, 4))])
        out, _p = BR.upper_layers(entry, {}, 4, 4, [{"Ceiling": 9}], [below, roof], 1)
        self.assertEqual(out[(0, 0)], ["3:West1"])                # the far half: roof tile, not planks


class OneRange(unittest.TestCase):
    def test_parts_end_to_end_are_one_range_with_an_outshot(self):
        # Alton 3025: NS parts 11, 9 and 7 wide in a row became three ridges
        overlay = {"buildings": {"b": {"roof": [[0, 0, 11, 3, "NS", 2], [4, 3, 9, 7, "NS", 2],
                                                [4, 10, 7, 3, "NS", 2]]}}}
        mask = ([[True] * 11 + [False] * 2 for _ in range(3)] + [[False] * 4 + [True] * 9 for _ in range(7)]
                + [[False] * 4 + [True] * 7 + [False] * 2 for _ in range(3)])
        p = R.roof_plan(overlay, "b", 0, 0, mask)
        ranges = [q for q in p["pieces"][2] if q[0].startswith("Peak")]
        self.assertEqual([q[3] for q in ranges if q[3][3] == 13], [(4, 0, 7, 13)])   # one ridge down it
        self.assertIn("SlopeE", [q[0] for q in p["pieces"][2]])                     # the 2-wide outshot

    def test_side_by_side_parts_stay_apart(self):
        overlay = {"buildings": {"b": {"roof": [[0, 0, 5, 8, "NS", 2], [5, 0, 5, 8, "NS", 2]]}}}
        p = R.roof_plan(overlay, "b", 0, 0, [[True] * 10 for _ in range(8)])
        self.assertEqual(sorted(q[3] for q in p["pieces"][2] if q[0].startswith("Peak")),
                         [(0, 0, 5, 8), (5, 0, 5, 8)])


class CameraSideEnds(unittest.TestCase):
    def test_an_east_end_over_a_cross_ranges_far_half_is_capped(self):
        # a range of the house next door: run_into_cross does not reach it
        a = plan(6, 7, {2: [("PeakWE", "Three", caps(), (0, 0, 6, 7))]})
        b = plan(7, 12, {2: [("PeakNS", "Three", caps(), (0, 0, 7, 12))]})
        R.settle_caps([(0, 0, a), (6, 0, b)])
        self.assertTrue(a["pieces"][2][0][2]["cappedE"])

    def test_a_west_end_behind_a_cross_ranges_near_half_stays_open(self):
        a = plan(6, 7, {2: [("PeakWE", "Three", caps(), (0, 0, 6, 7))]})
        b = plan(7, 12, {2: [("PeakNS", "Three", caps(), (0, 0, 7, 12))]})
        R.settle_caps([(7, 0, a), (0, 0, b)])
        self.assertFalse(a["pieces"][2][0][2]["cappedW"])


class LeanToIntoCross(unittest.TestCase):
    def test_a_lean_to_beside_a_wing_runs_on_under_its_back_half(self):
        # Alton 3423: a 2 x 2 lean-to west of a 7-wide front wing
        pieces = {2: [("SlopeS", "Two", caps(), (0, 6, 2, 2)),
                      ("PeakNS", "Three", caps(), (2, 6, 7, 10))]}
        self.assertEqual(R.run_into_cross(pieces), 1)
        self.assertEqual(pieces[2][0][3], (0, 6, 5, 2))


class EvenRows(unittest.TestCase):
    def test_a_deeper_terrace_range_is_cut_back_to_its_neighbours(self):
        # Alton 1856 beside 1857: 9 and 7 rows, south eaves in line
        a = plan(6, 13, {2: [("Peak30WE", "Zero", caps(), (0, 4, 6, 9))]})
        b = plan(6, 13, {2: [("Peak30WE", "Zero", caps(), (0, 6, 6, 7))]})
        self.assertEqual(R.even_rows([(0, 0, a), (6, 0, b)]), 1)
        self.assertEqual(a["pieces"][2][0][3], (0, 6, 6, 7))
        self.assertEqual(a["pieces"][1][0][0], "FlatTop")
        self.assertEqual(a["pieces"][1][0][3], (0, 4, 6, 2))
        R.settle_caps([(0, 0, a), (6, 0, b)])
        self.assertFalse(a["pieces"][2][0][2]["cappedE"])        # no gable standing over the next roof

    def test_not_when_the_front_eaves_differ(self):
        a = plan(6, 13, {2: [("Peak30WE", "Zero", caps(), (0, 4, 6, 9))]})
        b = plan(6, 13, {2: [("Peak30WE", "Zero", caps(), (0, 4, 6, 7))]})
        self.assertEqual(R.even_rows([(0, 0, a), (6, 0, b)]), 0)


if __name__ == "__main__":
    unittest.main()
