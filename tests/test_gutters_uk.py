"""KnoxMap UK eaves gutters (Build round 8, 2026-11-16): a gutter along each eave the camera sees
(housing_kit/gutters.py's trims_gutter_uk_01 on WallOverlay4), stop ends at gables, a mitred corner
round a hip, the inner corner of an L, plain across party walls; downpipes at the gutter runs'
ends and party lines, never on a gable wall; a box dormer's own gutter; lean-tos.
Run from Knoxmap with PYTHONPATH pointing at scratchpad/pre6 (imports roofpkg6)."""
import re
import unittest

from knoxbuild import regional_uk as R
from knoxbuild import tbx as T

KIT, PIPES = R.gutter_kit("black_fascia")
G = lambda k: f"trims_gutter_uk_01_{24 + k:03d}"        # black_fascia: variant 3
D = lambda k: f"trims_gutter_uk_01_{16 + k:03d}"        # its box dormer gutter: black, no fascia
CAP = {"cappedW": True, "cappedN": True, "cappedE": True, "cappedS": True}


class St:
    def __init__(self, grid, party=()):
        self.grid, self.party = grid, set(party)


def box(w, h, cells=None):
    return [[1 if cells is None or (x, y) in cells else 0 for x in range(w)] for y in range(h)]


def lay(storeys, w, h, pieces, dormers=None, bays=None):
    gutters, drains = {}, {}
    runs = T._lay_gutters(storeys, w, h, pieces, KIT, gutters, bays, dormers)
    T._lay_gutter_drains(storeys, runs, PIPES, drains, bays)
    return gutters, drains, runs


class Kit(unittest.TestCase):
    def test_variants_and_pipes(self):
        kit, pipes = R.gutter_kit("cast_iron")
        self.assertEqual(kit["main"][0], "trims_gutter_uk_01_000")
        self.assertEqual(pipes, R.DRAINS)                              # cast iron: hoppers
        kit, pipes = R.gutter_kit("white_fascia")
        self.assertEqual(kit["main"][7], "trims_gutter_uk_01_047")
        self.assertEqual(kit["dormer"][0], "trims_gutter_uk_01_032")   # the same uPVC, no fascia
        self.assertEqual(pipes[1][1][2], "drains_uk_02_030")           # white: 16 on
        self.assertEqual(PIPES[0][0][0], "drains_uk_02_000")
        self.assertIsNone(R.gutter_kit("none"))
        self.assertIsNone(R.gutter_kit(None))

    def test_style_for(self):
        ov = {"buildings": {"1": {"drains": True, "gutter": "white"}, "2": {"drains": True},
                            "3": {"drains": True, "gutter": "none"}}}
        s = R.style_for(ov, 1, None, {"name": "brick"})
        self.assertEqual(s["gutters"]["main"][1], "trims_gutter_uk_01_033")
        self.assertEqual(s["drains"][0][0][0], "drains_uk_02_016")
        s = R.style_for(ov, 2, None, {"name": "brick"})
        self.assertNotIn("gutters", s)
        self.assertEqual(s["drains"], R.DRAINS)
        self.assertNotIn("gutters", R.style_for(ov, 3, None, {"name": "brick"}))


class Gable(unittest.TestCase):
    def test_a_gabled_pair(self):
        st = [St(box(8, 6)), St(box(8, 6))]
        g, d, runs = lay(st, 8, 6, {2: [("PeakWE", "Three", CAP, (0, 0, 8, 6))]})
        self.assertEqual(set(g), {1})
        self.assertEqual(g[1][(0, 6)], G(2))                           # a stop end at the west gable
        self.assertTrue(all(g[1][(x, 6)] == G(0) for x in range(1, 8)))
        self.assertEqual(g[1][(8, 6)], G(5))                           # ...and past the east one
        self.assertEqual(len(g[1]), 9)
        # pipes at both ends of the front, none on the gable wall (x = 8)
        self.assertEqual(set(d[0]), {(0, 6), (7, 6)})
        self.assertEqual(d[1][(0, 6)], PIPES[1][0][2])                 # north-wall top, near the start
        self.assertEqual(d[0][(7, 6)], PIPES[1][1][0])                 # foot, near the end

    def test_an_east_eave(self):
        st = [St(box(6, 7))]
        g, d, _ = lay(st, 6, 7, {1: [("PeakNS", "Three", CAP, (0, 0, 6, 7))]})
        self.assertEqual(g[0][(6, 0)], G(3))
        self.assertEqual(g[0][(6, 7)], G(6))
        self.assertEqual(set(d[0]), {(6, 0), (6, 6)})
        self.assertEqual(d[0][(6, 0)], PIPES[0][0][3])                 # one storey: the whole pipe


class Hip(unittest.TestCase):
    def test_round_the_corner(self):
        st = [St(box(7, 5)), St(box(7, 5))]
        g, d, runs = lay(st, 7, 5, {2: [("Peak30Quad", "Three", CAP, (0, 0, 7, 5))]})
        self.assertEqual(g[1][(7, 5)], G(4))                           # the mitred corner
        self.assertEqual(g[1][(0, 5)], G(2))
        self.assertEqual(g[1][(7, 0)], G(3))
        self.assertEqual(g[1][(6, 5)], G(0))
        self.assertEqual(g[1][(7, 4)], G(1))
        # pipes: the front's two ends (one at the corner), the side's far end; none twice at the corner
        self.assertEqual(set(d[0]), {(0, 5), (6, 5), (7, 0)})


class InnerCorner(unittest.TestCase):
    def test_an_l(self):
        cells = {(x, y) for x in range(10) for y in range(4)} | {(x, y) for x in range(4) for y in range(4, 8)}
        st = [St(box(10, 8, cells))]
        pieces = {1: [("PeakWE", "Three", CAP, (0, 0, 10, 4)), ("PeakNS", "Two", CAP, (0, 4, 4, 4))]}
        g, d, runs = lay(st, 10, 8, pieces)
        self.assertEqual(g[0][(4, 4)], G(7))                           # both runs start in the corner
        self.assertTrue(all(g[0][(x, 4)] == G(0) for x in range(5, 10)))
        self.assertTrue(all(g[0][(4, y)] == G(1) for y in range(5, 8)))
        self.assertEqual(g[0][(10, 4)], G(5))
        self.assertEqual(g[0][(4, 8)], G(6))
        self.assertNotIn((2, 4), g[0])                                 # the wing's own square: no eave
        self.assertEqual(set(d[0]), {(9, 4), (4, 7)})                  # the far ends, none in the corner


class Terrace(unittest.TestCase):
    def house(self, west_party, east_party):
        party = {(0, y, "W") for y in range(5)} if west_party else set()
        party |= {(4, y, "W") for y in range(5)} if east_party else set()
        st = [St(box(4, 5), party), St(box(4, 5), party)]
        return lay(st, 4, 5, {2: [("PeakWE", "Two", CAP, (0, 0, 4, 5))]})

    def test_a_middle_house(self):
        g, d, _ = self.house(True, True)
        self.assertEqual(g[1][(0, 5)], G(0))                           # no stop end at a party wall
        self.assertNotIn((4, 5), g[1])                                 # the next house's gutter carries on
        self.assertEqual(set(d[0]), {(3, 5)})                          # one pipe a party line: at its east end

    def test_the_end_houses(self):
        g, d, _ = self.house(False, True)                              # the west end of the row
        self.assertEqual(g[1][(0, 5)], G(2))
        self.assertEqual(set(d[0]), {(0, 5), (3, 5)})
        g, d, _ = self.house(True, False)                              # the east end
        self.assertEqual(g[1][(4, 5)], G(5))
        self.assertEqual(set(d[0]), {(3, 5)})


class LeanTo(unittest.TestCase):
    def test_a_lean_to_on_its_own(self):
        st = [St(box(6, 2))]
        g, d, _ = lay(st, 6, 2, {1: [("SlopeS", "Two", CAP, (0, 0, 6, 2))]})
        self.assertEqual(sorted(g[0]), [(x, 2) for x in range(7)])
        self.assertEqual(d[0][(0, 2)], PIPES[1][0][3])

    def test_behind_a_house(self):
        cells2 = {(x, y) for x in range(6) for y in range(4)}
        st = [St(box(6, 6)), St(box(6, 6, cells2))]
        pieces = {2: [("PeakWE", "Two", CAP, (0, 0, 6, 4))], 1: [("SlopeS", "Two", CAP, (0, 4, 6, 2))]}
        g, d, _ = lay(st, 6, 6, pieces)
        self.assertEqual(len([p for p in g[1] if p[1] == 4]), 7)       # the house's eave over the lean-to
        self.assertEqual(len([p for p in g[0] if p[1] == 6]), 7)       # the lean-to's own
        self.assertEqual(set(d[0]), {(0, 6), (5, 6)})                  # the house's gutter runs onto it: no pipe
        self.assertNotIn(4, {y for _x, y in d.get(1, {})})

    def test_no_gutter_where_a_lean_to_three_deep_rises_to_the_eave(self):
        cells2 = {(x, y) for x in range(6) for y in range(4)}
        st = [St(box(6, 7)), St(box(6, 7, cells2))]
        pieces = {2: [("PeakWE", "Two", CAP, (0, 0, 6, 4))], 1: [("SlopeS", "Three", CAP, (0, 4, 6, 3))]}
        g, _d, _ = lay(st, 6, 7, pieces)
        self.assertFalse([p for p in g.get(1, {}) if p[1] == 4])

    def test_far_slopes_have_none(self):
        st = [St(box(6, 2))]
        g, d, runs = lay(st, 6, 2, {1: [("SlopeN", "Two", CAP, (0, 0, 6, 2))]})
        self.assertEqual((g, runs), ({}, []))


class Attic(unittest.TestCase):
    def test_an_attics_slopes_are_no_eave(self):
        mask = [[True] * 12 for _ in range(11)]
        ov = {"buildings": {"1": {"roof": [[0, 0, 12, 11, "WE", 3]], "attic": [[0, 0, 12, 11, "S", "box"]],
                                  "levels": 3}}}
        p = R.roof_plan(ov, "1", 0, 0, mask)
        st = [St([[1 if v else 0 for v in row] for row in m]) for m in p["level_masks"]]
        g, d, runs = lay(st, 12, 11, p["pieces"], p["dormers"])
        main = [r for r in runs if r[1] == "S"]
        self.assertEqual([(r[0], r[2][0], r[2][-1]) for r in main], [(1, (0, 11), (11, 11))])
        # each box dormer's front: its own gutter under its fascia, on the attic floor
        for dm in p["dormers"]:
            px, py, pw, ph = dm["pocket"]
            self.assertEqual(g[2][(px, py + ph)], D(2))
            self.assertEqual(g[2][(px + pw, py + ph)], D(5))
        self.assertEqual(set(d), {0, 1})                               # no pipe from a dormer


class Tbx(unittest.TestCase):
    def test_written_on_wall_overlay_4(self):
        from knoxbuild import catalog as C
        from knoxbuild.layout import build_building
        style = dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick"), gutters=KIT, drains=PIPES)
        b = build_building(8, 6, levels=2, seed=3)
        text = T.render_tbx(b, "t", style=style)
        self.assertIn('<tiles layer="WallOverlay4">', text)
        self.assertIn("trims_gutter_uk_01_026", text)                 # a stop end
        self.assertIn("drains_uk_02_", text)
        layer = re.search(r'<tiles layer="WallOverlay4">(.*?)</tiles>', text, re.S).group(1)
        self.assertEqual(len([v for v in re.split(r"[,\s]+", layer) if v not in ("", "0")]) > 0, True)

    def test_keeps_the_shop_fronts_runs(self):
        # render_tbx's shop-front `runs` (its ground floor's glass, laid after) is not the
        # gutters' (a shop's walls came out with a gutter run for x: Alton 2009, round 8)
        import inspect
        src = inspect.getsource(T.render_tbx)
        self.assertIn("gutter_runs = _lay_gutters(", src)
        self.assertNotRegex(src, r"\n\s+runs = _lay_gutters")

    def test_none_without_the_style(self):
        from knoxbuild.layout import build_building
        text = T.render_tbx(build_building(8, 6, levels=2, seed=3), "t")
        self.assertNotIn("WallOverlay4", text)


if __name__ == "__main__":
    unittest.main()
