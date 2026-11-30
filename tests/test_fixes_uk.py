"""KnoxMap UK fixes (2026-11-16): the cornice along the eaves only, ED3 on homes only, the ridge
crest round stacks, the neighbour pass (neighbours_uk) and centred plaques. Dormers over every
window: test_dormers_uk.OverWindows."""
import unittest
from types import SimpleNamespace

from knoxbuild import neighbours_uk as NB
from knoxbuild import regional_uk as R
from knoxbuild import tbx as T


def storey(w, h, windows=(), doors=(), party=(), grid=None):
    return SimpleNamespace(grid=grid or [[1] * w for _ in range(h)], windows=list(windows), doors=list(doors),
                           party=set(party), shop_front=[], open_edge=set(), railing=set())


class Cornice(unittest.TestCase):
    TRIMS = {"cornice": ("cw", "cn")}

    def lay(self, pieces):
        sts = [storey(8, 6), storey(8, 6)]
        tiles: dict = {}
        T._lay_trims(sts, 8, 6, self.TRIMS, tiles, None, None, T._verge_edges(sts, pieces))
        return tiles.get(1, {})

    def test_a_gabled_roof_has_its_cornice_on_the_eaves_front_only(self):
        got = self.lay({2: [("PeakWE", "Three", {}, (0, 0, 8, 6))]})
        self.assertEqual({sq for sq, t in got.items() if t == "cn"}, {(x, 6) for x in range(8)})
        self.assertFalse([t for t in got.values() if t == "cw"])       # none up the gable (x = 8)

    def test_a_hipped_roof_has_it_all_round(self):
        got = self.lay({2: [("Peak30Quad", "Three", {}, (0, 0, 8, 6))]})
        self.assertEqual({sq for sq, t in got.items() if t == "cw"}, {(8, y) for y in range(6)})

    def test_an_attic_gable_has_none(self):
        # the attic storey (level 1 here) under a peak whose eaves run west-east: no cornice on
        # its east wall, as none on the storey below under the eave slopes' gable ends
        got = self.lay({2: [("PeakWE", "TwoPoint5", {}, (0, 1, 8, 4))],
                        1: [("SlopeS", "Three", {}, (0, 3, 8, 3))]})
        self.assertNotIn((8, 2), got)

    def test_without_a_pitched_roof_it_stays(self):
        self.assertIn((8, 2), self.lay({}))


class HomesOnly(unittest.TestCase):
    E = {"quoins": "stone", "plaque": "datestone", "doorstep": {"steps": "stone1"}}

    def test_a_shop_in_a_house_style_has_no_quoins_or_plaque(self):
        s = R.ed34_style(self.E, {}, "shop")
        self.assertNotIn("ed34_quoins", s)
        self.assertNotIn("ed34_plaque", s)
        self.assertIn("ed34_doorstep", s)            # (Build's doorsteps pass has its own home test)

    def test_a_home_and_a_listed_building_keep_them(self):
        self.assertIn("ed34_quoins", R.ed34_style(self.E, {}, "house"))
        self.assertIn("ed34_plaque", R.ed34_style(self.E, {}, "apartment"))
        self.assertIn("ed34_quoins", R.ed34_style(dict(self.E, listed=True), {}, "civic"))


KIT = {"sheet": "crest", "base": 0, "up": 50, "up_h": ()}


class Crest(unittest.TestCase):
    def crest(self, stacks):
        sts = [storey(10, 7), storey(10, 7)]
        got = T._ed2_lay_crest(sts, {2: [("Peak30WE", "Zero", {"cappedW": True, "cappedE": True}, (0, 0, 10, 7))]},
                               KIT, None, stacks)[2]
        return set(got.get(T.ED2_CREST_LAYER, {})), set(got.get(T.ED2_FINIAL_LAYER, {}))

    def test_a_stack_a_square_off_the_ridge_stops_it(self):
        crest, _f = self.crest({(5, 2)})               # the ridge is row 3
        self.assertNotIn((5, 3), crest)
        self.assertIn((4, 3), crest)

    def test_no_stub_or_finial_between_a_stack_and_the_end(self):
        crest, fin = self.crest({(1, 3)})
        self.assertNotIn((0, 3), crest)
        self.assertNotIn((0, 3), fin)
        self.assertIn((9, 3), crest)


TBX = """<building>
 <user_tiles>
  <tile tile="roofs_crest_uk_01_002"/>
  <tile tile="wall_details_uk_01_001"/>
  <tile tile="roofs_crest_uk_01_031"/>
 </user_tiles>
 <floor>
  <tiles layer="WallOverlay">\r
0,0,0,\r
0,2,0,\r
0,0,0\r
</tiles>
 </floor>
 <floor>
  <tiles layer="Roof2">
1,1,1,
0,0,0,
0,0,0
</tiles>
  <tiles layer="RoofTop">
3,0,0,
0,0,0,
0,0,0
</tiles>
 </floor>
</building>
"""


class NextDoor(unittest.TestCase):
    def run_it(self, owner, stacks=(), storeys=2):
        return NB.trim_one(TBX, 10, 10, 0, lambda x, y: owner.get((x, y), -1),
                           {s: owner.get(s, -1) for s in stacks}, lambda b, x, y: storeys)

    def test_nothing_next_door_leaves_it(self):
        new, c, q = self.run_it({})
        self.assertEqual((new, c, q), (TBX, 0, 0))

    def test_a_neighbours_stack_takes_the_crest_beside_it(self):
        new, c, q = self.run_it({(13, 10): 1}, stacks=[(13, 10)])
        self.assertEqual(c, 1)
        self.assertIn("1,1,0,", new)

    def test_a_finial_against_the_next_house_goes(self):
        new, c, _q = self.run_it({(9, 10): 1})
        self.assertEqual(c, 1)
        self.assertIn("0,0,0,\n0,0,0,\n0,0,0\n</tiles>\n </floor>", new)

    def test_a_quoin_where_the_house_meets_its_neighbour_goes(self):
        # the quoin (a West wall's south end) at (1, 1): the square beyond its end is next door's
        new, _c, q = self.run_it({(10, 12): 1})
        self.assertEqual(q, 1)
        self.assertIn("0,0,0,\r\n0,0,0,\r\n0,0,0\r\n", new)          # (its line ends kept)
        self.assertEqual(self.run_it({(10, 12): 1}, storeys=0)[2], 0)   # a lower neighbour: kept


class Plaque(unittest.TestCase):
    KIT = {"place": "top", "N": ("p", "pl", "pr"), "W": ("p", "pl", "pr")}

    def lay(self, up_windows, w=7):
        # a front facing south (y = 4), the door at x = 3
        sts = [storey(w, 4, doors=[(3, 4, "N")]), storey(w, 4, windows=[(x, 4, "N") for x in up_windows])]
        out: dict = {}
        T._ed34_plaque(sts, self.KIT, (3, 4, "N"), {}, {}, out)
        return out

    def test_centred_where_the_middle_is_plain(self):
        self.assertEqual(self.lay([1, 5]), {1: {(3, 4): "p"}})

    def test_never_off_the_middle(self):
        # the middle and the square over the door are windows: no plaque beside them
        self.assertEqual(self.lay([1, 3, 5]), {})

    def test_over_the_door_when_the_middle_is_taken(self):
        sts_w = 8                                       # an even run: its middle edge 3|4 has a window
        self.assertEqual(self.lay([1, 4, 6], w=sts_w), {1: {(3, 4): "p"}})


if __name__ == "__main__":
    unittest.main()
