"""Wall details (window heads, cills, climbers): regional_uk tiles, tbx laying, export_regional's
choice. Run from Knoxmap with the detail_a package first on the path:

    python -m unittest <scratchpad>/detail_a/tests/test_wall_details.py
"""
import os
import sys
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402
sys.path[:0] = [PKG, os.path.join(PKG, "export"), ukdirs.UK_SRC,
                os.path.join(ukdirs.UK_SRC, "regional")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
import export_regional as X  # noqa: E402


def storey(w=6, h=4, windows=(), doors=(), party=()):
    return SimpleNamespace(grid=[[1] * w for _ in range(h)], windows=list(windows), doors=list(doors),
                           party=set(party), shop_front=[], open_edge=set(), railing=set())


class Tiles(unittest.TestCase):
    def test_dress_slots(self):
        d = R.window_dress_tiles("segmental_red", "stone")
        self.assertEqual(d["heads"][9], ("wall_trim_uk_03_018", "wall_trim_uk_03_019"))
        self.assertEqual(d["heads"][14], ("wall_trim_uk_03_022", "wall_trim_uk_03_023"))
        self.assertEqual(d["cills"][13], ("wall_trim_uk_03_086", "wall_trim_uk_03_087"))
        self.assertIs(d["heads_upper"], d["heads"])
        self.assertIsNone(R.window_dress_tiles("segmental_red", None, "none")["heads_upper"])
        self.assertIsNone(R.window_dress_tiles("nonsense", "nonsense"))
        last = R.window_dress_tiles(R.HEAD_KINDS[-1], R.CILL_KINDS[-1])
        self.assertEqual(last["heads"][14][1], "wall_trim_uk_03_077")
        self.assertEqual(last["cills"][14][1], "wall_trim_uk_03_113")

    def test_climber_slots(self):
        k = R.climber_tiles({"kind": "rose", "front": True})
        self.assertEqual(k["foot"], ("wall_climbers_uk_01_024", "wall_climbers_uk_01_025"))
        self.assertEqual(k["spread"], ("wall_climbers_uk_01_030", "wall_climbers_uk_01_031"))
        self.assertTrue(k["front"])
        self.assertIsNone(R.climber_tiles({"kind": "bamboo"}))

    def test_style_for(self):
        e = {"window_heads": "lintel_stone", "cills": "stone", "climbers": {"kind": "ivy", "front": False}}
        s = R._wall_details(e, {"name": "x"})
        self.assertIn("window_dress", s)
        self.assertEqual(s["climbers"]["kind"], "ivy")
        self.assertEqual(R._wall_details({}, {"name": "x"}), {"name": "x"})


class Laying(unittest.TestCase):
    def dress(self):
        return R.window_dress_tiles("soldier_red", "tile", "none")

    def test_every_seen_window_gets_both(self):
        # a 6 x 4 house: windows on its south front (N edges of row y=4, seen), one on its
        # north wall (an N edge of row 0: the camera sees its inside), one on its east wall
        st0 = storey(windows=[(1, 4, "N"), (4, 4, "N"), (2, 0, "N"), (6, 2, "W")])
        st1 = storey(windows=[(1, 4, "N"), (4, 4, "N")])
        heads, cills = {}, {}
        T._lay_window_dress([st0, st1], self.dress(), lambda lvl, e: 9, set(), set(), False, None, {}, {}, heads, cills)
        self.assertEqual(set(heads[0]), {(1, 4), (4, 4), (6, 2)})
        self.assertEqual(set(cills[0]), set(heads[0]))
        self.assertEqual(heads[0][(6, 2)], "wall_trim_uk_03_048")        # soldier_red, shape 9, west wall
        self.assertEqual(heads[0][(1, 4)], "wall_trim_uk_03_049")        # ... north wall
        self.assertEqual(set(heads[1]), {(1, 4), (4, 4)})

    def test_eaves_heads_under_a_gutter(self):
        # the top storey's tall windows under a gutter take the eaves head (bare gutter: d 0,
        # on a fascia: d 1); a window without a gutter, and the storey below, keep the full one
        dress = R.window_dress_tiles("lintel_stone", "stone")
        st0 = storey(windows=[(1, 4, "N"), (4, 4, "N")])
        st1 = storey(windows=[(1, 4, "N"), (4, 4, "N"), (6, 2, "W")])
        gutters = {1: {(1, 4): "trims_gutter_uk_01_000", (4, 4): "trims_gutter_uk_01_024",
                       (6, 2): "trims_gutter_uk_01_009"}}
        heads, cills = {}, {}
        T._lay_window_dress([st0, st1], dress, lambda lvl, e: 13 if e == (4, 4, "N") and lvl == 1 else 9,
                            set(), set(), False, None, {}, {}, heads, cills, gutters)
        k = R.HEAD_KINDS.index("lintel_stone")
        self.assertEqual(heads[0][(1, 4)], dress["heads"][9][1])
        self.assertEqual(heads[1][(1, 4)], f"wall_trim_uk_03_{114 + 4 * k + 1:03d}")          # bare gutter, north wall
        self.assertEqual(heads[1][(6, 2)], f"wall_trim_uk_03_{114 + 4 * k + 2:03d}")          # fascia, west wall
        self.assertEqual(heads[1][(4, 4)], dress["heads"][13][1])                             # a low window: full head
        self.assertEqual(cills[1][(1, 4)], dress["cills"][9][1])
        from knoxbuild import buildtiles as B
        self.assertTrue(B._eaves_head(heads[1][(1, 4)]))
        self.assertFalse(B._eaves_head(heads[0][(1, 4)]))

    def test_upper_wall_and_skips(self):
        st0 = storey(windows=[(1, 4, "N"), (4, 4, "N")])
        st1 = storey(windows=[(1, 4, "N"), (4, 4, "N")])
        heads, cills = {}, {}
        T._lay_window_dress([st0, st1], self.dress(), lambda lvl, e: 13 if e[0] == 1 else 10,
                            {(4, 4, "N")}, set(), True, None, {}, {}, heads, cills)
        self.assertEqual(heads.get(0), {(1, 4): "wall_trim_uk_03_051"})   # shape 13; 4 is glazed
        self.assertNotIn(1, heads)                                         # the upper wall: no heads
        self.assertEqual(set(cills[1]), {(1, 4)})                          # shape 10 has no pieces

    def test_climber_rules(self):
        kit = R.climber_tiles({"kind": "wisteria", "front": False})
        # south front (street S) with a door and windows; east side wall plain
        st0 = storey(windows=[(1, 4, "N"), (4, 4, "N")], doors=[(3, 4, "N")])
        st1 = storey(windows=[(1, 4, "N"), (3, 4, "N"), (4, 4, "N")])
        for seed in range(20):
            out = {}
            T._lay_climbers([st0, st1], kit, f"h{seed}", "S", (3, 4, "N"), {}, {}, {}, out)
            squares = {(lvl, xy) for lvl, m in out.items() for xy in m}
            self.assertTrue(squares)
            for lvl, (x, y) in squares:
                self.assertEqual(x, 6, "the street front (not set back) has none")
        out = {}
        T._lay_climbers([st0, st1], dict(kit, front=True), "front", "S", (3, 4, "N"), {}, {}, {}, out)
        for lvl, m in out.items():
            for (x, y) in m:
                self.assertNotIn((x, y, "N" if y == 4 else "W"), set(st0.windows) | set(st0.doors) | set(st1.windows))

    def test_climber_avoids_busy_squares(self):
        kit = R.climber_tiles({"kind": "ivy", "front": True})
        st0 = storey(w=2, h=1)
        out = {}
        busy = {0: {(x, 1): "x" for x in range(3)} | {(2, 0): "x"}}
        T._lay_climbers([st0], kit, "b", "S", None, busy, {}, {}, out)
        self.assertEqual(out, {})


class Export(unittest.TestCase):
    def test_choice(self):
        s = {"window_heads": {"default": "segmental_red", "detached": "lintel_stone"}, "cills": "stone",
             "climbers": 1.0, "upper_wall": "walls_x"}
        e = {}
        got = X.wall_details("123", e, s, {"123": 3.0}, {"123": "detached"})
        self.assertEqual(e["window_heads"], "lintel_stone")
        self.assertEqual(e["window_heads_upper"], "none")
        self.assertTrue(e["climbers"]["front"])
        self.assertEqual(set(got), {"window_heads", "cills", "climbers"})
        e2 = {}
        X.wall_details("123", e2, s, {}, {})
        self.assertEqual(e2["window_heads"], "segmental_red")
        self.assertFalse(e2["climbers"]["front"])
        self.assertEqual(e2["climbers"]["kind"], e["climbers"]["kind"])      # by the id: repeatable
        e3 = {"window_heads": "gauged_red"}
        X.wall_details("9", e3, s, {}, {})
        self.assertEqual(e3["window_heads"], "gauged_red")                   # the listed step's kept

    def test_share(self):
        s = {"climbers": {"share": 0.25, "kinds": ["rose"]}}
        n = sum(bool(X.wall_details(str(i), {}, s, {}, {})) for i in range(4000))
        self.assertTrue(800 < n < 1200, n)


if __name__ == "__main__":
    unittest.main()
