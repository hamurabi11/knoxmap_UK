"""KnoxMap UK dormers (2026-11-16): attics' dormers by kind (gabled one wide, box two), spaced
along the street eave; their cheeks and fronts walls of their own with a window; their roofs
and rooflights laid over the roof in the main roof's covering; a dormer wall's own corner post.
Round 7: small dormers (hipped or gabled, two wide, one deep), set over the windows below;
a wide window with no curtains; none small on a far eave.
Run from Knoxmap with PYTHONPATH pointing at scratchpad/pre6 (imports roofpkg6)."""
import re
import unittest

from knoxbuild import buildtiles as BT
from knoxbuild import regional_uk as R


def overlay(attic, form="WE", st=3, w=12, h=11, **more):
    e = {"roof": [[0, 0, w, h, form, st]], "attic": [attic], "levels": st}
    e.update(more)
    return {"buildings": {"1": e}}


class Spots(unittest.TestCase):
    def test_spacing_and_margins(self):
        self.assertEqual(R.dormer_spots(10, "hipped"), [2, 6])
        self.assertEqual(R.dormer_spots(10, "box"), [2, 6])
        for along in range(4, 30):
            for kind in R.DORMER_KINDS:
                s = R.dormer_spots(along, kind)
                wide = R.DORMER_WIDE_OF[kind]
                margin = R.DORMER_MARGIN if along >= 8 else 1
                self.assertTrue(all(margin <= a and a + wide <= along - margin for a in s), (along, kind, s))
                self.assertTrue(all(b - a > wide for a, b in zip(s, s[1:])), (along, kind, s))

    def test_a_terrace_house_gets_one(self):
        self.assertEqual(len(R.dormer_spots(4, "gabled")), 1)


class Covering(unittest.TestCase):
    def test_from_the_main_roofs_slope(self):
        self.assertEqual(R.dormer_covering("roofs_uk_01_tile_000"), "tile")
        self.assertEqual(R.dormer_covering("roofs_uk_01_slate_3"), "slate")
        self.assertEqual(R.dormer_covering("roofs_30_uk_02_pantile_brown_7"), "concrete_brown")
        self.assertEqual(R.dormer_covering("roofs_uk_01_thatch_0"), "tile")
        self.assertEqual(R.dormer_covering("roofs_01_0"), "slate")
        self.assertEqual(R.dormer_covering("roofs_02_0"), "tile")

    def test_walls(self):
        self.assertEqual(R.dormer_walls("gabled", "slate"), ("walls_house_uk_01_render_white", "walls_house_uk_dormer_slate"))
        self.assertEqual(R.dormer_walls("box", "tile"), ("walls_house_uk_01_render_white", "walls_house_uk_dormer_tile"))


class Edges(unittest.TestCase):
    def test_south_facing(self):
        front, cheeks = R.dormer_edges("S", (3, 8, 1, 2))
        self.assertEqual(front, [(3, 10, "W")])                 # the eave square's north edge
        self.assertEqual(sorted(cheeks), [(3, 8, "N"), (3, 9, "N"), (4, 8, "N"), (4, 9, "N")])

    def test_east_facing(self):
        front, cheeks = R.dormer_edges("E", (8, 3, 2, 2))
        self.assertEqual(front, [(10, 3, "N"), (10, 4, "N")])   # the eave square's west edge
        self.assertEqual(sorted(cheeks), [(8, 3, "W"), (8, 5, "W"), (9, 3, "W"), (9, 5, "W")])


class WideWindow(unittest.TestCase):
    def test_a_box_dormers_front_is_one_wide_window(self):
        e = R.dormer_window_entry("box", 2)
        self.assertEqual(e["tiles"], {"West": "fixtures_windows_uk_03_008", "North": "fixtures_windows_uk_03_009"})
        self.assertEqual(R.dormer_window_entry("box_dark", 2)["tiles"]["North"], "fixtures_windows_uk_03_013")
        self.assertEqual(R.dormer_window_entry("hipped", 2)["tiles"]["West"], "fixtures_windows_uk_03_008")
        self.assertIsNone(R.dormer_window_entry("hipped", 1))
        self.assertEqual(R.dormer_window_entry("box_lead", 2)["tiles"]["West"], "fixtures_windows_uk_03_010")
        self.assertEqual(BT._window_variant("fixtures_windows_uk_03_008"), 14)    # the wall's shape-14 cut
        self.assertEqual(BT._window_variant("fixtures_windows_uk_03_013"), 14)
        self.assertEqual(BT._window_variant("fixtures_windows_uk_03_006"), 9)


class FarCheek(unittest.TestCase):
    def test_a_north_dormers_east_cheek_is_cut(self):
        self.assertEqual(R.dormer_near_cheek("N", (3, 1, 1, 2)), [(4, 1, "N", 1), (4, 2, "N", 2)])
        self.assertEqual(R.dormer_near_cheek("W", (1, 3, 2, 1)), [(1, 4, "W", 1), (2, 4, "W", 2)])
        self.assertEqual(R.dormer_near_cheek("S", (3, 8, 1, 2)), [])
        e = R.dormer_cut_entry("walls_house_uk_dormer_slate", (4, 2, "N", 2))
        self.assertEqual(e["tiles"], {"West": "walls_house_uk_dormer_cuts_5"})
        e = R.dormer_cut_entry("walls_house_uk_02_tilehung_clay_30s", (1, 4, "W", 1))
        self.assertEqual(e["tiles"], {"North": "walls_house_uk_dormer_cuts_18"})

    def test_plan_keeps_it_out_of_the_whole_cheeks(self):
        mask = [[True] * 12 for _ in range(11)]
        p = R.roof_plan(overlay([0, 0, 12, 11, "N", "box"]), "1", 0, 0, mask)
        d = p["dormers"][0]
        self.assertEqual(len(d["cut"]), 2)
        self.assertFalse({c[:3] for c in d["cut"]} & set(d["cheeks"]))

    def test_no_small_dormer_on_a_far_eave(self):
        mask = [[True] * 12 for _ in range(11)]
        for kind in ("hipped", "gabled"):
            p = R.roof_plan(overlay([0, 0, 12, 11, "N", kind]), "1", 0, 0, mask)
            self.assertEqual(p["dormers"], [])
            self.assertEqual(p["levels"], 3)          # the attic is still there


class RoofTiles(unittest.TestCase):
    def test_small_ten_squares_on_two_floors(self):
        t = R.dormer_roof_tiles("S", "gabled", (3, 8, 2, 1))       # two wide: gabled S at 42
        self.assertEqual(t[0], {(3, 9): "roofs_dormer_uk_03_{cov}_42", (4, 9): "roofs_dormer_uk_03_{cov}_43",
                                (3, 8): "roofs_dormer_uk_03_{cov}_44", (4, 8): "roofs_dormer_uk_03_{cov}_45",
                                (3, 7): "roofs_dormer_uk_03_{cov}_46", (4, 7): "roofs_dormer_uk_03_{cov}_47"})
        self.assertEqual(t[1][(3, 9)], "roofs_dormer_uk_03_{cov}_48")
        self.assertEqual(t[1][(4, 6)], "roofs_dormer_uk_03_{cov}_55")
        t = R.dormer_roof_tiles("E", "hipped", (8, 3, 1, 2))        # two wide, east: hipped E at 14
        self.assertEqual(t[0][(9, 3)], "roofs_dormer_uk_03_{cov}_14")
        self.assertEqual(t[1][(6, 4)], "roofs_dormer_uk_03_{cov}_27")
        t = R.dormer_roof_tiles("S", "hipped", (5, 8, 1, 1))        # one wide: hipped S at 28
        self.assertEqual(t[0][(5, 9)], "roofs_dormer_uk_03_{cov}_28")
        self.assertEqual(t[1][(5, 6)], "roofs_dormer_uk_03_{cov}_34")

    def test_box_fascias_on_its_front_and_side(self):
        t = R.dormer_roof_tiles("S", "box", (2, 8, 2, 2))[1]
        self.assertEqual(t[(2, 8)], "roofs_dormer_uk_01_flat_0")
        self.assertEqual(t[(3, 8)], "roofs_dormer_uk_01_flat_2")     # east side
        self.assertEqual(t[(2, 9)], "roofs_dormer_uk_01_flat_1")     # front
        self.assertEqual(t[(3, 9)], "roofs_dormer_uk_01_flat_3")
        t = R.dormer_roof_tiles("N", "box_dark", (2, 1, 2, 2))[1]        # its south side meets the roof
        self.assertEqual(t[(3, 2)], "roofs_dormer_uk_01_flat_6")


class RoofPlan(unittest.TestCase):
    def plan(self, kind, side="S"):
        mask = [[True] * 12 for _ in range(11)]
        return R.roof_plan(overlay([0, 0, 12, 11, side, kind]), "1", 0, 0, mask)

    def test_small_dormers_on_the_south_eave(self):
        p = self.plan("hipped")
        ds = p["dormers"]
        self.assertEqual([d["pocket"] for d in ds], [(3, 8, 2, 1), (7, 8, 2, 1)])
        self.assertTrue(all(d["kind"] == "hipped" and d["level"] == 2 for d in ds))
        # a Dormer piece over each pocket (one row, by the attic wall), a depth-Two slope in front
        dp = [q for q in p["pieces"][2] if q[0] == "DormerS"]
        self.assertEqual(len(dp), 2)
        self.assertIn(("SlopeS", "Two"), {(q[0], q[1]) for q in p["pieces"][2] if q[3] == (3, 9, 2, 2)})
        self.assertEqual(p["painted"][2][(3, 9)], "roofs_dormer_uk_03_{cov}_0")
        self.assertEqual(p["painted"][3][(4, 6)], "roofs_dormer_uk_03_{cov}_13")
        self.assertTrue(p["level_masks"][2][8][3] and p["level_masks"][2][8][4])
        self.assertFalse(p["level_masks"][2][9][3])
        self.assertEqual(p["dormer_eaves"][0]["spots"], [3, 7])

    def test_old_attics_still_box_dormers(self):
        mask = [[True] * 12 for _ in range(11)]
        p = R.roof_plan(overlay([0, 0, 12, 11, "S"]), "1", 0, 0, mask)
        self.assertTrue(p["dormers"] and all(d["kind"] == "box" and d["pocket"][2] == 2 for d in p["dormers"]))

    def test_rooflights_on_a_narrow_house(self):
        mask = [[True] * 12 for _ in range(7)]
        ov = {"buildings": {"1": {"roof": [[0, 0, 12, 7, "WE", 2]], "levels": 2, "rooflights": True}}}
        p = R.roof_plan(ov, "1", 0, 0, mask)
        tiles = [t for lv in p["painted"].values() for t in lv.values()]
        self.assertTrue(tiles and all(t.startswith("roofs_rooflight_uk_01_") for t in tiles))
        self.assertEqual(p["dormers"], [])


class Tbx(unittest.TestCase):
    def test_render_writes_walls_window_and_roof_tiles(self):
        from knoxbuild.tbx import render_tbx
        from knoxbuild import rooms_uk  # noqa: F401  (registers the UK kinds)
        p = RoofPlan().plan("hipped")
        from knoxbuild.layout import build_building
        import inspect
        kw = {}
        if "mask" in inspect.signature(build_building).parameters:
            kw["mask"] = [[1 if v else 0 for v in row] for row in p["level_masks"][0]]
        b = build_building(12, 11, levels=p["levels"], seed=3, **kw)
        b.stepped = True
        text = render_tbx(b, "t", roof_plan=p)
        walls = re.findall(r'<object type="wall"[^>]*EndPost="1"[^>]*/>', text)
        # (set over the windows below, as many as stand clear of each other: at least one)
        self.assertGreaterEqual(len(walls), 3)                 # a dormer: two cheek edges, its front
        wins = re.findall(r'<object type="window"[^>]*CurtainsTile="0"[^>]*/>', text)
        dormers = len(re.findall(r'RoofType="DormerS"', text))
        self.assertEqual(len(walls) - 2 * dormers, len(wins))  # a window on each front square, no curtains
        self.assertIn("roofs_dormer_uk_03_", text)
        self.assertNotIn("{cov}", text)


class Resite(unittest.TestCase):
    def test_dormers_move_over_the_windows_below(self):
        from knoxbuild import tbx as T
        p = RoofPlan().plan("hipped")

        class St:
            def __init__(self, grid, windows=()):
                self.grid, self.windows, self.doors, self.furniture = grid, list(windows), [], []
        grid2 = [[1 if v else 0 for v in row] for row in p["level_masks"][2]]
        # the storey below: windows on squares 1 and 6-7 of the south wall (y = 11)
        below = St([[1] * 12 for _ in range(11)], [(1, 11, "N"), (6, 11, "N"), (7, 11, "N")])
        storeys = [St([[1] * 12 for _ in range(11)]), below, St(grid2)]
        planned = {k: list(v) for k, v in p["pieces"].items()}
        new = T._resite_dormers(storeys, planned, p)
        # a pair (6, 7) has a two-square dormer over it, the single window at 1 one of its own (a
        # square from the gable is enough: fixes 2026-11-16)
        self.assertEqual(sorted(d["pocket"] for d in new["dormers"]), [(1, 8, 1, 1), (6, 8, 2, 1)])
        self.assertTrue(storeys[2].grid[8][6] and storeys[2].grid[8][7])
        self.assertFalse(storeys[2].grid[8][3])                # the old pockets gone
        self.assertEqual(len([q for q in planned[2] if q[0] == "DormerS"]), 2)
        self.assertIn((6, 9), new["painted"][2])
        self.assertNotIn((3, 9), new["painted"][2])

    def test_a_piece_half_in_an_old_pocket_goes_whole(self):
        # Odiham block 600 (2026-11-29): a sofa whose corner was in the room and other end in the
        # old pocket hung outside
        from knoxbuild import tbx as T
        p = RoofPlan().plan("hipped")

        class St:
            def __init__(self, grid, windows=()):
                self.grid, self.windows, self.doors, self.furniture = grid, list(windows), [], []
        grid2 = [[1 if v else 0 for v in row] for row in p["level_masks"][2]]
        below = St([[1] * 12 for _ in range(11)], [(1, 11, "N"), (6, 11, "N"), (7, 11, "N")])
        storeys = [St([[1] * 12 for _ in range(11)]), below, St(grid2)]
        top = storeys[2]
        half, inside = ("sofa", 3, 7, "W"), ("sofa", 3, 2, "W")     # two squares, down the map
        top.furniture = [half, inside]
        T._resite_dormers(storeys, {k: list(v) for k, v in p["pieces"].items()}, p)
        self.assertFalse(top.grid[8][3])
        self.assertEqual(top.furniture, [inside])


class OverWindows(unittest.TestCase):
    def spots(self, ts, length=16, dkind="hipped", side="S"):
        from knoxbuild import tbx as T

        class St:
            def __init__(self, w):
                self.windows = w
        bx, by = 2, 10
        wins = [(bx + t, by + 3, "N") for t in ts]
        ev = {"level": 2, "strip": (bx, by, length, 3), "side": side, "along_ns": False, "dkind": dkind,
              "spots": []}
        return T._dormer_spots_over([St([]), St(wins), St([])], ev)

    def test_one_square_over_a_single_window_two_over_a_pair(self):
        self.assertEqual(self.spots([3, 7, 8, 12]), [(3, 1), (7, 2), (12, 1)])

    def test_mirror_symmetric_on_a_bay_pitch(self):
        got = self.spots([2, 5, 8, 11, 14])
        self.assertEqual([s for s, _w in got], [2, 5, 8, 11, 14])  # a square from the gable will do
        got = self.spots([3, 6, 9, 12])
        mid = (3 + 12 + 1) / 2
        self.assertEqual(sorted(2 * mid - (s + w) for s, w in got), sorted(s for s, _w in got))

    def test_a_mirrored_pair_goes_together(self):
        # (fixes 2026-11-16) the showcase's Georgian dormer house: four windows over a 10-wide
        # front, the outer ones' dormers there (not left in the gable's margin); (SR1 2026-11-17)
        # small dormers two squares apart (the user: "dormers are a bit too close"), so not the
        # middle two as well
        self.assertEqual(self.spots([2, 4, 6, 8], length=10), [(2, 1), (8, 1)])
        # a window at the very corner has no room for one: its mirror loses its dormer too
        self.assertEqual(self.spots([0, 4, 8, 12], length=13), [(4, 1), (8, 1)])

    def test_a_box_stays_two_wide(self):
        self.assertTrue(all(w == 2 for _s, w in self.spots([4, 9], dkind="box")))


class RearLid(unittest.TestCase):
    def test_a_lid_behind_a_low_ridge_shows(self):
        self.assertTrue(R.rear_lid_hidden(11, 2))        # an 11-across attic's ridge hides it
        self.assertFalse(R.rear_lid_hidden(17, 2))       # a wide 30-degree one does not


class Post(unittest.TestCase):
    def test_a_dormer_walls_corner_post_is_its_own(self):
        text = """<?xml version="1.0" encoding="UTF-8"?>
<building version="3" width="3" height="3" ExteriorWall="1" ExteriorWallTrim="0" Door="0" DoorFrame="0" Window="0" Curtains="0" Shutters="0" Stairs="0" RoofCap="0" RoofSlope="0" RoofTop="0" GrimeWall="0">
 <tile_entry category="exterior_walls"><tile enum="West" tile="house_W"/><tile enum="North" tile="house_N"/><tile enum="SouthEast" tile="house_SE"/></tile_entry>
 <tile_entry category="exterior_walls"><tile enum="West" tile="dormer_W"/><tile enum="North" tile="dormer_N"/><tile enum="SouthEast" tile="dormer_SE"/></tile_entry>
 <room Name="r" InternalName="r" Color="0 0 0" InteriorWall="0" InteriorWallTrim="0" Floor="0" Ceiling="0"/>
 <floor>
  <object type="wall" length="1" InteriorTile="0" ExteriorTrim="0" InteriorTrim="0" x="1" y="0" dir="N" Tile="2" EndPost="1"/>
  <object type="wall" length="1" InteriorTile="0" ExteriorTrim="0" InteriorTrim="0" x="0" y="1" dir="W" Tile="2" EndPost="1"/>
  <rooms>
1,0,0
0,0,0
0,0,0
</rooms>
 </floor>
</building>
"""
        b = BT.parse_tbx(text)
        t = BT.level_tiles(b, 0)
        self.assertIn("dormer_SE", t[(1, 1)])


if __name__ == "__main__":
    unittest.main()
