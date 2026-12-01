import json
import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np

from knoxbuild.fences_uk import (STYLES, TALLER, build_fences, height_m,
                              style_for)



def _enter(case, cm):
    """TestCase.enterContext for Python 3.10 (it is 3.11+): enter, exit at cleanup."""
    value = cm.__enter__()
    case.addCleanup(cm.__exit__, None, None, None)
    return value

class FenceCollisionTests(unittest.TestCase):
    def test_mapped_fence_is_cut_around_building_footprint(self):
        with TemporaryDirectory() as directory:
            bdir = os.path.join(directory, "buildings")
            os.mkdir(bdir)
            occupied = np.zeros((16, 16), dtype=bool)
            occupied[5:8, 5:7] = True
            projection = SimpleNamespace(width=16, height=16,
                                         to_px=lambda lat, lon: (lon, lat))

            placements, count = build_fences(
                directory, "map", projection, occupied, None, bdir,
                extra=[([(2, 6), (10, 6)], "short_wooden", [])])

            self.assertTrue(placements)
            placed = set()
            for placement in placements:
                root = ElementTree.parse(os.path.join(directory, placement.tbx_path))
                for obj in root.findall(".//floor/object"):
                    x = placement.tile_x + int(obj.get("x"))
                    y = placement.tile_y + int(obj.get("y"))
                    placed.add((x, y))
            self.assertEqual(len(placed), count)
            self.assertFalse(any(occupied[y, x] for x, y in placed))


class FenceHeights(unittest.TestCase):
    """The game has a short and a tall version of most of its fences and OSM
    says which: metal bars two metres tall came out as the waist-high railing
    because a fence's height was never read."""

    def test_metal_bars_are_tall_when_the_mapper_says_they_are(self):
        self.assertEqual(style_for({"barrier": "fence", "fence_type": "metal_bars",
                                    "height": "2"}, None), "tall_metal")
        self.assertEqual(style_for({"barrier": "fence", "fence_type": "metal_bars",
                                    "height": "1"}, None), "black_metal")
        # Said nothing: as it always was.
        self.assertEqual(style_for({"barrier": "fence",
                                    "fence_type": "metal_bars"}, None), "black_metal")

    def test_the_other_fences_follow_their_height_too(self):
        for kind, tall, short in (("chain_link", "tall_chainlink", "short_chainlink"),
                                  ("wood", "tall_wooden", "short_wooden"),
                                  ("picket", "white_picket", "short_picket")):
            with self.subTest(kind=kind):
                self.assertEqual(style_for({"fence_type": kind, "height": "2.0"},
                                           "residential"), tall)
                self.assertEqual(style_for({"fence_type": kind, "height": "0.9"},
                                           "residential"), short)

    def test_a_height_is_read_however_it_was_written(self):
        self.assertAlmostEqual(height_m({"height": "2"}), 2.0)
        self.assertAlmostEqual(height_m({"height": "1.5 m"}), 1.5)
        self.assertAlmostEqual(height_m({"height": "1,8m"}), 1.8)
        self.assertAlmostEqual(height_m({"height": "6'"}), 1.8288, places=3)
        for bad in ("", "tall", "0.05", "40"):
            self.assertIsNone(height_m({"height": bad}), bad)

    def test_every_style_named_by_the_height_rule_is_a_fence_we_have(self):
        for short, (tall, _at) in TALLER.items():
            self.assertIn(short, STYLES)
            self.assertIn(tall, STYLES)


class WaysThroughAFence(unittest.TestCase):
    """A mapper draws the fence as one line and the gate as a node on it, or
    runs a footpath through it. Built from the line alone the fence walls off
    the way in."""

    def fence(self, openings, tags=None):
        directory = _enter(self, TemporaryDirectory())
        bdir = os.path.join(directory, "buildings")
        os.mkdir(bdir)
        with open(os.path.join(directory, "map_fences.geojson"), "w") as f:
            json.dump({"features": [{
                "type": "Feature",
                "properties": tags or {"barrier": "fence", "fence_type": "wood",
                                       "height": "1.0"},
                "geometry": {"type": "LineString",
                             "coordinates": [[2, 6], [13, 6]]}}]}, f)
        with open(os.path.join(directory, "map_fence_openings.geojson"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": openings}, f)
        projection = SimpleNamespace(width=16, height=16,
                                     to_px=lambda lat, lon: (lon, lat))
        placements, _count = build_fences(
            directory, "map", projection, np.zeros((16, 16), dtype=bool),
            None, bdir)
        out = {}
        for placement in placements:
            root = ElementTree.parse(os.path.join(directory, placement.tbx_path))
            names = [f.find("entry/tile").get("name")
                     for f in root.findall(".//furniture")]
            for obj in root.findall(".//floor/object"):
                out[(placement.tile_x + int(obj.get("x")),
                     placement.tile_y + int(obj.get("y")))] =                     names[int(obj.get("FurnitureTiles"))]
        return out

    def test_a_gate_node_hangs_a_gate_and_the_fence_carries_on(self):
        built = self.fence([{"type": "Feature", "properties": {"opening": "gate"},
                             "geometry": {"type": "Point", "coordinates": [7, 6]}}])
        gates = [x for (x, y), tile in built.items()
                 if tile.startswith("fixtures_doors_fences")]
        self.assertEqual(len(gates), 1, "one gate, not a gateway")
        self.assertLessEqual(abs(gates[0] - 7), 1)
        # ...and the fence either side of it is still there.
        self.assertIn((3, 6), built)
        self.assertIn((11, 6), built)

    def test_a_footpath_through_a_fence_leaves_a_hole(self):
        built = self.fence([{"type": "Feature", "properties": {"opening": "path"},
                             "geometry": {"type": "LineString",
                                          "coordinates": [[10, 2], [10, 11]]}}])
        self.assertNotIn((10, 6), built)
        self.assertIn((4, 6), built)

    def test_a_fence_with_no_gate_tile_gets_a_hole_instead(self):
        built = self.fence(
            [{"type": "Feature", "properties": {"opening": "gate"},
              "geometry": {"type": "Point", "coordinates": [7, 6]}}],
            tags={"barrier": "wall"})          # concrete: the game has no gate
        self.assertNotIn((7, 6), built)
        self.assertIn((4, 6), built)

    def test_nothing_changes_where_no_openings_were_mapped(self):
        built = self.fence([])
        # Eleven tiles of fence from x=2 to x=12, and the post it ends on.
        self.assertEqual(sorted(x for (x, y) in built if y == 6), list(range(2, 14)))



class UKWaysThrough(unittest.TestCase):
    """A UK map's OSM gate, stile or kissing gate suits the boundary it is in."""

    def test_by_boundary(self):
        from knoxbuild.fences_uk import GATES, UK_WAYS, _uk_way
        hedge = {(5, y): {"W": ("hedge_low", False)} for y in (4, 5, 6)}
        x, y = 5, 5
        gate = _uk_way("gate", "hedge_low", x, y, "W", hedge)
        self.assertIn(gate, (UK_WAYS["gate"][0], UK_WAYS["metal_gate"][0]))       # ours, in a hedge
        self.assertEqual(_uk_way("stile", "hedge_low", x, y, "W", hedge), UK_WAYS["stile"][0])
        lone = {(5, 5): {"W": ("hedge_low", False)}}
        self.assertIsNone(_uk_way("gate", "hedge_low", 5, 5, "W", lone))           # not at a loose end
        self.assertIsNone(_uk_way("gate", "uk_brick_low", 5, 5, "W", lone))        # no gate on a stub of wall alone
        wall_end = {(5, y): {"W": ("uk_brick_low", False)} for y in (4, 5)}
        self.assertEqual(_uk_way("gate", "uk_brick_low", 5, 5, "W", wall_end), GATES["black_metal"][0])   # an iron gate at a wall's end
        hedge_end = {(5, y): {"W": ("hedge_low", False)} for y in (4, 5)}
        self.assertIsNone(_uk_way("gate", "hedge_low", 5, 5, "W", hedge_end))     # a field gate: the hedge both sides
        self.assertIsNone(_uk_way("stile", "uk_brick_low", 5, 5, "W", lone))       # no stile in a garden wall
        self.assertIsNone(_uk_way("gate", "tall_concrete", 5, 5, "W", lone))       # nothing that suits: the line stays whole


class WhoseFenceItIs(unittest.TestCase):
    """A yard fence is this program's guess; a mapped or drawn one is not.

    Reported in #bug-reports: the fences put round back yards were laid over
    the fences in OpenStreetMap and over hedges drawn in the editor, because
    the made-up ones were built last and the last one to claim an edge kept
    it.
    """

    def built(self, mapped, yard):
        directory = _enter(self, TemporaryDirectory())          # enterContext is Python 3.11
        bdir = os.path.join(directory, "buildings")
        os.mkdir(bdir)
        with open(os.path.join(directory, "map_fences.geojson"), "w") as f:
            json.dump({"features": [{
                "type": "Feature",
                "properties": {"barrier": "hedge"},
                "geometry": {"type": "LineString", "coordinates": mapped}}]}, f)
        projection = SimpleNamespace(width=16, height=16,
                                     to_px=lambda lat, lon: (lon, lat))
        placements, count = build_fences(
            directory, "map", projection, np.zeros((16, 16), dtype=bool),
            None, bdir, extra=[(yard, "white_picket", [])])
        tiles = {}
        for placement in placements:
            root = ElementTree.parse(os.path.join(directory, placement.tbx_path))
            names = [f.find("entry/tile").get("name")
                     for f in root.findall(".//furniture")]
            for obj in root.findall(".//floor/object"):
                tiles[(placement.tile_x + int(obj.get("x")),
                       placement.tile_y + int(obj.get("y")))] = \
                    names[int(obj.get("FurnitureTiles"))]
        return tiles, count

    def test_a_yard_fence_that_crosses_a_mapped_one_is_not_built(self):
        # The hedge runs across where the yard fence would go.
        tiles, count = self.built(mapped=[[2, 8], [12, 8]],
                                  yard=[(6, 4), (6, 12)])
        self.assertTrue(count, "the hedge itself should still be there")
        # Nothing of the yard fence: no tile of it above or below the hedge.
        self.assertNotIn((6, 5), tiles)
        self.assertNotIn((6, 11), tiles)

    def test_one_that_keeps_out_of_the_way_is_built_as_before(self):
        tiles, _count = self.built(mapped=[[2, 2], [12, 2]],
                                   yard=[(6, 8), (12, 8)])
        self.assertTrue(any(y >= 7 for _x, y in tiles),
                        "the yard fence should still be built")



class UKFences(unittest.TestCase):
    """KnoxMap UK's English fences (asset_creator uk_fences.py, LOG 2026-10-28 #R3)."""

    def test_vanilla_garden_fences_become_ours_and_the_field_fence_stays(self):
        from knoxbuild.fences_uk import uk_fence
        got = {uk_fence("tall_wooden", [(x, 3)]) for x in range(20)}
        self.assertEqual(got, {"uk_closeboard", "uk_lap"})                # a street gets both
        self.assertEqual(uk_fence("white_picket", [(4, 4)]), "uk_picket")
        self.assertEqual(uk_fence("short_wooden", [(4, 4)]), "short_wooden")
        self.assertEqual(uk_fence("uk_brick_low", [(4, 4)]), "uk_brick_low")

    def test_each_has_pieces_a_gate_and_a_vanilla_stand_in(self):
        from knoxbuild.fences_uk import UK_GATES, VANILLA_FOR, GATES
        for st in ("uk_closeboard", "uk_lap", "uk_picket", "uk_closeboard_low"):
            self.assertTrue(all(v.startswith("fences_uk_01_") for v in STYLES[st].values()))
            self.assertIn(UK_GATES[st], GATES)
            self.assertIn(VANILLA_FOR[st], STYLES)

    def test_the_angled_sheets_order_is_the_packs(self):
        import re
        from knoxbuild.fences_uk import DIAG_STYLES
        here = os.path.dirname(os.path.abspath(__file__))
        src = os.path.normpath(os.path.join(here, "..", "..", "..", "asset_creator", "Tile_creator", "src"))
        if not os.path.isdir(src):
            self.skipTest("no asset_creator beside this checkout")
        text = open(os.path.join(src, "diag_walls.py"), encoding="utf-8").read()
        order = re.findall(r'"([a-z_]+)"', text[text.index("STYLE_ORDER = ["):text.index("]", text.index("STYLE_ORDER = ["))])
        self.assertEqual(order, DIAG_STYLES)


class RailingFronts(unittest.TestCase):
    """An old town house's front: railings on a brick dwarf wall (walls_garden_uk_02, uk_railings.py;
    Church Street, Alton, 2026-11-16)."""

    def test_pieces_gate_and_stand_ins(self):
        from knoxbuild.fences_uk import GATES, UK_GATES, UK_WAY_FOR, VANILLA_FOR
        self.assertTrue(all(v.startswith("walls_garden_uk_02_") for v in STYLES["uk_brick_railing"].values()))
        self.assertEqual(STYLES["uk_brick_railing"]["post"], "walls_garden_uk_02_5")     # the pier
        self.assertEqual(GATES[UK_GATES["uk_brick_railing"]], ("walls_garden_uk_02_8", "walls_garden_uk_02_9"))
        self.assertEqual(UK_WAY_FOR["uk_brick_railing"], UK_GATES["uk_brick_railing"])
        self.assertEqual(VANILLA_FOR["uk_brick_railing"], "black_metal")

    def test_an_osm_gate_in_railings_is_the_railing_gate(self):
        from knoxbuild.fences_uk import _uk_way
        run = {(5, y): {"N": ("uk_brick_railing", False)} for y in (5,)}
        run.update({(x, 5): {"N": ("uk_brick_railing", False)} for x in (4, 5, 6)})
        self.assertEqual(_uk_way("gate", "uk_brick_railing", 5, 5, "N", run), "walls_garden_uk_02_9")

    def test_an_angled_run_is_the_low_brick_wall(self):
        from knoxbuild.fences_uk import ANGLED, _diag_tile
        self.assertIn("uk_brick_railing", ANGLED)
        for slot in (0, 5, 16, 18):
            self.assertEqual(_diag_tile("uk_brick_railing", slot), _diag_tile("uk_brick_low", slot))

    def test_a_gate_between_two_piers(self):
        from knoxbuild.fronts_uk import pier_tile       # (some have a stone ball or a lion)
        directory = _enter(self, TemporaryDirectory())
        bdir = os.path.join(directory, "buildings")
        os.mkdir(bdir)
        open(os.path.join(directory, "regional.json"), "w").write("{}")          # a UK map
        with open(os.path.join(directory, "map_fences.geojson"), "w") as f:
            json.dump({"features": [{"type": "Feature", "properties": {
                "knox_style": "uk_brick_railing", "source": "plots", "tiles": [[2, 8], [12, 8]]},
                "geometry": {"type": "LineString", "coordinates": [[2, 8], [12, 8]]}}]}, f)
        with open(os.path.join(directory, "map_fence_openings.geojson"), "w") as f:
            json.dump({"features": [{"type": "Feature", "properties": {"barrier": "gate"},
                                     "geometry": {"type": "Point", "coordinates": [7.5, 8.0]}}]}, f)
        projection = SimpleNamespace(width=16, height=16, to_px=lambda lat, lon: (lon, lat))
        placements, _n = build_fences(directory, "map", projection, np.zeros((16, 16), dtype=bool), None, bdir)
        tiles = {}
        for placement in placements:
            root = ElementTree.parse(os.path.join(directory, placement.tbx_path))
            names = [f.find("entry/tile").get("name") for f in root.findall(".//furniture")]
            for obj in root.findall(".//floor/object"):
                tiles.setdefault((placement.tile_x + int(obj.get("x")), placement.tile_y + int(obj.get("y"))),
                                 set()).add(names[int(obj.get("FurnitureTiles"))])
        self.assertEqual(tiles[(7, 8)], {"walls_garden_uk_02_9", pier_tile(7, 8, False)})   # the gate, a pier
        self.assertIn(pier_tile(7, 8, False), tiles[(8, 8)])                               # the other pier
        self.assertEqual(tiles[(12, 8)], {"walls_garden_uk_02_5"})                         # the run's end


if __name__ == "__main__":
    unittest.main()