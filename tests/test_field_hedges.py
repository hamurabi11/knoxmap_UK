"""KnoxMap UK field hedges (Building_types/src/ground/hedgerows.py, source=hedgerows) as Build
lays them: the countryside hedge pieces, rounded where a run stops, the angled pieces a and b in
turn, and the gateways file's stiles and gates in the line."""
import json
import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np

from knoxbuild import fences_uk as F


def build(lines, gateways=(), uk=True):
    """{(x, y): [tile, ...]} Build lays for these hedgerows lines ((style, tile points))."""
    with TemporaryDirectory() as d:
        bdir = os.path.join(d, "buildings")
        os.mkdir(bdir)
        feats = [{"type": "Feature", "properties": {"barrier": "hedge", "knox_style": st, "source": "hedgerows",
                                                    "tiles": pts},
                  "geometry": {"type": "LineString", "coordinates": [[x, y] for x, y in pts]}} for st, pts in lines]
        files = {"map_fences.geojson": {"type": "FeatureCollection", "features": feats},
                 "map_field_gateways.json": list(gateways)}
        if uk:
            files["regional.json"] = {}
        for fn, obj in files.items():
            with open(os.path.join(d, fn), "w", encoding="utf-8") as f:
                json.dump(obj, f)
        proj = SimpleNamespace(width=24, height=24, to_px=lambda lat, lon: (lon, lat))
        placements, _n = F.build_fences(d, "map", proj, np.zeros((24, 24), bool), None, bdir)
        out = {}
        for pl in placements:
            root = ElementTree.parse(os.path.join(d, pl.tbx_path))
            names = [f.find("entry/tile").get("name") for f in root.findall(".//furniture")]
            for obj in root.findall(".//floor/object"):
                out.setdefault((pl.tile_x + int(obj.get("x")), pl.tile_y + int(obj.get("y"))), []).append(
                    names[int(obj.get("FurnitureTiles"))])
        return out


def piece(style, key):
    return F.STYLES[style][key]


class StraightRuns(unittest.TestCase):
    def test_a_run_is_rounded_at_both_ends_and_has_no_post(self):
        got = build([("field_tall", [[2, 6], [10, 6]])])
        self.assertEqual(got[(2, 6)], [piece("field_tall", "north_start")])
        self.assertEqual(got[(9, 6)], [piece("field_tall", "north_end")])
        self.assertIn(got[(5, 6)][0], (piece("field_tall", "north1"), piece("field_tall", "north2")))
        self.assertNotIn((10, 6), got)                                    # no post past the end

    def test_a_corner_is_not_an_end(self):
        got = build([("field_low", [[2, 6], [8, 6], [8, 12]])])
        self.assertIn(got[(7, 6)][0], (piece("field_low", "north1"), piece("field_low", "north2")))
        self.assertIn(got[(8, 6)][0], (piece("field_low", "west1"), piece("field_low", "west2")))
        self.assertEqual(got[(8, 11)], [piece("field_low", "west_end")])

    def test_every_style_has_its_pieces_and_is_a_field_boundary(self):
        for st in F.HEDGE_STYLES:
            self.assertEqual(set(F.STYLES[st]), set(F.HEDGE_PIECES))
            self.assertEqual(F.UK_WAY_FOR[st], "field")
            self.assertIn(F.VANILLA_FOR[st], F.STYLES)
            self.assertIn(F.HEDGE_DIAG_FOR[st], F.HEDGE_DIAG_STYLES)


class Gateways(unittest.TestCase):
    def test_the_gateways_file_puts_a_stile_in_the_hedge(self):
        got = build([("field_tall", [[2, 6], [12, 6]])], [{"x": 7, "y": 6, "side": "S", "edge": "N", "kind": "stile"}])
        self.assertEqual(got[(7, 6)], [F.UK_WAYS["stile"][1]])
        # the hedge rounded off either side, so it does not hide the stile
        self.assertEqual(got[(6, 6)], [piece("field_tall", "north_end")])
        self.assertEqual(got[(8, 6)], [piece("field_tall", "north_start")])

    def test_a_track_gate_spans_its_squares(self):
        got = build([("field_low", [[3, 2], [3, 14]])], [{"x": 3, "y": y, "side": "E", "edge": "W", "kind": "metal_gate"} for y in (7, 8)])
        self.assertEqual(got[(3, 7)], [F.UK_WAYS["metal_gate"][0]])
        self.assertEqual(got[(3, 8)], [F.UK_WAYS["metal_gate"][0]])

    def test_a_footpath_crossing_leaves_no_hole_of_its_own(self):
        # OSM's paths through boundaries make holes in other fences; a field hedge's ways
        # through are hedgerows.py's (its gateways file) alone.
        got = build([("field_tall", [[2, 6], [12, 6]])])
        self.assertEqual(sorted(x for (x, y) in got if y == 6), list(range(2, 12)))


    def test_a_lone_gate_stands_only_with_the_boundary_near_both_sides(self):
        # a track's gate between its blended edges: hedgerows.py lays no hedge there (the user's
        # rule of 2026-11-03, fences_uk._field_gate_rows)
        gate = [{"x": 9, "y": 6, "side": "S", "edge": "N", "kind": "metal_gate_open"}]
        got = build([("field_low", [[2, 6], [8, 6]]), ("field_low", [[11, 6], [16, 6]])], gate)
        self.assertEqual(got[(9, 6)], [F.UK_WAYS["metal_gate_open"][1]])
        self.assertNotIn((9, 6), build([("field_low", [[2, 6], [5, 6]])], gate))

    def test_a_gate_at_a_runs_end_stands_open(self):
        got = build([("field_low", [[3, 2], [3, 8]])], [{"x": 3, "y": 7, "side": "E", "edge": "W", "kind": "metal_gate"}])
        self.assertNotIn((3, 7), got)                   # nothing for it to hang on at one end (2026-11-03)

    def test_a_field_hedge_never_stands_on_the_street_build_has(self):
        nogo = np.zeros((24, 24), bool)
        nogo[6, 5:8] = True
        pieces = F._hedge_clear([(2, 6), (12, 6)], nogo)
        self.assertEqual(pieces, [[(2, 6), (5, 6)], [(8, 6), (12, 6)]])
        diag = F._hedge_clear([(2, 2), (10, 10)], nogo)
        self.assertTrue(all(len(p) >= 2 for p in diag))


class AngledRuns(unittest.TestCase):
    def test_45_degree_hedge_alternates_a_and_b_over_its_invisible_staircase(self):
        got = build([("field_tall", [[2, 2], [10, 10]])])
        pics = [t for tiles in got.values() for t in tiles
                if t.startswith(F.HEDGE_DIAG_SHEET) and not F.is_invisible(t)]
        self.assertGreaterEqual(len(pics), 6)
        blocks = {int(t.rsplit("_", 1)[1]) // F.DIAG_SLOTS for t in pics}
        self.assertEqual(blocks, {0, 1})                                  # field_tall a and b
        self.assertTrue(any(F.is_invisible(t) for tiles in got.values() for t in tiles))

    def test_a_45_degree_stock_fence_uses_its_angled_pieces_a_b_square_by_square(self):
        got = build([("stock", [[2, 2], [10, 10]])])
        pics = [t for tiles in got.values() for t in tiles if t.startswith(F.STOCK_DIAG_SHEET) and not F.is_invisible(t)]
        self.assertGreaterEqual(len(pics), 6)
        self.assertEqual({int(t.rsplit("_", 1)[1]) // F.DIAG_SLOTS for t in pics}, {0, 1})
        self.assertFalse(any(t.startswith("countryside_furniture_uk_01_") for tiles in got.values() for t in tiles))

    # _field_gate_rows looks for the boundary in a straight line at both ends, which a staircase
    # never has, so the gate stands open (FIELD-1)
    @unittest.expectedFailure
    def test_a_gateway_on_an_angled_stock_fence_keeps_its_gate_in_a_gap(self):
        plain = build([("stock", [[2, 2], [10, 10]])])
        sq = next(k for k, ts in sorted(plain.items()) if any(F.is_invisible(t) for t in ts) and k[0] >= 5)
        side = "W" if any(F.is_invisible(t) and int(t.rsplit("_", 1)[1]) % 24 == 16 for t in plain[sq]) else "N"
        got = build([("stock", [[2, 2], [10, 10]])], [{"x": sq[0], "y": sq[1], "side": "E", "edge": side, "kind": "metal_gate"}])
        self.assertEqual(got[sq], [F.UK_WAYS["metal_gate"][0 if side == "W" else 1]])

    def test_holly_uses_the_tall_hedges_angled_pieces(self):
        self.assertTrue(F._diag_tile("holly", 3).startswith(F.HEDGE_DIAG_SHEET + "_"))
        self.assertEqual(F._diag_tile("field_low", 3, 1), f"{F.HEDGE_DIAG_SHEET}_{3 * 24 + 3}")


if __name__ == "__main__":
    unittest.main()
