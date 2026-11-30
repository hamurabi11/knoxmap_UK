"""KnoxMap UK garages package (2026-11-17): domestic garages and lock-up rows - export_regional's
lookup (uk_lockups, lockup_entry, lockup_wall), Build's bays and doors (regional_uk.lockup_layout,
lockup_roof, lay_lockups), the palette's lock-up styles and their door kits, the new art
(garage_doors_uk_02's lock-up blocks, walls_house_uk_02_concrete_panel_garage). Run from Knoxmap:

    python -m unittest tests.test_garages_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import csv
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
sys.path[:0] = [PKG, os.path.join(MAPPING, "Building_types", "src"),
                os.path.join(MAPPING, "Building_types", "src", "regional")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(MAPPING, "Building_types", "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")


def overlay(lock):
    return {"buildings": {"1": {"lockup": lock}}}


ROW = {"kit": "brick_red_50s", "doors": {"updown_galv": 1.0}, "row": True, "roof": "flat"}
ONE = dict(ROW, row=False)


def full(w, h):
    return [[1] * w for _ in range(h)]


def ring(w, h, side):
    """The squares just outside one side of a w x h box (two deep)."""
    if side == "S":
        return [[x, y] for x in range(-1, w + 1) for y in (h, h + 1)]
    if side == "N":
        return [[x, y] for x in range(-1, w + 1) for y in (-1, -2)]
    if side == "E":
        return [[x, y] for y in range(-1, h + 1) for x in (w, w + 1)]
    return [[x, y] for y in range(-1, h + 1) for x in (-1, -2)]


class Lookup(unittest.TestCase):
    def test_roof_by_height(self):
        self.assertEqual(X.lockup_entry("garage", 6, 3, {"height_m": "2.6", "roof_shape": "complex"}, "red")
                         ["lockup"]["roof"], "flat")
        self.assertEqual(X.lockup_entry("garage", 6, 3, None, "red")["lockup"]["roof"], "flat")
        self.assertEqual(X.lockup_entry("garage", 6, 3, {"height_m": "4.6", "roof_shape": "flat"}, "red")
                         ["lockup"]["roof"], "flat")
        self.assertEqual(X.lockup_entry("garage", 6, 3, {"height_m": "4.6", "roof_shape": "gable"}, "red")
                         ["lockup"]["roof"], "pitched")
        self.assertEqual(X.lockup_entry("garage", 6, 3, {"height_m": "5.0", "roof_shape": "no_building"}, "red")
                         ["lockup"]["roof"], "flat")
        self.assertEqual(X.lockup_entry("garages", 17, 5, {"height_m": "3.9", "roof_shape": "complex"}, "red")
                         ["lockup"]["roof"], "flat")                   # a "complex" reading: trees, the house beside
        self.assertEqual(X.lockup_entry("garages", 53, 6, {"height_m": "4.7", "roof_shape": "complex"}, "red")
                         ["lockup"]["roof"], "flat")                   # ...a row: never by it
        self.assertEqual(X.lockup_entry("garages", 53, 6, {"height_m": "4.7", "roof_shape": "gable"}, "red")
                         ["lockup"]["roof"], "pitched")
        self.assertEqual(X.lockup_entry("garage", 6, 3, {"height_m": "4.8", "roof_shape": "complex"}, "red")
                         ["lockup"]["roof"], "pitched")

    def test_row_or_single(self):
        self.assertTrue(X.lockup_entry("garages", 6, 5, None, "red")["lockup"]["row"])
        self.assertTrue(X.lockup_entry("garage", 13.2, 4.6, None, "red")["lockup"]["row"])
        self.assertFalse(X.lockup_entry("garage", 6.9, 5.0, None, "red")["lockup"]["row"])
        self.assertFalse(X.lockup_entry("garage", 12, 9, None, "red")["lockup"]["row"])

    def test_entry_fields(self):
        e = X.lockup_entry("garages", 20, 6, None, "buff")
        self.assertEqual((e["style"], e["levels"], e["blank"]), ("uk_lockup_buff", 1, True))
        self.assertEqual(e["lockup"]["kit"], "brick_buff_70s")
        self.assertEqual(e["wall_trim"], {"cornice": "cornice_white"})       # the flat roof's fascia
        self.assertNotIn("wall_trim", X.lockup_entry("garages", 20, 6, None, "concrete"))
        self.assertNotIn("wall_trim", X.lockup_entry("garage", 6, 3, {"height_m": "4.6", "roof_shape": "gable"}, "red"))

    def test_wall_by_homes(self):
        self.assertEqual(X.lockup_wall([]), "red")
        self.assertEqual(X.lockup_wall(["e70_council", "pw_council", "e80_house"]), "concrete")
        self.assertEqual(X.lockup_wall(["e70_house", "e80_terrace", "vic_terrace"]), "buff")
        self.assertEqual(X.lockup_wall(["vic_terrace", "iw_semi", "e70_house"]), "red")
        self.assertEqual(X.lockup_wall(["e70_house", "vic_terrace"]), "buff")     # a tie: the nearest's

    def test_every_door_has_a_block(self):
        for wall, (style, kit, doors) in X.LOCKUP_WALLS.items():
            for door in doors:
                role = R.garage_role(f"{kit}+{door}" if door else kit)
                self.assertIsNotNone(role, (wall, door))
                self.assertIn(role, C.FURNITURE)

    def test_palette_styles(self):
        pal = json.load(open(PALETTE, encoding="utf-8"))
        styles = {s["name"]: s for s in pal["palette"]["add"]}
        for wall, (style, kit, _d) in X.LOCKUP_WALLS.items():
            s = styles[style]
            self.assertIs(s["chimney"], False)
            self.assertTrue(s["by_id_only"])
            self.assertEqual(s["wall"], f"walls_house_uk_02_{kit}_000")     # the door kit's own wall
            self.assertIn(style, pal["palette"]["uk_stand_ins"])


class UkLockups(unittest.TestCase):
    def test_which_garages(self):
        def ft(oid, btag, w=0.0002, h=0.00005, **p):
            x, y = -0.97, 51.15
            return {"type": "Feature", "properties": dict(osm_id=oid, building=btag, **p),
                    "geometry": {"type": "Polygon", "coordinates": [[[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]]}}
        with tempfile.TemporaryDirectory() as area:
            rows = [{"osm_id": "10", "form": "terrace", "type": "council", "look": "pw_council", "listed_grade": ""},
                    {"osm_id": "4", "form": "outbuilding", "type": "outbuilding", "look": "outbuilding", "listed_grade": "II"}]
            with open(os.path.join(area, "types.csv"), "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            with open(os.path.join(area, "buildings.csv"), "w", newline="", encoding="utf-8") as f:
                f.write("osm_id,lat,lon\n10,51.1501,-0.9699\n")
            out = {"3": {"style": "uk_garage_brick", "loading": {"kit": "garage_brick"}}}
            feats = [ft(1, "garages"), ft(2, "garage", knox_dwelling="house"), ft(3, "garage"), ft(4, "garage"),
                     ft(5, "shed"), ft(6, "garage", w=0.00005)]
            n = X.uk_lockups(out, area, feats)
        self.assertEqual(out["1"]["style"], "uk_lockup_concrete")         # among council homes
        self.assertTrue(out["1"]["lockup"]["row"])
        self.assertNotIn("2", out)                                         # a home
        self.assertEqual(out["3"]["style"], "uk_garage_brick")             # a repair garage
        self.assertNotIn("4", out)                                         # listed
        self.assertNotIn("5", out)
        self.assertFalse(out["6"]["lockup"]["row"])
        self.assertEqual(n["rows"] + n["garages"], 2)

    def test_outline_dims(self):
        f = {"geometry": {"type": "Polygon", "coordinates": [[[0, 51], [0.0002, 51], [0.0002, 51.00005],
                                                               [0, 51.00005], [0, 51]]]}}
        long_m, short_m = X.outline_dims_m(f)
        self.assertAlmostEqual(long_m, 14.0, delta=0.3)
        self.assertAlmostEqual(short_m, 5.57, delta=0.2)


class Layout(unittest.TestCase):
    def test_row_bays_on_the_paved_side(self):
        got = R.lockup_layout(overlay(ROW), "1", full(18, 6), "N", ring(18, 6, "S"))
        self.assertEqual(len(got["doors"]), 6)
        self.assertEqual(got["rooms"], [(3 * k, 0, 3 * k + 2, 5) for k in range(6)])
        for k, g in enumerate(got["doors"]):
            self.assertEqual(g["door"], [(3 * k + i, 6, "N") for i in range(3)])
            self.assertTrue(g["role"].startswith("uk_garage_brick_red_50s"))
        self.assertEqual(got["inner"], [])

    def test_left_over_squares_on_the_end_bays(self):
        got = R.lockup_layout(overlay(ROW), "1", full(20, 5), "S", ring(20, 5, "S"))
        widths = [r[2] - r[0] + 1 for r in got["rooms"]]
        self.assertEqual(widths, [4, 3, 3, 3, 3, 4])
        self.assertEqual(sum(widths), 20)

    def test_back_to_back(self):
        got = R.lockup_layout(overlay(ROW), "1", full(12, 12), "S", ring(12, 12, "S") + ring(12, 12, "N"))
        sides = {g["door"][0][1] for g in got["doors"]}
        self.assertEqual(sides, {0, 12})                                   # doors on both long walls
        self.assertEqual(len(got["doors"]), 8)
        self.assertTrue(all(r[3] - r[1] + 1 == 6 for r in got["rooms"]))   # half the depth each

    def test_l_court(self):
        m = [[1 if y < 6 or x < 6 else 0 for x in range(18)] for y in range(18)]
        court = [[x, y] for x in range(6, 18) for y in range(6, 18)]
        got = R.lockup_layout(overlay(ROW), "1", m, "S", court)
        walls = {(g["door"][0][2], g["door"][0][1] if g["door"][0][2] == "N" else g["door"][0][0]) for g in got["doors"]}
        self.assertEqual(walls, {("N", 6), ("W", 6)})                      # each arm's court side
        self.assertEqual(len(got["doors"]), 8)
        cells = set()
        for x0, y0, x1, y1 in got["rooms"]:
            cells |= {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
        self.assertEqual(cells, {(x, y) for y in range(18) for x in range(18) if m[y][x]})
        self.assertEqual(len(got["inner"]), 1)                             # the corner's store

    def test_no_paving_the_street_side(self):
        got = R.lockup_layout(overlay(ROW), "1", full(15, 6), "N", ())
        self.assertTrue(all(g["door"][0][1] == 0 for g in got["doors"]))
        got = R.lockup_layout(overlay(ROW), "1", full(6, 15), None, ())
        self.assertTrue(all(g["door"][0] == (6, g["door"][0][1], "W") for g in got["doors"]))   # seen: east

    def test_single_garage(self):
        got = R.lockup_layout(overlay(ONE), "1", full(4, 6), "N", ring(4, 6, "E"))
        self.assertEqual(len(got["doors"]), 1)
        self.assertEqual(got["rooms"], [(0, 0, 3, 5)])
        self.assertEqual([e[2] for e in got["doors"][0]["door"]], ["W"] * 3)
        self.assertEqual({e[0] for e in got["doors"][0]["door"]}, {4})
        got = R.lockup_layout(overlay(ONE), "1", full(3, 6), "S", ())
        self.assertEqual(got["doors"][0]["door"], [(0, 6, "N"), (1, 6, "N"), (2, 6, "N")])

    def test_doors_by_share_and_stable(self):
        lock = dict(ROW, doors={"updown_galv": 0.5, "updown_faded_green": 0.5})
        a = R.lockup_layout(overlay(lock), "1", full(60, 6), "S", ring(60, 6, "S"))
        b = R.lockup_layout(overlay(lock), "1", full(60, 6), "S", ring(60, 6, "S"))
        roles = [g["role"] for g in a["doors"]]
        self.assertEqual(roles, [g["role"] for g in b["doors"]])
        self.assertEqual(set(roles), {"uk_garage_brick_red_50s+updown_galv", "uk_garage_brick_red_50s+updown_faded_green"})

    def test_nothing_without_lockup(self):
        self.assertIsNone(R.lockup_layout({"buildings": {"1": {}}}, "1", full(9, 6), "S", ()))


class Roof(unittest.TestCase):
    def test_lockup_roof(self):
        self.assertEqual(R.lockup_roof(ROW, 10, 20, full(18, 6)), [[10, 20, 18, 6, "flat", 1]])
        self.assertEqual(R.lockup_roof(dict(ONE, roof="pitched"), 0, 0, full(3, 6)), [[0, 0, 3, 6, "NS", 1]])
        m = [[1 if y < 6 or x < 6 else 0 for x in range(18)] for y in range(18)]
        self.assertEqual(R.lockup_roof(dict(ROW, roof="pitched"), 0, 0, m)[0][4], "flat")    # an L stays flat

    def test_roof_plan_one_storey_flat(self):
        ov = {"buildings": {"1": {"lockup": ROW, "levels": 2,
                                  "roof": [[0, 0, 18, 6, "WE", 2]]}}}                # the LiDAR's, ignored
        plan = R.roof_plan(ov, "1", 0, 0, full(18, 6))
        self.assertEqual(plan["levels"], 1)
        kinds = {p[0] for ps in plan["pieces"].values() for p in ps}
        self.assertEqual(kinds, {"FlatTop"})


class Lay(unittest.TestCase):
    def test_lay_lockups(self):
        class St:
            pass
        st = St()
        st.grid = [[1, 1, 1, 2, 2, 2, 3, 3] for _ in range(6)]
        st.doors = [(3, 2, "W"), (1, 6, "N"), (6, 3, "W")]
        st.windows = [(0, 3, "W")]
        st.furniture = []
        st.garage_door_tiles = ((1, 6, "N"),)

        class B:
            storeys = [st]
        lock = R.lockup_layout(overlay(ROW), "1", [[1] * 8 for _ in range(6)], "S", ring(8, 6, "S"))
        lock["inner"] = [(6, 3, "W")]
        R.lay_lockups(B(), lock)
        self.assertEqual(st.doors, [(6, 3, "W")])            # only the store's inner door
        self.assertEqual(st.windows, [])
        self.assertEqual(st.garage_door_tiles, ())
        self.assertEqual(len([f for f in st.furniture if f[0].startswith("uk_garage_")]), len(lock["doors"]))


class Art(unittest.TestCase):
    def test_lockup_door_blocks(self):
        from PIL import Image
        path = os.path.join(SHEETS, "other", "garage_doors_uk_02.png")
        if not os.path.exists(path):
            self.skipTest("garage_doors_uk_02 not built")
        im = Image.open(path)
        blocks = (im.width // 128) * (im.height // 256) // 16
        self.assertGreaterEqual(blocks, max(R.ED5_GARAGE_DOORS.values()) + 1)
        slots = json.load(open(path.replace(".png", ".slots.json")))
        self.assertEqual(slots[16 * 11 + 3], "walls_garage_01_3")
        for k in (8, 9, 10, 11, 12, 13):                     # each closed door drawn
            x, y = ((16 * k + 3) % 8) * 128, ((16 * k + 3) // 8) * 256
            self.assertIsNotNone(im.crop((x, y, x + 128, y + 256)).getbbox(), k)

    def test_concrete_panel_wall(self):
        path = os.path.join(SHEETS, "walls_house", "walls_house_uk_02_concrete_panel_garage.png")
        if not os.path.exists(path):
            self.skipTest("the concrete panel wall not built")
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn("walls_house_uk_02_concrete_panel_garage", order)


if __name__ == "__main__":
    unittest.main()
