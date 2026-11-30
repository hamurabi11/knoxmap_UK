"""KnoxMap UK ED5 (alarm boxes, meter boxes, satellite dishes, hanging baskets, window boxes,
garage doors): regional_uk's tiles, tbx laying, the chimney dish, the garage role, buildtiles'
channel and export_regional's choice. Run from Knoxmap with the ed5 package first on the path:

    python -m unittest <scratchpad>/ed5/tests/test_ed5.py
"""
import os
import sys
import unittest
from collections import Counter
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
KNOX = PKG
sys.path[:0] = [PKG, os.path.join(os.path.dirname(PKG), "Building_types", "src"),
                os.path.join(os.path.dirname(PKG), "Building_types", "src", "regional")]
import ukdirs  # noqa: E402
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
import export_regional as X  # noqa: E402

assert os.path.abspath(R.__file__).startswith(os.path.abspath(PKG)), R.__file__


def storey(w=6, h=4, windows=(), doors=(), party=()):
    return SimpleNamespace(grid=[[1] * w for _ in range(h)], windows=list(windows), doors=list(doors),
                           party=set(party), shop_front=[], open_edge=set(), railing=set())


FULL = {"alarm": "yellow", "meters": {"kind": "pair", "place": "door"}, "basket": "red",
        "window_boxes": {"kind": "geranium", "upper": False}, "satellite": {"kind": "sky", "place": "wall"},
        "ed5_front": True}


def style(**over):
    s = dict(R.ed5_style(dict(FULL, **over.pop("entry", {})), {"name": "x"}), street_side="S")
    s.update(over)
    return s


class Tiles(unittest.TestCase):
    def test_slots(self):
        s = R.ed5_style(FULL, {"name": "x"})
        t = lambda i: f"wall_details_uk_02_{i:03d}"                                        # noqa: E731
        self.assertEqual(s["ed5_alarm"]["W"], (t(0), t(1), t(2)))
        self.assertEqual(s["ed5_alarm"]["N"], (t(3), t(4), t(5)))
        self.assertEqual(s["ed5_meters"]["W"], t(36))                    # pair: 32 + 2 * 2
        self.assertEqual(s["ed5_meters"]["place"], "door")
        self.assertEqual(s["ed5_basket"]["N"], t(53))
        self.assertEqual(s["ed5_boxes"]["W"], {9: t(40), 13: t(42), 14: t(44)})
        self.assertEqual(s["ed5_boxes"]["N"][14], t(45))
        self.assertEqual(s["ed5_dish"]["W"], t(56))
        self.assertEqual(s["ed5_dish"]["chimney"], (t(60), t(61), t(62), t(63)))
        self.assertTrue(s["ed5_front"])
        last = R.ed5_style({"alarm": "bell", "meters": "gas_low", "basket": "pastel", "window_boxes": "mixed",
                            "satellite": {"kind": "squarial", "place": "chimney"}}, {})
        self.assertEqual(last["ed5_alarm"]["N"][2], t(29))
        self.assertEqual(last["ed5_meters"]["N"], t(39))
        self.assertEqual(last["ed5_basket"]["N"], t(55))
        self.assertEqual(last["ed5_boxes"]["N"][14], t(51))
        self.assertEqual(last["ed5_dish"]["chimney"][3], t(67))
        self.assertFalse(last["ed5_front"])
        self.assertFalse(last["ed5_boxes"]["upper"])

    def test_nothing_or_nonsense(self):
        self.assertEqual(R.ed5_style({}, {"name": "x"}), {"name": "x"})
        self.assertEqual(R.ed5_style({"alarm": "purple", "satellite": "tin"}, {"name": "x"}), {"name": "x"})
        self.assertEqual(R.ed5_style(None, {"name": "x"}), {"name": "x"})

    def test_garage_kit_and_role(self):
        self.assertEqual(R.ed5_garage_kit({"kit": "brick_red_50s", "door": "sidehung_green"}),
                         "brick_red_50s+sidehung_green")
        self.assertEqual(R.ed5_garage_kit({"kit": "brick_red_50s", "door": "updown_brown"}), "brick_red_50s")
        self.assertEqual(R.ed5_garage_kit({"kit": "brick_buff_80s"}), "brick_buff_80s")
        role = R.garage_role("brick_red_50s+sidehung_green")             # block 5: tiles 80..85
        self.assertEqual(role, "uk_garage_brick_red_50s+sidehung_green")
        self.assertEqual(C.FURNITURE[role]["W"], {"0,0": "garage_doors_uk_02_082", "0,1": "garage_doors_uk_02_081",
                                                  "0,2": "garage_doors_uk_02_080"})
        self.assertEqual(C.FURNITURE[role]["N"]["2,0"], "garage_doors_uk_02_085")
        self.assertEqual(C.FURNITURE_LAYERS[role], "Walls")
        self.assertIsNone(R.garage_role("brick_red_50s+nonsense"))
        self.assertEqual(R.garage_role("brick_red_50s"), "uk_garage_brick_red_50s")     # the kit's own door

    def test_channel(self):
        self.assertTrue("wall_details_uk_02_041".startswith(BT.ED5_SHEETS))
        self.assertFalse("wall_details_uk_01_041".startswith(BT.ED5_SHEETS))


class Chimney(unittest.TestCase):
    def test_dish_over_the_first_stack(self):
        rows = [(10, 5, 2, "Furniture", "fixtures_fireplaces_01_64"), (10, 5, 2, "Furniture2", "pot"),
                (14, 5, 2, "Furniture", "fixtures_fireplaces_01_64")]
        s = style(entry={"satellite": {"kind": "sky", "place": "chimney"}})
        self.assertEqual(R.ed5_dish_tiles(rows, s, "E"), [(10, 5, 3, "Furniture2", "wall_details_uk_02_061")])
        self.assertEqual(R.ed5_dish_tiles(rows, style(), "E"), [])             # a wall dish
        self.assertEqual(R.ed5_dish_tiles([], s, "E"), [])
        self.assertEqual(R.ed5_dish_tiles(rows, {}, "E"), [])

    def test_facing(self):
        class Proj:                     # north up, x east: SSE is south (more down than right)
            width, height = 100, 100

            K = 0.6266                  # cos(51.2): a degree of longitude in degrees of latitude

            def to_latlon(self, px, py):
                return 51.15 - py * 1e-4, -1.0 + px * 1e-4 / self.K

            def to_px(self, lat, lon):
                return (lon + 1.0) * self.K / 1e-4, (51.15 - lat) / 1e-4
        self.assertEqual(R.ed5_dish_facing(Proj()), "S")

        class Turned(Proj):             # turned a quarter: north to the east
            def to_px(self, lat, lon):
                return (lat - 51.15) / 1e-4 + 50, (lon + 1.0) * self.K / 1e-4
        self.assertEqual(R.ed5_dish_facing(Turned()), "W")


class Laying(unittest.TestCase):
    """A 6 x 4 house (x 0-5, y 0-3), its front to the south: the N edges of row y=4 seen; its
    east side the W edges of x=6. Door (2, 4, N)."""
    DOOR = (2, 4, "N")

    def lay(self, st, sty, door=DOOR, user=None, drains=None, shape=9, glazed=(), roofed=None):
        painted = T._ed5_paint({}, st, sty, door, user or {}, {}, drains or {}, {}, {},
                               lambda lvl, e: shape, set(glazed), roofed)
        out = {}
        for lvl, layers in painted.items():
            for lname, tiles in layers.items():
                for at, t in tiles.items():
                    out[(lvl, at)] = int(t.rsplit("_", 1)[1])
        return out

    def two(self, up_windows=((1, 4, "N"), (4, 4, "N")), down_windows=((0, 4, "N"), (4, 4, "N"))):
        return [storey(windows=down_windows, doors=[self.DOOR]), storey(windows=up_windows)]

    def test_full_house(self):
        got = self.lay(self.two(), style())
        # alarm: an even run (x 0-5) - the halves on the two middle squares of the top storey
        self.assertEqual(got[(1, (2, 4))], 4)
        self.assertEqual(got[(1, (3, 4))], 5)
        # baskets: a pair either side of the door (both plain)
        self.assertEqual(got[(0, (1, 4))], 53)
        self.assertEqual(got[(0, (3, 4))], 53)
        # window boxes on the ground floor's front windows, none upstairs
        self.assertEqual(got[(0, (0, 4))], 41)
        self.assertEqual(got[(0, (4, 4))], 41)
        self.assertNotIn((1, (1, 4)), got)
        # meters: by the door's squares are taken by the baskets: the side wall (x=6), at its
        # front end (y=3)
        self.assertEqual(got[(0, (6, 3))], 36)
        # the dish: high on the side wall, a square in from its corner
        self.assertEqual(got[(1, (6, 2))], 56)

    def test_alarm_centred_and_beside(self):
        st = [storey(w=5, doors=[(2, 4, "N")]), storey(w=5, windows=[(1, 4, "N"), (3, 4, "N")])]
        got = self.lay(st, style(entry={"basket": None, "meters": None, "window_boxes": None, "satellite": None}),
                       door=(2, 4, "N"))
        self.assertEqual(got, {(1, (2, 4)): 3})                       # an odd run: centred
        st[1].windows.append((2, 4, "N"))                             # the middle a window: beside one
        got = self.lay(st, style(entry={"basket": None, "meters": None, "window_boxes": None, "satellite": None}),
                       door=(2, 4, "N"))
        self.assertEqual(len(got), 1)
        (lvl, at), = got
        self.assertEqual(lvl, 1)
        self.assertIn(at, ((0, 4), (4, 4)))

    def test_nothing_on_the_pavement(self):
        # the house on the pavement (ed5_front false), its front the street's: no basket, no
        # ground-floor window box, meters on the side; the alarm and the dish still go up high
        got = self.lay(self.two(), style(entry={"ed5_front": False}))
        self.assertNotIn((0, (1, 4)), got)
        self.assertNotIn((0, (0, 4)), got)
        self.assertEqual(got[(0, (6, 3))], 36)
        self.assertIn((1, (2, 4)), got)
        self.assertIn((1, (6, 2)), got)
        # ...but a front away from the street (a side street) takes them
        got = self.lay(self.two(), style(entry={"ed5_front": False}, street_side="E"))
        self.assertIn((0, (1, 4)), got)

    def test_lamps_keep_the_baskets_off(self):
        got = self.lay(self.two(), style(ed34_doorstep="lamps;steps:stone1"))
        self.assertNotIn((0, (1, 4)), got)
        self.assertEqual(got[(0, (3, 4))], 37)                        # the meters by the door now

    def test_meters_side_first(self):
        got = self.lay(self.two(), style(entry={"basket": None, "meters": {"kind": "elec", "place": "side"}}))
        self.assertEqual(got[(0, (6, 3))], 32)
        got = self.lay(self.two(), style(entry={"basket": None, "meters": {"kind": "elec", "place": "door"}}))
        self.assertEqual(got[(0, (3, 4))], 33)                        # (a north wall's piece)

    def test_busy_squares_and_trims(self):
        # a downpipe on (3, 4) and a porch on (1, 4) keep the baskets off; a plinth on every
        # square does not (pieces stand in front of a trim)
        user = {0: {(1, 4): "doorways_uk_03_000", (0, 4): "wall_trim_uk_02_008", (3, 4): "wall_trim_uk_02_008"}}
        got = self.lay(self.two(), style(), user=user, drains={0: {(3, 4): "drains_uk_01_000"}})
        self.assertNotIn((0, (1, 4)), got)
        self.assertNotIn((0, (3, 4)), got)
        got = self.lay(self.two(), style(), user={0: {(1, 4): "wall_trim_uk_02_008", (3, 4): "wall_trim_uk_02_008"}})
        self.assertEqual(got[(0, (1, 4))], 53)

    def test_upper_boxes_and_shapes(self):
        got = self.lay(self.two(), style(entry={"window_boxes": {"kind": "mixed", "upper": True}}), shape=13)
        self.assertEqual(got[(0, (0, 4))], 49)                        # mixed, shape 13, north wall
        self.assertEqual(got[(1, (1, 4))], 49)
        got = self.lay(self.two(), style(), shape=5)                 # a shape without a box
        self.assertNotIn((0, (0, 4)), got)

    def test_hidden_front(self):
        # the door in the north wall (row 0's N edges: the camera sees their inside): nothing on
        # the front; meters and the dish on the walls the camera sees (the side, the back)
        st = [storey(windows=[(1, 0, "N")], doors=[(2, 0, "N")]), storey()]
        got = self.lay(st, style(), door=(2, 0, "N"))
        self.assertEqual({v for v in got.values()} - {56, 57, 36, 37}, set())
        self.assertEqual(sum(v in (56, 57) for v in got.values()), 1)

    def test_boxes_all_or_none(self):
        # one of the ground floor's front windows holds a porch piece: no box on any of them
        got = self.lay(self.two(), style(), user={0: {(4, 4): "doorways_uk_03_000"}})
        self.assertNotIn((0, (0, 4)), got)
        # a window beside a hooded door: none either
        got = self.lay(self.two(down_windows=((0, 4, "N"), (3, 4, "N"))), style(door_surround="hood_flat"))
        self.assertFalse([k for k, v in got.items() if v in (40, 41)])

    def test_walls_in_a_roof(self):
        # the side wall's top storey inside an attic's eave slope: the dish goes down a storey
        got = self.lay(self.two(), style(), roofed={1: {(5, y) for y in range(4)}})
        self.assertNotIn(56, [v for (lvl, _at), v in got.items() if lvl == 1])
        self.assertEqual(got[(0, (6, 2))], 56)
        # ...a lower roof against the front's top storey (its outer squares): no alarm there
        got = self.lay(self.two(), style(), roofed={1: {(x, 4) for x in range(6)}})
        self.assertNotIn((1, (2, 4)), got)

    def test_baskets_past_a_hood(self):
        got = self.lay(self.two(down_windows=()), style(door_surround="hood_flat"))
        self.assertEqual(got[(0, (0, 4))], 53)
        self.assertEqual(got[(0, (4, 4))], 53)
        self.assertNotIn((0, (1, 4)), [k for k, v in got.items() if v == 53])

    def test_skips(self):
        st = self.two()
        self.assertEqual(T._ed5_paint({}, st, style(landmark=True), self.DOOR, {}, {}, {}, {}, {},
                                      lambda lvl, e: 9, set()), {})
        self.assertEqual(T._ed5_paint({}, st, style(), None, {}, {}, {}, {}, {}, lambda lvl, e: 9, set()), {})
        self.assertEqual(T._ed5_paint({}, st, {"name": "x"}, self.DOOR, {}, {}, {}, {}, {},
                                      lambda lvl, e: 9, set()), {})
        st[0].shop_front = [(4, 4, "N")]
        self.assertEqual(T._ed5_paint({}, st, style(), self.DOOR, {}, {}, {}, {}, {}, lambda lvl, e: 9, set()), {})

    def test_keeps_existing_painted(self):
        before = {1: {"WallOverlay": {(2, 4): "wall_details_uk_01_040"}}}
        out = T._ed5_paint(before, self.two(), style(), self.DOOR, {}, {}, {}, {}, {}, lambda lvl, e: 9, set())
        self.assertEqual(before, {1: {"WallOverlay": {(2, 4): "wall_details_uk_01_040"}}})   # not changed in place
        self.assertEqual(out[1]["WallOverlay"], before[1]["WallOverlay"])
        self.assertNotIn((2, 4), out[1].get(T.ED5_WALL_LAYER, {}))                          # a plaque there


class Export(unittest.TestCase):
    S = {"alarm_box": {"red": 0.3, "white": 0.2}, "meter_box": {"pair": 0.5}, "meter_side": 0.5,
         "hanging_baskets": {"red": 0.2}, "window_boxes": {"geranium": 0.3}, "window_boxes_upper": True,
         "satellite": 0.1, "garage_doors": {"sidehung_green": 0.5}}

    def test_choice_and_shares(self):
        n = Counter()
        es = {}
        for i in range(4000):
            e = {"garage": {"kit": "brick_red_50s", "integral": False}}
            X._ed5_parts(str(1000 + 7 * i), e, self.S, {str(1000 + 7 * i): 3.0 if i % 2 else 0.5}, n)
            es[i] = e
        self.assertAlmostEqual(n["alarm"] / 4000, 0.5, delta=0.04)
        self.assertAlmostEqual(n["meters"] / 4000, 0.5, delta=0.04)
        self.assertAlmostEqual(n["basket"] / 4000, 0.2, delta=0.03)
        self.assertAlmostEqual(n["satellite"] / 4000, 0.1, delta=0.02)
        self.assertAlmostEqual(n["garage_door"] / 4000, 0.5, delta=0.04)
        dishes = [e["satellite"] for e in es.values() if "satellite" in e]
        self.assertAlmostEqual(sum(d["place"] == "chimney" for d in dishes) / len(dishes), 0.4, delta=0.1)
        self.assertTrue(all(e["window_boxes"]["upper"] for e in es.values() if "window_boxes" in e))
        self.assertTrue(all(e["ed5_front"] == bool(i % 2) for i, e in es.items() if "alarm" in e))
        e1, e2 = {}, {}
        X._ed5_parts("12345", e1, self.S, {}, Counter())
        X._ed5_parts("12345", e2, self.S, {}, Counter())
        self.assertEqual(e1, e2)                                       # the same house, the same parts

    def test_never_over_the_listed_step(self):
        e = {"alarm": "bell", "satellite": {"kind": "sky", "place": "wall"},
             "garage": {"kit": "brick_red_50s", "door": "sidehung_cream"}}
        S = dict(self.S, alarm_box={"red": 1.0}, satellite=1.0, garage_doors={"sidehung_green": 1.0})
        X._ed5_parts("1", e, S, {}, Counter())
        self.assertEqual(e["alarm"], "bell")
        self.assertEqual(e["satellite"]["place"], "wall")
        self.assertEqual(e["garage"]["door"], "sidehung_cream")

    def test_no_chimney_no_chimney_dish(self):
        S = dict(self.S, satellite=1.0, satellite_chimney=1.0, chimney=False)
        e = {}
        X._ed5_parts("9", e, S, {}, Counter())
        self.assertEqual(e["satellite"]["place"], "wall")

    def test_palette_fields(self):
        import json
        pal = json.load(open(os.path.join(os.path.dirname(PKG), "Building_types", "palettes", "english.json"), encoding="utf-8"))
        f = {s["name"]: s for s in pal["palette"]["add"]}
        for name, v in f.items():
            for key in ("alarm_box", "meter_box", "hanging_baskets", "window_boxes", "garage_doors"):
                if key in v:
                    self.assertLessEqual(sum(v[key].values()), 1.0, (name, key))
            for k in v.get("alarm_box", {}):
                self.assertIn(k, R.ED5_ALARMS)
            for k in v.get("meter_box", {}):
                self.assertIn(k, R.ED5_METERS)
            for k in v.get("window_boxes", {}):
                self.assertIn(k, R.ED5_BOXES)
            for k in v.get("hanging_baskets", {}):
                self.assertIn(k, R.ED5_BASKETS)
            self.assertLessEqual(v.get("satellite", 0), 0.06, name)      # the odd dish (1993)
        # every garage door a style can draw has a block for that style's kit
        pal = json.load(open(os.path.join(ukdirs.UK, "palettes", "english.json"),
                             encoding="utf-8"))
        kits = {s["name"]: (s.get("garage") or {}).get("kit") for s in pal["palette"]["add"]}
        for name, v in f.items():
            for door in v.get("garage_doors", {}):
                self.assertIn((kits[name], door), R.ED5_GARAGE_DOORS, name)


if __name__ == "__main__":
    unittest.main()
