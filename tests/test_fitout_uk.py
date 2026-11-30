"""fitout_uk: pub bars and lounges, chippies and corner shops fitted out by rules - every
fitting reachable, doorways clear, a counter with its staff side, one till."""
import random
import unittest

from knoxbuild import catalog as C
from knoxbuild import fitout_uk as F
from knoxbuild import layout as L


def rect(x0, y0, x1, y1):
    return {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}


def plan_of(w, h, rooms, doors, windows=()):
    """A ground floor: rooms [(kind, squares)], doors and windows as Build's edges."""
    grid = [[0] * w for _ in range(h)]
    rs = []
    for n, (kind, cells) in enumerate(rooms, 1):
        rs.append(L.Room(min(x for x, _ in cells), min(y for _, y in cells), max(x for x, _ in cells),
                         max(y for _, y in cells), kind=kind, fixed=True))
        for x, y in cells:
            grid[y][x] = n
    p = L.Plan(width=w, height=h, rooms=rs, grid=grid, drawn=True)
    p.doors, p.windows, p.kind = list(doors), list(windows), "shop"
    return p


def corner_shop(w, deep):
    """A corner shop w wide and `deep` deep, its front S, a stock room three squares deep behind."""
    return plan_of(w, deep + 3, [("conveniencestore", rect(0, 3, w - 1, deep + 2)), ("storage", rect(0, 0, w - 1, 2))],
                   [(w // 2, deep + 3, "N"), (1, 3, "N")], [(0, deep + 3, "N"), (w - 1, deep + 3, "N")])


def chippy():
    return plan_of(7, 13, [("restaurantdining", rect(0, 4, 6, 12)), ("seafoodkitchen", rect(0, 0, 6, 3))],
                   [(2, 13, "N"), (5, 4, "N")], [(0, 13, "N"), (5, 13, "N")])


def pub_10x14():
    """A 10 x 14 bar, its front S; the cellar and two toilets behind it."""
    return plan_of(10, 18, [("bar", rect(0, 4, 9, 17)), ("barstorage", rect(0, 0, 4, 3)),
                            ("bathroom", rect(5, 0, 7, 3)), ("bathroom", rect(8, 0, 9, 3))],
                   [(4, 18, "N"), (2, 4, "N"), (6, 4, "N"), (8, 4, "N")],
                   [(1, 18, "N"), (8, 18, "N"), (0, 8, "W"), (0, 13, "W")])


def pub_l():
    """An L-shaped bar: 12 x 6 along the front, an arm 6 x 6 behind; the cellar off the arm."""
    return plan_of(12, 12, [("bar", rect(0, 6, 11, 11) | rect(0, 0, 5, 5)), ("barstorage", rect(6, 0, 11, 2)),
                            ("bathroom", rect(6, 3, 8, 5)), ("bathroom", rect(9, 3, 11, 5))],
                   [(3, 12, "N"), (6, 1, "W"), (7, 6, "N"), (10, 6, "N")], [(1, 12, "N"), (0, 8, "W")])


def furnished(plan, front="S"):
    """As Build leaves it, before the fit-out (its switches, its pieces to be replaced)."""
    L._furnish(plan, random.Random(7), None, front)
    return plan


def tills(plan, idx):
    cells = {(x, y) for y, row in enumerate(plan.grid) for x, v in enumerate(row) if v == idx}
    return [p for p in plan.furniture if p[0] in F.TILLS and (p[1], p[2]) in cells]


class FitOut(unittest.TestCase):
    def check(self, plan, kinds):
        for idx, kind in kinds.items():
            self.assertEqual(F.problems(plan, idx, kind), [], f"room {idx} ({kind})")

    def test_corner_shops(self):
        for w, deep in ((5, 9), (7, 9), (8, 14)):
            with self.subTest(size=(w, deep)):
                p = furnished(corner_shop(w, deep))
                done = F.fit_building(p, "S")
                self.assertEqual(done, {1: "corner_shop", 2: "stock_room"})
                self.check(p, done)
                roles = [r for r, *_ in p.furniture]
                self.assertTrue({F.role(F.GANTRY["end_l"]), F.role(F.GANTRY["end_r"])} <= set(roles))
                self.assertIn(F.role("uk_drinks_fridge"), roles)
                self.assertEqual(len(tills(p, 1)), 1)

    def test_shop_counter_by_the_door(self):
        p = corner_shop(7, 9)
        notes = F.fit(p, 1, "corner_shop", "S")
        door = (3, 11)
        self.assertLessEqual(min(abs(c[0] - door[0]) + abs(c[1] - door[1]) for c in notes["counter"]), 3)
        self.assertEqual(notes["till"], notes["counter"][0])         # the till at the front end

    def test_wide_shop_has_aisles(self):
        p = corner_shop(8, 14)
        F.fit(p, 1, "corner_shop", "S")
        shelves = [f for f in p.furniture if f[0] in ("shop_shelf", "shop_shelf_white") and 1 <= f[1] <= 6]
        self.assertTrue(shelves, "shelving runs in the middle of the floor")

    def test_chippy(self):
        p = furnished(chippy())
        done = F.fit_building(p, "S")
        self.assertEqual(done, {1: "chippy", 2: "chippy_back"})
        self.check(p, done)
        roles = [r for r, *_ in p.furniture]
        self.assertTrue({F.role(F.RANGE["end_l"]), F.role(F.RANGE["end_r"])} <= set(roles))
        self.assertEqual(len(tills(p, 1)), 1)
        notes = F.fit(p, 1, "chippy", "S")
        self.assertEqual(notes["shape"], "range")
        # the counter line parallel to the front, the staff behind it
        self.assertEqual(len({y for _x, y in notes["counter"]}), 1)
        self.assertTrue(all(y < notes["counter"][0][1] for _x, y in notes["staff"]))

    def test_pubs(self):
        for variant in ("inn", "estate"):
            with self.subTest(variant=variant):
                p = furnished(pub_10x14())
                done = F.fit_building(p, "S", variant)
                self.assertEqual(done, {1: "bar"})
                self.check(p, done)
                self.assertEqual(len(tills(p, 1)), 1)
                roles = [r for r, *_ in p.furniture]
                self.assertIn(F.PUB["taps"][variant], roles)
                self.assertIn("uk_pub_pool_table" if variant == "estate" else "uk_pub_inglenook", roles)

    def test_staff_strip_links_the_cellar(self):
        p = pub_10x14()
        notes = F.fit(p, 1, "bar", "S", "inn")
        self.assertIn((2, 4), notes["staff"])           # the cellar door opens onto the strip
        for toilet in ((6, 4), (8, 4)):
            self.assertNotIn(toilet, notes["staff"])    # the toilets' doors do not

    def test_l_shaped_bar(self):
        p = furnished(pub_l())
        done = F.fit_building(p, "S", "inn")
        self.check(p, done)
        self.assertEqual(len(tills(p, 1)), 1)

    def test_lounge_has_no_counter(self):
        p = pub_10x14()
        F.fit(p, 1, "lounge", "S", "inn")
        self.assertFalse([f for f in p.furniture if f[0] in F.COUNTERS])
        self.assertEqual(F.problems(p, 1, "lounge"), [])

    def test_checks_catch_breaks(self):
        p = pub_10x14()
        F.fit(p, 1, "bar", "S", "inn")
        # a crate in the street doorway; a second till; a chair boxed in by tables
        p.furniture.append(("crate", 4, 17, "N"))
        till = next(f for f in p.furniture if f[0] == "register")
        p.furniture.append(("register", till[1] + 1, till[2], till[3]))
        out = F.problems(p, 1, "bar")
        self.assertTrue(any(s.startswith("doorway") for s in out), out)
        self.assertIn("2 tills", out)
        q = pub_10x14()
        q.furniture += [("switch", 9, 10, "E"), ("chair", 9, 16, "E"), ("crate", 8, 16, "N"), ("crate", 9, 15, "N"),
                        ("crate", 9, 17, "N")]
        self.assertIn("unreachable chair at 9,16", F.problems(q, 1, "lounge"))

    def test_switch_kept_clear(self):
        p = furnished(pub_10x14())
        F.fit(p, 1, "bar", "S", "estate")
        switches = [(x, y) for r, x, y, _o in p.furniture if r == L.SWITCH and p.grid[y][x] == 1]
        self.assertEqual(len(switches), 1)
        standing = {c for r, x, y, o in p.furniture
                    if C.FURNITURE_LAYERS.get(r, "Furniture") == "Furniture" and r not in F.ON_TOP
                    for c in L._cells_for(r, x, y, o)}
        self.assertNotIn(switches[0], standing)


def narrow_chippy(w):
    """A chippy w squares wide, 9 deep, its kitchen behind; the shop door at the front's end."""
    return plan_of(w, 13, [("restaurantdining", rect(0, 4, w - 1, 12)), ("seafoodkitchen", rect(0, 0, w - 1, 3))],
                   [(w - 1, 13, "N"), (0, 4, "N")])


class Trades(unittest.TestCase):
    """Keyed on the uses; the biggest bar; the narrow chippy's range; walls and floors."""

    def test_narrow_chippy_keeps_its_range_across(self):
        for w in (4, 5):
            with self.subTest(width=w):
                p = narrow_chippy(w)
                notes = F.fit(p, 1, "chippy", "S")
                self.assertEqual(notes["shape"], "range")
                self.assertGreaterEqual(notes["range"], F.RANGE_MIN)
                self.assertFalse(notes.get("fallback"))
                self.assertEqual(F.problems(p, 1, "chippy"), [])
                # the till at the shop door's end
                self.assertEqual(notes["till"][0], w - 1)

    def test_too_narrow_chippy_falls_back_to_a_wall_counter(self):
        # three wide with no door from the back onto a counter's strip: no range across it
        p = plan_of(3, 9, [("restaurantdining", rect(0, 0, 2, 8))], [(2, 9, "N")])
        notes = F.fit(p, 1, "chippy", "S")
        self.assertTrue(notes.get("fallback"))
        self.assertEqual(F.problems(p, 1, "chippy"), [])

    def test_range_ends_as_the_customers_see_them(self):
        if F.role(F.RANGE["end_l"]) != F.RANGE["end_l"]:
            self.skipTest("the chippy kit is not built")
        p = chippy()
        F.fit(p, 1, "chippy", "S")
        xs = {r: x for r, x, y, o in p.furniture if r in (F.RANGE["end_l"], F.RANGE["end_r"])}
        self.assertLess(xs[F.RANGE["end_l"]], xs[F.RANGE["end_r"]])      # back N: the customers' left is west

    def test_trades_by_their_uses(self):
        self.assertEqual(F.trade_of([("restaurantdining", "seafoodkitchen")]), "chippy")
        self.assertEqual(F.trade_of([("conveniencestore", "storage")]), "corner")
        self.assertEqual(F.trade_of([("restaurantdining", "restaurantkitchen"), ("bar", "barstorage")]), "pub")
        self.assertIsNone(F.trade_of([("restaurantdining", "pizzakitchen")]))
        # a fish and chip shop with no seafood kitchen room (a split building) is still one
        p = plan_of(7, 9, [("restaurantdining", rect(0, 0, 6, 8))], [(3, 9, "N")])
        self.assertEqual(F.fit_building(p, "S", uses=[("restaurantdining", "seafoodkitchen")]), {1: "chippy"})
        # a shop Build made a convenience store with no use saying so is left alone
        self.assertEqual(F.fit_building(corner_shop(7, 9), "S", uses=[("generalstore", "storage")]), {})

    def test_biggest_bar_gets_the_counter(self):
        # a small bar with the street door, a bigger one behind it
        p = plan_of(10, 14, [("bar", rect(0, 10, 4, 13)), ("bar", rect(0, 0, 9, 9)), ("bar", rect(5, 10, 9, 13))],
                    [(2, 14, "N"), (2, 10, "N"), (7, 10, "N"), (7, 14, "N")])
        done = F.fit_building(p, "S", "inn", uses=[("bar", "barstorage")])
        self.assertEqual(done[2], "bar")
        self.assertEqual(done[1], "lounge")

    def test_walls_and_floors(self):
        for variant, wall, floor in (("inn", "inn_dado_flock_red", "inn_carpet"),
                                     ("estate", "estate_dado_laminate", "estate_lino")):
            with self.subTest(variant=variant):
                p = pub_10x14()
                F.fit_building(p, "S", variant)
                entry = F.wall_entry(wall)
                if entry is None:
                    self.skipTest("the pub kit is not built")
                self.assertEqual(p.rooms[0].interior_wall, entry)
                self.assertEqual(p.rooms[0].landmark_floor, F.floor_tile(floor))
                self.assertTrue(entry["tiles"]["West"].endswith("_000") or entry["tiles"]["West"][-3:].isdigit())
                toilets = p.rooms[2].__dict__.get("interior_wall")
                self.assertEqual(toilets, F.wall_entry("estate_tiled") if variant == "estate" else None)

    def test_tbx_writes_the_rooms_own_walls(self):
        from knoxbuild import buildtiles
        from knoxbuild.tbx import render_tbx
        p = chippy()
        F.fit_building(p, "S", uses=[("restaurantdining", "seafoodkitchen")])
        if not getattr(p.rooms[0], "interior_wall", None):
            self.skipTest("the chippy kit is not built")
        b = buildtiles.parse_tbx(render_tbx(L.Building(width=p.width, height=p.height, storeys=[p]), "chippy"))
        room = b.rooms[0]
        self.assertEqual(room["InteriorWallTrim"], "0")
        west = b.entries[int(room["InteriorWall"]) - 1]["West"]
        self.assertTrue(west.startswith("walls_commercial_uk_01_inside_chippy_"), west)
        kitchen = b.entries[int(b.rooms[1]["InteriorWall"]) - 1]["West"]
        self.assertTrue(kitchen.startswith("walls_commercial_uk_01_inside_kitchen_white"), kitchen)



def narrow_chippy_with_a_kitchen_door():
    """Campbell's: a shop 3 wide, the street door north, its kitchen west through a door
    onto the counter's staff strip."""
    return plan_of(5, 7, [("restaurantdining", rect(2, 0, 4, 6)), ("seafoodkitchen", rect(0, 0, 1, 6))],
                   [(3, 0, "N"), (2, 5, "W"), (0, 7, "N")])


def red_lion():
    """Two bars across a wall, as the Red Lion: one 9 x 4 with the street door, one 8 x 3 below."""
    return plan_of(18, 7, [("bar", rect(9, 0, 17, 3)), ("bar", rect(10, 4, 17, 6)), ("barstorage", rect(0, 0, 8, 6) - {(9, 4)})],
                   [(18, 2, "W"), (18, 5, "W"), (9, 1, "W")])


class Faults(unittest.TestCase):
    """The real rebuild's: a shop split into units, a big convenience store, a counter facing a wall."""

    def test_the_shop_unit_of_a_split_building(self):
        front = {"finish": "aluminium"}
        buildings = {"7u0": {}, "7u1": {"uk_front": front, "fascia": {"sign": "ind_fish_chips_0"}, "trade": "fish_chips"},
                     "7u2": {}, "8u0": {"uk_front": front}, "8u1": {"uk_front": front}, "9u0": {}, "9u1": {}, "10": {},
                     # the Red Lion: a takeaway and the pub in one building, each its own shop
                     "6u2": {"fascia": {"sign": "ind_chinese_2"}, "trade": "chinese"},
                     "6u3": {"fascia": {"sign": "pub_red_lion"}, "trade": "pub"}, "6u1": {"uk_front": front}}
        # (8u0 and 8u1: two fronts with no trade named, each a shop of its own)
        self.assertEqual(F.shop_unit_of(buildings), {"7u1", "8u0", "8u1", "9u0", "6u2", "6u3", "6u1", "10"})
        # a pub with no sign art over two units (the Hogget), a pub and its annex piece (the Derby Inn)
        pubs = {"5u0": {"uk_front": front, "pub_kind": "inn"}, "5u1": {"uk_front": front, "pub_kind": "inn"},
                "4": {"uk_front": front, "pub_kind": "inn"}, "4p1": {"pub_kind": "inn"}, "3": {}}
        self.assertEqual(F.shop_unit_of(pubs), {"5u0", "4", "3"})
        overlay = {"buildings": buildings}
        self.assertEqual([F.is_shop_unit(overlay, k) for k in ("7u0", "7u1", "7u2", "10", None)],
                         [False, True, False, True, True])
        # the chippy's other units stay as Build left them; a pub's other units are lounges
        self.assertEqual(F.fit_building(chippy(), "S", uses=[("restaurantdining", "seafoodkitchen")],
                                        shop_unit=False), {})
        done = F.fit_building(pub_10x14(), "S", "inn", uses=[("bar", "barstorage")], shop_unit=False)
        self.assertEqual(done, {1: "lounge"})

    def test_a_three_wide_chippy_keeps_its_range(self):
        p = narrow_chippy_with_a_kitchen_door()
        done = F.fit_building(p, "N", uses=[("restaurantdining", "seafoodkitchen")])
        notes = F.fit(p, 1, "chippy", "N", None, "chippy")
        self.assertEqual(notes["shape"], "range")
        self.assertIsNone(notes["flap"])
        for i, k in done.items():
            self.assertEqual(F.problems(p, i, k), [], f"room {i} ({k})")

    def test_a_counter_faces_the_floor(self):
        p = red_lion()
        done = F.fit_building(p, "W", "inn", uses=[("bar", "barstorage")])
        self.assertIn("bar", done.values())
        self.assertTrue(p.open_edge, "the two bars opened onto each other")
        for i, k in done.items():
            self.assertEqual(F.problems(p, i, k), [], f"room {i} ({k})")
        # the counter laid as before (in the 4-deep bar, behind its wall) is caught
        q = red_lion()
        q.furniture += [("uk_pub_inn_counter", x, 1, "N") for x in range(10, 17)] + [("register", 10, 1, "N"),
                                                                                      ("switch", 17, 3, "E")]
        self.assertTrue(any("faces a wall" in s for s in F.problems(q, 1, "bar")), F.problems(q, 1, "bar"))

    def test_a_big_shop_is_a_small_supermarket(self):
        p = plan_of(27, 24, [("conveniencestore", rect(0, 3, 26, 23)), ("storage", rect(0, 0, 26, 2))],
                    [(13, 24, "N"), (2, 3, "N")], [(x, 24, "N") for x in (1, 2, 24, 25)])
        notes = F.fit(p, 1, "corner_shop", "S", None, "corner")
        self.assertTrue(notes["big"])
        self.assertEqual(len(tills(p, 1)), 2)
        self.assertEqual(F.problems(p, 1, "corner_shop"), [])
        runs = [f for f in p.furniture if f[0] in F.BIG_AISLES and 3 <= f[1] <= 23 and 5 <= f[2] <= 19]
        self.assertGreaterEqual(len(runs), 20, "aisle runs over the floor")
        # a grocer is fitted only where it is that big
        self.assertEqual(F.fit_building(plan_of(7, 9, [("grocery", rect(0, 0, 6, 8))], [(3, 9, "N")]), "S",
                                        uses=[("grocery", "grocerystorage")]), {})

    def test_a_shallow_shop_glazed_across_its_front_has_aisles(self):
        # the Londis: 12 x 9, the window right across its front pushes the counter back
        p = plan_of(12, 12, [("conveniencestore", rect(0, 3, 11, 11)), ("storage", rect(0, 0, 11, 2))],
                    [(6, 12, "N"), (1, 3, "N")], [(x, 12, "N") for x in range(12) if x != 6])
        F.fit(p, 1, "corner_shop", "S", None, "corner")
        runs = [f for f in p.furniture if f[0] in ("shop_shelf", "shop_shelf_white") and 1 <= f[1] <= 10
                and 4 <= f[2] <= 9]
        self.assertTrue(runs, "short runs over the floor")
        self.assertEqual(F.problems(p, 1, "corner_shop"), [])

    def test_a_landmark_pub_keeps_its_plan_but_fits_its_bar(self):
        # a listed hotel's description: a bar, a dining room, its own walls (landmark_uk.dress)
        p = pub_10x14()
        p.rooms[0].interior_wall = {"category": "interior_walls", "tiles": {"West": "landmark_wall_000"}}
        p.rooms[1].kind = "restaurantdining"
        done = F.fit_building(p, "S", "inn", uses=[("restaurantdining", "restaurantkitchen")], landmark=True)
        self.assertEqual(done, {1: "bar"})
        self.assertEqual(p.rooms[0].interior_wall["tiles"]["West"], "landmark_wall_000")
        self.assertFalse(getattr(p.rooms[1], "interior_wall", None))
        self.assertEqual(F.problems(p, 1, "bar"), [])
        self.assertFalse(p.open_edge)

    def test_nothing_but_a_window_piece_at_a_window(self):
        p = corner_shop(7, 9)
        F.fit_building(p, "S", uses=[("conveniencestore", "storage")])
        at = {(0, 11), (6, 11)}
        for r, x, y, o in p.furniture:
            if (x, y) in at and C.FURNITURE_LAYERS.get(r, "Furniture") == "Furniture":
                self.assertTrue(L._under_a_window(r), r)


if __name__ == "__main__":
    unittest.main()
