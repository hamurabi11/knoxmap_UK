"""KnoxMap UK tower package (2026-11-17): the 1960s-70s council tower block - the palette's
uk_council_tower, export_regional's rule (council_towers, tower_entry: post-war and council-estate
flats of 5 storeys or more, at their full height), Build's flat roof and lift motor room
(regional_uk.tower_roof, tower_style, tower_ridges), the plant room's blank walls and one window
grid up every face (tbx._tower_rhythm), the new sheets (concrete panels, the dark brick, the felt
roof), the showcase's tower and its setting, and the style review's references. Run from Knoxmap:

    python -m unittest tests.test_tower_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
AC = os.environ.get("KNOX_ASSET_CREATOR") or ukdirs.ASSETS or ""
sys.path[:0] = [PKG, os.path.join(ukdirs.UK, "src"),
                os.path.join(ukdirs.UK, "src", "regional")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")
NEW_SHEETS = {"walls_house_uk_02_concrete_panel_tower": "walls_house", "walls_house_uk_02_brick_brown_tower": "walls_house",
              "roofs_uk_02_felt_grey": "roofs", "roofs_30_uk_02_felt_grey": "roofs", "fixtures_tower_uk_01": "other"}


def palette():
    return json.load(open(PALETTE, encoding="utf-8"))


def tower_style_spec():
    return next(s for s in palette()["palette"]["add"] if s["name"] == X.TOWER_STYLE)


def feat(oid, dwelling=None, parent=None):
    p = {"osm_id": oid}
    if dwelling:
        p["knox_dwelling"] = dwelling
    if parent:
        p["parent_osm_id"] = parent
    return {"properties": p}


class Palette(unittest.TestCase):
    def test_style(self):
        s = tower_style_spec()
        self.assertTrue(s["by_id_only"])
        self.assertTrue(s["wall"].startswith("walls_house_uk_02_brick_brown_tower_"))
        self.assertEqual(s["upper_wall"], "walls_house_uk_02_concrete_panel_tower")
        self.assertEqual(s["upper_sides"], "long")
        self.assertEqual(s["roof_sheet"], "roofs_uk_02_felt_grey")
        self.assertEqual(s["flat_tops"], "roofs_uk_02_felt_grey_022")         # its walkable flat top
        self.assertIn(s["wide_windows"], R.WIDE_WINDOWS)
        self.assertEqual(s["wall_trim"], {"parapet": "parapet_white"})
        self.assertIn("parapet_white", R.TRIMS)
        self.assertFalse(s["chimney"])
        # the flats2 package's keys: solid concrete balcony fronts, the council balcony door, the
        # glazed communal entrance (inert until flats2 is merged)
        self.assertEqual(s["flats"]["solid"], {"pw_panel": 1.0})
        self.assertEqual((s["flats"]["door"], s["flats"]["entrance"]), ("balcony_60s", "communal_glazed"))   # (recessart)
        self.assertIn(X.TOWER_STYLE, palette()["palette"]["uk_stand_ins"])

    def test_by_rule_only(self):
        # no type or subtype points at it: export_regional's council_towers gives it
        pal = palette()
        for table in ("type_styles", "subtype_styles"):
            for styles in pal[table].values():
                self.assertNotIn(X.TOWER_STYLE, styles)


class Rule(unittest.TestCase):
    def run_rule(self, levels=11, look="flats_postwar", dwelling="flats", listed="", unit=False):
        out = {"1": {"style": "uk_flats_pw", "levels": levels}}
        rows = {"1": {"look": look, "subtype": look, "listed_grade": listed}}
        feats = [feat("1", dwelling)]
        if unit:
            out = {"2": {"style": "uk_flats_pw", "levels": levels}}
            feats = [feat("1", dwelling), feat("2", None, "1")]
        n = X.council_towers(out, rows, feats, palette())
        return n, next(iter(out.values()))

    def test_tall_council_flats(self):
        n, e = self.run_rule()
        self.assertEqual(n, 1)
        self.assertEqual(e["style"], X.TOWER_STYLE)
        self.assertTrue(e["full_height"])
        self.assertTrue(e["tower"])

    def test_estate_looks_and_unknown(self):
        for look in ("unknown_flats", "pw_council", "e70_council"):
            self.assertEqual(self.run_rule(look=look)[0], 1, look)

    def test_not_towers(self):
        self.assertEqual(self.run_rule(levels=4)[0], 0)                  # low-rise stays a block
        self.assertEqual(self.run_rule(look="flats_modern")[0], 0)       # a 1980s block
        self.assertEqual(self.run_rule(look="flats_period")[0], 0)
        self.assertEqual(self.run_rule(dwelling="house")[0], 0)          # shops.py: not flats
        self.assertEqual(self.run_rule(listed="II")[0], 0)

    def test_unit_takes_its_parents_verdict(self):
        n, e = self.run_rule(unit=True)
        self.assertEqual(n, 1)
        self.assertEqual(e["style"], X.TOWER_STYLE)

    def test_needs_the_style(self):
        pal = palette()
        pal["palette"]["add"] = [s for s in pal["palette"]["add"] if s["name"] != X.TOWER_STYLE]
        out = {"1": {"levels": 11}}
        self.assertEqual(X.council_towers(out, {"1": {"look": "flats_postwar"}}, [feat("1", "flats")], pal), 0)

    def test_full_height_past_max_levels(self):
        overlay = {"buildings": {"1": X.tower_entry({"levels": 11})}}
        self.assertEqual(R.levels_for(overlay, "1", 2, 6), 11)
        self.assertEqual(R.levels_for({"buildings": {"1": {"levels": 11}}}, "1", 2, 6), 6)


def tower_entry(w=14, h=12, levels=11, plant=True):
    return {"style": X.TOWER_STYLE, "levels": levels, "roof": [[100, 200, w, h, "WE", levels]],
            "tower": {"plant": plant}, "full_height": True}


class Roof(unittest.TestCase):
    def test_tower_roof(self):
        e = tower_entry()
        mask = [[1] * 14 for _ in range(12)]
        parts = R.tower_roof(e, 100, 200, mask)
        self.assertEqual(parts[0], [100, 200, 14, 12, "flat", 11])
        pw, ph = R.TOWER_PLANT
        self.assertEqual(parts[1], [100 + (14 - pw) // 2, 200 + (12 - ph) // 2, pw, ph, "flat", 12])

    def test_plant_along_the_long_side(self):
        parts = R.tower_roof(tower_entry(w=12, h=14), 0, 0, [[1] * 12 for _ in range(14)])
        self.assertEqual(parts[1][2:4], [R.TOWER_PLANT[1], R.TOWER_PLANT[0]])

    def test_no_plant(self):
        self.assertEqual(len(R.tower_roof(tower_entry(plant=False), 100, 200, [[1] * 14 for _ in range(12)])), 1)
        self.assertEqual(len(R.tower_roof(tower_entry(w=5, h=5), 100, 200, [[1] * 5 for _ in range(5)])), 1)

    def test_roof_plan(self):
        overlay = {"buildings": {"1": tower_entry()}}
        mask = [[True] * 14 for _ in range(12)]
        plan = R.roof_plan(overlay, "1", 100, 200, mask)
        self.assertEqual(plan["levels"], 12)
        top = plan["level_masks"][11]
        self.assertEqual(sum(map(sum, top)), R.TOWER_PLANT[0] * R.TOWER_PLANT[1])
        self.assertTrue(all(p[0] == "FlatTop" for ps in plan["pieces"].values() for p in ps))
        self.assertEqual(sorted(plan["pieces"]), [10, 11])

    def test_ridges(self):
        import numpy as np
        e = dict(tower_entry(), roof=R.tower_roof(tower_entry(), 100, 200, [[1] * 14 for _ in range(12)]))
        (cells, ridge), = R.tower_ridges(e, np.ones((12, 14), bool), 100, 200)
        self.assertEqual(ridge, "WE")
        self.assertEqual(len(cells), 14 * 12 - R.TOWER_PLANT[0] * R.TOWER_PLANT[1])   # the plant room in brick
        self.assertEqual(R.tower_ridges({"levels": 3}, np.ones((4, 4), bool)), [])

    def test_style(self):
        s = R.tower_style(tower_entry(), {"name": "x"})          # (style_for reads the overlay's own entry)
        self.assertEqual(s["blank_from"], 11)
        self.assertEqual(set(s["tower_faces"]), set("NESW"))
        self.assertEqual(R.tower_style({"levels": 2}, {"name": "x"}), {"name": "x"})


class Ground(unittest.TestCase):
    def test_recess(self):
        g = [[True] * 6 for _ in range(4)]
        out = R.tower_recess(g, "S")
        self.assertEqual(out[3], [True, False, False, False, False, True])     # the corner piers stay
        self.assertEqual(out[:3], g[:3])
        out = R.tower_recess([[True] * 4 for _ in range(6)], "E")
        self.assertEqual([row[3] for row in out], [True, False, False, False, False, True])
        self.assertEqual(R.tower_recess(g, None), g)
        self.assertEqual(R.tower_recess([[True] * 4 for _ in range(3)], "S"), [[True] * 4 for _ in range(3)])

    def test_roof_plan_recess(self):
        overlay = {"buildings": {"1": tower_entry()}}
        plan = R.roof_plan(overlay, "1", 100, 200, [[True] * 14 for _ in range(12)], front="S")
        self.assertEqual(sum(plan["level_masks"][0][11]), 2)
        self.assertEqual(sum(plan["level_masks"][1][11]), 14)                  # the floors above bridge it

    def test_columns(self):
        ground = [[True] * 10 for _ in range(3)] + [[True] + [False] * 8 + [True]]
        storeys = [Storey(ground), Storey([[True] * 10 for _ in range(4)])]
        tiles = {}
        T._tower_columns(storeys, {"tower_faces": "S", "exterior": {"tiles": {"SouthEast": "post"}}}, tiles)
        self.assertEqual(sorted(tiles[0]), [(4, 4), (7, 4)])                    # every 3 between the piers
        tiles = {}
        T._tower_columns(storeys, {"exterior": {"tiles": {"SouthEast": "post"}}}, tiles)
        self.assertEqual(tiles, {})                                             # only on a tower

    def test_rooftop(self):
        plan = R.roof_plan({"buildings": {"1": tower_entry()}}, "1", 100, 200, [[True] * 14 for _ in range(12)])
        style = R.tower_style(tower_entry(), {})
        got = T._tower_rooftop({}, plan, style)
        units = got[11]["Furniture"]
        self.assertGreaterEqual(len(units), 2)
        plant = plan["level_masks"][11]
        for x, y in units:
            self.assertTrue(2 <= x <= 11 and 2 <= y <= 9, (x, y))              # two squares in from the parapet
            self.assertFalse(plant[y][x])
        (px, py), = got[12]["Furniture"]
        self.assertTrue(plant[py][px] and plant[py - 1][px - 1] and plant[py + 1][px + 1])
        self.assertEqual(T._tower_rooftop({}, plan, {}), {})


class RoofAccess(unittest.TestCase):
    def built(self, stairs=(4, 5, "W"), shaft=(6, 2, 7, 3)):
        """A tower's storeys as Build lays them: the plant room's storey one hall over the stair's top
        and a lift shaft in it, its roof plan, its style."""
        plan = R.roof_plan({"buildings": {"1": tower_entry()}}, "1", 100, 200, [[True] * 14 for _ in range(12)])
        style = R.tower_style(tower_entry(), {})
        top = style["blank_from"]
        storeys = [Storey(plan["level_masks"][lvl]) for lvl in range(top + 1)]
        storeys[top].grid = [[(2 if shaft[0] <= x <= shaft[2] and shaft[1] <= y <= shaft[3] else 1) if v else 0
                              for x, v in enumerate(row)] for y, row in enumerate(plan["level_masks"][top])]
        storeys[top].shaft = shaft

        class B:
            pass
        b = B()
        b.storeys, b.stairs = storeys, [stairs] * top
        return b, plan, style, top

    def test_door_onto_the_roof(self):
        b, plan, style, top = self.built()
        entries = []
        door = T._tower_roof_door(b, style, plan, entries)
        lvl, x, y, d, tile = door
        self.assertEqual(lvl, top)
        self.assertIn((x, y, d), b.storeys[top].doors)
        self.assertEqual(entries[tile - 1], T.TOWER_ROOF_DOOR)
        plant, main = plan["level_masks"][top], plan["level_masks"][top - 1]
        inner, outer = ((x, y - 1), (x, y)) if d == "N" else ((x - 1, y), (x, y))
        self.assertTrue(plant[inner[1]][inner[0]] and main[outer[1]][outer[0]] and not plant[outer[1]][outer[0]])
        self.assertEqual(d, "N")                                               # the south wall first
        self.assertIsNone(T._tower_roof_door(b, {}, plan, []))

    def test_door_not_on_the_flight_or_shaft(self):
        b, plan, style, top = self.built(stairs=(3, 4, "N"), shaft=(5, 7, 6, 8))
        lvl, x, y, d, _tile = T._tower_roof_door(b, style, plan, [])
        inner = (x, y - 1) if d == "N" else (x - 1, y)
        self.assertNotIn(inner, {(3, 4 + i) for i in range(5)} | {(5, 7), (6, 7), (5, 8), (6, 8)})

    def test_parapet_all_round(self):
        b, plan, style, top = self.built()
        tiles = {top: {(3, 12): "wall_trim_uk_01_15"}}
        painted = T._tower_parapet({}, plan, style, tiles)
        north = painted[top][T.TOWER_PARAPET_LAYER]
        west = {k for k, v in tiles[top].items() if v == T.TOWER_PARAPET[0]}
        self.assertEqual({(x, y) for x, y in north if y == 0}, {(x, 0) for x in range(14)})      # the far face
        self.assertEqual({(x, y) for x, y in north if y == 12}, {(x, 12) for x in range(14)})
        self.assertEqual(west, {(0, y) for y in range(12)} | {(14, y) for y in range(12)})
        self.assertNotIn("wall_trim_uk_01_15", tiles[top].values())            # the plain trim replaced

    def test_rooftop_keeps_the_door_clear(self):
        b, plan, style, top = self.built()
        door = T._tower_roof_door(b, style, plan, [])
        units = T._tower_rooftop({}, plan, style, door)[top]["Furniture"]
        _lvl, x, y, _d, _t = door
        for ux, uy in units:
            self.assertTrue(max(abs(ux - x), abs(uy - y)) > 1 and max(abs(ux - x), abs(uy - y - 1)) > 1)

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_walkable_roof_and_parapet_sheet(self):
        roof = json.load(open(os.path.join(SHEETS, "roofs", "roofs_uk_02_felt_grey.slots.json"), encoding="utf-8"))
        self.assertEqual(roof[22], {"like": "roofs_02_22", "props": [["solidfloor", ""]]})
        slots = json.load(open(os.path.join(SHEETS, "other", "fixtures_tower_uk_01.slots.json"), encoding="utf-8"))
        self.assertEqual(slots[:2], [{"props": [["collideW", ""]]}, {"props": [["collideN", ""]]}])
        self.assertTrue(os.path.exists(os.path.join(SHEETS, "other", "DEPTH_fixtures_tower_uk_01.png")))


class Storey:
    def __init__(self, grid, windows=(), doors=(), furniture=()):
        self.grid, self.windows, self.doors, self.furniture = grid, list(windows), list(doors), list(furniture)
        self.shaft = None


class Windows(unittest.TestCase):
    def test_one_grid_up_the_tower(self):
        grid = [[1] * 6 for _ in range(4)]
        first = [(1, 4, "N"), (2, 4, "N"), (6, 1, "W")]
        storeys = [Storey(grid, [(3, 4, "N")], [(4, 4, "N")]), Storey(grid, first),
                   Storey(grid, [(4, 4, "N")], furniture=[("corkboard", 2, 3, "S")]),
                   Storey(grid, [(5, 4, "N")]), Storey(grid, [(0, 1, "W")])]
        wide = {(1, (1, 4, "N")), (1, (2, 4, "N")), (2, (4, 4, "N"))}
        got = T._tower_rhythm(storeys, wide, 4)
        for lvl in (2, 3):
            self.assertEqual(sorted(storeys[lvl].windows), sorted(first))
            self.assertIn((lvl, (1, 4, "N")), got)
            self.assertNotIn((lvl, (6, 1, "W")), got)
        self.assertNotIn((2, (4, 4, "N")), got)
        self.assertEqual(storeys[4].windows, [(0, 1, "W")])          # the plant room's storey: its own
        self.assertEqual(storeys[0].windows, [(3, 4, "N")])          # the ground floor: its own
        self.assertEqual(storeys[2].furniture, [])                    # a wall-hung thing at a new window went


class Art(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheets(self):
        from PIL import Image
        for sheet, folder in NEW_SHEETS.items():
            path = os.path.join(SHEETS, folder, sheet + ".png")
            self.assertTrue(os.path.exists(path), path)
            self.assertTrue(Image.open(path).getbbox(), sheet)
            self.assertTrue(os.path.exists(path[:-4] + ".slots.json"), sheet)

    def test_makers(self):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import housing_kit as H
        finally:
            sys.path.remove(os.path.join(AC, "housing_kit"))
        for name in ("concrete_panel_tower", "brick_brown_tower"):
            self.assertIn(name, H.WALLS)
        self.assertIn("felt_grey", H.ROOFS)
        for s in NEW_SHEETS:
            if s != "fixtures_tower_uk_01":                                   # (tower_parts.py's)
                self.assertIn(s, H.sheets())

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        for s in NEW_SHEETS:
            self.assertIn(s, order)
            self.assertGreater(order.index(s), order.index("walls_house_uk_02_concrete_panel_garage"))


class Showcase(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        import standard_houses as SH
        self.SH = SH

    def tearDown(self):
        sys.path.remove(os.path.join(AC, "showcase_map"))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_tower_exhibit(self):
        SH = self.SH
        towers = [e for e in SH.plan() if e["kind"] == "tower"]
        self.assertEqual(len(towers), 1)
        e = towers[0]
        self.assertEqual((e["style"], e["era"]), (X.TOWER_STYLE, SH.FLATS_ERA))
        self.assertGreaterEqual(SH.FLATS[X.TOWER_STYLE]["tower"][0], 10)
        self.assertLess(e["plot"][2], SH.PITCH)                       # no two plots touch
        self.assertLess(e["plot"][3], SH.PITCH)
        hx, hy, hw, hh = e["house"]
        self.assertLessEqual(hx + hw, e["plot"][0] + e["plot"][2])
        self.assertIn("tower", SH.KIND_LABEL)

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_setting(self):
        SH = self.SH
        e = next(e for e in SH.plan() if e["kind"] == "tower")
        ground = SH.tower_setting(e)
        hx, hy, hw, hh = (e["house"][0] - e["plot"][0], e["house"][1] - e["plot"][1], e["house"][2], e["house"][3])
        self.assertTrue(ground)
        for (x, y), ts in ground.items():
            self.assertEqual(ts[0], SH.TARMAC)
            self.assertFalse(hx <= x < hx + hw and hy <= y < hy + hh)    # never under the tower
            self.assertTrue(0 <= x < e["plot"][2] and 0 <= y < e["plot"][3])
        self.assertTrue(any(SH.BAY_LINE in ts for ts in ground.values()))
        dryers = SH.tower_dryers(e)
        self.assertTrue(dryers)
        self.assertFalse(set(dryers) & set(ground))
        for x, y in dryers:
            self.assertTrue(y >= hy + hh and y < e["plot"][3])

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_deck_labels(self):
        deck = open(os.path.join(ukdirs.UK, "out", "session_2026-11-17b", "tools", "build_deck.py"),
                    encoding="utf-8").read()
        self.assertIn('"tower": "council tower block"', deck)


class References(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_catalogue(self):
        ref = os.path.join(AC, "reference", "housing_periods")
        cat = json.load(open(os.path.join(ref, "catalogue.json"), encoding="utf-8"))["photos"]
        towers = [p for p in cat if p.get("folder") == "council_towers"]
        self.assertGreaterEqual(len(towers), 6)
        for p in towers:
            self.assertTrue(os.path.exists(os.path.join(ref, "council_towers", p["local"])), p["local"])
            self.assertEqual((p["use"], p["period"]), ("look", "Flats"))
            self.assertTrue(p["licence"].startswith("CC BY") and p["author"], p["local"])

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_deck_refs(self):
        cfg_path = os.path.join(ukdirs.UK, "out", "session_2026-11-17b", "tools", "hp", "cfg.json")
        cfg = {c["style"]: c for c in json.load(open(cfg_path, encoding="utf-8"))}
        refs = cfg[X.TOWER_STYLE]["refs"]
        self.assertEqual(len(refs), 3)
        for r in refs:
            self.assertTrue(os.path.exists(os.path.normpath(os.path.join(os.path.dirname(cfg_path), r["path"]))), r["path"])


if __name__ == "__main__":
    unittest.main()
