"""KnoxMap UK flatart package (2026-11-17): the purpose-built period blocks' details - the mansion
block's bay towers and corner turret, the 1930s moderne block's curved corner, corner windows and
incised render, the 1950s stair window, gallery access on the Victorian model dwellings and the
inter-war walk-up (flats2's deck mechanism), and the system-built style to the Hampshire photos -
in the palette, regional_uk.flatart_kit, export_regional.flats_parts, tbx._lay_flatart, the sheets
(asset_creator/housing_kit/flatart.py), the pack order, the showcase and the references. Run from
Knoxmap:

    python -m unittest tests.test_flatart_uk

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
from knoxbuild import buildtiles as BT  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")
WALLS = ("walls_house_uk_02_render_white_incised", "walls_house_uk_02_brick_buff_spandrel_60s")
NEW_SHEETS = WALLS + (R.FLATART_SHEET, R.FLATART_GALLERY_SHEET)


def styles():
    return {s["name"]: s for s in json.load(open(PALETTE, encoding="utf-8"))["palette"]["add"]}


class Room:
    def __init__(self, kind, unit=0):
        self.kind, self.unit = kind, unit


class Storey:
    def __init__(self, grid, rooms, windows=(), doors=(), party=()):
        self.grid, self.rooms, self.windows, self.doors, self.party = grid, rooms, list(windows), list(doors), set(party)
        self.furniture = []


def block(w=15, h=8, levels=4, windows=(2, 6, 10), door=8, extra=()):
    """A block w x h, one flat a storey each side of x w // 2; south front windows at `windows` on
    every storey, the communal door at x `door` on the ground floor (a window over it above)."""
    grid = [[1 if x < w // 2 else 2 for x in range(w)] for _ in range(h)]
    out = []
    for lvl in range(levels):
        rooms = [Room("livingroom", 2 * lvl + 1), Room("bedroom", 2 * lvl + 2)]
        wins = [(x, h, "N") for x in windows] + list(extra)
        if lvl:
            wins.append((door, h, "N"))
        out.append(Storey(grid, rooms, windows=wins, doors=[(door, h, "N")] if lvl == 0 else []))
    return out


def kit_of(f):
    return R.flatart_kit(f, R.flats2_kit(f, R.flats_kit(f)))


class Palette(unittest.TestCase):
    def test_styles(self):
        st = styles()
        m = st["uk_flats_vic_mansion"]["flats"]
        self.assertEqual(set(m["bay_tower"]), set(R.FLATART_TOWERS))
        self.assertTrue(m["turret"])
        self.assertEqual(st["uk_flats_vic_model"]["flats"]["deck"], {"vic_gallery": 0.7})
        self.assertIn("iw_gallery", st["uk_flats_iw_council"]["flats"]["deck"])
        self.assertEqual(set(st["uk_flats_iw_moderne"]["flats"]["corner"]), {"drum", "wrap"})
        self.assertTrue(st["uk_flats_50s"]["flats"]["stair_window"])
        self.assertTrue(st["uk_flats_iw_moderne"]["wall"].startswith("walls_house_uk_02_render_white_incised_"))
        sys60 = st["uk_flats_60s_system"]
        self.assertTrue(sys60["wall"].startswith("walls_house_uk_02_brick_buff_spandrel_60s_"))
        self.assertEqual(sys60["flats"]["balcony"], {"festival": 0.7})          # the Hampshire light-blue fronts
        self.assertEqual(sys60["wall_trim"], {"cornice": "cornice_white"})       # the white fascia
        self.assertTrue(sys60["flat_roof"])
        pal = json.load(open(PALETTE, encoding="utf-8"))
        self.assertEqual(pal["palette"]["uk_stand_ins"]["uk_flats_60s_system"], "buff_brick")
        for name, s in st.items():                    # shares drawn together never pass 1
            f = s.get("flats") or {}
            tot = sum(sum((f.get(k) or {}).values()) for k in ("balcony", "solid", "deck", "juliet")
                      if isinstance(f.get(k), dict))
            self.assertLessEqual(tot, 1.0 + 1e-9, name)
            for k in ("bay_tower", "corner"):
                if isinstance(f.get(k), dict):
                    self.assertLessEqual(sum(f[k].values()), 1.0 + 1e-9, name)
        for k in ("wall", "shaped", "caps", "caps_shallow", "caps_30"):
            self.assertTrue(sys60[k].startswith("walls_house_uk_02_brick_buff_spandrel_60s_"), k)

    def test_flats_parts(self):
        st = styles()
        got = X.flats_parts("123", st["uk_flats_vic_mansion"]["flats"])
        self.assertIn(got["bay_tower"], R.FLATART_TOWERS)
        self.assertTrue(got["turret"])
        self.assertEqual(got, X.flats_parts("123", st["uk_flats_vic_mansion"]["flats"]))   # stable
        kinds = {X.flats_parts(str(i), st["uk_flats_vic_mansion"]["flats"])["bay_tower"] for i in range(60)}
        self.assertEqual(kinds, set(R.FLATART_TOWERS))                    # both drawn across blocks
        self.assertIn(X.flats_parts("9", st["uk_flats_iw_moderne"]["flats"])["corner"], ("drum", "wrap"))
        self.assertTrue(X.flats_parts("9", st["uk_flats_50s"]["flats"])["stair_window"])
        decks = {X.flats_parts(str(i), st["uk_flats_vic_model"]["flats"]).get("deck") for i in range(60)}
        self.assertEqual(decks, {"vic_gallery", None})
        self.assertNotIn("bay_tower", X.flats_parts("9", st["uk_flats_pw"]["flats"]))


class Kit(unittest.TestCase):
    def test_flatart_kit(self):
        t = lambda i: f"{R.FLATART_SHEET}_{i:03d}"                                  # noqa: E731
        kit = kit_of({"bay_tower": "square", "turret": True, "panel": True})
        self.assertEqual(kit["bay_tower"]["W"]["shaft"], (t(12), t(13), t(14)))
        self.assertEqual(kit["bay_tower"]["N"]["top"], (t(21), t(22), t(23)))
        self.assertEqual(kit["turret"], {"shaft": {"corner": t(24), "west": t(25), "north": t(26)},
                                         "top": {"corner": t(27), "west": t(28), "north": t(29)}})
        self.assertEqual(kit["bay_window"], R.BAY_WINDOW)
        self.assertTrue(kit["panel"])                                         # flats_kit's parts stay
        kit = kit_of({"corner": "drum"})
        self.assertEqual(kit["drum"]["top"]["north"], t(38))
        self.assertEqual(kit["wrap"], {"se": t(30), "s": t(31), "e": t(32)})
        self.assertEqual(kit["wrap_window"], R.wide_window_entry("crittall_wide"))
        self.assertNotIn("drum", kit_of({"corner": "wrap"}))
        self.assertEqual(kit_of({"stair_window": True})["stair_window"]["N"], (t(43), t(44), t(45), t(46)))
        kit = kit_of({"deck": "iw_gallery"})
        self.assertEqual(kit["deck"]["N"]["stair_top"], f"{R.FLATART_GALLERY_SHEET}_015")
        self.assertEqual(kit["deck_door"], R.flat_door(R.FLAT_DECK_DOOR))
        self.assertIsNone(R.flatart_kit({"balcony": None}, None))
        style = R.flats_style({"flats": {"stair_window": True}}, {}, "apartment")
        self.assertIn("stair_window", style["flats_parts"])
        self.assertEqual(R.flats_style({"flats": {"stair_window": True}}, {}, "house"), {})

    def test_maker_matches_build(self):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import flatart as FA
        finally:
            sys.path.remove(os.path.join(AC, "housing_kit"))
        self.assertEqual(FA.TOWERS, R.FLATART_TOWERS)
        self.assertEqual(FA.GALLERIES, R.FLATART_GALLERIES)
        self.assertEqual((FA.TURRET, FA.DRUM, FA.WRAP_SE, FA.STAIR),
                         (R.FLATART_TURRET, R.FLATART_DRUM, R.FLATART_WRAP, R.FLATART_STAIR))
        self.assertEqual(FA.TURRET_CAP, FA.TURRET + len(R.FLATART_CORNER_SQUARES))
        self.assertEqual(FA.TURRET_SQUARES, R.FLATART_CORNER_SQUARES)
        self.assertEqual(FA.DRUM_SQUARES, R.FLATART_CORNER_SQUARES)
        self.assertEqual({n: FA.SQUARES[n] for n in FA.TURRET_SQUARES}, T.FLATART_SQUARES)
        self.assertEqual((FA.SHEET, FA.DECK_SHEET), (R.FLATART_SHEET, R.FLATART_GALLERY_SHEET))
        self.assertEqual(FA.GALLERY_PIECES, R.FLAT_DECK_PIECES)
        self.assertEqual([f"walls_house_uk_02_{n}" for n in FA.WALLS], list(WALLS))

    def test_drawn_after_openings(self):
        for s in (R.FLATART_SHEET, R.FLATART_GALLERY_SHEET):
            self.assertTrue(f"{s}_007".startswith(BT.ED5_SHEETS), s)


class Lay(unittest.TestCase):
    def test_bay_towers(self):
        st = block(door=12)
        kit = kit_of({"bay_tower": "canted"})
        bays, user = {}, {}
        held = T._lay_flatart(st, kit, {"street_side": "S"}, (12, 8, "N"), user, bays)
        side = kit["bay_tower"]["N"]
        # from the door (x 12) outwards, 4 squares apart: the windows at 6 and 2 (10's tower would
        # stand beside the door)
        for x in (2, 6):
            for lvl in range(4):
                part = "top" if lvl == 3 else "shaft"
                self.assertEqual([bays[lvl][(x + k, 8)] for k in (-1, 0, 1)], list(side[part]), (x, lvl))
                self.assertEqual(st[lvl].window_entries[(x, 8, "N")], R.BAY_WINDOW)   # the window stays, unseen
                self.assertIn((x, 8), held[lvl])
        self.assertNotIn((10, 8), bays[0])
        self.assertNotIn((11, 8), bays[0])                          # never beside the door
        # 4 squares apart at least: with the door at the far end, 2 and 6 and 10, not 2, 6, 10 and 14
        bays = {}
        T._lay_flatart(block(windows=(2, 4, 6, 10)), kit, {"street_side": "S"}, (14, 8, "N"), {}, bays)
        self.assertEqual(sorted(sq[0] for sq in bays[0] if bays[0][sq] == side["shaft"][1]), [2, 6, 10])
        # a west or north street front is not seen: none; nor on the pavement
        self.assertEqual(T._lay_flatart(block(door=12), kit, {"street_side": "N"}, (12, 8, "N"), {}, {}), {})
        paved = [(x, 8) for x in range(15)]
        self.assertEqual(T._lay_flatart(block(door=12), kit, {"street_side": "S", "paved_near": paved},
                                        (12, 8, "N"), {}, {}), {})

    def test_turret(self):
        st = block()
        kit = kit_of({"turret": True})
        bays, user = {}, {}
        held = T._lay_flatart(st, kit, {"street_side": "S"}, (8, 8, "N"), user, bays)
        for lvl in range(4):                                               # drawn on the corner's square and beside it
            self.assertEqual(bays[lvl][(15, 8)], kit["turret"]["shaft"]["corner"])
            self.assertEqual(bays[lvl][(14, 8)], kit["turret"]["shaft"]["west"])
            self.assertEqual(bays[lvl][(15, 7)], kit["turret"]["shaft"]["north"])
            self.assertTrue({(14, 8), (15, 7)} <= held[lvl])               # its neighbours kept from balconies
        self.assertEqual(user[4], {sq: kit["turret"]["top"][n] for sq, n in
                                   (((15, 8), "corner"), ((14, 8), "west"), ((15, 7), "north"))})   # the spire
        # a door by the corner: no turret
        self.assertEqual(T._lay_flatart(block(door=14), kit, {"street_side": "S"}, (14, 8, "N"), {}, {}), {})
        # a party wall on the east face: no corner there
        st = block()
        for s in st:
            s.party = {(15, y, "W") for y in range(8)}
        self.assertEqual(T._lay_flatart(st, kit, {"street_side": "S"}, (8, 8, "N"), {}, {}), {})

    def test_moderne_corners(self):
        kit = kit_of({"corner": "drum"})
        st = block(levels=3)
        bays, user = {}, {}
        T._lay_flatart(st, kit, {"street_side": "S"}, (8, 8, "N"), user, bays)
        self.assertEqual(bays[1][(15, 8)], kit["drum"]["shaft"]["corner"])
        self.assertEqual(user[3][(14, 8)], kit["drum"]["top"]["west"])     # the drum's parapet
        self.assertEqual(bays[1][(0, 8)], kit["wrap"]["s"])                # the south face's west end
        self.assertEqual(bays[1][(15, 0)], kit["wrap"]["e"])               # the east face's north end
        self.assertIn((0, 8, "N"), st[1].windows)                          # a window added for its glass
        self.assertEqual(st[1].window_entries[(0, 8, "N")], kit["wrap_window"])
        kit = kit_of({"corner": "wrap"})
        st = block(levels=3)
        bays = {}
        T._lay_flatart(st, kit, {"street_side": "S"}, (8, 8, "N"), {}, bays)
        self.assertEqual(bays[2][(15, 8)], kit["wrap"]["se"])
        self.assertIn((14, 8, "N"), st[2].windows)
        self.assertIn((15, 7, "W"), st[2].windows)

    def test_stair_window(self):
        kit = kit_of({"stair_window": True})
        st = block(levels=4)
        bays, user = {}, {}
        T._lay_flatart(st, kit, {"street_side": "S"}, (8, 8, "N"), user, bays)
        self.assertNotIn((8, 8), user.get(0, {}))                          # not on the door itself
        self.assertEqual(bays, {})                                         # not a bay: the gutter runs on over it
        self.assertEqual([user[lvl][(8, 8)] for lvl in (1, 2, 3)], list(kit["stair_window"]["N"][:3]))
        self.assertEqual(st[2].window_entries[(8, 8, "N")], R.BAY_WINDOW)
        user = {}                                                          # two storeys: the whole window on the first
        T._lay_flatart(block(levels=2), kit, {}, (8, 8, "N"), user, {})
        self.assertEqual(user, {1: {(8, 8): kit["stair_window"]["N"][3]}})
        self.assertEqual(T._lay_flatart(block(levels=1), kit, {}, (8, 8, "N"), {}, {}), {})

    def test_balconies_keep_off(self):
        """The squares held (a tower's) get no balcony; the placeholders go again, nothing drawn."""
        st = block(windows=(6,), door=12)
        kit = kit_of({"bay_tower": "canted", "balcony": "period_iron"})
        bays, drains = {}, {1: {(5, 8): "pipe"}}
        held = T._lay_flatart(st, kit, {"street_side": "S"}, (12, 8, "N"), {}, bays)
        self.assertIn((6, 8), held[1])
        T._flatart_hold(held, drains)
        self.assertNotIn("pipe", drains[1].values())                       # a downpipe on a tower: out
        out, doors = {}, {}
        T._lay_flats_parts(st, kit, [], (12, 8, "N"), {}, drains, out, doors)
        for lvl in out:
            self.assertFalse(set(out[lvl]) & {(5, 8), (6, 8), (7, 8)}, lvl)
        T._flatart_release(drains)
        self.assertFalse(any(drains[lvl] for lvl in drains))

    def test_gallery(self):
        kit = kit_of({"deck": "vic_gallery"})
        w, h = 12, 5
        grid = [[1 + x // 4 for x in range(w)] for _ in range(h)]
        st = [Storey(grid, [Room("kitchen", 3 * lvl + k) for k in (1, 2, 3)],
                     windows=[(x, h, "N") for x in (2, 5, 9)], doors=[(6, h, "N")] if lvl == 0 else [])
              for lvl in range(3)]
        out, doors = {}, {}
        T._lay_flats_parts(st, kit, [], (6, h, "N"), {}, {}, out, doors)
        self.assertEqual(out[1][(5, h)], f"{R.FLATART_GALLERY_SHEET}_004")      # N side, mid
        self.assertEqual(out[0][(0, h)], f"{R.FLATART_GALLERY_SHEET}_006")      # a stair's foot
        self.assertTrue(any(k[0] == 1 for k in doors))


class Sheets(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheets(self):
        import numpy as np
        from PIL import Image
        for sheet, used in ((R.FLATART_SHEET, list(range(47))),
                            (R.FLATART_GALLERY_SHEET, list(range(16)))):
            path = os.path.join(SHEETS, "other", sheet + ".png")
            self.assertTrue(os.path.exists(path), path)
            a = np.asarray(Image.open(path).convert("RGBA"))
            self.assertEqual(a.shape[1], 8 * 128)
            self.assertLessEqual(a.shape[0], 32 * 256)                     # a sheet the game loads (8 x 32 at most)
            for i in used:
                r, c = divmod(i, 8)
                self.assertGreater((a[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128, 3] > 0).sum(), 20, (sheet, i))
            self.assertTrue(os.path.exists(os.path.join(SHEETS, "other", f"DEPTH_{sheet}.png")))
            slots = json.load(open(os.path.join(SHEETS, "other", sheet + ".slots.json"), encoding="utf-8"))
            if sheet == R.FLATART_GALLERY_SHEET:
                self.assertEqual(slots[0], {"props": [["collideW", ""]]})        # a wall edge's collision
                self.assertEqual(slots[4], {"props": [["collideN", ""]]})
            else:
                self.assertIn(["WestRoofB", ""], slots[3]["props"])              # a tower's roof
                self.assertIsNone(slots[0])
        for w in WALLS:
            p = os.path.join(SHEETS, "walls_house", w + ".png")
            self.assertTrue(os.path.exists(p), p)
            self.assertTrue(os.path.exists(p[:-4] + ".slots.json"))

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertEqual(len(order), len(set(order)))
        for s in NEW_SHEETS:
            self.assertIn(s, order)
            self.assertGreater(order.index(s), order.index("fixtures_balconies_uk_03"))


class Showcase(unittest.TestCase):
    def test_exhibits_show_the_details(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        try:
            import standard_houses as SH
        finally:
            sys.path.remove(os.path.join(AC, "showcase_map"))
        self.assertEqual(SH.FLAT_SHOW[("uk_flats_vic_mansion", "period")]["bay_tower"], "canted")
        self.assertTrue(SH.FLAT_SHOW[("uk_flats_vic_mansion", "period")]["turret"])
        self.assertEqual(SH.FLAT_SHOW[("uk_flats_vic_model", "period")], {"deck": "vic_gallery"})
        self.assertEqual(SH.FLAT_SHOW[("uk_flats_iw_council", "period")], {"deck": "iw_gallery"})
        self.assertEqual(SH.FLAT_SHOW[("uk_flats_iw_moderne", "period")]["corner"], "drum")
        self.assertEqual(SH.FLAT_SHOW[("uk_flats_60s_system", "period")], {"balcony": "festival"})
        self.assertGreaterEqual(SH.FLATS["uk_flats_vic_model"]["period"][0], T.FLATS_DECK_LEVELS)
        self.assertGreaterEqual(SH.FLATS["uk_flats_iw_council"]["period"][0], T.FLATS_DECK_LEVELS)


class References(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_hampshire_refs(self):
        ref = os.path.join(AC, "reference", "housing_periods")
        cat = json.load(open(os.path.join(ref, "catalogue.json"), encoding="utf-8"))["photos"]
        mine = [p for p in cat if p.get("folder") == "flats_periods" and p["local"][:2] in ("25", "26", "27", "28", "29", "30")]
        self.assertEqual(len(mine), 6)
        for p in mine:
            self.assertEqual((p["period"], p["use"], p["style_group"]), ("Flats", "look", "uk_flats_60s_system"))
            self.assertIn(p["licence"], ("CC BY-SA 2.0", "CC BY 2.0", "CC0", "Public domain"))
            self.assertTrue(p["author"] and p["page"].startswith("https://commons.wikimedia.org/wiki/File:"))
            self.assertIn("Hampshire", p["description"])
            self.assertTrue(os.path.exists(os.path.join(ref, p["folder"], p["local"])), p["local"])
        cfg = os.path.join(ukdirs.UK, "out", "session_2026-11-17b", "tools", "hp", "cfg.json")
        if os.path.exists(cfg):
            got = {c["style"]: c for c in json.load(open(cfg, encoding="utf-8"))}
            first = [os.path.basename(r["path"])[:2] for r in got["uk_flats_60s_system"]["refs"][:3]]
            self.assertEqual(first, ["25", "26", "27"])                          # the slide's first three
            self.assertTrue(any("bay tower" in n for n in got["uk_flats_vic_mansion"]["notes"]))


if __name__ == "__main__":
    unittest.main()
