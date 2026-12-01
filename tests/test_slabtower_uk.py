"""KnoxMap UK slabtower package (2026-11-18): the 1960s council slab block (palette uk_council_slab,
uk_council_slab_buff; export_regional.slab_entry: the tower's machinery with a long roof range) and
its recessed balconies (a style's flats "recess": regional_uk.slab_recess_kit, tbx._slab_recess /
_slab_lay: a square of the living room left out of it on each upper storey, its door, floor and
upstand), the roof canopy (tbx._slab_canopy), the new sheets, the showcase's two slabs and the
references. Run from Knoxmap:

    python -m unittest tests.test_slabtower_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or ukdirs.ASSETS or ""
BT_SRC = os.path.join(ukdirs.UK, "src")
sys.path[:0] = [PKG, BT_SRC, os.path.join(BT_SRC, "regional"), os.path.join(PKG, "tools")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
from knoxbuild.layout import build_building  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")
NEW_SHEETS = {"walls_house_uk_02_concrete_band_slab": "walls_house", "walls_house_uk_02_panel_dark_slab": "walls_house",
              "walls_house_uk_02_brick_buff_band_slab": "walls_house", "fixtures_slab_uk_01": "other"}
SLABS = ("uk_council_slab", "uk_council_slab_buff")


def styles():
    return {s["name"]: s for s in json.load(open(PALETTE, encoding="utf-8"))["palette"]["add"]}


def flats(recess=True, faces="SE"):
    f = {"balcony": None, "juliet": None, "panel": True, "door": "balcony_pw", "solid": "pw_panel"}
    if recess:                       # (walkable too: the recess takes the place of walkbal's balconies)
        f.update(recess=True, recess_faces=faces, walkable=True)
    return f


def block(seed=0, recess=True, faces="SE", w=24, h=10, levels=5):
    """A Build apartment block with recessed balconies: (its Building, its tbx text)."""
    f = flats(recess, faces)
    kit = R.flats_style({"flats": f}, dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick")), "apartment")
    b = build_building(w, h, levels=levels, seed=seed, kind="apartment")
    return b, T.render_tbx(b, "t", style=kit)


def floors(text):
    """[{(x, y): room}] per storey from the tbx text."""
    out = []
    for m in re.finditer(r"<rooms>\n(.*?)\n</rooms>", text, re.S):
        out.append({(x, y): int(v) for y, row in enumerate(m.group(1).split(",\n"))
                    for x, v in enumerate(row.rstrip(",").split(","))})
    return out


def size(text):
    m = re.search(r'<building version="[^"]*" width="(\d+)" height="(\d+)"', text)
    return int(m.group(1)), int(m.group(2))


class Palette(unittest.TestCase):
    def test_styles(self):
        s = styles()
        for name, wall in zip(SLABS, ("concrete_band_slab", "brick_buff_band_slab")):
            st = s[name]
            self.assertTrue(st["by_id_only"], name)
            self.assertTrue(st["wall"].startswith(f"walls_house_uk_02_{wall}_"), name)
            self.assertTrue(st["flats"]["recess"] is True and st["flats"]["canopy"], name)
            self.assertIn(st["wide_windows"], R.WIDE_WINDOWS)
            self.assertEqual(st["flat_tops"], "roofs_uk_02_felt_grey_022")       # the tower's walkable felt
            self.assertFalse(st["flats"].get("solid") or st["flats"].get("balcony"))
        self.assertEqual(s["uk_council_slab"]["upper_wall"], "walls_house_uk_02_panel_dark_slab")   # the long flank
        self.assertEqual(s["uk_council_slab"]["upper_sides"], "long")
        self.assertEqual(s["uk_council_slab"]["flats"]["recess_faces"], "E")         # the banded end
        self.assertEqual(s["uk_council_slab_buff"]["flats"]["recess_faces"], "SE")

    def test_by_id_only(self):
        pal = json.load(open(PALETTE, encoding="utf-8"))
        text = json.dumps({k: v for k, v in pal.items() if k not in ("palette", "about")})
        for name in SLABS:
            self.assertNotIn(f'"{name}"', text)
            self.assertIn(name, pal["palette"]["uk_stand_ins"])

    def test_option_on_the_tower_and_a_low_rise_block(self):
        s = styles()
        for name in ("uk_council_tower", "uk_flats_60s_system"):
            self.assertIn("recess", s[name]["flats"], name)
            self.assertIsInstance(s[name]["flats"]["recess"], (int, float))


class Export(unittest.TestCase):
    def test_slab_entry(self):
        e = X.slab_entry({"levels": 17, "roof": [[0, 0, 34, 12, "flat", 17]]}, "uk_council_slab_buff")
        self.assertEqual(e["style"], "uk_council_slab_buff")
        self.assertTrue(e["full_height"])
        self.assertEqual(e["tower"], {"plant": list(X.SLAB_PLANT)})
        self.assertEqual(X.slab_entry({})["style"], X.SLAB_STYLES[0])

    def test_roof_range_wall(self):
        e = X.slab_entry({"levels": 17, "roof": [[0, 0, 34, 12, "flat", 17]]}, "uk_council_slab")
        self.assertEqual(e["tower"]["plant_wall"], X.SLAB_PLANT_WALL["uk_council_slab"])
        self.assertNotIn("plant_wall", X.slab_entry({}, "uk_council_slab_buff")["tower"])
        e = dict(e, roof=[[10, 20, 34, 12, "flat", 17], [16, 22, 22, 7, "flat", 18]])
        acc = R.home_accents(None, e, None, None, 17)
        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0]["from_level"], 17)
        self.assertEqual(acc[0]["cells"], {(x, y) for x in range(6, 28) for y in range(2, 9)})
        self.assertEqual(acc[0]["entry"]["tiles"]["West"], "walls_house_uk_02_panel_dark_slab_000")
        self.assertEqual(R.home_accents(None, {"tower": {"plant": True}, "roof": e["roof"]}, None, None, 17), [])

    def test_long_roof_range_fits_a_corridor(self):
        roof = R.tower_roof({"roof": [[0, 0, 34, 12, "flat", 17]], "tower": {"plant": list(X.SLAB_PLANT)}},
                            0, 0, [[True] * 34 for _ in range(12)])
        plant = [p for p in roof if p[5] == 18]
        self.assertEqual(len(plant), 1)
        self.assertGreaterEqual(plant[0][2], int(0.6 * 34))       # layout._pick_corridor: 60% of the length

    def test_draw(self):
        on = X.flats_parts("900001", {"recess": True, "recess_faces": "S", "canopy": True})
        self.assertEqual((on["recess"], on["recess_faces"], on["canopy"]), (True, "S", True))
        self.assertNotIn("recess", X.flats_parts("900001", {"recess": 0.0}))
        got = sum(bool(X.flats_parts(str(i), {"recess": 0.3}).get("recess")) for i in range(400))
        self.assertTrue(80 < got < 160, got)                     # a share, by the block's hash
        self.assertNotIn("recess", X.flats_parts("900001", {"balcony": {"pw_steel": 1.0}}))


class Kit(unittest.TestCase):
    def test_kit(self):
        k = R.slab_recess_kit({"recess": True, "recess_faces": "S"})
        self.assertEqual(k["faces"], ("N",))
        self.assertEqual(R.slab_recess_kit({"recess": True})["faces"], ("N", "W"))
        self.assertEqual(k["upstand"]["plain"], {"W": f"{R.SLAB_SHEET}_000", "N": f"{R.SLAB_SHEET}_001"})
        self.assertEqual(k["recess"]["N"], (f"{R.SLAB_SHEET}_{R.SLAB_RECESS + 1:03d}", f"{R.SLAB_SHEET}_{R.SLAB_RECESS + 3:03d}"))
        self.assertEqual(k["door"], R.flat_door("balcony_pw"))
        self.assertIsNone(R.slab_recess_kit({"recess": False}))
        self.assertIsNone(R.slab_recess_kit(None))

    def test_no_projecting_balconies_with_it(self):
        f = flats()
        kit = R.flats2_kit(f, R.flats_kit(f))
        self.assertTrue(kit["recess"])
        self.assertFalse(kit.get("balcony") or kit.get("juliet") or kit.get("walkable"))
        f2 = flats(recess=False)
        self.assertTrue(R.flats2_kit(f2, R.flats_kit(f2)).get("balcony"))        # unchanged without it
        deck = dict(f, deck="pw_deck")
        self.assertNotIn("recess", R.flats2_kit(deck, R.flats_kit(deck)))       # deck access wins

    def test_canopy(self):
        kit = R.flats2_kit({"canopy": True}, None)
        self.assertEqual(kit["canopy"], (f"{R.SLAB_SHEET}_{R.SLAB_CANOPY:03d}", f"{R.SLAB_SHEET}_{R.SLAB_CANOPY + 1:03d}"))


class Recess(unittest.TestCase):
    def setUp(self):
        self.b, self.text = block(0)
        self.off = block(0, recess=False)[1]
        self.fl = floors(self.text)
        self.fl_off = floors(self.off)
        self.w, self.h = size(self.text)

    def cut(self):
        """{level: squares left out of the rooms}"""
        return {z: {sq for sq, v in self.fl[z].items() if v == 0 and self.fl_off[z][sq]} for z in range(len(self.fl))}

    def test_squares_cut_on_upper_storeys_only(self):
        cut = self.cut()
        self.assertFalse(cut[0])                                  # the ground floor whole
        self.assertTrue(all(cut[z] for z in range(1, 4)), cut)
        self.assertFalse(cut[4])                                  # not a tower: none under its own roof
        self.assertEqual(self.fl[0], self.fl_off[0])
        for z in range(1, 4):
            for x, y in cut[z]:
                self.assertTrue(y == self.h - 1 or x == self.w - 1, (z, x, y))   # on the S or E front
                along, n = (x, self.w) if y == self.h - 1 else (y, self.h)
                self.assertTrue(T.SLAB_CORNER <= along <= n - 1 - T.SLAB_CORNER, (z, x, y))   # a bay from the corner

    def test_no_padding(self):
        self.assertEqual(size(self.text), size(self.off))         # inside the building: no pad

    def test_rooms_round_it(self):
        for z, sqs in self.cut().items():
            for x, y in sqs:
                if y == self.h - 1:
                    back, sides = (x, y - 1), ((x - 1, y), (x + 1, y))
                else:
                    back, sides = (x - 1, y), ((x, y - 1), (x, y + 1))
                self.assertTrue(self.fl[z][back], (z, back))                       # the door's inside
                for s in sides:                                                    # side walls: a room or the recess
                    self.assertTrue(self.fl[z].get(s) or s in sqs, (z, s))

    def test_pieces_in_the_lots(self):
        tb = BT.parse_tbx(self.text)
        for z, sqs in self.cut().items():
            layers = BT.level_layers(tb, z)
            for x, y in sqs:
                here = layers[(x, y)]
                self.assertEqual(here[0], ("floor", "invisible_01_0"), (z, x, y))   # walkable, first
                self.assertTrue(any(t.startswith(R.SLAB_SHEET) for _c, t in here))   # its drawn floor and shade
                out = (x, y + 1) if y == self.h - 1 else (x + 1, y)
                ups = [t for _c, t in layers[out] if t.startswith(R.SLAB_SHEET)]
                self.assertEqual(len(ups), 1, (z, out))
                self.assertLess(int(ups[0].rsplit("_", 1)[1]), R.SLAB_RECESS)      # an upstand
            doors = [t for _c, t in layers[min(sqs)] if t.startswith(R.FLAT_DOOR_SHEET)] if sqs else []
            if sqs:
                self.assertTrue(doors, z)

    def test_door_objects(self):
        tb = BT.parse_tbx(self.text)
        for z, sqs in self.cut().items():
            objs = [o for o in tb.floors[z].objects if o.get("type") == "door"]
            for x, y in sqs:
                d = "N" if y == self.h - 1 else "W"
                on = [o for o in objs if (int(o["x"]), int(o["y"]), o["dir"]) == (x, y, d)]
                ws = [o for o in tb.floors[z].objects if o.get("type") == "window"
                      and (int(o["x"]), int(o["y"]), o["dir"]) == (x, y, d)]
                self.assertEqual(len(on) + len(ws), 1, (z, x, y))                  # a door, or a window beside it

    def test_one_a_flat_and_faces(self):
        b, text = block(0, faces="S")
        fl = floors(text)
        w, h = size(text)
        for z in range(1, 5):
            cut = [sq for sq, v in fl[z].items() if v == 0 and self.fl_off[z][sq]]
            self.assertTrue(all(y == h - 1 for _x, y in cut), cut)

    def test_off_is_unchanged(self):
        f = {"balcony": None, "juliet": None, "panel": True, "door": "balcony_pw", "solid": "pw_panel"}
        style = R.flats_style({"flats": f}, dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick")), "apartment")
        style0 = R.flats_style({"flats": dict(f, recess=False)}, dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick")),
                               "apartment")
        b1 = build_building(24, 10, levels=5, seed=0, kind="apartment")
        b2 = build_building(24, 10, levels=5, seed=0, kind="apartment")
        self.assertEqual(T.render_tbx(b1, "t", style=style), T.render_tbx(b2, "t", style=style0))

    def test_valid_for_buildinged(self):
        import validate_tbx as V
        for seed in (0, 3, 7):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "t.tbx")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(block(seed)[1])
                self.assertEqual(V.check(path, flaws=False), [], seed)

    def test_rooms_stay_whole(self):
        for z in range(1, 5):
            rooms = {}
            for sq, v in self.fl[z].items():
                if v:
                    rooms.setdefault(v, set()).add(sq)
            for v, sqs in rooms.items():
                seen, todo = set(), [min(sqs)]
                while todo:
                    c = todo.pop()
                    if c in seen or c not in sqs:
                        continue
                    seen.add(c)
                    todo += [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
                self.assertEqual(seen, sqs, (z, v))


class Canopy(unittest.TestCase):
    def test_near_faces_only(self):
        main = [[True] * 6 for _ in range(4)]
        plan = {"level_masks": [main, main]}
        style = {"blank_from": 2, "tower_faces": ("S", "E", "N", "W"),
                 "flats_parts": {"canopy": ("cw", "cn")}}
        tiles = {}
        painted = T._tower_parapet({}, plan, style, tiles)
        painted = T._slab_canopy(painted, plan, style, tiles)
        north = painted[2][T.TOWER_PARAPET_LAYER]
        self.assertEqual({k for k, v in north.items() if v == "cn"}, {(x, 4) for x in range(6)})     # the south edge
        self.assertEqual({k for k, v in north.items() if v == T.TOWER_PARAPET[1]}, {(x, 0) for x in range(6)})
        self.assertEqual({k for k, v in tiles[2].items() if v == "cw"}, {(6, y) for y in range(4)})  # the east edge
        self.assertEqual({k for k, v in tiles[2].items() if v == T.TOWER_PARAPET[0]}, {(0, y) for y in range(4)})
        self.assertEqual(T._slab_canopy({}, plan, {"blank_from": 2}, {}), {})

    def test_trims_round_the_recess_taken_off(self):
        """_lay_trims takes a balcony for a roof: its parapet at the open front and on the roof floor
        over a top-storey balcony go; the trims elsewhere stay."""
        slab = {"recess": [(1, [(3, 3)], "N"), (2, [(5, 2)], "W")]}
        tiles = {1: {(3, 3): "wall_trim_uk_01_015", (3, 4): "wall_trim_uk_01_015", (0, 4): "wall_trim_uk_01_015"},
                 2: {(3, 3): "wall_trim_uk_01_014", (6, 2): "wall_trim_uk_01_014", (5, 2): "x_other_1"},
                 3: {(5, 2): "wall_trim_uk_01_014"}}
        T._slab_canopy({}, None, {}, tiles, slab)
        self.assertEqual(tiles, {1: {(0, 4): "wall_trim_uk_01_015"}, 2: {(5, 2): "x_other_1"}, 3: {}})


class Art(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheets(self):
        from PIL import Image
        import numpy as np
        for sheet, folder in NEW_SHEETS.items():
            path = os.path.join(SHEETS, folder, sheet + ".png")
            self.assertTrue(os.path.exists(path), path)
            im = Image.open(path)
            self.assertTrue(im.getbbox(), sheet)
            self.assertLessEqual(im.width // 128, 8)                       # the game's sheet limits
            self.assertLessEqual(im.height // 256, 32)
        a = np.asarray(Image.open(os.path.join(SHEETS, "other", R.SLAB_SHEET + ".png")).convert("RGBA"))
        self.assertEqual(a.shape[:2], (512, 1024))
        for i in range(16):                                                 # no blank slot (pack.py keeps them)
            r, c = divmod(i, 8)
            self.assertTrue(a[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128, 3].any(), i)
        self.assertTrue(os.path.exists(os.path.join(SHEETS, "other", f"DEPTH_{R.SLAB_SHEET}.png")))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_collision(self):
        slots = json.load(open(os.path.join(SHEETS, "other", R.SLAB_SHEET + ".slots.json"), encoding="utf-8"))
        for i in list(range(0, R.SLAB_RECESS)) + [R.SLAB_CANOPY, R.SLAB_CANOPY + 1]:
            props = dict(map(tuple, slots[i]["props"]))
            self.assertEqual(set(props), {"collideW", "transparentW", "HoppableW"} if i % 2 == 0 else {"collideN", "transparentN", "HoppableN"}, i)   # never Hoppable
        for i in range(R.SLAB_RECESS, R.SLAB_RECESS + 4):
            self.assertIsNone(slots[i])

    def test_maker_matches_build(self):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import slab_tower as S
        finally:
            sys.path.remove(os.path.join(AC, "housing_kit"))
        self.assertEqual(S.UPSTANDS, R.SLAB_UPSTANDS)
        self.assertEqual((S.RECESS, S.CANOPY, S.SHEET), (R.SLAB_RECESS, R.SLAB_CANOPY, R.SLAB_SHEET))
        self.assertEqual(S.WALL_SHEETS, [s for s in NEW_SHEETS if s.startswith("walls_")])

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        for s in NEW_SHEETS:
            self.assertIn(s, order)
            self.assertGreater(order.index(s), order.index("fixtures_tower_uk_01"))

    def test_drawn_after_the_doors(self):
        self.assertTrue(R.SLAB_SHEET + "_" in BT.ED5_SHEETS)


class Showcase(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        import standard_houses as SH
        self.SH = SH

    def tearDown(self):
        sys.path.remove(os.path.join(AC, "showcase_map"))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_exhibits(self):
        SH = self.SH
        plan = SH.plan()
        slabs = [e for e in plan if e["kind"] == "slab"]
        self.assertEqual([e["style"] for e in slabs], list(SLABS))
        self.assertIn("slab", SH.KIND_LABEL)
        others = [e for e in plan if e["kind"] != "slab"]
        for e in slabs:
            self.assertEqual(e["era"], SH.FLATS_ERA)
            self.assertGreaterEqual(SH.FLATS[e["style"]]["slab"][0], 11)
            px, py, pw, ph = e["plot"]
            self.assertLess(pw, 2 * SH.PITCH)
            hx, hy, hw, hh = e["house"]
            self.assertTrue(px <= hx and hx + hw <= px + pw and py <= hy and hy + hh <= py + ph)
            self.assertEqual(e["houses"][0]["box"], e["house"])
            for o in others + [s for s in slabs if s is not e]:                    # no plot overlaps another
                ox, oy, ow, oh = o["plot"]
                self.assertFalse(px < ox + ow and ox < px + pw and py < oy + oh and oy < py + ph, (e["style"], o["style"]))
        self.assertEqual(plan[-len(slabs):], slabs)                                 # last: no other plot moved

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_setting(self):
        SH = self.SH
        e = next(e for e in SH.plan() if e["kind"] == "slab")
        ground = SH.slab_setting(e)
        hx, hy, hw, hh = (e["house"][0] - e["plot"][0], e["house"][1] - e["plot"][1], e["house"][2], e["house"][3])
        for (x, y), ts in ground.items():
            self.assertEqual(ts[0], SH.TARMAC)
            self.assertFalse(hx <= x < hx + hw and hy <= y < hy + hh)
            self.assertTrue(0 <= x < e["plot"][2] and 0 <= y < e["plot"][3])
        self.assertFalse(set(SH.slab_dryers(e)) & set(ground))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_deck_label(self):
        deck = open(os.path.join(ukdirs.UK, "out", "session_2026-11-17b", "tools", "build_deck.py"),
                    encoding="utf-8").read()
        self.assertIn('"slab": "council slab block"', deck)


class References(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_catalogue(self):
        ref = os.path.join(AC, "reference", "housing_periods")
        cat = json.load(open(os.path.join(ref, "catalogue.json"), encoding="utf-8"))["photos"]
        slabs = [p for p in cat if p.get("folder") == "council_slabs"]
        self.assertGreaterEqual(len(slabs), 6)
        self.assertGreaterEqual(sum(("Portsmouth" in p["description"] or "Southampton" in p["description"])
                                    for p in slabs), 3)
        for p in slabs:
            self.assertTrue(os.path.exists(os.path.join(ref, "council_slabs", p["local"])), p["local"])
            self.assertEqual((p["use"], p["period"]), ("look", "Flats"))
            self.assertTrue(p["licence"].startswith("CC BY") and p["author"], p["local"])

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_deck_refs_and_sources(self):
        cfg_path = os.path.join(ukdirs.UK, "out", "session_2026-11-17b", "tools", "hp", "cfg.json")
        cfg = {c["style"]: c for c in json.load(open(cfg_path, encoding="utf-8"))}
        for name in SLABS:
            self.assertEqual(len(cfg[name]["refs"]), 3)
            for r in cfg[name]["refs"]:
                self.assertTrue(os.path.exists(os.path.normpath(os.path.join(os.path.dirname(cfg_path), r["path"]))))
        self.assertIn("council_slabs", open(os.path.join(MAPPING, "SOURCES.md"), encoding="utf-8").read())


if __name__ == "__main__":
    unittest.main()
