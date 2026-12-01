"""KnoxMap UK flats2 package (2026-11-17): doors onto balconies, solid balconies, deck access, the
post-war block's flat roof, buff brick and glazed communal door, the Edwardian blocks' lookup and
bands, the House-certificate fix in area/subtypes.py, and a block's drying green and bin store.
Run from Knoxmap:

    python -m unittest tests.test_flats2_uk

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
sys.path.insert(0, PKG)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
AC = os.environ.get("KNOX_ASSET_CREATOR") or ukdirs.ASSETS or ""
BT_SRC = os.path.join(ukdirs.UK, "src")
sys.path[:0] = [PKG, BT_SRC, os.path.join(BT_SRC, "regional"), os.path.join(BT_SRC, "area"),
                os.path.join(BT_SRC, "gardens")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import assets_uk as AU  # noqa: E402
import export_regional as X  # noqa: E402
import subtypes as ST  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
GARDENS = os.path.join(BT_SRC, "gardens", "gardens.json")
SHEETS = os.path.join(AC, "Tile_creator", "build", "sheets")
FLAT_STYLES = ("uk_flats_pw", "uk_flats_80s", "uk_flats_80s_red", "uk_flats_edwardian")
NEW_SHEETS = ("walls_house_uk_02_brick_buff_pw_band", "doors_balcony_uk_01", "fixtures_balconies_uk_02",
              "fixtures_flats_yard_uk_01", "roofs_flat_uk_01")


def palette():
    return json.load(open(PALETTE, encoding="utf-8"))


def styles():
    return {s["name"]: s for s in palette()["palette"]["add"]}


class Room:
    def __init__(self, kind, unit=0):
        self.kind, self.unit = kind, unit


class Storey:
    def __init__(self, grid, rooms, windows=(), doors=(), party=()):
        self.grid, self.rooms, self.windows, self.doors, self.party = grid, rooms, list(windows), list(doors), set(party)
        self.furniture = []


def block(w=8, h=4, levels=2, kinds=("livingroom", "bedroom")):
    """As test_flats_uk's: two flats a storey side by side, south front windows at x 1 and 5."""
    grid = [[1 if x < w // 2 else 2 for x in range(w)] for _ in range(h)]
    out = []
    for lvl in range(levels):
        rooms = [Room(kinds[0], 2 * lvl + 1), Room(kinds[1], 2 * lvl + 2)]
        out.append(Storey(grid, rooms, windows=[(1, h, "N"), (5, h, "N"), (2, 0, "N")],
                          doors=[(3, h, "N")] if lvl == 0 else []))
    return out


class Palette(unittest.TestCase):
    def test_flats_keys(self):
        st = styles()
        gardens = json.load(open(GARDENS, encoding="utf-8"))["types"]
        for name in FLAT_STYLES:
            f = st[name]["flats"]
            self.assertTrue(set(f.get("solid") or {}) <= set(R.FLAT_SOLIDS), name)
            self.assertTrue(set(f.get("deck") or {}) <= set(R.FLAT_DECKS), name)
            self.assertIn(f.get("door"), R.FLAT_DOORS, name)
            self.assertIn(f.get("green"), gardens, name)
            shares = sum((f.get(k) or {}).get(kk, 0) for k in ("balcony", "solid", "deck", "juliet")
                         for kk in (f.get(k) or {}))
            self.assertLessEqual(shares, 1.0, name)
        pw = st["uk_flats_pw"]
        self.assertTrue(pw["wall"].startswith("walls_house_uk_02_brick_buff_pw_band"))
        self.assertEqual(pw["flats"].get("roof"), "flat")
        self.assertEqual(pw.get("flat_tops"), "roofs_flat_uk_01_000")              # felt, not the tar slabs
        self.assertEqual(pw["flats"].get("entrance"), "communal_glazed")
        self.assertNotIn("pw_steel", pw["flats"].get("balcony") or {})          # solid fronts, not open steel
        self.assertEqual(st["uk_flats_edwardian"]["flats"].get("bands"), "every")

    def test_look_rule(self):
        rules = palette()["look_rules"]
        row = {"look": "flats_period", "era": "1900_1929", "epc_type": "Flat", "uprn_count": "13"}
        self.assertEqual(X.look_rule(rules, row), ["uk_flats_edwardian"])
        self.assertIsNone(X.look_rule(rules, dict(row, uprn_count="5")))        # a conversion's size
        self.assertIsNone(X.look_rule(rules, dict(row, epc_type="House")))
        self.assertIsNone(X.look_rule(rules, dict(row, era="1930_1949")))     # inter-war
        self.assertIsNone(X.look_rule(rules, dict(row, look="flats_conversion")))
        self.assertIsNone(X.look_rule(None, row))


class Subtypes(unittest.TestCase):
    def b(self, **k):
        return dict({"form": "multi_unit", "era": "1900_1929", "epc_type": "House", "epc_form": "Mid-Terrace",
                     "area_m2": 200.0}, **k)

    def test_house_certificate_wins(self):
        self.assertEqual(ST.subtype_of(self.b())[0], "edw_terrace")
        self.assertEqual(ST.subtype_of(self.b(era="pre1900"))[0], "vic_terrace")
        self.assertEqual(ST.subtype_of(self.b(epc_type="Flat"))[0], "flats_period")
        self.assertEqual(ST.subtype_of(self.b(epc_type=""))[0], "flats_period")        # no certificate
        self.assertEqual(ST.subtype_of(self.b(era="1967_1982"))[0], "e70_terrace")


class Parts(unittest.TestCase):
    def test_flats_parts_new_keys(self):
        f = styles()["uk_flats_pw"]["flats"]
        got = [X.flats_parts(str(i), f) for i in range(2000)]
        for k, share in (("deck", 0.15), ("solid", 0.65)):
            n = sum(bool(g.get(k)) for g in got) / len(got)
            self.assertAlmostEqual(n, share + (0.15 if k == "solid" else 0), delta=0.05)   # a deck keeps a solid fallback
        self.assertTrue(all(g["door"] == "balcony_pw" and g["roof"] == "flat" for g in got))
        self.assertEqual(X.flats_parts("1", {"panel": True}), {"balcony": None, "juliet": None, "panel": True})

    def test_flat_roof_by_lidar(self):
        self.assertTrue(X.flats_pitched({"roof_shape": "gable"}))
        self.assertTrue(X.flats_pitched({"roof_shape": "complex", "pitch_deg": "30"}))
        self.assertFalse(X.flats_pitched({"roof_shape": "complex", "pitch_deg": "8"}))
        self.assertFalse(X.flats_pitched({"roof_shape": "flat"}))
        self.assertFalse(X.flats_pitched(None))
        area = tempfile.mkdtemp()
        with open(os.path.join(area, "roofs.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["osm_id", "roof_shape", "pitch_deg"])
            w.writeheader()
            w.writerow({"osm_id": "2", "roof_shape": "gable", "pitch_deg": "30"})
        out = {"1": {"style": "uk_flats_pw", "levels": 3}, "2": {"style": "uk_flats_pw", "levels": 3}}
        feats = [{"properties": {"osm_id": k, "knox_dwelling": "flats"}, "geometry": None} for k in out]
        X.house_parts(out, palette(), area, feats)
        self.assertTrue(out["1"].get("flat_roof"))
        self.assertEqual(out["1"]["wall_trim"].get("cornice"), X.FLATS_FASCIA)
        self.assertFalse(out["2"].get("flat_roof"))                              # the LiDAR's pitch stays


class Kit(unittest.TestCase):
    def test_flats2_kit(self):
        f = {"balcony": None, "juliet": None, "panel": True, "solid": "pw_brick", "door": "balcony_pw",
             "entrance": "communal_glazed", "roof": "flat", "green": "drying_green"}
        kit = R.flats2_kit(f, R.flats_kit(f))
        self.assertEqual(kit["balcony"]["W"]["mid"], f"{R.FLATS2_SHEET}_008")
        self.assertEqual(kit["balcony"]["N"]["single"], f"{R.FLATS2_SHEET}_015")
        self.assertEqual(kit["door"]["tiles"]["West"], f"{R.FLAT_DOOR_SHEET}_008")
        self.assertEqual(kit["entrance"]["tiles"]["NorthOpen"], f"{R.FLAT_DOOR_SHEET}_015")
        self.assertTrue(kit["roof_flat"])
        self.assertEqual(kit["green"], "drying_green")
        deck = R.flats2_kit({"deck": "pw_deck"}, None)["deck"]
        self.assertEqual(deck["W"]["mid"], f"{R.FLATS2_SHEET}_024")
        self.assertEqual(deck["N"]["stair_top"], f"{R.FLATS2_SHEET}_031")
        jul = {"juliet": "iron", "door": "french_timber"}
        self.assertEqual(R.flats2_kit(jul, R.flats_kit(jul))["juliet"]["N"], f"{R.FLATS2_SHEET}_019")
        self.assertEqual(R.flats_kit({"juliet": "iron"})["juliet"]["N"], "fixtures_balconies_uk_01_027")   # no door
        self.assertIsNone(R.flats2_kit({}, None))

    def test_flats_style_flat_roof(self):
        style = {"roof": {"peaked": True}}
        e = {"flats": {"solid": "pw_panel", "roof": "flat"}}
        self.assertFalse(R.flats_style(e, style, "apartment")["roof"]["peaked"])     # no LiDAR plan: flat
        self.assertTrue(R.flats_style(dict(e, roof=[[0, 0, 4, 4, "WE", 2]]), style, "apartment")["roof"]["peaked"])
        self.assertTrue(R.flats_style(e, style, None)["roof"]["peaked"])             # a house

    def test_drawing_order_and_uk_keys(self):
        self.assertTrue(f"{R.FLATS2_SHEET}_000".startswith(BT.ED5_SHEETS))
        self.assertIn("flats", AU.UK_KEYS)


class Lay(unittest.TestCase):
    def test_balcony_door(self):
        st = block()
        kit = R.flats2_kit({"balcony": "pw_steel", "door": "balcony_pw"}, R.flats_kit({"balcony": "pw_steel"}))
        out, doors = {}, {}
        T._lay_flats_parts(st, kit, [], None, {}, {}, out, doors)
        self.assertEqual(set(doors), {(1, 1, 4, "N"), (1, 5, 4, "N")})
        self.assertNotIn((1, 4, "N"), st[1].windows)
        self.assertIn((1, 4, "N"), st[1].doors)
        self.assertIn((2, 0, "N"), st[1].windows)                       # the north front's window stays
        self.assertEqual(out[1][(1, 4)], kit["balcony"]["N"]["single"])        # centred on its door
        T._lay_flats_parts(block(), kit, [], None, {}, {}, {})        # (no doors_out: windows stay)

    def test_wide_pair_and_tower(self):
        """A pair of windows (a wide window) gets one balcony over both and a door in each; on an
        11-storey tower every upper storey's balcony stacks on its own openings, on the S and E faces."""
        kit = R.flats2_kit({"balcony": "pw_steel"}, R.flats_kit({"balcony": "pw_steel"}))
        self.assertEqual(kit["door"], R.flat_door("balcony_pw"))          # a door by the kind, no style door
        w, h = 10, 8
        grid = [[1 if x < 5 else 2 for x in range(w)] for _ in range(h)]
        st = [Storey(grid, [Room("livingroom", 2 * lvl + 1), Room("bedroom", 2 * lvl + 2)],
                     windows=[(1, h, "N"), (2, h, "N"), (w, 2, "W"), (w, 6, "W")]) for lvl in range(11)]
        out, doors = {}, {}
        T._lay_flats_parts(st, kit, [], None, {}, {}, out, doors)
        for lvl in range(1, 11):
            self.assertEqual(out[lvl][(1, h)], kit["balcony"]["N"]["start"], lvl)
            self.assertEqual(out[lvl][(2, h)], kit["balcony"]["N"]["end"], lvl)
            self.assertEqual(out[lvl][(w, 2)], kit["balcony"]["W"]["single"], lvl)       # the east face
            self.assertNotIn((w, 6), out[lvl])                                          # one a flat a storey
            for opening in ((1, h, "N"), (2, h, "N"), (w, 2, "W")):
                self.assertIn((lvl, *opening), doors)
                self.assertIn(opening, st[lvl].doors)
            self.assertNotIn((3, h), out[lvl])
            self.assertNotIn((6, h), out[lvl])
        self.assertNotIn(0, out)                                       # never the ground floor

    def test_juliet_door(self):
        f = {"juliet": "black", "door": "french_upvc"}
        kit = R.flats2_kit(f, R.flats_kit(f))
        st = block(levels=3)
        out, doors = {}, {}
        T._lay_flats_parts(st, kit, [], None, {}, {}, out, doors)
        self.assertEqual(out[2][(1, 4)], kit["juliet"]["N"])
        self.assertEqual(doors[(2, 1, 4, "N")], kit["door"])

    def test_deck(self):
        kit = R.flats2_kit({"deck": "pw_deck", "door": "balcony_pw"}, None)
        w, h = 12, 5
        grid = [[1 + x // 4 for x in range(w)] for _ in range(h)]
        st = [Storey(grid, [Room("kitchen", 3 * lvl + k) for k in (1, 2, 3)],
                     windows=[(x, h, "N") for x in (2, 5, 9)], doors=[(6, h, "N")] if lvl == 0 else [])
              for lvl in range(3)]
        out, doors = {}, {}
        T._lay_flats_parts(st, kit, [], (6, h, "N"), {}, {}, out, doors)
        deck = kit["deck"]["N"]
        self.assertEqual(out[0][(0, h)], deck["stair"])                 # the stair's foot at each end
        self.assertEqual(out[0][(w - 1, h)], deck["stair"])
        self.assertEqual(out[1][(5, h)], deck["mid"])
        self.assertEqual(out[2][(5, h)], deck["mid_top"])
        self.assertEqual(out[2][(0, h)], deck["stair_top"])
        self.assertEqual(len([k for k in doors if k[0] == 1]), 3)       # each flat its door on the deck
        self.assertEqual(doors[(1, 2, h, "N")], kit["deck_door"])
        # a front over the pavement: no deck (the balconies' fallback); paving at its ends shortens it
        out = {}
        st = [Storey(grid, [Room("kitchen", 1)] * 3, windows=[(5, h, "N")]) for _ in range(3)]
        self.assertFalse(T._lay_flats_deck(st, kit, {(x, h) for x in range(w)}, None, {}, out, {}))
        self.assertEqual(out, {})
        self.assertFalse(T._lay_flats_deck(st[:2], kit, set(), None, {}, {}, {}))   # two storeys

    def test_bands_every_floor(self):
        grid = [[1] * 4 for _ in range(3)]
        st = [Storey(grid, [Room("livingroom")]) for _ in range(3)]
        trims = {"band": ("b_W", "b_N")}
        ut = {}
        T._lay_trims(st, 4, 3, trims, ut)
        self.assertNotIn(2, ut)
        ut = {}
        T._lay_trims(st, 4, 3, dict(trims, band_every=True), ut)
        self.assertEqual(ut[2][(1, 3)], "b_N")
        self.assertEqual(ut[1][(1, 3)], "b_N")


class Gardens(unittest.TestCase):
    def test_green_chosen_and_dressed(self):
        import numpy as np
        import garden_layout as L
        import dress as D
        house = np.zeros((16, 22), bool)
        house[0:5, 3:19] = True
        garden = np.zeros((16, 22), bool)
        garden[5:15, 1:21] = True
        g = {"file": "t.tbx", "style": "uk_flats_pw", "era": "flats", "green": "drying_green", "form": "detached",
             "area": int(garden.sum()), "origin": (0, 0), "garden": garden, "paved": np.zeros_like(garden),
             "trees": np.zeros_like(garden), "house": house, "doors": [(10, 5)]}
        self.assertEqual(L.choose_type(g), "drying_green")
        self.assertNotEqual(L.choose_type(dict(g, green="")), "drying_green")
        plan = L.layout(g, "drying_green")
        self.assertIn("drying_posts", [z[0] for z in plan.zones])
        _g, _v, pieces, _h = D.dress(plan, g, (0, 0), 3)
        names = [t[4] for p in pieces for t in p]
        self.assertTrue(any(n.startswith(D.YD) for n in names))
        self.assertFalse(any("wheelie" in n or n.startswith(D.G1 + "1") and n[len(D.G1):] in ("12", "13", "14", "15")
                             for n in names))                     # no green recycling bins (1993)

    def test_build_rows_carry_green(self):
        src = open(os.path.join(PKG, "knoxbuild", "build.py"), encoding="utf-8").read()
        self.assertIn('"green": (style.get("flats_parts") or {}).get("green")', src)


class Art(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheets(self):
        import glob
        import numpy as np
        from PIL import Image
        sizes = {"doors_balcony_uk_01": 24, "fixtures_balconies_uk_02": 32, "fixtures_flats_yard_uk_01": 24,
                 "walls_house_uk_02_brick_buff_pw_band": 120, "roofs_flat_uk_01": 8}
        for name, n in sizes.items():
            got = glob.glob(os.path.join(SHEETS, "*", name + ".png"))
            self.assertEqual(len(got), 1, name)
            slots = json.load(open(got[0][:-4] + ".slots.json", encoding="utf-8"))
            self.assertEqual(len(slots), n, name)
            a = np.asarray(Image.open(got[0]).convert("RGBA"))
            for i in range(n):
                if name == "fixtures_balconies_uk_02" and 20 <= i < 24:
                    continue
                if name.startswith("walls_"):
                    continue                    # (the wall kit: some vanilla cap outlines are empty)
                r, c = divmod(i, 8)
                self.assertGreater((a[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128, 3] > 0).sum(), 20, (name, i))
        doors = json.load(open(glob.glob(os.path.join(SHEETS, "*", "doors_balcony_uk_01.slots.json"))[0]))
        self.assertEqual(doors[:4], [f"fixtures_doors_01_{i}" for i in range(4)])     # vanilla door properties
        bal = json.load(open(glob.glob(os.path.join(SHEETS, "*", "fixtures_balconies_uk_02.slots.json"))[0]))
        self.assertEqual(bal[0]["props"], [["collideW", ""]])
        self.assertEqual(bal[4]["props"], [["collideN", ""]])
        self.assertEqual(bal[17]["props"], [["collideN", ""]])
        old = json.load(open(glob.glob(os.path.join(SHEETS, "*", "fixtures_balconies_uk_01.slots.json"))[0]))
        self.assertEqual(old[0]["props"], [["collideW", ""]])                         # flats' balconies too
        self.assertIsNone(old[28])                                                   # (the entry panel)

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        at = [order.index(s) for s in NEW_SHEETS]
        self.assertGreater(min(at), order.index("fixtures_balconies_uk_01"))

    def test_maker_kinds_match_build(self):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import flats2_parts as P
        finally:
            sys.path.pop(0)
        self.assertEqual(P.DOORS, R.FLAT_DOORS)
        self.assertEqual(P.SOLIDS, R.FLAT_SOLIDS)
        self.assertEqual(P.DECKS, R.FLAT_DECKS)
        self.assertEqual(P.DECK_PIECES, R.FLAT_DECK_PIECES)


class Showcase(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_new_exhibits(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        try:
            import standard_houses as SH
        finally:
            sys.path.remove(os.path.join(AC, "showcase_map"))
        self.assertIn("deck", SH.FLATS["uk_flats_pw"])
        self.assertEqual(SH.FLAT_SHOW[("uk_flats_pw", "deck")], {"deck": "pw_deck"})
        self.assertEqual(SH.FLAT_SHOW[("uk_flats_pw", "block")], {"solid": "pw_panel"})
        kinds = {(e["style"], e["kind"]) for e in SH.plan()}
        self.assertIn(("uk_flats_pw", "deck"), kinds)
        self.assertIn(("uk_flats_pw", "block4"), kinds)

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_reference(self):
        ref = os.path.join(AC, "reference", "housing_periods")
        cat = json.load(open(os.path.join(ref, "catalogue.json"), encoding="utf-8"))["photos"]
        p = [x for x in cat if x.get("style_group") == "council_drying_green"]
        self.assertEqual(len(p), 1)
        self.assertTrue(os.path.exists(os.path.join(ref, p[0]["folder"], p[0]["local"])))
        self.assertEqual(p[0]["period"], "Flats")


if __name__ == "__main__":
    unittest.main()
