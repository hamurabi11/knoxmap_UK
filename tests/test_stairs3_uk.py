"""KnoxMap UK stairs3 package (2026-11-18): real outside stairs and walkable walkways on deck-access and
gallery blocks (a style's flats "stairs3"; five stair designs, else a door from the communal stair
inside). Run from Knoxmap:

    python -m unittest tests.test_stairs3_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy); KNOX_STAIRS3_SHEETS
the folder holding the built stairs sheets (default: its Tile_creator/build/sheets/other).
"""
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
BT_SRC = os.path.join(MAPPING, "Building_types", "src")
sys.path[:0] = [PKG, BT_SRC, os.path.join(BT_SRC, "regional"), os.path.join(PKG, "tools")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
from knoxbuild.layout import build_building  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(MAPPING, "Building_types", "palettes", "english.json")
SHEETS = os.environ.get("KNOX_STAIRS3_SHEETS") or os.path.join(AC, "Tile_creator", "build", "sheets", "other")
STYLES = ("uk_flats_pw", "uk_flats_iw_council", "uk_flats_vic_model")
DECK_OF = {"front_flight": "pw_deck", "central_iron": "vic_gallery", "out_flight": "pw_deck",
           "tower_open": "pw_deck", "tower_brick": "iw_gallery", "inner": "pw_deck"}


def maker():
    sys.path.insert(0, os.path.join(AC, "housing_kit"))
    import stairs3 as M
    return M


def flats(design="front_flight", deck=None, on=True, levels=2):
    f = {"deck": deck or DECK_OF[design], "panel": True}
    if on is not None:
        f.update({"stairs3": on, "stairs": design, "stairs_ok": [design], "deck_levels": levels})
    return f


def render(f, w=16, h=8, levels=3, seed=1, paved=()):
    kit = R.flatart_kit(f, R.flats2_kit(f, R.flats_kit(f)))
    style = dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick"), flats_parts=kit, paved_near=list(paved))
    return T.render_tbx(build_building(w, h, levels=levels, seed=seed, kind="apartment"), "t", style=style)


def world(text):
    b = BT.parse_tbx(text)
    return b, BT.compose_lots([(b, 0, 0, 0)])


def flight_squares(sq, design, side_props):
    """{(x, y, z): stairs key} of the squares holding a stairs3 flight tile."""
    out = {}
    for pos, ts in sq.items():
        for t in ts:
            if t in side_props:
                out[pos] = side_props[t]
    return out


def stair_props():
    """{tile: 'stairsTW' ...} for every stairs3 slot that is a flight, from the maker's tables."""
    M = maker()
    base, _size = M.bases()
    out = {}
    for d in M.DESIGNS:
        sheet, first = base[d]
        ks = M.keys(d)
        for side in (0, 1):
            for i, (role, da, do) in enumerate(ks):
                s = M.flight_props(d, side, role, da, do)
                if s.get("like"):
                    n = int(s["like"].rsplit("_", 1)[1])
                    part = {48: "BW", 49: "MW", 50: "TW", 56: "BN", 57: "MN", 58: "TN"}[n]
                    out[f"{sheet}_{first + side * len(ks) + i}"] = "stairs" + part
    return out


class Palette(unittest.TestCase):
    def test_switch_and_shares(self):
        s = {x["name"]: x for x in json.load(open(PALETTE, encoding="utf-8"))["palette"]["add"]}
        for name in STYLES:
            f = s[name]["flats"]
            self.assertIs(f.get("stairs3"), True, name)
            self.assertTrue(set(f["stairs"]) <= set(R.STAIRS3_DESIGNS), name)
            self.assertLessEqual(sum(f["stairs"].values()), 1.0 + 1e-9, name)
            self.assertEqual(f.get("deck_levels"), 2, name)     # (3 on 2026-11-19 #1; 2 again with stairs3real)
        used = {d for name in STYLES for d in s[name]["flats"]["stairs"]}
        self.assertEqual(used, set(R.STAIRS3_DESIGNS))          # every design used by some style

    def test_export(self):
        f = {"deck": {"pw_deck": 1.0}, "stairs3": True, "stairs": {"front_flight": 0.5, "tower_open": 0.5},
             "deck_levels": 2}
        picks = {X.flats_parts(str(i), f)["stairs"] for i in range(200)}
        self.assertEqual(picks, {"front_flight", "tower_open"})
        a = X.flats_parts("42", f)
        self.assertEqual(a, X.flats_parts("42", f))              # stable by the block's id
        self.assertEqual(a["stairs_ok"], ["front_flight", "tower_open"])
        self.assertEqual(a["deck_levels"], 2)
        self.assertEqual(X.flats_parts("7", dict(f, stairs={"front_flight": 0.0}))["stairs"], "inner")
        off = X.flats_parts("42", dict(f, stairs3=False))
        self.assertFalse({"stairs3", "stairs", "stairs_ok", "deck_levels"} & set(off))


class Kit(unittest.TestCase):
    def test_kit(self):
        f = flats("tower_open")
        kit = R.flatart_kit(f, R.flats2_kit(f, R.flats_kit(f)))
        s3 = kit["stairs3"]
        self.assertEqual(s3["order"][0], "tower_open")
        self.assertEqual(s3["order"][-1], "inner")
        self.assertEqual(s3["levels"], 2)
        self.assertEqual(s3["deck"], R.stairs3_deck("pw_deck"))
        for f in (flats(on=False), flats(on=None), {"balcony": "e80_white", "stairs3": True}):
            k = R.flatart_kit(f, R.flats2_kit(f, R.flats_kit(f)))
            self.assertNotIn("stairs3", k or {})

    def test_tiles(self):
        for d in R.STAIRS3_DESIGNS:
            seen = set()
            for side in (0, 1):
                for role, da, do in R.stairs3_keys(d):
                    t = R.stairs3_tile(d, side, role, da, do)
                    self.assertTrue(t.startswith(R.STAIRS3_SHEETS), t)
                    self.assertNotIn(t, seen)
                    seen.add(t)

    def test_maker_matches_build(self):
        M = maker()
        self.assertEqual(M.SHEETS, R.STAIRS3_SHEETS)
        self.assertEqual(M.DECKS, R.STAIRS3_DECKS)
        self.assertEqual(M.PIECES, R.STAIRS3_DECK_PIECES)
        self.assertEqual(M.ART, R.STAIRS3_ART)
        self.assertEqual(M.FLIGHTS, R.STAIRS3_FLIGHTS)
        self.assertEqual(M.bases()[0], R.STAIRS3_BASE)
        self.assertEqual(M.end_base(), R.STAIRS3_END_BASE)
        for sheet, n in M.bases()[1].items():
            self.assertLessEqual(n, 256, sheet)                   # the game's limit: 8 x 32


class Build(unittest.TestCase):
    def test_off_is_unchanged(self):
        """Off (stairs3 false) Build writes exactly what it writes with no key: flats2's drawn deck."""
        for levels in (2, 3):
            self.assertEqual(render(flats(on=False), levels=levels), render(flats(on=None), levels=levels))
        self.assertNotIn("fixtures_stairs_uk", render(flats(on=False)))
        self.assertIn("fixtures_stairs_uk", render(flats()))

    def test_every_design_is_real(self):
        """Each design (two and three storeys): its flights are three squares of stairsB/M/T on one line,
        climbing north or west, one flight a storey below the top; the square a flight arrives at has a
        floor a storey up; the squares over a flight have no floor; the walkway has a floor at every
        upper storey; no rail is hoppable."""
        props = stair_props()
        for design in R.STAIRS3_DESIGNS:
            for levels in (2, 3):
                text = render(flats(design), levels=levels, w=16 if design != "out_flight" else 16)
                b, sq = world(text)
                fl = flight_squares(sq, design, props)
                self.assertTrue(fl, (design, levels))
                floors = {pos for pos, ts in sq.items() if "invisible_01_0" in ts}
                for z in range(levels - 1):
                    tops = [p for p, k in fl.items() if p[2] == z and k[-2] == "T"]
                    self.assertEqual(len(tops), 1, (design, levels, z))
                    x, y, _ = tops[0]
                    d = fl[tops[0]][-1]
                    step = (1, 0) if d == "W" else (0, 1)
                    run = [(x + step[0] * i, y + step[1] * i, z) for i in range(3)]
                    self.assertEqual([fl.get(p) for p in run], [f"stairsT{d}", f"stairsM{d}", f"stairsB{d}"])
                    arrive = (x - step[0], y - step[1], z + 1)
                    self.assertIn(arrive, floors, (design, levels, z))
                    for p in run:
                        self.assertNotIn((p[0], p[1], z + 1), floors, (design, p))
                self.assertFalse([p for p, k in fl.items() if p[2] == levels - 1])     # none from the top
                for t in {t for ts in sq.values() for t in ts if t.startswith(R.WALK_SHEET)}:
                    self.assertGreaterEqual(int(t.rsplit("_", 1)[1]), R.WALK_RAILS)  # rails only, invisible

    def test_doors_onto_the_walkway(self):
        """Every flat with a window on the walkway's front has a door there at each upper storey."""
        text = render(flats("front_flight"), levels=3)
        self.assertIn(R.flat_door(R.FLAT_DECK_DOOR)["tiles"]["North"], text)
        b, sq = world(text)
        deck = {(x, y) for (x, y, z), ts in sq.items() if z == 1 and any(t.startswith(R.STAIRS3_SHEETS[0] + "_") and
                                                                   int(t.rsplit("_", 1)[1]) < 24 for t in ts)}
        for z in (1, 2):
            n = sum(1 for o in b.floors[z].objects if o.get("type") == "door" and (int(o["x"]), int(o["y"])) in deck)
            self.assertGreaterEqual(n, 1, z)

    def test_inner(self):
        """With no room for a stair, a door from the communal hall onto the walkway at every storey."""
        text = render(flats("inner"), w=20, h=9, levels=3)
        b, sq = world(text)
        hall = [i + 1 for i, r in enumerate(b.rooms) if r.get("Name") == "hall"]
        for z in (1, 2):
            fl = b.floors[z]
            ok = False
            for o in fl.objects:
                if o.get("type") != "door":
                    continue
                x, y, d = int(o["x"]), int(o["y"]), o.get("dir")
                inner = (x - 1, y) if d == "W" else (x, y - 1)
                if 0 <= inner[1] < len(fl.rooms) and 0 <= inner[0] < len(fl.rooms[0]) and fl.rooms[inner[1]][inner[0]] in hall \
                        and not (0 <= y < len(fl.rooms) and 0 <= x < len(fl.rooms[0]) and fl.rooms[y][x]):
                    ok = True
            self.assertTrue(ok, z)

    def test_nothing_on_the_pavement(self):
        """Paving in front of the block: no stair or rail on it; the design gives way (another, or none)."""
        paved = [(x, y) for x in range(-2, 22) for y in range(9, 16)]
        text = render(flats("out_flight"), paved=paved, levels=3)
        b, sq = world(text)
        for (x, y, z), ts in sq.items():
            if z == 0 and (x, y) in paved:
                self.assertFalse([t for t in ts if t.startswith(("fixtures_stairs_uk", R.WALK_SHEET))], (x, y))

    def test_building_stays_where_it_was(self):
        """The rooms of every storey are the same (the pad empty), the lot's corner the same."""
        for design in R.STAIRS3_DESIGNS:
            a = BT.parse_tbx(render(flats(on=False), levels=3))
            b = BT.parse_tbx(render(flats(design), levels=3))
            self.assertGreaterEqual((b.width, b.height), (a.width, a.height))
            for fa, fb in zip(a.floors, b.floors):
                self.assertEqual([row[:a.width] for row in fb.rooms[:a.height]], fa.rooms, design)
                self.assertFalse(any(any(row[a.width:]) for row in fb.rooms), design)
                self.assertFalse(any(any(row) for row in fb.rooms[a.height:]), design)

    def test_valid_for_buildinged(self):
        import validate_tbx as V
        for design in R.STAIRS3_DESIGNS:
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "t.tbx")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(render(flats(design), levels=3))
                self.assertEqual(V.check(path, flaws=False), [], design)

    def test_draw_channel(self):
        for s in R.STAIRS3_SHEETS:
            self.assertIn(s + "_", BT.ED5_SHEETS)


class Sheet(unittest.TestCase):
    def path(self, name):
        return os.path.join(SHEETS, name)

    def test_sheets(self):
        if not os.path.exists(self.path(R.STAIRS3_SHEETS[0] + ".png")):
            self.skipTest("stairs sheets not built here (stairs3.py --build)")
        from PIL import Image
        M = maker()
        size = M.bases()[1]
        for sheet in R.STAIRS3_SHEETS:
            slots = json.load(open(self.path(sheet + ".slots.json"), encoding="utf-8"))
            self.assertEqual(len(slots), size[sheet])
            pic = Image.open(self.path(sheet + ".png")).convert("RGBA")
            self.assertLessEqual(pic.size, (8 * 128, 32 * 256))
            self.assertTrue(os.path.exists(self.path(f"DEPTH_{sheet}.png")))
            last = len(slots) - 1                                 # a blank last tile keeps one pixel (LOG 2026-11-18 #1)
            a = pic.crop(((last % 8) * 128, (last // 8) * 256, (last % 8 + 1) * 128, (last // 8 + 1) * 256))
            self.assertGreater(a.getchannel("A").getextrema()[1], 0)
            for s in slots:
                self.assertTrue(s == {"props": []} or re.match(r"fixtures_stairs_01_(4[89]|50|5[678])$", s.get("like", "")), s)
        slots = json.load(open(self.path(R.STAIRS3_SHEETS[0] + ".slots.json"), encoding="utf-8"))
        self.assertTrue(all(s == {"props": []} for s in slots[:24]))     # the walkway: no collision

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        for s in R.STAIRS3_SHEETS:
            self.assertIn(s, order)


class Showcase(unittest.TestCase):
    def test_every_design_shown(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        import standard_houses as SH
        shown = {v.get("stairs") for v in SH.FLAT_SHOW.values()}
        self.assertTrue(set(R.STAIRS3_DESIGNS) <= shown)
        two = [(s, k) for (s, k), v in SH.FLAT_SHOW.items() if v.get("stairs") and SH.FLATS[s][k][0] == 2]
        self.assertTrue(two)                                       # a two-storey gallery block


if __name__ == "__main__":
    unittest.main()
