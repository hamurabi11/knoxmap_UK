"""KnoxMap UK recessart package (2026-11-19): a recessed balcony's side walls in the wall of the face
it is set into (tbx._recess_sides / _recess_side_walls: the point tower's panel face had brick
sides, as its upper panel accent went by the walls' own side of the block), and a lighter balcony
door for the council blocks (regional_uk.FLAT_DOORS_2 "balcony_60s", sheet doors_balcony_uk_02:
white frame, pale glass) on the point tower, both slabs and any recess whose style names no door.
Run from Knoxmap:

    python -m unittest tests.test_recessart_uk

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
BT_SRC = os.path.join(ukdirs.UK, "src")
sys.path[:0] = [PKG, BT_SRC, os.path.join(BT_SRC, "regional"), HERE]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
from knoxbuild.layout import build_building  # noqa: E402
import test_recessbal_uk as RB  # noqa: E402

PALETTE = os.path.join(ukdirs.UK, "palettes", "english.json")
DOOR_SHEET = os.path.join(AC, "Tile_creator", "build", "sheets", "building_parts", "doors_balcony_uk_02")
PANEL = "walls_house_uk_02_concrete_panel_tower_000"


def styles():
    return {s["name"]: s for s in json.load(open(PALETTE, encoding="utf-8"))["palette"]["add"]}


def flats(faces="SENW", door=None):
    f = {"balcony": None, "juliet": None, "panel": True, "recess": True, "recess_front": "panel",
         "recess_faces": faces, "walkable": True}
    if door:
        f["door"] = door
    return f


def tower_block(seed=0, w=14, h=12, levels=5, upper=True, **kw):
    """A Build block with the tower's recess kit and (upper) its panel over the brick on its long
    faces (`house_upper`, sides "long", as uk_council_tower's upper_wall)."""
    base = dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick"))
    kit = R.flats_style({"flats": flats(**kw)}, base, "apartment")
    if upper:
        kit = dict(kit, house_upper={"entry": R.wall_entry(PANEL), "sides": "long"})
    b = build_building(w, h, levels=levels, seed=seed, kind="apartment")
    return b, T.render_tbx(b, "t", style=kit)


def walls(tb, z):
    """{(x, y, dir): [tile entry index]} of the floor's wall objects."""
    out = {}
    for o in tb.floors[z].objects:
        if o.get("type") == "wall":
            out.setdefault((int(o["x"]), int(o["y"]), o["dir"]), []).append(int(o["Tile"]))
    return out


def recesses(text):
    """[(level, squares, d, far)] from the tbx: balcony squares grouped (the scan's), with where
    they open."""
    probs, tb = RB.scan(text)
    out = []
    for z in range(1, len(tb.floors)):
        g = tb.floors[z].rooms
        lay = BT.level_layers(tb, z)
        H, W = len(g), len(g[0])
        sq = sorted((x, y) for y in range(H) for x in range(W) if not g[y][x]
                    and any(RB.recess_piece(t) for _c, t in lay.get((x, y), ())))
        out += [(z, s) for s in sq]
    return out, tb


class Palette(unittest.TestCase):
    def test_doors(self):
        s = styles()
        for name in ("uk_council_tower", "uk_council_slab", "uk_council_slab_buff"):
            self.assertEqual(s[name]["flats"]["door"], "balcony_60s", name)
        self.assertNotIn("door", s["uk_flats_60s_system"]["flats"])         # its recess: the default
        self.assertEqual(s["uk_flats_pw"]["flats"]["door"], "balcony_pw")    # the brick deck blocks keep theirs


class Kit(unittest.TestCase):
    def test_flat_door(self):
        d = R.flat_door("balcony_60s")
        self.assertEqual(d["category"], "doors")
        self.assertEqual(d["tiles"], {"West": "doors_balcony_uk_02_000", "North": "doors_balcony_uk_02_001",
                                      "WestOpen": "doors_balcony_uk_02_002", "NorthOpen": "doors_balcony_uk_02_003"})
        self.assertEqual(R.flat_door("balcony_pw")["tiles"]["West"], "doors_balcony_uk_01_008")   # unchanged
        self.assertIsNone(R.flat_door("nope"))

    def test_recess_door(self):
        self.assertEqual(R.slab_recess_kit(flats())["door"], R.flat_door("balcony_60s"))         # none named
        self.assertEqual(R.slab_recess_kit(flats(door="balcony_pw"))["door"], R.flat_door("balcony_pw"))
        self.assertEqual(R.slab_recess_kit(flats(door="balcony_60s"))["door"], R.flat_door("balcony_60s"))
        self.assertEqual(R.slab_recess_kit({"recess": True})["door"], R.flat_door("balcony_pw"))   # no front: as was
        self.assertIsNone(R.slab_recess_kit({"recess": False}))

    def test_recess_shade(self):
        t = lambda i: f"{R.RECESS_SHEET}_{i:03d}"                                      # noqa: E731
        self.assertEqual(R.slab_recess_kit(flats())["recess"], {"W": (t(24), t(26)), "N": (t(25), t(27))})
        sp = R.slab_recess_kit(dict(flats(), recess_front="spandrel"))["recess"]
        self.assertEqual(sp, {"W": (t(28), t(30)), "N": (t(29), t(31))})
        slab = R.slab_recess_kit({"recess": True, "door": "balcony_60s"})              # the slabs: their own
        self.assertTrue(slab["recess"]["W"][0].startswith(R.SLAB_SHEET))

    def test_tower_flats_door(self):
        # the tower's solid balconies (no recess drawn) take the style's door too
        kit = R.flats2_kit({"balcony": None, "juliet": None, "panel": True, "solid": {"pw_panel": 1.0},
                            "door": "balcony_60s"}, None)
        self.assertEqual(kit["door"], R.flat_door("balcony_60s"))


class Sides(unittest.TestCase):
    def test_geometry(self):
        got = T._recess_sides({"recess": [(1, [(4, 11), (5, 11)], "N"), (2, [(13, 5)], "W")],
                               "far": [(3, [(4, 0)], "N"), (4, [(0, 5), (0, 6)], "W")]})
        self.assertIn((1, (4, 10, "S"), (3, 11, "E"), (4, 11, "N")), got)       # S front: west side
        self.assertIn((1, (5, 10, "S"), (6, 11, "W"), (6, 11, "N")), got)       # ...east side
        self.assertIn((2, (12, 5, "E"), (13, 4, "S"), (13, 5, "W")), got)       # E front: north side
        self.assertIn((2, (12, 5, "E"), (13, 6, "N"), (13, 6, "W")), got)       # ...south side
        self.assertIn((3, (4, 1, "N"), (3, 0, "E"), (4, 0, "N")), got)          # far N
        self.assertIn((4, (1, 6, "W"), (0, 7, "N"), (0, 7, "W")), got)          # far W, its second square
        self.assertEqual(len(got), 8)
        self.assertEqual(T._recess_sides(None), [])

    def test_side_walls_follow_back(self):
        sides = T._recess_sides({"recess": [(1, [(4, 3)], "N")]})
        rooms = {(x, y) for x in range(9) for y in range(4)} - {(4, 3)}

        def room(x, y):
            return (x, y) in rooms
        ns = {"cells": rooms | {(4, 3)}, "faces": "NS"}
        off, on = T._recess_side_walls(ns, sides, 1, room)
        self.assertEqual(off, set())
        self.assertEqual(on, {(4, 2, "S"): [(4, 3, "N"), (5, 3, "N")]})
        we = {"cells": rooms, "faces": "WE"}                     # the opposite: the sides lose it
        off, on = T._recess_side_walls(we, sides, 1, room)
        self.assertEqual(off, {(3, 3, "E"), (5, 3, "W")})
        self.assertEqual(on, {})
        every = {"cells": rooms}                                 # no faces: nothing changes
        self.assertEqual(T._recess_side_walls(every, sides, 1, room), (set(), {}))
        self.assertEqual(T._recess_side_walls(ns, sides, 2, room), (set(), {}))   # another level

    def test_build_panel_face_sides(self):
        """On a Build block with the tower's upper panel on its long (S, N) faces: every recess in
        those faces has the panel on its side walls as on its back wall, every recess in the
        short (E, W) faces none on either."""
        checked = short = 0
        for seed in range(3):
            b, text = tower_block(seed)
            tb = BT.parse_tbx(text)
            sq, _tb = recesses(text)
            panel = set()
            for z in range(1, len(tb.floors)):
                g = tb.floors[z].rooms
                H, W = len(g), len(g[0])
                wl = walls(tb, z)
                here = {s for zz, s in sq if zz == z}
                for x, y in here:
                    if y in (0, H - 1):                 # a long face: the sides are W / E edges (dir "N")
                        tiles = wl.get((x, y if y else 1, "W"), [])
                        self.assertTrue(tiles, (seed, z, x, y))           # the back wall in the panel
                        panel |= set(tiles)
                        for sx in (x, x + 1):
                            if (sx - 1, y) in here and (sx, y) in here:
                                continue
                            self.assertTrue(set(wl.get((sx, y, "N"), [])) & set(tiles), (seed, z, x, y, sx))
                            checked += 1
            for z in range(1, len(tb.floors)):
                g = tb.floors[z].rooms
                H, W = len(g), len(g[0])
                wl = walls(tb, z)
                for x, y in {s for zz, s in sq if zz == z}:
                    if x in (0, W - 1) and y not in (0, H - 1):      # a short face: no panel on its sides
                        for sy in (y, y + 1):
                            self.assertFalse(set(wl.get((x, sy, "W"), [])) & panel, (seed, z, x, y))
                            short += 1
        self.assertGreater(checked, 4)
        self.assertGreater(short, 2)

    def test_no_accent_unchanged(self):
        """Without an accent the walls are BuildingEd's: no wall object on a recess's sides."""
        b, text = tower_block(1, upper=False)
        tb = BT.parse_tbx(text)
        sq, _tb = recesses(text)
        self.assertTrue(sq)
        for z, (x, y) in sq:
            wl = walls(tb, z)
            for k in ((x, y, "N"), (x + 1, y, "N"), (x, y, "W"), (x, y + 1, "W")):
                self.assertNotIn(k, wl, (z, x, y))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_walkable_and_closed(self):
        """recessbal's offline scan on the panel-faced blocks: 0 open edges, one door a balcony,
        the door the lighter one where the style names none."""
        for seed in range(3):
            for kw in ({}, {"door": "balcony_pw"}):
                b, text = tower_block(seed, **kw)
                probs, tb = RB.scan(text)
                self.assertEqual(probs, [], (seed, kw))
                want = "doors_balcony_uk_01_" if kw else "doors_balcony_uk_02_"
                doors = [t for z in range(1, len(tb.floors)) for (_c, t) in
                         [ct for cts in BT.level_layers(tb, z).values() for ct in cts]
                         if t.startswith("doors_balcony_uk_0")]
                self.assertTrue(doors, seed)
                self.assertTrue(all(t.startswith(want) for t in doors), (seed, kw, set(doors)))


class Art(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheet(self):
        import numpy as np
        from PIL import Image
        slots = json.load(open(DOOR_SHEET + ".slots.json", encoding="utf-8"))
        self.assertEqual(slots, [f"fixtures_doors_01_{i}" for i in range(4)])    # vanilla door properties
        a = np.asarray(Image.open(DOOR_SHEET + ".png").convert("RGBA"))
        self.assertLessEqual((a.shape[0] // 256, a.shape[1] // 128), (32, 8))    # within 8 x 32
        for i in range(4):
            self.assertGreater((a[0:256, i * 128:(i + 1) * 128, 3] > 0).sum(), 200, i)
        old = np.asarray(Image.open(DOOR_SHEET.replace("_02", "_01") + ".png").convert("RGBA"))

        def lum(im, i):
            r, c = divmod(i, 8)
            t = im[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128].astype(float)
            m = t[..., 3] > 200
            return (t[..., :3][m] @ (0.3, 0.59, 0.11)).mean()
        for i in range(4):
            self.assertGreater(lum(a, i), lum(old, 8 + i) + 60, i)          # far lighter than balcony_pw

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_shade_lighter(self):
        """The lighter recess pieces (recess_parts 24-31) darken less than the slab's (10-13)."""
        import numpy as np
        from PIL import Image
        other = os.path.join(AC, "Tile_creator", "build", "sheets", "other")
        rec = np.asarray(Image.open(os.path.join(other, R.RECESS_SHEET + ".png")).convert("RGBA"))
        slab = np.asarray(Image.open(os.path.join(other, R.SLAB_SHEET + ".png")).convert("RGBA"))

        def alpha(im, i):
            r, c = divmod(i, 8)
            a = im[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128, 3].astype(float)
            return a[(a > 0) & (a < 250)].mean()                  # the translucent shade only
        for k in range(4):
            for m in (0, 1):
                self.assertLess(alpha(rec, R.RECESS_SHADE + 4 * m + k), alpha(slab, R.SLAB_RECESS + k) - 15, (m, k))

    def test_maker_matches_build(self):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import balcony_doors as D
            import recess_parts as P
        finally:
            sys.path.pop(0)
        self.assertEqual(D.DOORS, R.FLAT_DOORS_2)
        self.assertEqual(D.DOOR_SHEET, R.FLAT_DOOR_SHEET_2)
        self.assertEqual(P.SHADE, R.RECESS_SHADE)
        self.assertEqual(P.slots()[P.SHADE:], [None] * 8)

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn("doors_balcony_uk_02", order)
        self.assertGreater(order.index("doors_balcony_uk_02"), order.index("doors_balcony_uk_01"))


if __name__ == "__main__":
    unittest.main()
