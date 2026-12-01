"""KnoxMap UK recessbal package (2026-11-19): the slab's recessed balconies on the point tower
(uk_council_tower) and the 1960s-70s system-built low-rise (uk_flats_60s_system), as a share of
their blocks (palette `flats` "recess"), the front in the block's own material ("recess_front":
regional_uk.RECESS_FRONTS, sheet fixtures_recess_uk_01), the far faces for the flats the camera's
fronts gave none (tbx._recess_far), the top storey under a planned flat roof (tbx._recess_roofed)
and the cornice round them (tbx._recess_trims); the showcase's two variants and the references.
Every balcony checked walkable and closed offline (a floor, each edge a wall or our collision, one
door). Run from Knoxmap:

    python -m unittest tests.test_recessbal_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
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
SHEET_DIR = os.path.join(AC, "Tile_creator", "build", "sheets", "other")
REF = os.path.join(AC, "reference", "housing_periods")


def styles():
    return {s["name"]: s for s in json.load(open(PALETTE, encoding="utf-8"))["palette"]["add"]}


def slots(sheet):
    p = os.path.join(SHEET_DIR, sheet + ".slots.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []


def collide(tile):
    sheet, _, n = tile.rpartition("_")
    s = slots(sheet) if sheet in (R.SLAB_SHEET, R.RECESS_SHEET) else []
    if not n.isdigit() or int(n) >= len(s) or not s[int(n)]:
        return set()
    return {k for k, _v in s[int(n)]["props"]}


def recess_piece(tile):
    """A recessed balcony's drawn floor (the slab's recess pieces, the far faces'): not walkbal's."""
    sheet, _, n = tile.rpartition("_")
    return n.isdigit() and ((sheet == R.SLAB_SHEET and R.SLAB_RECESS <= int(n) < R.SLAB_RECESS + 4)
                            or (sheet == R.RECESS_SHEET and int(n) >= R.RECESS_FAR))


def scan(text):
    """[(level, square, problem)] over every balcony square (outside every room at level 1+, the
    invisible floor first on it): each edge a wall (a room beside it) or our collision (outside),
    never hoppable; each balcony (touching squares) one door into the flat."""
    b = BT.parse_tbx(text)
    probs = []
    for z in range(1, len(b.floors)):
        g = b.floors[z].rooms
        H, W = len(g), len(g[0])
        lay = BT.level_layers(b, z)
        doors = {(int(o["x"]), int(o["y"]), o["dir"]) for o in b.floors[z].objects if o.get("type") == "door"}
        room = lambda x, y: g[y][x] if 0 <= x < W and 0 <= y < H else 0                       # noqa: E731
        bal = {(x, y) for y in range(H) for x in range(W) if not g[y][x]
               and (lay.get((x, y)) or [("", "")])[0] == ("floor", "invisible_01_0")
               and any(recess_piece(t) for _c, t in lay.get((x, y), ()))}
        n_door = {}
        for x, y in bal:
            n_door[(x, y)] = 0
            for nb, edge in (((x, y - 1), (x, y, "N")), ((x, y + 1), (x, y + 1, "N")),
                             ((x - 1, y), (x, y, "W")), ((x + 1, y), (x + 1, y, "W"))):
                if nb in bal:
                    continue
                if room(*nb):
                    n_door[(x, y)] += edge in doors
                    continue
                got = set().union(*(collide(t) for _c, t in lay.get(edge[:2], ())) or [set()])
                if "collide" + edge[2] not in got:
                    probs.append((z, (x, y), f"open {edge}"))
                if got & {"TallHoppableN", "TallHoppableW"}:      # (hoppable fronts since 2026-11-19, user)
                    probs.append((z, (x, y), "hoppable"))
        left = set(bal)
        while left:
            todo, run = [left.pop()], set()
            while todo:
                c = todo.pop()
                run.add(c)
                for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if (c[0] + d[0], c[1] + d[1]) in left:
                        left.discard((c[0] + d[0], c[1] + d[1]))
                        todo.append((c[0] + d[0], c[1] + d[1]))
            if sum(n_door[c] for c in run) != 1:
                probs.append((z, min(run), "doors %d" % sum(n_door[c] for c in run)))
    return probs, b


def flats(front="spandrel", faces="SENW"):
    return {"balcony": None, "juliet": None, "panel": True, "door": "balcony_pw", "recess": True,
            "recess_front": front, "recess_faces": faces, "walkable": True}


def block(seed=0, w=15, h=8, levels=4, **kw):
    f = flats(**kw)
    kit = R.flats_style({"flats": f}, dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick")), "apartment")
    b = build_building(w, h, levels=levels, seed=seed, kind="apartment")
    return b, T.render_tbx(b, "t", style=kit)


class Palette(unittest.TestCase):
    def test_shares_and_fronts(self):
        s = styles()
        t, lo = s["uk_council_tower"]["flats"], s["uk_flats_60s_system"]["flats"]
        self.assertEqual((t["recess"], t["recess_front"], t["recess_faces"]), (0.5, "panel", "SENW"))
        self.assertEqual((lo["recess"], lo["recess_front"], lo["recess_faces"]), (0.4, "spandrel", "SENW"))
        self.assertTrue(0 < t["recess"] < 1 and 0 < lo["recess"] < 1)       # a variant, not every block

    def test_slabs_unchanged(self):
        s = styles()
        for name, faces in (("uk_council_slab", "E"), ("uk_council_slab_buff", "SE")):
            f = s[name]["flats"]
            self.assertIs(f["recess"], True)
            self.assertEqual(f["recess_faces"], faces)
            self.assertNotIn("recess_front", f)

    def test_not_the_brick_deck_or_older_blocks(self):
        s = styles()
        for name in ("uk_flats_pw", "uk_flats_50s", "uk_flats_iw_council", "uk_flats_vic_model"):
            self.assertFalse((s[name].get("flats") or {}).get("recess"), name)


class Export(unittest.TestCase):
    def test_front_copied_with_the_recess(self):
        f = {"recess": True, "recess_front": "panel", "recess_faces": "SENW"}
        got = X.flats_parts("900001", f)
        self.assertEqual((got["recess"], got["recess_front"], got["recess_faces"]), (True, "panel", "SENW"))
        self.assertNotIn("recess_front", X.flats_parts("900001", dict(f, recess=0.0)))

    def test_share_by_the_block(self):
        f = styles()["uk_flats_60s_system"]["flats"]
        got = [bool(X.flats_parts(str(900000 + i), f).get("recess")) for i in range(400)]
        self.assertTrue(110 < sum(got) < 210, sum(got))                     # about 4 in 10
        self.assertEqual(got, [bool(X.flats_parts(str(900000 + i), f).get("recess")) for i in range(400)])   # stable


class Kit(unittest.TestCase):
    def test_fronts(self):
        for m, front in enumerate(R.RECESS_FRONTS):
            k = R.slab_recess_kit({"recess": True, "recess_front": front})
            for i, kind in enumerate(R.RECESS_KINDS):
                self.assertEqual(k["upstand"][kind], {"W": f"{R.RECESS_SHEET}_{8 * m + 2 * i:03d}",
                                                      "N": f"{R.RECESS_SHEET}_{8 * m + 2 * i + 1:03d}"})
            self.assertTrue(k["upstand"]["boarded"]["W"].startswith(R.SLAB_SHEET))   # the slab's boarded front
            self.assertNotIn("far", k)

    def test_far(self):
        k = R.slab_recess_kit({"recess": True, "recess_front": "panel", "recess_faces": "SENW"})
        self.assertEqual(k["faces"], ("N", "W"))
        self.assertEqual(k["far"], ("N", "W"))
        b = R.RECESS_FAR
        self.assertEqual(k["far_pieces"], {"W": (f"{R.RECESS_SHEET}_{b:03d}", f"{R.RECESS_SHEET}_{b + 2:03d}"),
                                           "N": (f"{R.RECESS_SHEET}_{b + 1:03d}", f"{R.RECESS_SHEET}_{b + 3:03d}")})

    def test_slab_kit_unchanged_without_a_front(self):
        f = {"recess": True, "recess_faces": "SENW"}
        k = R.slab_recess_kit(f)            # the slab's own kit: its upstands, recess pieces and door
        self.assertEqual(set(k), {"upstand", "recess", "door", "faces", "washing", "dishes", "boarded"})
        s, r = R.SLAB_SHEET, R.SLAB_RECESS
        self.assertEqual(k["recess"], {"W": (f"{s}_{r:03d}", f"{s}_{r + 2:03d}"), "N": (f"{s}_{r + 1:03d}", f"{s}_{r + 3:03d}")})
        self.assertEqual(k["door"], R.flat_door("balcony_pw"))
        self.assertTrue(all(v["W"].startswith(R.SLAB_SHEET) for v in R.slab_recess_kit(f)["upstand"].values()))
        self.assertIsNone(R.slab_recess_kit({"recess": False, "recess_front": "panel"}))


class Recess(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_walkable_and_closed(self):
        """Every balcony on the low-rise and tower-sized blocks, several seeds: closed and one door."""
        n = 0
        for seed in (0, 1, 2, 3, 5):
            for w, h, lv, front in ((15, 8, 4, "spandrel"), (14, 12, 6, "panel"), (16, 10, 3, "spandrel")):
                b, text = block(seed, w, h, lv, front=front)
                probs, tb = scan(text)
                self.assertEqual(probs, [], (seed, w, h))
                n += sum(1 for z in range(1, len(tb.floors)) for row in tb.floors[z].rooms for v in row if not v)
        self.assertGreater(n, 0)

    def test_ground_floor_and_layout_kept(self):
        b, text = block(0)
        off = block(0, faces="")[1]
        g = lambda t: BT.parse_tbx(t).floors[0].rooms                           # noqa: E731
        self.assertEqual(g(text), g(off))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_far_faces(self):
        """A flat with no camera-facing living room gets its balcony on the far side: its open front its
        own N / W edge (the far piece, collideN / collideW), its door on the back edge."""
        seen = 0
        for seed in range(8):
            b, text = block(seed, 15, 8, 4)
            tb = BT.parse_tbx(text)
            for z in range(1, len(tb.floors)):
                lay = BT.level_layers(tb, z)
                for (x, y), ts in lay.items():
                    far = [t for _c, t in ts if t.startswith(R.RECESS_SHEET) and R.RECESS_FAR <= int(t.rsplit("_", 1)[1]) < R.RECESS_FAR + 8]
                    if not far:
                        continue
                    seen += 1
                    self.assertEqual(tb.floors[z].rooms[y][x], 0)
                    self.assertTrue(y == 0 or x == 0, (x, y))
                    self.assertEqual(collide(far[0]) & {"collideN", "collideW"}, {"collideN" if y == 0 else "collideW"})
            self.assertEqual(scan(text)[0], [], seed)
        self.assertGreater(seen, 0)

    def test_one_a_flat_a_level(self):
        for seed in (0, 1, 2):
            b = build_building(15, 8, levels=4, seed=seed, kind="apartment")
            f = flats()
            kit = R.flats_style({"flats": f}, dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick")), "apartment")
            slab = T._slab_recess(b, kit, set(), len(b.storeys))
            slab = T._recess_far(b, kit, set(), slab)
            if not slab:
                continue
            per = {}
            for lvl, sqs, d in slab["recess"] + slab.get("far", []):
                st = b.storeys[lvl]
                bx, by = {"N": (0, -1), "W": (-1, 0)}[d]
                if (lvl, sqs, d) in slab.get("far", []):
                    bx, by = -bx, -by
                v = st.grid[sqs[0][1] + by][sqs[0][0] + bx]
                u = getattr(st.rooms[v - 1], "unit", 0) or -v
                self.assertNotIn(u, per.setdefault(lvl, set()), (seed, lvl))
                per[lvl].add(u)
                self.assertGreaterEqual(lvl, 1)
                self.assertLess(lvl, len(b.storeys) - 1)          # no roof plan: not the top storey

    def test_top_storey_under_a_planned_flat_roof(self):
        b = build_building(15, 8, levels=4, seed=0, kind="apartment")
        top = len(b.storeys) - 1
        full = {top: [("FlatTop", "Three", {}, (0, 0, 15, 8))]}
        self.assertTrue(T._recess_roofed(b.storeys, full))
        self.assertFalse(T._recess_roofed(b.storeys, {top: [("FlatTop", "Three", {}, (0, 0, 10, 8))]}))
        self.assertFalse(T._recess_roofed(b.storeys, {top: [("SlopeN", "Three", {}, (0, 0, 15, 8))]}))
        self.assertFalse(T._recess_roofed(b.storeys, None))
        f = flats(faces="SE")
        kit = R.flats_style({"flats": f}, dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick")), "apartment")
        b2 = build_building(15, 8, levels=4, seed=0, kind="apartment")
        on = {lvl for lvl, _s, _d in T._slab_recess(b, kit, set(), len(b.storeys), True)["recess"]}
        off = {lvl for lvl, _s, _d in T._slab_recess(b2, kit, set(), len(b2.storeys))["recess"]}
        self.assertEqual(on, set(range(1, top + 1)))                  # the top storey too, under the roof
        self.assertEqual(off, set(range(1, top)))                     # not without one (slabtower's rule)

    def test_valid_for_buildinged(self):
        import validate_tbx as V
        for seed in (0, 3):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "t.tbx")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(block(seed)[1])
                self.assertEqual(V.check(path, flaws=False), [], seed)


class Trims(unittest.TestCase):
    def test_cornice(self):
        """The cornice _lay_trims put under the lowest balcony's open front goes (its band back); the
        top storey's cornice runs across the open front; other trims stay."""
        cornice = ("cw", "cn")
        slab = {"recess": [(1, [(3, 3)], "N"), (2, [(3, 3)], "N"), (3, [(3, 3)], "N"), (1, [(6, 1)], "W")]}
        tiles = {0: {(3, 4): "cn", (0, 4): "cn", (7, 1): "cw"}, 3: {}}
        bands = {0: {(3, 4): "band_n"}}
        T._recess_trims(tiles, bands, slab, {"cornice": cornice}, 4)
        self.assertEqual(tiles[0], {(3, 4): "band_n", (0, 4): "cn"})
        self.assertEqual(tiles[3], {(3, 4): "cn"})
        before = {0: {(3, 4): "cn"}}
        T._recess_trims(before, {}, slab, {"parapet": ("p", "q")}, 4)            # no cornice: untouched
        self.assertEqual(before, {0: {(3, 4): "cn"}})


class Art(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sheet(self):
        from PIL import Image
        import numpy as np
        p = os.path.join(SHEET_DIR, R.RECESS_SHEET + ".png")
        a = np.asarray(Image.open(p).convert("RGBA"))
        self.assertEqual(a.shape[:2], (4 * 256, 8 * 128))                  # 8 x 4 (recessart), within 8 x 32
        for i in range(32):
            r, c = divmod(i, 8)
            self.assertTrue(a[r * 256:(r + 1) * 256, c * 128:(c + 1) * 128, 3].any(), i)   # no blank slot
        self.assertTrue(os.path.exists(os.path.join(SHEET_DIR, f"DEPTH_{R.RECESS_SHEET}.png")))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_collision(self):
        s = slots(R.RECESS_SHEET)
        self.assertEqual(len(s), 32)
        self.assertEqual(s[24:], [None] * 8)            # (recessart) the lighter recess pieces: no collision
        for i, slot in enumerate(s[:24]):
            self.assertEqual({k for k, _v in slot["props"]}, {"collideW", "transparentW", "HoppableW"} if i % 2 == 0 else {"collideN", "transparentN", "HoppableN"}, i)

    def test_maker_matches_build(self):
        sys.path.insert(0, os.path.join(AC, "housing_kit"))
        try:
            import recess_parts as P
        finally:
            sys.path.remove(os.path.join(AC, "housing_kit"))
        self.assertEqual(P.SHEET, R.RECESS_SHEET)
        self.assertEqual(P.FRONTS, R.RECESS_FRONTS)
        self.assertEqual(P.KINDS, R.RECESS_KINDS)
        self.assertEqual(P.FAR, R.RECESS_FAR)

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn(R.RECESS_SHEET, order)
        self.assertLess(order.index(R.SLAB_SHEET), order.index(R.RECESS_SHEET))     # appended after the slab's

    def test_drawn_after_the_doors(self):
        self.assertIn(R.RECESS_SHEET + "_", BT.ED5_SHEETS)


class Showcase(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, os.path.join(AC, "showcase_map"))
        try:
            import standard_houses as SH
        finally:
            sys.path.remove(os.path.join(AC, "showcase_map"))
        self.SH = SH

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_variants(self):
        ex = self.SH.plan()
        got = {(e["style"], e["kind"]) for e in ex}
        for pair in (("uk_council_tower", "tower"), ("uk_council_tower", "tower_recess"),
                     ("uk_flats_60s_system", "period"), ("uk_flats_60s_system", "period_recess")):
            self.assertIn(pair, got)
        self.assertEqual([e["kind"] for e in ex[-4:]], ["tower_recess", "period_recess", "slab", "slab"])
        mine = [e for e in ex if e["kind"] in self.SH.RB_KINDS]
        last = max(e["plot"][0] + e["plot"][2] for e in ex if e["kind"] == "slab")
        self.assertTrue(all(m["plot"][0] >= last for m in mine))          # plots after the slabs: nothing moves
        self.assertEqual(self.SH.FLAT_SHOW[("uk_council_tower", "tower_recess")], {"recess": True, "recess_front": "panel"})
        self.assertEqual(self.SH.FLAT_SHOW[("uk_flats_60s_system", "period_recess")],
                         {"recess": True, "recess_front": "spandrel"})
        self.assertNotIn("recess", self.SH.FLAT_SHOW[("uk_council_tower", "tower")])

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_no_overlaps_and_slabs_kept(self):
        ex = self.SH.plan()
        for i, a in enumerate(ex):
            for b in ex[i + 1:]:
                ax, ay, aw, ah = a["plot"]
                bx, by, bw, bh = b["plot"]
                self.assertFalse(ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah, (a["kind"], b["kind"]))
        slabs = [e for e in ex if e["kind"] == "slab"]
        mine = [e for e in ex if e["kind"] in self.SH.RB_KINDS]
        self.assertTrue(all(m["plot"][1] == slabs[0]["plot"][1] for m in mine))      # on the slabs' row

    def test_tower_variant_gets_the_tower_setting(self):
        self.assertIn("tower_recess", self.SH.TOWER_KINDS)


class References(unittest.TestCase):
    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_photos(self):
        d = os.path.join(REF, "recessed_balconies")
        cat = json.load(open(os.path.join(d, "catalogue.json"), encoding="utf-8"))
        self.assertGreaterEqual(len(cat["photos"]), 4)
        for p in cat["photos"]:
            self.assertTrue(os.path.exists(os.path.join(d, p["local"])), p["local"])
            self.assertEqual(p["use"], "look")
            self.assertIn(p["licence"], ("CC BY 4.0", "CC BY-SA 2.0"))
        top = json.load(open(os.path.join(REF, "catalogue.json"), encoding="utf-8"))
        self.assertEqual(sum(1 for p in top["photos"] if p.get("folder") == "recessed_balconies"), len(cat["photos"]))

    @unittest.skipUnless(ukdirs.WORKSPACE, "reads the drawn sheets, photos or notes")
    def test_sources_row(self):
        text = open(os.path.join(MAPPING, "SOURCES.md"), encoding="utf-8").read()
        self.assertIn("recessed_balconies", text)
        self.assertIn("recessbal package", text)


if __name__ == "__main__":
    unittest.main()
