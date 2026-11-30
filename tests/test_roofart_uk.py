"""roofart (round 2, 2026-11-17): SR7 clay roof tile colour; roof moss and lichen as a per-house variant.

    cd Mapping/Knoxmap && .venv/Scripts/python.exe -m unittest tests.test_roofart_uk

Sheet checks read the built sheets (Tile_creator/build/sheets/roofs) when they are there
(after roof_kit.py has been run) and are skipped otherwise. ROOFART_SHEETS (environment) points
them at another folder (the patch's staged sheets/), ROOFART_AC at another asset_creator."""
import colorsys
import copy
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KNOX = os.path.dirname(HERE)
BT = os.path.join(os.path.dirname(KNOX), "Building_types")
AC = os.environ.get("ROOFART_AC") or os.path.join(os.path.dirname(os.path.dirname(KNOX)), "asset_creator")
for p in (KNOX, os.path.join(BT, "src"), os.path.join(BT, "src", "regional")):
    if p not in sys.path:
        sys.path.insert(0, p)

from knoxbuild import regional_uk as RU  # noqa: E402
import export_regional as X  # noqa: E402

PALETTE = os.path.join(BT, "palettes", "english.json")
SHEETS = os.environ.get("ROOFART_SHEETS") or os.path.join(AC, "Tile_creator", "build", "sheets", "roofs")
PRE_1919 = ("uk_vern", "uk_vernacular", "uk_georgian", "uk_town_cottage", "uk_victorian", "uk_edwardian")


def _style(sheet="roofs_uk_01_tile", sheet30="roofs_30_uk_01_tile"):
    return {"name": "x", "roof": {"slopes": {"tiles": {"SlopeS1": f"{sheet}_000", "Slope30S1": f"{sheet30}_016",
                                                       "SlopeE1": f"{sheet}_005"}},
                                  "tops": {"tiles": {"FlatTop": f"{sheet}_070"}},
                                  "caps": {"tiles": {"CapE1": "walls_house_uk_01_brick_flemish_048"}}}}


class RoofMossStyle(unittest.TestCase):
    def test_swaps_tile_and_slate(self):
        for cov in ("tile", "slate"):
            st = _style(f"roofs_uk_01_{cov}", f"roofs_30_uk_01_{cov}")
            got = RU.roof_moss_style({"roof_moss": True}, st)
            t = got["roof"]["slopes"]["tiles"]
            self.assertEqual(t["SlopeS1"], f"roofs_uk_01_{cov}_moss_000")
            self.assertEqual(t["Slope30S1"], f"roofs_30_uk_01_{cov}_moss_016")
            self.assertEqual(got["roof"]["tops"]["tiles"]["FlatTop"], f"roofs_uk_01_{cov}_moss_070")
            self.assertEqual(got["roof"]["caps"], st["roof"]["caps"])          # the gable walls stay
            self.assertEqual(st["roof"]["slopes"]["tiles"]["SlopeS1"], f"roofs_uk_01_{cov}_000")   # not in place

    def test_left_alone(self):
        st = _style()
        self.assertIs(RU.roof_moss_style({}, st), st)
        self.assertIs(RU.roof_moss_style(None, st), st)
        other = _style("roofs_uk_02_concrete_brown", "roofs_30_uk_02_concrete_brown")
        self.assertIs(RU.roof_moss_style({"roof_moss": True}, other), other)

    def test_dormers_keep_their_covering(self):
        self.assertEqual(RU.dormer_covering("roofs_uk_01_tile_moss_000"), "tile")
        self.assertEqual(RU.dormer_covering("roofs_uk_01_slate_moss_000"), "slate")
        self.assertEqual(RU.dormer_covering("roofs_30_uk_01_slate_moss_016"), "slate")


class RoofMossPalette(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pal = json.load(open(PALETTE, encoding="utf-8"))
        cls.styles = {s["name"]: s for s in cls.pal["palette"]["add"]}

    def test_only_old_clay_and_slate(self):
        mossy = {n: s for n, s in self.styles.items() if s.get("roof_moss")}
        self.assertGreaterEqual(len(mossy), 20)
        for n, s in mossy.items():
            self.assertIn(s.get("roof_sheet"), ("roofs_uk_01_tile", "roofs_uk_01_slate"), n)
            self.assertTrue(n.startswith(PRE_1919) or n == "uk_barn_black_tile", n)
            self.assertTrue(0 < s["roof_moss"] <= 0.6, n)

    def test_house_parts_share_by_row(self):
        name = "uk_vern_brick"
        out = {str(900000 + i): {"style": name, "levels": 2} for i in range(400)}
        feats = [{"properties": {"osm_id": k}} for k in out]
        X.house_parts(out, self.pal, os.path.join(HERE, "no_such_area"), feats)
        share = sum(1 for e in out.values() if e.get("roof_moss")) / len(out)
        self.assertAlmostEqual(share, self.styles[name]["roof_moss"], delta=0.08)
        # a terrace's units (one row) all or none
        units = {str(800000 + i): {"style": name, "levels": 2} for i in range(60)}
        feats = [{"properties": {"osm_id": k, "parent_osm_id": "7" if int(k) % 2 else "8", "unit": 0}} for k in units]
        X.house_parts(units, self.pal, os.path.join(HERE, "no_such_area"), feats)
        for parent in ("7", "8"):
            got = {bool(e.get("roof_moss")) for k, e in units.items() if ("7" if int(k) % 2 else "8") == parent}
            self.assertEqual(len(got), 1)

    def test_listed_choice_kept(self):
        out = {"1": {"style": "uk_vern_brick", "levels": 2, "roof_moss": False}}
        X.house_parts(out, self.pal, os.path.join(HERE, "no_such_area"), [{"properties": {"osm_id": "1"}}])
        self.assertIs(out["1"]["roof_moss"], False)


class PackOrder(unittest.TestCase):
    def test_moss_sheets_appended(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        names = ["roofs_uk_01_tile_moss", "roofs_30_uk_01_tile_moss", "roofs_uk_01_slate_moss", "roofs_30_uk_01_slate_moss"]
        self.assertEqual([n for n in order if n in names], names)
        self.assertEqual(len(order), len(set(order)))


def _lit_slope(name):
    from PIL import Image
    import numpy as np
    path = os.path.join(SHEETS, name + ".png")
    if not os.path.exists(path):                               # an unchanged sheet (slate): the built one
        path = os.path.join(AC, "Tile_creator", "build", "sheets", "roofs", name + ".png")
    im = np.asarray(Image.open(path).convert("RGBA")).astype(float)
    t = im[:256, :128]                                         # slot 0: SlopeS1, the lit south slope
    return t[..., :3][t[..., 3] > 0]


@unittest.skipUnless(os.path.exists(os.path.join(SHEETS, "roofs_uk_01_tile_moss.png")), "sheets not built")
class Sheets(unittest.TestCase):
    def test_clay_not_pink(self):
        r, g, b = _lit_slope("roofs_uk_01_tile").mean(0)
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        self.assertGreaterEqual(h * 360, 18.5)                 # orange-brown (was 17, a pink-mauve brown)
        self.assertGreater(g - b, 13)                          # (was 11)
        self.assertLess(s, 0.32)                               # weathered, not the fired red (user, 2026-10-18), browner than the hanging
        self.assertLess(l, 0.45)

    def test_moss_subtle(self):
        for cov in ("tile", "slate"):
            a, m = _lit_slope(f"roofs_uk_01_{cov}"), _lit_slope(f"roofs_uk_01_{cov}_moss")
            self.assertLess(abs(a.mean() - m.mean()), 12, cov)  # the covering still reads first

            def green(px):                                     # moss-green pixels' share
                return ((px[:, 1] > px[:, 0] + 3) & (px[:, 1] > px[:, 2] + 3)).mean()
            self.assertGreater(green(m) - green(a), 0.015, cov)
            self.assertLess(green(m), 0.12, cov)               # subtle


if __name__ == "__main__":
    unittest.main()
