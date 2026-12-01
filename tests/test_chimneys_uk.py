"""chimneys (round 2, 2026-11-17): chimney stacks in the walls' brick (housing_kit/roof_details.py,
fixtures_chimneys_uk_01) in place of vanilla's pink-red stack.

    cd Mapping/Knoxmap && .venv/Scripts/python.exe -m unittest tests.test_chimneys_uk

The sheet checks read the built sheet (Tile_creator/build/sheets/<group>) when it is there and are
skipped otherwise; CHIMNEYS_SHEETS (environment) points them at another folder (the patch's staged
sheets/), CHIMNEYS_AC at another asset_creator."""
import colorsys
import glob
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KNOX = os.path.dirname(HERE)
sys.path.insert(0, KNOX)
import ukdirs  # noqa: E402 - where the UK chain is, in either layout
BT = ukdirs.UK
AC = os.environ.get("CHIMNEYS_AC") or ukdirs.ASSETS or ""
for p in (KNOX, os.path.join(AC, "housing_kit"), os.path.join(AC, "listed_building_maker")):
    if p not in sys.path:
        sys.path.insert(0, p)

from knoxbuild import regional_uk as RU  # noqa: E402

PALETTE = os.path.join(BT, "palettes", "english.json")
SHEET = "fixtures_chimneys_uk_01"


def _sheet_path():
    d = os.environ.get("CHIMNEYS_SHEETS")
    if d:
        return os.path.join(d, SHEET + ".png")
    got = glob.glob(os.path.join(AC, "Tile_creator", "build", "sheets", "*", SHEET + ".png"))
    return got[0] if got else os.path.join(AC, "none", SHEET + ".png")


class Kinds(unittest.TestCase):
    def test_kinds_and_like(self):
        import roof_details as RD
        self.assertEqual(RD.STACK_SHEET, SHEET)
        self.assertEqual(RD.STACK_NAMES[:2], ["stock", "flemish"])           # the palette's slots 0, 1
        self.assertEqual(len(RD.STACK_NAMES), 9)
        self.assertEqual(RD.STACK_LIKE, "fixtures_fireplaces_01_64")
        # pots sit on the stack's rim where they sat on vanilla's
        self.assertAlmostEqual(RD.STACK_CAP[-1][1], RD.STACK_TOP)

    def test_pack_order(self):
        order = json.load(open(os.path.join(AC, "housing_kit", "sheets.order.json"), encoding="utf-8"))
        self.assertIn(SHEET, order)
        self.assertEqual(order.count(SHEET), 1)


class Palette(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.styles = {s["name"]: s for s in json.load(open(PALETTE, encoding="utf-8"))["palette"]["add"]}

    def test_no_uk_style_on_the_pink_stack(self):
        pink = [n for n, s in self.styles.items() if n.startswith("uk_") and s.get("chimney") == "fixtures_fireplaces_01_064"]
        self.assertEqual(pink, [])

    def test_stacks_by_wall(self):
        want = {"uk_georgian_town": 1, "uk_edwardian": 2, "uk_edwardian_tilehung": 2, "uk_edwardian_tilehung_brick": 3,
                "uk_victorian_poly": 5, "uk_council_pw": 7, "uk_town_cottage_white_bright_tilehung": 0,
                "uk_georgian_stucco": 0}
        for name, k in want.items():
            self.assertEqual(self.styles[name]["chimney"], f"{SHEET}_{k:03d}", name)
            self.assertEqual(RU.chimney_for(dict(self.styles[name])), f"{SHEET}_{k:03d}")

    def test_listed_stacks(self):
        import design as D
        pal = json.load(open(PALETTE, encoding="utf-8"))["palette"]
        self.assertEqual(D.style_spec("uk_brick_flemish__tile__mullion", pal)["chimney"], f"{SHEET}_001")
        self.assertEqual(D.style_spec("uk_tile_hung__tile__casement", pal)["chimney"], f"{SHEET}_000")
        self.assertEqual(D.style_spec("uk_stone__tile__mullion", pal)["chimney"], "fixtures_fireplaces_01_068")


@unittest.skipUnless(os.path.exists(_sheet_path()), "stack sheet not built")
class Sheet(unittest.TestCase):
    def test_not_pink(self):
        import numpy as np
        from PIL import Image
        im = np.asarray(Image.open(_sheet_path()).convert("RGBA")).astype(float)
        slots = json.load(open(_sheet_path()[:-4] + ".slots.json", encoding="utf-8"))
        self.assertEqual(set(slots), {"fixtures_fireplaces_01_64"})
        for k in range(len(slots)):
            t = im[(k // 8) * 256:(k // 8 + 1) * 256, (k % 8) * 128:(k % 8 + 1) * 128]
            body = t[150:230][..., :3][t[150:230][..., 3] > 0]        # the shaft, under the cap
            self.assertGreater(len(body), 2000, k)
            r, g, b = np.median(body, 0)
            h, _l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
            self.assertTrue(10 <= h * 360 <= 26, (k, h * 360))       # brick red to orange-brown (vanilla: 4, pink)
            self.assertLess(max(r, g, b), 175, k)                    # not pale


if __name__ == "__main__":
    unittest.main()
