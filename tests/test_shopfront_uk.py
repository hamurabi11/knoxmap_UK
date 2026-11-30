"""shopfront_uk: the small shops' and pubs' fronts outside (KnoxMap UK, 2026-10-29), placed by
the user's rules: wall pieces only on a seen outside wall of the front, A-boards and crates
only on a pavement square touching the front, never on a road, a kerb or by a door."""
import json
import os
import tempfile
import unittest

import numpy as np

from generator import pz_colors as C
from knoxbuild import beer_gardens as BG
from knoxbuild import regional_uk as R
from knoxbuild import shopfront_uk as S

W_, H_ = 6, 4          # the building: 6 x 4 squares at (10, 10)
X0, Y0 = 10, 10


def tbx(face="S", door=2, windows=()):
    """A .tbx with a UK shop front along its south (or north) side, squares 1-4, a door."""
    rows = "\n".join(",".join(["1"] * W_) + "," for _ in range(H_))
    fy = H_ if face == "S" else 0
    objs = [f'  <object type="wall" length="1" InteriorTile="0" x="{x}" y="{fy}" dir="W" Tile="1"/>'
            for x in range(1, 5)]
    objs.append(f'  <object type="door" FrameTile="0" x="{door}" y="{fy}" dir="N" Tile="2"/>')
    for x, y, d in windows:
        objs.append(f'  <object type="window" x="{x}" y="{y}" dir="{d}" Tile="3"/>')
    return (f'<?xml version="1.0"?>\n<building version="4" width="{W_}" height="{H_}">\n'
            ' <tile_entry category="exterior_walls">\n  <tile enum="West" tile="shopfronts_uk_01_72"/>\n </tile_entry>\n'
            ' <tile_entry category="doors">\n  <tile enum="West" tile="fixtures_doors_01_0"/>\n </tile_entry>\n'
            f" <floor>\n  <rooms>\n{rows}\n</rooms>\n" + "\n".join(objs) + "\n </floor>\n</building>\n")


def world(kerb_row=False, south=True):
    """Ground 30 x 30: pavement along the front (a row), road beyond."""
    g = np.zeros((30, 30, 3), np.uint8)
    g[:] = C.MEDIUM_GRASS
    row = Y0 + H_ if south else Y0 - 1
    g[row, :] = C.PALE_CONCRETE
    g[row + (1 if south else -1), :] = C.MEDIUM_ASPHALT
    return g, row


def run(style, face="S", kerb=False, windows=()):
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "b.tbx"), "w", encoding="utf-8") as f:
        f.write(tbx(face, windows=windows))
    g, row = world(south=face == "S")
    if kerb:
        with open(os.path.join(d, "m_structures.json"), "w", encoding="utf-8") as f:
            json.dump({"tiles": [[x, row, 0, "Floor", "street_curbs_uk_01_3"] for x in range(30)]}, f)
    occupied = np.zeros((30, 30), bool)
    occupied[Y0:Y0 + H_, X0:X0 + W_] = True
    dec = [("b.tbx", "", X0, Y0, W_, H_, None, None, None, None, None, style, None, "")]
    tiles, counts = S.place_shop_decor(d, "m", d, occupied, dec, ground=g)
    # the pieces on the building's own squares are painted into its .tbx (own_lot)
    tiles = tiles + S.painted(os.path.join(d, "b.tbx"), X0, Y0, S.outside_tiles(S.kits()))
    return tiles, counts, row


@unittest.skipUnless(any(S.kits().values()), "no asset_creator commercial kit built")
class TestShopFronts(unittest.TestCase):
    def test_a_chippy_front(self):
        tiles, counts, row = run({"uk_trade": "fish_chips"})
        names = {t[4] for t in tiles}
        kit = S.kits()["chippy"]
        self.assertIn(kit["uk_chippy_fish_sign"]["N"]["0,0"], names)
        sign = [t for t in tiles if t[4] == kit["uk_chippy_fish_sign"]["N"]["0,0"]][0]
        self.assertEqual((sign[0], sign[1], sign[3]), (X0 + 4, Y0 + H_, "WallFurniture4"))   # its end square
        self.assertEqual(counts.get("a_boards"), 1)
        self.assertGreaterEqual(counts.get("cards", 0), 1)

    def test_free_standing_pieces_on_the_pavement_by_the_front_only(self):
        for style in ({"uk_trade": "fish_chips"}, {"uk_trade": "newsagent"}, {"uk_pub": "inn"}):
            tiles, _c, row = run(style)
            for x, y, _z, layer, _t in tiles:
                if layer == "Furniture":
                    self.assertEqual(y, row)                          # touching the front, not the road
                    self.assertGreater(abs(x - (X0 + 2)), S.DOOR_CLEAR)   # clear of the door

    def test_nothing_on_a_kerb(self):
        tiles, counts, row = run({"uk_trade": "newsagent"}, kerb=True)
        self.assertFalse([t for t in tiles if t[3] == "Furniture"])
        self.assertEqual(counts.get("a_boards", 0), 0)

    def test_pieces_on_the_buildings_squares_go_in_its_tbx_once(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "b.tbx")
        with open(path, "w", encoding="utf-8") as f:
            f.write(tbx("S"))
        ours = S.outside_tiles(S.kits())
        tile = sorted(ours)[0]
        for _ in range(2):                             # a second run (Build's cache) clears the first's
            rest = S.own_lot(path, X0, Y0, [(X0 + 1, Y0 + H_, 0, "WallFurniture3", tile),
                                             (X0 + 1, Y0 - 1, 0, "Furniture", tile)], ours)
        self.assertEqual(rest, [(X0 + 1, Y0 - 1, 0, "Furniture", tile)])     # off its squares: loose
        self.assertEqual(S.painted(path, X0, Y0, ours), [(X0 + 1, Y0 + H_, 0, "WallFurniture3", tile)])

    def test_a_corner_shop(self):
        tiles, counts, _row = run({"uk_trade": "convenience"})
        names = {t[4] for t in tiles}
        self.assertIn(S.kits()["shop"]["uk_ice_cream_sign"]["N"]["0,0"], names)
        self.assertGreaterEqual(counts.get("crates", 0), 1)

    def test_a_north_front_takes_the_south_wall_pieces(self):
        tiles, _c, row = run({"uk_trade": "fish_chips"}, face="N")
        kit = S.kits()["chippy"]
        sign = kit["uk_chippy_fish_sign"]["S"]["0,0"]
        got = [t for t in tiles if t[4] == sign]
        self.assertEqual([(t[0], t[1]) for t in got], [(X0 + 4, Y0 - 1)])     # the square outside, its south edge
        north = {v["0,0"] for r in kit.values() for o, v in r.items() if o in ("N", "W") and isinstance(v, dict)}
        self.assertFalse([t for t in tiles if t[3].startswith("WallFurniture") and t[4] in north])

    def test_a_north_facing_inn(self):
        tiles, counts, _row = run({"uk_pub": "inn"}, face="N")
        self.assertEqual(sorted(t[0] for t in tiles if t[4] == S.kits()["pub"]["hanging_basket"]["N"]),
                         [X0 + 1, X0 + 3])

    def test_an_inn_has_baskets_either_side_of_its_door(self):
        tiles, counts, _row = run({"uk_pub": "inn"})
        baskets = sorted(t[0] for t in tiles if t[4] == S.kits()["pub"]["hanging_basket"]["S"])
        self.assertEqual(baskets, [X0 + 1, X0 + 3])

    def test_an_inn_gets_its_sign_and_baskets(self):
        if "red_lion" not in S.pub_order():
            self.skipTest("no asset_creator pubs.py")
        tiles, counts, row = run({"uk_pub": "inn", "uk_fascia": {"sign": "pub_red_lion"}})
        signs = [t for t in tiles if t[4].startswith(S.SIGN_SHEET)]
        self.assertEqual(len(signs), 1)
        self.assertEqual((signs[0][1], signs[0][3]), (row, "Furniture"))
        self.assertGreater(abs(signs[0][0] - (X0 + 2)), S.DOOR_CLEAR)      # clear of the door
        self.assertEqual((counts["inns signed"], counts["inns with baskets"], counts["inns with both"]), (1, 1, 1))

    def test_a_sign_the_street_laid_is_not_laid_twice(self):
        if "red_lion" not in S.pub_order():
            self.skipTest("no asset_creator pubs.py")
        k = S.pub_order().index("red_lion")
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "m_structures.json"), "w", encoding="utf-8") as f:
            json.dump({"tiles": [[0, 0, 0, "Furniture", f"pub_signs_uk_01_{2 * k}"]]}, f)
        self.assertEqual(S._signs_laid(d, "m", S.pub_order()), {"red_lion"})

    def test_an_estate_pub_grilles_and_its_garden(self):
        tiles, counts, _row = run({"uk_pub": "estate"}, windows=[(5, H_, "N")])
        self.assertEqual(counts.get("grilles"), 1)
        self.assertEqual(S.ESTATE_RECTS, [(X0, Y0, W_, H_)])
        self.assertTrue(BG._overlaps((X0 + 1, Y0, 2, 2), S.ESTATE_RECTS))
        self.assertIsNotNone(BG._steel_parts())


class TestStyle(unittest.TestCase):
    def test_a_pubs_kind(self):
        self.assertEqual(R.pub_kind_of({"pub_kind": "estate"}), "estate")
        self.assertEqual(R.pub_kind_of({"fascia": {"sign": "pub_swan"}}), "inn")
        self.assertIsNone(R.pub_kind_of({"trade": "newsagent"}))


if __name__ == "__main__":
    unittest.main()
