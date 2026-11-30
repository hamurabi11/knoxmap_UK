"""KnoxMap UK drains package (2026-11-17): soil stacks (housing_kit/soil_stacks.py's drains_uk_03,
regional_uk.soil_kit, tbx._lay_soil_stack) on a back or side wall, never the street front, a
paved square, a window's or a party wall's; no downpipes where a style has no gutter (thatch);
the palette's stacks by period; the 1970s panel's eaves shadow (no pale cap line). Run from Knoxmap:

    python -m unittest tests.test_drains_uk

KNOX_ASSET_CREATOR (environment) names another asset_creator folder (a scratch copy).
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MAPPING = os.path.dirname(PKG)
AC = os.environ.get("KNOX_ASSET_CREATOR") or os.path.join(os.path.dirname(MAPPING), "asset_creator")
sys.path[:0] = [PKG, os.path.join(MAPPING, "Building_types", "src"),
                os.path.join(MAPPING, "Building_types", "src", "regional")]
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild import assets_uk as A  # noqa: E402

PALETTE = os.path.join(MAPPING, "Building_types", "palettes", "english.json")
KIT = R.soil_kit("grey")
EXT = R.soil_kit({"kind": "cast_iron", "prefer": "extension"})
CAP = {"cappedW": True, "cappedN": True, "cappedE": True, "cappedS": True}


class St:
    def __init__(self, grid, party=(), windows=(), doors=()):
        self.grid, self.party = grid, set(party)
        self.windows, self.doors = list(windows), list(doors)


def box(w, h, cells=None):
    return [[1 if cells is None or (x, y) in cells else 0 for x in range(w)] for y in range(h)]


def lay(storeys, street="S", paved=None, kit=KIT, drains=None, user_tiles=None, gutters=None, cons=False):
    drains = drains if drains is not None else {}
    T._lay_soil_stack(storeys, kit, street, paved, gutters or {}, user_tiles or {}, {}, drains, "test house", cons)
    return drains


def stack_at(drains):
    """{(x, y): [levels]} of the soil stack's pieces."""
    out = {}
    for lv, tiles in drains.items():
        for at, t in tiles.items():
            if t.startswith(R.SOIL_SHEET):
                out.setdefault(at, []).append(lv)
    return out


class Kit(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(R.soil_kit("cast_iron")["tiles"][0][0], "drains_uk_03_000")
        self.assertEqual(KIT["tiles"][1][4], "drains_uk_03_019")         # grey: 10 on, North wall 5 on, vent 4
        self.assertEqual(R.soil_kit("black")["tiles"][0][2], "drains_uk_03_022")
        self.assertEqual(EXT["prefer"], "extension")
        self.assertIsNone(KIT["prefer"])
        self.assertIsNone(R.soil_kit("none"))
        self.assertIsNone(R.soil_kit(None))
        self.assertIn("soil_stack", A.UK_KEYS)                           # vanilla mode drops it

    def test_style_for(self):
        ov = {"buildings": {"1": {"drains": True, "gutter": "black", "soil_stack": "grey"},
                            "2": {"drains": True, "gutter": "none", "soil_stack": "cast_iron"},
                            "3": {"drains": True}}}
        s = R.style_for(ov, 1, None, {"name": "brick"})
        self.assertEqual(s["soil_stack"], KIT)
        s = R.style_for(ov, 2, None, {"name": "brick"})
        self.assertNotIn("drains", s)                                    # thatch: no gutter, no downpipes
        self.assertNotIn("gutters", s)
        self.assertIn("soil_stack", s)
        s = R.style_for(ov, 3, None, {"name": "brick"})
        self.assertEqual(s["drains"], R.DRAINS)                          # no gutter named: as before
        self.assertNotIn("soil_stack", s)


class Placement(unittest.TestCase):
    def test_side_wall_not_the_front(self):
        st = [St(box(8, 6)), St(box(8, 6))]
        got = stack_at(lay(st, street="S"))
        self.assertEqual(len(got), 1)
        (x, y), levels = next(iter(got.items()))
        self.assertEqual(x, 8)                                           # the east side (a West wall beyond)
        self.assertEqual(levels, [0, 1])                                 # foot, top: it ends at the eave
        d = lay(st, street="S")
        self.assertEqual(d[0][(x, y)], KIT["tiles"][0][0])
        self.assertEqual(d[1][(x, y)], KIT["tiles"][0][2])
        self.assertNotIn((x, y), d.get(2, {}))                           # (no vent over it: user, 2026-11-29)

    def test_the_back_first(self):
        st = [St(box(8, 6)), St(box(8, 6))]
        got = stack_at(lay(st, street="N"))                              # front to the north: the back faces the camera
        self.assertEqual([y for _x, y in got], [6])

    def test_not_on_a_gable(self):
        # a gabled house (ridge west-east) with its gutters: the stack under the south eave's
        # gutter, never up the east gable (its caps hide the top and the vent)
        st = [St(box(8, 6)), St(box(8, 6))]
        gut = {1: {(x, 6): "trims_gutter_uk_01_024" for x in range(9)}}
        self.assertEqual(stack_at(lay(st, street="S", gutters=gut)), {})   # the eave is the front
        (x, y), = stack_at(lay(st, street="N", gutters=gut))
        self.assertEqual(y, 6)                                           # the back eave faces the camera
        hip = {1: {**gut[1], **{(8, y): "trims_gutter_uk_01_025" for y in range(6)}}}
        (x, y), = stack_at(lay(st, street="S", gutters=hip))
        self.assertEqual(x, 8)                                           # a hipped side has an eave: allowed

    def test_clear_of_the_back_door(self):
        # the back faces the camera (front north), its door in the middle
        st = [St(box(6, 6), doors=[(3, 6, "N")]), St(box(6, 6))]
        (x, y), = stack_at(lay(st, street="N"))
        self.assertEqual(y, 6)                                           # no conservatory: on the back,
        self.assertGreaterEqual(abs(x - 3), 2)                           # the door's neighbours clear
        (x, y), = stack_at(lay(st, street="N", cons=True))
        self.assertEqual(x, 6)                                           # a conservatory wanted: the side
        st = [St(box(12, 6), doors=[(2, 6, "N")]), St(box(12, 6))]
        (x, y), = stack_at(lay(st, street="N", cons=True))
        self.assertEqual(y, 6)                                           # a long back: on it, past the conservatory
        self.assertGreaterEqual(abs(x - 2), 4)

    def test_no_gutters_no_gable_either(self):
        # thatch: no gutters, but the eaves they would take (as tbx works them out) keep it off the gable
        st = [St(box(8, 6)), St(box(8, 6))]
        eaves = {}
        T._lay_gutters(st, 8, 6, {2: [("PeakWE", "Three", CAP, (0, 0, 8, 6))]},
                       {"main": ["-"] * 8, "dormer": ["-"] * 8}, eaves, None, None)
        self.assertEqual(stack_at(lay(st, street="S", gutters=eaves)), {})
        (x, y), = stack_at(lay(st, street="N", gutters=eaves))
        self.assertEqual(y, 6)

    def test_room_round_it(self):
        # never on a window's square; best with plain wall either side (no window jamb, downpipe
        # or corner next to it: review)
        st = [St(box(8, 10), windows=[(8, 3, "W")]), St(box(8, 10), windows=[(8, 2, "W"), (8, 3, "W")])]
        pipes = {lv: {(8, 9): "drains_uk_02_000"} for lv in (0, 1)}
        (x, y), = stack_at(lay(st, street="S", drains=pipes))
        self.assertEqual(x, 8)
        self.assertIn(y, (5, 6, 7))
        st = [St(box(8, 6), windows=[(8, 3, "W")]), St(box(8, 6), windows=[(8, 2, "W"), (8, 4, "W")])]
        (x, y), = stack_at(lay(st, street="S"))                          # all crowded: still one, off the windows
        self.assertNotIn(y, (2, 3, 4))

    def test_never_on_paving(self):
        st = [St(box(8, 6)), St(box(8, 6))]
        paved = [[8, y] for y in range(6)]
        self.assertEqual(stack_at(lay(st, street="S", paved=paved)), {})  # front and side both on the street

    def test_not_on_a_party_wall_or_a_downpipe(self):
        party = {(8, y, "W") for y in range(6)}
        st = [St(box(8, 6), party), St(box(8, 6), party)]
        self.assertEqual(stack_at(lay(st, street="S")), {})               # a mid-terrace house: none seen
        st = [St(box(8, 6)), St(box(8, 6))]
        pipes = {lv: {(8, y): "drains_uk_02_000" for y in range(6) if y != 3} for lv in (0, 1)}
        got = stack_at(lay(st, street="S", drains=pipes))
        self.assertEqual(list(got), [(8, 3)])

    def test_a_bungalow(self):
        st = [St(box(8, 6))]
        d = lay(st, street="S")
        (at, levels), = stack_at(d).items()
        self.assertEqual(levels, [0])
        self.assertEqual(d[0][at], KIT["tiles"][0][3])                   # one storey: foot, branch and length

    def test_victorian_back_extension(self):
        # the main house 5 x 6, two storeys; a one-storey back extension 3 x 4 behind it (south:
        # the front faces north here, so the back faces the camera)
        main = {(x, y) for x in range(5) for y in range(6)}
        wing = main | {(x, y) for x in range(2) for y in range(6, 10)}
        st = [St(box(5, 10, wing)), St(box(5, 10, main))]
        got = stack_at(lay(st, street="N", kit=EXT))
        (x, y), = got
        self.assertTrue(y == 10 or (x == 2 and 6 <= y < 10), (x, y))    # on the extension's back or side
        self.assertEqual(got[(x, y)], [0])                               # its one storey
        got = stack_at(lay(st, street="N", kit=KIT))
        (x, y), = got
        self.assertEqual(got[(x, y)], [0, 1])                            # without the preference: full height


class Listed(unittest.TestCase):
    def test_listed_homes_get_cast_iron(self):
        sys.path[:0] = [os.path.join(AC, "listed_building_maker"), os.path.join(AC, "Tile_creator", "src"), AC]
        import design as D
        self.assertEqual(D.listed_parts("brick_flemish", "tile", "sash_georgian")["soil_stack"], "cast_iron")
        self.assertEqual(D.listed_parts("timber_white", "thatch", "casement_leaded")["soil_stack"], "none")   # thatch
        import apply as AP
        self.assertIn("soil_stack", AP.OWNED)
        e = {"soil_stack": "grey"}
        AP.listed_parts(e, {"soil_stack": "cast_iron"}, 1, True, True)
        self.assertEqual(e["soil_stack"], "cast_iron")
        e = {"soil_stack": "grey"}
        AP.listed_parts(e, {"soil_stack": "cast_iron"}, 1, True, False)
        self.assertNotIn("soil_stack", e)                                # not a home (a barn, a church)


class Palette(unittest.TestCase):
    def test_by_period(self):
        with open(PALETTE, encoding="utf-8") as f:
            st = {s["name"]: s for s in json.load(f)["palette"]["add"]}
        kind = lambda n: (st[n]["soil_stack"]["kind"] if isinstance(st[n]["soil_stack"], dict)   # noqa: E731
                          else st[n]["soil_stack"])
        for n, s in st.items():
            if s.get("gutter") and s["gutter"] != "none":                # every house style but thatch has one
                self.assertIn(R.soil_kit(s.get("soil_stack")) and kind(n), R.SOIL_KINDS, n)
        for n in ("uk_georgian_town", "uk_victorian_terrace", "uk_edwardian", "uk_interwar_30s", "uk_council_iw",
                  "uk_postwar_50s"):
            self.assertEqual(kind(n), "cast_iron", n)
        for n in ("uk_estate_70s", "uk_estate_70s_panel", "uk_council_70s", "uk_bungalow_70s"):
            self.assertEqual(kind(n), "grey", n)
        for n in ("uk_estate_80s", "uk_terrace_80s", "uk_social_80s"):
            self.assertEqual(kind(n), "black", n)
        self.assertIsNone(R.soil_kit(st["uk_vern_thatch"]["soil_stack"]))   # none under thatch
        self.assertEqual(st["uk_victorian_terrace"]["soil_stack"]["prefer"], "extension")


class PanelEaves(unittest.TestCase):
    def test_no_pale_cap_line(self):
        sys.path[:0] = [os.path.join(AC, "housing_kit")]
        import numpy as np
        import housing_kit as H
        tex = H.panel_70s(np.random.default_rng(1), (230, 230, 228))
        top = tex[0].mean() * 1.12                                       # the wall's thin top (wall_kit.paint: TOP_LIGHT)
        self.assertLess(top, 0.75 * tex[40].mean())                      # in the eave's shadow, not a pale line
        self.assertTrue(all(tex[k].mean() <= tex[k + 1].mean() + 3 for k in range(5)))   # darkest at the top


if __name__ == "__main__":
    unittest.main()
