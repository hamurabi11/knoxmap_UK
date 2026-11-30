"""KnoxMap UK build round 6 (2026-11-16): the street front composed as one elevation (windows
over windows and doors, symmetric stretches, wide windows in pairs), a low 30-degree pitch on
the 1960s-70s styles, chimney stacks by style, and a joined row's homes in their own colours.
Run from Knoxmap with PYTHONPATH pointing at scratchpad/pre6 (imports roofpkg6)."""
import unittest

from knoxbuild import regional_uk as R
from knoxbuild import tbx as T
from knoxbuild.layout import Plan


def storey(w, h, rooms, doors=(), windows=(), party=()):
    """A storey `w` x `h` whose grid is `rooms` (rows of room indices)."""
    p = Plan(width=w, height=h, grid=[list(r) for r in rooms], doors=list(doors), windows=list(windows))
    p.party = set(party)
    return p


def front_ts(st, y):
    return sorted(x for x, yy, d in st.windows if d == "N" and yy == y)


class Fill(unittest.TestCase):
    def test_symmetric_and_spaced(self):
        for a in range(0, 3):
            for n in range(1, 14):
                b = a + n - 1
                for g in (1, 2):
                    s = T._fill(a, b, g)
                    # mirror-symmetric about the stretch's middle (a lone middle group on a
                    # stretch of the other parity can only stand half a square off it)
                    mirror = sorted(a + b + 1 - g - x for x in s)
                    off = [abs(p - q) for p, q in zip(mirror, s)]
                    self.assertTrue(max(off, default=0) <= (1 if len(s) % 2 and (n - g) % 2 else 0), (a, b, g, s))
                    self.assertTrue(all(a <= x and x + g - 1 <= b for x in s))
                    self.assertTrue(all(q - p >= g + T.FRONT_PIER for p, q in zip(s, s[1:])), (a, b, g, s))

    def test_counts(self):
        self.assertEqual(T._fill(1, 5, 1), [1, 3, 5])
        self.assertEqual(T._fill(1, 5, 2), [1, 4])


class Compose(unittest.TestCase):
    def test_detached_symmetric_about_the_door(self):
        # 9 wide, 2 storeys, front to the south (y = 6), door in the middle
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(4, 6, "N")], windows=[(1, 6, "N"), (2, 6, "N"), (7, 6, "N")])
        g1 = storey(9, 6, rooms, windows=[(3, 6, "N")])
        T._compose_front([g0, g1], {"street_side": "S", "name": "uk_x"}, lambda lvl: set(), {})
        ground = front_ts(g0, 6)
        self.assertEqual(sorted(8 - x for x in ground), ground)       # symmetric about x = 4
        # every ground opening (windows and the door) has a window over it
        self.assertEqual(front_ts(g1, 6), sorted(ground + [4]))

    def test_wide_pairs_in_pairs(self):
        rooms = [[1] * 4 + [2] * 5 for _ in range(6)]       # an inside wall at x = 4
        g0 = storey(9, 6, rooms, doors=[(1, 6, "N")])
        g1 = storey(9, 6, rooms)
        wide = T._compose_front([g0, g1], {"street_side": "S", "name": "uk_x", "wide_windows": "upvc_wide_70s"},
                                lambda lvl: set(), {})
        self.assertTrue(wide)
        edges = {(lvl, e) for lvl, e in wide}
        for lvl, (x, y, d) in wide:
            self.assertTrue({(lvl, (x - 1, y, d)), (lvl, (x + 1, y, d))} & edges)   # never a lone half
        # the floor above repeats the ground floor's pairs
        self.assertEqual(sorted(e for l, e in wide if l == 1), sorted(e for l, e in wide if l == 0))

    def test_georgian_door_at_an_end_still_glazed(self):
        rooms = [[1] * 6 for _ in range(6)]
        g0 = storey(6, 6, rooms, doors=[(4, 6, "N")])
        T._compose_front([g0], {"street_side": "S", "name": "uk_georgian_town"}, lambda lvl: set(), {})
        self.assertTrue(front_ts(g0, 6))

    def test_never_on_party_or_inside_walls(self):
        rooms = [[1] * 5 for _ in range(6)]
        party = {(0, y, "W") for y in range(6)} | {(5, y, "W") for y in range(6)}
        g0 = storey(5, 6, rooms, doors=[(1, 6, "N")], party=party)
        T._compose_front([g0], {"street_side": "S", "name": "uk_x"}, lambda lvl: set(), {})
        for x, y, d in g0.windows:
            self.assertEqual((d, y), ("N", 6))
            self.assertTrue(rooms[y - 1][x])
            self.assertNotIn((x, y, d), g0.doors)

    def test_terrace_units_repeat(self):
        """Two equal terrace units, doors at the same end: the same openings."""
        out = []
        for _ in range(2):
            rooms = [[1] * 5 for _ in range(7)]
            g0 = storey(5, 7, rooms, doors=[(1, 7, "N")], windows=[(3, 7, "N")])
            g1 = storey(5, 7, rooms, windows=[(2, 7, "N")])
            T._compose_front([g0, g1], {"street_side": "S", "name": "uk_x"}, lambda lvl: set(), {})
            out.append((front_ts(g0, 7), front_ts(g1, 7)))
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[0][1], sorted(out[0][0] + [1]))

    def test_georgian_bays_from_the_door(self):
        rooms = [[1] * 11 for _ in range(8)]
        g0 = storey(11, 8, rooms, doors=[(5, 8, "N")])
        g1 = storey(11, 8, rooms)
        T._compose_front([g0, g1], {"street_side": "S", "name": "uk_georgian_town"}, lambda lvl: set(), {})
        self.assertEqual(front_ts(g0, 8), [1, 3, 7, 9])
        self.assertEqual(front_ts(g1, 8), [1, 3, 5, 7, 9])          # five bays

    def test_attic_wall_left_alone(self):
        rooms = [[1] * 9 for _ in range(6)]
        g0 = storey(9, 6, rooms, doors=[(4, 6, "N")])
        g1 = storey(9, 6, rooms, windows=[(2, 6, "N")])
        roofed = {1: {(x, 5) for x in range(9)}}
        T._compose_front([g0, g1], {"street_side": "S", "name": "uk_x"}, lambda lvl: set(), roofed)
        self.assertEqual(g1.windows, [(2, 6, "N")])


class WideEntry(unittest.TestCase):
    def test_entries(self):
        e = R.wide_window_entry("crittall_wide")
        self.assertEqual(e["tiles"], {"West": "fixtures_windows_uk_03_010", "North": "fixtures_windows_uk_03_011"})
        self.assertIsNone(R.wide_window_entry(None))

    def test_make_style_copies_the_fields(self):
        base = {"brick": {"name": "brick", "exterior": {"tiles": {}}, "roof": {}}}
        s = R.make_style({"name": "x", "like": "brick", "wide_windows": "upvc_wide_70s", "low_pitch": True,
                          "stacks": "gable_ends"}, base)
        self.assertEqual((s["wide_windows"], s["low_pitch"], s["stacks"]), ("upvc_wide_70s", True, "gable_ends"))


class LowPitch(unittest.TestCase):
    def test_gable_takes_30_degrees_on_a_narrow_range(self):
        for across in (3, 5, 6, 7):
            p45, p30 = {}, {}
            R._gable(p45, "WE", (0, 0, 8, across), 2, lambda c: True, True)
            R._gable(p30, "WE", (0, 0, 8, across), 2, lambda c: True, True, low_pitch=True)
            self.assertEqual(p45[2][0][0], "PeakWE")
            self.assertEqual(p30[2][0][0], "Peak30WE", across)
            if across % 2 == 0:
                self.assertEqual(p30[1][0][0], "FlatTop")             # the strip on the far side
        p = {}
        R._gable(p, "WE", (0, 0, 8, 2), 2, lambda c: True, True, low_pitch=True)
        self.assertEqual(p[2][0][0], "PeakWE")                       # two across: no 30-degree roof

    def test_roof_pieces(self):
        caps = {"cappedW": True, "cappedN": True, "cappedE": True, "cappedS": True}
        steep = T._roof_pieces([(0, 0, 8, 6, caps)], True, True)
        low = T._roof_pieces([(0, 0, 8, 6, caps)], True, True, low_pitch=True)
        self.assertEqual(steep[0][0], "PeakWE")
        self.assertIn(low[-1][0], ("Peak30WE", "Peak30Quad"))

    def test_roof_plan_passes_it(self):
        ov = {"buildings": {"1": {"roof": [[0, 0, 9, 6, "WE", 2]]}}}
        mask = [[1] * 9 for _ in range(6)]
        steep = R.roof_plan(ov, "1", 0, 0, mask, roof30=True)
        low = R.roof_plan(ov, "1", 0, 0, mask, roof30=True, low_pitch=True)
        self.assertEqual({p[0] for ps in steep["pieces"].values() for p in ps} - {"FlatTop"}, {"PeakWE"})
        self.assertIn("Peak30WE", {p[0] for ps in low["pieces"].values() for p in ps})


class Stacks(unittest.TestCase):
    roof = {"levels": 2, "pieces": {2: [("PeakWE", "Two", {}, (0, 0, 9, 5))]}}

    def test_gable_ends(self):
        out = R.chimney_tiles(self.roof, 10, 20, stacks="gable_ends")
        spots = sorted({(x, y) for x, y, *_ in out})
        self.assertEqual(spots, [(10, 22), (18, 22)])
        self.assertEqual(sum(1 for t in out if t[3] == "Furniture2"), 2)     # pots on each

    def test_party_walls(self):
        party = lambda x, y: x == 9          # noqa: E731 - the house to the west only
        out = R.chimney_tiles(self.roof, 10, 20, stacks="party_walls", party=party)
        self.assertEqual(sorted({(x, y) for x, y, *_ in out}), [(10, 22)])
        alone = R.chimney_tiles(self.roof, 10, 20, stacks="party_walls", party=lambda x, y: False)
        self.assertEqual(alone, R.chimney_tiles(self.roof, 10, 20))

    def test_not_buried_in_a_band(self):
        """A depth Three gable seven or more across has a flat band of top tiles on the level
        above its roof (buildroofs.band_squares): a stack under it was hidden, its TV aerial
        floating. Each stack stands on the band, the aerial a level over it."""
        from knoxbuild import buildroofs
        for kind, box in (("PeakWE", (0, 0, 9, 7)), ("PeakNS", (0, 0, 7, 9))):
            roof = {"levels": 2, "pieces": {2: [(kind, "Three", {}, box)]}}
            o = {"RoofType": kind, "Depth": "Three", "x": 0, "y": 0, "width": box[2], "height": box[3]}
            band = buildroofs.band_squares(lambda n: {"West1": "top", "North1": "top"}, {}, o)
            for stacks in (None, "gable_ends"):
                out = R.chimney_tiles(roof, 10, 20, stacks=stacks)
                rows = [t for t in out if t[3] == "Furniture"]
                self.assertTrue(rows)
                for x, y, z, *_ in out:
                    self.assertIn((x - 10, y - 20), band)
                    self.assertEqual(z, 3, (kind, stacks))                  # on the band, a floor up
                aerial = next(a for a in (R.aerial_tiles(out, "house", s, "N") for s in range(20)) if a)
                for x, y, z, *_ in aerial:
                    self.assertIn((x, y, z - 1), {(t[0], t[1], t[2]) for t in rows})
        # a depth Two gable has no band: its stacks stay on the roof's floor
        self.assertEqual({t[2] for t in R.chimney_tiles(self.roof, 10, 20)}, {2})


class Homes(unittest.TestCase):
    def test_slices_and_accents(self):
        import numpy as np
        m = np.ones((5, 12), bool)
        sl = R.home_slices(m, 3)
        self.assertEqual([min(x for x, _ in s) for s in sl], [0, 4, 8])
        made = {n: {"exterior": {"category": "exterior_walls", "tiles": {"West": n}}} for n in ("a", "b", "c")}
        ov = {"_styles": made, "palette": {"add": [{"name": "b", "upper_wall": "walls_up_b"}, {"name": "c"}]}}
        upper = [{"cells": {(x, y) for x in range(12) for y in range(5)}, "entry": {}, "from_level": 1}]
        acc = R.home_accents(ov, {"style": "a", "render": ["a", "b", "c"]}, m, upper, 2)
        self.assertEqual(len(acc), 3)                      # b: ground + upper, c: one for all floors
        self.assertEqual(acc[0]["levels"], [0])
        self.assertEqual(acc[1]["entry"]["tiles"]["West"], "walls_up_b_000")
        self.assertEqual(min(x for x, _ in upper[0]["cells"]), 0)
        self.assertEqual(max(x for x, _ in upper[0]["cells"]), 3)      # a's squares keep the row's upper wall


if __name__ == "__main__":
    unittest.main()
