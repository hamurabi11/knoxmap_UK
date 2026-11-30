"""KnoxMap UK H1 (doorsteps and fronts, first batch, 2026-11-17): knoxbuild/fronts_uk.py on made-up
streets - nothing on a street square (the user's rule), the rates and their clustering by street,
bin day on one stretch, the gate piers' ornaments, the doorsteps' channel and Build's hook. Run from
Knoxmap:

    python -m unittest tests.test_h1_fronts_uk
"""
import os
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [PKG]
if not os.path.isdir(os.path.join(PKG, "generator")):          # (a scratch knoxbuild: the live generator)
    sys.path.append(os.environ["KNOXMAP_LIVE"])
from generator import pz_colors as C  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import fronts_uk as F  # noqa: E402

assert os.path.abspath(F.__file__).startswith(os.path.abspath(PKG)), F.__file__

HW, HD = 5, 6                     # a terraced house: 5 wide, 6 deep, its door in the south wall


def tbx(w, h, door_x):
    """A one-storey house of one room, its front door in the south wall at door_x."""
    rows = "\n".join(",".join("1" for _ in range(w)) + ("," if y < h - 1 else "") for y in range(h))
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<building version="4" width="{w}" height="{h}">\n'
            f' <room Name="living" InteriorWall="0" Floor="0"/>\n <floor>\n  <rooms>\n{rows}\n</rooms>\n'
            f'  <object type="door" x="{door_x}" y="{h}" dir="N" FrameTile="0" Tile="0"/>\n </floor>\n</building>\n')


def street_map(tmp, streets=1, houses=8, front=3, name="H1Test", style="uk_victorian_terrace",
               doorstep="steps:quarry2;milk", gap=0):
    """`streets` west-east streets, each with a row of `houses` houses on its north side facing it,
    `front` squares of front garden (lawn) with a paved path from each door, then a pavement two
    squares wide and a road. Returns (out_dir, map_name, bdir, occupied, rows, street mask)."""
    out = os.path.join(tmp, name)
    bdir = os.path.join(out, "buildings")
    os.makedirs(bdir, exist_ok=True)
    pitch = HD + front + 2 + 4 + 3                 # house, garden, pavement, road, the back gardens
    W, H = 10 + houses * (HW + gap) + 10, 6 + streets * pitch + 6
    g = np.zeros((H, W, 3), np.uint8)
    g[:] = C.MEDIUM_GRASS
    occ = np.zeros((H, W), bool)
    rows = []
    for s in range(streets):
        y0 = 6 + s * pitch
        ys = y0 + HD + front
        g[ys:ys + 2, :] = C.PALE_CONCRETE              # the pavement
        g[ys + 2:ys + 6, :] = C.DARK_ASPHALT           # the road
        for i in range(houses):
            x0 = 10 + i * (HW + gap)
            occ[y0:y0 + HD, x0:x0 + HW] = True
            door = 1 + (i % 2) * 2
            fn = f"{name}_{s}_{i}.tbx"
            open(os.path.join(bdir, fn), "w", encoding="utf-8").write(tbx(HW, HD, door))
            g[y0 + HD:ys, x0 + door] = C.PAVING_STONE  # the front path
            rows.append({"file": fn, "tile_x": x0, "tile_y": y0, "width": HW, "height": HD, "kind": "house",
                         "style": style, "doorstep": doorstep, "landmark": 0})
    Image.fromarray(g, "RGB").save(os.path.join(out, f"{name}.bmp"))
    street = np.zeros((H, W), bool)
    for c in (C.PALE_CONCRETE, C.DARK_ASPHALT):
        street |= (g == np.array(c, np.uint8)).all(-1)
    return out, name, bdir, occ, rows, street


class Turned:
    """Every kind on every front (shares up, every stretch keen): the most the rule is tested on."""

    def __enter__(self):
        self.saved = (F.SHARES, F.STREET_KEEN, F.MAX_KINDS)
        F.SHARES = {k: {p: 1.0 for p in v} for k, v in F.SHARES.items()}
        F.STREET_KEEN = ((1.0, 1.0),)
        F.MAX_KINDS = 4
        return self

    def __exit__(self, *a):
        F.SHARES, F.STREET_KEEN, F.MAX_KINDS = self.saved


def kind_of(tile):
    if tile.startswith("floors_rugs"):
        return "mat"
    if tile.startswith("garden_uk_01"):
        return "bin"
    i = int(tile.rsplit("_", 1)[1])
    return "mat" if i < 8 else "pot" if i < 32 else "bin" if i < 36 else "bike" if i < 40 else "pier"


def ours(lights):
    return [t for t in lights if str(t[4]).startswith(BT.ED34_DOORSTEP_SHEETS) and not
            str(t[4]).startswith("doorsteps_uk_01_")]


class NeverOnTheStreet(unittest.TestCase):
    """The user's rule: no clutter on pavement or road squares - bins out on bin day too."""

    def check(self, front, gap=0):
        with tempfile.TemporaryDirectory() as tmp, Turned():
            out, name, bdir, occ, rows, street = street_map(tmp, streets=3, houses=8, front=front, gap=gap)
            lights = []
            counts = F.place(out, name, bdir, occ, rows, lights)
            got = ours(lights)
            self.assertTrue(got, counts)
            for x, y, z, layer, tile in got:
                self.assertFalse(street[y, x], (x, y, tile))
                self.assertFalse(occ[y, x], (x, y, tile))
            self.assertEqual(counts["refused_street"], 0)
            return counts, got, street

    def test_gardens_three_deep(self):
        counts, got, street = self.check(3)
        for kind in ("mats", "pots", "bins", "bikes"):
            self.assertGreater(counts[kind], 0, kind)

    def test_gardens_one_and_two_deep(self):
        for front in (1, 2):
            self.check(front)

    def test_bin_day_at_the_front_edge(self):
        counts, got, street = self.check(4, gap=1)
        self.assertGreater(counts["bin_day"], 0)
        # bin day's bins: on the garden square next to the pavement, on one street only
        edge = [(x, y) for x, y, _z, _l, t in got if kind_of(t) == "bin" and street[y + 1, x]]
        self.assertTrue(edge)
        self.assertEqual(len({y for _x, y in edge}), 1, edge)

    def test_a_put_on_the_street_is_refused(self):
        """A square on the pavement is refused by place's one way in, whatever asks for it: shown by
        taking the gardens away (every square in front of a door is pavement but the door's own)."""
        with tempfile.TemporaryDirectory() as tmp, Turned():
            out, name, bdir, occ, rows, street = street_map(tmp, streets=1, houses=6, front=1)
            lights = []
            F.place(out, name, bdir, occ, rows, lights)
            for x, y, *_ in ours(lights):
                self.assertFalse(street[y, x])


class Rates(unittest.TestCase):
    def test_low_and_clustered(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, name, bdir, occ, rows, street = street_map(tmp, streets=12, houses=16, front=3, gap=1)
            lights = []
            counts = F.place(out, name, bdir, occ, rows, lights)
            homes = len(rows)
            # each kind on a minority of fronts; a bicycle rare
            self.assertLess(counts["mats"], 0.40 * homes)
            self.assertLess(counts["pots"], 0.60 * homes)          # (a pair counts two)
            self.assertLess(counts["bikes"], 0.08 * homes)
            self.assertGreater(counts["mats"] + counts["pots"] + counts["bins"], 0.05 * homes)
            # no front with more than MAX_KINDS kinds
            kinds = Counter()
            for x, y, _z, _l, t in ours(lights):
                row = next(r for r in rows if r["tile_x"] <= x < r["tile_x"] + HW
                           and r["tile_y"] <= y < r["tile_y"] + HD + 4)
                kinds[(row["file"], kind_of(t))] += 1
            per = Counter(f for f, _k in kinds)
            self.assertLessEqual(max(per.values()), F.MAX_KINDS)
            # clustered: the streets differ (a quiet street and a keen one)
            by_street = Counter(int(f.split("_")[1]) for f, k in kinds if k in ("mat", "pot"))
            vals = [by_street.get(s, 0) for s in range(12)]
            self.assertGreater(max(vals) - min(vals), 2, vals)

    def test_keenness_shares(self):
        got = Counter(F.keenness(("S", i, 0)) for i in range(4000))
        for share, k in F.STREET_KEEN:
            self.assertAlmostEqual(got[k] / 4000, share, delta=0.03)

    def test_period_lookup(self):
        self.assertEqual(F.period_of("uk_victorian_terrace"), "old")
        self.assertEqual(F.period_of("uk_brick_flemish__slate__sash"), "old")
        self.assertEqual(F.period_of("uk_estate_80s"), "modern")
        self.assertEqual(F.period_of("uk_council_iw_rough"), "interwar")
        self.assertIsNone(F.period_of("uk_flats_80s"))
        self.assertIsNone(F.period_of("uk_superstore_brick"))

    def test_same_on_a_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, name, bdir, occ, rows, street = street_map(tmp, streets=2, houses=10)
            a, b = [], []
            F.place(out, name, bdir, occ, rows, a)
            F.place(out, name, bdir, occ, rows, b)
            self.assertEqual(a, b)

    def test_flats_and_shops_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp, Turned():
            out, name, bdir, occ, rows, street = street_map(tmp, streets=1, houses=6, style="uk_flats_80s")
            lights = []
            self.assertEqual(F.place(out, name, bdir, occ, rows, lights)["homes"], 0)
            self.assertEqual(lights, [])


class Bins(unittest.TestCase):
    """1993: a galvanised dustbin or a charcoal wheelie bin, one a home, as the back gardens' (no
    green or blue recycling bins), on bin day too."""

    def test_the_mix(self):
        with tempfile.TemporaryDirectory() as tmp, Turned():
            out, name, bdir, occ, rows, street = street_map(tmp, streets=10, houses=12, front=3, gap=1)
            lights = []
            F.place(out, name, bdir, occ, rows, lights)
            bins = Counter(t for *_r, t in ours(lights) if kind_of(t) == "bin")
            self.assertTrue(bins)
            allowed = {"garden_uk_01_4"} | {f"garden_uk_01_{k}" for k in (8, 9, 10, 11)}
            self.assertLessEqual(set(bins), allowed)
            dust = bins["garden_uk_01_4"] / sum(bins.values())
            self.assertAlmostEqual(dust, F.FRONT_BINS["dustbin"], delta=0.12)
            self.assertFalse(any(t.startswith("doorsteps_uk_02_") and 32 <= int(t[-3:]) < 36 for *_r, t in lights))


class Piers(unittest.TestCase):
    def test_ornament_share_and_kinds(self):
        tiles = Counter(F.pier_tile(x, y, False) for x in range(60) for y in range(60))
        plain = tiles[F.RAILING_PIER] / 3600
        self.assertAlmostEqual(1 - plain, F.ORNAMENT_SHARE, delta=0.03)
        self.assertEqual(set(tiles) - {F.RAILING_PIER}, {"doorsteps_uk_02_040", "doorsteps_uk_02_041"})
        west = {F.pier_tile(x, y, True) for x in range(60) for y in range(60)} - {F.RAILING_PIER}
        self.assertEqual(west, {"doorsteps_uk_02_040", "doorsteps_uk_02_042"})

    def test_fences_lays_them(self):
        src = open(os.path.join(PKG, "knoxbuild", "fences_uk.py"), encoding="utf-8").read()
        self.assertIn("overlay[sq] = pier_tile(x, y, tile == gate_w)", src)


class Wiring(unittest.TestCase):
    def test_doorsteps_channel(self):
        for t in ("doorsteps_uk_02_005", "floors_rugs_01_56", "garden_uk_01_8", "garden_uk_01_11",
                  "garden_uk_01_4"):
            self.assertTrue(t.startswith(BT.ED34_DOORSTEP_SHEETS), t)
        self.assertFalse("floors_rugs_01_5".startswith(BT.ED34_DOORSTEP_SHEETS))

    def test_build_calls_it(self):
        src = open(os.path.join(PKG, "knoxbuild", "build.py"), encoding="utf-8").read()
        i = src.index("doorsteps_uk.place(")
        self.assertIn("fronts_uk.place(out_dir, map_name, bdir, occupied, rows, porch_lights)", src[i:i + 600])


if __name__ == "__main__":
    unittest.main()
