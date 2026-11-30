"""KnoxMap UK stairs3real package (2026-11-19): the deck-access and gallery blocks' outside stairs kept off
the buildings round them, inside their own plot, clear of fences, their foot reached from the street;
two-storey walkways on again (the palette's deck_levels 2). Run from Knoxmap:

    python -m unittest tests.test_stairs3real_uk

(Uses tests.test_stairs3_uk's helpers; KNOX_ASSET_CREATOR as there.)
"""
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path[:0] = [PKG, os.path.join(PKG, "tools")]
import numpy as np  # noqa: E402

from tests import test_stairs3_uk as S3  # noqa: E402
from knoxbuild import build as B  # noqa: E402
from knoxbuild import buildtiles as BT  # noqa: E402
from knoxbuild import catalog as C  # noqa: E402
from knoxbuild import regional_uk as R  # noqa: E402
from knoxbuild import tbx as T  # noqa: E402
from knoxbuild.layout import build_building  # noqa: E402
import check_stairs3 as CK  # noqa: E402

W, H = 16, 8          # the test block (S3.render's)


def render(f, levels=2, taken=(), blocked=(), w=W, h=H, keys=True):
    kit = R.flatart_kit(f, R.flats2_kit(f, R.flats_kit(f)))
    style = dict(next(s for s in C.HOUSE_STYLES if s["name"] == "brick"), flats_parts=kit, paved_near=[])
    if keys:
        style.update(stairs3_taken=[list(s) for s in taken], stairs3_blocked=[list(s) for s in blocked])
    return T.render_tbx(build_building(w, h, levels=levels, seed=1, kind="apartment"), "t", style=style)


def room(owner, j, plot=None):
    """build._stairs3_room for footprint j of an owner grid, as sets of block squares."""
    ys, xs = np.nonzero(owner == j)
    x0, y0 = int(xs.min()), int(ys.min())
    taken, blocked = B._stairs3_room(owner, plot, j, x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1)
    return {tuple(s) for s in taken}, {tuple(s) for s in blocked}


class Room(unittest.TestCase):
    def test_taken_touching_and_nearer(self):
        owner = np.full((60, 80), -1, dtype=np.int32)
        owner[20:28, 20:36] = 0                       # the block, 16 x 8
        owner[20:28, 36:44] = 1                       # an attached neighbour east
        owner[34:40, 20:30] = 2                       # a house six squares south
        taken, blocked = room(owner, 0)
        self.assertIn((16, 0), taken)                 # the neighbour's first square
        self.assertTrue(taken <= blocked)
        self.assertIn((16, 8), blocked)               # touches it (diagonally)
        self.assertIn((15, 8), blocked)               # touches it too
        self.assertNotIn((14, 8), blocked)            # free in front of the block
        self.assertIn((5, 14), taken)                 # the house south
        self.assertIn((5, 11), blocked)               # nearer the house than the block (3 vs 4)
        self.assertNotIn((5, 10), blocked)            # nearer the block (3 vs 4)
        self.assertIn((5, 13), blocked)               # touches the house

    def test_two_blocks_share_nothing(self):
        owner = np.full((60, 80), -1, dtype=np.int32)
        owner[10:18, 10:26] = 0
        owner[25:33, 10:26] = 1                       # seven squares between them
        _t0, b0 = room(owner, 0)
        _t1, b1 = room(owner, 1)
        free0 = {(x + 10, y + 10) for x in range(-8, 24) for y in range(-8, 16)} - {(x + 10, y + 10) for x, y in b0}
        free1 = {(x + 10, y + 25) for x in range(-8, 24) for y in range(-8, 16)} - {(x + 10, y + 25) for x, y in b1}
        self.assertFalse((free0 & free1) - {(x, y) for y in range(10, 33) for x in range(10, 26)
                                            if owner[y, x] >= 0})

    def test_plot(self):
        owner = np.full((40, 60), -1, dtype=np.int32)
        owner[10:18, 10:26] = 0
        plot = np.zeros((40, 60), dtype=np.int32)
        plot[8:22, 8:28] = 7                          # its plot, four rows in front
        _t, blocked = room(owner, 0, plot)
        self.assertNotIn((3, 9), blocked)             # (13, 19) in the plot
        self.assertIn((3, 12), blocked)               # (13, 22) outside it
        _t, unplotted = room(owner, 0, np.zeros((40, 60), dtype=np.int32))
        self.assertNotIn((3, 12), unplotted)          # no plot data: no plot rule


class Placement(unittest.TestCase):
    def test_without_keys_unchanged(self):
        """No squares from Build (the showcase, a test): the block exactly as stairs3 made it."""
        for design in R.STAIRS3_DESIGNS:
            self.assertEqual(render(S3.flats(design), keys=False), render(S3.flats(design)), design)

    def test_first_places_kept(self):
        first = {"front_flight": [15, 4], "central_iron": [9, 8, 10], "out_flight": [14, 0, 7],
                 "tower_open": [16], "tower_brick": [16]}         # stairs3's own first places on 0..15
        for design in R.STAIRS3_DESIGNS:
            self.assertEqual(T._stairs3_placements(design, 0, 15, 1)[:len(first[design])], first[design], design)

    def test_keeps_off_a_neighbour(self):
        """A stair the block would have put on a neighbour's squares goes elsewhere or not at all: none of
        its squares on a blocked one, and none of the walkway's on a taken one."""
        for design in R.STAIRS3_DESIGNS:
            f = dict(S3.flats(design), stairs_ok=list(R.STAIRS3_DESIGNS))
            free = T.stairs3_squares(render(f))
            if not free or not free["squares"]:
                continue
            blocked = set(free["squares"])
            text = render(f, taken=blocked, blocked=blocked)
            got = T.stairs3_squares(text)
            if got:
                self.assertFalse(got["squares"] & blocked, design)
                self.assertFalse(got["walkway"] & blocked, design)
                self.assertNotEqual(got["squares"], free["squares"], design)

    def test_blocked_everywhere_no_walkway(self):
        """Nowhere to put a stair: no walkway at all, never an unreachable one."""
        f = dict(S3.flats("tower_brick"), stairs_ok=list(R.STAIRS3_DESIGNS))
        f["stairs_ok"] = [d for d in R.STAIRS3_DESIGNS]
        every = {(x, y) for x in range(-2, W + 10) for y in range(-2, H + 10)}
        text = render(f, blocked=every)
        got = T.stairs3_squares(text)
        self.assertTrue(got is None or got["design"] is None, got and got["design"])   # inner at most

    def test_walkway_off_taken(self):
        """A neighbour on the square past the walkway (its rail's): that square is no walkway."""
        f = S3.flats("front_flight")
        free = T.stairs3_squares(render(f))
        row = {y for _x, y in free["walkway"]}
        y = max(row)
        taken = {(x, y + 1) for x in range(0, 4)}
        got = T.stairs3_squares(render(f, taken=taken))
        if got:
            self.assertFalse({(x, y) for x in range(0, 4)} & got["walkway"])


class Readback(unittest.TestCase):
    def test_squares_and_feet(self):
        """stairs3_squares: every ground flight square is a stair square; the foot is the square before
        the bottom flight (next to it, a storey down the way it climbs; a tower's the square outside its
        foot) and holds no flight."""
        props = S3.stair_props()
        for design in R.STAIRS3_DESIGNS:
            for levels in (2, 3):
                text = render(S3.flats(design), levels=levels)
                got = T.stairs3_squares(text)
                self.assertEqual(got["design"], design)
                b, sq = S3.world(text)
                fl = S3.flight_squares(sq, design, props)
                ground = {(x, y): k for (x, y, z), k in fl.items() if z == 0}
                self.assertTrue(set(ground) <= got["squares"], design)
                bottom = [(p, k) for p, k in ground.items() if k[-2] == "B"]
                self.assertEqual(len(bottom), 1, design)
                (bx, by), k = bottom[0]
                n = 2 if design.startswith("tower") else 1          # a tower's: outside its doorway, a square on
                foot = (bx + n, by) if k[-1] == "W" else (bx, by + n)
                self.assertEqual(got["feet"], [foot], (design, levels))
                self.assertNotIn(foot, ground)

    def test_none_without_stairs3(self):
        self.assertIsNone(T.stairs3_squares(render(S3.flats(on=False))))

    def test_tbx_size(self):
        text = render(S3.flats("out_flight"))
        b = BT.parse_tbx(text)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.tbx")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
            self.assertEqual(B._tbx_size(p, W, H), (b.width, b.height))
            self.assertGreater(b.width * b.height, W * H)          # padded
            self.assertEqual(B._tbx_size(os.path.join(d, "none.tbx"), W, H), (W, H))


class Check(unittest.TestCase):
    """tools/check_stairs3.py on synthetic data."""

    def test_clashes(self):
        owner = np.full((30, 30), -1, dtype=np.int32)
        owner[5:10, 5:15] = 0
        owner[12:15, 5:9] = 1
        good = {"own": 0, "squares": {(10, 10), (10, 11)}, "walkway": {(6, 10)}}
        self.assertEqual(CK.clashes({"a": good}, owner, set()), {})
        bad = dict(good, squares={(6, 12), (10, 11)})
        got = CK.clashes({"a": bad}, owner, {(10, 11)})
        self.assertEqual(got["a"]["in_other"], [(6, 12)])
        self.assertEqual(got["a"]["under_fence"], [(10, 11)])
        two = CK.clashes({"a": good, "b": {"own": 1, "squares": {(10, 11)}, "walkway": set()}}, owner, set())
        self.assertEqual(two["a"]["on_stair"], [(10, 11)])
        self.assertEqual(CK.clashes({"a": bad}, owner, {(10, 11)}, gates={(10, 11)})["a"]["under_fence"], [])

    def test_reaches(self):
        owner = np.full((20, 20), -1, dtype=np.int32)
        way = np.zeros((20, 20), bool)
        way[:, 15] = True                             # a street down x 15
        self.assertTrue(CK.reaches((5, 5), owner, set(), {}, way))
        fence = {(10, y): "W" for y in range(20)}     # a fence down x 10 (west edges)
        self.assertFalse(CK.reaches((5, 5), owner, set(), fence, way))
        self.assertTrue(CK.reaches((5, 5), owner, set(), fence | {(10, 7): ""}, way))   # a gate in it
        self.assertTrue(CK.reaches((5, 5), owner, set(), {(10, y): "N" for y in range(20)}, way))  # N edges: no line
        boxed = {(4, 5), (6, 5), (5, 4), (5, 6)}       # the foot walled in by its own stair's squares
        self.assertFalse(CK.reaches((5, 5), owner, boxed, {}, way))

    def test_fence_edges(self):
        from knoxbuild import fences_uk as F
        s = F.STYLES["tall_wooden"]
        self.assertEqual(CK.fence_edges([F._tile(s["west1"])]), "W")
        self.assertEqual(CK.fence_edges([F._tile(s["north2"])]), "N")
        self.assertEqual(CK.fence_edges([F._tile(s["nw"])]), "NW")
        self.assertEqual(CK.fence_edges([F.GATES["tall_wooden"][0]]), "")
        self.assertEqual(CK.fence_edges(["something_else_3"]), "NW")      # unknown: both (strict)

    def test_on_a_rendered_block(self):
        """A block rendered with a neighbour on its first stair's squares: no clash with that neighbour."""
        f = dict(S3.flats("tower_brick"), stairs_ok=list(R.STAIRS3_DESIGNS))
        free = T.stairs3_squares(render(f))
        owner = np.full((40, 40), -1, dtype=np.int32)
        owner[5:5 + H, 5:5 + W] = 0
        for x, y in free["squares"]:
            if not (0 <= x < W and 0 <= y < H):
                owner[5 + y, 5 + x] = 1               # a neighbour where the tower stood
        ys, xs = np.nonzero(owner == 1)
        taken, blocked = room(owner, 0)
        got = T.stairs3_squares(render(f, taken=taken, blocked=blocked))
        if got:
            stairs = {"b": {"own": 0, "squares": {(5 + x, 5 + y) for x, y in got["squares"]},
                            "walkway": {(5 + x, 5 + y) for x, y in got["walkway"]}}}
            self.assertEqual(CK.clashes(stairs, owner, set()), {})


class Wiring(unittest.TestCase):
    """Build hands the squares over and takes the stair's squares (read in its source, as the map run
    needs a whole map)."""

    def test_build_source(self):
        with open(B.__file__, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("stairs3_taken=taken, stairs3_blocked=blocked", src)
        self.assertIn('"homes": home_doors(out_dir, rows) + stairs3_feet', src)
        self.assertIn("occupied[sy0 + sy, sx0 + sx] = True", src)
        self.assertIn("_tbx_size(os.path.join(bdir, fname), w, h)", src)


class Palette(unittest.TestCase):
    def test_two_storey_walkways_on(self):
        pal = json.load(open(S3.PALETTE, encoding="utf-8"))
        s = {x["name"]: x for x in pal["palette"]["add"]}
        for name in S3.STYLES:
            self.assertEqual(s[name]["flats"].get("deck_levels"), 2, name)


if __name__ == "__main__":
    unittest.main()
