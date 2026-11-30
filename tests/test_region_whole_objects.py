"""KnoxMap UK: tools/compile_region.py keeps a multi-tile object whole where the line between two
maps cuts it, and drops a part left with no other piece (Mapping LOG 2026-11-15 #1)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import compile_region as cr  # noqa: E402

KEYS = {"table_56": "table|Table||S", "table_57": "table|Table||S",
        "bin_14": "bin|Dumpster||S", "bin_15": "bin|Dumpster||S"}


class WholeObjects(unittest.TestCase):
    def test_cut_table_goes_with_the_square_the_line_gave_its_first_piece(self):
        # map 0 placed the table at x 10-11, map 1 at x 11-12; the line gives x <= 10 to map 0
        stacks = {0: {(10, 5, 0): ["grass", "table_56"], (11, 5, 0): ["grass", "table_57"]},
                  1: {(11, 5, 0): ["grass", "table_56"], (12, 5, 0): ["grass", "table_57"]}}
        moved = cr.whole_objects(stacks, lambda x, y: 0 if x <= 10 else 1, KEYS)
        self.assertEqual(moved, {(11, 5): 0})

    def test_nothing_moves_when_the_line_cuts_no_object(self):
        stacks = {0: {(5, 5, 0): ["table_56"], (6, 5, 0): ["table_57"]},
                  1: {(20, 5, 0): ["table_56"], (21, 5, 0): ["table_57"]}}
        self.assertEqual(cr.whole_objects(stacks, lambda x, y: 0 if x <= 10 else 1, KEYS), {})

    def test_a_square_moved_once_is_not_taken_back(self):
        # map 0's table pulls x 11 to map 0; map 1's object that would pull x 10 back starts on
        # x 11, which is no longer map 1's
        stacks = {0: {(10, 5, 0): ["table_56"], (11, 5, 0): ["table_57"]},
                  1: {(11, 5, 0): ["bin_14"], (10, 5, 0): ["bin_15"]}}
        moved = cr.whole_objects(stacks, lambda x, y: 0 if x <= 10 else 1, KEYS)
        self.assertEqual(moved, {(11, 5): 0})


class LoneParts(unittest.TestCase):
    def test_a_half_bin_is_lone_a_whole_one_is_not(self):
        st = {(50, 50, 0): ["floor", "bin_14"],
              (60, 60, 0): ["floor", "bin_14"], (61, 60, 0): ["floor", "bin_15"]}
        self.assertEqual(cr.lone_parts(st, KEYS), [((50, 50, 0), "bin_14")])

    def test_parts_by_the_cell_edge_are_left(self):
        st = {(0, 50, 0): ["bin_14"], (cr.SIDE - 1, 50, 0): ["bin_15"]}
        self.assertEqual(cr.lone_parts(st, KEYS), [])

    def test_ordinary_tiles_are_never_lone(self):
        self.assertEqual(cr.lone_parts({(50, 50, 0): ["grass", "fence"]}, KEYS), [])


if __name__ == "__main__":
    unittest.main()
