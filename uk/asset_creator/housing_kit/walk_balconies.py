"""Walkable balconies' pieces (walkbal package, 2026-11-17; user: "try it, test in game").

    python walk_balconies.py [--out DIR] [--build]   (KnoxMap's Python; run after balconies.py,
                                                     flats2_parts.py and flatstyles.py --build)

One sheet, fixtures_balconies_walk_uk_01 (8 x 10, 80 slots):

   0-71  copies of the balcony pieces Build can make walkable (KINDS: 8 slots a kind, as on their own
         sheets - 4 a side: mid, start, end, single), cut from the built sheets with their depth
         pictures: the same picture, but no collision on the wall's edge (the originals carry their
         wall edge's collideW / collideN so that, drawn only, nobody steps out). Laid in their place
         by Build where a style's flats are "walkable" (knoxbuild/tbx._walkbal_lay); a later redraw
         of a balcony reaches its copy by running this again.
  72-74  invisible rails: 72 collideN, 73 collideW, 74 both. Not hoppable (vanilla's own balcony
         railings, fixtures_railings_01 2 / 5 / 18 / 21 / 42 / 59, are the same: collide, no
         Hoppable): on a walkable balcony's outer edge (the square beyond it) and its ends. The rail
         you see is the balcony piece's own; these only block.

The balcony's floor is vanilla's invisible floor, invisible_01_0 (solidfloor), under the drawn slab.
"""
from __future__ import annotations

import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "Tile_creator", "src"))
SHEET = "fixtures_balconies_walk_uk_01"
TW, TH, COLS = 128, 256, 8
# (sheet, first slot) of each kind copied, in this sheet's order (knoxbuild/regional_uk.WALK_KINDS: the same)
KINDS = (("fixtures_balconies_uk_01", 0), ("fixtures_balconies_uk_01", 8), ("fixtures_balconies_uk_01", 16),
         ("fixtures_balconies_uk_02", 0), ("fixtures_balconies_uk_02", 8),
         ("fixtures_balconies_uk_03", 0), ("fixtures_balconies_uk_03", 8), ("fixtures_balconies_uk_03", 16),
         ("fixtures_balconies_uk_03", 24))
RAILS = 8 * len(KINDS)
# transparentN / W (2026-11-19): sight passes the rail as it does vanilla's railings (Hoppable sets it there).
# Without it a walkway square is shut off from the ground (its floor, the wall, the rail) and stays never
# seen: it and the wall on it drew black from the street, in game.
# HoppableN / W (user 2026-11-19: "we need them to be jumpable"): a character climbs over the rail as over
# vanilla's balcony railings, and falls if nothing is beyond.
RAIL_PROPS = ([["HoppableN", ""], ["collideN", ""], ["transparentN", ""]], [["HoppableW", ""], ["collideW", ""], ["transparentW", ""]],
              [["HoppableN", ""], ["collideN", ""], ["transparentN", ""], ["HoppableW", ""], ["collideW", ""], ["transparentW", ""]])
SIZE = RAILS + len(RAIL_PROPS)
ORDER = os.path.join(HERE, "sheets.order.json")


def _cut(im, slot):
    x, y = (slot % COLS) * TW, (slot // COLS) * TH
    return im.crop((x, y, x + TW, y + TH))


def build(src_file, out_file):
    """src_file(name) -> path of a built sheet file; out_file(name) -> where to write ours."""
    rows = -(-SIZE // COLS)
    pic = Image.new("RGBA", (COLS * TW, rows * TH), (0, 0, 0, 0))
    depth = Image.new("RGBA", (COLS * TW, rows * TH), (0, 0, 0, 0))
    slots = []
    for k, (sheet, base) in enumerate(KINDS):
        a = Image.open(src_file(sheet + ".png")).convert("RGBA")
        b = Image.open(src_file(f"DEPTH_{sheet}.png")).convert("RGBA")
        for i in range(8):
            to = 8 * k + i
            at = ((to % COLS) * TW, (to // COLS) * TH)
            pic.paste(_cut(a, base + i), at)
            depth.paste(_cut(b, base + i), at)
            slots.append({"props": []})
    for j, props in enumerate(RAIL_PROPS):
        # one pixel of alpha 1 (as vanilla's invisible_01_0): the packer leaves out a wholly
        # transparent tile, and the game then draws its "?" placeholder (seen in game 2026-11-18)
        to = RAILS + j
        pic.putpixel(((to % COLS) * TW + TW // 2, (to // COLS) * TH + TH - 33), (0, 0, 0, 1))
        slots.append({"props": props})
    pic.save(out_file(SHEET + ".png"))
    depth.save(out_file(f"DEPTH_{SHEET}.png"))
    with open(out_file(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    print("wrote", SHEET, len(slots), "slots")
    return slots


def main(argv) -> int:
    from sheet_paths import sheet_file
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    if out:
        os.makedirs(out, exist_ok=True)
    build(sheet_file, (lambda n: os.path.join(out, n)) if out else sheet_file)
    if "--build" in argv and not out:
        have = json.load(open(ORDER, encoding="utf-8"))
        if SHEET not in have:
            have.append(SHEET)
            json.dump(have, open(ORDER, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
