"""A council tower's roof parapet that stops a fall (tower package, 2026-11-17).

    python tower_parts.py [--out DIR] [--build]   (KnoxMap's Python; after trim_kit.py has drawn
                                                   wall_trim_uk_01)

The tower's roof is walkable (its flat tops are a floor: palette `flat_tops`), and a door from the
lift motor room opens onto it. Its edge is the white parapet of the listed maker's trim kit
(wall_trim_uk_01, `parapet_white`: a West piece at 14, a North one at 15), which is decoration with
no properties, and is laid only along the faces the camera sees. This sheet is the same two pictures,
pixel for pixel (no new art), with the wall edge's collision: collideW on the West piece, collideN on
the North one, so nobody walks off the roof. Build lays them round the whole main roof
(knoxbuild/tbx.py `_tower_parapet`). One sheet, fixtures_tower_uk_01 (8 x 1):

   0  parapet, West wall (collideW)
   1  parapet, North wall (collideN)
"""
from __future__ import annotations

import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "Tile_creator", "src")))
from sheet_paths import sheet_file  # noqa: E402

SHEET = "fixtures_tower_uk_01"
SOURCE = "wall_trim_uk_01"
PIECES = ((14, "collideW"), (15, "collideN"))      # trim_kit's parapet_white, West and North
COLS, TW, TH = 8, 128, 256
ORDER = os.path.join(HERE, "sheets.order.json")


def _tile(im, i):
    c, r = i % COLS, i // COLS
    return im.crop((c * TW, r * TH, (c + 1) * TW, (r + 1) * TH))


def write(out_dir: str | None) -> None:
    def path(fname):
        if out_dir is None:
            return sheet_file(fname)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, fname)
    for pre in ("", "DEPTH_"):
        src = Image.open(sheet_file(f"{pre}{SOURCE}.png")).convert("RGBA")
        out = Image.new("RGBA", (COLS * TW, TH), (0, 0, 0, 0))
        for k, (i, _prop) in enumerate(PIECES):
            out.paste(_tile(src, i), (k * TW, 0))
        out.save(path(f"{pre}{SHEET}.png"))
    slots = [{"props": [[prop, ""]]} for _i, prop in PIECES] + [None] * (COLS - len(PIECES))
    with open(path(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    print("wrote", SHEET)
    if out_dir is None:
        raw = open(ORDER, "rb").read().decode("utf-8")
        crlf = "\r\n" in raw
        have = json.loads(raw)
        if SHEET not in have:
            text = json.dumps(have + [SHEET], indent=1)
            open(ORDER, "wb").write((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def main() -> int:
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out is None and "--build" not in sys.argv:
        print("give --out DIR (a staging folder) or --build (Tile_creator's sheets and the pack order)")
        return 2
    write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
