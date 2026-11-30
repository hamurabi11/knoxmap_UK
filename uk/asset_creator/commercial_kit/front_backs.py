"""The pubs' front pieces for a front facing north or west (2026-10-29).

    python front_backs.py [--preview]   (KnoxMap's Python)

pub_decor.py draws its wall pieces for a north or west wall (facing S / E: a front the camera
sees). A front facing north or west has its wall on the south or east edge of the square
outside it; vanilla hangs its pictures there too (walls_decoration_01_38: Facing N,
attachedS; _39: Facing W, attachedE), so these take those tiles' properties. Drawn with
pub_decor's own pieces turned to face N and W (pub_decor.draw / _cut3), the basket with
shop_props (pub_decor's is built for a north wall only):

    hanging_basket  N, W
    grille          N, W
    lightbox_<b>    N_0..2, W_0..2: low x / y first, as a fascia's run (regional_uk.fascia_tiles)

From the game's camera a flat piece on such a wall shows its back, as vanilla's do; a piece
standing out from the wall (the basket) shows whole. Sheet commercial_fronts_uk_01 (DEPTH_,
.slots.json), built/front_backs.json ({"sheet", "parts"}, pub_decor.json's form). This module
does not touch sheets.order.json. Appended only.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import names as NM  # noqa: E402
import pub_decor as PD  # noqa: E402
import shop_props as SP  # noqa: E402

SHEET = "commercial_fronts_uk_01"
LIKE = {"N": "walls_decoration_01_38", "W": "walls_decoration_01_39"}
UP = 0.25                                    # m: the basket raised to pub_decor's (16 px at 2x)
TO_OURS = {"N": "S", "W": "E"}              # pub_decor's facing -> shop_props' wall key


def basket(rng):
    """pub_decor.hanging_basket, in shop_props' frame (its bracket on the frame's north wall)."""
    p = SP.Prop(1)
    z = UP                                   # (review r1: 16 px lower than pub_decor's, on the sheet)
    iron = PD.FP._tex(PD.BLACK, rng, n=8, grain=1)
    p.box(0.48, 0.52, 0.0, 0.5, 2.28 + z, 2.32 + z, iron)
    p.box(0.48, 0.52, 0.0, 0.04, 1.95 + z, 2.32 + z, iron)
    p.box(0.495, 0.505, 0.44, 0.46, 2.06 + z, 2.28 + z, iron)
    flowers = PD._flowers(rng)
    p.cyl(0.5, 0.45, 1.84 + z, 2.08 + z, 0.30, flowers, PD._flowers(rng, top=True))
    p.cyl(0.5, 0.45, 1.68 + z, 1.84 + z, 0.24, PD._flowers(rng, trail=True), flowers)
    return p


def grille():
    """pub_decor's grille with its mesh on every face (review r1: its back, the face a south or
    east wall's shows, was solid grey)."""
    out = []
    for x0, x1, y0, y1, z0, z1, texs in PD.grille():
        texs = dict(texs)
        texs["all"] = texs.get("front", texs.get("all"))
        out.append((x0, x1, y0, y1, z0, z1, texs))
    return out


def build():
    rng = np.random.default_rng(1993)
    tiles, depths, slots, parts = [], [], [], {}

    def add(part, key, td, name):
        t, d = td
        parts.setdefault(part, {})[key] = f"{SHEET}_{len(tiles)}"
        tiles.append(t)
        depths.append(d)
        slots.append({"like": LIKE[key[0]], "props": [["CustomName", name]], "drop": list(SP.MIRROR_DROP)})
    for f in ("N", "W"):
        add("hanging_basket", f, basket(np.random.default_rng(7)).draw(0, TO_OURS[f]), "Hanging Basket")
    for f in ("N", "W"):
        add("grille", f, PD.draw(grille(), f, rng), "Window Grille")
    for b in NM.BREWERIES:
        for f in ("N", "W"):
            for j in range(3):                    # world order, low x / y first
                k = 2 - j if f == "N" else j      # the board's own square (its left as read: k 0)
                add(f"lightbox_{b[0]}", f"{f}_{j}", PD._cut3(PD.lightbox(b), f, k, rng), "Pub Sign")
    SP.F.write_sheet(SP.WK.sheet_file(SHEET + ".png"), tiles)
    SP.F.write_sheet(SP.WK.sheet_file(f"DEPTH_{SHEET}.png"), [SP.W.depth_tile(t, d) for t, d in zip(tiles, depths)])
    with open(SP.WK.sheet_file(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(slots, f)
    built = {"sheet": SHEET, "parts": parts}
    with open(os.path.join(SP.BUILT, "front_backs.json"), "w", encoding="utf-8") as f:
        json.dump(built, f, indent=1)
    return tiles, built


def main(argv) -> int:
    tiles, built = build()
    print("wrote", SHEET, len(tiles))
    if "--preview" in argv:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (len(tiles) * 132 + 8, 270), (96, 100, 96, 255))
        d = ImageDraw.Draw(img)
        for k, t in enumerate(tiles):
            img.alpha_composite(Image.fromarray(t), (8 + 132 * k, 4))
            d.text((10 + 132 * k, 252), str(k), fill=(255, 255, 0, 255))
        print(SP.save(img, f"{SHEET}_sheet"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
