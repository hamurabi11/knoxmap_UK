"""A lighter balcony door for the 1960s-70s council blocks (recessart package, 2026-11-19).

    python balcony_doors.py [--out DIR] [--build]   (KnoxMap's Python)

The user: the glazed balcony door in the recessed balconies (flats2_parts' balcony_pw, a dark green
timber door) read near-black and heavy at game scale; draw a lighter one, as the council towers'
and slabs' own: a white-painted steel / aluminium frame, pale glass with a soft sky reflection,
still clearly a glazed door, as the blocks' white-framed windows. Look-only, open-licence photos in
asset_creator/reference/housing_periods/recessed_balconies (Horatia House: white frames, glass
reflecting the sky) and council_slabs (Wilmcote, Pickwick, Alton West).

One sheet, doors_balcony_uk_02 (8 x 1, 4 slots), as doors_balcony_uk_01 (flats2_parts.py): doors as
vanilla's lie, each slot taking fixtures_doors_01_0-3's properties and depth picture (a real door:
opens, passable), closed W, closed N, open W, open N at 4 k for DOORS[k]:

   balcony_60s   a 1960s-70s council balcony door: a white frame (stiles 0.06 m), a full-height pane
                 with a transom bar at the lever's height, a pale grey-blue glass reflecting the sky
                 (lighter at the head, a soft diagonal sheen), a light infill panel at its foot

Drawn with flats2_parts' door leaf (its size, swing and edge). Look: vanilla resolution, about 2/3 of
the way from vanilla's detail to the photos.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flats2_parts as F2  # noqa: E402

RP, F, PX, ORDER = F2.RP, F2.F, F2.PX, F2.ORDER
DOOR_SHEET = "doors_balcony_uk_02"
DOORS = ("balcony_60s",)
DOOR_STATES = F2.DOOR_STATES
FRAME = (222, 219, 204)              # painted frame, the windows' cream white (review 1: was paper white)
GLASS_HEAD = (150, 160, 160)         # pale glass at the head, the sky reflected (review 1: toned towards
GLASS_FOOT = (102, 112, 112)         # the windows' grey-green glass; lower, the room behind shows)
SHEEN = (214, 222, 222)
PANEL = (194, 193, 184)              # the foot's light infill panel
LEVER = (84, 84, 86)


def door_face(kind="balcony_60s") -> np.ndarray:
    """The leaf's face, rows from its top (64 px a metre): DOOR_W x DOOR_H."""
    h, w = round(F2.DOOR_H * PX), round(F2.DOOR_W * PX)
    t = np.zeros((h, w, 4))
    t[..., 3] = 255
    fr = np.array(FRAME, float)

    def fill(y0, y1, x0, x1, rgb):
        t[max(0, y0):min(h, y1), max(0, x0):min(w, x1), :3] = rgb
    fill(0, h, 0, w, fr)
    s = 4                                                     # the stiles and head
    foot = h - round(0.42 * PX)                               # the infill panel's top
    mid = h - round(1.05 * PX)                                # the transom at the lever's height
    yy, xx = np.mgrid[0:h, 0:w]
    v = np.clip(yy / max(1, foot), 0, 1)[..., None]
    glass = np.array(GLASS_HEAD) * (1 - v) + np.array(GLASS_FOOT) * v
    band = np.exp(-(((xx + 0.8 * yy) % 70 - 24) / 7.0) ** 2)[..., None]     # a soft diagonal sheen
    glass = glass * (1 - 0.45 * band) + np.array(SHEEN) * 0.45 * band
    for y0, y1 in ((s + 1, mid - 1), (mid + 3, foot - 1)):
        t[y0:y1, s + 1:w - s - 1, :3] = glass[y0:y1, s + 1:w - s - 1]
        t[y0:y0 + 1, s + 1:w - s - 1, :3] *= 0.72                         # the bead's shadow at its head
        t[y0:y1, s + 1:s + 2, :3] *= 0.82                                  # and down its hinge side
    fill(mid - 1, mid + 3, s, w - s, fr)                                    # the transom bar
    fill(mid + 2, mid + 3, s + 1, w - s - 1, fr * 0.86)
    fill(foot - 1, h - s, s + 1, w - s - 1, PANEL)                          # the infill panel
    fill(foot - 1, foot, s + 1, w - s - 1, fr * 0.78)
    fill(foot + 2, h - s - 2, s + 3, s + 4, np.array(PANEL) * 0.9)          # a pressed line round it
    fill(foot + 2, h - s - 2, w - s - 4, w - s - 3, np.array(PANEL) * 1.03)
    fill(mid - 7, mid + 1, w - s - 5, w - s - 1, LEVER)                     # the lever on the lock stile
    fill(mid - 7, mid - 5, w - s - 9, w - s - 1, LEVER)
    fill(h - 3, h, 0, w, fr * 0.84)                                         # the weathered foot rail
    t[:, :1, :3] *= 0.80
    t[:, -1:, :3] *= 0.80
    return t


def door_piece(kind, state):
    """flats2_parts.door_piece with this face."""
    face = door_face(kind)
    edge = tuple(np.array(face[face.shape[0] // 2, 1, :3]))
    sc = RP.Scene(state.endswith("N"))
    T, A0, W_, H = F2.DOOR_T, F2.DOOR_A0, F2.DOOR_W, F2.DOOR_H
    if state.startswith("closed"):
        o0 = 0.0015
        sc.quad((o0 + T, A0, H), (0, W_, 0), (0, 0, -H), face)
        sc.quad((o0, A0 + W_, H), (T, 0, 0), (0, 0, -H), F2._flat(edge))
        sc.quad((o0, A0, H), (T, 0, 0), (0, W_, 0), F2._flat(edge))
    else:                                       # swung 90 degrees into the square about its hinge
        o0 = 0.024
        sc.quad((o0, A0 + T, H), (W_, 0, 0), (0, 0, -H), face[:, ::-1])
        sc.quad((o0 + W_, A0, H), (0, T, 0), (0, 0, -H), F2._flat(edge))
        sc.quad((o0, A0, H), (W_, 0, 0), (0, T, 0), F2._flat(edge))
    return sc.render(0, True, True)


def door_tiles() -> list:
    return [door_piece(k, s) for k in DOORS for s in DOOR_STATES]


def door_slots() -> list:
    return [f"fixtures_doors_01_{i}" for i in range(4)] * len(DOORS)


def write(out_dir: str | None) -> list:
    from sheet_paths import sheet_file

    def path(fname):
        if out_dir is None:
            return sheet_file(fname)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, fname)
    tiles = door_tiles()
    F.write_sheet(path(DOOR_SHEET + ".png"), [p[0] for p in tiles])
    with open(path(DOOR_SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump(door_slots(), f)                  # (the doors take vanilla's door depth pictures)
    print("wrote", DOOR_SHEET, len(tiles), "slots")
    if out_dir is None:
        write_order()
    return tiles


def write_order() -> None:
    """The sheet appended to the pack order (its line endings kept), so no id before it moves."""
    raw = open(ORDER, "rb").read().decode("utf-8")
    crlf = "\r\n" in raw
    have = json.loads(raw)
    if DOOR_SHEET not in have:
        text = json.dumps(have + [DOOR_SHEET], indent=1)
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
