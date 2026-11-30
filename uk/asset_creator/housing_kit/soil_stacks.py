"""Soil stacks for KnoxMap UK houses (Mapping BACKLOG "Drains"; drains package, 2026-11-17).

    python soil_stacks.py   (KnoxMap's Python)

A soil stack is the house's vertical waste pipe: 100-110 mm across (fatter than a 68 mm
downpipe), run up a back or side wall from the drain in the ground past the bathroom, where the
WC's branch joins it, and on up past the eaves to vent over the roof. Old ones are black-painted
cast iron, a socket and a pair of ears (lugs nailed to the wall) at every joint, an open top or
a wire balloon; from the 1960s grey PVC (the 1970s' typical colour), then black, with slim
sockets, clip brackets, a rodding cap near the foot and a vent terminal on top.

Like the downpipes (gutters.py, drain_kit.py) it is a wall attachment, one storey a piece, on
the square beyond the wall (its North or West wall), drawn with its depth picture; the vent is
a piece of its own on the floor above the stack's top storey (the roof's floor), rising in
front of the eave. Build lays it (knoxbuild/tbx.py `_lay_soil_stack`) on the drains' layer.

Sheet drains_uk_03: three kinds of ten slots (kind k: slots 10 k + 5 s + p)
    k 0 cast iron, black      (to the 1950s)
      1 grey PVC              (1960s-70s)
      2 black PVC             (1980s on)
    s 0 on a West wall (the stack along y), 1 on a North wall (along x)
    p 0 foot: from the ground, the storey's length
      1 middle storey
      2 top storey: the WC's branch from the wall at its foot, up to the eave
      3 one storey (a bungalow): foot, branch and the length to the eave
      4 the vent over the eave (the floor above)
Geometry as gutters.py (wall coordinates, metres, 64 px a metre, the eave at z = 3 m).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gutters as G  # noqa: E402

SHEET = "drains_uk_03"
KINDS = ("cast_iron", "grey", "black")
PARTS = ("foot", "mid", "top", "single", "vent")
FACE = G.FACE
ALONG = 0.5                      # the middle of its square (Build keeps it off window and door squares)
D = 0.11                         # 110 mm (cast iron 100 mm and its paint: the same 7 px)
STOREY = 3.0
VENT = 0.86                      # the vent's height over the eave
BRANCH_Z = 0.30                  # the WC's branch, over the bathroom's floor
BRANCH_LEN = 0.12                # its stub beside the stack, into the wall (review: a longer run read as a bracket)

# pipe: the face, lit: its sheen, shade: its far side, sock: sockets and brackets
STACKS = {
    "cast_iron": dict(pipe=(30, 30, 32), lit=(122, 124, 130), shade=(16, 16, 18), sock=(26, 26, 28),
                      off=FACE + 0.035, sock_w=0.022, sock_h=0.09, ears=True),
    "grey": dict(pipe=(120, 120, 116), lit=(152, 152, 148), shade=(84, 84, 82), sock=(108, 108, 104),
                 off=FACE + 0.030, sock_w=0.007, sock_h=0.07, ears=False),
    "black": dict(pipe=(44, 44, 46), lit=(132, 132, 136), shade=(26, 26, 28), sock=(34, 34, 36),
                  off=FACE + 0.030, sock_w=0.007, sock_h=0.07, ears=False),
}
# a PVC vent terminal's cap (review: round, a little wider than the pipe)
CAPS = {"grey": dict(pipe=(124, 126, 128), lit=(140, 142, 144), shade=(110, 112, 114)),
        "black": dict(pipe=(45, 47, 50), lit=(75, 78, 82), shade=(30, 31, 33))}


def stack_piece(kind: str, side: str, part: str) -> G.Sprite:
    c = STACKS[kind]
    sp = G.Sprite()
    off = c["off"]
    a0, a1 = ALONG - D / 2, ALONG + D / 2

    def box(o0, o1, b0, b1, z0, z1, rgb):
        """(out from the wall, along it, up) -> the sprite's world box."""
        if side == "N":
            sp.box(b0, b1, o0, o1, z0, z1, rgb)
        else:
            sp.box(o0, o1, b0, b1, z0, z1, rgb)

    def tone(t, c=c):
        """The colour across a round pipe, t 0 its screen-left edge to 1 its right: a sheen a
        third across, falling off to the shade on the far side."""
        k = 1.3 * math.exp(-((t - 0.3) / 0.22) ** 2) - 0.9 * max(0.0, t - 0.5) / 0.5
        lo, mid, hi = (np.array(c[n], float) for n in ("shade", "pipe", "lit"))
        rgb = mid + (hi - mid) * min(k, 1.0) if k >= 0 else mid + (mid - lo) * max(k, -1.0)
        return tuple(int(v) for v in np.clip(rgb, 0, 255))

    def pipe(z0, z1, b0=a0, b1=a1, o0=off, o1=off + D, n=7, pal=c):
        """A length of upright pipe, round: n slices across it, each as far out as the circle
        and toned for where it faces (the screen's left is the low end along a North wall,
        the high end along a West one)."""
        r, oc, bc = (b1 - b0) / 2, (o0 + o1) / 2, (b0 + b1) / 2
        for i in range(n):
            s0, s1 = b0 + (b1 - b0) * i / n, b0 + (b1 - b0) * (i + 1) / n
            h = math.sqrt(max(0.0, r * r - ((s0 + s1) / 2 - bc) ** 2)) * (o1 - o0) / (2 * r)
            t = (i + 0.5) / n
            box(oc - h, oc + h, s0, s1, z0, z1, tone(t if side == "N" else 1 - t, pal))

    def rail(z0, z1, b0, b1, o0, o1, n=5):
        """A length of level pipe along the wall: n slices up it, lit on top."""
        r, oc = (z1 - z0) / 2, (o0 + o1) / 2
        for i in range(n):
            s0, s1 = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
            h = math.sqrt(max(0.0, r * r - ((s0 + s1) / 2 - (z0 + z1) / 2) ** 2)) * (o1 - o0) / (2 * r)
            box(oc - h, oc + h, b0, b1, s0, s1, tone(1 - (i + 0.5) / n))

    def wall_shadow(b0, b1, z0, z1, alpha=110):
        """A dark patch on the wall's face (only where nothing is drawn yet)."""
        if side == "N":
            sp.face((b0, FACE + 0.001, z1), (b1 - b0, 0, 0), (0, 0, -(z1 - z0)), (0, 0, 0), 1.0, alpha=alpha)
        else:
            sp.face((FACE + 0.001, b0, z1), (0, b1 - b0, 0), (0, 0, -(z1 - z0)), (0, 0, 0), 1.0, alpha=alpha)

    def socket(z, h=None):
        h = h or c["sock_h"]
        s = c["sock_w"]
        pipe(z, z + h, a0 - s, a1 + s, off - s, off + D + s)
        if c["ears"]:                          # cast iron: the socket's lit top edge
            pipe(z + h - 0.015, z + h, a0 - s, a1 + s, off - s, off + D + s, pal=dict(c, pipe=c["lit"]))
        if c["ears"]:                          # cast iron: a lug each side, nailed to the wall
            for b0, b1 in ((a0 - s - 0.02, a0 - s + 0.01), (a1 + s - 0.01, a1 + s + 0.02)):
                box(FACE, off + 0.03, b0, b1, z + h - 0.045, z + h - 0.01, c["sock"])
        else:                                  # plastic: a clip bracket behind the socket
            box(FACE, off, ALONG - 0.012, ALONG + 0.012, z + 0.01, z + h - 0.01, c["shade"])

    foot = part in ("foot", "single")
    branch = part in ("top", "single")
    if part == "vent":
        pipe(0.0, VENT)
        socket(0.10)
        if kind == "cast_iron":
            # an open top under a wire balloon: a collar, the cage's dark dome and two lit wires
            box(off - 0.010, off + D + 0.010, a0 - 0.010, a1 + 0.010, VENT - 0.03, VENT, c["sock"])
            box(off + 0.01, off + D - 0.01, a0 + 0.01, a1 - 0.01, VENT, VENT + 0.06, (18, 18, 20))
            box(off + D - 0.018, off + D - 0.01, a0 + 0.03, a0 + 0.045, VENT, VENT + 0.06, c["lit"])
            box(off + 0.03, off + D - 0.03, a0 + 0.03, a1 - 0.03, VENT + 0.06, VENT + 0.08, c["lit"])
        else:
            # a vent terminal: a round cap a little wider than the pipe, a dark slot band, a low dome
            cap, w = CAPS[kind], 0.02
            pipe(VENT, VENT + 0.10, a0 - w, a1 + w, off - w, off + D + w, pal=cap)
            dark = dict(pipe=cap["shade"], lit=cap["shade"], shade=cap["shade"])
            pipe(VENT + 0.03, VENT + 0.05, a0 - w - 0.002, a1 + w + 0.002, off - w - 0.002, off + D + w + 0.002, pal=dark)
            pipe(VENT + 0.10, VENT + 0.125, a0 - w + 0.015, a1 + w - 0.015, off - w + 0.015, off + D + w - 0.015,
                 pal=dict(cap, pipe=cap["lit"]))
        return sp
    z0 = 0.0
    pipe(z0, STOREY)
    socket(1.55)                               # a joint each storey (a length is 1.8 m)
    if foot:                                   # into the drain: a collar at the ground
        pipe(0.0, 0.08, a0 - 0.012, a1 + 0.012, off - 0.012, off + D + 0.012)
        if kind != "cast_iron":                # PVC: a rodding cap near the foot
            box(off + D - 0.002, off + D + 0.010, a0 + 0.02, a1 - 0.02, 0.36, 0.44, c["shade"])
    if branch:                                 # the WC's branch: a stub out of the wall into the stack's side
        bz0, bz1 = BRANCH_Z, BRANCH_Z + 0.10
        b_end = a0 - BRANCH_LEN
        wall_shadow(b_end - 0.03, a0, bz0 - 0.03, bz1 + 0.01, alpha=150)    # where it goes into the wall
        box(FACE, off + 0.07, b_end, b_end + 0.05, bz0, bz1, c["shade"])      # the stub into the wall
        rail(bz0, bz1, b_end + 0.02, a0, off + 0.005, off + 0.085)
        pipe(bz0 - 0.05, bz1 + 0.05, a0 - 0.012, a1 + 0.012, off - 0.012, off + D + 0.012)   # its boss
    return sp


def tiles() -> list[G.Sprite]:
    return [stack_piece(k, s, p) for k in KINDS for s in ("W", "N") for p in PARTS]


def main() -> int:
    G.write(SHEET, tiles())
    print("wrote", SHEET)
    return 0


if __name__ == "__main__":
    sys.exit(main())
