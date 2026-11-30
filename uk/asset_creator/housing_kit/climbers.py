"""Climbers on house walls for KnoxMap UK: wisteria, ivy, Virginia creeper and climbing roses
(wall details, 2026-11-16).

    python climbers.py [--out DIR] [--order]   (KnoxMap's Python)

Sheet wall_climbers_uk_01, eight slots a climber (slot 8 c + 2 p + side; side 0 a west wall
seen from the east, 1 a north one):

    c 0 wisteria   a twisted grey trunk, light pinnate leaves, lilac racemes hanging
      1 ivy        dense, small dark leaves, from the ground up
      2 virginia   Virginia creeper: mid-green, a leaf in thirty turning crimson
      3 rose       a climbing rose: thin stems fanned out, sparse leaves, pink and red flowers
    p 0 foot       the ground storey, from the foot of the wall, carrying on up (a storey above)
      1 solo       the ground storey only, its crown ragged at about 2.2 m
      2 upper      the storey above a foot, from its floor to a ragged top
      3 spread     beside the stem's square, at the climber's top storey: foliage along the
                   top of the wall, hanging down (no stem), so a climber is two squares wide

Laid by Build on plain wall squares the camera sees (knoxbuild/tbx.py `_lay_climbers`): a
stretch of wall by the front door or at a corner, never a window's square (the window, drawn
after, would stand in front of it), never a wall over the street pavement. The foliage stands
2.5 cm off the wall with a soft shadow on it; it stays inside its square.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import housing_kit as HK  # noqa: E402
import window_dress as WD  # noqa: E402

WK, W, F = HK.WK, HK.W, HK.F
SHEET = "wall_climbers_uk_01"
PX, ROWS = 64, 192
FACE = WK.T
PIECES = ("foot", "solo", "upper", "spread")

SPECIES = {
    "wisteria": dict(leaves=[(92, 122, 58), (108, 138, 66), (78, 104, 48)], lit=(146, 170, 92),
                     flowers=[(176, 150, 206), (150, 124, 190), (198, 178, 222)], trunk=(104, 94, 84),
                     density=0.55, stem_rows=70, racemes=True),
    "ivy": dict(leaves=[(38, 58, 30), (50, 74, 36), (62, 90, 44)], lit=(98, 126, 66),
                density=1.0, stem_rows=0),
    "virginia": dict(leaves=[(64, 94, 44), (78, 108, 50), (140, 52, 40), (160, 72, 48)], lit=(120, 146, 78),
                     share=[0.52, 0.45, 0.02, 0.01], density=0.85, stem_rows=14),
    # review (2026-11-16): lighter, thinner, bigger and brighter flowers (it read as ivy)
    "rose": dict(leaves=[(76, 120, 60), (92, 136, 70), (66, 106, 54)], lit=(132, 168, 96),
                 flowers=[(232, 96, 120), (246, 176, 190), (214, 64, 84)], trunk=(92, 96, 60),
                 density=0.28, stem_rows=60, fan=True),
}


def _envelope(piece: str, rng) -> np.ndarray:
    """Where foliage may grow on the face (rows down from the storey's top, 64 columns):
    a 0-1 field (the chance a leaf sits there)."""
    ys, xs = np.mgrid[0:ROWS, 0:PX] + 0.5
    rag = np.interp(xs[0], np.linspace(0, PX, 9), rng.uniform(-1, 1, 9))       # a ragged edge along
    if piece == "spread":
        # (review 2026-11-16: a band at the wall's top floated apart from the stem's square;
        # it now hangs as low as the stem's foliage reaches, and runs on from it)
        bottom = 80 + 18 * rag + 10 * np.sin(xs[0] / 5.0 + rng.uniform(0, 6))   # hanging lobes
        jag = np.interp(xs[0], np.linspace(0, PX, 17), rng.uniform(0, 1, 17))     # review: a ragged top
        env = (ys >= 6 + 30 * jag[None, :]) & (ys < bottom[None, :])
        return env.astype(float) * np.clip((bottom[None, :] - ys) / 14, 0.25, 1)
    if piece == "upper":
        top = 20 + 10 * rag                                                    # up near the eaves
        half = 31 * np.ones_like(ys)
    elif piece == "solo":
        top = 52 + 16 * rag
        half = np.clip(10 + (ROWS - ys) * 0.24, 10, 30)
    else:                                                                       # foot
        top = np.full(PX, -1.0)
        half = np.clip(13 + (ROWS - ys) * 0.24, 13, 32)                      # review: wide enough at the foot to reach the ground
    env = (ys >= top[None, :]) & (np.abs(xs - 32) < half)
    soft = np.clip((half - np.abs(xs - 32)) / 6, 0, 1) * np.clip((ys - top[None, :]) / 10, 0, 1)
    return env * soft


def _leaf(img, y, x, rgb, lit, rng, big=False):
    h, w = (3, 3) if big else (2, 3)
    for dy in range(h):
        for dx in range(w):
            if (dy, dx) in ((0, 0), (0, w - 1)) and rng.random() < 0.6:
                continue                                   # a rounded leaf
            yy, xx = y + dy, x + dx - w // 2
            if 0 <= yy < ROWS and 0 <= xx < PX:
                c = np.array(lit if dy == 0 and rng.random() < 0.5 else rgb, float)
                if dy == h - 1:
                    c = c * 0.78                           # its shadowed lower edge
                img[yy, xx, :3] = c * rng.uniform(0.93, 1.06)
                img[yy, xx, 3] = 255


def _stem(img, pts, rgb, width):
    for (y0, x0), (y1, x1) in zip(pts, pts[1:]):
        n = int(max(abs(y1 - y0), abs(x1 - x0))) + 1
        for t in np.linspace(0, 1, n):
            y, x = y0 + (y1 - y0) * t, x0 + (x1 - x0) * t
            for k in range(width):
                xx, yy = int(round(x)) + k - width // 2, int(round(y))
                if 0 <= yy < ROWS and 0 <= xx < PX:
                    edge = k in (0, width - 1) and width > 2
                    img[yy, xx, :3] = np.array(rgb, float) * (0.7 if edge else 1.0)
                    img[yy, xx, 3] = 255


def texture(species: str, piece: str, seed: int) -> np.ndarray:
    sp = SPECIES[species]
    rng = np.random.default_rng(seed)
    img = np.zeros((ROWS, PX, 4))
    env = _envelope(piece, rng)
    # stems: from the ground (foot, solo) or the floor (upper) up into the foliage
    if sp.get("trunk") is not None and piece != "spread":
        x = 32 + rng.uniform(-3, 3)
        y0 = ROWS - 1
        y_end = 20 if piece in ("foot", "upper") else 60
        n_st = 3 if sp.get("fan") else 1
        for s in range(n_st):
            pts, xx = [], x
            lean = (s - (n_st - 1) / 2) * 0.12
            for y in np.arange(y0, y_end, -8):
                pts.append((y, xx))
                xx = xx + lean * 8 + (rng.uniform(-2.5, 2.5) if not sp.get("fan") else rng.uniform(-1, 1))
                xx = float(np.clip(xx, 6, PX - 7))
            _stem(img, pts, sp["trunk"], 1 if sp.get("fan") else (4 if piece == "foot" else 3))
    if species == "wisteria" and piece in ("spread", "upper", "solo"):
        y = {"spread": 10, "upper": 46, "solo": 60}[piece] + int(rng.integers(0, 6))
        _stem(img, [(y, 0), (y + 2, 20), (y - 1, 40), (y + 1, PX - 1)], sp["trunk"], 2)   # a trained branch
    # leaves: a back layer (darker), then a front one
    share = np.array(sp.get("share") or [1 / len(sp["leaves"])] * len(sp["leaves"]))
    bare = np.zeros((ROWS, PX), bool)
    if sp.get("stem_rows") and piece in ("foot", "solo"):
        bare[ROWS - sp["stem_rows"]:] = True               # the bare stem at the foot
    # foliage in clumps (vanilla's bushes: lumps lit on top, shadowed under), a back layer
    # darker, then leaves picked out in the light on top
    n = int(150 * sp["density"])
    rmin, rmax = (3, 5) if species == "ivy" else (3, 7)
    for layer in (0, 1):
        for _ in range(n // (2 if layer == 0 else 1) * 3):
            y, x = int(rng.integers(0, ROWS)), int(rng.integers(0, PX))
            if (bare[y, x] and rng.random() < 0.95) or rng.random() > env[y, x]:
                continue
            r = rng.uniform(rmin, rmax)
            base = np.array(sp["leaves"][rng.choice(len(sp["leaves"]), p=share)], float) * (0.72 if layer == 0 else 1.0)
            y0, y1, x0, x1 = int(y - r), int(y + r) + 1, int(x - r), int(x + r) + 1
            for yy in range(max(0, y0), min(ROWS, y1)):
                for xx in range(max(0, x0), min(PX, x1)):
                    d = np.hypot(yy - y, xx - x)
                    if d > r - rng.random() * 1.6 or env[yy, xx] <= 0:
                        continue
                    shade = 1.12 - 0.38 * (yy - y + r) / (2 * r)
                    img[yy, xx, :3] = base * shade * rng.uniform(0.86, 1.1)
                    img[yy, xx, 3] = 255
        if layer == 1:
            for _ in range(int(500 * sp["density"])):
                y, x = int(rng.integers(0, ROWS - 1)), int(rng.integers(0, PX - 1))
                if img[y, x, 3] and img[y + 1, x, 3]:
                    img[y, x:x + 2, :3] = np.array(sp["lit"], float) * rng.uniform(0.9, 1.08)
    # flowers
    if sp.get("racemes"):
        for _ in range(int(110 if piece != "foot" else 60)):
            y, x = int(rng.integers(0, ROWS)), int(rng.integers(1, PX - 1))
            if env[y, x] < 0.5 or bare[y, x] or img[y, x, 3] == 0:
                continue
            length = int(rng.integers(6, 11))
            for k in range(length):
                c = np.array(sp["flowers"][min(2, k * 3 // length)], float) * (1.04 if k == 0 else 1.0)
                for dx in ((-1, 0, 1) if k < length // 2 else (0, 1) if k < length - 2 else (0,)):
                    if y + k < ROWS:
                        img[y + k, x + dx, :3] = c * (0.82 if dx == 1 else 1.08 if dx == -1 else 1.0)
                        img[y + k, x + dx, 3] = 255
    elif sp.get("flowers"):
        got = 0
        for _ in range(900):
            y, x = int(rng.integers(1, ROWS - 2)), int(rng.integers(1, PX - 2))
            if got >= 70 or env[y, x] < 0.4 or bare[y, x] or img[y, x, 3] == 0:
                continue
            got += 1
            c = np.array(sp["flowers"][rng.integers(0, len(sp["flowers"]))], float)
            for dy, dx, k in ((0, 0, 1.12), (0, 1, 1.0), (1, 0, 0.95), (1, 1, 0.8), (-1, 0, 1.0), (0, -1, 0.95), (2, 0, 0.7),
                              (-1, 1, 1.05), (1, -1, 0.85)):
                if dy == 2 and rng.random() < 0.5:
                    continue
                img[y + dy, x + dx, :3] = np.minimum(c * k, 255)
                img[y + dy, x + dx, 3] = 255
    return img


def piece(species: str, p: str, side: int, seed: int):
    tex = texture(species, p, seed)
    north = bool(side)
    pc = WD.Piece(north)
    light = 1.0 if north else W.EAST_LIGHT
    # its shadow on the wall (two px down and along), then the foliage 2.5 cm out
    sh = np.zeros_like(tex)
    sh[..., 3] = np.where(tex[..., 3] > 0, 70, 0)
    pc.face(FACE + 0.025, 0.0, 1.0, 0.0, 3.0, tex, light)
    img, depth = pc.render()
    shadow = WD.Piece(north)
    shadow.face(FACE + 0.004, 0.03, 1.0, -2 / PX, 3 - 2 / PX, sh[:, :-2], 1.0, soft=True)
    simg, sdepth = shadow.render()
    m = (img[..., 3] == 0) & (simg[..., 3] > 0)
    img[m] = simg[m]
    depth[m] = sdepth[m]
    return img, depth


def tiles() -> list:
    out = []
    for c, sp in enumerate(SPECIES):
        for k, p in enumerate(PIECES):
            for side in (0, 1):
                out.append(piece(sp, p, side, 7000 + 100 * c + 10 * k + side))
    return out


def preview(pieces, path):
    """Each climber on a brick wall two squares wide and two storeys up (its foot and upper
    pieces on one square, the spread beside it at the top), on a west wall then a north wall."""
    wall = np.asarray(Image.open(WK.sheet_file("walls_house_uk_01_brick_flemish.png")).convert("RGBA"))
    wt = lambda i: Image.fromarray(np.ascontiguousarray(wall[(i // 8) * 256:(i // 8 + 1) * 256, (i % 8) * 128:(i % 8 + 1) * 128]))
    img = Image.new("RGBA", (len(SPECIES) * 2 * 300, 560), (70, 96, 64, 255))
    for c in range(len(SPECIES)):
        for side in (0, 1):
            ox, oy = (2 * c + side) * 300 + 100, 400
            sq = [(1, k) for k in (1, 0)] if side == 0 else [(k, 1) for k in (0, 1)]
            for z in (0, 1):
                for k, (x, y) in enumerate(sq):
                    u, v = ox + 64 * (x - y) - 64, oy + 32 * (x + y) - 192 * z - 192
                    img.alpha_composite(wt(side), (u, v))
                    stem = (k == 0)
                    p = (0 if z == 0 else 2) if stem else (3 if z == 1 else None)
                    if p is not None:
                        img.alpha_composite(Image.fromarray(pieces[8 * c + 2 * p + side]), (u, v))
    img.save(path)


def main() -> int:
    out_dir = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    where = (lambda f: os.path.join(out_dir, f)) if out_dir else WK.sheet_file
    made = tiles()
    F.write_sheet(where(SHEET + ".png"), [t for t, _d in made])
    F.write_sheet(where(f"DEPTH_{SHEET}.png"), [W.depth_tile(t, d) for t, d in made])
    with open(where(SHEET + ".slots.json"), "w", encoding="utf-8") as f:
        json.dump([None] * len(made), f)
    preview([t for t, _d in made], os.path.join(out_dir or HK.PREVIEW, f"{SHEET}_preview.png"))
    if "--order" in sys.argv:
        have = json.load(open(HK.ORDER, encoding="utf-8"))
        if SHEET not in have:
            have.append(SHEET)
            json.dump(have, open(HK.ORDER, "w", encoding="utf-8"), indent=1)
    print("wrote", SHEET, "to", out_dir or "the build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
