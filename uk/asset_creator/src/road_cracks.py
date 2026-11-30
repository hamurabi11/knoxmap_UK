"""Cracks and potholes for worn tarmac: floor decals, as the road markings are.

    python road_cracks.py        (the Knoxmap venv's Python: numpy, scipy, PIL)

Vanilla's own road cracks (d_streetcracks_1) are erosion decals the game adds at run time; the cell
loader refuses them in a map's lots ("missing tile", city map 2026-11-17). So a sheet of ours, laid as
loose floor overlays like a road marking (properties from street_trafficlines_01_24, pack.py):

road_cracks_uk_01 (8 x 2):
  0-3    a hairline crack across the square (its ends at the middles of two sides, so neighbours can meet)
  4-7    a crack with a branch
  8-11   crazing: a patch of small cracked cells (a failed surface)
  12-15  a pothole: a ragged hollow, its floor darker, a paler broken rim

Each is drawn top-down at 8 x a texel (64 texels a square) and averaged down, dark and part see-through
over the road's own grain, then put on the floor diamond. Depth as paint on the ground (street_sheet.py:
the floor's depth at its screen row, FLAT_BIAS nearer). Writes Tile_creator/build/sheets/ground/
road_cracks_uk_01.png, DEPTH_road_cracks_uk_01.png and build/preview/road_cracks.png.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
import floor_tiles as F  # noqa: E402
import walls as W  # noqa: E402
from sheet_paths import sheet_file  # noqa: E402

SHEET = "road_cracks_uk_01"
SS = 8                               # supersampling
N = F.TEX * SS
CRACK = (34, 34, 36)                 # a crack's shadow
RIM = (150, 148, 142)                # broken edge, paler than the tarmac
HOLE = (58, 56, 54)                  # a pothole's floor: the base course
FLAT_BIAS = 10                       # street_sheet.FLAT_BIAS


def walk(rng, a, b, wobble=0.10, steps=14):
    """A crooked line from a to b (0-1 square coordinates): a random walk pinned at both ends."""
    a, b = np.array(a, float), np.array(b, float)
    n = np.array([-(b - a)[1], (b - a)[0]])
    n /= np.linalg.norm(n) or 1
    off = np.cumsum(rng.normal(0, wobble / np.sqrt(steps), steps + 1))
    off -= np.linspace(off[0], off[-1], steps + 1)              # back to the line at both ends
    return [tuple(a + (b - a) * t + n * o) for t, o in zip(np.linspace(0, 1, steps + 1), off)]


def draw_line(d, pts, width, alpha):
    d.line([(x * N, y * N) for x, y in pts], fill=alpha, width=max(1, int(width * SS)), joint="curve")


def crack(rng, branch=False):
    """Alpha (N x N, 0-255) of a crack between two sides' middles."""
    sides = [(0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)]
    i = rng.integers(0, 4)
    j = (i + rng.choice([1, 2, 2, 3])) % 4
    im = Image.new("L", (N, N), 0)
    d = ImageDraw.Draw(im)
    main = walk(rng, sides[i], sides[j])
    draw_line(d, main, 1.0, 225)
    if branch:
        k = rng.integers(4, 10)
        end = (rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85))
        draw_line(d, walk(rng, main[k], end, 0.07, 8), 0.8, 200)
    return np.asarray(im, float)


def crazing(rng):
    """A patch of small cells: the edges of a Voronoi diagram, inside a ragged blob."""
    pts = rng.uniform(0.12, 0.88, (int(rng.integers(9, 14)), 2))
    yy, xx = (np.mgrid[0:N, 0:N] + 0.5) / N
    d = np.sqrt((xx[..., None] - pts[:, 0]) ** 2 + (yy[..., None] - pts[:, 1]) ** 2)
    cell = d.argmin(-1)                                          # the cells' boundaries, a texel wide
    edge = np.zeros((N, N), bool)
    edge[:, 1:] |= cell[:, 1:] != cell[:, :-1]
    edge[1:, :] |= cell[1:, :] != cell[:-1, :]
    edge = ndimage.binary_dilation(edge, iterations=SS // 2 - 1)
    blob = ndimage.gaussian_filter(rng.normal(0, 1, (N, N)), N / 7)
    blob = blob / np.abs(blob).max()
    cx, cy = rng.uniform(0.4, 0.6, 2)
    inside = (np.hypot(xx - cx, yy - cy) + blob * 0.12) < 0.36
    return np.where(edge & inside, 215.0, 0.0)


def pothole(rng):
    """(hollow alpha, rim alpha): a ragged hollow and its broken edge."""
    yy, xx = (np.mgrid[0:N, 0:N] + 0.5) / N
    blob = ndimage.gaussian_filter(rng.normal(0, 1, (N, N)), N / 14)
    blob = blob / np.abs(blob).max()
    cx, cy = rng.uniform(0.42, 0.58, 2)
    rx, ry = rng.uniform(0.17, 0.26), rng.uniform(0.13, 0.22)
    r = np.hypot((xx - cx) / rx, (yy - cy) / ry) + blob * 0.55
    hollow = r < 1.0
    rim = (r >= 1.0) & (r < 1.22)
    return np.where(hollow, 235.0, 0.0), np.where(rim, 150.0, 0.0)


def down(a):
    """N x N -> TEX x TEX, averaged."""
    return a.reshape(F.TEX, SS, F.TEX, SS).mean((1, 3))


def to_tile(layers):
    """[(alpha TEX x TEX, colour)] over each other -> the RGBA tile on the floor diamond."""
    rgb = np.zeros((F.TEX, F.TEX, 3))
    alpha = np.zeros((F.TEX, F.TEX))
    for a, col in layers:
        a = a / 255.0
        rgb = rgb * (1 - a[..., None]) + np.array(col, float) * a[..., None]
        alpha = alpha + a * (1 - alpha)
    tx = np.clip((F.WX * F.TEX).astype(int), 0, F.TEX - 1)
    ty = np.clip((F.WY * F.TEX).astype(int), 0, F.TEX - 1)
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    out[..., :3] = np.clip(rgb[ty, tx], 0, 255)
    out[..., 3] = np.where(F.DIAMOND, np.clip(alpha[ty, tx] * 255, 0, 255), 0)
    out[out[..., 3] < 24] = 0                                    # no faint haze round a line
    return out


def depth_tile(tile):
    rows = np.arange(F.TILE_H)[:, None] + 0.5 + np.zeros((1, F.TILE_W))
    value = W.DEPTH_V0 - W.DEPTH_ALONG * (rows - 192) / 32 - FLAT_BIAS
    out = np.zeros(tile.shape, np.uint8)
    seen = tile[..., 3] > 0
    out[..., :3] = np.clip(np.round(value), 0, 255).astype(np.uint8)[..., None]
    out[..., 3] = np.where(seen, 255, 0)
    out[~seen] = 0
    return out


def main() -> int:
    rng = np.random.default_rng(1990)
    tiles = []
    for k in range(8):
        tiles.append(to_tile([(down(crack(rng, branch=k >= 4)), CRACK)]))
    for _ in range(4):
        tiles.append(to_tile([(down(crazing(rng)), CRACK)]))
    for _ in range(4):
        hollow, rim = pothole(rng)
        grit = ndimage.gaussian_filter(rng.normal(0, 1, (F.TEX, F.TEX)), 0.6) * 9
        h = down(hollow)
        floor = np.clip(np.array(HOLE, float) + grit[..., None], 0, 255)
        t = to_tile([(down(rim), RIM), (h, HOLE)])
        tx = np.clip((F.WX * F.TEX).astype(int), 0, F.TEX - 1)
        ty = np.clip((F.WY * F.TEX).astype(int), 0, F.TEX - 1)
        inside = (h[ty, tx] > 128) & (t[..., 3] > 0)
        t[inside, :3] = floor[ty, tx][inside]                    # the hollow's gritty floor
        tiles.append(t)
    F.write_sheet(sheet_file(SHEET + ".png"), tiles)
    F.write_sheet(sheet_file(f"DEPTH_{SHEET}.png"), [depth_tile(t) for t in tiles])
    # preview: each on the carriageway's tarmac, 3x
    road = F.sheet_tile(sheet_file("blends_street_uk_02.png"), 0)
    sheet = Image.new("RGBA", (8 * 128, 2 * 64), (40, 40, 40, 255))
    for i, t in enumerate(tiles):
        cell = Image.fromarray(road).crop((0, 192, 128, 256))
        cell.alpha_composite(Image.fromarray(t).crop((0, 192, 128, 256)))
        sheet.alpha_composite(cell, ((i % 8) * 128, (i // 8) * 64))
    out = os.path.join(ROOT, "build", "preview", "road_cracks.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.resize((sheet.width * 2, sheet.height * 2), Image.NEAREST).save(out)
    print("wrote", sheet_file(SHEET + ".png"), "and", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
