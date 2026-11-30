"""A country lane's worn edge: the verge's grass and bare earth eating into the tarmac.

    python lane_edges.py [--preview]
        -> build/sheets/<group>/street_curbs_uk_01_lane_edge.png
           build/preview/lanes/lane_edges.png (--preview: a lane laid with them)

The lanes round Odiham (Geograph photos, reference/found/lanes: sources.json; look only) have no
kerb: the tarmac's edge is ragged and patched, a thin strip of grass or bare soil between it and
the hedge or bank. Vanilla's road meets the grass in a straight line, and its kerb overlays
(street_curbs_01_blend_*) are halves and wedges for angled kerbs, not a worn edge.

Floor overlays (FloorOverlay), laid by markings.py on a country lane's outer carriageway squares
beside the verge. A slot a piece: for each grass (GRASSES: our dark and medium grass floors,
blends_natural_uk_01 0 and 16), each edge of the square the verge is on (EDGES: n, w, e, s - the
square's north edge is wy = 0, floor_tiles' axes) and VARIANTS of each:
    slot = grass * 16 + edge * 4 + variant
Each is a fringe along that edge as deep as `depth(t)` across the square (t along the edge): the
same CORNER depth at both ends, so neighbouring pieces meet whatever their variants, and a slow
wave between (WAVE, seeded); its outer GRASS_SHARE of it the verge's grass, its rim cut leaf by
leaf (pixel noise, RIM), the rest bare earth (our worn earth floor, blends_natural_uk_02 0) broken
into crumbs where it meets the tarmac.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

import flags
import floor_tiles as F
from sheet_paths import sheet_file

SHEET = "street_curbs_uk_01_lane_edge"
GRASSES = [("blends_natural_uk_01", 0), ("blends_natural_uk_01", 16)]   # dark, medium grass (overlays.py's)
EARTH = ("blends_natural_uk_02", 0)                                       # worn earth (DIRT)
EDGES = ["n", "w", "e", "s"]
VARIANTS = 4
CORNER = 0.17               # of a square: the fringe's depth at a square's corners (pieces meet)
WAVE = 0.12                 # its swing between them (spread over 5 harmonics: no one scallop a square)
GRASS_SHARE = 0.45          # of the fringe the grass (outside) at the corners, the rest bare earth
SHARE_WAVE = 0.35           # the grass share's own swing: the earth band widens, thins, vanishes
RIM = 0.05                  # the cut's pixel noise (a ragged rim, as floor_tiles' strips)
CRUMB = 0.10                # bare earth's broken edge onto the tarmac: crumbs this far in, thinning out
EARTH_LIFT = (1.18, 1.16, 1.12)   # dusty buff grit (photos), not the darker brown of the earth floor
GRIT = 0.18                 # share of earth pixels lit/darkened as grit and leaf litter


def depth(t: np.ndarray, rng) -> np.ndarray:
    """The fringe's depth across the square, t in 0..1 along the edge: CORNER at both ends."""
    out = np.full_like(t, CORNER)
    for k in (1, 2, 3, 4, 5):
        out += rng.uniform(-1, 1) * WAVE / np.sqrt(k) * np.sin(k * np.pi * t)
    return np.clip(out, 0.04, 0.4)


def share(t: np.ndarray, rng) -> np.ndarray:
    """The grass's share of the fringe across the square: GRASS_SHARE at both ends (pieces meet),
    swinging independently of the depth so the earth band is not an outline of even width."""
    out = np.full_like(t, GRASS_SHARE)
    for k in (1, 2, 3, 4):
        out += rng.uniform(-1, 1) * SHARE_WAVE / np.sqrt(k) * np.sin(k * np.pi * t)
    return np.clip(out, 0.1, 1.0)


def piece(grass: np.ndarray, earth: np.ndarray, edge: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wx, wy = F.WX, F.WY
    inward, t = {"n": (wy, wx), "s": (1 - wy, wx), "w": (wx, wy), "e": (1 - wx, wy)}[edge]
    tt = np.clip(t, 0, 1)
    d = depth(tt, rng)
    noise = rng.random(wx.shape)
    g_cut = d * share(tt, rng) + RIM * (noise - 0.5)
    e_cut = d + RIM * (rng.random(wx.shape) - 0.5)
    past = (inward - e_cut) / CRUMB                 # 0 at the earth's edge, 1 CRUMB further in
    crumbs = (past >= 0) & (past < 1) & (rng.random(wx.shape) < 0.35 * (1 - past))
    is_grass = F.DIAMOND & (inward < g_cut)
    is_earth = F.DIAMOND & ~is_grass & ((inward < e_cut) | crumbs)
    out = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    out[is_grass] = grass[is_grass]
    e = earth[..., :3].astype(np.float32) * np.array(EARTH_LIFT, np.float32)
    grit = rng.random(wx.shape)
    e[grit < GRIT / 2] *= 1.15                      # pale grit
    e[(grit >= GRIT / 2) & (grit < GRIT)] *= 0.8    # dark litter
    out[is_earth, :3] = np.clip(e, 0, 255).astype(np.uint8)[is_earth]
    out[..., 3] = np.where(is_grass | is_earth, 255, 0)
    return out


def build() -> list[np.ndarray]:
    earth = F.sheet_tile(sheet_file(EARTH[0] + ".png"), EARTH[1])
    tiles = []
    for gi, (sheet, slot) in enumerate(GRASSES):
        grass = F.sheet_tile(sheet_file(sheet + ".png"), slot)
        for ei, edge in enumerate(EDGES):
            for v in range(VARIANTS):
                tiles.append(piece(grass, earth, edge, seed=1000 + gi * 100 + ei * 10 + v))
    return tiles


def preview(tiles: list[np.ndarray]) -> str:
    """A lane two squares wide running north-south through grass, its edges laid with the pieces
    (west verge: the piece's w edge on the lane's west squares; east: e), over our tarmac; and the
    same lane bare beside it."""
    tarmac = F.sheet_tile(sheet_file("blends_street_uk_02.png"), 0)
    grass = F.sheet_tile(sheet_file(GRASSES[0][0] + ".png"), GRASSES[0][1])
    n = 10
    W_, H_ = 128 * (n + 2), 64 * (n + 2) + 256

    def draw(with_edges: bool) -> Image.Image:
        img = Image.new("RGBA", (W_, H_), (40, 40, 40, 255))
        rng = np.random.default_rng(3)
        for s in range(2 * n):                      # back to front: by x + y
            for x in range(n):
                y = s - x
                if not (0 <= y < n):
                    continue
                lane = x in (4, 5)
                px = (x - y) * 64 + (n - 1) * 64 + 64
                py = (x + y) * 32
                base = Image.fromarray(tarmac if lane else grass)
                img.alpha_composite(base, (px, py))
                if lane and with_edges:
                    edge = "w" if x == 4 else "e"
                    k = EDGES.index(edge) * 4 + int(rng.integers(VARIANTS))
                    img.alpha_composite(Image.fromarray(tiles[k]), (px, py))
        return img.crop((0, 200, W_, H_))
    a, b = draw(False), draw(True)
    out = Image.new("RGBA", (a.width * 2 + 20, a.height), (40, 40, 40, 255))
    out.paste(a, (0, 0))
    out.paste(b, (a.width + 20, 0))
    path = os.path.join(flags.BUILD, "preview", "lanes", "lane_edges.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.save(path)
    return path


def main() -> None:
    tiles = build()
    F.write_sheet(sheet_file(SHEET + ".png"), tiles)
    print("wrote", SHEET, len(tiles), "pieces")
    if "--preview" in sys.argv:
        print("preview", preview(tiles))


if __name__ == "__main__":
    main()
