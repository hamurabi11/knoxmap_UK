"""KnoxMap UK: a compiled area as a zoomable map, drawn as the game draws it - a Deep Zoom (DZI)
pyramid and an OpenSeadragon page, as projectzomboidmap.com (pzmap2dzi) does for the game's map
(Mapping LOG 2026-11-02 #C10).

    python tools/map_dzi.py <lots folder> X Y W H <out dir> [--scale 0.5] [--block 300] [--workers 6]
                            [--title "..."]

<lots folder> holds the .lotheader/.lotpack files of every map in the area (world coordinates:
render_lots.py --world); X Y W H the area in world tiles. The area is drawn in blocks of --block
tiles (render_lots.render, transparent), each block placed in the whole picture exactly (a tile
dx, dy of the area lands at x = (dx - dy) * half + H * half, y = (dx + dy) * quarter + lift, as
in render_lots.draw_squares; a block's own lift read from its height), laid back to front into
512-pixel tiles (the empty ones left out), and the pyramid made by halving. --scale 1 is the
game at 1x zoom (a tile 64 pixels wide); 0.5 half that.

Writes <out>/map_files/<level>/<col>_<row>.jpg, map.dzi, and index.html (OpenSeadragon from
cdnjs; the image's description inline, so it opens from the disk): the address's #XxYxZoom is
the world tile at the middle of the view, as projectzomboidmap.com's.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from concurrent import futures
from pathlib import Path

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

TILE = 512
BG = (24, 26, 28)


def arg(k, default=None):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else default


def _block(job):
    """Draw one block; save it with where it goes. -> (key, path, x, y, w, h, lift) or None: y
    without the whole picture's lift, `lift` the block's own room for storeys."""
    lots, X0, Y0, W, H, bx, by, bw, bh, scale, tmp = job
    from tools.render_lots import render
    im = render(lots, X0 + bx, Y0 + by, bw, bh, scale=scale, world=True, background=(0, 0, 0, 0))
    if im is None:
        return None
    TW = max(4, round(64 * scale))
    half, quarter = TW // 2, TW // 4
    lift_b = im.height - (bw + bh) * quarter - 2 * TW          # the block's own room for storeys
    path = os.path.join(tmp, f"b_{bx}_{by}.png")
    im.save(path)
    # where its 0,0 lands in the whole picture (the whole one's lift added by the caller)
    sx = (bx - by) * half + H * half - bh * half
    sy = (bx + by) * quarter - lift_b
    return (bx + by, path, sx, sy, im.width, im.height, lift_b)


def main() -> int:
    a = [v for v in sys.argv[1:] if not v.startswith("--")]
    lots, out = a[0], Path(a[5])
    X0, Y0, W, H = (int(v) for v in a[1:5])
    scale = float(arg("--scale", 0.5))
    block = int(arg("--block", 300))
    workers = int(arg("--workers", 6))
    title = arg("--title", "KnoxMap UK")
    TW = max(4, round(64 * scale))
    half, quarter = TW // 2, TW // 4
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_blocks"
    tmp.mkdir(exist_ok=True)

    jobs = [(lots, X0, Y0, W, H, bx, by, min(block, W - bx), min(block, H - by), scale, str(tmp))
            for by in range(0, H, block) for bx in range(0, W, block)]
    print(f"{len(jobs)} blocks of {block} tiles at scale {scale}")
    done = []
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for n, r in enumerate(pool.map(_block, jobs), 1):
            if r:
                done.append(r)
            if n % 10 == 0:
                print(f"  {n}/{len(jobs)} blocks", flush=True)
    lift = max((r[6] for r in done), default=0)                  # the tallest block's room for storeys
    full_w = (W + H) * half + TW
    full_h = (W + H) * quarter + 2 * TW + lift
    print(f"whole picture {full_w} x {full_h}")

    # base tiles, back to front
    levels = math.ceil(math.log2(max(full_w, full_h))) + 1
    top = levels - 1
    base = out / "map_files" / str(top)
    if (out / "map_files").exists():
        shutil.rmtree(out / "map_files")
    base.mkdir(parents=True)
    work = out / "_tiles"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    for _k, path, sx, sy, w, h, _lb in sorted(done):
        im = Image.open(path)
        x, y = sx, sy + lift
        for ty in range(max(0, y // TILE), min((full_h - 1) // TILE, (y + h - 1) // TILE) + 1):
            for tx in range(max(0, x // TILE), min((full_w - 1) // TILE, (x + w - 1) // TILE) + 1):
                box = (tx * TILE - x, ty * TILE - y, tx * TILE - x + TILE, ty * TILE - y + TILE)
                piece = im.crop(box)
                if piece.getbbox() is None:
                    continue
                tp = work / f"{tx}_{ty}.png"
                cur = Image.open(tp) if tp.exists() else Image.new("RGBA", (TILE, TILE), (0, 0, 0, 0))
                cur.alpha_composite(piece)
                cur.save(tp)
        im.close()
    nt = 0
    for tp in work.glob("*.png"):
        tx, ty = (int(v) for v in tp.stem.split("_"))
        im = Image.open(tp)
        w = min(TILE, full_w - tx * TILE)
        h = min(TILE, full_h - ty * TILE)
        flat = Image.new("RGB", (w, h), BG)
        flat.paste(im.crop((0, 0, w, h)), (0, 0), im.crop((0, 0, w, h)))
        flat.save(base / f"{tx}_{ty}.jpg", quality=85)
        nt += 1
    print(f"{nt} base tiles")

    # the pyramid: each tile from the four below it
    lw, lh = full_w, full_h
    for lv in range(top - 1, -1, -1):
        lw, lh = (lw + 1) // 2, (lh + 1) // 2
        src = out / "map_files" / str(lv + 1)
        dst = out / "map_files" / str(lv)
        dst.mkdir()
        cols, rows = (lw + TILE - 1) // TILE, (lh + TILE - 1) // TILE
        for ty in range(rows):
            for tx in range(cols):
                w = min(TILE, lw - tx * TILE)
                h = min(TILE, lh - ty * TILE)
                big = Image.new("RGB", (2 * TILE, 2 * TILE), BG)
                any_ = False
                for dy in (0, 1):
                    for dx in (0, 1):
                        p = src / f"{2 * tx + dx}_{2 * ty + dy}.jpg"
                        if p.exists():
                            big.paste(Image.open(p), (dx * TILE, dy * TILE))
                            any_ = True
                if any_:
                    big.resize((TILE, TILE), Image.LANCZOS).crop((0, 0, w, h)).save(dst / f"{tx}_{ty}.jpg",
                                                                                     quality=85)
    (out / "map.dzi").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="jpg" Overlap="0" TileSize="{TILE}"><Size Width="{full_w}" Height="{full_h}"/></Image>\n',
        encoding="utf-8")
    page = {"title": title, "w": full_w, "h": full_h, "tile": TILE, "X0": X0, "Y0": Y0, "W": W, "H": H,
            "half": half, "quarter": quarter, "TW": TW, "lift": lift}
    (out / "index.html").write_text(INDEX.replace("__PAGE__", json.dumps(page)).replace("__TITLE__", title),
                                    encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", out / "index.html")
    return 0


INDEX = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  html, body { margin: 0; height: 100%; background: #181a1c; color: #ddd; font: 13px system-ui, sans-serif; }
  #map { position: absolute; inset: 0; }
  #info { position: absolute; left: 10px; bottom: 10px; background: rgba(0,0,0,.6); padding: 6px 10px;
          border-radius: 4px; pointer-events: none; }
  #title { position: absolute; left: 10px; top: 10px; background: rgba(0,0,0,.6); padding: 6px 10px;
           border-radius: 4px; }
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/openseadragon.min.js"></script>
</head><body>
<div id="map"></div><div id="title">__TITLE__</div><div id="info"></div>
<script>
const P = __PAGE__;
const viewer = OpenSeadragon({
  id: "map", prefixUrl: "https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/images/",
  showNavigator: true, navigatorPosition: "TOP_RIGHT", maxZoomPixelRatio: 2, minZoomImageRatio: 0.5,
  visibilityRatio: 0.2, gestureSettingsMouse: { clickToZoom: false },
  tileSources: { Image: { xmlns: "http://schemas.microsoft.com/deepzoom/2008", Url: "map_files/",
                          Format: "jpg", Overlap: "0", TileSize: String(P.tile),
                          Size: { Width: String(P.w), Height: String(P.h) } } }
});
// a picture pixel <-> the world tile whose floor is there (z 0)
function toWorld(px, py) {
  const a = (px - P.H * P.half - P.TW / 2) / P.half, b = (py - P.lift - P.TW / 4) / P.quarter;
  return [P.X0 + (a + b) / 2, P.Y0 + (b - a) / 2];
}
function toPicture(wx, wy) {
  const dx = wx - P.X0, dy = wy - P.Y0;
  return [(dx - dy) * P.half + P.H * P.half + P.TW / 2, (dx + dy) * P.quarter + P.lift + P.TW / 4];
}
const info = document.getElementById("info");
new OpenSeadragon.MouseTracker({ element: viewer.element, moveHandler: e => {
  const vp = viewer.viewport.pointFromPixel(e.position), im = viewer.viewport.viewportToImageCoordinates(vp);
  const [x, y] = toWorld(im.x, im.y);
  info.textContent = `x ${Math.floor(x)}, y ${Math.floor(y)}`;
} }).setTracking(true);
function writeHash() {
  const c = viewer.viewport.viewportToImageCoordinates(viewer.viewport.getCenter());
  const [x, y] = toWorld(c.x, c.y);
  history.replaceState(null, "", `#${Math.round(x)}x${Math.round(y)}x${Math.round(viewer.viewport.getZoom(true) * 1000)}`);
}
viewer.addHandler("open", () => {
  const m = location.hash.match(/^#(\d+)x(\d+)(?:x(\d+))?/);
  if (m) {
    const [px, py] = toPicture(+m[1], +m[2]);
    const vp = viewer.viewport.imageToViewportCoordinates(px, py);
    if (m[3]) viewer.viewport.zoomTo(+m[3] / 1000, null, true);
    viewer.viewport.panTo(vp, true);
  }
});
viewer.addHandler("animation-finish", writeHash);
</script></body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
