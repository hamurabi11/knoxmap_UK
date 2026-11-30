"""UK car-park bay markings: car_park_markings_uk_01, by road_markings_uk_02's route
(marking_faces.py draws a marking flat, streetscape.decal lays it on the floor at
the game's camera, street_sheet.py makes the sheet).

    python car_park_markings.py               (the Knoxmap venv's Python: all three steps)
    python car_park_markings.py faces         the flat pictures (PIL)
    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b -P car_park_markings.py -- [slot ...]
    python car_park_markings.py sheet         the sheet, its depth, the slot table, the previews

What is on it, in order (SLOT below; car_park_markings_slots.json beside this file):
- accessible_<F>_<gx><gy>: the International Symbol of Access (the wheelchair
  figure), white, 1.4 m, painted in an accessible bay;
- parent_child_<F>_<gx><gy>: an adult holding a child's hand, white, 1.4 m,
  in a parent-and-child bay.
  Each is 3 squares across the bay by 2 along it: a bay is 3 wide, so a symbol
  of the real size (1.2-1.5 m) can only sit centred in it across all three
  (2 x 2 would put it half a square off the middle, 1 x 2 cut it to 0.9 m). F
  is the side of the bay its aisle is on - N, E, S, W - and the symbol reads
  from there: its head towards the bay's back. (gx, gy) is the piece's square
  from the marking's north-west one, as road_markings_uk_02's pieces: 3 x 2
  squares on the map for an aisle N or S, 2 x 3 for E or W.
- hatch_*: a transfer zone's white diagonal hatching (diagram 1040-style
  lines at 45 degrees, two a square, so it runs on square to square either
  way) inside a white box line, as they lie on the map: hatch_fill (no line),
  hatch_W/N/E/S (the box's line on that edge), hatch_NW/NE/SE/SW (a corner):
  a box of any size from 2 x 2, as road_markings_uk_02's yellow box; and the
  one-square-wide strip, hatch_NS (lines W and E) with its ends hatch_NS_N /
  hatch_NS_S, and hatch_EW (lines N and S) with hatch_EW_W / hatch_EW_E.
  The hatching runs from each square's NW corner to its SE corner: on screen,
  straight up and down, so it crosses a strip either way at the same angle.
- empty slots to a multiple of 8.

Paint and wear are road_markings_uk_02's: marking_faces.PAINT, laid by
streetscape.decal (its grime 0.12, the floor's light).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SHEET = "car_park_markings_uk_01"
BLENDER = "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe"
SLOTS_JSON = os.path.join(HERE, "car_park_markings_slots.json")
PREVIEW = os.path.join(ROOT, "build", "preview", "car_park_markings")

# What a bay's reader sees: (picture, size (across the bay, along it)), for each aisle side.
SYMBOLS = [("accessible", (3, 2)), ("parent_child", (3, 2))]
# The hatched box's pieces: name -> the edges its line is on.
HATCH = {"fill": "", "W": "W", "N": "N", "E": "E", "S": "S", "NW": "NW", "NE": "NE", "SE": "SE", "SW": "SW",
         "NS": "WE", "NS_N": "WEN", "NS_S": "WES", "EW": "NS", "EW_W": "NSW", "EW_E": "NSE"}
HEADING = {"N": "S", "E": "W", "S": "N", "W": "E"}    # aisle side -> the way its reader looks into the bay


def pieces(facing, size):
    """A symbol's squares on the map, (gx, gy) from its north-west one (streetscape._pieces)."""
    w, l = size
    mw, mh = (w, l) if facing in ("N", "S") else (l, w)
    return [(gx, gy) for gy in range(mh) for gx in range(mw)]


def slot_names() -> list:
    names = []
    for name, size in SYMBOLS:
        for f in "NESW":
            names += [f"{name}_{f}_{gx}{gy}" for gx, gy in pieces(f, size)]
    names += [f"hatch_{k}" for k in HATCH]
    return names + ["empty"] * (-len(names) % 8)


SLOT = {n: k for k, n in enumerate(slot_names()) if n != "empty"}


# --- 1. the flat pictures (PIL) ------------------------------------------------------------------
SYMBOL = 1.40                     # tiles: the symbol's height (and about its width)
STROKE = 0.115                    # of the symbol's height: a limb's width (0.16 m)
HATCH_W = 0.075                   # tiles: a hatching line
HATCH_STEP = 0.5                  # tiles between hatching lines along x (so they run on square to square)
BOX_LINE = 0.09                   # tiles: the box's line (as marking_faces.LINE)
BOX_IN = 0.04                     # tiles in from the square's edge


def _faces():
    import marking_faces as MF
    from PIL import ImageDraw
    return MF, ImageDraw


def _symbol_canvas(size):
    """The canvas of a symbol (w across, l along) and a function from the symbol's
    own unit box (0..1, top the bay's back) to the canvas's pixels."""
    MF, _ = _faces()
    w, l = size
    im, d = MF.canvas(w, l)
    x0, y0 = w / 2 - SYMBOL / 2, l / 2 - SYMBOL / 2

    def u(x, y):
        return MF.at(x0 + x * SYMBOL, y0 + y * SYMBOL)

    return im, d, u, MF.px(STROKE * SYMBOL), MF.px(SYMBOL)


def _stroke(d, u, pts, width, colour):
    """A painted limb through `pts` (unit box), round at its ends and joints."""
    d.line([u(*p) for p in pts], fill=colour, width=width, joint="curve")
    r = width / 2
    for p in pts:
        x, y = u(*p)
        d.ellipse((x - r, y - r, x + r, y + r), fill=colour)


def _disc(d, u, c, r, unit, colour):
    x, y = u(*c)
    d.ellipse((x - r * unit, y - r * unit, x + r * unit, y + r * unit), fill=colour)


def accessible(size=(3, 2)):
    """The International Symbol of Access (ISO 7001), facing right, our own drawing:
    a head, a back leaning a little, an arm forward, the thigh along the seat and
    the shin down to the footrest, and the wheel round behind and below, open
    where the leg leaves it."""
    MF, _ = _faces()
    im, d, u, w, unit = _symbol_canvas(size)
    c = MF.PAINT
    _disc(d, u, (0.36, 0.105), 0.095, unit, c)                               # head
    _stroke(d, u, [(0.33, 0.28), (0.36, 0.56)], w, c)                        # back
    _stroke(d, u, [(0.35, 0.36), (0.58, 0.36)], int(w * 0.85), c)            # arm
    _stroke(d, u, [(0.36, 0.56), (0.66, 0.56), (0.76, 0.86)], w, c)          # thigh, shin
    _stroke(d, u, [(0.76, 0.86), (0.86, 0.84)], int(w * 0.8), c)             # foot
    cx, cy = u(0.40, 0.66)
    r = 0.30 * unit
    d.arc((cx - r, cy - r, cx + r, cy + r), 35, 285, fill=c, width=int(w * 0.85))   # wheel (PIL: clockwise from 3 o'clock)
    for ang in (35, 285):                                                    # its ends rounded
        a = math.radians(ang)
        ex, ey = cx + (r - w * 0.425) * math.cos(a), cy + (r - w * 0.425) * math.sin(a)
        e = w * 0.425
        d.ellipse((ex - e, ey - e, ex + e, ey + e), fill=c)
    return MF.done(im)


def parent_child(size=(3, 2)):
    """An adult (left) holding a child's hand (right), walking figures, our own
    drawing: heads, bodies, legs apart, the joined hands between them."""
    MF, _ = _faces()
    im, d, u, w, unit = _symbol_canvas(size)
    c = MF.PAINT
    # the adult: about the box's height, on the left
    _disc(d, u, (0.27, 0.09), 0.085, unit, c)
    d.polygon([u(0.175, 0.21), u(0.365, 0.21), u(0.38, 0.58), u(0.16, 0.58)], fill=c)   # body
    _stroke(d, u, [(0.215, 0.56), (0.17, 0.97)], w, c)                       # legs
    _stroke(d, u, [(0.325, 0.56), (0.37, 0.97)], w, c)
    _stroke(d, u, [(0.185, 0.26), (0.10, 0.55)], int(w * 0.8), c)            # arms: one down, one to the child
    _stroke(d, u, [(0.355, 0.26), (0.55, 0.50)], int(w * 0.8), c)
    # the child: about 0.6 of the adult, well clear of it (from an aisle N or W the camera
    # sees the pair upside down, and closer they ran together - review, 2026-11-10)
    _disc(d, u, (0.76, 0.40), 0.068, unit, c)
    d.polygon([u(0.685, 0.495), u(0.835, 0.495), u(0.845, 0.75), u(0.675, 0.75)], fill=c)
    _stroke(d, u, [(0.715, 0.73), (0.69, 0.97)], int(w * 0.8), c)
    _stroke(d, u, [(0.805, 0.73), (0.84, 0.97)], int(w * 0.8), c)
    _stroke(d, u, [(0.695, 0.53), (0.55, 0.50)], int(w * 0.7), c)            # its hand in the adult's
    _stroke(d, u, [(0.825, 0.53), (0.89, 0.70)], int(w * 0.7), c)
    return MF.done(im)


def hatch(edges):
    """A hatched box's square and the squares round it (3 x 3, the piece the middle
    one, so a piece laid a little past its square carries the pattern on - see
    streetscape.decal): the hatching inside the box, the box's line on `edges`.
    The box goes on past the middle square where it has no edge."""
    MF, _ = _faces()
    from PIL import Image
    im, d = MF.canvas(3, 3)
    x0 = 1 + BOX_IN if "W" in edges else 0.0
    x1 = 2 - BOX_IN if "E" in edges else 3.0
    y0 = 1 + BOX_IN if "N" in edges else 0.0
    y1 = 2 - BOX_IN if "S" in edges else 3.0
    lines, ld = MF.canvas(3, 3)
    k = -6.0
    while k <= 6.0:                                                          # x - y = k: NW corner to SE corner
        ld.line([MF.at(k - 1, -1), MF.at(k + 4, 4)], fill=MF.PAINT, width=MF.px(HATCH_W))
        k += HATCH_STEP
    mask = Image.new("L", lines.size, 0)
    from PIL import ImageDraw
    ImageDraw.Draw(mask).rectangle((*MF.at(x0, y0), *MF.at(x1, y1)), fill=255)
    lines.putalpha(Image.composite(lines.getchannel("A"), Image.new("L", lines.size, 0), mask))
    im.alpha_composite(lines)
    b = BOX_LINE
    for e in edges:
        r = {"W": (x0, y0, x0 + b, y1), "E": (x1 - b, y0, x1, y1),
             "N": (x0, y0, x1, y0 + b), "S": (x0, y1 - b, x1, y1)}[e]
        d.rectangle((*MF.at(r[0], r[1]), *MF.at(r[2], r[3])), fill=MF.PAINT)
    return MF.done(im)


def pictures() -> dict:
    out = {"accessible": accessible(), "parent_child": parent_child()}
    out.update({f"hatch_{k}": hatch(v) for k, v in HATCH.items()})
    return out


def write_faces():
    import marking_faces as MF
    os.makedirs(MF.OUT, exist_ok=True)
    pics = pictures()
    for name, im in pics.items():
        im.save(os.path.join(MF.OUT, name + ".png"))
    print(len(pics), "car-park markings ->", MF.OUT)


# --- 2. the sprites (Blender, streetscape's decal) ------------------------------------------------
def sheet_slots():
    import streetscape as ss
    so = ss.so
    out = []
    for name, size in SYMBOLS:
        for f in "NESW":
            out += [so.slot(f"{name}_{f}_{gx}{gy}", ss.decal, (name, HEADING[f], size, (gx, gy)))
                    for gx, gy in pieces(f, size)]
    out += [so.slot(f"hatch_{k}", ss.decal, (f"hatch_{k}", None, (3, 3), (1, 1))) for k in HATCH]
    out += [so.slot("empty")] * (-len(out) % 8)
    assert [s[0] for s in out] == slot_names()
    return out


def render(only=()):
    import streetscape as ss
    ss.so.SHEETS[SHEET] = sheet_slots()
    ss.so.render_sheet(SHEET, set(only))


# --- 3. the sheet, the slot table and the previews -----------------------------------------------
def write_sheet():
    import street_sheet as SS
    SS.sheet_from_renders(SHEET)
    table = {"sheet": SHEET, "cols": 8,
             "note": "name -> slot (tile name: car_park_markings_uk_01_<slot>); symbols are 3 across x 2 along "
                     "the bay, F = the bay's aisle side, <gx><gy> = the piece's square from the marking's NW one",
             "slots": SLOT}
    json.dump(table, open(SLOTS_JSON, "w"), indent=1)
    print("slot table ->", SLOTS_JSON)


TARMAC = (100, 100, 100)
WHITE = (236, 236, 230)
BAY_LINE = 0.08                   # tiles: a bay's line in the previews


def _floor_tile(colour, bands=()):
    """A square's floor: tarmac, and white `bands` (x0, y0, x1, y1 in the square) on it."""
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
    import floor_tiles as F
    t = np.zeros((F.TILE_H, F.TILE_W, 4), np.uint8)
    t[F.DIAMOND] = (*colour, 255)
    for x0, y0, x1, y1 in bands:
        m = F.DIAMOND & (F.WX >= x0) & (F.WX < x1) & (F.WY >= y0) & (F.WY < y1)
        t[m, :3] = WHITE
    return t


def _bay_bands(bx, by, w, h, aisle):
    """A bay's lines (its sides along its depth and its back) as bands on its squares:
    {(x, y): [band]} (map squares; the bay's NW square at bx, by)."""
    out = {}
    b = BAY_LINE

    def add(x, y, band):
        out.setdefault((x, y), []).append(band)

    if aisle in "NS":
        for y in range(by, by + h):
            add(bx, y, (0, 0, b, 1))
            add(bx + w - 1, y, (1 - b, 0, 1, 1))
        back = by + h - 1 if aisle == "N" else by
        for x in range(bx, bx + w):
            add(x, back, (0, 1 - b, 1, 1) if aisle == "N" else (0, 0, 1, b))
    else:
        for x in range(bx, bx + w):
            add(x, by, (0, 0, 1, b))
            add(x, by + h - 1, (0, 1 - b, 1, 1))
        back = bx + w - 1 if aisle == "W" else bx
        for y in range(by, by + h):
            add(back, y, (1 - b, 0, 1, 1) if aisle == "W" else (0, 0, b, 1))
    return out


def symbol_squares(bx, by, aisle):
    """Where a symbol goes in a 3 x 5 bay (NW square bx, by; aisle side `aisle`):
    the marking's NW square - its 3 x 2 one square in from the aisle end."""
    return {"N": (bx, by + 1), "S": (bx, by + 2), "W": (bx + 1, by), "E": (bx + 2, by)}[aisle]


def _scene(n_x, n_y, floor_bands, sprites):
    """Squares 0..n_x, 0..n_y of tarmac with their bands, then the marking sprites
    {(x, y): slot}, drawn back to front as the game draws them."""
    import numpy as np
    from PIL import Image
    sys.path.insert(0, os.path.join(ROOT, "Tile_creator", "src"))
    import floor_tiles as F
    from sheet_paths import sheet_file
    sheet = sheet_file(SHEET + ".png")
    ox = (n_y - 1) * 64
    img = Image.new("RGBA", ((n_x + n_y) * 64, (n_x + n_y) * 32 + 192), (40, 40, 40, 255))
    order = sorted(((x, y) for x in range(n_x) for y in range(n_y)), key=lambda p: (p[0] + p[1], p[0]))
    for x, y in order:
        img.alpha_composite(Image.fromarray(_floor_tile(TARMAC, floor_bands.get((x, y), ())), "RGBA"),
                            ((x - y) * 64 + ox, (x + y) * 32))
    for x, y in order:
        if (x, y) in sprites:
            t = np.ascontiguousarray(F.sheet_tile(sheet, sprites[(x, y)]))
            img.alpha_composite(Image.fromarray(t, "RGBA"), ((x - y) * 64 + ox, (x + y) * 32))
    return img.crop((0, 192 - 8, img.width, img.height))


def _bay_scene(kind, aisle, left=None, right=None):
    """One 3 x 5 bay with its aisle (two rows of tarmac) on side `aisle`, the symbol
    `kind` in it; for a hatch, `kind` is ("box" | "strip"): a hatched slot between two
    bays of `left` symbols."""
    m = 1
    if aisle in "NS":
        n_x, n_y = 3 + 2 * m, 5 + 2 + 2 * m
        bx, by = m, m + (2 if aisle == "N" else 0)
    else:
        n_x, n_y = 5 + 2 + 2 * m, 3 + 2 * m
        bx, by = m + (2 if aisle == "W" else 0), m
    bands = _bay_bands(bx, by, 3 if aisle in "NS" else 5, 5 if aisle in "NS" else 3, aisle)
    sprites = {}
    gx0, gy0 = symbol_squares(bx, by, aisle)
    for gx, gy in pieces(aisle, (3, 2)):
        sprites[(gx0 + gx, gy0 + gy)] = SLOT[f"{kind}_{aisle}_{gx}{gy}"]
    return _scene(n_x, n_y, bands, sprites)


def zone_piece(x, y, zone, aisle):
    """The hatch piece for square (x, y) of a transfer zone (its squares `zone`) between
    two bays of a row whose aisle is on side `aisle`: the bays' own lines are its
    sides, so its box line is only across its two ends (the aisle end and the back)."""
    xs, ys = [p[0] for p in zone], [p[1] for p in zone]
    if aisle in "NS":
        return "N" if y == min(ys) else "S" if y == max(ys) else "fill"
    return "W" if x == min(xs) else "E" if x == max(xs) else "fill"


def _pair_scene(variant, aisle, symbol):
    """Two `symbol` bays either side of a hatched transfer zone, aisle on `aisle`:
    variant "box" - the zone a whole 3 x 5 slot; "strip" - one square wide."""
    m = 1
    zw = 3 if variant == "box" else 1
    along = aisle in "NS"                         # bays side by side along x
    span = 3 + zw + 3
    if along:
        n_x, n_y = span + 2 * m, 5 + 2 + 2 * m
        by = m + (2 if aisle == "N" else 0)
        bays = [(m, by), (m + 3 + zw, by)]
        zone = [(x, y) for x in range(m + 3, m + 3 + zw) for y in range(by, by + 5)]
    else:
        n_x, n_y = 5 + 2 + 2 * m, span + 2 * m
        bx = m + (2 if aisle == "W" else 0)
        bays = [(bx, m), (bx, m + 3 + zw)]
        zone = [(x, y) for y in range(m + 3, m + 3 + zw) for x in range(bx, bx + 5)]
    bands, sprites = {}, {}
    for bx, by in bays:
        for k, v in _bay_bands(bx, by, 3 if along else 5, 5 if along else 3, aisle).items():
            bands.setdefault(k, []).extend(v)
        gx0, gy0 = symbol_squares(bx, by, aisle)
        for gx, gy in pieces(aisle, (3, 2)):
            sprites[(gx0 + gx, gy0 + gy)] = SLOT[f"{symbol}_{aisle}_{gx}{gy}"]
    for x, y in zone:                              # the bays' lines are its sides: a line only at its ends
        sprites[(x, y)] = SLOT[f"hatch_{zone_piece(x, y, zone, aisle)}"]
    return _scene(n_x, n_y, bands, sprites)


def _pieces_scene():
    """Every hatch piece on its own: a 3 x 4 box with its line all round (corners,
    edges, fill), a strip 1 x 4 running N-S and one 4 x 1 running E-W."""
    sprites = {}
    for x in range(1, 4):
        for y in range(1, 5):
            e = ("N" if y == 1 else "S" if y == 4 else "") + ("W" if x == 1 else "E" if x == 3 else "")
            sprites[(x, y)] = SLOT[f"hatch_{e or 'fill'}"]
    for y in range(1, 5):
        sprites[(5, y)] = SLOT["hatch_NS_N" if y == 1 else "hatch_NS_S" if y == 4 else "hatch_NS"]
    for x in range(1, 5):
        sprites[(x, 6)] = SLOT["hatch_EW_W" if x == 1 else "hatch_EW_E" if x == 4 else "hatch_EW"]
    return _scene(7, 8, {}, sprites)


def _grid(images, cols=2, gap=16):
    from PIL import Image
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    rows = -(-len(images) // cols)
    out = Image.new("RGBA", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), (24, 24, 24, 255))
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        out.alpha_composite(im, (gap + c * (w + gap) + (w - im.width) // 2, gap + r * (h + gap) + (h - im.height) // 2))
    return out


def previews():
    from PIL import Image
    os.makedirs(PREVIEW, exist_ok=True)
    shots = {}
    for kind, _size in SYMBOLS:
        shots[kind] = _grid([_bay_scene(kind, a) for a in "NESW"])          # aisle N, E / S, W
    shots["hatch_box"] = _grid([_pair_scene("box", a, "accessible") for a in "NESW"])
    shots["hatch_strip"] = _grid([_pair_scene("strip", a, "parent_child") for a in "NESW"])
    shots["hatch_pieces"] = _pieces_scene()
    for name, im in shots.items():
        im.save(os.path.join(PREVIEW, f"{name}_1x.png"))
        im.resize((im.width * 2, im.height * 2), Image.NEAREST).save(os.path.join(PREVIEW, f"{name}_2x.png"))
    print("previews ->", PREVIEW)


def main() -> int:
    try:
        import bpy  # noqa: F401
    except ImportError:
        bpy = None
    if bpy is not None:                       # in Blender: only what follows "--" is ours
        render(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
        return 0
    args = sys.argv[1:]
    steps = [a for a in args if a in ("faces", "render", "sheet")] or ["faces", "render", "sheet"]
    if "faces" in steps:
        write_faces()
    if "render" in steps:
        only = [a for a in args if a not in ("faces", "render", "sheet")]
        subprocess.run([BLENDER, "-b", "-P", os.path.abspath(__file__), "--"] + only, check=True)
    if "sheet" in steps:
        write_sheet()
        previews()
    return 0


if __name__ == "__main__":
    sys.exit(main())
